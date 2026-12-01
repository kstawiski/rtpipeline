"""Opt-in content-digest cache keyed by file identity.

Off by default. Enable by setting ``RTPIPELINE_DIGEST_CACHE_DIR`` to a writable
directory on a filesystem with a trustworthy change time. Disable
unconditionally (even when the directory variable is set) by setting
``RTPIPELINE_DIGEST_CACHE=off``. Neither variable is recorded in any binding,
receipt, or provenance artifact.

Filesystem and device scope:
    * **Trusted change time only:** The cache folder's filesystem type is
      determined once per process and per cache folder from
      ``/proc/self/mountinfo`` (by ``major:minor`` for the mount covering the
      cache folder). Caching is enabled only when the type is in
      :data:`TRUSTED_CTIME_FILESYSTEMS`; any other type (including ``fuse.*``,
      ``fuseblk``, ``cifs``, ``smb3``, ``9p``, ``overlay``) or an unreadable
      ``/proc/self/mountinfo`` disables caching for the process.
    * **Same filesystem only:** A digest is stored or returned from the cache
      only when the file's ``st_dev`` equals the device of
      ``RTPIPELINE_DIGEST_CACHE_DIR``. Any file on another device is hashed
      from its bytes every time.

Cache key (exact match on all six fields):
    ``(algorithm, st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)``
taken from a single ``os.fstat`` on the opened file descriptor. Paths are not
part of the key; symlinks are resolved by opening them; non-regular files and
files that fail ``fstat`` or change while being read are never cached.

Racy-file rule & NFS clock skew:
    A file whose ``st_mtime_ns`` or ``st_ctime_ns`` is within 3 seconds of the
    wall clock when its digest is computed is returned but not stored. On
    network filesystems (such as NFS), the server clock can differ from the
    client clock in either direction:

    * **Server ahead of client** (``T_server > T_client``): using the one-sided
      comparison ``ref_ns - ts_ns >= 3 s`` (never ``abs(...)``) ensures any
      timestamp in the future relative to ``T_client`` yields a negative
      difference and is refused (more conservative).
    * **Server behind client** (``T_server < T_client``) or coarse server
      timestamp granularity (e.g. 1-second truncation): because cached targets
      always live on the same filesystem (``st_dev``) as
      ``RTPIPELINE_DIGEST_CACHE_DIR``, creating an exclusive file via
      ``O_CREAT | O_EXCL`` issues a synchronous server-side metadata creation
      whose ``fstat`` timestamps give an upper-bounded clock offset
      ``delta = min(ws.st_mtime_ns, ws.st_ctime_ns) - cli_after_ns``. Comparing
      against ``ref_ns = min(cli_now_ns, cli_now_ns + delta)`` keeps the check
      at least as conservative as the server clock in both directions. The
      offset is measured when the writer shard is created and re-measured at
      most every 60 seconds whenever a lookup would store and the previous
      measurement is older than 60 seconds.

Store format & fork safety:
    Append-only directory with one uniquely named, exclusively created
    (``O_CREAT | O_EXCL``) shard file per writing process (and per child after
    ``os.fork``). ``os.register_at_fork(after_in_child=...)`` resets module
    locks, stores, and writer state in forked children without acquiring
    inherited locks or closing/flushing parent descriptors. No cross-host file
    locks and no per-entry ``fsync``. Each record is framed with a 4-byte
    magic, 2-byte big-endian payload length, 8-byte SHA-256 tag over
    ``magic + length + payload``, and an ASCII payload. A truncated incomplete
    tail is ignored; any damaged record (bad magic, out-of-range length,
    checksum mismatch, malformed payload, or another record following a
    truncation) marks the entire shard unused so its entries are never
    returned. Readers build the index once per process and pick up other
    processes' appends when a lookup misses.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import re
import secrets
import socket
import stat
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

CACHE_DIR_ENV = "RTPIPELINE_DIGEST_CACHE_DIR"
CACHE_MODE_ENV = "RTPIPELINE_DIGEST_CACHE"

RACY_WINDOW_NS = 3_000_000_000
CLOCK_CALIBRATION_INTERVAL_NS = 60_000_000_000
CLOCK_STEP_THRESHOLD_NS = 500_000_000
DEFAULT_CHUNK_SIZE = 1024 * 1024

# Allowlist of filesystem types whose st_ctime is kernel- or server-maintained
# on every data write and metadata update (including utime / SETATTR mtime
# restores), so a same-size rewrite with restored mtime cannot keep the same key.
TRUSTED_CTIME_FILESYSTEMS: frozenset[str] = frozenset(
    {
        "ext2",   # Linux native FS; kernel advances ctime on writes, truncates, and utime.
        "ext3",   # Journaled ext2; kernel advances ctime on writes, truncates, and utime.
        "ext4",   # Linux native FS (ns timestamps); kernel advances ctime on writes and utime.
        "xfs",    # Linux native FS (ns timestamps); kernel advances ctime on writes and utime.
        "btrfs",  # Linux CoW FS (ns timestamps); kernel advances ctime on writes and utime.
        "tmpfs",  # Linux in-memory VFS (ns timestamps); kernel advances ctime on writes and utime.
        "zfs",    # OpenZFS POSIX FS (ns timestamps); advances ctime on writes and utime.
        "nfs",    # NFSv2/v3; server advances ctime independently of client mtime restores.
        "nfs4",   # NFSv4; server advances ctime independently of client mtime restores.
    }
)

_MOUNTINFO_PATH = "/proc/self/mountinfo"
_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")

_MAGIC = b"RDC1"
_HEADER_STRUCT = struct.Struct(">4sH8s")
_HEADER_SIZE = _HEADER_STRUCT.size  # 14 bytes
_MAX_PAYLOAD_LEN = 512
_SHARD_SUFFIX = ".dcache"

_SUPPORTED_ALGORITHMS: dict[str, int] = {
    "sha256": 64,
    "md5": 32,
    "sha1": 40,
    "sha512": 128,
}
_HEX_RE = re.compile(r"^[0-9a-f]+$")
_ENABLED_MODES = frozenset({"", "1", "on", "true", "yes"})

CacheKey = tuple[str, int, int, int, int, int]


def _time_ns() -> int:
    return time.time_ns()


def _monotonic_ns() -> int:
    return time.monotonic_ns()


def _unescape_mountinfo(text: str) -> str:
    return _OCTAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), text)


def _normalize_mount_path(path: str) -> str:
    norm = os.path.normpath(path)
    if norm.startswith("//") and not norm.startswith("///"):
        norm = "/" + norm.lstrip("/")
    return norm


def _mount_covers_path(mount_point: str, target_path: str) -> bool:
    if mount_point == "/":
        return target_path.startswith("/")
    norm_mp = mount_point.rstrip("/")
    if not norm_mp:
        return target_path.startswith("/")
    return target_path == norm_mp or target_path.startswith(norm_mp + "/")


def _read_mountinfo() -> str | None:
    try:
        with open(_MOUNTINFO_PATH, "r", encoding="utf-8", errors="surrogateescape") as handle:
            return handle.read()
    except OSError:
        return None


def _parse_mountinfo_fs_type(
    mountinfo_text: str,
    st_dev: int,
    target_path: str | None = None,
) -> str | None:
    """Return the filesystem type for ``st_dev`` from ``/proc/self/mountinfo`` text.

    Matches entries by ``major:minor``; among matching mounts covering
    ``target_path``, selects the longest mount-point prefix (breaking ties in
    favor of the later overmounted entry). If no matching ``major:minor`` entry
    covers ``target_path`` directly, falls back to the matching ``major:minor``
    type only when all entries for that ``major:minor`` agree on a single type.
    Returns ``None`` on no match or ambiguity (fail-closed).
    """
    if not (hasattr(os, "major") and hasattr(os, "minor")):
        return None
    target_dev = f"{os.major(st_dev)}:{os.minor(st_dev)}"
    resolved_target = _normalize_mount_path(target_path) if target_path is not None else None

    covering_fs_type: str | None = None
    covering_len = -1
    dev_fs_types: set[str] = set()

    for raw_line in mountinfo_text.splitlines():
        if not raw_line:
            continue
        fields = raw_line.split(" ")
        if len(fields) < 8:
            continue
        if fields[2] != target_dev:
            continue
        sep_idx = -1
        for idx in range(6, len(fields)):
            if fields[idx] == "-":
                sep_idx = idx
                break
        if sep_idx == -1 or sep_idx + 1 >= len(fields):
            continue
        fs_type = _unescape_mountinfo(fields[sep_idx + 1])
        if not fs_type:
            continue
        dev_fs_types.add(fs_type)

        if resolved_target is not None:
            mount_point = _normalize_mount_path(_unescape_mountinfo(fields[4]))
            if _mount_covers_path(mount_point, resolved_target):
                mp_len = len(mount_point)
                if mp_len >= covering_len:
                    covering_len = mp_len
                    covering_fs_type = fs_type

    if covering_fs_type is not None:
        return covering_fs_type
    if len(dev_fs_types) == 1:
        return next(iter(dev_fs_types))
    return None


def _stat_existing_cache_ancestor(directory: Path) -> tuple[Path, os.stat_result] | None:
    """Stat ``directory`` or its nearest existing ancestor without creating directories.

    Walks upward only on ``FileNotFoundError`` (``ENOENT``); any other
    ``OSError`` (e.g. ``ENOTDIR``, ``EACCES``) or an existing non-directory
    returns ``None``.
    """
    current = Path(os.path.realpath(directory))
    while True:
        try:
            st = os.stat(current)
        except FileNotFoundError:
            parent = current.parent
            if parent == current:
                return None
            current = parent
            continue
        except OSError:
            return None
        if not stat.S_ISDIR(st.st_mode):
            return None
        return current, st


def _detect_filesystem_type(existing_path: Path, st_dev: int) -> str | None:
    mountinfo_text = _read_mountinfo()
    if mountinfo_text is None:
        return None
    return _parse_mountinfo_fs_type(mountinfo_text, st_dev, os.path.realpath(existing_path))


def _new_hasher(algorithm: str):
    algo = algorithm.lower()
    if algo == "sha256":
        return hashlib.sha256()
    if algo == "md5":
        return hashlib.md5(usedforsecurity=False)
    if algo == "sha1":
        return hashlib.sha1(usedforsecurity=False)
    if algo == "sha512":
        return hashlib.sha512()
    raise ValueError(f"Unsupported digest algorithm: {algorithm!r}")


def _resolve_cache_dir() -> str | None:
    mode = os.environ.get(CACHE_MODE_ENV)
    if mode is not None and mode.strip().lower() not in _ENABLED_MODES:
        return None
    raw_dir = os.environ.get(CACHE_DIR_ENV, "").strip()
    if not raw_dir:
        return None
    return raw_dir


def cache_enabled() -> bool:
    """Return True when the digest cache is active and its filesystem is trusted."""
    raw_dir = _resolve_cache_dir()
    if raw_dir is None:
        return False
    return _get_store(raw_dir).cache_device() is not None


def cache_dir() -> Path | None:
    """Return the configured cache directory when enabled on a trusted filesystem, else ``None``."""
    raw_dir = _resolve_cache_dir()
    if raw_dir is None:
        return None
    if _get_store(raw_dir).cache_device() is None:
        return None
    return Path(raw_dir)


def _hash_stream(stream: BinaryIO, algorithm: str, chunk_size: int) -> tuple[str, int]:
    """Hash an open binary file to EOF, using one whole-file read for nonpositive sizes."""
    if chunk_size <= 0:
        chunk_size = -1
    hasher = _new_hasher(algorithm)
    total = 0
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        hasher.update(chunk)
    return hasher.hexdigest(), total


def _encode_record(key: CacheKey, digest_hex: str) -> bytes:
    algorithm, st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns = key
    payload = (
        f"{algorithm}\t{st_dev}\t{st_ino}\t{st_size}\t{st_mtime_ns}\t{st_ctime_ns}\t{digest_hex}\n"
    ).encode("ascii")
    if len(payload) > _MAX_PAYLOAD_LEN:
        raise ValueError("digest cache record payload exceeds maximum frame length")
    prefix = _MAGIC + struct.pack(">H", len(payload))
    tag = hashlib.sha256(prefix + payload).digest()[:8]
    return _HEADER_STRUCT.pack(_MAGIC, len(payload), tag) + payload


def _parse_payload(payload: bytes) -> tuple[CacheKey, str] | None:
    if not payload.endswith(b"\n"):
        return None
    try:
        text = payload[:-1].decode("ascii")
    except UnicodeDecodeError:
        return None
    parts = text.split("\t")
    if len(parts) != 7:
        return None
    algorithm, dev_s, ino_s, size_s, mtime_s, ctime_s, digest_hex = parts
    expected_len = _SUPPORTED_ALGORITHMS.get(algorithm)
    if expected_len is None:
        return None
    if len(digest_hex) != expected_len or _HEX_RE.fullmatch(digest_hex) is None:
        return None
    try:
        st_dev = int(dev_s, 10)
        st_ino = int(ino_s, 10)
        st_size = int(size_s, 10)
        st_mtime_ns = int(mtime_s, 10)
        st_ctime_ns = int(ctime_s, 10)
    except ValueError:
        return None
    if st_dev < 0 or st_ino < 0 or st_size < 0:
        return None
    return (algorithm, st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns), digest_hex


def _parse_records(data: bytes) -> tuple[list[tuple[CacheKey, str]], int, bool]:
    """Parse framed records from ``data``.

    Returns ``(entries, valid_end_offset, damaged)``.
    If ``damaged`` is True, the caller MUST treat the entire shard file as
    unusable and ignore all entries from it. If ``damaged`` is False and
    ``valid_end_offset < len(data)``, the trailing slice ``data[valid_end_offset:]``
    is a clean torn tail that is ignored while preserving preceding entries.
    """
    entries: list[tuple[CacheKey, str]] = []
    offset = 0
    total = len(data)
    while offset < total:
        remaining = total - offset
        if remaining < _HEADER_SIZE:
            rem = data[offset:total]
            if len(rem) < 4:
                if rem == _MAGIC[: len(rem)]:
                    return entries, offset, False
                return [], 0, True
            if rem[:4] != _MAGIC:
                return [], 0, True
            if len(rem) >= 6:
                payload_len = struct.unpack_from(">H", rem, 4)[0]
                if payload_len == 0 or payload_len > _MAX_PAYLOAD_LEN:
                    return [], 0, True
            return entries, offset, False

        magic, payload_len, tag = _HEADER_STRUCT.unpack_from(data, offset)
        if magic != _MAGIC or payload_len == 0 or payload_len > _MAX_PAYLOAD_LEN:
            return [], 0, True

        end = offset + _HEADER_SIZE + payload_len
        if end > total:
            # A genuine torn tail cannot have another record header after it.
            if _MAGIC in data[offset + 4 :]:
                return [], 0, True
            return entries, offset, False

        payload = data[offset + _HEADER_SIZE : end]
        expected_tag = hashlib.sha256(data[offset : offset + 6] + payload).digest()[:8]
        if tag != expected_tag:
            return [], 0, True

        parsed = _parse_payload(payload)
        if parsed is None:
            return [], 0, True
        entries.append(parsed)
        offset = end

    return entries, offset, False


def _is_racy(
    st_mtime_ns: int,
    st_ctime_ns: int,
    *,
    client_now_ns: int,
    fs_clock_delta_ns: int | None = None,
    window_ns: int = RACY_WINDOW_NS,
) -> bool:
    """Return True if a file's timestamps are too recent (or in the future) to cache safely.

    Always enforces ``client_now_ns - latest_ts_ns >= window_ns`` (one-sided,
    so a server clock ahead of the client makes the check strictly more
    conservative). When ``fs_clock_delta_ns`` is known for the target file's
    filesystem, also enforces ``(client_now_ns + fs_clock_delta_ns) - latest_ts_ns >= window_ns``
    (protecting against a server clock behind the client and coarse timestamp
    truncation).
    """
    latest_ts_ns = st_mtime_ns if st_mtime_ns >= st_ctime_ns else st_ctime_ns
    ref_ns = client_now_ns
    if fs_clock_delta_ns is not None:
        est_fs_now_ns = client_now_ns + fs_clock_delta_ns
        if est_fs_now_ns < ref_ns:
            ref_ns = est_fs_now_ns
    return (ref_ns - latest_ts_ns) < window_ns


@dataclass
class _ShardState:
    ino: int
    valid_offset: int
    last_seen_size: int
    last_seen_mtime_ns: int
    damaged: bool = False


class _DigestCacheStore:
    """Per-process cache store backed by append-only shard files in one directory."""

    def __init__(self, directory: Path, pid: int) -> None:
        self.directory = directory
        self.pid = pid
        self._lock = threading.RLock()
        self._fs_checked = False
        self._fs_trusted = False
        self._cache_dev: int | None = None
        self._fs_type: str | None = None
        self._loaded = False
        self._index: dict[CacheKey, str] = {}
        self._conflicted: set[CacheKey] = set()
        self._shards: dict[str, _ShardState] = {}
        self._writer_fd: int | None = None
        self._writer_name: str | None = None
        self._writer_dev: int | None = None
        self._fs_clock_delta_ns: int | None = None
        self._fs_clock_measured_at_ns: tuple[int, int] | None = None
        self._writer_disabled = False

    def _reset_in_child_no_lock(self) -> None:
        """Reset lock and state in a forked child without acquiring locks or closing parent fds."""
        self._lock = threading.RLock()
        self.pid = os.getpid()
        self._fs_checked = False
        self._fs_trusted = False
        self._cache_dev = None
        self._fs_type = None
        self._loaded = False
        self._index = {}
        self._conflicted = set()
        self._shards = {}
        self._writer_fd = None
        self._writer_name = None
        self._writer_dev = None
        self._fs_clock_delta_ns = None
        self._fs_clock_measured_at_ns = None
        self._writer_disabled = False

    def _ensure_fs_checked_locked(self) -> bool:
        if self._fs_checked:
            return self._fs_trusted
        self._fs_checked = True
        self._fs_trusted = False
        self._cache_dev = None
        self._fs_type = None

        probed = _stat_existing_cache_ancestor(self.directory)
        if probed is None:
            return False
        existing_path, st = probed
        fs_type = _detect_filesystem_type(existing_path, st.st_dev)
        self._fs_type = fs_type
        if fs_type is None or fs_type not in TRUSTED_CTIME_FILESYSTEMS:
            return False
        self._cache_dev = int(st.st_dev)
        self._fs_trusted = True
        return True

    def cache_device(self) -> int | None:
        """Return the trusted cache folder's ``st_dev``, or ``None`` if caching is disabled."""
        with self._lock:
            if not self._ensure_fs_checked_locked():
                return None
            return self._cache_dev

    def close(self) -> None:
        with self._lock:
            self._close_writer_locked()

    def _close_writer_locked(self) -> None:
        fd = self._writer_fd
        self._writer_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def _merge_entries_locked(self, entries: list[tuple[CacheKey, str]]) -> None:
        for key, digest_hex in entries:
            if key in self._conflicted:
                continue
            existing = self._index.get(key)
            if existing is None:
                self._index[key] = digest_hex
            elif existing != digest_hex:
                self._index.pop(key, None)
                self._conflicted.add(key)

    def _rebuild_index_locked(self) -> None:
        """Rebuild the in-memory index from all currently undamaged shards."""
        self._index.clear()
        self._conflicted.clear()
        new_shards: dict[str, _ShardState] = {}
        for name, state in list(self._shards.items()):
            if state.damaged:
                new_shards[name] = state
                continue
            path = self.directory / name
            try:
                with open(path, "rb") as handle:
                    st = os.fstat(handle.fileno())
                    data = handle.read()
            except OSError:
                continue
            entries, valid_end, damaged = _parse_records(data)
            if damaged:
                new_shards[name] = _ShardState(
                    ino=st.st_ino,
                    valid_offset=0,
                    last_seen_size=st.st_size,
                    last_seen_mtime_ns=st.st_mtime_ns,
                    damaged=True,
                )
            else:
                self._merge_entries_locked(entries)
                new_shards[name] = _ShardState(
                    ino=st.st_ino,
                    valid_offset=valid_end,
                    last_seen_size=st.st_size,
                    last_seen_mtime_ns=st.st_mtime_ns,
                    damaged=False,
                )
        self._shards = new_shards

    def _scan_shards_locked(self, *, skip_self_writer: bool) -> None:
        try:
            with os.scandir(self.directory) as it:
                dir_entries = [
                    entry
                    for entry in it
                    if entry.name.endswith(_SHARD_SUFFIX)
                ]
        except OSError:
            return

        need_rebuild = False
        for entry in dir_entries:
            name = entry.name
            if skip_self_writer and name == self._writer_name:
                continue
            prev = self._shards.get(name)
            if prev is not None and prev.damaged:
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue

            if (
                prev is not None
                and st.st_ino == prev.ino
                and st.st_size == prev.last_seen_size
                and st.st_mtime_ns == prev.last_seen_mtime_ns
            ):
                continue

            start_offset = 0
            had_prior_entries = False
            if (
                prev is not None
                and st.st_ino == prev.ino
                and st.st_size > prev.valid_offset
                and (
                    st.st_size > prev.last_seen_size
                    or prev.valid_offset < prev.last_seen_size
                )
            ):
                start_offset = prev.valid_offset
                had_prior_entries = prev.valid_offset > 0
            elif prev is not None and prev.valid_offset > 0:
                # Size did not grow (e.g. in-place modification with mtime change or truncation):
                # re-validate the entire shard from offset 0.
                had_prior_entries = True

            try:
                with open(entry.path, "rb") as handle:
                    fst = os.fstat(handle.fileno())
                    if not stat.S_ISREG(fst.st_mode):
                        continue
                    if start_offset > 0:
                        if fst.st_ino != prev.ino or fst.st_size < start_offset:
                            start_offset = 0
                            had_prior_entries = True
                        else:
                            handle.seek(start_offset)
                    data = handle.read()
            except OSError:
                continue

            entries, valid_end_rel, damaged = _parse_records(data)
            if damaged:
                self._shards[name] = _ShardState(
                    ino=fst.st_ino,
                    valid_offset=0,
                    last_seen_size=fst.st_size,
                    last_seen_mtime_ns=fst.st_mtime_ns,
                    damaged=True,
                )
                if had_prior_entries:
                    need_rebuild = True
                continue

            if prev is not None and start_offset == 0 and prev.valid_offset > 0:
                # Shard was replaced or shrunk; rebuild so stale entries cannot linger.
                self._shards[name] = _ShardState(
                    ino=fst.st_ino,
                    valid_offset=valid_end_rel,
                    last_seen_size=fst.st_size,
                    last_seen_mtime_ns=fst.st_mtime_ns,
                    damaged=False,
                )
                need_rebuild = True
                continue

            self._merge_entries_locked(entries)
            self._shards[name] = _ShardState(
                ino=fst.st_ino,
                valid_offset=start_offset + valid_end_rel,
                last_seen_size=fst.st_size,
                last_seen_mtime_ns=fst.st_mtime_ns,
                damaged=False,
            )

        if need_rebuild:
            self._rebuild_index_locked()

    def lookup(self, key: CacheKey) -> str | None:
        with self._lock:
            if not self._ensure_fs_checked_locked() or key[1] != self._cache_dev:
                return None
            if not self._loaded:
                self._loaded = True
                self._scan_shards_locked(skip_self_writer=False)
                if key in self._conflicted:
                    return None
                return self._index.get(key)

            if key in self._conflicted:
                return None
            hit = self._index.get(key)
            if hit is not None:
                return hit

            # Miss: pick up any new shards or appends from other processes.
            self._scan_shards_locked(skip_self_writer=True)
            if key in self._conflicted:
                return None
            return self._index.get(key)

    def _clock_offset_is_stale_locked(self, wall_now_ns: int) -> bool:
        if self._fs_clock_measured_at_ns is None:
            return True
        measured_wall_ns, measured_mono_ns = self._fs_clock_measured_at_ns
        elapsed_mono_ns = _monotonic_ns() - measured_mono_ns
        elapsed_wall_ns = wall_now_ns - measured_wall_ns
        return (elapsed_mono_ns >= CLOCK_CALIBRATION_INTERVAL_NS
                or abs(elapsed_wall_ns - elapsed_mono_ns) > CLOCK_STEP_THRESHOLD_NS)

    def _measure_clock_offset_locked(self) -> bool:
        if not self._ensure_fs_checked_locked() or self._cache_dev is None:
            return False
        host = re.sub(r"[^A-Za-z0-9._-]", "_", socket.gethostname() or "host")[:32]
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_CLOEXEC", 0)
        for _ in range(8):
            name = f".clockprobe-{host}-{self.pid}-{time.time_ns()}-{secrets.token_hex(6)}.tmp"
            path = self.directory / name
            try:
                fd = os.open(path, flags, 0o600)
            except FileExistsError:
                continue
            except OSError:
                self._fs_clock_delta_ns = None
                self._fs_clock_measured_at_ns = (_time_ns(), _monotonic_ns())
                return False
            measured_at = (_time_ns(), _monotonic_ns())
            try:
                ps = os.fstat(fd)
            except OSError:
                self._fs_clock_delta_ns = None
                self._fs_clock_measured_at_ns = (_time_ns(), _monotonic_ns())
                return False
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if int(ps.st_dev) != self._cache_dev:
                self._fs_clock_delta_ns = None
                self._fs_clock_measured_at_ns = (_time_ns(), _monotonic_ns())
                self._close_writer_locked()
                self._writer_name = None
                self._writer_disabled = True
                return False
            fs_ts_ns = ps.st_mtime_ns if ps.st_mtime_ns <= ps.st_ctime_ns else ps.st_ctime_ns
            self._fs_clock_delta_ns = fs_ts_ns - measured_at[0]
            self._fs_clock_measured_at_ns = measured_at
            return True
        self._fs_clock_delta_ns = None
        self._fs_clock_measured_at_ns = (_time_ns(), _monotonic_ns())
        return False

    def _ensure_writer_locked(self) -> bool:
        if self._writer_fd is not None:
            return True
        if self._writer_disabled:
            return False
        if not self._ensure_fs_checked_locked() or self._cache_dev is None:
            return False
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False

        host = re.sub(r"[^A-Za-z0-9._-]", "_", socket.gethostname() or "host")[:32]
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        for _ in range(8):
            name = f"shard-{host}-{self.pid}-{time.time_ns()}-{secrets.token_hex(6)}{_SHARD_SUFFIX}"
            path = self.directory / name
            try:
                fd = os.open(path, flags, 0o644)
            except FileExistsError:
                continue
            except OSError:
                return False
            measured_at = (_time_ns(), _monotonic_ns())
            try:
                ws = os.fstat(fd)
            except OSError:
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    os.unlink(path)
                except OSError:
                    pass
                return False
            if int(ws.st_dev) != self._cache_dev:
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    os.unlink(path)
                except OSError:
                    pass
                self._writer_disabled = True
                return False
            self._writer_fd = fd
            self._writer_name = name
            self._writer_dev = int(ws.st_dev)
            fs_ts_ns = ws.st_mtime_ns if ws.st_mtime_ns <= ws.st_ctime_ns else ws.st_ctime_ns
            self._fs_clock_delta_ns = fs_ts_ns - measured_at[0]
            self._fs_clock_measured_at_ns = measured_at
            self._shards[name] = _ShardState(
                ino=ws.st_ino,
                valid_offset=0,
                last_seen_size=0,
                last_seen_mtime_ns=ws.st_mtime_ns,
                damaged=False,
            )
            return True
        return False

    def maybe_store(
        self,
        key: CacheKey,
        digest_hex: str,
        st: os.stat_result,
        *,
        client_now_ns: int,
    ) -> bool:
        # Fast client-clock racy filter before touching the cache directory.
        if _is_racy(st.st_mtime_ns, st.st_ctime_ns, client_now_ns=client_now_ns):
            return False

        with self._lock:
            if not self._ensure_fs_checked_locked():
                return False
            if int(st.st_dev) != self._cache_dev or key[1] != self._cache_dev:
                return False
            if key in self._conflicted:
                return False
            existing = self._index.get(key)
            if existing is not None:
                if existing != digest_hex:
                    self._index.pop(key, None)
                    self._conflicted.add(key)
                return False

            just_opened = self._writer_fd is None
            if not self._ensure_writer_locked():
                return False

            wall_now_ns = _time_ns()
            if not just_opened and self._clock_offset_is_stale_locked(wall_now_ns):
                if not self._measure_clock_offset_locked():
                    return False
                wall_now_ns = _time_ns()

            if self._fs_clock_delta_ns is None or int(st.st_dev) != self._writer_dev:
                return False

            # Same-filesystem conservative check using server-stamped creation time.
            # After a backward wall-clock step, the read timestamps can be newer.
            if _is_racy(
                st.st_mtime_ns,
                st.st_ctime_ns,
                client_now_ns=min(client_now_ns, wall_now_ns),
                fs_clock_delta_ns=self._fs_clock_delta_ns,
            ):
                return False

            frame = _encode_record(key, digest_hex)
            fd = self._writer_fd
            assert fd is not None
            try:
                view = memoryview(frame)
                written = 0
                while written < len(frame):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write to digest cache shard")
                    written += n
            except OSError:
                # Never append again to a shard that may now end with a partial frame.
                self._close_writer_locked()
                self._writer_name = None
                self._writer_disabled = True
                return False

            self._index[key] = digest_hex
            state = self._shards.get(self._writer_name or "")
            if state is not None:
                state.valid_offset += len(frame)
                state.last_seen_size += len(frame)
            return True


_STORES_LOCK = threading.Lock()
_STORES: dict[tuple[int, str], _DigestCacheStore] = {}


def _reset_after_fork_in_child() -> None:
    """Reset locks, store registry, and writer state in a forked child.

    Never acquires inherited locks (which may be held by vanished parent
    threads) and never closes or flushes inherited parent file descriptors.
    """
    global _STORES_LOCK, _STORES
    old_stores = list(_STORES.values())
    _STORES_LOCK = threading.Lock()
    _STORES = {}
    for store in old_stores:
        store._reset_in_child_no_lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork_in_child)


def _get_store(raw_dir: str) -> _DigestCacheStore:
    pid = os.getpid()
    norm_dir = os.path.abspath(raw_dir)
    store_key = (pid, norm_dir)
    with _STORES_LOCK:
        stale_keys = [k for k in _STORES if k[0] != pid]
        for k in stale_keys:
            old = _STORES.pop(k)
            old._reset_in_child_no_lock()
        store = _STORES.get(store_key)
        if store is None:
            store = _DigestCacheStore(Path(norm_dir), pid)
            _STORES[store_key] = store
        return store


def reset_process_cache() -> None:
    """Close and discard all in-process cache store handles."""
    with _STORES_LOCK:
        stores = list(_STORES.values())
        _STORES.clear()
    for store in stores:
        store.close()


atexit.register(reset_process_cache)


def _hash_file_uncached(
    path: str | os.PathLike[str],
    *,
    algorithm: str,
    chunk_size: int,
) -> str:
    with open(path, "rb") as stream:
        digest_hex, _ = _hash_stream(stream, algorithm, chunk_size)
    return digest_hex


def file_digest(
    path: str | os.PathLike[str],
    *,
    algorithm: str = "sha256",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Return the hex digest of ``path``, using the opt-in file-identity cache when enabled."""
    algo = algorithm.lower()
    if algo not in _SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported digest algorithm: {algorithm!r}")

    raw_dir = _resolve_cache_dir()
    if raw_dir is None:
        return _hash_file_uncached(path, algorithm=algo, chunk_size=chunk_size)

    store = _get_store(raw_dir)
    cache_dev = store.cache_device()
    if cache_dev is None:
        return _hash_file_uncached(path, algorithm=algo, chunk_size=chunk_size)

    with open(path, "rb") as stream:
        try:
            st_before = os.fstat(stream.fileno())
        except OSError:
            digest_hex, _ = _hash_stream(stream, algo, chunk_size)
            return digest_hex

        if not stat.S_ISREG(st_before.st_mode) or int(st_before.st_dev) != cache_dev:
            digest_hex, _ = _hash_stream(stream, algo, chunk_size)
            return digest_hex

        key: CacheKey = (
            algo,
            int(st_before.st_dev),
            int(st_before.st_ino),
            int(st_before.st_size),
            int(st_before.st_mtime_ns),
            int(st_before.st_ctime_ns),
        )
        cached = store.lookup(key)
        if cached is not None:
            return cached

        t_before_ns = _time_ns()
        digest_hex, bytes_read = _hash_stream(stream, algo, chunk_size)
        t_after_ns = _time_ns()

        try:
            st_after = os.fstat(stream.fileno())
        except OSError:
            return digest_hex

        if (
            bytes_read == st_before.st_size
            and stat.S_ISREG(st_after.st_mode)
            and st_after.st_dev == st_before.st_dev
            and st_after.st_ino == st_before.st_ino
            and st_after.st_size == st_before.st_size
            and st_after.st_mtime_ns == st_before.st_mtime_ns
            and st_after.st_ctime_ns == st_before.st_ctime_ns
        ):
            client_now_ns = t_before_ns if t_before_ns <= t_after_ns else t_after_ns
            store.maybe_store(key, digest_hex, st_before, client_now_ns=client_now_ns)

        return digest_hex


def file_sha256(
    path: str | os.PathLike[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Compute SHA-256 hex digest of ``path`` through the opt-in digest cache."""
    return file_digest(path, algorithm="sha256", chunk_size=chunk_size)


def file_md5(
    path: str | os.PathLike[str],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Compute MD5 hex digest of ``path`` through the opt-in digest cache."""
    return file_digest(path, algorithm="md5", chunk_size=chunk_size)
