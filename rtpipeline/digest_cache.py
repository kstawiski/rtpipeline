"""Opt-in content-digest cache keyed by file identity.

Off by default. Enable by setting ``RTPIPELINE_DIGEST_CACHE_DIR`` to a writable
directory. Disable unconditionally (even when the directory variable is set) by
setting ``RTPIPELINE_DIGEST_CACHE=off``. Neither variable is recorded in any
binding, receipt, or provenance artifact.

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
      timestamp granularity (e.g. 1-second truncation): when the target file
      lives on the same filesystem (``st_dev``) as ``RTPIPELINE_DIGEST_CACHE_DIR``,
      creating this process's exclusive shard file via ``O_CREAT | O_EXCL``
      issues a synchronous server-side metadata creation whose ``fstat``
      timestamps give an upper-bounded clock offset
      ``delta = min(ws.st_mtime_ns, ws.st_ctime_ns) - cli_after_ns``. Comparing
      against ``ref_ns = min(cli_now_ns, cli_now_ns + delta)`` keeps the check
      at least as conservative as the server clock in both directions.

Store format:
    Append-only directory with one uniquely named, exclusively created
    (``O_CREAT | O_EXCL``) shard file per writing process (and per child after
    ``os.fork``). No cross-host file locks and no per-entry ``fsync``. Each
    record is framed with a 4-byte magic, 2-byte big-endian payload length,
    8-byte SHA-256 tag over ``magic + length + payload``, and an ASCII payload.
    A truncated incomplete tail is ignored; any damaged record (bad magic,
    out-of-range length, checksum mismatch, malformed payload, or another record
    following a truncation) marks the entire shard unused so its entries are
    never returned. Readers build the index once per process and pick up other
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
DEFAULT_CHUNK_SIZE = 1024 * 1024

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
    """Return True when the digest cache is active in the current environment."""
    return _resolve_cache_dir() is not None


def cache_dir() -> Path | None:
    """Return the configured cache directory when enabled, else ``None``."""
    resolved = _resolve_cache_dir()
    return Path(resolved) if resolved is not None else None


def _hash_stream(stream: BinaryIO, algorithm: str, chunk_size: int) -> tuple[str, int]:
    """Stream-hash an open binary file object to EOF, returning ``(hexdigest, bytes_read)``."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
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
        self._loaded = False
        self._index: dict[CacheKey, str] = {}
        self._conflicted: set[CacheKey] = set()
        self._shards: dict[str, _ShardState] = {}
        self._writer_fd: int | None = None
        self._writer_name: str | None = None
        self._writer_dev: int | None = None
        self._fs_clock_delta_ns: int | None = None
        self._writer_disabled = False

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

    def _ensure_writer_locked(self) -> bool:
        if self._writer_fd is not None:
            return True
        if self._writer_disabled:
            return False
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            return False

        host = re.sub(r"[^A-Za-z0-9._-]", "_", socket.gethostname() or "host")[:32]
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND | getattr(os, "O_CLOEXEC", 0)
        for _ in range(8):
            name = f"shard-{host}-{self.pid}-{_time_ns()}-{secrets.token_hex(6)}{_SHARD_SUFFIX}"
            path = self.directory / name
            try:
                fd = os.open(path, flags, 0o644)
            except FileExistsError:
                continue
            except OSError:
                return False
            cli_after_ns = _time_ns()
            try:
                ws = os.fstat(fd)
            except OSError:
                try:
                    os.close(fd)
                except OSError:
                    pass
                return False
            self._writer_fd = fd
            self._writer_name = name
            self._writer_dev = ws.st_dev
            fs_ts_ns = ws.st_mtime_ns if ws.st_mtime_ns <= ws.st_ctime_ns else ws.st_ctime_ns
            self._fs_clock_delta_ns = fs_ts_ns - cli_after_ns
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
            if key in self._conflicted:
                return False
            existing = self._index.get(key)
            if existing is not None:
                if existing != digest_hex:
                    self._index.pop(key, None)
                    self._conflicted.add(key)
                return False

            if not self._ensure_writer_locked():
                return False

            # Same-filesystem conservative check using server-stamped creation time.
            fs_delta = self._fs_clock_delta_ns if st.st_dev == self._writer_dev else None
            if _is_racy(
                st.st_mtime_ns,
                st.st_ctime_ns,
                client_now_ns=client_now_ns,
                fs_clock_delta_ns=fs_delta,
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


def _get_store(raw_dir: str) -> _DigestCacheStore:
    pid = os.getpid()
    norm_dir = os.path.abspath(raw_dir)
    store_key = (pid, norm_dir)
    with _STORES_LOCK:
        # Clean up any stores inherited across os.fork() from a parent PID.
        stale_keys = [k for k in _STORES if k[0] != pid]
        for k in stale_keys:
            old = _STORES.pop(k)
            old.close()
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
    with open(path, "rb") as stream:
        try:
            st_before = os.fstat(stream.fileno())
        except OSError:
            digest_hex, _ = _hash_stream(stream, algo, chunk_size)
            return digest_hex

        if not stat.S_ISREG(st_before.st_mode):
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
