"""Tests for rtpipeline.digest_cache."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import select
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Callable

import pytest

from rtpipeline import digest_cache

_INITIAL_CACHE_DIR_ENV = os.environ.get(digest_cache.CACHE_DIR_ENV)
_INITIAL_CACHE_MODE_ENV = os.environ.get(digest_cache.CACHE_MODE_ENV)


def _direct_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _direct_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def _read_proc_self_io() -> dict[str, int]:
    result: dict[str, int] = {}
    for line in Path("/proc/self/io").read_text(encoding="utf-8").splitlines():
        key, value = line.split(":", 1)
        result[key.strip()] = int(value.strip())
    return result


class _ReadCounter:
    """Wrap digest_cache._hash_stream to count content-reading calls and bytes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls = 0
        self.bytes_read = 0
        orig = digest_cache._hash_stream

        def counting(stream, algorithm: str, chunk_size: int):
            self.calls += 1
            digest, nbytes = orig(stream, algorithm, chunk_size)
            self.bytes_read += nbytes
            return digest, nbytes

        monkeypatch.setattr(digest_cache, "_hash_stream", counting)


@pytest.fixture(autouse=True)
def _clean_cache_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if getattr(request.function, "_skip_clean_cache_env", False):
        digest_cache.reset_process_cache()
        yield
        digest_cache.reset_process_cache()
        return
    monkeypatch.delenv(digest_cache.CACHE_DIR_ENV, raising=False)
    monkeypatch.delenv(digest_cache.CACHE_MODE_ENV, raising=False)
    digest_cache.reset_process_cache()
    yield
    digest_cache.reset_process_cache()


@pytest.fixture(scope="module")
def aged_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Create dedicated files whose age is supplied by the test clock."""
    root = tmp_path_factory.mktemp("digest_cache_aged")
    files: dict[str, Path] = {}

    # 2 MiB file for hit & /proc/self/io verification
    big = root / "big_2mib.bin"
    big.write_bytes(os.urandom(2 * 1024 * 1024))
    files["big"] = big

    # Mutation targets (each test gets its own dedicated aged file)
    for name, content in (
        ("mut_same_size", b"AAAA" * 1024),
        ("mut_utime", b"BBBB" * 1024),
        ("mut_rename", b"CCCC" * 1024),
        ("mut_truncate", b"DDDD" * 1024),
        ("mut_hardlink", b"EEEE" * 1024),
        ("mut_mid_read", b"MID0" * 1024),
        ("symlink_target_a", b"SYMA" * 512),
        ("symlink_target_b", b"SYMB" * 512),
        ("forced_off", b"OFF0" * 4096),
        ("off_default", b"DEF0" * 4096),
        ("cross_algo", b"ALGO" * 2048),
    ):
        p = root / f"{name}.bin"
        p.write_bytes(content)
        files[name] = p

    # Second hard link created before aging so both share the exact aged inode
    hl_second = root / "mut_hardlink_link2.bin"
    os.link(files["mut_hardlink"], hl_second)
    files["mut_hardlink_link2"] = hl_second

    # Symlink pointing to target A
    sym = root / "symlink_to_a.bin"
    sym.symlink_to(files["symlink_target_a"])
    files["symlink"] = sym

    # Files for torn-tail and damaged-middle shard tests (5 distinct files)
    for i in range(5):
        p = root / f"shard_item_{i}.bin"
        p.write_bytes(f"shard-payload-{i}-".encode("ascii") * 256)
        files[f"shard_{i}"] = p

    return files


@pytest.fixture(scope="module")
def concurrency_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[Path, str]:
    root = tmp_path_factory.mktemp("digest_cache_concurrent")
    expected = {}
    for i in range(2000):
        path = root / f"f_{i:04d}.bin"
        content = f"file-{i:04d}:".encode("ascii") + bytes([i % 251]) * 1024
        path.write_bytes(content)
        expected[path] = hashlib.sha256(content).hexdigest()
    return expected


def _model_trusted_mount(monkeypatch, root):
    mountinfo = _make_mountinfo_for_device(root.stat().st_dev, "ext4")
    monkeypatch.setattr(digest_cache, "_read_mountinfo", lambda: mountinfo)


@pytest.fixture
def trusted_mount(tmp_path, monkeypatch):
    _model_trusted_mount(monkeypatch, tmp_path)


def _model_cache_clock(monkeypatch, root, now_ns):
    """Give this cache's shard creation and clock probes the same clock as its client."""
    open_fd, close_fd, fstat = os.open, os.close, os.fstat
    created_fds = set()

    def open_with_clock(path, flags, *args, **kwargs):
        fd = open_fd(path, flags, *args, **kwargs)
        if flags & os.O_EXCL and isinstance(path, (str, os.PathLike)):
            path = Path(path)
            if path.is_relative_to(root) and (
                path.suffix == ".dcache" or path.name.startswith(".clockprobe-")
            ):
                created_fds.add(fd)
        return fd

    def close_with_clock(fd):
        created_fds.discard(fd)
        return close_fd(fd)

    def clocked_fstat(fd):
        st = fstat(fd)
        if fd in created_fds:
            timestamp = now_ns()
            return _clone_stat_result(st, st_mtime_ns=timestamp, st_ctime_ns=timestamp)
        return st

    monkeypatch.setattr(digest_cache, "_time_ns", now_ns)
    monkeypatch.setattr(digest_cache, "_monotonic_ns", now_ns)
    monkeypatch.setattr(os, "open", open_with_clock)
    monkeypatch.setattr(os, "close", close_with_clock)
    monkeypatch.setattr(os, "fstat", clocked_fstat)


@pytest.fixture
def aged_clock(tmp_path, monkeypatch):
    # Anchor to this filesystem's timestamp. The larger offset also covers
    # files created just before the first hash, including on coarse clocks.
    now = tmp_path.stat().st_ctime_ns + 2 * digest_cache.RACY_WINDOW_NS
    _model_cache_clock(monkeypatch, tmp_path, lambda: now)


def _model_changed_ctime(monkeypatch, original_stat):
    """Model a trusted filesystem advancing ctime even on a coarse real mount."""
    fstat = os.fstat

    def changed_fstat(fd):
        st = fstat(fd)
        if (st.st_dev, st.st_ino) == (original_stat.st_dev, original_stat.st_ino):
            ctime = max(st.st_ctime_ns, original_stat.st_ctime_ns + 1)
            return _clone_stat_result(st, st_ctime_ns=ctime)
        return st

    monkeypatch.setattr(os, "fstat", changed_fstat)


# ---------------------------------------------------------------------------
# 1. Cache hit matches byte digest and reads zero file content
# ---------------------------------------------------------------------------



@pytest.mark.usefixtures("aged_clock")
def test_real_temp_filesystem_follows_cache_policy(aged_workspace, tmp_path, monkeypatch):
    st_dev = tmp_path.stat().st_dev
    filesystem = digest_cache._detect_filesystem_type(tmp_path, st_dev)
    trusted = filesystem in digest_cache.TRUSTED_CTIME_FILESYSTEMS
    cache_dir = tmp_path / "real_cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    target = aged_workspace["big"]
    expected = _direct_sha256(target)
    counter = _ReadCounter(monkeypatch)
    assert digest_cache.cache_enabled() is trusted
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == (1 if trusted else 2), filesystem
    assert bool(list(cache_dir.glob("*.dcache"))) is trusted


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_hit_matches_bytes_and_reads_no_content(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = aged_workspace["big"]
    expected = _direct_sha256(target)

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    counter = _ReadCounter(monkeypatch)
    # First call: miss, reads 2 MiB and stores record
    first = digest_cache.file_sha256(target)
    assert first == expected
    assert counter.calls == 1
    assert counter.bytes_read == 2 * 1024 * 1024

    # Second call in same process: hit, zero reads through wrapper AND /proc/self/io
    io_before = _read_proc_self_io()
    second = digest_cache.file_sha256(target, chunk_size=4096)  # chunking-independent
    io_after = _read_proc_self_io()
    assert second == expected
    assert counter.calls == 1
    assert counter.bytes_read == 2 * 1024 * 1024
    # /proc/self/io read itself is ~100 bytes; 2 MiB file content was never read
    assert (io_after["rchar"] - io_before["rchar"]) < 4096

    # Third call from a fresh process-local index (simulates next process startup)
    digest_cache.reset_process_cache()
    mountinfo_size = len(Path("/proc/self/mountinfo").read_bytes())
    io_before_reload = _read_proc_self_io()
    third = digest_cache.file_sha256(target)
    io_after_reload = _read_proc_self_io()
    assert third == expected
    assert counter.calls == 1  # still never read file content
    # Reading /proc/self/mountinfo once + the single ~148-byte shard is << 2 MiB target file
    reload_rchar = io_after_reload["rchar"] - io_before_reload["rchar"]
    assert reload_rchar < mountinfo_size + 16384
    assert reload_rchar < (2 * 1024 * 1024) // 4


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_symlink_and_algorithm_key_isolation(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)

    # Different algorithms on the same file do not collide
    p = aged_workspace["cross_algo"]
    sha = digest_cache.file_sha256(p)
    md5 = digest_cache.file_md5(p)
    assert sha == _direct_sha256(p)
    assert md5 == _direct_md5(p)
    assert counter.calls == 2
    assert digest_cache.file_sha256(p) == sha
    assert digest_cache.file_md5(p) == md5
    assert counter.calls == 2

    # Symlink resolves to target inode and hits when target is already cached;
    # repointing the symlink misses and hashes the new target.
    target_a = aged_workspace["symlink_target_a"]
    target_b = aged_workspace["symlink_target_b"]
    sym = aged_workspace["symlink"]
    expected_a = _direct_sha256(target_a)
    expected_b = _direct_sha256(target_b)

    assert digest_cache.file_sha256(target_a) == expected_a
    calls_after_a = counter.calls
    assert digest_cache.file_sha256(sym) == expected_a
    assert counter.calls == calls_after_a  # hit through symlink

    sym.unlink()
    sym.symlink_to(target_b)
    assert digest_cache.file_sha256(sym) == expected_b
    assert counter.calls == calls_after_a + 1


# ---------------------------------------------------------------------------
# 2. Every kind of file change is a cache miss
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_change_same_size_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = aged_workspace["mut_same_size"]
    orig_st = p.stat()
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    old_digest = _direct_sha256(p)
    assert digest_cache.file_sha256(p) == old_digest
    assert digest_cache.file_sha256(p) == old_digest
    assert counter.calls == 1

    new_bytes = b"ZZZZ" * 1024
    assert len(new_bytes) == p.stat().st_size
    with open(p, "r+b") as handle:
        handle.seek(0)
        handle.write(new_bytes)

    _model_changed_ctime(monkeypatch, orig_st)
    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert new_digest != old_digest
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_change_with_restored_mtime_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = aged_workspace["mut_utime"]
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    orig_st = p.stat()
    old_digest = _direct_sha256(p)
    assert digest_cache.file_sha256(p) == old_digest
    assert digest_cache.file_sha256(p) == old_digest
    assert counter.calls == 1

    new_bytes = b"YYYY" * 1024
    assert len(new_bytes) == orig_st.st_size
    with open(p, "r+b") as handle:
        handle.seek(0)
        handle.write(new_bytes)
    os.utime(p, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    _model_changed_ctime(monkeypatch, orig_st)
    with p.open("rb") as handle:
        mod_st = os.fstat(handle.fileno())
    assert mod_st.st_ino == orig_st.st_ino
    assert mod_st.st_size == orig_st.st_size
    assert mod_st.st_mtime_ns == orig_st.st_mtime_ns
    assert mod_st.st_ctime_ns > orig_st.st_ctime_ns

    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_replace_by_rename_new_inode_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = aged_workspace["mut_rename"]
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    orig_st = p.stat()
    old_digest = _direct_sha256(p)
    assert digest_cache.file_sha256(p) == old_digest
    assert digest_cache.file_sha256(p) == old_digest
    assert counter.calls == 1

    replacement = p.with_name(p.name + ".replacement")
    new_bytes = b"XXXX" * 1024
    replacement.write_bytes(new_bytes)
    os.utime(replacement, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    os.replace(replacement, p)

    assert p.stat().st_ino != orig_st.st_ino
    assert p.stat().st_size == orig_st.st_size
    assert p.stat().st_mtime_ns == orig_st.st_mtime_ns

    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_truncate_and_rewrite_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = aged_workspace["mut_truncate"]
    orig_st = p.stat()
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    old_digest = _direct_sha256(p)
    assert digest_cache.file_sha256(p) == old_digest
    assert digest_cache.file_sha256(p) == old_digest
    assert counter.calls == 1

    new_bytes = b"WWWW" * 1024
    p.write_bytes(new_bytes)  # O_TRUNC + write same size
    _model_changed_ctime(monkeypatch, orig_st)
    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_change_through_second_hard_link_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = aged_workspace["mut_hardlink"]
    p2 = aged_workspace["mut_hardlink_link2"]
    orig_st = p2.stat()

    def open_hardlink(path, *args, **kwargs):
        # Model a single client inode for the two names. FUSE can expose
        # separate client inodes and page caches even for real hard links.
        return open(p2 if path == p1 else path, *args, **kwargs)

    monkeypatch.setattr(digest_cache, "open", open_hardlink, raising=False)
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    old_digest = _direct_sha256(p1)
    assert digest_cache.file_sha256(p1) == old_digest
    assert counter.calls == 1
    # Reading via the second hard link reuses the inode's cached digest
    assert digest_cache.file_sha256(p2) == old_digest
    assert counter.calls == 1

    # Mutate through the second hard link (same size, even restoring mtime)
    new_bytes = b"VVVV" * 1024
    with open(p2, "r+b") as handle:
        handle.seek(0)
        handle.write(new_bytes)
    os.utime(p2, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    _model_changed_ctime(monkeypatch, orig_st)

    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p1) == new_digest
    assert counter.calls == 2


# ---------------------------------------------------------------------------
# 3. Racy rule & NFS clock skew conservatism
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("trusted_mount")
def test_racy_rule_wall_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)

    fresh = tmp_path / "fresh.bin"
    fresh.write_bytes(b"fresh-content" * 100)
    expected = _direct_sha256(fresh)
    st = fresh.stat()
    now = max(st.st_mtime_ns, st.st_ctime_ns)
    _model_cache_clock(monkeypatch, tmp_path, lambda: now)

    # Within the 3 s racy window: returns right digest, must NOT store
    assert digest_cache.file_sha256(fresh) == expected
    assert counter.calls == 1
    assert digest_cache.file_sha256(fresh) == expected
    assert counter.calls == 2  # still a miss because previous call did not store

    # Advance past the racy window: now it stores and the subsequent call hits.
    now += digest_cache.RACY_WINDOW_NS + 1
    assert digest_cache.file_sha256(fresh) == expected
    assert counter.calls == 3
    assert digest_cache.file_sha256(fresh) == expected
    assert counter.calls == 3  # cache hit


def test_racy_rule_nfs_clock_skew_is_always_conservative() -> None:
    now = 1_800_000_000_000_000_000  # arbitrary epoch ns
    sec = 1_000_000_000

    # Zero skew: < 3 s is racy, >= 3 s is cacheable
    assert digest_cache._is_racy(now - 2 * sec, now - 2 * sec, client_now_ns=now) is True
    assert digest_cache._is_racy(now - 4 * sec, now - 1 * sec, client_now_ns=now) is True  # recent ctime
    assert digest_cache._is_racy(now - 1 * sec, now - 4 * sec, client_now_ns=now) is True  # recent mtime
    assert digest_cache._is_racy(now - 3 * sec, now - 3 * sec, client_now_ns=now) is False

    # Server clock AHEAD of client by +5 s (timestamps in client's future):
    # even without fs_clock_delta_ns, one-sided check refuses (more conservative)
    assert digest_cache._is_racy(now + 5 * sec, now + 5 * sec, client_now_ns=now) is True
    assert digest_cache._is_racy(
        now + 1 * sec, now + 1 * sec, client_now_ns=now, fs_clock_delta_ns=+5 * sec
    ) is True  # true server age 4 s, but still ahead of client -> conservative refusal

    # Server clock BEHIND client by -5 s (file written right now on server looks 5 s old to client):
    # with same-filesystem delta = -5 s, still recognized as racy!
    assert digest_cache._is_racy(
        now - 5 * sec, now - 5 * sec, client_now_ns=now, fs_clock_delta_ns=-5 * sec
    ) is True
    assert digest_cache._is_racy(
        now - 7 * sec, now - 7 * sec, client_now_ns=now, fs_clock_delta_ns=-5 * sec
    ) is True  # true server age 2 s -> racy
    assert digest_cache._is_racy(
        now - 8 * sec, now - 8 * sec, client_now_ns=now, fs_clock_delta_ns=-5 * sec
    ) is False  # true server age 3 s -> cacheable


# ---------------------------------------------------------------------------
# 4. Off by default
# ---------------------------------------------------------------------------


def test_off_by_default_creates_no_cache_and_matches_direct_hash(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert digest_cache.cache_enabled() is False
    assert digest_cache.cache_dir() is None

    counter = _ReadCounter(monkeypatch)
    target = aged_workspace["off_default"]
    expected = _direct_sha256(target)

    # Neither call caches; no files created in tmp_path
    before = set(tmp_path.iterdir())
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 2
    assert set(tmp_path.iterdir()) == before


# ---------------------------------------------------------------------------
# 5. RTPIPELINE_DIGEST_CACHE=off forces reads every time
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_forced_off_reads_every_file(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    target = aged_workspace["forced_off"]
    expected = _direct_sha256(target)

    # First populate the cache with it enabled
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    assert digest_cache.file_sha256(target) == expected
    assert list(cache_dir.glob("*.dcache"))

    # Now disable via RTPIPELINE_DIGEST_CACHE=off even though DIR stays set
    monkeypatch.setenv(digest_cache.CACHE_MODE_ENV, "off")
    assert digest_cache.cache_enabled() is False

    counter = _ReadCounter(monkeypatch)
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 2
    assert counter.bytes_read == 2 * target.stat().st_size


# ---------------------------------------------------------------------------
# 6. Torn tail and damaged record handling
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_torn_tail_ignored_and_preceding_records_still_hit(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    targets = [aged_workspace[f"shard_{i}"] for i in range(4)]
    expected = [_direct_sha256(p) for p in targets]
    for p, exp in zip(targets, expected):
        assert digest_cache.file_sha256(p) == exp

    shards = list(cache_dir.glob("*.dcache"))
    assert len(shards) == 1
    shard = shards[0]
    raw = shard.read_bytes()

    # Locate the start of the 4th (last) record and test truncating at several offsets
    starts = []
    pos = 0
    while True:
        idx = raw.find(digest_cache._MAGIC, pos)
        if idx == -1:
            break
        starts.append(idx)
        pos = idx + 1
    assert len(starts) == 4
    last_start = starts[-1]

    for cut in (last_start + 2, last_start + 5, last_start + 10, last_start + 30):
        torn_dir = tmp_path / f"torn_{cut}"
        torn_dir.mkdir()
        (torn_dir / shard.name).write_bytes(raw[:cut])

        digest_cache.reset_process_cache()
        monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(torn_dir))
        counter = _ReadCounter(monkeypatch)

        # First 3 records must hit without reading file content
        for p, exp in zip(targets[:3], expected[:3]):
            assert digest_cache.file_sha256(p) == exp
        assert counter.calls == 0

        # 4th (torn) record must miss and compute from bytes
        assert digest_cache.file_sha256(targets[3]) == expected[3]
        assert counter.calls == 1


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_damaged_record_in_middle_makes_entire_shard_unused(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache_src"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    targets = [aged_workspace[f"shard_{i}"] for i in range(4)]
    expected = [_direct_sha256(p) for p in targets]
    for p, exp in zip(targets, expected):
        assert digest_cache.file_sha256(p) == exp

    shards = list(cache_dir.glob("*.dcache"))
    assert len(shards) == 1
    raw = shards[0].read_bytes()

    # Find start of record #1 (middle record)
    r1_start = raw.find(digest_cache._MAGIC, 4)
    assert r1_start > 0

    # Test 4 distinct damage modes in the middle record:
    # (a) flip payload byte, (b) flip checksum byte, (c) flip magic byte, (d) corrupt length
    damage_cases = {
        "payload_flip": r1_start + 20,
        "checksum_flip": r1_start + 8,
        "magic_flip": r1_start + 1,
        "length_corrupt": r1_start + 4,
    }
    for label, byte_idx in damage_cases.items():
        mutated = bytearray(raw)
        mutated[byte_idx] ^= 0xFF
        dmg_dir = tmp_path / f"damaged_{label}"
        dmg_dir.mkdir()
        (dmg_dir / shards[0].name).write_bytes(bytes(mutated))

        digest_cache.reset_process_cache()
        monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(dmg_dir))
        counter = _ReadCounter(monkeypatch)

        # EVERY record in that damaged shard (even record 0 before the damage!) must miss
        for p, exp in zip(targets, expected):
            assert digest_cache.file_sha256(p) == exp
        assert counter.calls == len(targets), f"failed to discard shard for {label}"


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_damaged_shard_does_not_poison_healthy_sibling_shard(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "mixed"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    # Write a healthy shard with shard_0
    p0 = aged_workspace["shard_0"]
    exp0 = _direct_sha256(p0)
    assert digest_cache.file_sha256(p0) == exp0

    # Drop a corrupt sibling shard beside it
    (cache_dir / "shard-corrupt-999-1-deadbeef.dcache").write_bytes(b"NOT_A_VALID_SHARD")

    digest_cache.reset_process_cache()
    counter = _ReadCounter(monkeypatch)
    assert digest_cache.file_sha256(p0) == exp0
    assert counter.calls == 0  # healthy shard still serves hits


# ---------------------------------------------------------------------------
# 7. Concurrency: 8 processes hashing 2,000 files with overlapping sets
# ---------------------------------------------------------------------------


_SUBPROCESS_HASH_SCRIPT = """
import json
import sys
from pathlib import Path
from pytest import MonkeyPatch
from rtpipeline import digest_cache
from test_digest_cache import _model_cache_clock, _model_trusted_mount

root, now, paths = json.load(sys.stdin)
with MonkeyPatch.context() as patch:
    _model_trusted_mount(patch, Path(root))
    _model_cache_clock(patch, Path(root), lambda: now)
    json.dump([[p, digest_cache.file_sha256(p)] for p in paths], sys.stdout)
"""


def _hash_in_subprocess(
    cache_dir: Path, paths: list[str], now: int, *, timeout: int = 30,
) -> list[list[str]]:
    env = os.environ.copy()
    env[digest_cache.CACHE_DIR_ENV] = str(cache_dir)
    env.pop(digest_cache.CACHE_MODE_ENV, None)
    tests_dir = Path(__file__).resolve().parent
    pythonpaths = [str(tests_dir), str(tests_dir.parent)]
    if env.get("PYTHONPATH"):
        pythonpaths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpaths)
    result = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_HASH_SCRIPT],
        input=json.dumps((str(cache_dir.parent), now, paths)),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    assert result.returncode == 0, f"worker failed: {result.stderr}"
    return json.loads(result.stdout)


@pytest.mark.usefixtures("trusted_mount")
def test_concurrency_8_processes_2000_overlapping_files(
    concurrency_workspace: dict[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    all_files = sorted(concurrency_workspace)
    assert len(all_files) == 2000
    expected = {str(path): digest for path, digest in concurrency_workspace.items()}

    cache_dir = tmp_path / "concurrent_cache"
    # 8 overlapping subsets covering all 2,000 files (each worker hashes 750 files,
    # with heavy overlap across workers so every file is hashed by 3 workers).
    n_workers = 8
    subsets: list[list[str]] = []
    for w in range(n_workers):
        start = (w * 250) % 2000
        subsets.append([str(all_files[(start + offset) % 2000]) for offset in range(750)])

    now = tmp_path.stat().st_ctime_ns + 2 * digest_cache.RACY_WINDOW_NS
    _model_cache_clock(monkeypatch, tmp_path, lambda: now)
    # The same 6,000 requests also exercise the modeled cache on slow mounts.
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        workers = [
            pool.submit(_hash_in_subprocess, cache_dir, subset, now, timeout=900)
            for subset in subsets
        ]
        results = [worker.result() for worker in workers]

    seen: set[str] = set()
    for worker_result in results:
        assert len(worker_result) == 750
        for path_str, digest in worker_result:
            assert digest == expected[path_str]
            seen.add(path_str)

    assert len(seen) == 2000
    shards = list(cache_dir.glob("*.dcache"))
    assert 1 <= len(shards) <= n_workers

    # Verify every shard parses cleanly with zero damage and all 2,000 files hit from a fresh process
    digest_cache.reset_process_cache()
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)
    io_before = _read_proc_self_io()
    for p in all_files:
        assert digest_cache.file_sha256(p) == expected[str(p)]
    io_after = _read_proc_self_io()
    # 2,000 files x ~1 KiB = ~2 MiB raw content, plus shard index ~260 KiB.
    # All 2,000 files hit in memory after loading shards once (< 1 MiB total read).
    assert counter.calls == 0
    assert (io_after["rchar"] - io_before["rchar"]) < 1024 * 1024


# ---------------------------------------------------------------------------
# Additional safety invariants: fstat failure, read error, mutation mid-read,
# non-regular files, unwritable cache dir, cross-process live append pickup
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("trusted_mount")
def test_failed_fstat_and_failed_read_never_cache_or_mask_errors(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    p = aged_workspace["shard_4"]
    expected = _direct_sha256(p)

    # 1. If fstat fails, digest is computed from bytes and never stored
    real_fstat = os.fstat

    def failing_fstat(fd: int):
        raise OSError("simulated fstat failure")

    monkeypatch.setattr(os, "fstat", failing_fstat)
    assert digest_cache.file_sha256(p) == expected
    monkeypatch.setattr(os, "fstat", real_fstat)
    assert not list(cache_dir.glob("*.dcache"))

    # 2. If read fails mid-stream, OSError propagates and nothing is stored
    def failing_hash_stream(stream, algorithm: str, chunk_size: int):
        raise OSError("simulated disk read error")

    monkeypatch.setattr(digest_cache, "_hash_stream", failing_hash_stream)
    with pytest.raises(OSError, match="simulated disk read error"):
        digest_cache.file_sha256(p)
    assert not list(cache_dir.glob("*.dcache"))


@pytest.mark.usefixtures("trusted_mount")
def test_unwritable_cache_dir_falls_back_gracefully(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Point cache dir at an existing regular file so mkdir/open fails with OSError
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(blocker))

    p = aged_workspace["shard_4"]
    assert digest_cache.file_sha256(p) == _direct_sha256(p)


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_reader_picks_up_other_process_append_on_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "live_pickup"
    p0 = aged_workspace["shard_0"]
    p1 = aged_workspace["shard_1"]
    exp0 = _direct_sha256(p0)
    exp1 = _direct_sha256(p1)

    # Process A initializes its index (empty) by looking up p0
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    assert digest_cache.file_sha256(p0) == exp0

    # Separate process B hashes p1 and writes to its own shard
    assert _hash_in_subprocess(cache_dir, [str(p1)], digest_cache._time_ns()) == [[str(p1), exp1]]

    # Now Process A looks up p1: misses in-memory index, refreshes shards, hits B's record!
    counter = _ReadCounter(monkeypatch)
    assert digest_cache.file_sha256(p1) == exp1
    assert counter.calls == 0


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_file_mutated_during_read_is_not_stored(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "mid_read"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    target = aged_workspace["mut_mid_read"]
    orig_st = target.stat()
    orig_hash = digest_cache._hash_stream

    def mutating_hash_stream(stream, algorithm: str, chunk_size: int):
        res = orig_hash(stream, algorithm, chunk_size)
        # Mutate the file in place with the same size and restored mtime while open
        with open(target, "r+b") as writer:
            writer.seek(0)
            writer.write(b"9999" * 1024)
        os.utime(target, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
        _model_changed_ctime(monkeypatch, orig_st)
        return res

    monkeypatch.setattr(digest_cache, "_hash_stream", mutating_hash_stream)
    _ = digest_cache.file_sha256(target)

    # Restore normal hash stream: because the file mutated during read, nothing was stored
    monkeypatch.setattr(digest_cache, "_hash_stream", orig_hash)
    shards = list(cache_dir.glob("*.dcache"))
    assert all(s.stat().st_size == 0 for s in shards)
    counter = _ReadCounter(monkeypatch)
    assert digest_cache.file_sha256(target) == hashlib.sha256(b"9999" * 1024).hexdigest()
    assert counter.calls == 1


@pytest.mark.usefixtures("trusted_mount")
def test_conflicting_shards_refuse_cache_hit(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "conflict"
    cache_dir.mkdir()
    p = aged_workspace["shard_3"]
    st = p.stat()
    key = ("sha256", st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    # Two valid-checksummed shards claiming conflicting digests for the exact same key
    (cache_dir / "shard-a.dcache").write_bytes(digest_cache._encode_record(key, "0" * 64))
    (cache_dir / "shard-b.dcache").write_bytes(digest_cache._encode_record(key, "f" * 64))

    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)
    assert digest_cache.file_sha256(p) == _direct_sha256(p)
    assert counter.calls == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork unavailable")
@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_fork_opens_distinct_writer_shard(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "fork_test"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    p0 = aged_workspace["shard_0"]
    p1 = aged_workspace["shard_1"]
    assert digest_cache.file_sha256(p0) == _direct_sha256(p0)
    parent_shards = set(cache_dir.glob("*.dcache"))
    assert len(parent_shards) == 1

    pid = os.fork()
    if pid == 0:
        try:
            d = digest_cache.file_sha256(p1)
            os._exit(0 if d == _direct_sha256(p1) else 2)
        except BaseException:
            os._exit(3)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0

    all_shards = set(cache_dir.glob("*.dcache"))
    assert len(all_shards) == 2  # child created its own distinct shard



# ---------------------------------------------------------------------------
# 8. Release helper wiring: every connected helper shares the digest cache
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_all_connected_release_helpers_use_digest_cache_and_preserve_contracts(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rtpipeline import (
        artifact_progress,
        auto_rtstruct,
        clinical_prescription,
        config_dependencies,
        dvh_support,
        federation,
        meta,
        nifti_provenance,
        organize_publication,
        plan_disposition,
        planning_dose_selection,
        quality_control,
        radiomics_robustness,
        robustness_completion,
        rtsegmentator,
        segmentation,
        stage_completion,
        treatment_scope_geometry,
        utils,
    )

    target = aged_workspace["big"]
    expected_sha256 = _direct_sha256(target)
    expected_md5 = _direct_md5(target)

    # Note: course_contract._sha256 has zero callers and course_contract.py is
    # byte-pinned by roi_identity_source_pins.json / test_course_publication_invariants.py.
    sha256_helpers = [
        ("utils.file_sha256", utils.file_sha256),
        ("stage_completion.file_sha256", stage_completion.file_sha256),
        ("artifact_progress.file_sha256", artifact_progress.file_sha256),
        ("organize_publication.file_sha256", organize_publication.file_sha256),
        ("dvh_support.sha256_file", dvh_support.sha256_file),
        ("segmentation._file_sha256", segmentation._file_sha256),
        ("rtsegmentator._sha256_file", rtsegmentator._sha256_file),
        ("robustness_completion._file_sha256", robustness_completion._file_sha256),
        ("clinical_prescription._file_sha256", clinical_prescription._file_sha256),
        ("meta._sha256_file", meta._sha256_file),
        ("federation._sha256_file", federation._sha256_file),
        ("auto_rtstruct._file_sha256", auto_rtstruct._file_sha256),
        ("radiomics_robustness._file_sha256", radiomics_robustness._file_sha256),
        ("planning_dose_selection._sha256", planning_dose_selection._sha256),
        ("plan_disposition._sha", plan_disposition._sha),
        ("quality_control.calculate_file_checksum", quality_control.calculate_file_checksum),
        ("treatment_scope_geometry.sha", treatment_scope_geometry.sha),
    ]

    # Off by default: all helpers match direct hashlib and create no cache files
    assert digest_cache.cache_enabled() is False
    for name, fn in sha256_helpers:
        assert fn(target) == expected_sha256, f"off-mode mismatch in {name}"
    assert utils.file_md5(target) == expected_md5
    assert nifti_provenance.content_hash_matches(target, {"nifti_sha256": expected_sha256}) is True
    assert config_dependencies.file_content_or_absent(target) == {
        "state": "present",
        "sha256": expected_sha256,
    }

    # Cache enabled: every helper must enter digest_cache.file_digest AND only the
    # first SHA-256 helper may read the 2 MiB file (verified via both wrapper and /proc/self/io).
    cache_dir = tmp_path / "helpers_cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)
    entry_calls = 0
    orig_file_digest = digest_cache.file_digest

    def tracking_file_digest(*args, **kwargs):
        nonlocal entry_calls
        entry_calls += 1
        return orig_file_digest(*args, **kwargs)

    monkeypatch.setattr(digest_cache, "file_digest", tracking_file_digest)

    for idx, (name, fn) in enumerate(sha256_helpers):
        before_entries = entry_calls
        io_before = _read_proc_self_io()
        assert fn(target) == expected_sha256, f"cached mismatch in {name}"
        io_after = _read_proc_self_io()
        assert entry_calls == before_entries + 1, f"{name} did not route through digest_cache"
        assert counter.calls == 1, f"{name} (index {idx}) missed cache"
        if idx > 0:
            assert (io_after["rchar"] - io_before["rchar"]) < 4096, (
                f"{name} read file bytes directly instead of hitting digest_cache"
            )

    before_entries = entry_calls
    io_before = _read_proc_self_io()
    assert nifti_provenance.content_hash_matches(target, {"nifti_sha256": expected_sha256}) is True
    io_after = _read_proc_self_io()
    assert entry_calls == before_entries + 1
    assert counter.calls == 1
    assert (io_after["rchar"] - io_before["rchar"]) < 4096

    before_entries = entry_calls
    io_before = _read_proc_self_io()
    assert config_dependencies.file_content_or_absent(target) == {
        "state": "present",
        "sha256": expected_sha256,
    }
    io_after = _read_proc_self_io()
    assert entry_calls == before_entries + 1
    assert counter.calls == 1
    assert (io_after["rchar"] - io_before["rchar"]) < 4096

    # MD5 helper uses separate algorithm key and caches cleanly too
    before_entries = entry_calls
    assert utils.file_md5(target) == expected_md5
    assert entry_calls == before_entries + 1
    assert counter.calls == 2
    io_before = _read_proc_self_io()
    assert utils.file_md5(target) == expected_md5
    io_after = _read_proc_self_io()
    assert entry_calls == before_entries + 2
    assert counter.calls == 2
    assert (io_after["rchar"] - io_before["rchar"]) < 4096

    # Preserved helper-specific error / missing-file contracts
    missing = tmp_path / "does_not_exist.dcm"
    with pytest.raises(clinical_prescription.ClinicalPrescriptionSourceError):
        clinical_prescription._file_sha256(missing)
    assert nifti_provenance.content_hash_matches(missing, {"nifti_sha256": expected_sha256}) is False
    assert config_dependencies.file_content_or_absent(missing) == {"state": "absent"}
    assert config_dependencies.file_content_or_absent(None) == {"state": "not-configured"}


# ---------------------------------------------------------------------------
# 9. Repair checks (D1-D5): filesystem allowlist, same-device rule, st_dev
#    key check, end-to-end clock calibration & 60 s re-measurement, fork
#    under held locks, and post-module env-leak probe
# ---------------------------------------------------------------------------


def _clone_stat_result(st: os.stat_result, **overrides: int | float) -> types.SimpleNamespace:
    data = {
        "st_mode": st.st_mode,
        "st_ino": st.st_ino,
        "st_dev": st.st_dev,
        "st_nlink": st.st_nlink,
        "st_uid": st.st_uid,
        "st_gid": st.st_gid,
        "st_size": st.st_size,
        "st_atime": st.st_atime,
        "st_mtime": st.st_mtime,
        "st_ctime": st.st_ctime,
        "st_atime_ns": st.st_atime_ns,
        "st_mtime_ns": st.st_mtime_ns,
        "st_ctime_ns": st.st_ctime_ns,
    }
    data.update(overrides)
    return types.SimpleNamespace(**data)


def _make_mountinfo_for_device(st_dev: int, fs_type: str, mount_point: str = "/") -> str:
    maj = os.major(st_dev)
    min_ = os.minor(st_dev)
    other_min = min_ + 1 if min_ < 100000 else min_ - 1
    return (
        f"100 1 0:{other_min} / {mount_point} rw,nosuid,nodev - tmpfs hidden-underlay rw\n"
        f"101 100 {maj}:{min_} / {mount_point} rw,nosuid,nodev - {fs_type} source:/export rw\n"
    )


@pytest.mark.parametrize("mode", ["off", "miss", "hit"])
@pytest.mark.parametrize("chunk", [-1, 0])
@pytest.mark.parametrize("algorithm", ["sha256", "md5"])
@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_nonpositive_chunk_hashes_whole_file(tmp_path, monkeypatch, algorithm, chunk, mode):
    from rtpipeline import utils

    target = tmp_path / "target.bin"
    data = b"hello world\n"
    target.write_bytes(data)
    expected = hashlib.new(algorithm, data, usedforsecurity=False).hexdigest()
    helper = getattr(utils, f"file_{algorithm}")
    counter = _ReadCounter(monkeypatch)

    if mode != "off":
        monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    if mode == "hit":
        assert helper(target) == expected

    reads_before = counter.calls
    assert helper(target, chunk=chunk) == expected
    assert counter.calls - reads_before == (0 if mode == "hit" else 1)
    if mode == "miss":
        assert helper(target, chunk=chunk) == expected
        assert counter.calls == reads_before + 1


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_other_device_file_never_stored_and_always_hashed(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = aged_workspace["shard_0"]
    same_dev_file = aged_workspace["shard_1"]
    target_st = target.stat()
    other_dev = target_st.st_dev + 99999
    expected_target = _direct_sha256(target)
    expected_same = _direct_sha256(same_dev_file)

    real_fstat = os.fstat

    def fstat_other_device(fd: int):
        st = real_fstat(fd)
        if st.st_ino == target_st.st_ino and st.st_dev == target_st.st_dev:
            return _clone_stat_result(st, st_dev=other_dev)
        return st

    monkeypatch.setattr(os, "fstat", fstat_other_device)

    # Part A: Only an other-device file is hashed -> never stored, no shard created, always read
    cache_only_other = tmp_path / "cache_other_only"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_only_other))
    counter = _ReadCounter(monkeypatch)

    assert digest_cache.file_sha256(target) == expected_target
    assert digest_cache.file_sha256(target) == expected_target
    assert counter.calls == 2
    assert not cache_only_other.exists() or not list(cache_only_other.glob("*.dcache"))

    # Part B: Same-device file caches normally, while other-device file refuses even a
    # pre-existing valid shard entry carrying that other st_dev.
    cache_mixed = tmp_path / "cache_mixed"
    cache_mixed.mkdir()
    forged_key = (
        "sha256",
        other_dev,
        target_st.st_ino,
        target_st.st_size,
        target_st.st_mtime_ns,
        target_st.st_ctime_ns,
    )
    (cache_mixed / "shard-forged-other-dev.dcache").write_bytes(
        digest_cache._encode_record(forged_key, "0" * 64)
    )
    digest_cache.reset_process_cache()
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_mixed))

    assert digest_cache.file_sha256(same_dev_file) == expected_same
    assert digest_cache.file_sha256(same_dev_file) == expected_same
    assert counter.calls == 3  # same-device file hit on second call

    assert digest_cache.file_sha256(target) == expected_target
    assert digest_cache.file_sha256(target) == expected_target
    assert counter.calls == 5  # other-device file hashed from bytes every time


@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_st_dev_in_cache_key_prevents_cross_device_collision(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = aged_workspace["shard_2"]
    st = target.stat()
    expected = _direct_sha256(target)

    cache_dir = tmp_path / "stdev_key_cache"
    cache_dir.mkdir()
    # Target lives on cache_dir's own device (same-device gate passes), while the shard
    # holds a valid record matching 5 fields and differing ONLY in st_dev.
    forged_key = (
        "sha256",
        st.st_dev + 1,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
    )
    (cache_dir / "shard-other-host.dcache").write_bytes(
        digest_cache._encode_record(forged_key, "a" * 64)
    )

    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)
    # First call must miss the forged other-st_dev record and hash bytes
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 1
    # Second call must hit the newly stored record for target's own st_dev
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 1


def test_disallowed_filesystem_type_creates_no_shard_and_hashes_every_file(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = aged_workspace["shard_0"]
    expected = _direct_sha256(target)
    dev = tmp_path.stat().st_dev

    # 1. fuse.sshfs disables caching, creates no shard, hashes every file, and probes mountinfo once
    mountinfo_calls = 0

    def sshfs_mountinfo() -> str:
        nonlocal mountinfo_calls
        mountinfo_calls += 1
        return _make_mountinfo_for_device(dev, "fuse.sshfs")

    monkeypatch.setattr(digest_cache, "_read_mountinfo", sshfs_mountinfo)
    cache_dir = tmp_path / "sshfs_cache"
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)

    assert digest_cache.cache_enabled() is False
    assert digest_cache.cache_dir() is None
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 2
    assert not cache_dir.exists()
    assert mountinfo_calls == 1  # decision made once per process and cache folder

    # 2. Other disallowed types, unreadable mountinfo, and unknown device also disable caching
    for label, text in (
        ("fuse.rclone", _make_mountinfo_for_device(dev, "fuse.rclone")),
        ("fuseblk", _make_mountinfo_for_device(dev, "fuseblk")),
        ("cifs", _make_mountinfo_for_device(dev, "cifs")),
        ("smb3", _make_mountinfo_for_device(dev, "smb3")),
        ("9p", _make_mountinfo_for_device(dev, "9p")),
        ("overlay", _make_mountinfo_for_device(dev, "overlay")),
        ("vfat", _make_mountinfo_for_device(dev, "vfat")),
        ("unreadable", None),
        ("missing_dev", "10 1 999:999 / / rw - ext4 /dev/null rw\n"),
    ):
        digest_cache.reset_process_cache()
        monkeypatch.setattr(digest_cache, "_read_mountinfo", lambda t=text: t)
        cdir = tmp_path / f"disallowed_{label}"
        cdir.mkdir()
        monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cdir))
        c = _ReadCounter(monkeypatch)
        assert digest_cache.cache_enabled() is False, label
        assert digest_cache.file_sha256(target) == expected
        assert digest_cache.file_sha256(target) == expected
        assert c.calls == 2, label
        assert not list(cdir.glob("*.dcache")), label

    # 3. Every allowlisted type parses cleanly (including escaped spaces in mount points)
    expected_allowlist = {"ext2", "ext3", "ext4", "xfs", "btrfs", "tmpfs", "zfs", "nfs", "nfs4"}
    assert set(digest_cache.TRUSTED_CTIME_FILESYSTEMS) == expected_allowlist
    for fs_type in sorted(expected_allowlist):
        mi = (
            f"50 1 {os.major(dev)}:{os.minor(dev)} / /mnt/my\\040share rw - {fs_type} src rw\n"
        )
        assert (
            digest_cache._parse_mountinfo_fs_type(mi, dev, "/mnt/my share/root/cache") == fs_type
        )


def test_mtime_restored_same_size_rewrite_on_simulated_sshfs_never_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = tmp_path / "sshfs_target.bin"
    orig_bytes = b"AAAA" * 1024
    new_bytes = b"BBBB" * 1024
    p.write_bytes(orig_bytes)

    # Set an aged whole-second timestamp (10 s old, outside the 3 s racy window)
    orig_sec = int(time.time()) - 10
    orig_ns = orig_sec * 1_000_000_000
    os.utime(p, ns=(orig_ns, orig_ns))

    p_st = p.stat()
    cache_dir = tmp_path / "sshfs_rewrite_cache"
    dev = tmp_path.stat().st_dev

    # Simulate fuse.sshfs: mountinfo reports fuse.sshfs AND fstat shows ctime == mtime at 1 s resolution
    monkeypatch.setattr(
        digest_cache,
        "_read_mountinfo",
        lambda: _make_mountinfo_for_device(dev, "fuse.sshfs"),
    )
    real_fstat = os.fstat

    def sshfs_fstat(fd: int):
        st = real_fstat(fd)
        if st.st_ino == p_st.st_ino and st.st_dev == p_st.st_dev:
            trunc_ns = (st.st_mtime_ns // 1_000_000_000) * 1_000_000_000
            return _clone_stat_result(st, st_mtime_ns=trunc_ns, st_ctime_ns=trunc_ns)
        return st

    monkeypatch.setattr(os, "fstat", sshfs_fstat)
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)

    with open(p, "rb") as fh:
        key_before = os.fstat(fh.fileno())
    d1 = digest_cache.file_sha256(p)
    assert d1 == hashlib.sha256(orig_bytes).hexdigest()

    # Same-size rewrite + mtime restore: on fuse.sshfs all 6 stat fields stay identical
    with open(p, "r+b") as fh:
        fh.seek(0)
        fh.write(new_bytes)
    os.utime(p, ns=(orig_ns, orig_ns))

    with open(p, "rb") as fh:
        key_after = os.fstat(fh.fileno())
    assert (
        key_before.st_dev,
        key_before.st_ino,
        key_before.st_size,
        key_before.st_mtime_ns,
        key_before.st_ctime_ns,
    ) == (
        key_after.st_dev,
        key_after.st_ino,
        key_after.st_size,
        key_after.st_mtime_ns,
        key_after.st_ctime_ns,
    )

    d2 = digest_cache.file_sha256(p)
    assert d2 == hashlib.sha256(new_bytes).hexdigest()
    assert d2 != d1
    assert counter.calls == 2
    assert not cache_dir.exists() or not list(cache_dir.glob("*.dcache"))


@pytest.mark.usefixtures("trusted_mount")
def test_clock_offset_calibration_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sec = 1_000_000_000
    client_now = [1_800_000_100 * sec]
    # Server clock is 5 s BEHIND the client clock.
    server_now = [client_now[0] - 5 * sec]
    # Target was just written on the server (0 s old on server, looks 5 s old to client!).
    target_ts = [server_now[0]]

    target = tmp_path / "calib_target.bin"
    target.write_bytes(b"CALIB" * 512)
    target_st = target.stat()
    expected = _direct_sha256(target)

    cache_dir = tmp_path / "calib_cache"
    cache_fds: set[int] = set()
    real_open = os.open
    real_close = os.close
    real_fstat = os.fstat

    def tracking_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if str(path).startswith(str(cache_dir)):
            cache_fds.add(fd)
        return fd

    def tracking_close(fd: int):
        cache_fds.discard(fd)
        return real_close(fd)

    def skewed_fstat(fd: int):
        st = real_fstat(fd)
        if fd in cache_fds:
            return _clone_stat_result(st, st_mtime_ns=server_now[0], st_ctime_ns=server_now[0])
        if st.st_ino == target_st.st_ino and st.st_dev == target_st.st_dev:
            return _clone_stat_result(st, st_mtime_ns=target_ts[0], st_ctime_ns=target_ts[0])
        return st

    monkeypatch.setattr(digest_cache, "_time_ns", lambda: client_now[0])
    monkeypatch.setattr(digest_cache, "_monotonic_ns", lambda: client_now[0])
    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", tracking_close)
    monkeypatch.setattr(os, "fstat", skewed_fstat)
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    counter = _ReadCounter(monkeypatch)

    # Server age = 0 s (client age = 5 s): calibration MUST recognize it as racy and NOT store
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 2

    # Server age = 2 s (client age = 7 s): still within 3 s window on server -> NOT stored
    target_ts[0] = server_now[0] - 2 * sec
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 4

    # Advance both clocks by 4 s -> server age is now 6 s (>= 3 s) -> stores and hits
    client_now[0] += 4 * sec
    server_now[0] += 4 * sec
    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 5

    # Server clock AHEAD of client by +5 s: file at client_now + 1 s (4 s old on server,
    # 1 s in client's future) MUST still be refused conservatively.
    digest_cache.reset_process_cache()
    cache_dir_ahead = tmp_path / "calib_cache_ahead"
    cache_dir = cache_dir_ahead
    server_now[0] = client_now[0] + 5 * sec
    target_ts[0] = client_now[0] + 1 * sec
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir_ahead))

    assert digest_cache.file_sha256(target) == expected
    assert digest_cache.file_sha256(target) == expected
    assert counter.calls == 7


@pytest.mark.usefixtures("trusted_mount")
def test_clock_offset_remeasured_every_60s_when_storing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sec = 1_000_000_000
    client_now = [1_800_000_500 * sec]
    mono_now = [0]
    server_now = [client_now[0]]  # initially zero skew

    files = []
    file_ts: dict[int, int] = {}
    for idx in range(3):
        p = tmp_path / f"remeasure_{idx}.bin"
        p.write_bytes(f"item-{idx}".encode("ascii") * 256)
        st = p.stat()
        files.append((p, st.st_ino, st.st_dev, _direct_sha256(p)))
        file_ts[st.st_ino] = client_now[0] - 10 * sec

    cache_dir = tmp_path / "remeasure_cache"
    cache_fds: set[int] = set()
    probe_opens = 0
    real_open = os.open
    real_close = os.close
    real_fstat = os.fstat

    def tracking_open(path, flags, *args, **kwargs):
        nonlocal probe_opens
        fd = real_open(path, flags, *args, **kwargs)
        p_str = str(path)
        if p_str.startswith(str(cache_dir)):
            cache_fds.add(fd)
            if ".clockprobe-" in Path(p_str).name:
                probe_opens += 1
        return fd

    def tracking_close(fd: int):
        cache_fds.discard(fd)
        return real_close(fd)

    def skewed_fstat(fd: int):
        st = real_fstat(fd)
        if fd in cache_fds:
            return _clone_stat_result(st, st_mtime_ns=server_now[0], st_ctime_ns=server_now[0])
        if st.st_ino in file_ts:
            ts = file_ts[st.st_ino]
            return _clone_stat_result(st, st_mtime_ns=ts, st_ctime_ns=ts)
        return st

    monkeypatch.setattr(digest_cache, "_time_ns", lambda: client_now[0])
    monkeypatch.setattr(digest_cache, "_monotonic_ns", lambda: mono_now[0])
    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", tracking_close)
    monkeypatch.setattr(os, "fstat", skewed_fstat)
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

    counter = _ReadCounter(monkeypatch)

    # t = 0 s: initial store measures offset from shard creation (0 probe files)
    p0, ino0, _, exp0 = files[0]
    assert digest_cache.file_sha256(p0) == exp0
    assert probe_opens == 0
    assert counter.calls == 1

    # At 59 s, a 0.5 s wall/monotonic difference does not trigger a probe.
    mono_now[0] += 59 * sec
    client_now[0] += 59 * sec + sec // 2
    server_now[0] += 59 * sec
    p1, ino1, _, exp1 = files[1]
    assert digest_cache.file_sha256(p1) == exp1
    assert probe_opens == 0
    assert counter.calls == 2

    # t = 61 s (>= 60 s): cache hit on f0 does NOT re-measure
    mono_now[0] += 2 * sec
    client_now[0] += 2 * sec
    assert digest_cache.file_sha256(p0) == exp0
    assert probe_opens == 0
    assert counter.calls == 2

    # Server clock now drifts 5 s BEHIND client; f2 was just written on server (ts = client_now - 5 s).
    # Without re-measurement (stale delta = 0), f2 would look 5 s old and be falsely cached!
    server_now[0] = client_now[0] - 5 * sec
    p2, ino2, _, exp2 = files[2]
    file_ts[ino2] = server_now[0]

    assert digest_cache.file_sha256(p2) == exp2
    assert probe_opens == 1
    assert counter.calls == 3
    # Temporary probe file must have been unlinked cleanly
    assert not list(cache_dir.glob(".clockprobe-*"))

    # Next store attempt 1 s later (t = 62 s): f2 was NOT stored (miss -> counter increments),
    # and re-measurement is rate-limited to at most once every 60 s (probe_opens stays 1).
    mono_now[0] += sec
    client_now[0] += sec
    server_now[0] += sec
    assert digest_cache.file_sha256(p2) == exp2
    assert counter.calls == 4
    assert probe_opens == 1


@pytest.mark.parametrize("probe_fails", [False, True], ids=["recalibrated", "probe-fails"])
def test_wall_clock_step_never_caches_same_tick_rewrite(tmp_path, monkeypatch, probe_fails):
    second = 1_000_000_000
    wall_ns = server_ns = 1000 * second
    mono_ns = 100 * second
    cache_dir = tmp_path / "cache"
    seed = tmp_path / "seed.bin"
    seed.write_bytes(b"calibrate")
    target = tmp_path / "target.bin"
    target.touch()
    target_ino = target.stat().st_ino
    seed_ino = seed.stat().st_ino
    dev = target.stat().st_dev
    cache_fds = set()
    probes = 0
    real_open, real_close, real_fstat = os.open, os.close, os.fstat

    def tracking_open(path, flags, *args, **kwargs):
        nonlocal probes
        in_cache = Path(path).parent == cache_dir
        if in_cache and Path(path).name.startswith(".clockprobe-"):
            probes += 1
            if probe_fails:
                raise OSError("filesystem clock probe failed")
        fd = real_open(path, flags, *args, **kwargs)
        if in_cache:
            cache_fds.add(fd)
        return fd

    def tracking_close(fd):
        cache_fds.discard(fd)
        return real_close(fd)

    def coarse_fstat(fd):
        st = real_fstat(fd)
        if fd in cache_fds or (st.st_dev == dev and st.st_ino == target_ino):
            ts = server_ns
        elif st.st_dev == dev and st.st_ino == seed_ino:
            ts = 990 * second
        else:
            return st
        return _clone_stat_result(st, st_mtime_ns=ts, st_ctime_ns=ts)

    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", tracking_close)
    monkeypatch.setattr(os, "fstat", coarse_fstat)
    monkeypatch.setattr(digest_cache, "_time_ns", lambda: wall_ns)
    monkeypatch.setattr(digest_cache, "_monotonic_ns", lambda: mono_ns)
    monkeypatch.setattr(digest_cache, "_read_mountinfo",
                        lambda: _make_mountinfo_for_device(dev, "nfs"))
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))
    counter = _ReadCounter(monkeypatch)

    assert digest_cache.file_sha256(seed) == _direct_sha256(seed)
    assert digest_cache.file_sha256(seed) == _direct_sha256(seed)
    assert counter.calls == 1 and probes == 0

    mono_ns += 10 * second
    server_ns += 10 * second
    wall_ns += 15 * second
    target.write_bytes(b"AAAA")
    assert digest_cache.file_sha256(target) == _direct_sha256(target)
    with target.open("r+b") as stream:
        stream.write(b"BBBB")
    assert digest_cache.file_sha256(target) == _direct_sha256(target)
    assert counter.calls == 3 and probes == 1
    assert not list(cache_dir.glob(".clockprobe-*"))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork unavailable")
@pytest.mark.usefixtures("trusted_mount", "aged_clock")
def test_fork_while_thread_holds_store_lock_hashes_within_10s(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p0 = aged_workspace["shard_0"]
    p1 = aged_workspace["shard_1"]
    p2 = aged_workspace["shard_2"]
    exp0 = _direct_sha256(p0)
    exp1 = _direct_sha256(p1)
    exp2 = _direct_sha256(p2)

    for mode in ("store_lock", "stores_lock"):
        digest_cache.reset_process_cache()
        cache_dir = tmp_path / f"fork_lock_{mode}"
        monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(cache_dir))

        # Populate parent store and open parent's writer shard
        assert digest_cache.file_sha256(p0) == exp0
        parent_store = digest_cache._get_store(str(cache_dir))
        parent_fd = parent_store._writer_fd
        assert parent_fd is not None
        assert len(list(cache_dir.glob("*.dcache"))) == 1

        # Track whether os.close is ever called on parent_fd inside the child
        closed_in_child: list[int] = []
        real_close = os.close

        def tracking_close(fd: int):
            closed_in_child.append(fd)
            return real_close(fd)

        monkeypatch.setattr(os, "close", tracking_close)

        lock_obj = parent_store._lock if mode == "store_lock" else digest_cache._STORES_LOCK
        lock_held = threading.Event()
        release_lock = threading.Event()

        def hold_lock() -> None:
            with lock_obj:
                lock_held.set()
                release_lock.wait(timeout=15.0)

        holder = threading.Thread(target=hold_lock, daemon=True)
        holder.start()
        assert lock_held.wait(timeout=5.0), f"holder thread failed to acquire {mode}"

        r_fd, w_fd = os.pipe()
        pid = -1
        try:
            closed_in_child.clear()
            pid = os.fork()
            if pid == 0:
                try:
                    real_close(r_fd)
                    # Directly exercise the inherited store's lock as well as public file_sha256
                    if mode == "store_lock":
                        _ = parent_store.lookup(("sha256", 0, 0, 0, 0, 0))
                    d0 = digest_cache.file_sha256(p0)
                    d1 = digest_cache.file_sha256(p1)
                    payload = json.dumps(
                        {
                            "d0": d0,
                            "d1": d1,
                            "parent_fd_closed": parent_fd in closed_in_child,
                        }
                    ).encode("ascii")
                    os.write(w_fd, payload)
                    real_close(w_fd)
                    os._exit(0)
                except BaseException:
                    os._exit(3)

            real_close(w_fd)
            w_fd = -1
            deadline = time.monotonic() + 10.0
            chunks: list[bytes] = []
            timed_out = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                ready, _, _ = select.select([r_fd], [], [], remaining)
                if not ready:
                    timed_out = True
                    break
                chunk = os.read(r_fd, 4096)
                if not chunk:
                    break
                chunks.append(chunk)

            if timed_out:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
                os.waitpid(pid, 0)
                pytest.fail(f"child deadlocked after fork while {mode} was held (>10 s)")

            _, status = os.waitpid(pid, 0)
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, (
                f"child failed under {mode}: status={status}"
            )
            result = json.loads(b"".join(chunks).decode("ascii"))
            assert result["d0"] == exp0
            assert result["d1"] == exp1
            assert result["parent_fd_closed"] is False
        finally:
            release_lock.set()
            holder.join(timeout=5.0)
            monkeypatch.setattr(os, "close", real_close)
            try:
                real_close(r_fd)
            except OSError:
                pass
            if w_fd >= 0:
                try:
                    real_close(w_fd)
                except OSError:
                    pass

        # Parent descriptor remains intact and usable; child created its own distinct shard
        assert parent_store._writer_fd == parent_fd
        assert os.fstat(parent_fd).st_ino > 0
        assert digest_cache.file_sha256(p2) == exp2
        assert len(list(cache_dir.glob("*.dcache"))) == 2


def test_z_env_var_not_leaked_after_module_tests() -> None:
    """Runs after the rest of the module and asserts the cache env var did not leak."""
    if _INITIAL_CACHE_DIR_ENV is None:
        assert digest_cache.CACHE_DIR_ENV not in os.environ, (
            f"{digest_cache.CACHE_DIR_ENV} leaked into process environment: "
            f"{os.environ.get(digest_cache.CACHE_DIR_ENV)!r}"
        )
    else:
        assert os.environ.get(digest_cache.CACHE_DIR_ENV) == _INITIAL_CACHE_DIR_ENV
    if _INITIAL_CACHE_MODE_ENV is None:
        assert digest_cache.CACHE_MODE_ENV not in os.environ
    else:
        assert os.environ.get(digest_cache.CACHE_MODE_ENV) == _INITIAL_CACHE_MODE_ENV


test_z_env_var_not_leaked_after_module_tests._skip_clean_cache_env = True  # type: ignore[attr-defined]
