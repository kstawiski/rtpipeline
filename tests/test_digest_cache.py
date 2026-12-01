"""Tests for rtpipeline.digest_cache (WS624-P4)."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import pytest

from rtpipeline import digest_cache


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
def _clean_cache_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(digest_cache.CACHE_DIR_ENV, raising=False)
    monkeypatch.delenv(digest_cache.CACHE_MODE_ENV, raising=False)
    digest_cache.reset_process_cache()
    yield
    digest_cache.reset_process_cache()


@pytest.fixture(scope="module")
def aged_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Create test files once and age them past the 3 s racy window using real wall clock."""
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

    # 2,000 files for the 8-process concurrency test
    conc_dir = root / "concurrency_2000"
    conc_dir.mkdir()
    for i in range(2000):
        (conc_dir / f"f_{i:04d}.bin").write_bytes(
            f"file-{i:04d}:".encode("ascii") + bytes([i % 251]) * 1024
        )
    files["concurrency_dir"] = conc_dir

    # Wait past the 3 s racy window (plus small margin for coarse kernel ticks)
    time.sleep(3.2)
    return files


# ---------------------------------------------------------------------------
# 1. Cache hit matches byte digest and reads zero file content
# ---------------------------------------------------------------------------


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
    io_before_reload = _read_proc_self_io()
    third = digest_cache.file_sha256(target)
    io_after_reload = _read_proc_self_io()
    assert third == expected
    assert counter.calls == 1  # still never read file content
    # Reading the single ~130-byte shard is << 2 MiB target file
    assert (io_after_reload["rchar"] - io_before_reload["rchar"]) < 16384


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


def test_change_same_size_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = aged_workspace["mut_same_size"]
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

    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert new_digest != old_digest
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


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

    mod_st = p.stat()
    assert mod_st.st_ino == orig_st.st_ino
    assert mod_st.st_size == orig_st.st_size
    assert mod_st.st_mtime_ns == orig_st.st_mtime_ns
    assert mod_st.st_ctime_ns != orig_st.st_ctime_ns

    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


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


def test_truncate_and_rewrite_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = aged_workspace["mut_truncate"]
    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    old_digest = _direct_sha256(p)
    assert digest_cache.file_sha256(p) == old_digest
    assert digest_cache.file_sha256(p) == old_digest
    assert counter.calls == 1

    new_bytes = b"WWWW" * 1024
    p.write_bytes(new_bytes)  # O_TRUNC + write same size
    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p) == new_digest
    assert counter.calls == 2


def test_change_through_second_hard_link_is_miss(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = aged_workspace["mut_hardlink"]
    p2 = aged_workspace["mut_hardlink_link2"]
    assert p1.stat().st_ino == p2.stat().st_ino

    monkeypatch.setenv(digest_cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    counter = _ReadCounter(monkeypatch)

    old_digest = _direct_sha256(p1)
    assert digest_cache.file_sha256(p1) == old_digest
    assert counter.calls == 1
    # Reading via the second hard link reuses the inode's cached digest
    assert digest_cache.file_sha256(p2) == old_digest
    assert counter.calls == 1

    # Mutate through the second hard link (same size, even restoring mtime)
    orig_st = p1.stat()
    new_bytes = b"VVVV" * 1024
    with open(p2, "r+b") as handle:
        handle.seek(0)
        handle.write(new_bytes)
    os.utime(p2, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    new_digest = hashlib.sha256(new_bytes).hexdigest()
    assert digest_cache.file_sha256(p1) == new_digest
    assert counter.calls == 2


# ---------------------------------------------------------------------------
# 3. Racy rule & NFS clock skew conservatism
# ---------------------------------------------------------------------------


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

    # Within the 3 s racy window: returns right digest, must NOT store
    assert digest_cache.file_sha256(fresh) == expected
    assert counter.calls == 1
    assert digest_cache.file_sha256(fresh) == expected
    assert counter.calls == 2  # still a miss because previous call did not store

    # Wait past the 3 s window: now it stores and subsequent call hits
    time.sleep(3.2)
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
import json, sys
from rtpipeline import digest_cache
paths = json.loads(sys.stdin.read())
out = [[p, digest_cache.file_sha256(p)] for p in paths]
sys.stdout.write(json.dumps(out))
"""


def _spawn_hash_worker(cache_dir: Path, paths: list[str]) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env[digest_cache.CACHE_DIR_ENV] = str(cache_dir)
    env.pop(digest_cache.CACHE_MODE_ENV, None)
    repo_root = str(Path(digest_cache.__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    if repo_root not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = os.pathsep.join([repo_root, existing_pp]) if existing_pp else repo_root
    return subprocess.Popen(
        [sys.executable, "-c", _SUBPROCESS_HASH_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def test_concurrency_8_processes_2000_overlapping_files(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
) -> None:
    conc_dir = aged_workspace["concurrency_dir"]
    all_files = sorted(conc_dir.glob("f_*.bin"))
    assert len(all_files) == 2000

    # Ground truth computed directly
    expected = {str(p): _direct_sha256(p) for p in all_files}

    cache_dir = tmp_path / "concurrent_cache"
    # 8 overlapping subsets covering all 2,000 files (each worker hashes 750 files,
    # with heavy overlap across workers so every file is hashed by 3 workers).
    n_workers = 8
    subsets: list[list[str]] = []
    for w in range(n_workers):
        start = (w * 250) % 2000
        subsets.append([str(all_files[(start + offset) % 2000]) for offset in range(750)])

    procs = [_spawn_hash_worker(cache_dir, subset) for subset in subsets]
    results: list[list[list[str]]] = []
    for proc, subset in zip(procs, subsets):
        stdout, stderr = proc.communicate(input=json.dumps(subset), timeout=60)
        assert proc.returncode == 0, f"worker failed: {stderr}"
        results.append(json.loads(stdout))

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
    os.environ[digest_cache.CACHE_DIR_ENV] = str(cache_dir)
    io_before = _read_proc_self_io()
    for p in all_files:
        assert digest_cache.file_sha256(p) == expected[str(p)]
    io_after = _read_proc_self_io()
    # 2,000 files x ~1 KiB = ~2 MiB raw content, plus shard index ~260 KiB.
    # All 2,000 files hit in memory after loading shards once (< 1 MiB total read).
    assert (io_after["rchar"] - io_before["rchar"]) < 1024 * 1024


# ---------------------------------------------------------------------------
# Additional safety invariants: fstat failure, read error, mutation mid-read,
# non-regular files, unwritable cache dir, cross-process live append pickup
# ---------------------------------------------------------------------------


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
    proc = _spawn_hash_worker(cache_dir, [str(p1)])
    stdout, stderr = proc.communicate(input=json.dumps([str(p1)]), timeout=30)
    assert proc.returncode == 0, f"worker failed: {stderr}"
    assert json.loads(stdout) == [[str(p1), exp1]]

    # Now Process A looks up p1: misses in-memory index, refreshes shards, hits B's record!
    counter = _ReadCounter(monkeypatch)
    assert digest_cache.file_sha256(p1) == exp1
    assert counter.calls == 0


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


def test_all_connected_release_helpers_use_digest_cache_and_preserve_contracts(
    aged_workspace: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rtpipeline import (
        auto_rtstruct,
        clinical_prescription,
        config_dependencies,
        dvh_support,
        federation,
        meta,
        nifti_provenance,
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
