"""Regression tests for four "batch B" reliability bugs.

Bug 1 (utils.py) / Bug 2 (radiomics_parallel.py) — eager-submission timing bug:
    Both ``run_tasks_with_adaptive_workers`` and ``parallel_radiomics_for_course``
    submitted an entire batch to the executor up front, then stamped every
    future's "start time" immediately afterwards -- even though only ``workers``
    slots exist, so excess tasks sit queued behind the active ones. Measuring
    "task took Ns" (and, where a timeout is configured, killing on timeout) from
    that stamp therefore counted queue-wait time as if it were execution time,
    producing false "slow" warnings and possible false timeout-kills of tasks
    that were still queued, not actually running long. The fix submits lazily
    (at most ``workers``/``pool_size`` futures in flight) and stamps each
    future's start time at the moment it is actually submitted.

Bug 3 (radiomics_conda.py) — positional zip misattribution:
    ``_process_batch`` paired ``batch`` tasks with ``batch_results`` via
    positional ``zip()``. If a subprocess output line is dropped or unparseable
    (caught + only debug-logged upstream), ``batch_results`` is shorter than
    ``batch`` and every pairing after the gap shifts by one, misattributing ROI
    feature rows (and silently dropping the last task in the batch). The fix
    matches results back to tasks by the ``__roi_name__`` field the subprocess
    already echoes back, mirroring the pattern in radiomics_robustness.py.

Bug 4 (radiomics_conda.py) — non-atomic checkpoint write:
    ``RadiomicsCheckpoint._flush_buffer`` wrote the combined DataFrame straight
    to ``self.checkpoint_path`` via ``to_parquet``. A process killed mid-write
    truncates/corrupts that file, and ``_load_existing`` silently discards all
    prior checkpointed results on the next run. The fix writes to a temp file
    in the same directory and publishes it via ``os.replace()`` (atomic on
    POSIX), mirroring the tmp+replace pattern already used in
    ``auto_rtstruct.py``.

Bug 5 (utils.py) / Bug 6 (radiomics_parallel.py) — CRITICAL backfill regression:
    The lazy-submit fix for Bug 1/2 above submits the next task into a freed
    slot ("backfill") by calling ``executor.submit()`` directly inside the
    watchdog loop's ``try:``, with no ``except`` around that specific call. If a
    worker dies (OOM-killed, segfault) the pool becomes broken and
    ``executor.submit()`` raises (``BrokenProcessPool``) from that backfill
    call, which propagates uncaught out of the whole function -- silently
    losing every remaining/never-submitted task in the batch (the OLD eager
    upfront-submit code did not have this hole: it rode worker deaths through
    the futures' own ``result()`` calls). The fix guards the backfill submit:
    on a submit exception, stop backfilling and take the existing
    restart-with-a-fresh-pool path (unfinished/never-submitted tasks are
    requeued), exactly as the timeout path already does.
"""

import inspect
import logging
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace
from pathlib import Path

import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

import rtpipeline.radiomics as radiomics_mod
import rtpipeline.radiomics_conda as rc
import rtpipeline.radiomics_parallel as rp
import rtpipeline.utils as ru
from rtpipeline.config import PipelineConfig
from rtpipeline.course_contract import load_course_contract
from rtpipeline.layout import build_course_dirs
from rtpipeline.radiomics_conda import RadiomicsCheckpoint
from rtpipeline.radiomics_outcomes import RadiomicsCourseStatus
from course_contract_test_utils import (
    write_minimal_course_contract,
    write_synthetic_planning_ct,
)


def _write_contract(
    course_dir: Path, *, no_ct: bool = False, rtstruct: Path | None = None
) -> None:
    ct_dir = None if no_ct else write_synthetic_planning_ct(course_dir)
    write_minimal_course_contract(
        course_dir, planning_ct_dir=ct_dir, authoritative_rtstruct=rtstruct
    )

_RTSTRUCT_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.3"


def test_radiomics_roi_timeout_scales_with_estimated_resampled_voxels():
    """Large masks receive more time, while floor and ceiling remain bounded."""
    base = 600
    assert rp._scaled_roi_timeout(base, 1_000) == base
    assert rp._scaled_roi_timeout(base, 100_000) == base
    assert rp._scaled_roi_timeout(base, 300_000) == 1_800
    assert rp._scaled_roi_timeout(base, 10_000_000) == 3_600


# ---- Bug 1: run_tasks_with_adaptive_workers lazy-submit timing ----------------------------

def _scripted_clock(values):
    """A fake perf_counter() that returns `values` in order (clamping to the last
    value if called more times than scripted). Since only the function under test
    calls this clock (the fake `func` below never touches it), the call sequence
    is fully deterministic -- no real-clock/thread races involved."""
    state = {"i": 0}

    def _clock() -> float:
        i = min(state["i"], len(values) - 1)
        state["i"] += 1
        return values[i]

    return _clock


def test_adaptive_workers_measures_own_runtime_not_queue_wait(monkeypatch, caplog):
    """REGRESSION: with more tasks than workers, a task's measured duration must
    reflect its own execution time, not the time it spent queued behind an
    earlier, slower task. Under the pre-fix eager submission, BOTH futures were
    stamped with (almost) the same start time before either began running, so
    the instant second task's measured duration included the first task's
    entire runtime -- a false "slow" warning.

    The perf_counter() call sequence for this scenario (2 items, 1 worker, no
    timeout, use_processes=False) is: start, task0's submit-stamp, last_heartbeat,
    "now" once task0 is observed done, task1's backfill submit-stamp, "now" once
    task1 is observed done -- verified empirically against the current
    implementation. Scripting these 6 values makes task0 "run" for 500s (call 4 -
    call 2) while task1 is backfilled only once task0 finishes (call 5 == call 4)
    and itself takes ~0s (call 6 - call 5).
    """
    clock_values = [0.0, 0.0, 0.0, 500.0, 500.0, 500.0]
    monkeypatch.setattr(ru, "perf_counter", _scripted_clock(clock_values))

    def func(idx):
        return "slow-done" if idx == 0 else "instant-done"

    with caplog.at_level(logging.INFO, logger="rtpipeline.utils"):
        results = ru.run_tasks_with_adaptive_workers(
            "batch-b-timing-test", [0, 1], func,
            max_workers=1, min_workers=1, use_processes=False,
        )

    assert results == ["slow-done", "instant-done"]

    slow_messages = [
        r.getMessage() for r in caplog.records
        if "took" in r.getMessage() and "(slow)" in r.getMessage()
    ]
    assert any("task #1 " in m for m in slow_messages), (
        "sanity check: task #1's genuine 500s runtime should still be reported as slow"
    )
    assert not any("task #2 " in m for m in slow_messages), (
        "task #2 (instant) must not be reported slow -- its measured duration must "
        "reflect its own runtime, not task #1's queue-wait/execution time"
    )


def test_adaptive_workers_lazy_submit_source_guard():
    """Regression guard: the eager `{fut: ex.submit(...) for idx in current_indices}`
    dict comprehension (which stamps every future's start time immediately after
    submitting the whole batch) must not reappear."""
    src = inspect.getsource(ru.run_tasks_with_adaptive_workers)
    assert "future_to_idx = {ex.submit(func, seq[idx]): idx for idx in current_indices}" not in src
    assert "_submit_next(" in src


# ---- Bug 2: parallel_radiomics_for_course lazy-submit timing ------------------------------

class _FakeFuture:
    def __init__(self, task):
        self.task = task


class _FakeExecutor:
    def __init__(self):
        self.submitted = []

    def submit(self, fn, task):
        self.submitted.append((fn, task))
        return _FakeFuture(task)


def test_submit_lazy_stamps_start_time_at_submission_not_upfront(monkeypatch):
    """Focused test of the submission/timing helper introduced for the fix: each
    future's start time must be recorded when IT is submitted, not when the
    whole batch is enumerated (the anti-pattern this replaces)."""
    clock = {"t": 0.0}

    def fake_monotonic():
        clock["t"] += 1.0
        return clock["t"]

    monkeypatch.setattr(rp.time, "monotonic", fake_monotonic)

    executor = _FakeExecutor()
    pending = iter(["a", "b", "c"])
    futures = {}
    task_start = {}

    first = rp._submit_lazy(executor, pending, str, futures, task_start, 2)
    assert len(first) == 2
    assert futures[first[0]] == "a"
    assert futures[first[1]] == "b"
    assert task_start[first[0]] == 1.0
    assert task_start[first[1]] == 2.0

    # Simulate a slot freeing up much later: the backfilled future's start time
    # must reflect THAT later moment, not the initial submission batch.
    clock["t"] = 500.0
    second = rp._submit_lazy(executor, pending, str, futures, task_start, 5)
    assert len(second) == 1, "only one task ('c') remains in `pending`"
    assert futures[second[0]] == "c"
    assert task_start[second[0]] == 501.0
    assert executor.submitted == [(str, "a"), (str, "b"), (str, "c")]


def test_parallel_radiomics_uses_lazy_submit_helper_source_guard():
    """Regression guard: parallel_radiomics_for_course must submit ROI tasks via
    _submit_lazy, not the eager `for task in pending_tasks: futures[executor.submit(...)]`
    loop that stamped every future's start time before slots actually freed up."""
    src = inspect.getsource(rp.parallel_radiomics_for_course)
    assert "_submit_lazy(" in src
    assert "task_start = {fut: time.monotonic() for fut in futures}" not in src


# ---- Bug 3: _process_batch task-index matching (not positional zip / bare roi_name) -------
#
# H remediation: matching purely by __roi_name__ (the original Bug 3 fix) is still
# ambiguous when a batch has two same-named ROIs (the module documents roi_name is not
# guaranteed unique). extract_radiomics_batch_with_conda now injects a unique
# `__task_index__` per task and the subprocess echoes it back; _process_batch (and the
# sequential batch-mode branch of process_radiomics_batch, which now delegates to
# _process_batch instead of its own positional zip) matches by that index instead.

def test_process_batch_matches_by_roi_name_not_position(monkeypatch):
    """REGRESSION: a dropped/unparseable subprocess output line must not shift
    every subsequent (task, features) pairing. The middle task's result is
    missing here; the fix must still attribute the surviving results correctly
    and leave the missing one absent (not mislabeled)."""
    batch = [
        {"roi_name": "CTV", "params_file": None},
        {"roi_name": "BLADDER", "params_file": None},
        {"roi_name": "RECTUM", "params_file": None},
    ]
    # BLADDER's (index 1) output line was dropped/unparseable upstream.
    incomplete_results = [
        {"__status__": "success", "__roi_name__": "CTV", "__task_index__": 0, "feat": 1.0},
        {"__status__": "success", "__roi_name__": "RECTUM", "__task_index__": 2, "feat": 3.0},
    ]
    monkeypatch.setattr(
        rc, "extract_radiomics_batch_with_conda",
        lambda tasks, params_file=None: incomplete_results,
    )

    pairs = rc._process_batch(batch)

    assert len(pairs) == 3, "every input task must produce one (task, features) pair"
    by_roi = {task["roi_name"]: features for task, features in pairs}
    assert by_roi["CTV"] is not None and by_roi["CTV"]["feat"] == 1.0
    assert by_roi["RECTUM"] is not None and by_roi["RECTUM"]["feat"] == 3.0
    assert by_roi["BLADDER"] is None, "missing result must be absent, not another ROI's data"


def test_process_batch_preserves_order_when_nothing_dropped(monkeypatch):
    """Sanity check: with a complete result set, matching-by-task-index reproduces
    the same (task, features) pairing the old positional zip would have."""
    batch = [
        {"roi_name": "A", "params_file": None},
        {"roi_name": "B", "params_file": None},
    ]
    full_results = [
        {"__status__": "success", "__roi_name__": "A", "__task_index__": 0, "feat": 10.0},
        {"__status__": "success", "__roi_name__": "B", "__task_index__": 1, "feat": 20.0},
    ]
    monkeypatch.setattr(
        rc, "extract_radiomics_batch_with_conda",
        lambda tasks, params_file=None: full_results,
    )

    pairs = rc._process_batch(batch)
    assert [(t["roi_name"], f["feat"]) for t, f in pairs] == [("A", 10.0), ("B", 20.0)]


def test_process_batch_duplicate_roi_names_do_not_cross_assign(monkeypatch):
    """H: roi_name is documented as not guaranteed unique within a batch. Two tasks
    share a name; the FIRST occurrence's (index 0) line is the one dropped, and only
    the SECOND occurrence's (index 1) result survives. Name-based FIFO matching would
    hand index 1's real result to index 0 (the wrong task) and then report index 1 as
    missing (also wrong) -- __task_index__ matching must keep them distinct regardless
    of which occurrence of the shared name actually produced a result."""
    batch = [
        {"roi_name": "GTV", "params_file": None},   # index 0 (dropped upstream)
        {"roi_name": "GTV", "params_file": None},   # index 1 (duplicate name, survives)
        {"roi_name": "BODY", "params_file": None},  # index 2
    ]
    results = [
        {"__status__": "success", "__roi_name__": "GTV", "__task_index__": 1, "feat": 2.0},
        {"__status__": "success", "__roi_name__": "BODY", "__task_index__": 2, "feat": 3.0},
    ]
    monkeypatch.setattr(
        rc, "extract_radiomics_batch_with_conda",
        lambda tasks, params_file=None: results,
    )

    pairs = rc._process_batch(batch)

    assert len(pairs) == 3
    assert pairs[0][1] is None, "first GTV's dropped result must stay missing, not borrow the second GTV's"
    assert pairs[1][1] is not None and pairs[1][1]["feat"] == 2.0, "second GTV keeps its own result"
    assert pairs[2][1] is not None and pairs[2][1]["feat"] == 3.0


def test_process_radiomics_batch_sequential_uses_process_batch_source_guard():
    """Regression guard: the sequential/one-worker batch-mode branch must delegate to
    _process_batch's index-based matching, not its own `for task, features in
    zip(tasks_list, batch_results)` (which is positionally vulnerable exactly like the
    already-fixed _process_batch used to be, and does not exist for duplicate roi_names)."""
    src = inspect.getsource(rc.process_radiomics_batch)
    assert "for task, features in zip(tasks_list, batch_results)" not in src
    assert "_process_batch(tasks_list)" in src


def test_process_radiomics_batch_sequential_dropped_result_fails_closed(tmp_path, monkeypatch):
    """A dropped required ROI result invalidates the course table."""
    monkeypatch.setattr(rc, "check_radiomics_env", lambda *a, **k: True)
    monkeypatch.setattr(
        rc, "extract_radiomics_batch_with_conda",
        lambda tasks, params_file=None: [
            # BLADDER (index 1) output line dropped/unparseable upstream.
            {"__status__": "success", "__roi_name__": "CTV", "__task_index__": 0, "original_firstorder_Mean": 1.0},
            {"__status__": "success", "__roi_name__": "RECTUM", "__task_index__": 2, "original_firstorder_Mean": 3.0},
        ],
    )

    tasks = [
        {"image_path": "i", "mask_path": "m", "roi_name": name, "cleanup": False,
         "metadata": {"segmentation_source": "Manual", "roi_original_name": name}}
        for name in ("CTV", "BLADDER", "RECTUM")
    ]
    output_path = tmp_path / "radiomics_ct.xlsx"

    output_path.write_text("stale", encoding="utf-8")
    with pytest.raises(radiomics_mod.RadiomicsCourseExtractionError, match="BLADDER"):
        rc.process_radiomics_batch(
            tasks, output_path, sequential=True, max_workers=1, enable_heartbeat=False,
        )
    assert not output_path.exists()


# ---- Bug 4: RadiomicsCheckpoint atomic flush ----------------------------------------------

def test_checkpoint_flush_writes_via_temp_and_replace_source_guard():
    src = inspect.getsource(RadiomicsCheckpoint._flush_buffer)
    assert "os.replace(" in src, "_flush_buffer must publish via os.replace(), not write in place"
    assert "combined_df.to_parquet(self.checkpoint_path" not in src, (
        "must not write the final parquet path directly (non-atomic; truncates on a kill mid-write)"
    )


def test_checkpoint_flush_leaves_prior_checkpoint_intact_on_simulated_crash(tmp_path, monkeypatch):
    """A pre-existing valid checkpoint must never be left truncated/corrupted by a
    write that fails partway through publishing (simulated kill between writing
    the temp file and the atomic rename)."""
    cp_path = tmp_path / "checkpoint.parquet"
    cp = RadiomicsCheckpoint(cp_path, buffer_size=1)
    cp.add_result({"roi_name": "CTV", "value": 1.0})
    cp.flush()
    assert cp_path.exists()
    original_bytes = cp_path.read_bytes()

    def boom(*_args, **_kwargs):
        raise OSError("simulated crash mid-publish")

    monkeypatch.setattr(rc.os, "replace", boom)

    from rtpipeline.durable_progress import DurableProgressError
    with pytest.raises(DurableProgressError, match="DURABLE_WRITE_FAILED") as failure:
        cp.add_result({"roi_name": "BLADDER", "value": 2.0})
        cp.flush()
    assert isinstance(failure.value.__cause__, OSError)

    assert cp_path.read_bytes() == original_bytes, (
        "the previously-published checkpoint must be untouched by the failed flush"
    )
    leftovers = list(tmp_path.glob(f".{cp_path.name}.*.tmp"))
    assert leftovers == [], "no temp file should remain after the failed publish"


def test_checkpoint_flush_leaves_no_temp_file_on_success(tmp_path):
    """Happy path: after a successful flush, only the final checkpoint file exists
    (the temp file was renamed away, not left behind)."""
    cp_path = tmp_path / "checkpoint.parquet"
    cp = RadiomicsCheckpoint(cp_path, buffer_size=1)
    cp.add_result({"roi_name": "CTV", "value": 1.0})
    cp.flush()

    assert cp_path.exists()
    leftovers = list(tmp_path.glob(f".{cp_path.name}.*.tmp"))
    assert leftovers == []


# ---- Bug 5/6: CRITICAL backfill regression -- a dead worker must not lose the batch -------

def _identity(x):
    """Module-level (picklable) stand-in task function for run_tasks_with_adaptive_workers."""
    return x


class _SyncExecutor:
    """Fake process-pool-like executor: submit() completes synchronously and returns a
    real, already-done concurrent.futures.Future (so concurrent.futures.wait() behaves
    correctly), with no actual subprocess/threading involved -- fully deterministic.
    After `break_after` successful submits, submit() raises BrokenProcessPool, simulating
    a worker dying (OOM-killed/segfault) partway through a batch.

    If `result_fn` is given, it computes the future's result instead of the submitted
    `fn` -- needed when the real submitted callable (e.g. radiomics_parallel._extract_one)
    only works inside a worker process set up via `initializer=`, which this fake never
    runs; a plain `fn` like `_identity` above can just be called directly (result_fn=None).
    """

    def __init__(self, break_after=None, result_fn=None, **_kwargs):
        self._break_after = break_after
        self._result_fn = result_fn
        self.calls = 0

    def submit(self, fn, item):
        self.calls += 1
        if self._break_after is not None and self.calls > self._break_after:
            raise BrokenProcessPool("simulated dead worker")
        fut = Future()
        compute = self._result_fn if self._result_fn is not None else fn
        try:
            fut.set_result(compute(item))
        except Exception as exc:  # pragma: no cover - not exercised by these tests
            fut.set_exception(exc)
        return fut

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class _RecoverableBrokenPoolFactory:
    """Stands in for ProcessPoolExecutor: the FIRST pool created is flaky (breaks after
    `break_after` submits); every pool created after that (i.e. the fresh pool from a
    restart) works normally, simulating a successful recovery."""

    def __init__(self, break_after: int, result_fn=None):
        self._break_after = break_after
        self._result_fn = result_fn
        self.created = 0

    def __call__(self, max_workers=None, mp_context=None, **_kwargs):
        self.created += 1
        break_after = self._break_after if self.created == 1 else None
        return _SyncExecutor(break_after=break_after, result_fn=self._result_fn)


def test_adaptive_workers_recovers_from_broken_pool_during_backfill(monkeypatch):
    """CRITICAL regression: a worker dying mid-batch makes the NEXT executor.submit()
    (the backfill call) raise BrokenProcessPool. Pre-fix this propagated straight out of
    run_tasks_with_adaptive_workers (uncaught -- the backfill submit had a `try` with no
    `except`, only a `finally`), silently losing every remaining/never-submitted task.
    The fix must catch it, restart with a fresh pool, and requeue everything unfinished
    so no task is lost. This test fails on the un-remediated code (raises BrokenProcessPool
    out of the function instead of returning results)."""
    factory = _RecoverableBrokenPoolFactory(break_after=2)  # both initial submits succeed
    monkeypatch.setattr(ru, "ProcessPoolExecutor", factory)

    results = ru.run_tasks_with_adaptive_workers(
        "backfill-broken-pool-test", [0, 1, 2, 3], _identity,
        max_workers=2, min_workers=1, use_processes=True,
    )

    assert results == [0, 1, 2, 3], "no task may be silently lost when the pool breaks mid-backfill"
    assert factory.created == 2, "must have restarted with a fresh pool after the break"


def test_adaptive_workers_backfill_submit_guarded_source_guard():
    """Regression guard: the backfill submit loop must not be a bare
    `for _ in range(len(done)): new_fut = _submit_next()` with no exception guard -- that
    is exactly the shape that let a BrokenProcessPool escape uncaught."""
    src = inspect.getsource(ru.run_tasks_with_adaptive_workers)
    assert "except Exception as exc:" in src
    assert "restart_due_to_pool_failure" in src


def _write_rtstruct_with_rois(
    path: Path, roi_names: list[str], source_series_uid: str | None = None
) -> Path:
    meta = FileMetaDataset()
    sop_uid = generate_uid()
    meta.MediaStorageSOPClassUID = _RTSTRUCT_SOP_CLASS_UID
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = _RTSTRUCT_SOP_CLASS_UID
    ds.SOPInstanceUID = sop_uid
    ds.Modality = "RTSTRUCT"
    rois = Sequence()
    for i, name in enumerate(roi_names, start=1):
        roi = Dataset()
        roi.ROINumber = i
        roi.ROIName = name
        rois.append(roi)
    ds.StructureSetROISequence = rois
    contours = Sequence()
    for i in range(1, len(roi_names) + 1):
        contour_roi = Dataset()
        contour_roi.ReferencedROINumber = i
        contour = Dataset()
        contour.ContourGeometricType = "CLOSED_PLANAR"
        contour.NumberOfContourPoints = 3
        contour.ContourData = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        contour_roi.ContourSequence = Sequence([contour])
        contours.append(contour_roi)
    ds.ROIContourSequence = contours
    if source_series_uid:
        series = Dataset()
        series.SeriesInstanceUID = source_series_uid
        study = Dataset()
        study.RTReferencedSeriesSequence = Sequence([series])
        reference = Dataset()
        reference.RTReferencedStudySequence = Sequence([study])
        ds.ReferencedFrameOfReferenceSequence = Sequence([reference])
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), write_like_original=False)
    return path


@pytest.mark.requires_radiomics_env
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_parallel_radiomics_recovers_from_broken_pool_during_backfill(tmp_path, monkeypatch):
    """Same CRITICAL regression, end-to-end through parallel_radiomics_for_course: a
    worker dying mid-batch must not lose ROI tasks. Fails on the un-remediated code
    (BrokenProcessPool propagates out of parallel_radiomics_for_course)."""
    course_dir = tmp_path / "course"
    course_dirs = build_course_dirs(course_dir)
    course_dirs.dicom_ct.mkdir(parents=True, exist_ok=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"test fixture")
    roi_names = ["liver", "spleen", "urinary_bladder", "femur_left"]
    _write_contract(course_dir)
    contract = load_course_contract(course_dir)
    planning_uid = str(contract.planning_ct["series_instance_uid"])
    _write_rtstruct_with_rois(course_dir / "RS_auto.dcm", roi_names, planning_uid)

    config = PipelineConfig(dicom_root=tmp_path / "dicom", output_root=tmp_path / "out", logs_root=tmp_path / "logs")

    # Bypass the real PyRadiomics extractor construction / NumPy-version routing -- this
    # test targets the submit/recovery control flow, not feature extraction itself.
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *a, **kw: object())
    monkeypatch.setattr(
        rp,
        "effective_parameter_hashes_for_arms",
        lambda *_args, **_kwargs: {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())

    # result_fn stands in for the real _extract_one (which only works inside a worker
    # process initialized via initializer=); it just echoes back a minimal, valid row.
    factory = _RecoverableBrokenPoolFactory(
        break_after=2,
        result_fn=lambda task: rp._status_records(task, "success", "test success"),
    )
    monkeypatch.setattr(rp, "ProcessPoolExecutor", factory)

    outcome = rp.parallel_radiomics_for_course(config, course_dir, max_workers=2)

    assert factory.created == 2, "must have restarted with a fresh pool after the break"
    assert outcome.status is RadiomicsCourseStatus.EXTRACTED
    assert outcome.output_path is not None and outcome.output_path.exists()

    import pandas as pd  # type: ignore

    df = pd.read_parquet(outcome.output_path.with_suffix(".parquet"), engine="pyarrow")
    assert sorted(set(df["roi_original_name"].tolist())) == sorted(roi_names), (
        "every ROI task must be recovered after the broken pool -- none silently lost"
    )



class _KilledWorkerExecutor:
    """A pool whose worker is killed while it runs the task: the future ends with
    BrokenProcessPool, as it does when the operating system kills a worker process."""

    def __init__(self, healthy, result_fn):
        self._healthy = healthy
        self._result_fn = result_fn

    def submit(self, fn, item):
        fut = Future()
        if self._healthy:
            fut.set_result(self._result_fn(item))
        else:
            fut.set_exception(BrokenProcessPool("A process in the process pool was terminated abruptly"))
        return fut

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class _KilledWorkerPoolFactory:
    """The first `kills` pools lose their worker; later pools work."""

    def __init__(self, kills, result_fn):
        self._kills = kills
        self._result_fn = result_fn
        self.created = 0

    def __call__(self, max_workers=None, mp_context=None, **_kwargs):
        self.created += 1
        return _KilledWorkerExecutor(self.created > self._kills, self._result_fn)


@pytest.mark.requires_radiomics_env
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_parallel_radiomics_fails_the_course_when_the_pool_keeps_breaking(tmp_path, monkeypatch):
    """A worker killed every time (an ROI that exhausts host memory) must end the course
    with an error after a bounded number of rounds. Before the bound the same round was
    repeated without end and without any record."""
    course_dir = tmp_path / "course"
    course_dirs = build_course_dirs(course_dir)
    course_dirs.dicom_ct.mkdir(parents=True, exist_ok=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"test fixture")
    roi_names = ["liver", "spleen", "urinary_bladder", "femur_left"]
    _write_contract(course_dir)
    contract = load_course_contract(course_dir)
    planning_uid = str(contract.planning_ct["series_instance_uid"])
    _write_rtstruct_with_rois(course_dir / "RS_auto.dcm", roi_names, planning_uid)

    config = PipelineConfig(dicom_root=tmp_path / "dicom", output_root=tmp_path / "out", logs_root=tmp_path / "logs")

    # Bypass the real PyRadiomics extractor construction / NumPy-version routing -- this
    # test targets the submit/recovery control flow, not feature extraction itself.
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *a, **kw: object())
    monkeypatch.setattr(
        rp,
        "effective_parameter_hashes_for_arms",
        lambda *_args, **_kwargs: {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())

    factory = _KilledWorkerPoolFactory(
        kills=10 ** 6,
        result_fn=lambda task: rp._status_records(task, "success", "test success"),
    )
    monkeypatch.setattr(rp, "ProcessPoolExecutor", factory)

    with pytest.raises(rp.RadiomicsCourseExtractionError, match="worker pool broke 3 times in a row"):
        rp.parallel_radiomics_for_course(config, course_dir, max_workers=2)

    assert factory.created == rp.MAX_POOL_BREAKS_WITHOUT_PROGRESS == 3
    assert not (course_dir / "radiomics_ct.parquet").exists(), "no table may be published for the failed course"


@pytest.mark.requires_radiomics_env
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_parallel_radiomics_survives_two_pool_breaks_without_progress(tmp_path, monkeypatch):
    """A kill that passes is still recovered: two rounds lost in a row, the third completes."""
    course_dir = tmp_path / "course"
    course_dirs = build_course_dirs(course_dir)
    course_dirs.dicom_ct.mkdir(parents=True, exist_ok=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"test fixture")
    roi_names = ["liver", "spleen", "urinary_bladder", "femur_left"]
    _write_contract(course_dir)
    contract = load_course_contract(course_dir)
    planning_uid = str(contract.planning_ct["series_instance_uid"])
    _write_rtstruct_with_rois(course_dir / "RS_auto.dcm", roi_names, planning_uid)

    config = PipelineConfig(dicom_root=tmp_path / "dicom", output_root=tmp_path / "out", logs_root=tmp_path / "logs")

    # Bypass the real PyRadiomics extractor construction / NumPy-version routing -- this
    # test targets the submit/recovery control flow, not feature extraction itself.
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *a, **kw: object())
    monkeypatch.setattr(
        rp,
        "effective_parameter_hashes_for_arms",
        lambda *_args, **_kwargs: {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())

    factory = _KilledWorkerPoolFactory(
        kills=2,
        result_fn=lambda task: rp._status_records(task, "success", "test success"),
    )
    monkeypatch.setattr(rp, "ProcessPoolExecutor", factory)

    outcome = rp.parallel_radiomics_for_course(config, course_dir, max_workers=2)

    assert factory.created == 3
    assert outcome.status is RadiomicsCourseStatus.EXTRACTED
    import pandas as pd  # type: ignore

    df = pd.read_parquet(outcome.output_path.with_suffix(".parquet"), engine="pyarrow")
    assert sorted(set(df["roi_original_name"].tolist())) == sorted(roi_names)


def _dual_arm_roi_task(tmp_path, *, course_dir=None):
    course = Path(course_dir) if course_dir is not None else tmp_path
    return rp._RoiTask(
        "Manual",
        str(tmp_path / "RS.dcm"),
        "PTV",
        str(course),
        "test-series",
        "test-mask",
        "test-roi",
        rp.classify_ct_roi("Manual", "PTV"),
        "test-run",
        "test-revision",
        {
            "primary_resegmented": "test-primary",
            "sensitivity_raw": "test-sensitivity",
        },
        {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )


def test_parallel_worker_mask_read_exception_raises_region_failure(monkeypatch, tmp_path):
    class Builder:
        def get_roi_mask_by_name(self, _roi_name):
            raise ValueError("corrupt contour data")

    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update({"img": object(), "extractor": object(), "skip_rois": set()})
    monkeypatch.setattr(rp, "_get_builder", lambda _path: Builder())
    task = _dual_arm_roi_task(tmp_path)

    with pytest.raises(rp.RadiomicsRegionExtractionError, match="could not be read.*corrupt contour data"):
        rp._extract_one_uncached(task)


def test_parallel_worker_missing_mask_raises_region_failure(monkeypatch, tmp_path):
    class Builder:
        def get_roi_mask_by_name(self, _roi_name):
            return None

    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update({"img": object(), "extractor": object(), "skip_rois": set()})
    monkeypatch.setattr(rp, "_get_builder", lambda _path: Builder())
    task = _dual_arm_roi_task(tmp_path)

    with pytest.raises(rp.RadiomicsRegionExtractionError, match="did not provide a mask"):
        rp._extract_one_uncached(task)


def test_parallel_worker_missing_builder_raises_region_failure(monkeypatch, tmp_path):
    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update({"img": object(), "extractor": object(), "skip_rois": set()})
    monkeypatch.setattr(rp, "_get_builder", lambda _path: None)
    task = _dual_arm_roi_task(tmp_path)

    with pytest.raises(rp.RadiomicsRegionExtractionError, match="structure builder is unavailable"):
        rp._extract_one_uncached(task)


def test_parallel_worker_empty_mask_raises_region_failure(monkeypatch, tmp_path):
    """Every enumerated ROI task is required: an empty mask is a course-level failure.

    _RoiTask carries no required/optional flag, and enumeration only ever emits ROIs
    that must be extracted, so an empty mask can never be downgraded to an observed
    status row — that would publish a course silently missing a structure.
    """
    import numpy as np
    import SimpleITK as sitk

    class Builder:
        def get_roi_mask_by_name(self, _roi_name):
            return np.zeros((2, 2, 2), dtype=bool)

    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update({"img": sitk.Image([2, 2, 2], sitk.sitkInt16), "extractor": object(), "skip_rois": set()})
    monkeypatch.setattr(rp, "_get_builder", lambda _path: Builder())
    task = _dual_arm_roi_task(tmp_path)

    with pytest.raises(rp.RadiomicsRegionExtractionError, match="empty required mask"):
        rp._extract_one_uncached(task)


def test_parallel_worker_undersized_mask_returns_observed_status(monkeypatch, tmp_path):
    """Companion to the empty-mask contract: the fail-closed rule is scoped to masks
    that are genuinely EMPTY. A present-but-undersized ROI is still a real observation
    and must be reported as a status row, not raised, so a legitimately tiny structure
    cannot fail an otherwise complete course."""
    import numpy as np
    import SimpleITK as sitk

    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[0, 0, :3] = True  # 3 voxels: non-empty but below the configured minimum

    class Builder:
        def get_roi_mask_by_name(self, _roi_name):
            return mask

    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update(
        {"img": sitk.Image([4, 4, 4], sitk.sitkInt16), "extractor": object(), "skip_rois": set(), "min_voxels": 120}
    )
    monkeypatch.setattr(rp, "_get_builder", lambda _path: Builder())
    task = _dual_arm_roi_task(tmp_path)

    records = rp._extract_one_uncached(task)

    assert len(records) == 2
    assert {record["extraction_arm"] for record in records} == {
        "primary_resegmented",
        "sensitivity_raw",
    }
    assert {record["extraction_status"] for record in records} == {
        "below_minimum_voxels"
    }
    assert {record["native_mask_voxel_count"] for record in records} == {3}
    assert {record["segmentation_source"] for record in records} == {"Manual"}
    assert {record["roi_original_name"] for record in records} == {"PTV"}


def test_parallel_worker_declared_skip_returns_status(monkeypatch, tmp_path):
    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update({"img": object(), "extractor": object(), "skip_rois": {"ptv"}})
    monkeypatch.setattr(rp, "_get_builder", lambda _path: object())
    task = _dual_arm_roi_task(tmp_path)

    records = rp._extract_one_uncached(task)

    assert len(records) == 2
    assert {record["extraction_status"] for record in records} == {"declared_skip"}
    assert {record["roi_original_name"] for record in records} == {"PTV"}


def test_roi_time_limit_inside_a_feature_computation_is_a_timeout_not_a_missing_feature(tmp_path, monkeypatch):
    """The alarm fires while the extractor computes a feature. PyRadiomics catches
    Exception around each feature, so an Exception from the alarm used to become one
    missing value (accepted for MCC) in a row that completed as a success."""
    import time

    monkeypatch.setattr(rp, "_scaled_roi_timeout", lambda _base, _voxels: 1)
    import numpy as np
    import SimpleITK as sitk
    import rtpipeline.radiomics_ct_contract as contract

    class Image:
        def GetSpacing(self):
            return (1.0, 1.0, 1.0)

    class Extractor:
        def __init__(self):
            self.settings = {
                "resampledPixelSpacing": (1.0, 1.0, 1.0),
                "minimumROISize": 1,
                "minimumROIDimensions": 1,
            }
            self.enabledFeatures = {"shape": [], "firstorder": []}

        def disableAllImageTypes(self):
            return None

        def enableImageTypeByName(self, *_args, **_kwargs):
            return None

        def disableAllFeatures(self):
            self.enabledFeatures = {}

        def enableFeatureClassByName(self, name):
            self.enabledFeatures = {name: []}

        def execute(self, _image, _mask):
            if set(self.enabledFeatures) == {"shape"}:
                return {"original_shape_MeshVolume": 125.0}
            # As PyRadiomics does for every feature: an Exception raised while the
            # feature is computed is caught and the feature recorded as missing.
            try:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    time.sleep(0.01)
                value = 0.5
            except Exception:
                value = float("nan")
            return {"original_firstorder_Mean": 42.0, "original_glcm_MCC": value}

    class Builder:
        def get_roi_mask_by_name(self, _roi_name):
            return np.ones((5, 5, 5), dtype=bool)

    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update(
        {
            "img": sitk.Image([5, 5, 5], sitk.sitkInt16),
            "extractor": Extractor(),
            "skip_rois": set(),
            "min_voxels": 1,
            "max_voxels": 1000,
            "base_timeout": 1,
            "config": SimpleNamespace(),
        }
    )
    monkeypatch.setattr(rp, "_get_builder", lambda _path: Builder())
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *_a, **_k: Extractor())
    monkeypatch.setattr(rp, "mask_is_cropped", lambda _mask: False)
    monkeypatch.setattr(
        contract,
        "resampled_mask_qc",
        lambda *_a, **_k: {
            "morphologic_resampled_voxel_count": 125,
            "resegment_after_count": 125,
            "resegment_below_lower_count": 0,
            "resegment_above_upper_count": 0,
            "resegment_nonfinite_count": 0,
            "components_26_before": 1,
            "components_26_after": 1,
            "largest_component_voxel_count_before": 125,
            "largest_component_voxel_count_after": 125,
            "largest_component_retained_fraction": 1.0,
            "resegment_retained_fraction": 1.0,
            "largest_component_fraction_after": 1.0,
            "component_count_increased": False,
            "observed_roi_dimensions_after_resegmentation": 3,
        },
    )
    monkeypatch.setattr(
        contract,
        "_runtime_versions",
        lambda: {
            "pyradiomics_version": "test",
            "simpleitk_version": "test",
            "numpy_version": np.__version__,
        },
    )
    task = _dual_arm_roi_task(
        tmp_path, course_dir=tmp_path / "patient" / "course"
    )

    started = time.monotonic()
    with pytest.raises(rp.RadiomicsRegionExtractionError) as caught:
        rp._extract_one_uncached(task)
    assert caught.value.failure_kind == "timeout"
    assert time.monotonic() - started < 15, "the limit must end the extraction, not be swallowed"


def test_parallel_success_record_uses_public_feature_schema_only(monkeypatch, tmp_path):
    import numpy as np
    import SimpleITK as sitk
    import rtpipeline.radiomics_ct_contract as contract

    class Image:
        def GetSpacing(self):
            return (1.0, 1.0, 1.0)

    class Extractor:
        def __init__(self):
            self.settings = {
                "resampledPixelSpacing": (1.0, 1.0, 1.0),
                "minimumROISize": 1,
                "minimumROIDimensions": 1,
            }
            self.enabledFeatures = {"shape": [], "firstorder": []}

        def disableAllImageTypes(self):
            return None

        def enableImageTypeByName(self, *_args, **_kwargs):
            return None

        def disableAllFeatures(self):
            self.enabledFeatures = {}

        def enableFeatureClassByName(self, name):
            self.enabledFeatures = {name: []}

        def execute(self, _image, _mask):
            if set(self.enabledFeatures) == {"shape"}:
                return {"original_shape_MeshVolume": 125.0}
            return {"original_firstorder_Mean": 42.0}

    class Builder:
        def get_roi_mask_by_name(self, _roi_name):
            return np.ones((5, 5, 5), dtype=bool)

    rp._WORKER_STATE.clear()
    rp._WORKER_STATE.update(
        {
            "img": sitk.Image([5, 5, 5], sitk.sitkInt16),
            "extractor": Extractor(),
            "skip_rois": set(),
            "min_voxels": 1,
            "max_voxels": 1000,
            "base_timeout": 600,
            "config": SimpleNamespace(),
        }
    )
    monkeypatch.setattr(rp, "_get_builder", lambda _path: Builder())
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *_a, **_k: Extractor())
    monkeypatch.setattr(rp, "mask_is_cropped", lambda _mask: False)
    monkeypatch.setattr(
        contract,
        "resampled_mask_qc",
        lambda *_a, **_k: {
            "morphologic_resampled_voxel_count": 125,
            "resegment_after_count": 125,
            "resegment_below_lower_count": 0,
            "resegment_above_upper_count": 0,
            "resegment_nonfinite_count": 0,
            "components_26_before": 1,
            "components_26_after": 1,
            "largest_component_voxel_count_before": 125,
            "largest_component_voxel_count_after": 125,
            "largest_component_retained_fraction": 1.0,
            "resegment_retained_fraction": 1.0,
            "largest_component_fraction_after": 1.0,
            "component_count_increased": False,
            "observed_roi_dimensions_after_resegmentation": 3,
        },
    )
    monkeypatch.setattr(
        contract,
        "_runtime_versions",
        lambda: {
            "pyradiomics_version": "test",
            "simpleitk_version": "test",
            "numpy_version": np.__version__,
        },
    )
    task = _dual_arm_roi_task(
        tmp_path, course_dir=tmp_path / "patient" / "course"
    )

    records = rp._extract_one_uncached(task)

    assert len(records) == 2
    assert {record["extraction_arm"] for record in records} == {
        "primary_resegmented",
        "sensitivity_raw",
    }
    assert {record["original_firstorder_Mean"] for record in records} == {42.0}
    assert {record["original_shape_MeshVolume"] for record in records} == {125.0}
    for record in records:
        assert record["patient_id"] == "patient"
        assert record["course_id"] == "course"
        assert record["series_uid"] == "test-series"
        assert record["mask_identity"] == "test-mask"
        assert record["stable_roi_identifier"] == "test-roi"


@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_parallel_radiomics_region_failure_aborts_course_and_invalidates_table(tmp_path, monkeypatch):
    """A timed-out/failed ROI must not be omitted from an apparently complete table."""
    course_dir = tmp_path / "course"
    course_dirs = build_course_dirs(course_dir)
    course_dirs.dicom_ct.mkdir(parents=True, exist_ok=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"test fixture")
    course_dirs.dicom_rtstruct.mkdir(parents=True, exist_ok=True)
    manual_rs = course_dirs.dicom_rtstruct / "RS.dcm"
    _write_rtstruct_with_rois(manual_rs, ["PTV"])
    _write_contract(course_dir, rtstruct=manual_rs)
    output_path = course_dir / "radiomics_ct.xlsx"
    output_path.write_text("stale partial result", encoding="utf-8")

    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
        radiomics_analysis_contract={"CT": {"required_rois": [{"canonical_name": "PTV", "source": "Manual"}]}},
    )
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *a, **kw: object())
    monkeypatch.setattr(
        rp,
        "effective_parameter_hashes_for_arms",
        lambda *_args, **_kwargs: {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())

    def fail_region(task):
        raise rp.RadiomicsRegionExtractionError(
            f"ROI {task.roi_name} exceeded its radiomics budget"
        )

    monkeypatch.setattr(
        rp,
        "ProcessPoolExecutor",
        lambda **_kwargs: _SyncExecutor(result_fn=fail_region),
    )

    with pytest.raises(rp.RadiomicsCourseExtractionError, match="PTV"):
        rp.parallel_radiomics_for_course(config, course_dir, max_workers=1)

    assert not output_path.exists(), "failed course must not retain a table presented as complete"


@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_parallel_radiomics_none_result_aborts_course_and_invalidates_table(tmp_path, monkeypatch):
    course_dir = tmp_path / "course"
    course_dirs = build_course_dirs(course_dir)
    course_dirs.dicom_ct.mkdir(parents=True, exist_ok=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"test fixture")
    course_dirs.dicom_rtstruct.mkdir(parents=True, exist_ok=True)
    manual_rs = course_dirs.dicom_rtstruct / "RS.dcm"
    _write_rtstruct_with_rois(manual_rs, ["PTV"])
    _write_contract(course_dir, rtstruct=manual_rs)
    output_path = course_dir / "radiomics_ct.xlsx"
    output_path.write_text("stale partial result", encoding="utf-8")

    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
        radiomics_analysis_contract={"CT": {"required_rois": [{"canonical_name": "PTV", "source": "Manual"}]}},
    )
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *a, **kw: object())
    monkeypatch.setattr(
        rp,
        "effective_parameter_hashes_for_arms",
        lambda *_args, **_kwargs: {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())
    monkeypatch.setattr(
        rp,
        "ProcessPoolExecutor",
        lambda **_kwargs: _SyncExecutor(result_fn=lambda _task: None),
    )

    with pytest.raises(rp.RadiomicsCourseExtractionError, match="returned no outcome record"):
        rp.parallel_radiomics_for_course(config, course_dir, max_workers=1)

    assert not output_path.exists(), "missing outcome must not retain a table presented as complete"


def test_run_radiomics_propagates_failed_course_before_cohort_aggregation(tmp_path, monkeypatch):
    course_root = tmp_path / "patient" / "course"
    course = type("Course", (), {"dirs": type("Dirs", (), {"root": course_root})()})()
    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
    )

    monkeypatch.setattr(radiomics_mod, "_have_pyradiomics", lambda: True)
    monkeypatch.setattr(rp, "is_parallel_radiomics_enabled", lambda: True)
    monkeypatch.setattr(radiomics_mod, "run_tasks_with_adaptive_workers", lambda *_a, **_k: [None])

    with pytest.raises(RuntimeError, match="cohort aggregation was not written"):
        radiomics_mod.run_radiomics(config, [course])

    assert not (config.output_root / "Data" / "radiomics_all.xlsx").exists()


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_course_with_no_ct_is_explicit_noop_and_does_not_abort_cohort(
    tmp_path, monkeypatch, parallel
):
    course_root = tmp_path / "patient" / "course"
    course = type("Course", (), {"dirs": type("Dirs", (), {"root": course_root})()})()
    _write_contract(course_root, no_ct=True)
    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
    )

    monkeypatch.setattr(radiomics_mod, "_have_pyradiomics", lambda: True)
    monkeypatch.setattr(rp, "is_parallel_radiomics_enabled", lambda: parallel)

    if parallel:
        outcome = rp.parallel_radiomics_for_course(config, course_root, max_workers=1)
    else:
        outcome = radiomics_mod.radiomics_for_course(config, course_root)

    assert outcome.status is RadiomicsCourseStatus.NOTHING_TO_DO
    assert outcome.output_path is None

    radiomics_mod.run_radiomics(config, [course])
    assert not (config.output_root / "Data" / "radiomics_all.xlsx").exists()


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_course_with_present_unreadable_ct_is_failure(tmp_path, monkeypatch, parallel):
    course_root = tmp_path / "patient" / "course"
    course_dirs = build_course_dirs(course_root)
    course_dirs.dicom_ct.mkdir(parents=True)
    (course_dirs.dicom_ct / "corrupt.dcm").write_bytes(b"not dicom")
    _write_rtstruct_with_rois(course_root / "RS_auto.dcm", ["PTV"])
    _write_contract(course_root)
    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
    )
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *_a, **_k: object())

    function = rp.parallel_radiomics_for_course if parallel else radiomics_mod.radiomics_for_course
    with pytest.raises(radiomics_mod.RadiomicsCourseExtractionError, match="CT.*unreadable"):
        function(config, course_root)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_conda_delegation_failure_is_not_converted_to_nothing_to_do(tmp_path, monkeypatch, parallel):
    course_root = tmp_path / "patient" / "course"
    course_dirs = build_course_dirs(course_root)
    course_dirs.dicom_ct.mkdir(parents=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"present")
    _write_contract(course_root)
    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *_a, **_k: None)
    monkeypatch.setattr(
        rc,
        "radiomics_for_course",
        lambda *_a, **_k: (_ for _ in ()).throw(
            radiomics_mod.RadiomicsCourseExtractionError("conda extraction failed")
        ),
    )

    function = rp.parallel_radiomics_for_course if parallel else radiomics_mod.radiomics_for_course
    with pytest.raises(radiomics_mod.RadiomicsCourseExtractionError, match="conda extraction failed"):
        function(config, course_root)


@pytest.mark.requires_radiomics_env
@pytest.mark.usefixtures("rasterizer_guard_stub")
def test_parallel_status_rows_are_not_written_as_feature_rows(tmp_path, monkeypatch):
    import json
    import pandas as pd
    course_dir = tmp_path / "course"
    course_dirs = build_course_dirs(course_dir)
    course_dirs.dicom_ct.mkdir(parents=True, exist_ok=True)
    (course_dirs.dicom_ct / "image.dcm").write_bytes(b"test fixture")
    course_dirs.dicom_rtstruct.mkdir(parents=True, exist_ok=True)
    manual_rs = course_dirs.dicom_rtstruct / "RS.dcm"
    _write_rtstruct_with_rois(manual_rs, ["PTV"])
    _write_contract(course_dir, rtstruct=manual_rs)
    config = PipelineConfig(
        dicom_root=tmp_path / "dicom",
        output_root=tmp_path / "out",
        logs_root=tmp_path / "logs",
        radiomics_skip_rois=["PTV"],
    )
    monkeypatch.setattr(radiomics_mod, "_extractor", lambda *a, **kw: object())
    monkeypatch.setattr(
        rp,
        "effective_parameter_hashes_for_arms",
        lambda *_args, **_kwargs: {
            "primary_resegmented": "effective-primary",
            "sensitivity_raw": "effective-sensitivity",
        },
    )
    monkeypatch.setattr(radiomics_mod, "_load_series_image", lambda *_a, **_k: object())
    monkeypatch.setattr(
        rp,
        "ProcessPoolExecutor",
        lambda **_kwargs: _SyncExecutor(
            result_fn=lambda task: rp._status_records(task, "declared_skip", "configured",
                failure_kind="declared_ineligible", metadata={"roi_structural_code": "CONFIGURED_SKIP"})
        ),
    )

    outcome = rp.parallel_radiomics_for_course(config, course_dir, max_workers=1)

    # D06 retains configured skips as paired terminal rows, never feature rows.
    published = pd.read_parquet(course_dir / "radiomics_ct.parquet")
    assert published["extraction_status"].tolist() == ["declared_skip", "declared_skip"]
    assert not any(column.startswith(("original_", "wavelet-", "log-sigma-")) for column in published)
    source_ledger = json.loads((course_dir / "metadata/radiomics_ct_source_roi_ledger.json").read_text())
    assert len(source_ledger) == 1
    assert source_ledger[0]["reason_code"] == "CONFIGURED_SKIP"


def test_parallel_radiomics_backfill_submit_guarded_source_guard():
    """Regression guard: the backfill _submit_lazy call in parallel_radiomics_for_course
    must be guarded against a submit exception, and the restart reconstruction must not
    depend on `remaining`/`task_iter` state alone (which loses a task if the pool breaks
    mid-_submit_lazy) -- it must use the fixed per-round task snapshot instead."""
    src = inspect.getsource(rp.parallel_radiomics_for_course)
    assert "round_tasks" in src
    assert "except Exception as exc:" in src
