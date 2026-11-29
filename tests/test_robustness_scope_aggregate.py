"""Scope transactions preserve f4017ae's ordered, per-feature reduction."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pyarrow.parquet as pq
import pytest

from rtpipeline import cli, extraction_progress, radiomics_robustness as rr
from rtpipeline import radiomics_robustness_aggregate as aggregate
from test_cohort_feature_set_nonmeasurements import _impossible, _measured
from test_robustness_aggregation_admission import CONDITIONS
from test_robustness_cohort_snapshot_contract import _fixture

FEATURES = ("z_feature", "a_feature", "m_feature")
MEASURED_SCOPES = (
    ("B", "Manual", "primary"),
    ("A", "Manual", "whole"),
    ("A", "Auto", "whole"),
    ("A", "Manual", "primary"),
    ("B", "Auto", "primary"),
)
IMPOSSIBLE_SCOPE = ("C", "Manual", "primary")
SCOPE_COUNT = len(MEASURED_SCOPES) + 1
GROUP_COUNT = len(MEASURED_SCOPES) * len(FEATURES)


@pytest.fixture
def course_frames():
    frames = []
    for subject in range(3):
        patient, course = f"P{subject}", "C1"
        pieces = []
        for index, (structure, source, arm) in enumerate(MEASURED_SCOPES):
            for rater, condition in enumerate(CONDITIONS):
                if index == 0 and (subject, rater) == (0, 1):
                    parts = _impossible(patient, course, structure, n=1)
                    parts = parts.assign(value=np.nan, reason_code="translation_outside_image")
                else:
                    parts = _measured(patient, course, structure, FEATURES)
                    parts = parts.assign(value=10 + 2 * subject + (subject + 1) * rater / 13
                                         + np.arange(len(FEATURES)) / 5)
                    if index == 2 and (subject, rater) == (1, 0):
                        parts.loc[1, ["robustness_status", "reason_code"]] = [
                            rr.ROBUSTNESS_FEATURE_NOT_EVALUABLE_STATUS, "undefined_feature"
                        ]
                        parts.loc[1, "value"] = np.nan
                pieces.append(parts.assign(segmentation_source=source, extraction_arm=arm,
                                           perturbation_id=condition))
        structure, source, arm = IMPOSSIBLE_SCOPE
        pieces.append(_impossible(patient, course, structure, n=len(CONDITIONS)).assign(
            segmentation_source=source, extraction_arm=arm, perturbation_id=list(CONDITIONS),
            value=np.nan, reason_code="translation_outside_image",
        ))
        frames.append(pd.concat(pieces, ignore_index=True))
    return frames


def _stage(directory, frames, progress):
    directory.mkdir()
    staged = aggregate._StagedValues(directory, progress)
    for frame in frames:
        staged.add(frame)
    staged.prepare()
    return staged


def _assert_frames(expected, actual):
    for reference, result in zip(expected, actual, strict=True):
        assert_frame_equal(reference, result, check_exact=True)


@pytest.fixture
def f4017ae(tmp_path, course_frames):
    tree = os.environ.get("RTPIPELINE_F4017AE_SOURCE")
    if not tree:
        pytest.skip("set RTPIPELINE_F4017AE_SOURCE to the read-only f4017ae tree")
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for index, frame in enumerate(course_frames):
        frame.to_parquet(inputs / f"{index}.parquet", index=False)
    program = """
import os, sys
from pathlib import Path
import pandas as pd
from rtpipeline import radiomics_robustness as rr
from rtpipeline import radiomics_robustness_aggregate as aggregate

directory, inputs, progress = map(Path, sys.argv[1:])
directory.mkdir()
staged = aggregate._StagedValues(directory, progress)
for path in sorted(inputs.glob("*.parquet")):
    staged.add(pd.read_parquet(path))
staged.prepare()
fsync = os.fsync
calls = 0
def counted(fd):
    global calls
    calls += 1
    fsync(fd)
os.fsync = counted
frames = staged.summaries(rr.RobustnessConfig(perturbation=None))
pd.to_pickle((frames, calls), directory / "reference.pkl")
"""
    directory = tmp_path / "reference"
    progress = tmp_path / "reference-progress"
    subprocess.run([sys.executable, "-c", program, str(directory), str(inputs), str(progress)],
                   cwd=tree, env={**os.environ, "PYTHONPATH": tree, "PYTHONDONTWRITEBYTECODE": "1"},
                   check=True)
    frames, calls = pd.read_pickle(directory / "reference.pkl")
    return frames, calls, progress


def test_scope_frames_match_f4017ae_and_its_old_cache_is_untouched(tmp_path, course_frames, f4017ae):
    expected, _, progress = f4017ae
    reductions = progress / "reductions"
    old_files = {p.relative_to(reductions): p.read_bytes()
                 for p in reductions.rglob("*") if p.is_file()}
    assert sum(name.name == "commit.json" for name in old_files) == GROUP_COUNT

    staged = _stage(tmp_path / "candidate", course_frames, progress)
    _assert_frames(expected, staged.summaries(rr.RobustnessConfig(perturbation=None)))
    candidate_cache = reductions / "scope-v1"
    assert len(list(candidate_cache.glob("*/*/commit.json"))) == SCOPE_COUNT
    remaining = {p.relative_to(reductions): p.read_bytes()
                 for p in reductions.rglob("*") if p.is_file() and candidate_cache not in p.parents}
    assert remaining == old_files


def test_parallel_scopes_and_cache_hits_return_exact_serial_frames(tmp_path, course_frames, monkeypatch):
    config = rr.RobustnessConfig(perturbation=None)
    serial = _stage(tmp_path / "serial", course_frames, None).summaries(config)
    progress = tmp_path / "progress"
    parallel = _stage(tmp_path / "parallel", course_frames, progress)
    started = 0
    start_worker = aggregate._scope_worker

    @contextmanager
    def track_worker(*args):
        nonlocal started
        started += 1
        with start_worker(*args) as worker:
            yield worker

    monkeypatch.setattr(aggregate, "_scope_worker", track_worker)
    _assert_frames(serial, parallel.summaries(config, workers=4))
    assert started == 4
    started = 0
    resumed = _stage(tmp_path / "resumed", course_frames, progress)
    _assert_frames(serial, resumed.summaries(config, workers=4))
    assert started == 0


@pytest.mark.parametrize("workers", [1, 4])
def test_scope_commit_failpoint_resumes_only_missing_scopes(tmp_path, course_frames, monkeypatch, workers):
    config = rr.RobustnessConfig(perturbation=None)
    serial = _stage(tmp_path / "serial", course_frames, None).summaries(config)
    progress = tmp_path / "progress"
    staged = _stage(tmp_path / "interrupted", course_frames, progress)
    committed = []

    def stop_after_two(event, key):
        assert event == "item_committed"
        committed.append(key)
        if len(committed) == 2:
            raise RuntimeError("stop after two scope commits")

    with monkeypatch.context() as causing_stop:
        causing_stop.setattr(extraction_progress, "_failpoint", stop_after_two)
        with pytest.raises(RuntimeError, match="stop after two scope commits"):
            staged.summaries(config, workers=workers)
    assert len(list((progress / "reductions").rglob("commit.json"))) == 2
    assert not list(staged.directory.glob(".reduce-*"))

    resumed = _stage(tmp_path / "resumed", course_frames, progress)
    new_commits = []
    monkeypatch.setattr(extraction_progress, "_failpoint", lambda event, key: new_commits.append(key))
    _assert_frames(serial, resumed.summaries(config, workers=workers))
    assert len(new_commits) == SCOPE_COUNT - 2
    assert set(committed).isdisjoint(new_commits)


def test_fsyncs_follow_scope_count(tmp_path, course_frames, f4017ae, monkeypatch):
    _, old_fsyncs, _ = f4017ae
    progress = tmp_path / "progress"
    staged = _stage(tmp_path / "staged", course_frames, progress)
    new_fsyncs = 0
    fsync = os.fsync

    def counted(fd):
        nonlocal new_fsyncs
        new_fsyncs += 1
        fsync(fd)

    monkeypatch.setattr(os, "fsync", counted)
    staged.summaries(rr.RobustnessConfig(perturbation=None))
    reductions = progress / "reductions" / "scope-v1"
    assert len(list(reductions.glob("*/*/commit.json"))) == SCOPE_COUNT
    assert old_fsyncs == 2 + 9 * GROUP_COUNT
    assert new_fsyncs == 4 + 9 * SCOPE_COUNT


def test_cli_workers_preserve_workbook_and_raw_table(tmp_path, monkeypatch):
    fixture, manifest, _, _, _ = _fixture(tmp_path, monkeypatch, ("measured", "measured"))
    outputs = [tmp_path / f"workers_{n}" / "radiomics_robustness_summary.xlsx" for n in (1, 4)]
    for n, output in zip((1, 4), outputs, strict=True):
        assert cli.main([
            "radiomics-robustness-aggregate", "--manifest", str(manifest),
            "--output-root", str(fixture.output_root), "--output", str(output),
            "--config", str(fixture.config_path), "--workers", str(n),
        ]) == 0
    workbooks = [pd.read_excel(output, sheet_name=None) for output in outputs]
    assert list(workbooks[0]) == list(workbooks[1])
    _assert_frames(workbooks[0].values(), workbooks[1].values())
    raw = [
        pq.read_table(output.with_name(f"{output.stem}_raw_values.parquet")) for output in outputs
    ]
    assert raw[0].equals(raw[1], check_metadata=True)
