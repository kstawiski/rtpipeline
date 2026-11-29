"""Scope transactions preserve f4017ae's ordered, per-feature reduction."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pyarrow.parquet as pq
import pytest

from rtpipeline import extraction_progress, radiomics_robustness as rr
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
SCOPE_COLUMNS = ["structure", "segmentation_source", "extraction_arm"]
MEASURED_GROUPS = [(*scope, feature) for scope in MEASURED_SCOPES for feature in FEATURES]
SUMMARY_GROUPS = [*MEASURED_GROUPS, (*IMPOSSIBLE_SCOPE, None)]
SCOPE_COUNT = len(MEASURED_SCOPES) + 1
GROUP_COUNT = len(MEASURED_GROUPS)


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


def _record_summarized_groups(monkeypatch):
    groups = []
    summarize = rr.summarize_feature_stability

    def record(group, config):
        first_row = group.iloc[0]
        scope = tuple(first_row[column] for column in SCOPE_COLUMNS)
        feature = first_row["feature_name"]
        groups.append((*scope, None if pd.isna(feature) else feature))
        return summarize(group, config)

    monkeypatch.setattr(rr, "summarize_feature_stability", record)
    return groups


def _record_scope_cache_hits(monkeypatch):
    hits = []
    load = extraction_progress.BoundItem.load
    commit = extraction_progress.BoundItem.commit

    def record(item):
        cached = load(item)
        if cached is not None:
            hits.append(item.key)
        return cached

    def commit_without_recording(item, value):
        # A commit checks for an existing item and reads back what it wrote.
        with monkeypatch.context() as during_commit:
            during_commit.setattr(extraction_progress.BoundItem, "load", load)
            return commit(item, value)

    monkeypatch.setattr(extraction_progress.BoundItem, "load", record)
    monkeypatch.setattr(extraction_progress.BoundItem, "commit", commit_without_recording)
    return hits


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


def test_scope_frames_match_f4017ae_and_its_old_cache_is_untouched(
    tmp_path, course_frames, f4017ae, monkeypatch,
):
    expected, _, progress = f4017ae
    reductions = progress / "reductions"
    old_files = {p.relative_to(reductions): p.read_bytes()
                 for p in reductions.rglob("*") if p.is_file()}
    assert sum(name.name == "commit.json" for name in old_files) == GROUP_COUNT

    staged = _stage(tmp_path / "candidate", course_frames, progress)
    summarized = _record_summarized_groups(monkeypatch)
    actual = staged.summaries(rr.RobustnessConfig(perturbation=None), workers=1)
    assert Counter(summarized) == Counter(SUMMARY_GROUPS)
    _assert_frames(expected, actual)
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


@pytest.mark.parametrize("change", ["feature-value", "configuration"])
def test_scope_cache_recomputes_only_affected_scopes(tmp_path, course_frames, monkeypatch, change):
    config = rr.RobustnessConfig(perturbation=None)
    progress = tmp_path / "progress"
    original = _stage(tmp_path / "original", course_frames, progress).summaries(config)

    if change == "feature-value":
        scope = MEASURED_SCOPES[1]
        frame = course_frames[0]
        row = frame[SCOPE_COLUMNS].eq(list(scope)).all(axis=1)
        row &= frame["feature_name"].eq(FEATURES[0])
        row &= frame["perturbation_id"].eq(CONDITIONS[0])
        assert row.sum() == 1
        frame.loc[row, "value"] += 5
        expected_groups = [(*scope, feature) for feature in FEATURES]
    else:
        config = replace(config, metrics=replace(config.metrics, cov_enabled=False))
        expected_groups = SUMMARY_GROUPS

    fresh = _stage(tmp_path / "fresh", course_frames, None).summaries(config)
    assert not fresh[0].equals(original[0])

    warm = _stage(tmp_path / "warm", course_frames, progress)
    summarized = _record_summarized_groups(monkeypatch)
    actual = warm.summaries(config, workers=1)
    assert Counter(summarized) == Counter(expected_groups)
    _assert_frames(fresh, actual)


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
    restored = _record_scope_cache_hits(monkeypatch)
    if workers == 1:
        summarized = _record_summarized_groups(monkeypatch)
    new_commits = []
    monkeypatch.setattr(extraction_progress, "_failpoint", lambda event, key: new_commits.append(key))
    actual = resumed.summaries(config, workers=workers)
    assert Counter(restored) == Counter(committed)
    if workers == 1:
        missing_groups = [
            group for group in SUMMARY_GROUPS if extraction_progress.digest(group[:-1]) not in committed
        ]
        assert Counter(summarized) == Counter(missing_groups)
    assert len(new_commits) == SCOPE_COUNT - 2
    assert set(committed).isdisjoint(new_commits)
    _assert_frames(serial, actual)


def test_fsyncs_follow_scope_count(tmp_path, course_frames, monkeypatch):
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
    assert new_fsyncs == 4 + 9 * SCOPE_COUNT


def test_f4017ae_fsyncs_follow_feature_group_count(f4017ae):
    _, old_fsyncs, _ = f4017ae
    assert old_fsyncs == 2 + 9 * GROUP_COUNT

