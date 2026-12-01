"""Synthetic old/new governed RS_custom comparisons and full-grid raster bounds."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace
import tracemalloc

import numpy as np
import pydicom
import pytest
import yaml
from rt_utils import image_helper

from rtpipeline import custom_structures_rtstruct as custom, rtstruct_geometry
import dvh_plan_target_fixtures as fx
from test_dvh_nifti_memory import capture_mask_spools, make_course, write_mask


# RTpipeline 3.0.9, whose governed builder held every mask at full size.
_BASE = "7b1f4c088b22e8f42d47c67a863de41302edcfc9"
_ROOT = Path(__file__).resolve().parents[1]


def _automatic_rtstruct(course, names, columns):
    manual = pydicom.dcmread(course / "DICOM/RTSTRUCT/rs.dcm")
    path = fx.write_rtstruct(
        course / "RS_auto.dcm",
        [(name, "ORGAN", x_range) for name, x_range in names],
        sop_instance_uid=fx.OTHER_RTSTRUCT_UID,
    )
    ds = pydicom.dcmread(path)
    ds.ReferencedFrameOfReferenceSequence = manual.ReferencedFrameOfReferenceSequence
    refs = ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].ContourImageSequence
    for definition, item in zip(ds.StructureSetROISequence, ds.ROIContourSequence):
        definition.ROIGenerationAlgorithm = "AUTOMATIC"
        if definition.ROIName == "empty":
            item.ContourSequence = []
        for index, contour in enumerate(item.ContourSequence, start=1):
            contour.ContourImageSequence = [refs[index]]
            if definition.ROIName.startswith("off_grid"):
                # Valid subpixel triangle touching the outer half-voxel boundary.
                # All three rounded vertices and edges land beyond the last pixel.
                x, y, z = columns - .5, 47.5, float(contour.ContourData[2])
                contour.ContourData = [x, y - .4, z, x, y, z, x - .4, y, z]
                contour.NumberOfContourPoints = 3
    ds.save_as(path, enforce_file_format=True)
    return path


@pytest.fixture
def custom_course(tmp_path, request):
    columns = getattr(request, "param", 48)
    course, ct, _, _ = make_course(tmp_path, (12, 48, columns), spacing=(1.0, 1.0, 2.0))
    manual = course / "DICOM/RTSTRUCT/rs.dcm"
    auto = _automatic_rtstruct(course, [
        ("total_A", (6., 16.)), ("B", (10., 22.)), ("edge", (0., 5.)),
        ("skip", (18., 29.)), ("empty", (4., 8.)),
        ("off_grid", (56., 60.)), ("off_grid_unused", (66., 70.)),
        ("CaseROI", (4., 12.)), ("caseroi", (7., 12.)),
        *((f"auto_{idx:03d}", (float(18 + idx % 14), float(22 + idx % 14))) for idx in range(111)),
    ], columns)
    mask = np.zeros((12, 48, columns), dtype=bool)
    mask[2:4, 4:8, 5:12] = True
    write_mask(course / "Segmentation_CustomModels/model/source.nii.gz", mask, ct)
    config = tmp_path / "custom.yaml"
    specifications = [
        ("union", "union", ["A", "B"], 1.5),
        ("intersect", "intersection", ["A", "B"], -1.),
        ("subtract", "subtract", ["B", "A"], {"posterior_mm": .75, "left_mm": 1.25}),
        ("xor", "xor", ["A", "B"], 0.),
        ("partial", "union", ["edge", "absent", "empty", "off_grid"], 0.),
        ("failed_intersection", "intersection", ["A", "absent"], 0.),
        ("eroded_empty", "union", ["A"], -100.),
        ("empty_xor", "xor", ["A", "A"], 0.),
        ("no_sources", "union", ["absent"], 0.),
        ("ambiguous", "union", ["CaseROI"], 0.),
        ("skip", "union", ["model_source"], 0.),
        ("B", "union", ["union"], 0.),
        ("downstream", "subtract", ["B", "skip"], 0.),
        ("B", "union", ["A"], 0.),
        ("B", "intersection", ["B", "absent"], 0.),
        ("last", "union", ["B", "downstream"], 0.),
    ]
    config.write_text(yaml.safe_dump({"custom_structures": [
        {"name": name, "operation": operation, "source_structures": sources, "margin": margin}
        for name, operation, sources, margin in specifications
    ]}))
    return course, manual, auto, config


def _build(module, course, manual, auto, config):
    output = module._create_custom_structures_rtstruct_unlocked(course, config, manual, auto)
    assert output is not None
    paths = [
        output, course / "metadata/rs_custom_meta.json",
        course / "metadata/custom_structure_warnings.json",
    ]
    payloads = tuple(path.read_bytes() for path in paths)
    for path in paths:
        path.unlink()
    return payloads


@pytest.mark.parametrize("custom_course", [48, 50], indirect=True, ids=["native", "adapter"])
@pytest.mark.parametrize("base_auto", [False, True], ids=["manual-base", "auto-base"])
def test_rs_custom_publication_matches_3_0_9(custom_course, base_auto, monkeypatch, caplog):
    course, manual, auto, config = custom_course
    if base_auto:
        current = custom.load_course_contract(course)
        contract = SimpleNamespace(authoritative_rtstruct_path=None,
                                   planning_ct_dir=current.planning_ct_dir, planning_ct=current.planning_ct)
        monkeypatch.setattr(custom, "load_course_contract", lambda _: contract)
        manual = None

    source_path = "rtpipeline/custom_structures_rtstruct.py"
    baseline = ModuleType("rtpipeline._rs_custom_baseline")
    baseline.__file__ = str(_ROOT / source_path)
    raw = subprocess.check_output(["git", "show", f"{_BASE}:{source_path}"], cwd=_ROOT)
    exec(compile(raw, baseline.__file__, "exec"), baseline.__dict__)
    # Use one set of code-provenance bytes to compare the entire JSON
    # serialization. Actual publications bind the executing source version.
    monkeypatch.setattr(baseline, "rs_custom_generator_sha256", custom.rs_custom_generator_sha256)
    monkeypatch.setattr(baseline, "load_course_contract", custom.load_course_contract)
    monkeypatch.setattr(custom, "_MASK_SPOOL_LIMIT_BYTES", 1)

    with caplog.at_level("WARNING"):
        old = _build(baseline, course, manual, auto, config)
        old_warnings = [record.getMessage() for record in caplog.records]
        caplog.clear()
        with monkeypatch.context() as patch:
            spools = capture_mask_spools(patch)
            new = _build(custom, course, manual, auto, config)
        new_warnings = [record.getMessage() for record in caplog.records]
    spool, = spools
    assert spool._rolled, "the RS_custom packed-mask spool stayed in memory"
    assert old[0] == new[0]
    assert old[1] == new[1]
    assert old[2] == new[2]
    assert old_warnings == new_warnings
    metadata = json.loads(new[1])
    outcomes = metadata["custom_structure_outcomes"]
    assert outcomes["union"]["status"] == outcomes["intersect"]["status"] == "generated"
    assert outcomes["subtract"]["status"] == outcomes["xor"]["status"] == "generated"
    assert outcomes["partial"]["status"] == "generated_partial"
    assert outcomes["ambiguous"]["status"] == "ambiguous_source"
    assert outcomes["empty_xor"]["status"] == outcomes["eroded_empty"]["status"] == "failed_generation"
    assert outcomes["last"]["status"] == "generated"
    assert metadata["unread_source_rois"]["off_grid_unused"]["code"] == "ROI_RASTERISED_EMPTY"


@pytest.mark.parametrize("custom_course", [48, 50], indirect=True, ids=["native", "adapter"])
@pytest.mark.parametrize("base_auto", [False, True], ids=["manual-base", "auto-base"])
def test_rs_custom_full_grid_rasterizes_only_configured_sources(custom_course, base_auto, monkeypatch):
    course, manual, auto, config = custom_course
    if base_auto:
        current = custom.load_course_contract(course)
        contract = SimpleNamespace(authoritative_rtstruct_path=None,
                                   planning_ct_dir=current.planning_ct_dir, planning_ct=current.planning_ct)
        monkeypatch.setattr(custom, "load_course_contract", lambda _: contract)
        manual = None
    original = rtstruct_geometry.rtstruct_roi_mask
    full_grid_sources = []

    def rasterize(builder, name=None, **kwargs):
        if isinstance(builder, rtstruct_geometry.ScopedRTStruct):
            full_grid_sources.append(name)
        return original(builder, name, **kwargs)

    check_unselected = custom._check_unselected_roi
    adapter_fill = rtstruct_geometry.rtstruct_contours_to_mask

    def forbid_full_series(*args, **kwargs):
        pytest.fail("unselected ROI used the full-series rasterizer")

    def count_adapter_workspaces(series, *args, **kwargs):
        if len(series) > 1 and kwargs.get("retain", True):
            forbid_full_series()
        return adapter_fill(series, *args, **kwargs)

    def check_with_raster_guards(builder, number, *, export):
        with monkeypatch.context() as patch:
            patch.setattr(image_helper, "create_empty_series_mask", forbid_full_series)
            patch.setattr(rtstruct_geometry, "rtstruct_contours_to_mask", count_adapter_workspaces)
            return check_unselected(builder, number, export=export)

    monkeypatch.setattr(custom, "_check_unselected_roi", check_with_raster_guards)
    monkeypatch.setattr(rtstruct_geometry, "rtstruct_roi_mask", rasterize)
    _build(custom, course, manual, auto, config)
    expected = ["total_A", "B", "edge", "skip", "empty", "off_grid"] if base_auto else [
        "skip", "total_A", "B", "edge", "empty", "off_grid",
    ]
    assert full_grid_sources == expected


def test_rs_custom_does_not_retain_full_grid_masks_for_unselected_rois(custom_course, monkeypatch):
    course, manual, auto, config = custom_course
    check_unselected = custom._check_unselected_roi
    checks = 0
    live_full_grids = []

    def measure(builder, number, *, export):
        nonlocal checks
        result = check_unselected(builder, number, export=export)
        checks += 1
        if checks in (1, 100):
            series = builder.series_data
            bool_grid_bytes = int(series[0].Rows) * int(series[0].Columns) * len(series)
            numpy_allocations = tracemalloc.take_snapshot().filter_traces(
                [tracemalloc.DomainFilter(True, np.lib.tracemalloc_domain)],
            )
            live_full_grids.append(sum(
                trace.size == bool_grid_bytes for trace in numpy_allocations.traces
            ))
        return result

    monkeypatch.setattr(custom, "_check_unselected_roi", measure)
    tracemalloc.start()
    try:
        _build(custom, course, manual, auto, config)
    finally:
        tracemalloc.stop()

    assert checks >= 100
    first, later = live_full_grids
    # The current ROI may carry a full-size export mask back to the builder.
    assert later <= first + 1, f"live full-grid buffers grew from {first} to {later}"
