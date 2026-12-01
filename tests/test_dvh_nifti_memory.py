"""Differential and memory regression tests for direct NIfTI DVH."""

from __future__ import annotations

import gc
import errno
import hashlib
import os
import tempfile
import json
from tempfile import SpooledTemporaryFile
import tracemalloc
from weakref import ref

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import CTImageStorage
import pytest
import SimpleITK as sitk
import yaml

from rtpipeline import dvh, dvh_generation as gen, dvh_nifti_masks
from rtpipeline.course_contract import _ct_provenance
from rtpipeline.custom_structures import CustomStructureConfig, CustomStructureProcessor, MarginConfig
from rtpipeline.durable_progress import Binding, ProgressJournal, ResultCache
from rtpipeline.dvh_nifti_masks import NiftiCustomStructureProcessor, PackedMask, mask_box
from rtpipeline.dvh_rotation import prepare_rotated_dose

import dvh_nifti_memory_reference as reference
import dvh_plan_target_fixtures as fx
from course_contract_test_utils import write_minimal_course_contract
from robustness_prep_fixture import write_ct
from test_dvh_rotation import rotate


def write_mask(path, mask, ct):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = sitk.GetImageFromArray(mask.astype(np.uint8, copy=False))
    image.CopyInformation(ct)
    sitk.WriteImage(image, str(path))


def make_course(root, shape, *, spacing=(1.25, 1.5, 2.0), dose_shape=(9, 24, 25),
                dose_spacing=(1.15, 1.4, 2.05), rotate_dose=False, dose_factor=1, manual_x=(4., 14.)):
    depth, rows, columns = shape
    course = fx.build_course(root, delivered=False, rois=[("skip", "ORGAN", manual_x)])
    ct_dir = course / "DICOM/CT"
    (ct_dir / "ct_000.dcm").unlink()
    series_uid = write_ct(ct_dir, rows=rows, columns=columns, slices=depth, spacing=spacing)
    refs = []
    for path in sorted(ct_dir.glob("*.dcm")):
        ds = pydicom.dcmread(path)
        ds.FrameOfReferenceUID = fx.FRAME_OF_REFERENCE_UID
        ds.ImagePositionPatient = [0., 0., float(ds.ImagePositionPatient[2])]
        ds.save_as(path, enforce_file_format=True)
        entry = Dataset()
        entry.ReferencedSOPClassUID = CTImageStorage
        entry.ReferencedSOPInstanceUID = ds.SOPInstanceUID
        refs.append(entry)
    ct = sitk.ReadImage([str(path) for path in sorted(ct_dir.glob("*.dcm"))])

    dose_path = course / "DICOM/RTDOSE/dose.dcm"
    dose = pydicom.dcmread(dose_path)
    dose.NumberOfFrames, dose.Rows, dose.Columns = dose_shape
    dx, dy, dz = dose_spacing
    dose.PixelSpacing = [dy, dx]
    dose.GridFrameOffsetVector = (dz * np.arange(dose_shape[0])).tolist()
    dose.DoseGridScaling = 1.e-4
    z, y, x = np.ogrid[tuple(slice(n) for n in dose_shape)]
    dose.PixelData = (dose_factor * (200 + ((1921*z + 621*y + 439*x) % 14900))).astype("<u4").tobytes()
    if rotate_dose:
        rotate(dose, .3)
    dose.save_as(dose_path, enforce_file_format=True)
    rs_path = course / "DICOM/RTSTRUCT/rs.dcm"
    structure = pydicom.dcmread(rs_path)
    series = Dataset()
    series.SeriesInstanceUID = series_uid
    series.ContourImageSequence = refs
    study = Dataset()
    study.RTReferencedSeriesSequence = [series]
    structure.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence = [study]
    for k, contour in enumerate(structure.ROIContourSequence[0].ContourSequence, start=1):
        points = list(contour.ContourData)
        points[2::3] = [float(k * spacing[2])] * contour.NumberOfContourPoints
        contour.ContourData = points
        contour.ContourImageSequence = [refs[k]]
    structure.save_as(rs_path, enforce_file_format=True)
    contract_path = write_minimal_course_contract(
        course, authoritative_rtstruct=rs_path, planning_ct_dir=ct_dir)
    # The minimal contract helper and the production header reader serialize
    # pydicom's MultiValue tags differently. Bind the production geometry record.
    sidecar_path = course / "NIFTI/ct.metadata.json"
    sidecar = json.loads(sidecar_path.read_bytes())
    sidecar.update(_ct_provenance(ct_dir))
    sidecar_path.write_text(json.dumps(sidecar))
    contract = json.loads(contract_path.read_bytes())
    contract["course_contract"]["planning_ct"]["nifti_provenance"]["geometry"] = sidecar["geometry"]
    contract_path.write_text(json.dumps(contract))
    return course, ct, dose_path, dose


def equality_course(root, *, rotate_dose=False):
    shape = (13, 26, 29)
    course, ct, dose_path, dose = make_course(root, shape, rotate_dose=rotate_dose, manual_x=(0., 14.))
    seg = course / "Segmentation_TotalSegmentator"
    for axis, n in enumerate(shape):
        for side in (0, 1):
            mask = np.zeros(shape, dtype=bool)
            box = [slice(4, 9)] * 3
            box[axis] = slice(n - 5, n) if side else slice(0, 5)
            mask[tuple(box)] = True
            write_mask(seg / f"face_{axis}_{side}.nii.gz", mask, ct)

    first = np.zeros(shape, dtype=bool)
    first[1:9, 3:12, :11] = True
    second = np.zeros(shape, dtype=bool)
    second[4:10, 6:15, 5:16] = True
    write_mask(seg / "alpha.nii.gz", second, ct)  # Replaced by the later valid entry.
    write_mask(seg / "model--total--alpha.nii.gz", first, ct)
    write_mask(seg / "model--alpha.nii.gz", first, ct)
    write_mask(seg / "beta.nii.gz", second, ct)
    write_mask(seg / "skip.nii.gz", second, ct)
    write_mask(seg / "empty.nii.gz", np.zeros(shape, dtype=bool), ct)
    bad = sitk.Image(ct)
    bad.SetOrigin((100., 200., 300.))
    write_mask(seg / "rejected.nii.gz", second, bad)

    config = root / "custom.yaml"
    specifications = [
        ("union", "union", ["alpha", "beta"], 2.5),
        ("intersection", "intersection", ["alpha", "beta"], -1.25),
        ("subtract", "subtract", ["alpha", "beta"], -.5),
        ("xor", "xor", ["alpha", "beta"], 1.5),
        ("beta", "union", ["union", "subtract"], 0),
        ("alias", "union", ["totalalpha"], 0),
        ("ambiguous", "union", ["TOTAL"], 0),
        ("partial", "union", ["alpha", "empty"], 0),
        ("missing_intersect", "intersection", ["alpha", "rejected"], 0),
        ("skip", "union", ["total--alpha"], 0),
        ("future", "union", ["skip"], 0),
    ]
    write_mask(seg / "model--total--gamma.nii.gz", second, ct)
    config.write_text(yaml.safe_dump({"custom_structures": [
        {"name": name, "operation": operation, "source_structures": sources, "margin": margin}
        for name, operation, sources, margin in specifications
    ]}))
    return course, config, dose_path, dose


def _file_bytes(directory, pattern):
    return {path.name: path.read_bytes() for path in sorted(directory.glob(pattern))}


def capture_mask_spools(monkeypatch):
    spools = []
    create = tempfile.SpooledTemporaryFile

    def capture(*args, **kwargs):
        spool = create(*args, **kwargs)
        spools.append(spool)
        return spool

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", capture)
    return spools


@pytest.mark.parametrize("rotated", [False, True], ids=["axial", "rotated"])
def test_rows_publications_and_sample_order_match_7b1f4c0(tmp_path, monkeypatch, rotated):
    course, config, rd, dose = equality_course(tmp_path, rotate_dose=rotated)
    grid = prepare_rotated_dose(dose) if rotated else None
    measured_samples = []
    original = dvh._compute_metrics_from_arrays

    def capture(values, *args, **kwargs):
        measured_samples.append((values.dtype.str, values.shape, values.tobytes()))
        return original(values, *args, **kwargs)

    monkeypatch.setattr(dvh, "_compute_metrics_from_arrays", capture)
    monkeypatch.setattr(reference, "_compute_metrics_from_arrays", capture)
    args = (course, config, dose, rd, 2., {"SKIP__partial"})
    expected = reference._compute_nifti_based_dvh_7b1f4c0(*args, rotated_grid=grid)
    expected_samples = measured_samples.copy()
    measured_samples.clear()
    derived = course / "metadata/dvh_derived_masks"
    expected_files = _file_bytes(derived, "*")
    assert len(expected_files) == 16
    for path in derived.iterdir():
        path.unlink()
    monkeypatch.setattr(dvh_nifti_masks, "SPOOL_LIMIT_BYTES", 1)
    with monkeypatch.context() as patch:
        spools = capture_mask_spools(patch)
        actual = dvh._compute_nifti_based_dvh(*args, rotated_grid=grid)
    spool, = spools
    assert spool._rolled, "the NIfTI packed-mask spool stayed in memory"
    assert measured_samples == expected_samples
    assert json.dumps(gen._encode_row(actual)) == json.dumps(gen._encode_row(expected))
    assert _file_bytes(derived, "*") == expected_files
    by_name = {row["ROI_OriginalName"]: row for row in actual}
    assert set(by_name) == {
        "alpha", "beta", "total--alpha", "total--gamma", "union", "intersection",
        "subtract", "xor", "alias", "partial", "future",
        *(f"face_{axis}_{side}" for axis in range(3) for side in (0, 1)),
    }
    assert all(by_name[f"face_{axis}_{side}"]["structure_cropped"]
               for axis in range(3) for side in (0, 1))
    assert {row["dose_grid_coverage_status"] for row in actual} >= {"partial_grid", "fully_covered"}
    assert any(row["_curve_data"] for row in actual)
    assert by_name["beta"]["structure_provenance_type"] == "DERIVED_NIFTI_MASK"

    # Reuse all recorded old rows and confirm the resumed order remains exact.
    # No mask may be measured or republished on this path.
    def forbidden(*args, **kwargs):
        pytest.fail("a cached ROI was measured or republished")

    monkeypatch.setattr(dvh, "_compute_metrics_from_arrays", forbidden)
    monkeypatch.setattr(dvh, "publish_derived_mask", forbidden)
    monkeypatch.setattr(gen, "roi_resume", lambda tasks, _: {
        gen.roi_key((row["ROI_OriginalName"], "NIFTI_Direct")): row for row in expected
    })
    resumed = dvh._compute_nifti_based_dvh(*args, rotated_grid=grid)
    assert json.dumps(gen._encode_row(resumed)) == json.dumps(gen._encode_row(expected))


@pytest.mark.parametrize("replace_on_read", [1, 2])
def test_stage_binds_automatic_mask_metrics_to_source_bytes(tmp_path, monkeypatch, replace_on_read):
    shape = (7, 22, 24)
    course, ct, rd, dose = make_course(
        tmp_path, shape, spacing=(1., 1., 2.), dose_shape=shape, dose_spacing=(1., 1., 2.),
    )
    path = course / "Segmentation_TotalSegmentator/automatic.nii.gz"
    replacement_path = tmp_path / "replacement.nii.gz"
    original = np.zeros(shape, dtype=bool)
    original[2:4, 5:9, 6:10] = True
    replacement = np.zeros(shape, dtype=bool)
    replacement[2, 5, 6] = True
    replacement[2:4, 5:9, 12:16] = True
    write_mask(path, original, ct)
    write_mask(replacement_path, replacement, ct)
    expected_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    expected, = reference._compute_nifti_based_dvh_7b1f4c0(course, None, dose, rd, None, set())
    assert expected["Volume (cm³)"] == pytest.approx(0.064)
    assert expected["DmeanGy"] == pytest.approx(1.23315)

    read_image = sitk.ReadImage
    saved = tmp_path / "original.nii.gz"
    reads = 0

    def replace_during_read(filename, *args, **kwargs):
        nonlocal reads
        if isinstance(filename, str) and os.path.basename(filename) == path.name:
            reads += 1
            if reads == replace_on_read:
                path.replace(saved)
                replacement_path.replace(path)
                try:
                    return read_image(filename, *args, **kwargs)
                finally:
                    path.replace(replacement_path)
                    saved.replace(path)
        return read_image(filename, *args, **kwargs)

    monkeypatch.setattr(sitk, "ReadImage", replace_during_read)
    workbook = dvh.dvh_for_course(course, parallel_workers=1)
    assert workbook is not None
    gen.current(course)
    assert reads >= 1
    rows = pd.read_parquet(workbook.with_suffix(".parquet"))
    automatic = rows[rows["Segmentation_Source"] == "NIfTI_Direct"]
    if not automatic.empty:
        row, = automatic.to_dict("records")
        assert row["structure_provenance_sha256"] == expected_sha256
        assert row["Volume (cm³)"] == expected["Volume (cm³)"]
        assert row["DmeanGy"] == expected["DmeanGy"]


@pytest.mark.parametrize("failure", ["create", "write"])
def test_unwritable_mask_snapshot_stops_the_stage(tmp_path, monkeypatch, failure):
    shape = (7, 22, 24)
    course, ct, rd, dose = make_course(
        tmp_path, shape, spacing=(1., 1., 2.), dose_shape=shape, dose_spacing=(1., 1., 2.),
    )
    mask = np.zeros(shape, dtype=bool)
    mask[2:4, 5:9, 6:10] = True
    write_mask(course / "Segmentation_TotalSegmentator/automatic.nii.gz", mask, ct)
    not_a_directory = tmp_path / "not-a-directory"
    not_a_directory.write_bytes(b"")

    class Workspace:
        def __init__(self, **kwargs):
            if failure == "create":
                raise OSError(errno.ENOSPC, "No space left on device")
            self.name = str(not_a_directory)

        def cleanup(self):
            pass

    monkeypatch.setattr(dvh, "TemporaryDirectory", Workspace)
    with pytest.raises(OSError):
        dvh.dvh_for_course(course, parallel_workers=1)
    assert not (course / "dvh_metrics.parquet").exists()
    assert not (course / ".dvh_done").exists()


def test_unreadable_mask_is_skipped_as_in_3_0_9(tmp_path):
    shape = (7, 22, 24)
    course, ct, rd, dose = make_course(
        tmp_path, shape, spacing=(1., 1., 2.), dose_shape=shape, dose_spacing=(1., 1., 2.),
    )
    (course / "Segmentation_TotalSegmentator").mkdir(parents=True, exist_ok=True)
    (course / "Segmentation_TotalSegmentator/automatic.nii.gz").write_bytes(b"not a NIfTI file")
    assert dvh._inspect_nifti_mask(
        course / "Segmentation_TotalSegmentator/automatic.nii.gz", ct, True, None,
    ) is None


def test_stage_outputs_and_cache_payloads_match_7b1f4c0(tmp_path, monkeypatch):
    course, config, _, _ = equality_course(tmp_path)
    stage = tmp_path / "stage"
    (stage / "metadata").mkdir(parents=True)
    binding = Binding("1"*64, "2"*64, "3"*64)
    names = ("dvh_metrics.xlsx", "dvh_metrics.parquet", "dvh_curves.json", "metadata/dvh_qc.json")

    def read_stage(implementation, case):
        cache = ResultCache(tmp_path / case)
        journal = ProgressJournal(tmp_path / (case + ".jsonl"))
        with monkeypatch.context() as patch, gen.publication(course, stage, (cache, binding, journal)):
            patch.setattr(dvh, "_compute_nifti_based_dvh", implementation)
            assert dvh._compute_dvh_for_course(course, config, parallel_workers=1)
        artifacts = {name: (stage / name).read_bytes() for name in names}
        rows = pd.read_parquet(stage / "dvh_metrics.parquet")
        assert (rows["Segmentation_Source"] == "NIfTI_Direct").sum() == 16
        manual = rows[rows["Segmentation_Source"] == "Manual"]
        assert manual["structure_cropped"].tolist() == [True]
        payloads = {json.loads(path.with_name("commit.json").read_bytes())["item_key"]: path.read_bytes()
                    for path in cache.root.glob("*/payload.json")}
        assert len(payloads) > 17
        return artifacts, payloads

    expected = read_stage(reference._compute_nifti_based_dvh_7b1f4c0, "reference")
    actual = read_stage(dvh._compute_nifti_based_dvh, "current")
    assert actual == expected


@pytest.mark.parametrize("distance", [np.hypot(1.1, 2.3), -np.hypot(1.1, 2.3), -1.1])
@pytest.mark.parametrize("solid", [False, True], ids=["border-with-holes", "no-background"])
def test_boxed_margin_matches_full_ct_at_cutoff(distance, solid):
    mask = np.ones((13, 14, 17), dtype=bool)
    if not solid:
        mask[9:] = False
        mask[:, 12:] = False
        mask[:, :, 13:] = False
        mask[2:4, 4:8, 5:9] = False
    spacing = (1.1, 2.3, 3.7)
    config = CustomStructureConfig("derived", "union", ["source"], MarginConfig(uniform_mm=distance))
    expected = CustomStructureProcessor(spacing).process_custom_structure(
        config, {"source": np.moveaxis(mask, 0, -1)})
    with SpooledTemporaryFile(max_size=1) as spool:
        source_box = mask_box(mask)
        processor = NiftiCustomStructureProcessor(spacing, mask.shape, spool)
        processor.custom_configs.append(config)
        packed = processor.build_masks({"source": PackedMask.write(source_box, mask[source_box], spool)})
        assert "derived" in packed
        actual = np.zeros(mask.shape, dtype=bool)
        actual[packed["derived"].box] = packed["derived"].unpack()
    np.testing.assert_array_equal(actual, np.moveaxis(expected, -1, 0))


def test_packed_mask_round_trips_yxz_memory_layout():
    mask_yxz = np.arange(18).reshape(1, 9, 2) % 7 != 0
    mask_zyx = np.moveaxis(mask_yxz, -1, 0)
    assert not np.packbits(mask_zyx, axis=-1).flags.c_contiguous
    with SpooledTemporaryFile(max_size=1) as spool:
        packed = PackedMask.write(mask_box(mask_zyx), mask_zyx, spool)
        np.testing.assert_array_equal(packed.unpack(), mask_zyx)


def test_extreme_spacing_defers_to_full_grid_edt():
    mask = np.zeros((9, 11, 13), dtype=bool)
    mask[3:5, 4:6, 5:7] = True
    spacing = (1.e-180, 1.e-180, 1.e-180)
    margin = MarginConfig(uniform_mm=1.e-190)
    config = CustomStructureConfig("expanded", "union", ["source"], margin)
    expected = CustomStructureProcessor(spacing).process_custom_structure(
        config, {"source": np.moveaxis(mask, 0, -1)})
    with SpooledTemporaryFile() as spool:
        box = mask_box(mask)
        processor = NiftiCustomStructureProcessor(spacing, mask.shape, spool)
        processor.custom_configs.append(config)
        result = processor.build_masks({"source": PackedMask.write(box, mask[box], spool)})["expanded"]
        actual = np.zeros(mask.shape, dtype=bool)
        actual[result.box] = result.unpack()
    assert np.all(expected)
    np.testing.assert_array_equal(actual, np.moveaxis(expected, -1, 0))


def test_nifti_peak_growth_is_bounded_by_covered_curves(tmp_path, monkeypatch):
    shape = (48, 192, 192)
    course, ct, rd, dose = make_course(
        tmp_path, shape, dose_shape=(25, 73, 73), dose_spacing=(4., 4., 4.), dose_factor=10,
    )
    seg = course / "Segmentation_TotalSegmentator"
    mask = np.zeros(shape, dtype=bool)
    mask[16:19, 20:25, 25:29] = True
    mask_path = seg / "roi_000.nii.gz"
    write_mask(mask_path, mask, ct)

    images = []
    live_counts = []
    read_image = sitk.ReadImage
    read_mask = dvh._read_nifti_mask
    measure = dvh._compute_metrics_from_arrays

    def track_mask_images(filename, *args, **kwargs):
        image = read_image(filename, *args, **kwargs)
        if isinstance(filename, str) and os.path.basename(filename).startswith("roi_"):
            images.append(ref(image))
        return image

    def track_aligned_mask(path, ct_image):
        image, digest = read_mask(path, ct_image)
        if image is not None:
            images.append(ref(image))
        return image, digest

    def track_at_measurement(*args, **kwargs):
        live = {id(image) for weak in images if (image := weak()) is not None}
        live_counts.append(len(live))
        return measure(*args, **kwargs)

    monkeypatch.setattr(sitk, "ReadImage", track_mask_images)
    monkeypatch.setattr(dvh, "_read_nifti_mask", track_aligned_mask)
    monkeypatch.setattr(dvh, "_compute_metrics_from_arrays", track_at_measurement)

    def peak(count):
        for i in range(1, count):
            path = seg / f"roi_{i:03}.nii.gz"
            if not path.exists():
                path.hardlink_to(mask_path)
        gc.collect()
        images.clear()
        live_counts.clear()
        tracemalloc.start()
        try:
            rows = dvh._compute_nifti_based_dvh(course, None, dose, rd, None, set())
            allocated = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert len(rows) == count
        assert len(images) >= 2 * count and len(live_counts) == count
        assert max(live_counts) <= 1, f"{max(live_counts)} decoded masks were live during measurement"
        assert all(image() is None for image in images)
        assert all(row["dose_grid_coverage_status"] == "fully_covered" for row in rows)
        bins = len(rows[0]["_curve_data"])
        assert bins >= 1400
        assert all(len(row["_curve_data"]) == bins for row in rows)
        return allocated, bins

    peak(1)  # Warm lazy imports outside the compared measurements.
    small, small_bins = peak(10)
    large, large_bins = peak(80)
    assert small_bins == large_bins
    # The allowance includes the course budget for 70 additional curves
    # and 8 MiB for other row data. The original loading loop retained
    # another 118 MiB of CT masks in addition to those curves.
    allowance = dvh._DVH_CURVE_BYTES_PER_BIN_ROI * large_bins * (80 - 10) + 8 * 1024**2
    print(f"Allocation peaks: {small}, {large} bytes. Bins per ROI: {large_bins}. Allowance: {allowance}.")
    assert large - small <= allowance, (small, large, allowance)


@pytest.mark.parametrize("spacing,margin_mm", [
    ((1.e-110, 1.e-110, 1.e-110), -1.5e-110),
    ((1.e-120, 1.e-120, 1.e-120), -1.5e-120),
    ((1.e-150, 1.e-150, 1.e-150), -1.5e-150),
    ((1.e-110, 1.e-110, 1.), -2.5e-110),
])
def test_margin_erosion_matches_full_grid_at_edt_underflow_spacings(spacing, margin_mm):
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[:10, :10, :10] = True
    mask[0, 5, 2] = False
    config = CustomStructureConfig("derived", "union", ["src"], MarginConfig(uniform_mm=margin_mm))
    expected = CustomStructureProcessor(spacing).process_custom_structure(
        config, {"src": np.moveaxis(mask, 0, -1)},
    )
    with SpooledTemporaryFile() as spool:
        box = mask_box(mask)
        processor = NiftiCustomStructureProcessor(spacing, mask.shape, spool)
        processor.custom_configs.append(config)
        packed = processor.build_masks({"src": PackedMask.write(box, mask[box], spool)})["derived"]
        actual = np.zeros_like(mask)
        actual[packed.box] = packed.unpack()
    np.testing.assert_array_equal(actual, np.moveaxis(expected, -1, 0))


@pytest.mark.parametrize("ct_shape,spacing,full_grid", [
    ((9, 9, 9), (.001, 1., 1.), False),
    ((9, 9, 9), (.00099, 1., 1.), True),
    ((9, 9, 9), (1000., 1., 1.), False),
    ((9, 9, 9), (1000.01, 1., 1.), True),
    ((1001, 9, 9), (1., 1., 1000.), False),
    ((1002, 9, 9), (1., 1., 1000.), True),
])
def test_margin_uses_physical_spacing_and_span_bounds(ct_shape, spacing, full_grid, monkeypatch):
    called_with = []
    full_grid_edt = CustomStructureProcessor.apply_margin

    def record(self, mask, margin):
        called_with.append(mask.shape)
        return full_grid_edt(self, mask, margin)

    monkeypatch.setattr(CustomStructureProcessor, "apply_margin", record)
    mask = np.zeros(ct_shape, dtype=bool)
    mask[4, 4, 4] = True
    config = CustomStructureConfig("derived", "union", ["src"], MarginConfig(uniform_mm=.0005))
    with SpooledTemporaryFile() as spool:
        box = mask_box(mask)
        processor = NiftiCustomStructureProcessor(spacing, ct_shape, spool)
        processor.custom_configs.append(config)
        assert "derived" in processor.build_masks({"src": PackedMask.write(box, mask[box], spool)})
    assert len(called_with) == 1
    assert (called_with[0] == (ct_shape[1], ct_shape[2], ct_shape[0])) is full_grid


@pytest.mark.parametrize("margin_mm", [-1.5, 2.5])
def test_direct_margin_of_empty_mask_matches_base(margin_mm):
    mask = np.zeros((9, 11, 13), dtype=bool)
    spacing = (.9, 1.1, 2.1)
    margin = MarginConfig(uniform_mm=margin_mm)
    expected = CustomStructureProcessor(spacing).apply_margin(np.moveaxis(mask, 0, -1), margin)
    with SpooledTemporaryFile() as spool:
        processor = NiftiCustomStructureProcessor(spacing, mask.shape, spool)
        actual = processor.apply_margin(mask, margin)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, np.moveaxis(expected, -1, 0))


@pytest.mark.parametrize("spacing,build_first,margin_mm", [
    pytest.param((1., 1., 2.), False, 2., id="fresh-processor"),
    pytest.param(None, False, 2., id="without-spacing"),
    pytest.param((1., 1., 2.), True, 1., id="after-build"),
])
def test_direct_margin_of_nonempty_mask_matches_base(spacing, build_first, margin_mm):
    shape = (10, 12, 14)
    mask = np.zeros(shape, dtype=bool)
    mask[-3:, -3:, -3:] = True
    margin = MarginConfig(uniform_mm=margin_mm)
    expected = CustomStructureProcessor(spacing).apply_margin(np.moveaxis(mask, 0, -1), margin)
    with SpooledTemporaryFile() as spool:
        processor = NiftiCustomStructureProcessor(spacing, shape, spool)
        if build_first:
            source = np.zeros(shape, dtype=bool)
            source[2, 2, 2] = True
            box = mask_box(source)
            processor.custom_configs.append(CustomStructureConfig("derived", "union", ["src"]))
            assert "derived" in processor.build_masks({"src": PackedMask.write(box, source[box], spool)})
        actual = processor.apply_margin(mask, margin)

    if spacing is None:
        assert actual is mask
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, np.moveaxis(expected, -1, 0))


def test_build_masks_clears_outcomes_for_reused_processor():
    mask = np.ones((3, 3, 3), dtype=bool)
    with SpooledTemporaryFile() as spool:
        processor = NiftiCustomStructureProcessor((1., 1., 1.), mask.shape, spool)
        processor.custom_configs.append(CustomStructureConfig("derived", "union", ["src", "missing"]))
        available = {"src": PackedMask.write(mask_box(mask), mask, spool)}
        assert "derived" in processor.build_masks(available)
        assert processor.partial_structures == {"derived": ["missing"]}
        assert processor.structure_outcomes["derived"]["status"] == "generated_partial"
        processor.custom_configs.clear()
        assert processor.build_masks({}) == {}
        assert processor.partial_structures == {}
        assert processor.structure_outcomes == {}
