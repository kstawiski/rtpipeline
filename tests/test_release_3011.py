"""Synthetic planning CT regressions for RTpipeline 3.0.11."""
import copy
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import SpatialRegistrationStorage, generate_uid

from rtpipeline import cli, dvh, dvh_rotation, organize, radiomics, segmentation, snakemake_delegate, workflow_delegate
from rtpipeline import radiomics_conda, radiomics_parallel
from rtpipeline.course_contract import load_course_contract
from rtpipeline.organize_ledger import read_organize_ledger
from rtpipeline.original_segmentation import require_current_original_mask
from rtpipeline.radiomics_ct_contract import course_declares_no_planning_ct
from rtpipeline.robustness_completion import read_robustness_completion_sentinel
from rtpipeline.rtstruct_geometry import contours_on_referenced_planes, rtstruct_mask_to_image
from rtpipeline.stage_completion import _validate_stage_specific_outcome, stage_definition
from rtpipeline.stage_completion import write_stage_completion_sentinel
from synthetic_ct_series import uniform_z_positions, write_ct_series
from synthetic_rt_fixtures import _new_dataset, make_struct
from test_ct_export_integration import clinical_roi
from test_nifti_nonuniform_fallback import _config, dcm2niix  # noqa: F401
from test_radiomics_fail_closed import _FakeExtractor
from test_radiomics_not_applicable import (
    _dependency, _ledger_record, _no_stage_launch, _robustness_config,
    _run_robustness, _run_wrapper, _stage_workflow, campaign_ledger,
)

IRREGULAR_Z = [0., 3., 6., 8.4, 11.4, 14.4, 17.4, 19.8, 22.8, 25.8, 28.8, 31.8]
# The equalized planes bracketing 14 mm are at 13.444 and 14.667 mm,
# which map to the source slices at 13 and 15 mm.
UNMAPPED_SLICE_Z = [0., 3., 6., 9., 12., 13., 14., 15., 18., 21., 24., 27., 30., 33.]
UNMAPPED_ROI_SLICE_INDEX = UNMAPPED_SLICE_Z.index(14.)
EMPTY_AFTER_EQUALIZATION = "ROI_MASK_EMPTY_AFTER_EQUALIZATION"


def _write_struct(path, ct_paths, *, roi_slice_index=None):
    headers = [pydicom.dcmread(item, stop_before_pixels=True) for item in ct_paths]
    first = headers[0]
    make_struct(path, generate_uid(), patient_id=first.PatientID,
                study_uid=first.StudyInstanceUID, frame_uid=first.FrameOfReferenceUID)
    structure = pydicom.dcmread(path)
    series = Dataset()
    series.SeriesInstanceUID = first.SeriesInstanceUID
    series.ContourImageSequence = Sequence([])
    for image in headers:
        reference = Dataset()
        reference.ReferencedSOPClassUID = image.SOPClassUID
        reference.ReferencedSOPInstanceUID = image.SOPInstanceUID
        series.ContourImageSequence.append(reference)
    structure.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence = Sequence([series])
    structure.save_as(path, enforce_file_format=True)
    clinical_roi(path, ct_paths, pattern=None)
    if roi_slice_index is not None:
        structure = pydicom.dcmread(path)
        roi = structure.ROIContourSequence[0]
        contour = roi.ContourSequence[0]
        image = headers[roi_slice_index]
        points = list(contour.ContourData)
        points[2::3] = [float(image.ImagePositionPatient[2])] * contour.NumberOfContourPoints
        contour.ContourData = points
        contour.ContourImageSequence[0].ReferencedSOPInstanceUID = image.SOPInstanceUID
        roi.ContourSequence = Sequence([contour])
        structure.save_as(path, enforce_file_format=True)


def _organize(tmp_path, dcm2niix, monkeypatch, paths, *, roi_slice_index=None):
    config = _config(tmp_path, dcm2niix)
    _write_struct(config.dicom_root / "struct.dcm", paths, roi_slice_index=roi_slice_index)
    config.max_workers_override = 1
    monkeypatch.setenv("RTPIPELINE_INDEX_PROCESSES", "1")
    monkeypatch.setenv("RTPIPELINE_MASK_PROCESSES", "1")
    courses = organize.organize_and_merge(config, metadata_snapshot={})
    assert len(courses) == 1
    return config, courses[0]


def test_custom_model_radiomics_uses_equalized_planning_ct(
    tmp_path, dcm2niix, monkeypatch, rasterizer_guard_stub,
):
    paths = write_ct_series(tmp_path / "dicom" / "CT", IRREGULAR_Z, signed=True)
    config, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    model = course.dirs.root / "Segmentation_CustomModels" / "demo_model"
    model.mkdir(parents=True)
    rtstruct = model / "rtstruct.dcm"
    _write_struct(rtstruct, paths)
    structure = pydicom.dcmread(rtstruct)
    structure.StructureSetROISequence[0].ROIName = "Bladder"
    structure.save_as(rtstruct, enforce_file_format=True)
    (model / "manifest.json").write_text(json.dumps({"expected_structures": ["Bladder"]}))
    mask_path = next(course.dirs.segmentation_original.rglob("Asymmetric.nii.gz"))
    voxels = np.count_nonzero(sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path))))
    assert voxels > 0
    config.radiomics_min_voxels = voxels + 1
    monkeypatch.setattr(radiomics, "_extractor", lambda *_: _FakeExtractor())

    radiomics.radiomics_for_course(config, course.dirs.root)
    table = pd.read_parquet(course.dirs.root / "radiomics_ct.parquet")
    model_rows = table.loc[table["segmentation_source"] == "CustomModel:demo_model"]
    assert set(model_rows["extraction_status"]) == {"below_minimum_voxels"}
    assert set(model_rows["roi_original_name"]) == {"Bladder"}
    assert set(model_rows["native_mask_voxel_count"]) == {voxels}


@pytest.fixture
def unmapped_slice_course(tmp_path, dcm2niix, monkeypatch, rasterizer_guard_stub):
    paths = write_ct_series(tmp_path / "dicom" / "CT", UNMAPPED_SLICE_Z, signed=True)
    config, course = _organize(
        tmp_path, dcm2niix, monkeypatch, paths, roi_slice_index=UNMAPPED_ROI_SLICE_INDEX,
    )
    monkeypatch.setattr(radiomics, "_extractor", lambda *_: _FakeExtractor())
    return config, course, paths


def test_equalized_rtstruct_reader_rejects_mask_on_unmapped_slice(unmapped_slice_course):
    _, course, _ = unmapped_slice_course
    contract = load_course_contract(course.dirs.root)
    reference = sitk.ReadImage(str(contract.planning_ct_nifti))
    conversion = contract.planning_ct["nifti_provenance"]["nifti_conversion"]
    omission, = (course.dirs.metadata / "original_segmentation_omissions").glob("*.json")
    skipped, = json.loads(omission.read_text())["skipped_structures"]
    assert skipped["roi_name"] == "Asymmetric"
    assert skipped["reason_code"] == "ROI_MASK_EMPTY_AFTER_EQUALIZATION"
    assert not list(course.dirs.segmentation_original.rglob("*.nii.gz"))

    failures = []
    args = (contract.planning_ct_dir, contract.authoritative_rtstruct_path)
    kwargs = {
        "equalized_reference": (reference, conversion),
        "scoped_reader": True,
        "best_effort": True,
        "failure_outcomes": failures,
    }
    masks = radiomics._rtstruct_masks(*args, **kwargs)
    assert "Asymmetric" not in masks
    failure, = failures
    assert (failure["roi_name"], failure["failure_kind"], failure["structural_code"]) == (
        "Asymmetric", "degenerate_mask", skipped["reason_code"],
    )
    with pytest.raises(radiomics.RadiomicsCourseExtractionError, match=skipped["reason_code"]):
        radiomics._rtstruct_masks(
            *args, **kwargs, requiredness_by_roi={"Asymmetric": radiomics.Requiredness.ANALYSIS_REQUIRED},
        )


def _set_roi_requiredness(config, required, name="Asymmetric", source="Manual"):
    group = "required_rois" if required else "optional_rois"
    config.radiomics_analysis_contract = {"CT": {group: [{"canonical_name": name, "source": source}]}}


def _assert_equalization_ledger(course, name):
    ledger = json.loads((course.dirs.metadata / "radiomics_ct_roi_ledger.json").read_text())
    row, = (row for row in ledger["course_roi"] if row["roi_name"] == name)
    assert (row["disposition"], row["reason_code"]) == ("excluded", EMPTY_AFTER_EQUALIZATION)


def _assert_equalization_rows(course, name):
    table = pd.read_parquet(course.dirs.root / "radiomics_ct.parquet")
    rows = table.loc[table["roi_original_name"] == name]
    assert set(rows["extraction_arm"]) == {"primary_resegmented", "sensitivity_raw"}
    assert set(rows["extraction_failure_kind"]) == {"degenerate_mask"}
    assert set(rows["roi_structural_code"]) == {EMPTY_AFTER_EQUALIZATION}
    outcome = radiomics.outcome_from_output(course.dirs.root / "radiomics_ct.xlsx")
    failure, = (row for row in outcome.roi_failures if row["roi_name"] == name)
    assert failure["structural_code"] == EMPTY_AFTER_EQUALIZATION


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
def test_sequential_radiomics_equalization_reason(unmapped_slice_course, required):
    config, course, _ = unmapped_slice_course
    _set_roi_requiredness(config, required)
    if required:
        with pytest.raises(radiomics.RadiomicsCourseExtractionError, match=EMPTY_AFTER_EQUALIZATION):
            radiomics.radiomics_for_course(config, course.dirs.root)
    else:
        outcome = radiomics.radiomics_for_course(config, course.dirs.root)
        _assert_equalization_rows(course, "Asymmetric")
        failure, = outcome.roi_failures
        assert failure["structural_code"] == EMPTY_AFTER_EQUALIZATION
    _assert_equalization_ledger(course, "Asymmetric")


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
def test_parallel_radiomics_equalization_reason(unmapped_slice_course, monkeypatch, required):
    config, course, _ = unmapped_slice_course
    _set_roi_requiredness(config, required)
    # Use the real worker initializer and extraction function with a local executor.
    monkeypatch.setattr(
        radiomics_parallel, "ProcessPoolExecutor",
        lambda *, mp_context, **kwargs: ThreadPoolExecutor(**kwargs),
    )
    monkeypatch.setattr(radiomics_parallel, "_WORKER_STATE", {})
    monkeypatch.setattr(radiomics, "_extractor_large_roi", lambda *_: _FakeExtractor())
    if required:
        with pytest.raises(radiomics.RadiomicsCourseExtractionError, match=EMPTY_AFTER_EQUALIZATION):
            radiomics_parallel.parallel_radiomics_for_course(config, course.dirs.root, max_workers=1)
    else:
        outcome = radiomics_parallel.parallel_radiomics_for_course(config, course.dirs.root, max_workers=1)
        _assert_equalization_ledger(course, "Asymmetric")
        _assert_equalization_rows(course, "Asymmetric")
        failure, = outcome.roi_failures
        assert failure["structural_code"] == EMPTY_AFTER_EQUALIZATION


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
def test_conda_radiomics_equalization_reason(unmapped_slice_course, monkeypatch, required):
    config, course, _ = unmapped_slice_course
    _set_roi_requiredness(config, required)
    # Precomputed preparation failures should publish without extracting features.
    monkeypatch.setattr(radiomics_conda, "check_radiomics_env", lambda **_: True)
    if required:
        with pytest.raises(radiomics.RadiomicsCourseExtractionError, match=EMPTY_AFTER_EQUALIZATION):
            radiomics_conda.radiomics_for_course(course.dirs.root, config, max_workers=1)
    else:
        radiomics_conda.radiomics_for_course(course.dirs.root, config, max_workers=1)
        _assert_equalization_ledger(course, "Asymmetric")
        _assert_equalization_rows(course, "Asymmetric")


@pytest.mark.parametrize("required", [False, True], ids=["optional", "required"])
def test_sequential_rs_custom_equalization_reason(unmapped_slice_course, monkeypatch, required):
    config, course, paths = unmapped_slice_course
    rtstruct = course.dirs.root / "RS_custom.dcm"
    _write_struct(rtstruct, paths, roi_slice_index=UNMAPPED_ROI_SLICE_INDEX)
    structure = pydicom.dcmread(rtstruct)
    structure.StructureSetROISequence[0].ROIName = "Bladder"
    structure.save_as(rtstruct, enforce_file_format=True)
    monkeypatch.setattr(radiomics, "_is_rs_custom_stale", lambda *_: False)
    _set_roi_requiredness(config, required, name="Bladder", source="Custom")
    if required:
        with pytest.raises(radiomics.RadiomicsCourseExtractionError, match=EMPTY_AFTER_EQUALIZATION):
            radiomics.radiomics_for_course(config, course.dirs.root)
    else:
        outcome = radiomics.radiomics_for_course(config, course.dirs.root)
        _assert_equalization_ledger(course, "Bladder")
        _assert_equalization_rows(course, "Bladder")
        failure, = (row for row in outcome.roi_failures if row["roi_name"] == "Bladder")
        assert (failure["failure_kind"], failure["reason_code"]) == (
            "degenerate_mask", EMPTY_AFTER_EQUALIZATION,
        )


@pytest.mark.parametrize("signed,method", [
    (False, "dcm2niix_signed_staging_equalized"),
    (True, "dcm2niix_native_equalized"),
])
def test_equalized_planning_ct_exports_clinical_mask(tmp_path, dcm2niix, monkeypatch, signed, method,
                                                      rasterizer_guard_stub):
    paths = write_ct_series(tmp_path / "dicom" / "CT", IRREGULAR_Z, signed=signed)
    _, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    course_dir = course.dirs.root
    contract = load_course_contract(course_dir)
    reference = sitk.ReadImage(str(contract.planning_ct_nifti))
    conversion = contract.planning_ct["nifti_provenance"].get("nifti_conversion")
    export = next(course.dirs.segmentation_original.iterdir())
    manifest = json.loads((export / "metadata.json").read_text())
    assert manifest["geometry_status"] == "equalized_slice_mapping"
    assert conversion["method"] == method
    mask_path = export / "Asymmetric.nii.gz"
    require_current_original_mask(mask_path)
    _validate_stage_specific_outcome(course_dir, stage_definition("segmentation"), "ok", [])

    # Independent coordinate oracle. The synthetic contour occupies source
    # rows 3–6 and columns 4–8 on slices 3–6, inclusive.
    mask_image = sitk.ReadImage(str(mask_path))
    assert mask_image.GetSize() == reference.GetSize()
    for getter in ("GetOrigin", "GetSpacing", "GetDirection"):
        assert getattr(mask_image, getter)() == getattr(reference, getter)()
    output_z = [reference.TransformIndexToPhysicalPoint((0, 0, k))[2] for k in range(reference.GetSize()[2])]
    nearest = [min(range(len(IRREGULAR_Z)), key=lambda i: (abs(z - IRREGULAR_Z[i]), IRREGULAR_Z[i])) for z in output_z]
    distance = max(abs(z - IRREGULAR_Z[i]) for z, i in zip(output_z, nearest))
    assert manifest["geometry_mapping"] == {
        "rule": "nearest_source_slice_ties_lower_normal_position",
        "max_slice_normal_distance_mm": pytest.approx(distance),
    }
    expected = np.zeros(tuple(reversed(reference.GetSize())), dtype=bool)
    for k, index in enumerate(nearest):
        if index in range(3, 7):
            x, y, _ = reference.TransformPhysicalPointToIndex((-46.0, -37.0, output_z[k]))
            x2, y2, _ = reference.TransformPhysicalPointToIndex((-42.0, -34.0, output_z[k]))
            expected[k, min(y, y2):max(y, y2) + 1, min(x, x2):max(x, x2) + 1] = True
    np.testing.assert_array_equal(sitk.GetArrayFromImage(mask_image), expected)
    read_masks = radiomics._rtstruct_masks(
        contract.planning_ct_dir, contract.authoritative_rtstruct_path,
        equalized_reference=(reference, conversion), scoped_reader=True,
    )
    np.testing.assert_array_equal(read_masks["Asymmetric"], np.moveaxis(expected, 0, -1))

    # Scientific consumers share the published grid. An ordinary reference on
    # the same irregular source still follows the strict mapping.
    files = [pydicom.dcmread(path, stop_before_pixels=True) for path in paths]
    raw_mask = np.ones((16, 20, len(files)), dtype=bool)
    with pytest.raises(ValueError, match="MASK_GRID_NOT_EQUIVALENT"):
        rtstruct_mask_to_image(raw_mask, files, reference)
    overrun = sitk.Image(reference)
    x, y, z = overrun.GetOrigin()
    overrun.SetOrigin((x, y, z - 0.011))
    with pytest.raises(ValueError, match="extrapolate beyond"):
        rtstruct_mask_to_image(raw_mask, files, overrun, conversion=conversion)
    shifted = copy.deepcopy(files)
    shifted[-1].ImagePositionPatient[0] += 0.011
    with pytest.raises(ValueError, match="in-plane voxel centers"):
        rtstruct_mask_to_image(raw_mask, shifted, reference, conversion=conversion)

    case_path = course.dirs.metadata / "case_metadata.json"
    case = json.loads(case_path.read_text())
    del case["course_contract"]["planning_ct"]["nifti_provenance"]["nifti_conversion"]
    case_path.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="lacks verified conversion provenance"):
        _validate_stage_specific_outcome(course_dir, stage_definition("segmentation"), "ok", [])


def test_equalized_slice_tie_and_reference_flip(tmp_path, dcm2niix, monkeypatch):
    paths = write_ct_series(tmp_path / "dicom" / "CT", IRREGULAR_Z, signed=True)
    _, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    conversion = course.planning_ct_conversion
    source = [pydicom.dcmread(path, stop_before_pixels=True) for path in paths]
    labels = np.zeros((16, 20, len(paths)), dtype=bool)
    labels[1, 2, 0] = True
    labels[3, 4, 1] = True
    # The center plane is exactly between z=0 and z=3. Traverse the target
    # planes in the reverse order to distinguish physical and index-based ties.
    reference = sitk.Image([20, 16, 3], sitk.sitkInt16)
    reference.SetOrigin((-50.0, -40.0, 3.0))
    reference.SetSpacing((1.0, 1.0, 1.5))
    reference.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
    mapped = rtstruct_mask_to_image(labels, source, reference, conversion=conversion)
    assert np.argwhere(sitk.GetArrayFromImage(mapped)).tolist() == [[0, 3, 4], [1, 1, 2], [2, 1, 2]]


def test_equalized_reference_used_for_automatic_rtstruct_and_dvh(tmp_path, dcm2niix, monkeypatch):
    paths = write_ct_series(tmp_path / "dicom" / "CT", IRREGULAR_Z, signed=True)
    for path in paths:
        ds = pydicom.dcmread(path)
        ds.StudyID = "SYNTHETIC"
        ds.save_as(path, enforce_file_format=True)
    _, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    contract = load_course_contract(course.dirs.root)
    reference = sitk.ReadImage(str(contract.planning_ct_nifti))
    seg_dir = course.dirs.segmentation_totalseg / "CT"
    seg_dir.mkdir()
    manual_mask = next(course.dirs.segmentation_original.rglob("Asymmetric.nii.gz"))
    (seg_dir / "total--asymmetric.nii.gz").write_bytes(manual_mask.read_bytes())
    automatic = segmentation._ensure_model_rtstruct_from_masks(
        contract.planning_ct_dir, seg_dir, "CT", "total", equalized_nifti=contract.planning_ct_nifti,
    )
    assert automatic is not None
    assert contours_on_referenced_planes(pydicom.dcmread(automatic), [
        pydicom.dcmread(path, stop_before_pixels=True) for path in paths
    ])[0]

    class SyntheticDose:
        def sample_image(self, image, *, half_voxel_edges):
            assert image.GetSize() == reference.GetSize()
            assert image.GetSpacing() == reference.GetSpacing()
            assert image.GetOrigin() == reference.GetOrigin()
            shape = tuple(reversed(image.GetSize()))
            return np.full(shape, 2.0), np.ones(shape, dtype=bool)

    monkeypatch.setattr(dvh_rotation, "PatientDoseGrid", lambda _: SyntheticDose())
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "custom_structures:\n"
        "  - name: synthetic_union\n"
        "    operation: union\n"
        "    source_structures: [asymmetric, second]\n"
    )
    (seg_dir / "total--second.nii.gz").write_bytes(manual_mask.read_bytes())
    rows = dvh._compute_nifti_based_dvh(
        course.dirs.root, custom, Dataset(), tmp_path / "synthetic-dose", None, set(),
    )
    voxels = np.count_nonzero(sitk.GetArrayFromImage(sitk.ReadImage(str(manual_mask))))
    assert len(rows) == 3
    assert all(row["Volume (cm³)"] == pytest.approx(voxels * np.prod(reference.GetSpacing()) / 1000) for row in rows)
    closure, = (course.dirs.metadata / "dvh_derived_masks").glob("*.json")
    assert str(contract.planning_ct_nifti) in {source["path"] for source in json.loads(closure.read_text())["ct_sources"]}


def _aria_series(tmp_path, *, varying):
    count = 12
    pixels = {i: np.zeros((16, 20), dtype=np.uint16) for i in range(count)}
    if varying:
        pixels[count - 1][-1, -1] = 1
    paths = write_ct_series(tmp_path / "dicom" / "CT", uniform_z_positions(count),
                            signed=False, overrides=pixels)
    for path in paths:
        ds = pydicom.dcmread(path)
        ds.ManufacturerModelName = "ARIA RTM"
        if varying:
            ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.save_as(path, enforce_file_format=True)
    return paths


def test_constant_planning_ct_excluded_when_conversion_is_refused(tmp_path, dcm2niix, monkeypatch):
    monkeypatch.setenv("RTPIPELINE_INDEX_PROCESSES", "1")
    monkeypatch.setenv("RTPIPELINE_MASK_PROCESSES", "1")
    # Both stacks exceed the signed staging range. Only the constant one
    # should take the ordinary no-planning-CT path after conversion fails.
    for varying in (True, False):
        config = _config(tmp_path / ("varying" if varying else "constant"), dcm2niix)
        config.max_workers_override = 1
        pixels = {i: np.full((16, 20), 40000, dtype=np.uint16) for i in range(len(IRREGULAR_Z))}
        if varying:
            pixels[len(IRREGULAR_Z) - 1][-1, -1] = 40001
        paths = write_ct_series(config.dicom_root / "CT", IRREGULAR_Z, signed=False, overrides=pixels)
        _write_struct(config.dicom_root / "struct.dcm", paths)
        courses = organize.organize_and_merge(config, metadata_snapshot={})
        entry, = read_organize_ledger(config.output_root)["courses"]
        if varying:
            assert not courses
            assert entry["status"] == "technical_quarantine"
            assert entry["reason"].startswith("CourseContractError: ")
            assert entry["reason"].endswith(
                "planning CT contract has DICOM data but no NIfTI path (ct_hygiene_no_safe_exclusions)"
            )
            assert entry.get("planning_ct_exclusion") is None
        else:
            assert entry["status"] == "validated", entry["reason"]
            course, = courses
            assert course_declares_no_planning_ct(course.dirs.root)
            exclusion = {
                "reason_code": "PLANNING_IMAGE_WITHOUT_ANATOMY",
                "constant_value": 39000.0,
                "slice_count": len(paths),
            }
            assert entry["planning_ct_exclusion"] == exclusion
            assert load_course_contract(course.dirs.root).planning_ct["exclusion"] == exclusion


def test_constant_planning_ct_keeps_reg_linked_secondary_nifti(tmp_path, dcm2niix, monkeypatch):
    paths = _aria_series(tmp_path, varying=False)
    related = write_ct_series(tmp_path / "dicom" / "CT_REL", uniform_z_positions(4), signed=True)
    planning_header = pydicom.dcmread(paths[0], stop_before_pixels=True)
    related_header = pydicom.dcmread(related[0], stop_before_pixels=True)
    reg = _new_dataset(SpatialRegistrationStorage, generate_uid(), patient_id=planning_header.PatientID)
    reg.Modality = "REG"
    reg.StudyInstanceUID = planning_header.StudyInstanceUID
    reg.SeriesInstanceUID = generate_uid()
    registration = Dataset()
    registration.FrameOfReferenceUID = planning_header.FrameOfReferenceUID
    reg.RegistrationSequence = Sequence([registration])
    reference = Dataset()
    reference.SeriesInstanceUID = related_header.SeriesInstanceUID
    reg.ReferencedSeriesSequence = Sequence([reference])
    reg.save_as(tmp_path / "dicom" / "reg.dcm", enforce_file_format=True)

    _, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    assert course_declares_no_planning_ct(course.dirs.root)
    assert not list(course.dirs.dicom_ct.iterdir())
    assert len(list(course.dirs.dicom_related.rglob("*.dcm"))) == len(related) + 1
    volume, = course.dirs.nifti.glob("*.nii.gz")
    sidecar, = course.dirs.nifti.glob("*.metadata.json")
    assert sidecar.name == volume.name.removesuffix(".nii.gz") + ".metadata.json"
    assert json.loads(sidecar.read_text())["series_instance_uid"] == related_header.SeriesInstanceUID
    image = sitk.GetArrayFromImage(sitk.ReadImage(str(volume)))
    assert image.shape == (len(related), 16, 20)
    assert np.ptp(image) > 0


def test_constant_planning_ct_closes_existing_workflow_path(tmp_path, dcm2niix, monkeypatch):
    paths = _aria_series(tmp_path, varying=False)
    config, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    course_dir = course.dirs.root
    exclusion = {"reason_code": "PLANNING_IMAGE_WITHOUT_ANATOMY", "constant_value": -1000.0, "slice_count": len(paths)}
    contract = load_course_contract(course_dir)
    assert contract.planning_ct["exclusion"] == exclusion
    assert course_declares_no_planning_ct(course_dir)
    assert not list(course.dirs.dicom_ct.iterdir())
    assert not list(course.dirs.nifti.glob("*.nii*"))
    assert not list(course.dirs.nifti.glob("*.metadata.json"))
    assert not list(course.dirs.segmentation_original.iterdir())
    assert all(path.is_file() for path in paths)

    # Exercise rehydration and the same organizer validation used for the manifest.
    config.resume = True
    assert len(organize.organize_and_merge(config, metadata_snapshot={})) == 1
    write_stage_completion_sentinel(course_dir, course_dir / ".organized", stage="organize", status="ok",
                                    configuration_dependency=_dependency(tmp_path, "organize"))
    validated = workflow_delegate._validate_organize(config.output_root, quarantine_invalid=False,
                                                      require_completions=True)
    assert [item["path"] for item in validated["validated_courses"]] == [str(course_dir)]
    assert validated["ledger"]["courses"][0]["planning_ct_exclusion"] == exclusion

    assert cli._execute_segment_task(cli._SegmentTask(config, course, False))
    assert json.loads((course_dir / "metadata/segmentation_status.json").read_text())["status"] == "disabled"
    write_stage_completion_sentinel(course_dir, course_dir / ".segmentation_done",
                                    stage="segmentation", status="disabled",
                                    configuration_dependency=_dependency(tmp_path, "segmentation"))

    # Use the actual wrapper and delegate in-process. Any launch of a downstream
    # producer fails the test. This also exercises the campaign ledger.
    def invoke_in_process(*, operation, arguments, **kwargs):
        result = tmp_path / "delegated.json"
        assert workflow_delegate.main(["--result-path", str(result), operation, *arguments]) == 0
        return json.loads(result.read_text())["payload"]

    monkeypatch.setattr(snakemake_delegate, "invoke", invoke_in_process)
    monkeypatch.setattr("subprocess.run", _no_stage_launch)
    for stage, sentinel, status, config_stage in (
        ("segmentation_custom", ".custom_models_done", "disabled", "custom-models"),
        ("crop_ct", ".crop_ct_done", "disabled", "crop-ct"),
        ("dvh", ".dvh_done", "disabled", "dvh"),
        ("radiomics", ".radiomics_done", "not_applicable", "radiomics"),
        ("qc", ".qc_done", "disabled", "qc"),
    ):
        workflow = _stage_workflow(tmp_path, course_dir, stage=stage, sentinel=sentinel,
                                   configuration=_dependency(tmp_path, config_stage), campaign_mode=True)
        if stage in {"segmentation_custom", "crop_ct"}:
            del workflow.input.crop
        if stage == "segmentation_custom":
            del workflow.input.custom
        _run_wrapper(workflow)
        assert json.loads((course_dir / sentinel).read_text())["status"] == status
        record = _ledger_record(course_dir, stage)
        assert (record["status"], record["returncode"]) == ("not_applicable", 0)
    assert _run_robustness(course_dir, _robustness_config(tmp_path)) == 0
    receipt = read_robustness_completion_sentinel(course_dir / ".radiomics_robustness_done")
    assert receipt.measurement_outcome == "not_applicable_no_planning_ct"
    assert campaign_ledger.rollup(config.output_root)["failed_unit_count"] == 0


def test_nonconstant_aria_derived_ct_keeps_exact_path(tmp_path, dcm2niix, monkeypatch):
    paths = _aria_series(tmp_path, varying=True)
    _, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    contract = load_course_contract(course.dirs.root)
    assert not course_declares_no_planning_ct(course.dirs.root)
    assert "exclusion" not in contract.planning_ct
    assert "nifti_conversion" not in contract.planning_ct["nifti_provenance"]
    mask_dir = next(course.dirs.segmentation_original.iterdir())
    manifest_path = mask_dir / "metadata.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["geometry_status"] == "exact_physical_mapping"
    assert "geometry_mapping" not in manifest
    manifest.update(geometry_status="equalized_slice_mapping", geometry_mapping={
        "rule": "nearest_source_slice_ties_lower_normal_position", "max_slice_normal_distance_mm": 0.0,
    })
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="lacks verified conversion provenance"):
        _validate_stage_specific_outcome(course.dirs.root, stage_definition("segmentation"), "ok", [])
