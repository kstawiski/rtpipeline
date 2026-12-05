"""Synthetic planning CT regressions for RTpipeline 3.0.11."""
import copy
import json

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid

from rtpipeline import cli, dvh, dvh_rotation, organize, radiomics, segmentation, snakemake_delegate, workflow_delegate
from rtpipeline.course_contract import load_course_contract
from rtpipeline.original_segmentation import require_current_original_mask
from rtpipeline.radiomics_ct_contract import course_declares_no_planning_ct
from rtpipeline.robustness_completion import read_robustness_completion_sentinel
from rtpipeline.rtstruct_geometry import contours_on_referenced_planes, rtstruct_mask_to_image
from rtpipeline.stage_completion import _validate_stage_specific_outcome, stage_definition
from rtpipeline.stage_completion import write_stage_completion_sentinel
from synthetic_ct_series import uniform_z_positions, write_ct_series
from synthetic_rt_fixtures import make_struct
from test_ct_export_integration import clinical_roi
from test_nifti_nonuniform_fallback import _config, dcm2niix  # noqa: F401
from test_radiomics_not_applicable import (
    _dependency, _ledger_record, _no_stage_launch, _robustness_config,
    _run_robustness, _run_wrapper, _stage_workflow, campaign_ledger,
)

IRREGULAR_Z = [0., 3., 6., 8.4, 11.4, 14.4, 17.4, 19.8, 22.8, 25.8, 28.8, 31.8]


def _write_struct(path, ct_paths):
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


def _organize(tmp_path, dcm2niix, monkeypatch, paths):
    config = _config(tmp_path, dcm2niix)
    _write_struct(config.dicom_root / "struct.dcm", paths)
    config.max_workers_override = 1
    monkeypatch.setenv("RTPIPELINE_INDEX_PROCESSES", "1")
    monkeypatch.setenv("RTPIPELINE_MASK_PROCESSES", "1")
    courses = organize.organize_and_merge(config, metadata_snapshot={})
    assert len(courses) == 1
    return config, courses[0]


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


def test_constant_planning_ct_closes_existing_workflow_path(tmp_path, dcm2niix, monkeypatch):
    paths = _aria_series(tmp_path, varying=False)
    config, course = _organize(tmp_path, dcm2niix, monkeypatch, paths)
    course_dir = course.dirs.root
    exclusion = {"reason_code": "PLANNING_IMAGE_WITHOUT_ANATOMY", "constant_value": -1000.0, "slice_count": len(paths)}
    contract = load_course_contract(course_dir)
    assert contract.planning_ct["exclusion"] == exclusion
    assert course_declares_no_planning_ct(course_dir)
    assert not list(course.dirs.dicom_ct.iterdir())
    assert not list(course.dirs.nifti.iterdir())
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
