from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pydicom
import pytest

from course_contract_test_utils import (
    write_bound_aggregation_sentinels,
    write_minimal_course_contract,
    write_synthetic_plan_and_dose,
    write_synthetic_planning_ct,
)
from rtpipeline.artifact_progress import ArtifactItem, code_files, inventory
from rtpipeline.config_dependencies import materialize_stage_dependency
from rtpipeline.dvh import dvh_for_course
from rtpipeline.extraction_progress import runtime_environment
from rtpipeline.organize import (
    _ORGANIZE_PROGRESS_CODE,
    _organized_artifacts,
    _publish_course_progress_marker,
    validate_organized_course_progress,
)
from rtpipeline.organize_ledger import STATUS_VALIDATED, write_organize_ledger
from rtpipeline.stage_completion import write_stage_completion_sentinel
from rtpipeline.workflow_delegate import _validate_organize


ROOT = Path(__file__).resolve().parents[1]
AGGREGATE = ROOT / "rtpipeline" / "workflow_aggregate.py"


def _aggregate_functions():
    tree = ast.parse(AGGREGATE.read_text(encoding="utf-8"), filename=str(AGGREGATE))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef)):
            selected.append(node)
    module = ast.Module(body=selected, type_ignores=[])
    namespace: dict[str, object] = {}
    exec(compile(module, str(AGGREGATE), "exec"), namespace)
    namespace["RADIOMICS_ENABLED"] = False
    return namespace


def _validate(namespace: dict[str, object], courses: list[tuple[str, str, Path]]):
    validator = namespace["_validate_required_inputs"]
    assert callable(validator)
    return validator(courses)


def _course(tmp_path: Path) -> Path:
    course = tmp_path / "P1" / "C1"
    plan, dose = write_synthetic_plan_and_dose(course)
    write_minimal_course_contract(
        course, selected_plans=[plan], selected_doses=[dose]
    )
    pd.DataFrame({"ROI_Name": ["PTV"]}).to_excel(
        course / "dvh_metrics.xlsx", index=False
    )
    write_bound_aggregation_sentinels(course, tmp_path / "dependencies")
    return course


def test_aggregation_excludes_a_missing_contract_with_a_reason(tmp_path: Path) -> None:
    namespace = _aggregate_functions()
    course = tmp_path / "P1" / "C1"
    course.mkdir(parents=True)

    frames, errors, incomplete, noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert frames == {}
    assert ("P1", "C1") in incomplete
    assert noncomputed == {}
    assert "authoritative course contract" in errors[0]


def test_aggregation_accepts_a_valid_contract_and_required_outputs(tmp_path: Path) -> None:
    namespace = _aggregate_functions()
    course = _course(tmp_path)

    frames, errors, incomplete, noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert errors == []
    assert incomplete == {}
    assert noncomputed == {}
    assert frames[(course, "dvh")].iloc[0]["ROI_Name"] == "PTV"


def test_aggregation_excludes_a_contract_with_failed_dose_qc(tmp_path: Path) -> None:
    namespace = _aggregate_functions()
    course = _course(tmp_path)
    metadata = course / "metadata" / "case_metadata.json"
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["course_contract"]["delivery"].update(
        {
            "status": "no_records_at_all",
            "delivered_dose_gy": None,
        }
    )
    payload["course_contract"]["dose_qc"] = {
        "status": "fail",
        "pass": False,
        "threshold_gy": 40.0,
        "reasons": ["implausible dose total"],
    }
    metadata.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    frames, errors, incomplete, noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert frames == {}
    assert ("P1", "C1") in incomplete
    assert noncomputed == {}
    assert "dose QC failed" in errors[0]
    assert "implausible dose total" in errors[0]


def test_aggregation_excludes_stale_contract_identity(tmp_path: Path) -> None:
    namespace = _aggregate_functions()
    course = _course(tmp_path)
    metadata = course / "metadata" / "case_metadata.json"
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["course_contract"]["course_id"] = "different-course"
    metadata.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    frames, errors, incomplete, noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert frames == {}
    assert ("P1", "C1") in incomplete
    assert noncomputed == {}
    assert "authoritative course contract" in errors[0]


@pytest.mark.parametrize(
    "sentinel",
    [
        ".organized",
        ".segmentation_done",
        ".custom_models_done",
        ".crop_ct_done",
        ".dvh_done",
        ".qc_done",
    ],
)
def test_aggregation_still_requires_stage_sentinels(tmp_path: Path, sentinel: str) -> None:
    namespace = _aggregate_functions()
    course = _course(tmp_path)
    (course / sentinel).unlink()

    _frames, errors, incomplete, _noncomputed = namespace["_validate_required_inputs"](
        [("P1", "C1", course)]
    )

    assert ("P1", "C1") in incomplete
    assert any(sentinel in error for error in errors)


def test_aggregation_rejects_legacy_unbound_stage_sentinel(tmp_path: Path) -> None:
    namespace = _aggregate_functions()
    course = _course(tmp_path)
    (course / ".qc_done").write_text("ok\n", encoding="utf-8")

    _frames, errors, incomplete, _noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert ("P1", "C1") in incomplete
    assert isinstance(errors, list)
    assert any(".qc_done" in error and "unbound or stale" in error for error in errors)


def test_aggregation_rejects_stage_output_changed_after_completion(
    tmp_path: Path,
) -> None:
    namespace = _aggregate_functions()
    course = _course(tmp_path)
    (course / "qc_reports" / f"qc_report_{course.parent.name}_{course.name}.json").write_text(
        '{"status":"changed"}\n', encoding="utf-8"
    )

    _frames, errors, incomplete, _noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert ("P1", "C1") in incomplete
    assert isinstance(errors, list)
    assert any(".qc_done" in error and "unbound or stale" in error for error in errors)


def test_aggregation_accepts_plan_only_not_computed_and_records_reason(
    tmp_path: Path,
) -> None:
    namespace = _aggregate_functions()
    course = tmp_path / "P1" / "C1"
    plan, dose = write_synthetic_plan_and_dose(course)
    dose.unlink()
    write_minimal_course_contract(course, selected_plans=[plan], selected_doses=[])
    assert dvh_for_course(course) is None
    write_bound_aggregation_sentinels(course, tmp_path / "dependencies")

    frames, errors, incomplete, noncomputed = _validate(
        namespace, [("P1", "C1", course)]
    )

    assert errors == []
    assert incomplete == {}
    assert frames[(course, "dvh")].empty
    assert noncomputed == {
        ("P1", "C1"): "plan_only_no_authoritative_dose_grid"
    }

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    namespace["RESULTS_DIR"] = results_dir
    writer = namespace["_write_campaign_attrition"]
    assert callable(writer)
    writer([("P1", "C1", course)], incomplete, noncomputed)
    attrition = pd.read_csv(results_dir / "campaign_attrition.csv")
    assert attrition.loc[0, "status"] == "not_computed"
    assert attrition.loc[0, "reasons"] == "plan_only_no_authoritative_dose_grid"


_MR_RADIOMICS_OUTPUTS = (
    "MR/radiomics_mr.xlsx",
    "MR/radiomics_mr.parquet",
    "MR/radiomics_mr_checkpoint.parquet",
)
_LATER_OUTPUTS = (
    *_MR_RADIOMICS_OUTPUTS,
    "MR/.radiomics_mr.xlsx.synthetic.tmp.xlsx",
    "MR/.radiomics_mr.parquet.synthetic.tmp.parquet",
    "MR/.radiomics_mr_checkpoint.parquet.123.tmp",
    "MR/.radiomics_mr_checkpoint.parquet.synthetic",
    "MR/.radiomics-progress/.lock-synthetic.jsonl",
    "MR/.radiomics_mr-progress/synthetic/commit.json",
    "MR/series/NIFTI/image.nii.gz",
    "MR/series/NIFTI/image.nii.metadata.json",
    "MR/series/NIFTI/.tmp_series/image.json",
    "MR/series/Segmentation_TotalSegmentator/total_mr--liver.nii.gz",
    "MR/series/Segmentation_TotalSegmentator/total_mr--multilabel.nii.gz",
    "MR/series/Segmentation_TotalSegmentator/total_mr--segmentations.json",
    "MR/series/Segmentation_TotalSegmentator/image--total_mr.dcm",
    "MR/series/Segmentation_TotalSegmentator/image--total_mr.geometry.json",
    "MR/series/Segmentation_TotalSegmentator/.image--total_mr.dcm.123.tmp.dcm",
    "MR/series/Segmentation_TotalSegmentator/total_mr--ts_version.json",
    "MR/series/Segmentation_TotalSegmentator/manifest.json",
    "MR/series/Segmentation_TotalSegmentator/.model-progress/synthetic/commit.json",
    "MR/series/Segmentation_TotalSegmentator/.model-progress/orphans/synthetic/total_mr--old.nii.gz",
    "NIFTI/ct_cropped.nii.gz",
    "NIFTI/.prepare-123-crop.nii.gz",
    "metadata/radiomics_mr_roi_ledger.json",
    "metadata/radiomics_mr_denominators.json",
    "metadata/radiomics_mr_patient_ledger.json",
    "metadata/radiomics_roi_ledger.json",
    "metadata/radiomics_denominators.json",
    "metadata/radiomics_patient_ledger.json",
    "metadata/segmentation_status.json",
)


def _write_synthetic_outputs(course, paths):
    for relative_path in paths:
        path = course / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic downstream output")


@pytest.fixture
def organized_mr_course(tmp_path):
    output = tmp_path / "output"
    course = output / "P1" / "C1"
    ct_dir = write_synthetic_planning_ct(course)
    write_minimal_course_contract(course)
    mr_image = course / "MR/series/DICOM/image.dcm"
    mr_image.parent.mkdir(parents=True)
    dataset = pydicom.dcmread(ct_dir / "ct_000.dcm")
    dataset.Modality = "MR"
    dataset.SOPClassUID = dataset.file_meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    dataset.SeriesInstanceUID = pydicom.uid.generate_uid()
    dataset.save_as(mr_image, enforce_file_format=True)
    source = tmp_path / "source.dcm"
    source.write_bytes(b"synthetic source")
    settings, environment = {"fixture": "organized-mr"}, runtime_environment()
    item = ArtifactItem(
        output / "_COURSES/.organize-progress/items", "P1/C1",
        settings, inventory([source]), base=course,
        code=code_files(*_ORGANIZE_PROGRESS_CODE), environment=environment,
    )
    item.source_paths = [str(source)]
    item.settings = settings
    item.environment = environment
    committed = item.commit_artifacts(_organized_artifacts(course))
    assert "MR/series/DICOM/image.dcm" in committed["artifacts"]
    _publish_course_progress_marker(course, item)
    dependency = materialize_stage_dependency(tmp_path / "dependencies", "organize", {"fixture": True})
    write_stage_completion_sentinel(
        course, course / ".organized", stage="organize", status="ok",
        configuration_dependency=dependency,
    )
    write_organize_ledger(output, [
        {"patient": "P1", "course": "C1", "path": str(course), "status": STATUS_VALIDATED},
    ])
    return course, item, committed


@pytest.mark.parametrize("check", ["progress", "aggregate", "manifest"])
@pytest.mark.parametrize("paths", [
    pytest.param((name,), id=Path(name).name) for name in _MR_RADIOMICS_OUTPUTS
] + [pytest.param(_LATER_OUTPUTS, id="all-later-outputs")])
def test_organize_accepts_later_stage_outputs(organized_mr_course, paths, check):
    course, _, committed = organized_mr_course
    _write_synthetic_outputs(course, paths)

    if check == "progress":
        assert validate_organized_course_progress(course) == committed
    elif check == "aggregate":
        read_sentinel = _aggregate_functions()["_read_sentinel"]
        error = read_sentinel(course / ".organized", "P1", "C1", {"ok"})
        assert error is None, error
    else:
        result = _validate_organize(course.parent.parent, quarantine_invalid=True, require_completions=True)
        assert result["invalid_courses"] == []
        assert result["ledger"]["technical_quarantine_count"] == 0
        assert [entry["path"] for entry in result["validated_courses"]] == [str(course)]
        assert (course / ".organized").is_file()


def test_organize_omits_preexisting_later_stage_outputs(organized_mr_course):
    course, _, committed = organized_mr_course
    _write_synthetic_outputs(course, _LATER_OUTPUTS)
    assert {path.relative_to(course).as_posix() for path in _organized_artifacts(course)} == set(committed["artifacts"])


@pytest.mark.parametrize("directory", ["MR/series/DICOM", "DICOM/CT"])
@pytest.mark.parametrize("change", ["add", "remove", "replace"])
def test_organize_rejects_changed_owned_artifacts(organized_mr_course, directory, change):
    course, item, _ = organized_mr_course
    existing = next((course / directory).glob("*.dcm"))
    if change == "add":
        existing.with_name("new.dcm").write_bytes(b"new synthetic object")
    elif change == "remove":
        existing.unlink()
    else:
        existing.write_bytes(b"changed synthetic object")
    with pytest.raises(ValueError, match="Organized course item is missing or stale"):
        validate_organized_course_progress(course)
    invalidated = item.cache.root.with_name(item.key + "-invalid")
    assert invalidated.exists() == (change != "add")


@pytest.mark.parametrize("path", ["MR/series/radiomics_mr.xlsx", "MR/radiomics_mr_extra.parquet"])
def test_organize_checks_paths_resembling_mr_radiomics_outputs(organized_mr_course, path):
    course, _, _ = organized_mr_course
    _write_synthetic_outputs(course, [path])
    with pytest.raises(ValueError, match="Organized course item is missing or stale"):
        validate_organized_course_progress(course)
