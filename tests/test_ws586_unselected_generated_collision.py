"""WS586: an unselected name collision in RS_custom.dcm and target robustness.

Synthetic courses only. ``RS_custom.dcm`` copies the clinician's ``Bowel_Bag``
from ``RS.dcm`` and adds a derived ``bowel_bag``; the two declarations share one
export identity (``RTSTRUCT_AMBIGUOUS_ROI_NAME``). Robustness runs with
``target_selection: targets`` and the campaign's target patterns, so neither
bowel declaration is selected. The targets PTV (Manual) and GTV (Custom) are
unambiguous.

Before this change (release candidate 2f6f06b) the stage refused the whole course
for that collision: the check in ``radiomics._rtstruct_masks`` raised before the
generated-source selection policy of ``radiomics_robustness`` applied. These tests
require the narrower refusal: the unselected generated declaration is refused by
number with its provenance, the unambiguous targets are measured value for value
as without the collision, and every collision that touches a selected structure,
the clinician's or a model structure set, or an exact duplicate name still refuses
the course.
"""
import hashlib
import json

import pandas as pd
import pydicom
import pytest

from rtpipeline import radiomics as rm, radiomics_robustness as rr, robustness_completion as rc
from robustness_prep_fixture import append_roi, cylinder, write_rtstruct
from test_robustness_producer_equivalence import _custom_metadata, _layout, _produce, one_itk_thread  # noqa: F401

SHAPE = (31, 31, 13)
TARGET = cylinder(SHAPE, (15, 15, 6), (7, 6, 3))          # the mask _layout gives PTV and GTV
BOWEL = cylinder(SHAPE, (7, 7, 6), (3, 3, 2))             # clinician's bowel bag, not a target
DERIVED_BOWEL = cylinder(SHAPE, (8, 7, 6), (3, 3, 2))     # pipeline-derived bowel bag, not a target
MEASURED = ["segmentation_source", "roi_original_name", "perturbation_id", "extraction_arm", "feature_name", "value"]
# Measured values of the no-collision reference course under 2f6f06b (972 rows).
REFERENCE_SHA256 = "d4ddf1e5c87ffffad7e1be53e9fdf0b0fb876c28d3b6bcfe5118a4be0f4f3a4c"
OUTPUT = "radiomics_robustness_ct.parquet"


class ReleaseRefusesUnselectedCollision(Exception):
    """The whole-course refusal of 2f6f06b for an unselected RS_custom collision has returned."""


def _config():
    cfg = rr.RobustnessConfig(enabled=True, target_selection="targets")
    cfg.perturbation.apply_to_structures = ["GTV*", "CTV*", "PTV*", "BLADDER"]
    return cfg


def _publish(catalog, contract, source, name):
    catalog[(source, name)] = rr.RobustnessRoiIdentity.from_mapping({
        "patient_id": "P1", "course_id": "C1", "series_uid": contract.planning_ct["series_instance_uid"],
        "segmentation_source": source, "roi_original_name": name,
        "mask_identity": f"mask-{source}-{name}", "stable_roi_identifier": f"roi-{source}-{name}",
    })


def _course(tmp_path, monkeypatch, *, manual_extra=(), custom_extra=(), edit_custom=None):
    """`_layout("custom")` with a clinician bowel bag copied into RS_custom.dcm."""
    course, config, contract, catalog = _layout(tmp_path, monkeypatch, "custom")
    ct = course / "CT"
    manual = [("PTV", TARGET), ("Bowel_Bag", BOWEL), *manual_extra]
    write_rtstruct(ct, course / "RS.dcm", manual)
    write_rtstruct(ct, course / "RS_custom.dcm", [*manual, ("GTV", TARGET), *custom_extra])
    if edit_custom is not None:
        ds = pydicom.dcmread(course / "RS_custom.dcm")
        edit_custom(ds)
        ds.save_as(course / "RS_custom.dcm")
    for name, _ in manual:
        _publish(catalog, contract, "Manual", name)
    for name, _ in custom_extra:
        _publish(catalog, contract, "Custom", name)
    _custom_metadata(course, None, contract, monkeypatch)
    return course, config


def _measured(frame):
    return frame[MEASURED].sort_values(MEASURED[:-1]).reset_index(drop=True)


def _digest(frame):
    return hashlib.sha256(_measured(frame).to_json(orient="split", double_precision=15).encode()).hexdigest()


def _numbers(path, predicate):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    return sorted(str(roi.ROINumber) for roi in ds.StructureSetROISequence if predicate(roi.ROIName)), str(ds.SOPInstanceUID)


def _ambiguity_errors(course):
    failed = json.loads(rr.robustness_source_dispositions_path(course).read_text())
    assert failed["measurement_outcome"] != "measured" and failed.get("measured_output") is None
    return [row for row in failed.get("source_errors", [])
            if row.get("structural_code") == "RTSTRUCT_AMBIGUOUS_ROI_NAME"]


def _collision_course(tmp_path, monkeypatch):
    return _course(tmp_path, monkeypatch, custom_extra=[("bowel_bag", DERIVED_BOWEL)])


def _release_refusal_guard(course, exc):
    if str(exc) == f"RTSTRUCT_AMBIGUOUS_ROI_NAME: ['Bowel_Bag'] in {course / 'RS_custom.dcm'}":
        raise ReleaseRefusesUnselectedCollision(str(exc)) from exc


def test_no_collision_reference_measures_targets(tmp_path, monkeypatch):
    """No-collision invariance: the reference course measures the same values under any repair."""
    course, config = _course(tmp_path, monkeypatch)
    frame, sidecar, _, _ = _produce(rr, rc, course, config, rob_config=_config())
    assert sidecar["measurement_outcome"] == "measured"
    measured = set(zip(frame.segmentation_source, frame.roi_original_name))
    assert measured == {("Manual", "PTV"), ("Custom", "GTV"), ("AutoRTS_total", "BLADDER")}
    assert sidecar["tolerated_source_failure_count"] == 0
    assert len(frame) == 972 and _digest(frame) == REFERENCE_SHA256


def test_unselected_generated_collision_keeps_targets_measured(tmp_path, monkeypatch):
    """Positive control, no-collision invariance and explicit refusal provenance."""
    ref_course, ref_config = _course(tmp_path / "reference", monkeypatch)
    reference, *_ = _produce(rr, rc, ref_course, ref_config, rob_config=_config())
    course, config = _collision_course(tmp_path / "collision", monkeypatch)
    try:
        result = _produce(rr, rc, course, config, rob_config=_config())
    except rm.RadiomicsCourseExtractionError as exc:
        _release_refusal_guard(course, exc)
        raise
    frame, sidecar, _, _ = result
    assert sidecar["measurement_outcome"] == "measured"
    # The unambiguous targets are measured, value for value as without the collision.
    pd.testing.assert_frame_equal(_measured(reference), _measured(frame), check_exact=True)
    assert _digest(frame) == REFERENCE_SHA256
    # The derived declaration is refused by number, with its source and both colliding declarations.
    rs_custom = course / "RS_custom.dcm"
    (copied,), sop_uid = _numbers(rs_custom, lambda name: name == "Bowel_Bag")
    (derived,), _ = _numbers(rs_custom, lambda name: name == "bowel_bag")
    refusals = [row for row in sidecar["tolerated_source_failures"]
                if row.get("structural_code") == "RTSTRUCT_AMBIGUOUS_ROI_NAME"]
    assert [(r["segmentation_source"], r["roi_name"], r["roi_number"]) for r in refusals] == [("Custom", "bowel_bag", derived)]
    refusal = refusals[0]
    assert refusal["status"] == "failed" and refusal["failure_kind"] == "ambiguous_roi_identity"
    assert refusal["refusal_scope"] == "declaration"
    assert refusal["colliding_declarations"] == [{"roi_number": copied, "roi_name": "Bowel_Bag"},
                                                 {"roi_number": derived, "roi_name": "bowel_bag"}]
    assert refusal["source_path"] == str(rs_custom) and refusal["rtstruct_sop_instance_uid"] == sop_uid
    assert sidecar["tolerated_source_failure_count"] == len(sidecar["tolerated_source_failures"]) == 1
    # The consumer admits the measured course from its receipt.
    rr.admit_robustness_cohort_course(course, patient_id="P1", course_id="C1", rob_config=_config())


def test_failure_after_a_declaration_refusal_is_not_an_identity_refusal(tmp_path, monkeypatch):
    """A technical failure after the declarations are refused keeps its own cause, also at campaign closure."""
    course, config = _collision_course(tmp_path, monkeypatch)
    real = rm._rtstruct_masks

    def failing_after_read(series, rs_path, *args, **kwargs):
        masks = real(series, rs_path, *args, **kwargs)
        if str(rs_path).endswith("RS_custom.dcm"):
            raise rm.RadiomicsCourseExtractionError("synthetic technical failure after the read [ROI_EXTRACTION_FAILED]")
        return masks

    monkeypatch.setattr(rm, "_rtstruct_masks", failing_after_read)
    with pytest.raises(rm.RadiomicsCourseExtractionError) as raised:
        try:
            _produce(rr, rc, course, config, rob_config=_config())
        except rm.RadiomicsCourseExtractionError as exc:
            _release_refusal_guard(course, exc)
            raise
    assert "synthetic technical failure" in str(raised.value)
    sidecar = rr.robustness_source_dispositions_path(course)
    assert not sidecar.exists() or not json.loads(sidecar.read_text()).get("identity_refusal")
    closed = json.loads(rr.write_robustness_failure_dispositions(
        course, rob_config=_config(), output_name=OUTPUT, failure_detail=str(raised.value)).read_text())
    assert not closed.get("identity_refusal")
    assert not [r for r in closed["source_errors"] if r.get("structural_code") == "RTSTRUCT_AMBIGUOUS_ROI_NAME"]
    # Text naming the collision in that file, or no text, keeps the release rule.
    named = json.loads(rr.write_robustness_failure_dispositions(
        course, rob_config=_config(), output_name=OUTPUT,
        failure_detail=f"RTSTRUCT_AMBIGUOUS_ROI_NAME: ['Bowel_Bag'] in {course / 'RS_custom.dcm'}").read_text())
    unknown = json.loads(rr.write_robustness_failure_dispositions(
        course, rob_config=_config(), output_name=OUTPUT).read_text())
    assert named.get("identity_refusal") is True and unknown.get("identity_refusal") is True


def test_ambiguous_selected_target_in_generated_source_refuses_course(tmp_path, monkeypatch):
    """Negative control: a selected target with two declarations is never resolved by guessing."""
    course, config = _course(tmp_path, monkeypatch, custom_extra=[("gtv", DERIVED_BOWEL)])
    with pytest.raises(rm.RadiomicsCourseExtractionError, match="RTSTRUCT_AMBIGUOUS_ROI_NAME") as raised:
        _produce(rr, rc, course, config, rob_config=_config())
    rs_custom = course / "RS_custom.dcm"
    assert f"in {rs_custom}" in str(raised.value)
    assert not (course / OUTPUT).exists()
    errors = _ambiguity_errors(course)
    expected, _ = _numbers(rs_custom, lambda name: name.strip().lower() == "gtv")
    assert sorted(e["roi_number"] for e in errors) == expected and len(expected) == 2
    assert {e["source_path"] for e in errors} == {str(rs_custom)}
    # Campaign closure records the refusal as the cause.
    closed = json.loads(rr.write_robustness_failure_dispositions(
        course, rob_config=_config(), output_name=OUTPUT).read_text())
    assert closed.get("identity_refusal") is True


def test_selected_target_with_contourless_spaced_twin_refuses_course(tmp_path, monkeypatch):
    """Negative control: a contourless ' GTV' beside the selected GTV cannot hide it."""
    course, config = _course(tmp_path, monkeypatch, edit_custom=lambda ds: append_roi(ds, " GTV", None))
    with pytest.raises(rm.RadiomicsCourseExtractionError, match="RTSTRUCT_AMBIGUOUS_ROI_NAME") as raised:
        _produce(rr, rc, course, config, rob_config=_config())
    assert f"in {course / 'RS_custom.dcm'}" in str(raised.value)
    assert not (course / OUTPUT).exists()


def test_type_selected_target_with_spaced_twin_refuses_course(tmp_path, monkeypatch):
    """Negative control: a target selected only by RTROIInterpretedType keeps a spelling variant fail-closed."""
    def type_as_ptv(ds):
        number = next(roi.ROINumber for roi in ds.StructureSetROISequence if roi.ROIName == " Boost")
        for observation in ds.RTROIObservationsSequence:
            if observation.ReferencedROINumber == number:
                observation.RTROIInterpretedType = "PTV"

    course, config = _course(tmp_path, monkeypatch, custom_extra=[(" Boost", TARGET), ("Boost", DERIVED_BOWEL)],
                             edit_custom=type_as_ptv)
    with pytest.raises(rm.RadiomicsCourseExtractionError, match="RTSTRUCT_AMBIGUOUS_ROI_NAME") as raised:
        _produce(rr, rc, course, config, rob_config=_config())
    assert f"in {course / 'RS_custom.dcm'}" in str(raised.value)
    assert not (course / OUTPUT).exists()


def test_unselected_collision_in_model_rtstruct_refuses_course(tmp_path, monkeypatch):
    """Negative control: the narrowing is for RS_custom.dcm only; a model RTSTRUCT keeps the release rule."""
    course, config, contract, catalog = _layout(tmp_path, monkeypatch, "model")
    model = course / "Segmentation_CustomModels/M/rtstruct.dcm"
    write_rtstruct(course / "CT", model, [("GTV", TARGET), ("Bowel_Bag", BOWEL), ("bowel_bag", DERIVED_BOWEL)])
    with pytest.raises(rm.RadiomicsCourseExtractionError, match="RTSTRUCT_AMBIGUOUS_ROI_NAME") as raised:
        _produce(rr, rc, course, config, rob_config=_config())
    assert f"in {model}" in str(raised.value)
    assert not (course / OUTPUT).exists()


def test_ambiguous_name_in_authoritative_rtstruct_refuses_course(tmp_path, monkeypatch):
    """Negative control: a collision in the clinician's structure set refuses the course, selected or not."""
    course, config = _course(tmp_path, monkeypatch, manual_extra=[("bowel_bag", DERIVED_BOWEL)])
    with pytest.raises(rm.RadiomicsCourseExtractionError, match="RTSTRUCT_AMBIGUOUS_ROI_NAME") as raised:
        _produce(rr, rc, course, config, rob_config=_config())
    assert f"in {course / 'RS.dcm'}" in str(raised.value)
    assert not (course / OUTPUT).exists()
    errors = _ambiguity_errors(course)
    assert {e["roi_name"] for e in errors} == {"Bowel_Bag", "bowel_bag"}
    assert {e["source_path"] for e in errors} == {str(course / "RS.dcm")}


def test_unselected_exact_duplicate_in_generated_source_refuses_course(tmp_path, monkeypatch):
    """Negative control: declarations sharing one exact name cannot each carry their own refusal."""
    course, config = _course(tmp_path, monkeypatch, custom_extra=[("bowel_bag", DERIVED_BOWEL), ("bowel_bag", BOWEL)])
    with pytest.raises(rm.RadiomicsCourseExtractionError, match="RTSTRUCT_AMBIGUOUS_ROI_NAME"):
        _produce(rr, rc, course, config, rob_config=_config())
    assert not (course / OUTPUT).exists()
    rs_custom = course / "RS_custom.dcm"
    expected, _ = _numbers(rs_custom, lambda name: name.lower() == "bowel_bag")
    errors = _ambiguity_errors(course)
    assert len(expected) == 3 and sorted(e["roi_number"] for e in errors) == expected
    assert {e["source_path"] for e in errors} == {str(rs_custom)}
