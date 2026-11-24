"""ROI number 0 is a valid DICOM ROI number and keeps the DICOM identities of its structure set."""
from __future__ import annotations

import numpy as np
import pydicom

from robustness_prep_fixture import write_ct, write_rtstruct
from rtpipeline.radiomics_ct_contract import rtstruct_roi_identities, stable_rtstruct_roi_identity


def _box(y0, y1, x0, x1):
    mask = np.zeros((24, 24, 6), dtype=bool)
    mask[y0:y1, x0:x1, 1:4] = True
    return mask


def _structure_set(tmp_path, numbers):
    ct = tmp_path / "DICOM/CT"
    write_ct(ct, rows=24, columns=24, slices=6, spacing=(1, 1, 1))
    path = tmp_path / "RS.dcm"
    write_rtstruct(ct, path, [("PTV", _box(4, 10, 4, 10)), ("Organ", _box(14, 20, 14, 20))])
    dataset = pydicom.dcmread(path)
    for roi, contour, observation, number in zip(
            dataset.StructureSetROISequence, dataset.ROIContourSequence,
            dataset.RTROIObservationsSequence, numbers):
        roi.ROINumber = number
        contour.ReferencedROINumber = number
        observation.ReferencedROINumber = number
    dataset.save_as(path)
    return path, str(dataset.SOPInstanceUID)


def test_roi_number_zero_keeps_dicom_identity_for_every_roi(tmp_path):
    path, sop_uid = _structure_set(tmp_path, [0, 1])
    assert rtstruct_roi_identities(path) == {"PTV": (sop_uid, "0"), "Organ": (sop_uid, "1")}
    assert stable_rtstruct_roi_identity(path, "PTV") == (sop_uid, "0")
    assert stable_rtstruct_roi_identity(path, "Organ") == (sop_uid, "1")


def test_nonzero_numbers_are_unchanged(tmp_path):
    path, sop_uid = _structure_set(tmp_path, [3, 7])
    assert rtstruct_roi_identities(path) == {"PTV": (sop_uid, "3"), "Organ": (sop_uid, "7")}


def test_absent_roi_number_is_still_blank_and_falls_back(tmp_path):
    path, sop_uid = _structure_set(tmp_path, [1, 2])
    dataset = pydicom.dcmread(path)
    del dataset.StructureSetROISequence[0].ROINumber
    dataset.save_as(path)
    mask_identity, roi_identity = stable_rtstruct_roi_identity(path, "Organ")
    assert mask_identity.startswith("sha256:") and roi_identity.startswith("roi-name-sha256:")
