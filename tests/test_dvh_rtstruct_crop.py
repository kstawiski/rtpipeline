"""Compare plane-wise RTSTRUCT crop flags with the full-mask reference."""

from __future__ import annotations

from functools import wraps
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid
import pytest
from rt_utils import RTStruct, RTStructBuilder, image_helper

from rtpipeline import dvh, dvh_rtstruct_crop as crop, rtstruct_geometry
from rtpipeline.rtstruct_geometry import ROIIdentityError, rtstruct_roi_mask
from rtpipeline.utils import mask_is_cropped
from robustness_prep_fixture import write_ct
from test_dvh_nifti_memory import make_course


def _series(adapter):
    theta = np.radians(13)
    xdir = np.array([np.cos(theta), np.sin(theta), 0.])
    ydir = np.array([-np.sin(theta), np.cos(theta), 0.])
    series = []
    for k in range(5):
        image = Dataset()
        image.SOPInstanceUID = f"2.25.3201.{k + 1}"
        image.Rows = 19 if adapter else 23
        image.Columns = 23
        image.PixelSpacing = [1.4 if adapter else .9, .9]
        image.ImageOrientationPatient = [*xdir, *ydir]
        image.ImagePositionPatient = [-12., 9., 1. + k * 2.4]
        series.append(image)
    return series


def _contour(image, xy):
    xdir, ydir = np.asarray(image.ImageOrientationPatient, dtype=float).reshape(2, 3)
    sy, sx = image.PixelSpacing
    origin = np.asarray(image.ImagePositionPatient, dtype=float)
    polygon = np.asarray([origin + x * sx * xdir + y * sy * ydir for x, y in xy])
    reference = Dataset()
    reference.ReferencedSOPInstanceUID = image.SOPInstanceUID
    item = Dataset()
    item.ContourGeometricType = "CLOSED_PLANAR"
    item.NumberOfContourPoints = len(xy)
    item.ContourData = np.round(polygon.ravel(), 6).tolist()
    item.ContourImageSequence = [reference]
    return item


def _builder(series, contours):
    ds = Dataset()
    frame = Dataset()
    frame.FrameOfReferenceUID = "2.25.3201.9"
    ds.ReferencedFrameOfReferenceSequence = [frame]
    roi = Dataset()
    roi.ROIName, roi.ROINumber = "Test ROI", 17
    ds.StructureSetROISequence = [roi]
    contour_group = Dataset()
    contour_group.ReferencedROINumber = 17
    contour_group.ContourSequence = contours
    ds.ROIContourSequence = [contour_group]
    return RTStruct(series, ds)


def _box(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def _guard_plane_workspaces(monkeypatch):
    def no_volume(*args, **kwargs):
        pytest.fail("the cropped flag allocated a full series mask")

    def only_one_slice(slices, *args, **kwargs):
        if len(slices) != 1 and kwargs.get("retain", True):
            no_volume()
        return adapter_fill(slices, *args, **kwargs)

    adapter_fill = rtstruct_geometry.rtstruct_contours_to_mask
    monkeypatch.setattr(image_helper, "create_empty_series_mask", no_volume)
    monkeypatch.setattr(crop, "rtstruct_contours_to_mask", only_one_slice)
    monkeypatch.setattr(rtstruct_geometry, "rtstruct_contours_to_mask", only_one_slice)


@pytest.mark.parametrize("rows", [24, 22], ids=["rt-utils", "geometry-adapter"])
def test_dvh_stage_checks_rtstruct_borders_without_full_series(tmp_path, monkeypatch, rows):
    shape = (7, rows, 24)
    course, _, _, _ = make_course(
        tmp_path, shape, spacing=(1., 1., 2.), dose_shape=shape, dose_spacing=(1., 1., 2.),
        manual_x=(0., 14.),
    )

    @wraps(RTStructBuilder.create_from)
    def no_full_builder(*args, **kwargs):
        pytest.fail("the DVH stage used the full-series RTSTRUCT builder")

    monkeypatch.setattr(RTStructBuilder, "create_from", staticmethod(no_full_builder))
    assert crop.supports_geometry_only_builder()
    _guard_plane_workspaces(monkeypatch)
    workbook = dvh.dvh_for_course(course, parallel_workers=1)
    assert workbook is not None
    frame = pd.read_parquet(workbook.with_suffix(".parquet"))
    manual = frame[frame["Segmentation_Source"] == "Manual"]
    assert manual["ROI_OriginalName"].tolist() == ["skip"]
    assert manual["structure_cropped"].tolist() == [True]


@pytest.mark.parametrize("adapter", [False, True], ids=["rt-utils", "geometry-adapter"])
@pytest.mark.parametrize("position", [
    "x-start", "x-end", "y-start", "y-end", "z-start", "z-end",
    "clipped-away", "unreferenced", "interior-with-hole", "empty",
])
def test_rtstruct_crop_matches_full_volume_and_uses_slice_workspaces(adapter, position, monkeypatch):
    series = _series(adapter)
    image = series[2]
    central = _box(5, 5, 10, 11)
    cases = {
        "x-start": [_contour(image, _box(.49, 5, 7, 11))],
        "x-end": [_contour(image, _box(19, 5, 28, 11))],
        "y-start": [_contour(image, _box(5, -2, 12, 11))],
        "y-end": [_contour(image, _box(5, 15, 12, 26))],
        "z-start": [_contour(series[0], central)],
        "z-end": [_contour(series[-1], central)],
        "clipped-away": [_contour(image, _box(-10, -10, -4, -4))],
        "unreferenced": [_contour(image, _box(-5, 4, 8, 9))],
        "interior-with-hole": [_contour(image, central), _contour(image, _box(7, 7, 8, 8)),
                               _contour(series[1], central)],
        "empty": [],
    }
    cases["unreferenced"][0].ContourImageSequence[0].ReferencedSOPInstanceUID = "2.25.3201.8"
    builder = _builder(series, cases[position])
    name = " test roi "
    expected = mask_is_cropped(rtstruct_roi_mask(builder, name, roi_number=17))
    assert expected == (position in {"x-start", "x-end", "y-start", "y-end", "z-start", "z-end"})

    _guard_plane_workspaces(monkeypatch)
    assert crop.roi_is_cropped(builder, name, 17) == expected


@pytest.mark.parametrize("name,number", [
    ("Test ROI", "17"), ("Test ROI", None), (None, "17"),
])
def test_rtstruct_crop_normalizes_roi_identity_like_full_mask(name, number):
    series = _series(False)
    builder = _builder(series, [_contour(series[0], _box(2, 2, 6, 6))])
    assert mask_is_cropped(rtstruct_roi_mask(builder, name, roi_number=number))
    assert crop.roi_is_cropped(builder, name, number)


@pytest.mark.parametrize("name,number", [("Other ROI", 17), ("Test ROI", "18")])
def test_rtstruct_crop_raises_the_full_mask_identity_error(name, number):
    builder = _builder(_series(False), [])
    with pytest.raises(ROIIdentityError) as expected:
        rtstruct_roi_mask(builder, name, roi_number=number)
    with pytest.raises(ROIIdentityError) as actual:
        crop.roi_is_cropped(builder, name, number)
    assert str(actual.value) == str(expected.value)


def test_rtstruct_crop_does_not_hide_a_late_rasterizer_failure():
    series = _series(False)
    malformed = _contour(series[-1], _box(1, 1, 3, 3))
    malformed.ContourData.append(0.)
    builder = _builder(series, [_contour(series[0], _box(2, 2, 6, 6)), malformed])
    with pytest.raises(ValueError, match="reshape"):
        rtstruct_roi_mask(builder, "Test ROI", roi_number=17)
    with pytest.raises(ValueError, match="reshape"):
        crop.roi_is_cropped(builder, "Test ROI", 17)


def test_rtstruct_crop_custom_number_reader_retains_mask_semantics():
    builder = _builder(_series(False), [])
    mask = np.ones((23, 23, 5), dtype=bool)
    replacement = SimpleNamespace(ds=builder.ds, get_roi_mask_by_number=lambda number: mask)
    assert crop.roi_is_cropped(replacement, "Test ROI", 17) is True


def test_override_of_rt_utils_mask_reader_keeps_legacy_builder(monkeypatch):
    assert crop.supports_geometry_only_builder()
    monkeypatch.setattr(RTStruct, "get_roi_mask_by_name", lambda self, name: None)
    assert not crop.supports_geometry_only_builder()


def test_crop_series_keeps_rt_utils_selection_and_sort_without_retaining_pixels(tmp_path):
    write_ct(tmp_path, rows=19, columns=23, slices=5, spacing=(.9, 1.4, 2.4))
    invalid = pydicom.dcmread(tmp_path / "ct_0001.dcm")
    invalid.SOPInstanceUID = invalid.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    invalid.PixelData = b"\x00\x00"
    invalid.save_as(tmp_path / "corrupt.dcm", enforce_file_format=True)

    expected = image_helper.load_sorted_image_series(str(tmp_path))
    actual = crop.load_crop_series(tmp_path)
    assert len(actual) == len(expected) == 5
    for reference, observed in zip(expected, actual):
        assert "PixelData" in reference
        assert "PixelData" not in observed
        assert all(reference[tag] == observed[tag] for tag in crop._GEOMETRY_TAGS)
