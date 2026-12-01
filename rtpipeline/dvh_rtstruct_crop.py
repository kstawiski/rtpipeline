"""RTSTRUCT cropped-flag measurement with at most one rasterized plane."""

from __future__ import annotations

import os

import numpy as np
import pydicom
from pydicom.datadict import tag_for_keyword
from pydicom.dataset import Dataset

from .rtstruct_geometry import (
    _slice_geometries,
    rtstruct_contours_to_mask,
    rtstruct_roi_entries,
    rtstruct_roi_mask,
    rtstruct_roi_number,
    rtutils_requires_geometry_adapter,
)
from .utils import mask_is_cropped


_GEOMETRY_TAGS = tuple(tag_for_keyword(name) for name in (
    "SOPInstanceUID", "Rows", "Columns", "PixelSpacing",
    "ImageOrientationPatient", "ImagePositionPatient",
))


def _pixel_bearing_slice_geometry(path):
    try:
        image = pydicom.dcmread(path)
        # Keep rt-utils' inclusion test, even for a corrupt pixel payload or a
        # decoder that cannot handle an instance. Release the decoded pixels
        # and the original payload before reading the next file.
        if hasattr(image, "pixel_array"):
            return Dataset({tag: image.get_item(tag) for tag in _GEOMETRY_TAGS if tag in image})
    except Exception:
        pass
    return None


def load_crop_series(dicom_series_path):
    """Select and sort exactly the slices used by rt-utils 1.2.7."""
    from rt_utils import image_helper

    slices = []
    for root, _, files in os.walk(dicom_series_path):
        for file in files:
            geometry = _pixel_bearing_slice_geometry(os.path.join(root, file))
            if geometry is not None:
                slices.append(geometry)
    if not slices:
        raise ValueError("No DICOM Images found in input path")
    slices.sort(key=image_helper.get_slice_position)
    return slices


def create_crop_builder(series, rtstruct_path):
    from rt_utils import RTStruct, RTStructBuilder

    dataset = pydicom.dcmread(rtstruct_path)
    RTStructBuilder.validate_rtstruct(dataset)
    RTStructBuilder.validate_rtstruct_series_references(dataset, series)
    return RTStruct(series, dataset)


def _plane_touches_boundary(plane, boundary_slice):
    if boundary_slice:
        return bool(plane.any())
    return bool(plane.size and (plane[0].any() or plane[-1].any()
                                or plane[:, 0].any() or plane[:, -1].any()))


def _is_native_mask_reader(method):
    return (getattr(method, "__module__", None), getattr(method, "__qualname__", None)) == (
        "rt_utils.rtstruct", "RTStruct.get_roi_mask_by_name",
    )


def supports_geometry_only_builder():
    from rt_utils import RTStruct, RTStructBuilder

    return (
        getattr(RTStructBuilder.create_from, "__module__", None) == "rt_utils.rtstruct_builder"
        and _is_native_mask_reader(getattr(RTStruct, "get_roi_mask_by_name", None))
        and getattr(RTStruct, "get_roi_mask_by_number", None) is None
    )


def roi_is_cropped(builder, name, number):
    """Apply the full-mask border predicate to the same rasterized planes."""
    from rt_utils import ds_helper, image_helper

    method = getattr(getattr(builder, "get_roi_mask_by_name", None), "__func__", None)
    if (not _is_native_mask_reader(method)
            or getattr(builder, "get_roi_mask_by_number", None) is not None
            or not hasattr(getattr(builder, "ds", None), "StructureSetROISequence")):
        return mask_is_cropped(rtstruct_roi_mask(builder, name, roi_number=number))

    entries = dict(rtstruct_roi_entries(builder))
    number = rtstruct_roi_number(builder, name) if number is None else int(number)
    if (number is None or number not in entries
            or (name is not None and entries[number].strip().casefold() != str(name).strip().casefold())):
        # Let the full-mask API report its identity errors and handle legacy
        # declarations whose number is absent.
        return mask_is_cropped(rtstruct_roi_mask(builder, name, roi_number=number))
    contours = ds_helper.get_contour_sequence_by_roi_number(builder.ds, number)
    series = builder.series_data
    adapter = rtutils_requires_geometry_adapter(series)
    if adapter:
        # The full-volume adapter validates every slice, even empty ones.
        _slice_geometries(series)
    else:
        shape = (int(series[0].Columns), int(series[0].Rows))
        transform = image_helper.get_patient_to_pixel_transformation_matrix(series)

    cropped = False
    last = len(series) - 1
    for k, image in enumerate(series):
        data = image_helper.get_slice_contour_data(image, contours)
        if not data:
            continue
        if adapter:
            plane = rtstruct_contours_to_mask((image,), contours)[:, :, 0]
        else:
            plane = image_helper.get_slice_mask_from_slice_contour_data(image, data, transform)
            # Mirror assigning the slice into the old mask's first two dimensions.
            plane = np.broadcast_to(plane, shape)
        # A later malformed contour can invalidate the entire rasterization.
        # Complete the fills even if an earlier plane reached the boundary.
        cropped |= _plane_touches_boundary(plane, k == 0 or k == last)
        del plane
    return cropped
