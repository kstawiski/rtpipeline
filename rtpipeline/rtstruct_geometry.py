"""Resolve complete ROI geometry without clipping or conflating CT series."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

NONVOLUMETRIC_CODES = frozenset({'ROI_NONVOLUMETRIC_POINT', 'ROI_NONVOLUMETRIC_OPEN_NONPLANAR', 'ROI_NONVOLUMETRIC_OPEN_PLANAR', 'ROI_NONVOLUMETRIC_MIXED'})
PLANE_TOLERANCE_MM = 1e-3  # Numerical coordinate precision, not slice snapping.
# Exporters may round patient coordinates to a 0.01 mm DS storage step.
# Half-step rounding in three axes displaces a point by at most sqrt(3)*0.005
# mm. One full step bounds that displacement. The fitted-plane residual
# must independently satisfy the same cap; a fit is not a CT-plane binding.
# DICOM DS does not mandate this precision. This is not slice snapping.
COORDINATE_QUANTIZATION_TOLERANCE_MM = 0.01


def contour_geometry(contour, *, allow_quantization: bool = False) -> tuple[str, bool]:
    kind = str(getattr(contour, 'ContourGeometricType', '') or '')
    try:
        points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
        count = len(points)
        if not np.isfinite(points).all():
            return kind, False
        declared = getattr(contour, 'NumberOfContourPoints', count)
        if int(declared) != count:
            return kind, False
        if kind == 'POINT':
            return kind, count == 1
        if kind in {'OPEN_NONPLANAR', 'OPEN_PLANAR'}:
            valid = count >= 2 and len(np.unique(points, axis=0)) >= 2
        elif kind in {'CLOSED_PLANAR', 'CLOSEDPLANAR_XOR'}:
            valid = count >= 3 and len(np.unique(points, axis=0)) >= 3
            if valid and np.linalg.matrix_rank(points - points[0], tol=PLANE_TOLERANCE_MM) < 2:
                valid = False
        elif not kind:
            # Legacy inventory compatibility only. Geometry resolution below
            # never admits untyped contours to a volumetric builder.
            return kind, count >= 2
        else:
            return kind, False
        if valid and count >= 3 and kind in {'OPEN_PLANAR', 'CLOSED_PLANAR', 'CLOSEDPLANAR_XOR'}:
            _, _, vt = np.linalg.svd(points - points[0], full_matrices=False)
            residual = float(np.max(np.abs((points - points[0]) @ vt[-1])))
            valid = residual <= PLANE_TOLERANCE_MM
            if not valid and allow_quantization and kind in {'CLOSED_PLANAR', 'CLOSEDPLANAR_XOR'}:
                # Quantization candidacy only: scope resolution must also bind
                # and project to one authoritative CT plane before rasterizing.
                valid = residual <= COORDINATE_QUANTIZATION_TOLERANCE_MM
        return kind, bool(valid)
    except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
        return kind, False


def contour_encloses_area(contour) -> bool:
    """Whether this item can bound any area at all.

    Fewer than three distinct points bounds nothing, whatever the declared
    geometric type. Converting a segmentation mask to contours emits such items
    for a stray boundary voxel, and a rasteriser draws nothing from them.
    """
    try:
        data = getattr(contour, 'ContourData', None)
        if data is None:
            return False
        points = np.asarray(data, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            return False
        return len(np.unique(points, axis=0)) >= 3
    except (ValueError, TypeError, AttributeError):
        return False


def roi_geometry_code(contours, *, allow_quantization: bool = False) -> str | None:
    contours = list(contours)
    items = [contour_geometry(c, allow_quantization=allow_quantization) for c in contours]
    if not items:
        return 'ROI_DECLARED_EMPTY_CONTOUR_SEQUENCE'
    if not all(valid for _, valid in items):
        if not any(v for _, v in items):
            return 'ROI_CONTOUR_UNPARSEABLE'
        # An invalid item that bounds no area carries no geometry to lose: it is
        # a mask-to-contour conversion artifact, and the rasteriser ignores it.
        # Judging the ROI unparseable because of one would discard a structure
        # the rest of whose slices describe it completely. Only an invalid item
        # that *does* bound area means real geometry could not be read.
        if all(v or not contour_encloses_area(c) for (_, v), c in zip(items, contours)):
            items = [item for item in items if item[1]]
        else:
            return 'ROI_CONTOUR_PARTIALLY_UNPARSEABLE'
    kinds = {kind for kind, _ in items}
    nonvolume = {'POINT', 'OPEN_NONPLANAR', 'OPEN_PLANAR'}
    if kinds <= nonvolume:
        return 'ROI_NONVOLUMETRIC_' + (next(iter(kinds)) if len(kinds) == 1 else 'MIXED')
    if kinds & nonvolume:
        return 'ROI_CONTOUR_MIXED_GEOMETRY'
    return None


def _contour_rasterizable(contour) -> bool:
    """Whether a contour item may enter the rasterizer copy.

    Mirrors the scope validator's skip rule exactly: a valid item is kept,
    and an invalid item is kept only when it bounds area (in which case the
    containing ROI cannot be scope-accepted anyway, so keeping it can only
    fail loudly, never silently). An invalid area-less item is withheld: it
    contributes zero voxels in rasterizers that tolerate it and aborts
    rasterizers that do not.
    """
    kind, valid = contour_geometry(contour)
    if kind and valid:
        return True
    try:
        return bool(contour_encloses_area(contour))
    except Exception:
        return False


@dataclass
class ScopeResult:
    roi_number: int
    roi_name: str
    code: str | None
    source_series_uids: tuple[str, ...]
    contours: list
    detail: str = ''
    contour_quantization_projection_mm: float = 0.0

    @property
    def projection_metadata(self) -> dict:
        if not self.contour_quantization_projection_mm:
            return {}
        return {
            'contour_quantization_projection_mm': self.contour_quantization_projection_mm,
            'geometry_basis': 'quantized_plane_projection',
        }


def plane_offset_mm(points, image) -> float:
    """Largest distance (mm) of ``points`` from the plane of ``image``.

    Infinite when the image orientation cosines do not define a unit normal.
    """
    orientation = np.asarray(image.ImageOrientationPatient, dtype=float)
    normal = np.cross(orientation[:3], orientation[3:])
    if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6):
        return float('inf')
    delta = points - np.asarray(image.ImagePositionPatient, dtype=float)
    return float(np.max(np.abs(delta @ normal)))


def _on_image(points, image, frame_uid):
    if frame_uid and str(getattr(image, 'FrameOfReferenceUID', '')) != frame_uid:
        return False
    try:
        if plane_offset_mm(points, image) > PLANE_TOLERANCE_MM:
            return False
        orientation = np.asarray(image.ImageOrientationPatient, dtype=float)
        row, column = orientation[:3], orientation[3:]
        delta = points - np.asarray(image.ImagePositionPatient, dtype=float)
        spacing = np.asarray(image.PixelSpacing, dtype=float)
        x, y = delta @ row / spacing[1], delta @ column / spacing[0]
        return bool(np.all(x >= -0.5) and np.all(x <= int(image.Columns)-0.5) and np.all(y >= -0.5) and np.all(y <= int(image.Rows)-0.5))
    except (ValueError, TypeError, AttributeError):
        return False


def contours_on_referenced_planes(dataset, ct_images, roi_numbers=None) -> tuple[bool, str]:
    """Whether every contour lies on the plane of the CT image it references.

    Uses the scoped reader's plane arithmetic and ``PLANE_TOLERANCE_MM``. Items
    the reader skips (invalid and bounding no area) are skipped here too. A
    contour without an image reference must lie on some CT plane. When
    ``roi_numbers`` is given, only those ROIs are checked. Returns
    ``(ok, detail)``; ``detail`` is empty when ``ok``.
    """
    images = list(ct_images)
    by_uid = {str(image.SOPInstanceUID): image for image in images}
    names = {int(roi.ROINumber): str(getattr(roi, 'ROIName', ''))
             for roi in getattr(dataset, 'StructureSetROISequence', []) or []}
    checked = 0
    failed = 0
    worst = 0.0
    first = ''
    for item in getattr(dataset, 'ROIContourSequence', []) or []:
        number = int(item.ReferencedROINumber)
        if roi_numbers is not None and number not in roi_numbers:
            continue
        for index, contour in enumerate(getattr(item, 'ContourSequence', []) or []):
            kind, valid = contour_geometry(contour)
            if (not kind or not valid) and not contour_encloses_area(contour):
                continue
            checked += 1
            reason = ''
            try:
                points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
                refs = list(getattr(contour, 'ContourImageSequence', []) or [])
                if refs:
                    targets = [by_uid.get(str(getattr(ref, 'ReferencedSOPInstanceUID', ''))) for ref in refs]
                    if any(image is None for image in targets):
                        reason = 'references an image outside the CT series'
                    else:
                        offset = max(plane_offset_mm(points, image) for image in targets)
                else:
                    offset = min((plane_offset_mm(points, image) for image in images), default=float('inf'))
            except (ValueError, TypeError, AttributeError) as exc:
                reason = f'has unreadable geometry ({exc})'
            if not reason and offset > PLANE_TOLERANCE_MM:
                reason = f'lies {offset:.3f} mm off its CT plane'
                worst = max(worst, offset)
            if reason:
                failed += 1
                if not first:
                    first = f"ROI {names.get(number, number)!r} contour {index} {reason}"
    if not failed:
        return True, ''
    detail = f'{failed} of {checked} contours are not on the CT plane they reference'
    if worst:
        detail += f' (max offset {worst:.3f} mm, tolerance {PLANE_TOLERANCE_MM} mm)'
    return False, f'{detail}; first: {first}'


# A series is sampled with one 3-D resample only when that resample provably
# returns the bytes of the per-slice resample. Each slice position may differ
# from the regular grid by at most REGULAR_GRID_TOLERANCE_MM, and every sample
# must then lie further than that deviation plus _ROUNDING_MARGIN_VOXELS from
# the half-integer input index at which nearest-neighbour rounding or the
# buffer bound changes its result. Floating-point differences between the two
# evaluation orders are orders of magnitude below that margin.
REGULAR_GRID_TOLERANCE_MM = 1e-4
_ROUNDING_MARGIN_VOXELS = 1e-6
# A term of the input index that changes by less than this over the whole
# series enters the margin instead of the enumerated sample positions.
_MINOR_TERM_LIMIT_VOXELS = 1e-2
# Pixel types whose nearest-neighbour value SimpleITK passes through a double
# unchanged, so selecting the voxel directly gives the same bytes.
_GATHER_PIXEL_TYPES = ("sitkUInt8", "sitkInt8", "sitkUInt16", "sitkInt16", "sitkUInt32", "sitkInt32")


def _slice_geometries(slices) -> list[tuple]:
    """Per-slice reference geometry exactly as the per-slice sampler builds it."""
    geometries = []
    expected_shape: tuple[int, int] | None = None
    for dataset in slices:
        try:
            rows = int(dataset.Rows)
            columns = int(dataset.Columns)
            spacing = [float(value) for value in dataset.PixelSpacing]
            orientation = np.asarray(
                [float(value) for value in dataset.ImageOrientationPatient],
                dtype=float,
            ).reshape(2, 3)
            origin = tuple(float(value) for value in dataset.ImagePositionPatient)
        except Exception as exc:
            raise ValueError(
                "RTSTRUCT source slice lacks rows, columns, pixel spacing, "
                "orientation, or image position"
            ) from exc
        shape = (rows, columns)
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError("RTSTRUCT source series has inconsistent slice dimensions")

        normal = np.cross(orientation[0], orientation[1])
        norm = float(np.linalg.norm(normal))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("RTSTRUCT source slice has invalid orientation cosines")
        normal /= norm
        direction = np.column_stack((orientation[0], orientation[1], normal))
        geometries.append((rows, columns, spacing, orientation, origin, normal, direction))
    return geometries


def _image_array_per_slice(image, geometries) -> np.ndarray:
    """One nearest-neighbour resample per DICOM slice (the reference path)."""
    import SimpleITK as sitk

    sampled: list[np.ndarray] = []
    identity = sitk.Transform(3, sitk.sitkIdentity)
    for rows, columns, spacing, _orientation, origin, _normal, direction in geometries:
        reference = sitk.Image(columns, rows, 1, image.GetPixelID())
        reference.SetOrigin(origin)
        reference.SetSpacing((spacing[1], spacing[0], 1.0))
        reference.SetDirection(tuple(float(value) for value in direction.ravel()))
        plane = sitk.Resample(
            image,
            reference,
            identity,
            sitk.sitkNearestNeighbor,
            0,
            image.GetPixelID(),
        )
        # SimpleITK returns (z, rows, columns).
        sampled.append(sitk.GetArrayFromImage(plane)[0])
    return np.stack(sampled, axis=2)


def _half_integer_distance(values: np.ndarray) -> float:
    """Smallest distance of ``values`` from a half-integer."""
    return float(np.min(np.abs(values - np.floor(values) - 0.5)))


def _regular_sampling(image, geometries):
    """How to sample a regular series in one step with the per-slice bytes, or None.

    Requires a scalar image, at least two slices, and identical rows,
    columns, pixel spacing and orientation values on
    every slice, and each slice position within REGULAR_GRID_TOLERANCE_MM of
    ``first + k * step * normal``. Then the samples of both paths differ only
    by that deviation and floating-point rounding. Every sample of the image's
    continuous index must lie far enough from a half-integer (where
    nearest-neighbour rounding and the inside-buffer test change) that both
    paths select the same voxel or the same default value. Anything not
    proven returns None and the per-slice path is used.

    Returns ``(reference, gather)``: the 3-D reference for one resample, and,
    when each image axis follows exactly one output axis, the proven voxel
    index of every output position per image axis as ``(output_axis,
    indices)`` (output axes: 0 row, 1 column, 2 slice), otherwise None.
    """
    import SimpleITK as sitk

    count = len(geometries)
    if count < 2 or image.GetNumberOfComponentsPerPixel() != 1:
        return None
    rows, columns, spacing, orientation, _origin, normal, _direction = geometries[0]
    for other in geometries[1:]:
        if other[2] != spacing or not np.array_equal(other[3], orientation):
            return None
    origins = np.asarray([geometry[4] for geometry in geometries], dtype=float)
    step = float((origins[-1] - origins[0]) @ normal) / (count - 1)
    if not np.isfinite(step) or abs(step) <= 100 * REGULAR_GRID_TOLERANCE_MM:
        return None
    regular = origins[0] + np.arange(count)[:, None] * (step * normal)[None, :]
    if float(np.max(np.abs(regular - origins))) > REGULAR_GRID_TOLERANCE_MM:
        return None

    # Continuous index of the image at the per-slice samples:
    # base[k] + along_row * column_index + along_column * row_index.
    try:
        image_matrix = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3) * np.asarray(
            image.GetSpacing(), dtype=float
        )[None, :]
        to_index = np.linalg.inv(image_matrix)
    except (ValueError, np.linalg.LinAlgError):
        return None
    image_origin = np.asarray(image.GetOrigin(), dtype=float)
    base = (origins - image_origin) @ to_index.T
    deviation = np.max(np.abs((regular - origins) @ to_index.T), axis=0)
    along_row = to_index @ (orientation[0] * spacing[1])
    along_column = to_index @ (orientation[1] * spacing[0])
    if not (np.isfinite(base).all() and np.isfinite(along_row).all() and np.isfinite(along_column).all()):
        return None
    gather = []
    for axis in range(3):
        terms = [(along_row[axis], columns, 1), (along_column[axis], rows, 0)]
        margin = deviation[axis] + _ROUNDING_MARGIN_VOXELS
        major = []
        for coefficient, length, output_axis in terms:
            span = abs(coefficient) * (length - 1)
            if span <= _MINOR_TERM_LIMIT_VOXELS:
                margin += span
            else:
                major.append((coefficient, length, output_axis))
        if len(major) > 1:
            # In-plane rotation between the image and the series; not enumerated.
            return None
        values = base[:, axis][:, None]
        output_axis = 2
        if major:
            coefficient, length, output_axis = major[0]
            values = values + coefficient * np.arange(length)[None, :]
        if _half_integer_distance(values) <= margin:
            return None
        # Every sample is off a rounding tie, so this is the voxel both paths use.
        indices = np.floor(values + 0.5).astype(np.int64)
        if major and np.all(indices == indices[0]):
            gather.append((output_axis, indices[0]))
        elif not major:
            gather.append((2, indices[:, 0]))
        else:
            gather.append(None)
    if any(item is None for item in gather) or sorted(item[0] for item in gather) != [0, 1, 2]:
        gather = None

    direction = np.column_stack((orientation[0], orientation[1], normal * np.sign(step)))
    reference = sitk.Image(columns, rows, count, image.GetPixelID())
    reference.SetOrigin(geometries[0][4])
    reference.SetSpacing((spacing[1], spacing[0], abs(step)))
    reference.SetDirection(tuple(float(value) for value in direction.ravel()))
    return reference, gather


def _gather_voxels(image, gather) -> np.ndarray:
    """Select the proven voxel of every output position; 0 outside the image."""
    import SimpleITK as sitk

    array = sitk.GetArrayViewFromImage(image)  # (z, y, x): image axis a is array axis 2 - a
    selected = array
    outside = []
    for axis, (_output_axis, indices) in enumerate(gather):
        dim = 2 - axis
        size = array.shape[dim]
        inside = (indices >= 0) & (indices < size)
        key = [slice(None)] * 3
        steps = np.diff(indices)
        if inside.all() and np.all(steps == 1):
            key[dim] = slice(int(indices[0]), int(indices[-1]) + 1)
            selected = selected[tuple(key)]
        elif inside.all() and np.all(steps == -1) and len(indices) > 1:
            stop = int(indices[-1]) - 1
            key[dim] = slice(int(indices[0]), None if stop < 0 else stop, -1)
            selected = selected[tuple(key)]
        else:
            selected = selected.take(np.clip(indices, 0, size - 1), axis=dim)
            if not inside.all():
                outside.append((dim, ~inside))
    order = [2 - next(a for a, item in enumerate(gather) if item[0] == output) for output in range(3)]
    result = np.ascontiguousarray(selected.transpose(order))
    for dim, mask in outside:
        key = [slice(None)] * 3
        key[order.index(dim)] = mask
        result[tuple(key)] = 0
    return result


def image_array_for_rtstruct(image, series_data) -> np.ndarray:
    """Sample an image on the exact, potentially non-uniform DICOM planes.

    Returns one plane per source DICOM object in the in-plane layout rt-utils
    ``add_roi`` contours: axis 0 is the row index (along the column direction)
    and axis 1 the column index (along the row direction), as
    ``np.moveaxis(sitk.GetArrayFromImage(image), 0, -1)`` gives on a regular
    grid. SimpleITK regularizes mixed slice spacing onto a uniform z grid, so
    moving axes from that image puts slice ``i`` at the wrong position.

    A regular series is sampled in one step when ``_regular_sampling`` proves
    it returns the same bytes as one resample per slice: by selecting the
    proven voxels directly for integer masks whose axes follow the series
    axes, otherwise by one 3-D resample. Any other series is sampled slice by
    slice.
    """
    import SimpleITK as sitk

    slices = list(series_data)
    if not slices:
        raise ValueError("RTSTRUCT source series contains no DICOM slices")
    geometries = _slice_geometries(slices)
    plan = _regular_sampling(image, geometries)
    if plan is None:
        return _image_array_per_slice(image, geometries)
    reference, gather = plan
    if gather is not None and image.GetPixelID() in {getattr(sitk, name) for name in _GATHER_PIXEL_TYPES}:
        return _gather_voxels(image, gather)
    volume = sitk.Resample(
        image,
        reference,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        image.GetPixelID(),
    )
    # SimpleITK returns (slices, rows, columns).
    return np.ascontiguousarray(np.moveaxis(sitk.GetArrayFromImage(volume), 0, -1))


def anchor_contours_to_referenced_planes(ds, series_data, roi_numbers=None) -> int:
    """Move rt-utils contours from its uniform slice grid onto their referenced planes.

    rt-utils converts mask slice ``i`` with one affine built from the first
    slice and a uniform step ``(z_last - z_first) / (N - 1)``. On a series with
    mixed slice spacing, slice ``i`` then lands off the plane of the image it
    references. The mask was sampled on each slice's own pixel grid, so the
    correct position of a contour is that slice's origin plus the same in-plane
    offset. Only contours off their referenced plane are changed; on a uniform
    series nothing moves. When ``roi_numbers`` is given, only those ROIs are
    touched. Raises ``ValueError`` when orientation or pixel spacing changes
    between slices. Returns the number of contours moved.
    """
    from rt_utils import image_helper

    slices = list(series_data)
    if not slices:
        return 0
    index_by_uid = {str(s.SOPInstanceUID): i for i, s in enumerate(slices)}
    matrix = np.asarray(
        image_helper.get_pixel_to_patient_transformation_matrix(slices), dtype=float
    )
    first_orientation = np.asarray(slices[0].ImageOrientationPatient, dtype=float)
    first_spacing = np.asarray(slices[0].PixelSpacing, dtype=float)
    moved = 0
    for item in getattr(ds, "ROIContourSequence", []) or []:
        if roi_numbers is not None and int(item.ReferencedROINumber) not in roi_numbers:
            continue
        for contour in getattr(item, "ContourSequence", []) or []:
            refs = list(getattr(contour, "ContourImageSequence", []) or [])
            if len(refs) != 1:
                continue
            index = index_by_uid.get(str(getattr(refs[0], "ReferencedSOPInstanceUID", "")))
            if index is None:
                continue
            points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
            image = slices[index]
            if plane_offset_mm(points, image) <= PLANE_TOLERANCE_MM:
                continue
            if not (
                np.allclose(np.asarray(image.ImageOrientationPatient, dtype=float), first_orientation, atol=1e-6)
                and np.allclose(np.asarray(image.PixelSpacing, dtype=float), first_spacing, atol=1e-6)
            ):
                raise ValueError(
                    "RTSTRUCT source series changes orientation or pixel spacing between slices"
                )
            placed_origin = matrix[:3, 3] + matrix[:3, 2] * index
            shift = np.asarray(image.ImagePositionPatient, dtype=float) - placed_origin
            contour.ContourData = (points + shift).ravel().tolist()
            moved += 1
    return moved


def place_added_rois_on_planes(ds, series_data, roi_numbers=None) -> int:
    """Place fresh rt-utils ROIs using DICOM pixel spacing and actual planes.

    ``roi_numbers`` names the ROIs this writer added; contours copied unchanged
    from a source RTSTRUCT are left alone. ``None`` means every ROI. Apply once
    to newly added contours. Raises
    ``ValueError`` when anchoring is impossible or a contour stays off its
    referenced plane, so the caller never publishes an off-plane RTSTRUCT.
    Returns the number of contours moved.
    """
    numbers = None if roi_numbers is None else {int(number) for number in roi_numbers}
    slices = list(series_data)
    moved = 0
    if any(not np.isclose(*s.PixelSpacing, rtol=0, atol=1e-8) for s in slices):
        # Only freshly added ROIs enter this function. Undo rt-utils' writer
        # affine, which interchanges row/column spacing, then place each vertex
        # on the referenced DICOM pixel grid. Never change copied source ROIs.
        from rt_utils import image_helper

        raw = np.asarray(image_helper.get_pixel_to_patient_transformation_matrix(slices), dtype=float)
        inverse = np.linalg.inv(raw)
        geometry = dict(zip((str(s.SOPInstanceUID) for s in slices), _slice_geometries(slices)))
        for item in getattr(ds, 'ROIContourSequence', []):
            if numbers is not None and int(item.ReferencedROINumber) not in numbers:
                continue
            for contour in getattr(item, 'ContourSequence', []):
                refs = list(getattr(contour, 'ContourImageSequence', []))
                if len(refs) != 1 or str(refs[0].ReferencedSOPInstanceUID) not in geometry:
                    raise ValueError('Added contour requires one source DICOM plane')
                _, _, spacing, orientation, origin, _, _ = geometry[str(refs[0].ReferencedSOPInstanceUID)]
                points = np.asarray(contour.ContourData).reshape(-1, 3)
                indices = np.column_stack((points, np.ones(len(points)))) @ inverse.T
                placed = (np.asarray(origin) + indices[:, :1] * orientation[0] * spacing[1]
                          + indices[:, 1:2] * orientation[1] * spacing[0])
                contour.ContourData = placed.ravel().tolist()
                moved += 1
    moved += anchor_contours_to_referenced_planes(ds, slices, numbers)
    on_planes, detail = contours_on_referenced_planes(ds, slices, numbers)
    if not on_planes:
        raise ValueError(f"contours are off the planning CT planes: {detail}")
    return moved


def rtutils_requires_geometry_adapter(series_data) -> bool:
    """rt-utils 1.2.7 swaps rectangular dimensions and unequal pixel spacing."""
    return any(all(hasattr(s, attr) for attr in ('Rows', 'Columns', 'PixelSpacing',
                                               'ImageOrientationPatient', 'ImagePositionPatient'))
               and (int(s.Rows) != int(s.Columns)
                    or not np.isclose(*s.PixelSpacing, rtol=0, atol=1e-8)) for s in series_data)


def dicom_has_unequal_pixel_spacing(directory: Path) -> bool:
    """Whether generated RTSTRUCTs need the corrected in-plane writer."""
    for path in Path(directory).rglob('*'):
        if not path.is_file():
            continue
        try:
            image = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=['PixelSpacing'])
        except pydicom.errors.InvalidDicomError:
            continue
        if hasattr(image, 'PixelSpacing') and not np.isclose(*image.PixelSpacing, rtol=0, atol=1e-8):
            return True
    return False


def dicom_requires_geometry_adapter(directory: Path) -> bool:
    """Inspect every image header for rectangular arrays or unequal spacing."""
    for path in Path(directory).rglob('*'):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except (pydicom.errors.InvalidDicomError, OSError):
            continue
        if rtutils_requires_geometry_adapter([ds]):
            return True
    return False


def rtstruct_contours_to_mask(series_data, contours, *, retain=True):
    """Rasterize referenced contours on actual DICOM rows/columns/slices.

    Retain rt-utils/OpenCV polygon filling, but supply each plane's physical
    inverse and correct row/column dimensions. No installed code is patched.
    """
    from rt_utils import image_helper
    import cv2

    slices = list(series_data)
    geometries = _slice_geometries(slices)
    rows, columns = geometries[0][:2]
    mask = np.zeros((rows, columns, len(slices)), dtype=bool) if retain else None
    any_foreground = False
    for k, (image, geo) in enumerate(zip(slices, geometries)):
        nr, nc, spacing, orientation, origin, _, _ = geo
        polygons = []
        for data in image_helper.get_slice_contour_data(image, contours):
            if len(data) < 9 or len(data) % 3:
                continue
            relative = np.asarray(data).reshape(-1, 3) - origin
            xy = np.column_stack((relative @ orientation[0] / spacing[1],
                                  relative @ orientation[1] / spacing[0]))
            polygons.append(np.rint(xy).astype(np.int32))
        plane = np.zeros((nr, nc), dtype=np.uint8)
        if polygons:
            cv2.fillPoly(plane, polygons, 1)
        any_foreground = any_foreground or bool(plane.any())
        if retain:
            mask[:, :, k] = plane
    return mask if retain else any_foreground


class ROIIdentityError(ValueError):
    """A name or number does not identify exactly one source ROI."""


def rtstruct_roi_entries(builder):
    """Return declared (number, stored name) pairs, rejecting reused numbers."""
    sequence = getattr(getattr(builder, 'ds', builder), 'StructureSetROISequence', None)
    if sequence is None:
        raise ROIIdentityError('RTSTRUCT_ROI_IDENTITY_UNAVAILABLE')
    entries, seen = [], set()
    for roi in sequence:
        try:
            number = int(roi.ROINumber)
        except (AttributeError, TypeError, ValueError):
            number = None
        if number is not None and number in seen:
            raise ROIIdentityError(f'RTSTRUCT_DUPLICATE_ROI_NUMBER: {number}')
        if number is not None:
            seen.add(number)
        entries.append((number, str(getattr(roi, 'ROIName', ''))))
    return entries


def ambiguous_roi_names(dataset):
    """Return declarations sharing an original-export name or filename stem."""
    from .original_segmentation import roi_name_collision_groups

    entries = [(getattr(roi, 'ROINumber', None), str(getattr(roi, 'ROIName', '')))
               for roi in getattr(dataset, 'StructureSetROISequence', []) or []]
    _, groups = roi_name_collision_groups(entries)
    connected = []
    for group in groups:
        merged = set(group)
        for overlapping in [existing for existing in connected if existing & merged]:
            merged.update(overlapping)
            connected.remove(overlapping)
        connected.append(merged)
    return {entries[min(group)][1].strip(): [entries[i] for i in sorted(group)] for group in connected}


def rtstruct_roi_number(builder, name):
    """Resolve a name only with a unique declaration under the inventory policy."""
    entries = rtstruct_roi_entries(builder)
    normalized = str(name).strip().casefold()
    matches = [(number, stored) for number, stored in entries if stored.strip().casefold() == normalized]
    if not matches:
        error = getattr(type(builder), 'ROIException', ROIIdentityError)
        raise error(f"ROI of name `{name}` does not exist in RTStruct")
    collisions = ambiguous_roi_names(getattr(builder, 'ds', builder))
    ambiguous = next((group for group in collisions.values()
                      if any(stored.strip().casefold() == normalized for _, stored in group)), None)
    if ambiguous:
        raise ROIIdentityError(f'RTSTRUCT_AMBIGUOUS_ROI_NAME: {name!r}; ROI numbers {[n for n, _ in ambiguous]}')
    return matches[0][0]


def rtstruct_roi_mask(builder, name=None, *, roi_number=None):
    """Rasterize the requested ROI number using the unchanged rt-utils fill.

    The name-only compatibility API accepts a single exact declaration. A
    supplied number is authoritative; a supplied name must agree with it.
    """
    # Compatible external readers without a DICOM dataset can only expose a
    # name API. Production RTSTRUCT readers always carry the source dataset.
    if not hasattr(getattr(builder, 'ds', None), 'StructureSetROISequence'):
        if roi_number is not None:
            raise ROIIdentityError('RTSTRUCT_ROI_IDENTITY_UNAVAILABLE')
        return builder.get_roi_mask_by_name(name)
    declarations = rtstruct_roi_entries(builder)
    entries = dict(declarations)
    number = rtstruct_roi_number(builder, name) if roi_number is None else int(roi_number)
    if number is None:
        stored = next(stored for n, stored in declarations
                      if n is None and stored.strip().casefold() == str(name).strip().casefold())
        return builder.get_roi_mask_by_name(stored)
    if number not in entries:
        raise ROIIdentityError(f'RTSTRUCT_ROI_NUMBER_NOT_FOUND: {number}')
    if name is not None and entries[number].strip().casefold() != str(name).strip().casefold():
        raise ROIIdentityError(f'ROI_NAME_NUMBER_MISMATCH: {name!r}, ROI {number}')
    by_number = getattr(builder, 'get_roi_mask_by_number', None)
    if by_number is not None:
        return by_number(number)
    slices = getattr(builder, 'series_data', None)
    method = getattr(getattr(builder, 'get_roi_mask_by_name', None), '__func__', None)
    raw_reader = (getattr(method, '__module__', None), getattr(method, '__qualname__', None)) == (
        'rt_utils.rtstruct', 'RTStruct.get_roi_mask_by_name')
    if raw_reader:
        from rt_utils import ds_helper, image_helper
        contours = ds_helper.get_contour_sequence_by_roi_number(builder.ds, number)
        if slices and rtutils_requires_geometry_adapter(slices):
            return rtstruct_contours_to_mask(slices, contours)
        return image_helper.create_series_mask_from_contour_sequence(slices, contours)
    # A compatible/replaced name reader is safe only after uniqueness is
    # established, including when the caller supplied a number.
    stored = entries[number]
    rtstruct_roi_number(builder, stored)
    return builder.get_roi_mask_by_name(stored)


def _resolve_roi_scopes_strict(dataset, ct_images) -> dict[int, ScopeResult]:
    """Bind every volumetric contour. One unresolved contour holds the entire ROI.

    No reference is pruned here, no contour is removed, and coordinates are never
    changed. CT instances from different series remain separate candidates.
    """
    images = list(ct_images)
    by_uid = {}
    for image in images:
        uid = str(image.SOPInstanceUID)
        if uid in by_uid:
            raise ValueError('CT_DUPLICATE_SOP_INSTANCE_UID')
        by_uid[uid] = image
    # Use the first vertex only to shortlist planes, then validate ALL vertices
    # and in-plane bounds. This is exact filtering, never a geometric fallback.
    plane_candidates = []
    for image in images:
        try:
            orientation = np.asarray(image.ImageOrientationPatient, dtype=float)
            normal = np.cross(orientation[:3], orientation[3:])
            plane_candidates.append((image, np.asarray(image.ImagePositionPatient, dtype=float), normal))
        except (AttributeError, ValueError, TypeError):
            continue
    by_number = {}
    for item in getattr(dataset, 'ROIContourSequence', []) or []:
        by_number.setdefault(int(item.ReferencedROINumber), []).extend(list(getattr(item, 'ContourSequence', []) or []))
    results = {}
    for roi in getattr(dataset, 'StructureSetROISequence', []) or []:
        number = int(roi.ROINumber)
        contours = by_number.get(number, [])
        result = ScopeResult(number, str(roi.ROIName), roi_geometry_code(contours, allow_quantization=False), (), copy.deepcopy(contours))
        results[number] = result
        if result.code:
            continue
        scopes = set()
        failures = []
        frame_uid = str(getattr(roi, 'ReferencedFrameOfReferenceUID', '') or '')
        for index, contour in enumerate(result.contours):
            kind, valid = contour_geometry(contour, allow_quantization=False)
            if not kind or not valid:
                if not contour_encloses_area(contour):
                    # The same rule roi_geometry_code applies. An invalid item
                    # bounding no area is a mask-to-contour artifact: it carries
                    # no geometry, so it can neither define nor contradict a
                    # source scope. Counting it a failure made the whole ROI
                    # ROI_UNRESOLVED_SOURCE_SCOPE -- moving the defect one step
                    # downstream rather than dropping the artifact.
                    continue
                failures.append(f'contour {index} has invalid or unspecified geometric type')
                continue
            points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
            refs = list(getattr(contour, 'ContourImageSequence', []) or [])
            if refs:
                candidates = [by_uid.get(str(getattr(ref, 'ReferencedSOPInstanceUID', ''))) for ref in refs]
                if any(image is None or not _on_image(points, image, frame_uid) for image in candidates):
                    failures.append(f'contour {index} image reference is unavailable or geometry disagrees')
                    continue
                # Multiple distinct image references cannot silently choose a series.
                candidates = list({str(image.SOPInstanceUID): image for image in candidates}.values())
            else:
                candidates = [image for image, origin, normal in plane_candidates
                              if abs(float((points[0] - origin) @ normal)) <= PLANE_TOLERANCE_MM
                              and _on_image(points, image, frame_uid)]
            if len(candidates) != 1:
                failures.append(f'contour {index} has {len(candidates)} authoritative geometric matches')
                continue
            image = candidates[0]
            scopes.add(str(image.SeriesInstanceUID))
            if not refs:
                ref = Dataset()
                ref.ReferencedSOPClassUID = image.SOPClassUID
                ref.ReferencedSOPInstanceUID = image.SOPInstanceUID
                contour.ContourImageSequence = Sequence([ref])
        result.source_series_uids = tuple(sorted(scopes))
        if failures:
            result.code = 'ROI_UNRESOLVED_SOURCE_SCOPE'
            result.detail = '; '.join(failures)
        elif len(scopes) != 1:
            result.code = 'ROI_MULTISERIES_SOURCE_SCOPE'
            result.detail = 'Complete contours span distinct source series; no combined mask is defined'
    return results


def _quantized_contour_copy(contour, images, by_uid, frame_uid):
    """Return a bounded, unambiguous CT-plane projection, or refuse it."""
    kind, valid = contour_geometry(contour, allow_quantization=True)
    if kind not in {'CLOSED_PLANAR', 'CLOSEDPLANAR_XOR'} or not valid:
        return None
    points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
    refs = list(getattr(contour, 'ContourImageSequence', []) or [])
    if refs:
        targets = [by_uid.get(str(getattr(ref, 'ReferencedSOPInstanceUID', ''))) for ref in refs]
        if any(image is None for image in targets):
            return None
        targets = list({str(image.SOPInstanceUID): image for image in targets}.values())
        if len(targets) != 1:
            return None
    else:
        targets = images
    matches = []
    for image in targets:
        if str(getattr(image, 'SOPClassUID', '')) != '1.2.840.10008.5.1.4.1.1.2':
            continue
        try:
            offset = plane_offset_mm(points, image)
            if not np.isfinite(offset) or offset > COORDINATE_QUANTIZATION_TOLERANCE_MM:
                continue
            orientation = np.asarray(image.ImageOrientationPatient, dtype=float)
            normal = np.cross(orientation[:3], orientation[3:])
            normal /= np.linalg.norm(normal)
            distances = (points - np.asarray(image.ImagePositionPatient, dtype=float)) @ normal
            distance = float(np.max(np.abs(distances)))
            if distance > COORDINATE_QUANTIZATION_TOLERANCE_MM:
                continue
            projected = points - distances[:, None] * normal
            if not _on_image(projected, image, frame_uid):
                continue
            prepared = copy.deepcopy(contour)
            prepared.ContourData = projected.ravel().tolist()
            if not contour_geometry(prepared, allow_quantization=False)[1]:
                continue
            if not refs:
                ref = Dataset()
                ref.ReferencedSOPClassUID = image.SOPClassUID
                ref.ReferencedSOPInstanceUID = image.SOPInstanceUID
                prepared.ContourImageSequence = Sequence([ref])
            matches.append((prepared, distance))
        except (ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
            continue
    return matches[0] if len(matches) == 1 else None


def resolve_roi_scopes(dataset, ct_images) -> dict[int, ScopeResult]:
    """Use the original strict path first; project only failed closed contours.

    A failed retry returns the original code/detail. Source DICOM coordinates
    are never modified. The bounded projection exists only in rasterizer copies.
    """
    images = list(ct_images)
    results = _resolve_roi_scopes_strict(dataset, images)
    by_uid = {str(image.SOPInstanceUID): image for image in images}
    for roi in getattr(dataset, 'StructureSetROISequence', []) or []:
        number = int(roi.ROINumber)
        original = results[number]
        if original.code not in {'ROI_CONTOUR_UNPARSEABLE', 'ROI_CONTOUR_PARTIALLY_UNPARSEABLE',
                                 'ROI_UNRESOLVED_SOURCE_SCOPE'}:
            continue
        frame_uid = str(getattr(roi, 'ReferencedFrameOfReferenceUID', '') or '')
        contours = []
        maximum = 0.0
        for contour in original.contours:
            kind, valid = contour_geometry(contour, allow_quantization=False)
            if not contour_encloses_area(contour):
                contours.append(contour)
                continue
            points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3) if valid else None
            refs = list(getattr(contour, 'ContourImageSequence', []) or [])
            targets = ([by_uid.get(str(getattr(ref, 'ReferencedSOPInstanceUID', ''))) for ref in refs]
                       if refs else images)
            strict_matches = ([image for image in targets if image is not None and _on_image(points, image, frame_uid)]
                              if valid else [])
            if valid and strict_matches and (not refs or len(strict_matches) == len(targets)):
                contours.append(contour)
                continue
            projected = _quantized_contour_copy(contour, images, by_uid, frame_uid)
            if projected is None:
                break
            prepared, distance = projected
            contours.append(prepared)
            maximum = max(maximum, distance)
        else:
            if not maximum:
                continue
            retry = Dataset()
            retry.StructureSetROISequence = Sequence([roi])
            item = Dataset()
            item.ReferencedROINumber = number
            item.ContourSequence = Sequence(contours)
            retry.ROIContourSequence = Sequence([item])
            result = _resolve_roi_scopes_strict(retry, images)[number]
            if result.code is None:
                result.contour_quantization_projection_mm = maximum
                results[number] = result
    return results


class ROIContourDisposition(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f'{result.code}: {result.detail}')


class ScopedRTStruct:
    def __init__(self, dataset, series_data):
        from rt_utils import RTStruct
        self.ds = dataset  # Preserve the entire source, including unresolved ROIs.
        self.series_data = series_data
        series_uids = {str(image.SeriesInstanceUID) for image in series_data}
        if len(series_uids) != 1:
            raise ValueError('RTSTRUCT_SCOPE_REQUIRES_ONE_CT_SERIES')
        rtstruct_roi_entries(dataset)
        self.scopes = resolve_roi_scopes(dataset, series_data)
        ambiguous = {name for group in ambiguous_roi_names(dataset).values() for _, name in group}
        self.by_name = {result.roi_name: result for result in self.scopes.values()
                        if result.roi_name not in ambiguous}
        # Only fully bound volumetric ROIs enter the rasterizer. The full source
        # and every rejected identity remain in ds/scopes, never in a clipped mask.
        # Area-less contour items (one or two points bounding no area) are also
        # withheld from the rasterizer copy: the scope validator skips them as
        # mask-to-contour artifacts carrying no geometry, but some rasterizer
        # builds reject them outright (cv2 fillPoly assertion) while others
        # draw nothing from them. Withholding is geometrically neutral -- such
        # an item contributes zero voxels either way -- and makes the accepted
        # ROI readable in every environment.
        prepared = copy.deepcopy(dataset)
        accepted = {n for n, r in self.scopes.items() if r.code is None}
        prepared.StructureSetROISequence = Sequence([r for r in prepared.StructureSetROISequence if int(r.ROINumber) in accepted])
        prepared.ROIContourSequence = Sequence([])
        for number in sorted(accepted):
            item = Dataset()
            item.ReferencedROINumber = number
            item.ContourSequence = Sequence(
                contour for contour in self.scopes[number].contours
                if _contour_rasterizable(contour)
            )
            prepared.ROIContourSequence.append(item)
        prepared.RTROIObservationsSequence = Sequence([r for r in getattr(prepared, 'RTROIObservationsSequence', []) if int(r.ReferencedROINumber) in accepted])
        # Rebuild global references only after all retained contours are bound.
        series = Dataset()
        series.SeriesInstanceUID = next(iter(series_uids))
        series.ContourImageSequence = Sequence([])
        for image in series_data:
            ref = Dataset()
            ref.ReferencedSOPClassUID = image.SOPClassUID
            ref.ReferencedSOPInstanceUID = image.SOPInstanceUID
            series.ContourImageSequence.append(ref)
        frame = copy.deepcopy(dataset.ReferencedFrameOfReferenceSequence[0])
        study = copy.deepcopy(frame.RTReferencedStudySequence[0])
        study.RTReferencedSeriesSequence = Sequence([series])
        frame.RTReferencedStudySequence = Sequence([study])
        prepared.ReferencedFrameOfReferenceSequence = Sequence([frame])
        self.builder = RTStruct(series_data, prepared)

    def add_roi(self, **kwargs):
        from rt_utils import RTStruct
        return RTStruct(self.series_data, self.ds).add_roi(**kwargs)

    def save(self, file_path):
        self.ds.save_as(file_path)

    def get_roi_names(self):
        return [result.roi_name for result in self.scopes.values()]

    def get_roi_mask_by_number(self, number):
        result = self.scopes[int(number)]
        if result.code:
            raise ROIContourDisposition(result)
        return rtstruct_roi_mask(self.builder, roi_number=number)

    def get_roi_mask_by_name(self, name):
        return self.get_roi_mask_by_number(rtstruct_roi_number(self, name))


def create_scoped_rtstruct(ct_dir: Path, rs_path: Path):
    from rt_utils import image_helper
    from .rtstruct_identity import validate_rtstruct_identity
    dataset = pydicom.dcmread(rs_path)
    validate_rtstruct_identity(dataset)
    series_data = image_helper.load_sorted_image_series(str(ct_dir))
    return ScopedRTStruct(dataset, series_data)


EQUALIZED_SLICE_MAPPING = "equalized_slice_mapping"
EQUALIZED_SLICE_RULE = "nearest_source_slice_ties_lower_normal_position"


def _equalized_mask_stack(array, slices, conversion, reject):
    """Apply a converter-selected subset, conserving exactly equivalent references."""
    kept = set(conversion.get("kept_sop_instance_uids") or ())
    if not kept:
        return array, slices
    if array.shape[2] != len(slices):
        reject("mask does not have the source rows, columns, slices layout")
    selected = [i for i, image in enumerate(slices) if str(image.SOPInstanceUID) in kept]
    if len(selected) != len(kept) or {str(slices[i].SOPInstanceUID) for i in selected} != kept:
        reject("equalized planning CT stack is incomplete")
    if len(selected) == len(slices):
        return array, slices

    def plane(image):
        return (int(image.Rows), int(image.Columns), tuple(image.ImagePositionPatient),
                tuple(image.ImageOrientationPatient), tuple(image.PixelSpacing), str(image.FrameOfReferenceUID))

    mask = array[:, :, selected]
    by_plane = {plane(slices[index]): target for target, index in enumerate(selected)}
    for index, image in enumerate(slices):
        if str(image.SOPInstanceUID) not in kept and np.any(array[:, :, index]):
            target = by_plane.get(plane(image))
            if target is None:
                reject("RTSTRUCT mask occupies an excluded CT plane without an exact counterpart")
            mask[:, :, target] = np.logical_or(mask[:, :, target], array[:, :, index])
    return mask, [slices[i] for i in selected]


def _equalized_mask_array(array, geometries, size, ref_basis, ref_origin, inverse, reject):
    """Use the higher dcm2niix interpolation weight for a binary label."""
    _, _, spacing, orientation, _, normal, _ = geometries[0]
    axis_tolerance = 2e-5
    corner_tolerance_mm = 0.01
    in_plane = inverse @ np.column_stack((orientation[1] * spacing[0], orientation[0] * spacing[1]))
    permutation = np.rint(in_plane).astype(int)
    if not (np.allclose(in_plane, permutation, atol=axis_tolerance, rtol=0)
            and np.all(np.sum(np.abs(permutation), axis=0) == 1)
            and np.all(np.sum(np.abs(permutation), axis=1) <= 1)):
        reject("axes are not an exact permutation/flip in plane")
    slice_axis = int(np.flatnonzero(~permutation.any(axis=1))[0])
    slice_step = ref_basis[:, slice_axis]
    if np.linalg.norm(np.cross(slice_step, normal)) > axis_tolerance * np.linalg.norm(slice_step):
        reject("reference slices are not parallel to source slices")
    normal_step = slice_step @ normal
    permutation = np.column_stack((permutation, np.eye(3, dtype=int)[:, slice_axis]))
    axes = np.argmax(np.abs(permutation), axis=1)
    plane_axes = axes != 2
    if not np.array_equal(np.asarray(array.shape)[axes[plane_axes]], size[plane_axes]):
        reject("in-plane grid extents differ")
    signs = permutation[np.arange(3), axes]
    offset = np.where(signs < 0, size - 1, 0)
    for rows, columns, sp, orient, pos, _, _ in geometries:
        if not (np.isfinite(sp).all() and np.all(np.asarray(sp) > 0)
                and np.allclose(orient @ orient.T, np.eye(2), atol=axis_tolerance, rtol=0)
                and np.allclose(orient, orientation, atol=axis_tolerance, rtol=0)):
            reject("invalid DICOM orientation or spacing")
        for r, c in ((0, 0), (rows - 1, 0), (0, columns - 1), (rows - 1, columns - 1)):
            physical = np.asarray(pos) + r * orient[1] * sp[0] + c * orient[0] * sp[1]
            mapped = ref_origin + ref_basis @ (offset + permutation @ np.array((r, c, 0)))
            delta = physical - mapped
            in_plane_delta = delta - (delta @ normal / normal_step) * slice_step
            if not np.isfinite(physical).all() or np.linalg.norm(in_plane_delta) > corner_tolerance_mm:
                reject("DICOM and reference in-plane voxel centers do not coincide")

    source = np.asarray([geometry[4] for geometry in geometries]) @ normal
    order = np.argsort(source)
    source = source[order]
    steps = np.diff(source)
    if steps.size < 2 or np.any(steps <= 0) or np.allclose(steps, steps[0], atol=1e-4, rtol=0):
        reject("equalization requires distinct, non-uniform source slice positions")
    reference = (ref_origin + ref_basis @ offset) @ normal + np.arange(size[slice_axis]) * normal_step
    if reference.min() < source[0] - corner_tolerance_mm or reference.max() > source[-1] + corner_tolerance_mm:
        reject("equalized reference would extrapolate beyond the source slice positions")
    high = np.searchsorted(source, reference).clip(1, len(source) - 1)
    low = high - 1
    nearest = np.where(reference - source[low] <= source[high] - reference, low, high)
    xyz = array.transpose(tuple(axes))
    xyz = xyz[tuple(slice(None, None, int(sign)) for sign in signs)]
    return np.take(xyz, order[nearest], axis=slice_axis), float(np.max(np.abs(reference - source[nearest])))


def rtstruct_mask_to_image(mask, series_data, reference, *, conversion=None, geometry_mapping=None):
    """Place an rt-utils (rows, columns, slices) mask on an equivalent LPS grid.

    Slice order is the order of ``builder.series_data``. Only a bijective axis
    permutation/flip is allowed: no interpolation, cropping, padding, slice
    regularization or shape-based inference. Every source slice's corners must
    agree within 0.01 mm (DICOM/NIfTI numeric precision). For a reference bound
    to a dcm2niix equalization record, only the slice-normal mapping may differ.
    """
    import SimpleITK as sitk

    def reject(detail):
        raise ValueError(f"MASK_GRID_NOT_EQUIVALENT: {detail}")

    array = np.asarray(mask)
    slices = list(series_data)
    if not slices or array.ndim != 3:
        reject("a 3-D mask and source DICOM geometry are required")
    equalized = False
    if conversion is not None:
        from .nonuniform_ct_conversion import equalized_conversion
        equalized = equalized_conversion(conversion) is not None
        if equalized:
            array, slices = _equalized_mask_stack(array, slices, conversion, reject)
    geometries = _slice_geometries(slices)
    rows, columns, spacing, orientation, origin, normal, _ = geometries[0]
    shape = np.array((rows, columns, len(slices)))
    if tuple(shape) != array.shape:
        reject("mask does not have the source rows, columns, slices layout")
    size = np.asarray(reference.GetSize())
    direction = np.asarray(reference.GetDirection()).reshape(3, 3)
    ref_basis = direction @ np.diag(reference.GetSpacing())
    ref_origin = np.asarray(reference.GetOrigin())
    if not np.isfinite(ref_basis).all() or not np.isfinite(ref_origin).all():
        reject("nonfinite reference geometry")
    try:
        inverse = np.linalg.inv(ref_basis)
    except np.linalg.LinAlgError:
        reject("singular reference geometry")
    if equalized:
        xyz, distance = _equalized_mask_array(
            array, geometries, size, ref_basis, ref_origin, inverse, reject,
        )
        image = sitk.GetImageFromArray(np.ascontiguousarray(xyz.transpose(2, 1, 0), dtype=np.uint8))
        image.CopyInformation(reference)
        if geometry_mapping is not None:
            geometry_mapping.update(rule=EQUALIZED_SLICE_RULE, max_slice_normal_distance_mm=distance)
        return image
    dz = 1.0
    if len(slices) == 1:
        for tag in ('SpacingBetweenSlices', 'SliceThickness'):
            try:
                value = abs(float(getattr(slices[0], tag, None)))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value) and value > 0:
                dz = value
                break
    step = np.asarray(geometries[1][4]) - origin if len(slices) > 1 else normal * dz
    # Six-decimal IOP rounding gives <=1.8e-6 norm/dot error. A 2e-5
    # direction/scale cap also admits five-decimal DS storage. Across a
    # 512 x 512 grid at 0.931 mm this is a few micrometres; the independent
    # 0.01 mm corner cap bounds accumulated drift on EVERY plane. Mapping
    # uses integer indices only: no interpolation or fractional index offset.
    axis_tolerance = 2e-5
    if len(slices) == 1:
        # GDCM uses a unit out-of-plane step for a single DICOM slice.
        # Admit that convention or the declared thickness/spacing, but never
        # infer an arbitrary step from the reference. The full matrix below
        # still checks the out-of-plane direction (even on singleton axes).
        unit_transform = inverse @ np.column_stack((
            orientation[1] * spacing[0], orientation[0] * spacing[1], normal))
        if np.allclose(unit_transform, np.rint(unit_transform), atol=axis_tolerance, rtol=0) and np.sum(np.abs(np.rint(unit_transform[:, 2]))) == 1:
            step = normal
    basis = np.column_stack((orientation[1] * spacing[0], orientation[0] * spacing[1], step))
    transform = inverse @ basis
    permutation = np.rint(transform).astype(int)
    # A step formed by subtracting two 0.001-mm-rounded IPPs can carry
    # sqrt(3)*0.001 mm error. Check its full physical vector within 0.002 mm;
    # all slice corners still have to satisfy the independent 0.01-mm cap.
    # Singleton axes have no position difference to justify this allowance.
    step_matches = (
        np.linalg.norm(basis[:, 2] - ref_basis @ permutation[:, 2]) <= 0.002
        if len(slices) > 1 else
        np.allclose(transform[:, 2], permutation[:, 2], atol=axis_tolerance, rtol=0)
    )
    if not (np.allclose(transform[:, :2], permutation[:, :2], atol=axis_tolerance, rtol=0)
            and step_matches
            and np.all(np.sum(np.abs(permutation), axis=0) == 1)
            and np.all(np.sum(np.abs(permutation), axis=1) == 1)):
        reject("axes are not an exact permutation/flip")
    axes = np.argmax(np.abs(permutation), axis=1)
    if not np.array_equal(shape[axes], size):
        reject("grid extents differ")
    signs = permutation[np.arange(3), axes]
    offset = np.where(signs < 0, size - 1, 0)
    # Check physical positions, including accumulated angular/spacing error,
    # every slice origin, irregular spacing, shear and changing orientation.
    for k, (nr, nc, sp, orient, pos, _, _) in enumerate(geometries):
        if not (np.isfinite(orient).all() and np.isfinite(sp).all()
                and np.all(np.asarray(sp) > 0)
                and np.allclose(orient @ orient.T, np.eye(2), atol=2e-5, rtol=0)):
            reject("invalid DICOM orientation or spacing")
        for r, c in ((0, 0), (nr - 1, 0), (0, nc - 1), (nr - 1, nc - 1)):
            physical = np.asarray(pos) + r * orient[1] * sp[0] + c * orient[0] * sp[1]
            mapped = ref_origin + ref_basis @ (offset + permutation @ np.array((r, c, k)))
            if not np.isfinite(physical).all() or np.linalg.norm(physical - mapped) > 0.01:
                reject("DICOM voxel centers do not coincide with reference voxel centers")
    xyz = array.transpose(tuple(axes))
    xyz = xyz[tuple(slice(None, None, int(sign)) for sign in signs)]
    image = sitk.GetImageFromArray(np.ascontiguousarray(xyz.transpose(2, 1, 0), dtype=np.uint8))
    image.SetSpacing(reference.GetSpacing())
    image.SetDirection(reference.GetDirection())
    image.SetOrigin(reference.GetOrigin())
    return image


def _adapter_identity(path: Path, ct_dir: Path) -> dict:
    """Bind a derived RTSTRUCT to its bytes and every source image geometry."""
    import hashlib
    import json

    geometry = []
    for file in sorted(Path(ct_dir).rglob('*')):
        if not file.is_file():
            continue
        try:
            ds = pydicom.dcmread(file, stop_before_pixels=True)
        except (pydicom.errors.InvalidDicomError, OSError):
            continue
        if hasattr(ds, 'ImagePositionPatient'):
            geometry.append([str(getattr(ds, key, '')) for key in (
                'SOPInstanceUID', 'SeriesInstanceUID', 'StudyInstanceUID',
                'FrameOfReferenceUID', 'Rows', 'Columns', 'PixelSpacing',
                'ImageOrientationPatient', 'ImagePositionPatient',
                'SliceThickness', 'SpacingBetweenSlices')])
    return {'schema': 'rtpipeline-geometry-adapter-v1',
            'rtstruct_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'geometry_sha256': hashlib.sha256(json.dumps(geometry).encode()).hexdigest()}


def record_geometry_adapter(path: Path, ct_dir: Path) -> None:
    import json

    Path(path).with_suffix('.geometry.json').write_text(json.dumps(_adapter_identity(path, ct_dir)))


def geometry_adapter_output_current(path: Path, ct_dir: Path) -> bool:
    # Rectangular row/column masks write correctly; unequal spacing requires adaptation.
    if not dicom_has_unequal_pixel_spacing(ct_dir):
        return True
    import json

    try:
        return json.loads(Path(path).with_suffix('.geometry.json').read_text()) == _adapter_identity(path, ct_dir)
    except (OSError, ValueError):
        return False
