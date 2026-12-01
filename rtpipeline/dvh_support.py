"""Dose support and byte-bound mask identities, independent of dose intensity."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def _trapezoid(y, x):
    """Integrate with the NumPy API available in the active environment.

    ``numpy.trapezoid`` was added in NumPy 2.0, while the isolated radiomics
    environment intentionally remains on NumPy 1.x. Both APIs implement the
    same composite trapezoidal rule, so selecting the available name keeps the
    DVH grid-coverage calculation numerically identical across both stacks.
    """
    integrate = getattr(np, 'trapezoid', None)
    if integrate is None:
        integrate = np.trapz
    return integrate(y, x)


def sha256_file(path):
    from .digest_cache import file_sha256

    return file_sha256(Path(path))


def grid_identity(image):
    return {"size": list(image.GetSize()), "spacing": list(image.GetSpacing()),
            "origin": list(image.GetOrigin()), "direction": list(image.GetDirection())}


def nifti_identity(path):
    """Validate format AND decoded bytes. A suffix or a YAML path is not identity."""
    path = Path(path)
    if not str(path).endswith(('.nii', '.nii.gz')):
        raise ValueError('Source is not a NIfTI mask')
    digest = sha256_file(path)
    try:
        _validate_nifti_bytes(str(path.resolve()), digest)
    except Exception as exc:
        raise ValueError(f'Invalid NIfTI mask bytes: {exc}') from exc
    return {"path": str(path.resolve()), "sha256": digest}


@lru_cache(maxsize=2048)
def _validate_nifti_bytes(path, digest):
    # Every caller first hashes current file bytes. Cache never relies on mtime.
    import nibabel as nib
    img = nib.load(str(path))
    if not isinstance(img, (nib.Nifti1Image, nib.Nifti2Image)) or len(img.shape) != 3:
        raise ValueError('Source is not a three-dimensional NIfTI image')
    data = np.asanyarray(img.dataobj)
    if not np.isfinite(data).all() or not ((data == 0) | (data == 1)).all():
        raise ValueError('Source mask contains nonfinite or nonbinary voxels')
    if sha256_file(path) != digest:
        raise ValueError("Mask changed while its bytes were being validated")


def resample_grid_support(dose_image, reference_image):
    """Use an independent constant-one image and the dose sampler's support.

    SimpleITK linear interpolation accepts its half-voxel edge interval. The
    same resampler applied to ones records that interval, not dose > 0.
    """
    support = sitk.Image(dose_image.GetSize(), sitk.sitkFloat32) + 1.0
    support.CopyInformation(dose_image)
    sampled = sitk.Resample(support, reference_image, sitk.Transform(),
                            sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(sampled) >= 1.0 - 1e-6


def mask_grid_coverage(mask, support, voxel_volume_cm3):
    mask = np.asarray(mask, dtype=bool)
    support = np.asarray(support, dtype=bool)
    if mask.shape != support.shape:
        raise ValueError('ROI and independent grid support must have identical shapes')
    total = int(np.count_nonzero(mask))
    inside = int(np.count_nonzero(mask & support))
    return {"status": ('empty_roi' if not total else 'outside_grid' if not inside
                        else 'fully_covered' if inside == total else 'partial_grid'),
            "fraction": inside / total if total else None,
            "method": 'independent_support_resampled_to_ct_voxel_centres',
            "roi_voxels": total, "covered_voxels": inside,
            "roi_volume_cm3": total * voxel_volume_cm3,
            "covered_volume_cm3": inside * voxel_volume_cm3}


def roi_nonvolume_coverage(rtstruct, roi_number, *, automatic_source=None):
    """Dispose of explicit nonvolume geometry before either grid comparison.

    An absent ROI is not a declared empty ROI. Malformed coordinates and mixed
    open/closed geometry remain unresolved, including when another item is valid.
    """
    items = []
    for item in getattr(rtstruct, 'ROIContourSequence', None) or []:
        try:
            if int(getattr(item, 'ReferencedROINumber', -1)) == int(roi_number):
                items.append(item)
        except (TypeError, ValueError):
            continue
    if not items:
        return None

    def disposition(status, code, reason):
        return {'status': status, 'fraction': None,
                'method': 'contour_geometry_disposition',
                'reason': reason, 'reason_code': code}

    contours = [c for item in items for c in getattr(item, 'ContourSequence', None) or []]
    if not contours:
        return disposition('declared_empty', 'ROI_DECLARED_EMPTY_CONTOUR_SEQUENCE',
                           'ROI is declared with no contour items; no volume was measured.')
    kinds, points = [], []
    for contour in contours:
        kind = str(getattr(contour, 'ContourGeometricType', '') or '').strip().upper()
        try:
            p = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
            if not len(p) or not np.isfinite(p).all():
                raise ValueError('Empty or nonfinite coordinates')
            if int(getattr(contour, 'NumberOfContourPoints', len(p))) != len(p):
                raise ValueError('Point count mismatch')
        except (ValueError, TypeError, AttributeError, OverflowError):
            return disposition('coverage_unresolved', 'ROI_MALFORMED_CONTOUR_DATA',
                               'ROI contains missing, malformed or inconsistent contour coordinates.')
        kinds.append(kind)
        points.append(p)
    nonvolume = [(k == 'POINT' and len(p) == 1) or
                 (k in {'OPEN_PLANAR', 'OPEN_NONPLANAR'} and len(p) >= 2)
                 for k, p in zip(kinds, points)]
    if all(nonvolume):
        return disposition('non_volumetric', 'ROI_NONVOLUMETRIC_CONTOURS',
                           'ROI contains only points or open lines; no volumetric DVH is defined.')
    if any(nonvolume) or any(k not in {'', 'CLOSED_PLANAR', 'CLOSEDPLANAR_XOR'} for k in kinds):
        return disposition('coverage_unresolved', 'ROI_MIXED_OR_UNSUPPORTED_CONTOURS',
                           'ROI contains mixed volumetric/non-volumetric or unsupported contour types.')
    if all(k in {'CLOSED_PLANAR', 'CLOSEDPLANAR_XOR'} and len(np.unique(p, axis=0)) < 3
           for k, p in zip(kinds, points)):
        # automatic_source is producer-established provenance, never inferred
        # from the ROI name, geometry, or a DICOM free-text label.
        automatic = bool(automatic_source)
        result = disposition(
            'nonmeasurable_auto_sliver' if automatic else 'degenerate_contours',
            'ROI_NONMEASURABLE_AUTO_SLIVER' if automatic else 'ROI_NO_AREA_BEARING_CONTOURS',
            'All closed contour items have fewer than three distinct points.')
        result['evidence'] = {
            'contour_count': len(contours),
            'distinct_point_counts': [len(np.unique(p, axis=0)) for p in points],
            'automatic_source': dict(automatic_source) if automatic else None,
        }
        return result
    return None


def _parity_plane_areas(polygons, xmax, ymax):
    """Integrate even/odd fill and its intersection with [0,xmax] x [0,ymax].

    A vertical scanline pairs sorted edge crossings across ALL rings. Split x
    at vertices, edge intersections and crossings of the clipping bounds. Within
    each open slab the pairing is fixed and both filled and clipped lengths are
    linear, so midpoint integration is exact up to floating-point roundoff.
    Retraced edges cancel by parity; self-touching/crossing rings need no winding
    or polygon repair library. Vertical edges have zero measure in this integral.
    Edge intersections use O(E^2) comparisons with O(E) temporary storage.
    """
    starts, ends = [], []
    for polygon in polygons:
        p = np.asarray(polygon, dtype=float)[:, :2]
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite planar coordinates')
        if len(p) < 3:
            continue
        q = np.roll(p, -1, axis=0)
        keep = p[:, 0] != q[:, 0]
        starts.append(p[keep])
        ends.append(q[keep])
    if not starts:
        return 0.0, 0.0
    a, b = np.concatenate(starts), np.concatenate(ends)
    if not len(a):
        return 0.0, 0.0
    # Evaluate an edge from the same endpoint in both traversal directions.
    # Exact retraces then cancel exactly instead of leaving a tiny positive area
    # from different floating-point evaluation orders.
    reverse = (a[:, 0] > b[:, 0])[:, None]
    a, b = np.where(reverse, b, a), np.where(reverse, a, b)
    slope = (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
    left, right = np.minimum(a[:, 0], b[:, 0]), np.maximum(a[:, 0], b[:, 0])
    knots = [left, right, np.array([0., xmax])]
    for i in range(len(a) - 1):
        lo = np.maximum(left[i], left[i+1:])
        hi = np.minimum(right[i], right[i+1:])
        delta = slope[i] - slope[i+1:]
        usable = (hi > lo) & (delta != 0)
        j = np.flatnonzero(usable) + i + 1
        x = a[i, 0] + (a[j, 1] + slope[j] * (a[i, 0] - a[j, 0]) - a[i, 1]) / delta[usable]
        knots.append(x[(x > lo[usable]) & (x < hi[usable])])
    nonhorizontal = slope != 0
    for bound in (0., ymax):
        x = a[nonhorizontal, 0] + (bound - a[nonhorizontal, 1]) / slope[nonhorizontal]
        knots.append(x[(x > left[nonhorizontal]) & (x < right[nonhorizontal])])
    xs = np.unique(np.concatenate(knots))
    total = inside = 0.0
    for low, high in zip(xs[:-1], xs[1:]):
        x = low + (high - low) / 2
        active = (left < x) & (x < right)
        y = np.sort(a[active, 1] + slope[active] * (x - a[active, 0]))
        if len(y) % 2:
            raise ValueError('Unpaired planar edge crossings')
        lower, upper = y[::2], y[1::2]
        total += float(np.sum(upper - lower)) * (high - low)
        if 0 < x < xmax:
            lengths = np.maximum(0., np.minimum(upper, ymax) - np.maximum(lower, 0.))
            inside += float(np.sum(lengths)) * (high - low)
    return total, inside


def rtstruct_grid_coverage(rtstruct, roi_number, dose, *, automatic_source=None):
    """Measure unsnapped contour coverage independently of the DVH values.

    Fraction is cross-sectional contour area integrated with trapezoidal
    interpolation between contour planes. No superior/inferior extrapolation
    is made. A single plane uses an area fraction (explicit method code).
    Nested contours use even/odd parity, as in dicompyler's rasterizer.
    """
    from .dvh import classify_zero_dose_roi_geometry, _dose_grid_contour_coordinates
    disposition = roi_nonvolume_coverage(rtstruct, roi_number, automatic_source=automatic_source)
    if disposition is not None:
        return disposition
    classified = classify_zero_dose_roi_geometry(rtstruct, roi_number, dose)
    status = {'zero_dose_in_grid': 'fully_covered',
              'zero_dose_partly_inside_dose_grid': 'partial_grid',
              'zero_dose_outside_dose_grid': 'outside_grid'}.get(classified['status'], 'coverage_unresolved')
    result = {'status': status, 'fraction': None, 'method': 'contour_volume_trapezoid_even_odd_linework',
              'reason': classified['reason']}
    if status in {'fully_covered', 'outside_grid', 'coverage_unresolved'}:
        result['fraction'] = 1.0 if status == 'fully_covered' else 0.0 if status == 'outside_grid' else None
        result['method'] = 'complete_contour_polygon_containment'
        return result
    contours, _ = _dose_grid_contour_coordinates(rtstruct, roi_number)
    origin = np.asarray(dose.ImagePositionPatient, float)
    orient = np.asarray(dose.ImageOrientationPatient, float)
    col = orient[:3] / np.linalg.norm(orient[:3])
    row = orient[3:] / np.linalg.norm(orient[3:])
    normal = np.cross(col, row)
    offsets = np.asarray(dose.GridFrameOffsetVector, float)
    if np.allclose(orient, [1, 0, 0, 0, 1, 0]) and np.isclose(offsets[0], origin[2], atol=1e-3):
        offsets = offsets - origin[2]
    xmax = (int(dose.Columns) - 1) * float(dose.PixelSpacing[1])
    ymax = (int(dose.Rows) - 1) * float(dose.PixelSpacing[0])
    planes = {}
    for contour in contours:
        q = (contour - origin) @ np.column_stack((col, row, normal))
        if len(q) < 3 or np.ptp(q[:, 2]) > 1e-3:
            return {**result, 'status': 'coverage_unresolved',
                    'reason': 'Volumetric coverage needs closed contours parallel to dose planes.'}
        planes.setdefault(round(float(np.mean(q[:, 2])), 4), []).append(q)
    zs, totals, covered = [], [], []
    for z, polygons in sorted(planes.items()):
        try:
            total, inside = _parity_plane_areas(polygons, xmax, ymax)
        except ValueError as exc:
            return {**result, 'status': 'coverage_unresolved', 'reason': str(exc),
                    'reason_code': 'ROI_PLANAR_AREA_UNRESOLVED'}
        zs.append(z); totals.append(total); covered.append(inside)
    if not zs or not np.isfinite(totals).all() or min(totals) < 0:
        return {**result, 'status': 'coverage_unresolved', 'reason': 'Invalid contour area.',
                'reason_code': 'ROI_PLANAR_AREA_UNRESOLVED'}
    zs = np.asarray(zs); totals = np.asarray(totals); covered = np.asarray(covered)
    if len(zs) == 1:
        total = totals[0]
        inside = covered[0] if offsets.min()-1e-3 <= zs[0] <= offsets.max()+1e-3 else 0.0
        result['method'] = 'single_plane_contour_area_fraction'
    else:
        total = float(_trapezoid(totals, zs))
        low, high = max(zs[0], offsets.min()), min(zs[-1], offsets.max())
        knots = np.unique(np.r_[low, zs[(zs > low) & (zs < high)], high])
        inside = float(_trapezoid(np.interp(knots, zs, covered), knots)) if high > low else 0.0
        result['roi_volume_cm3'] = total / 1000
        result['covered_volume_cm3'] = inside / 1000
    if not np.isfinite(total) or total <= 0 or not np.isfinite(inside):
        return {**result, 'status': 'coverage_unresolved',
                'reason': 'Nonpositive integrated contour volume or single-plane area.',
                'reason_code': 'ROI_NONPOSITIVE_CONTOUR_VOLUME'}
    fraction = float(np.clip(inside / total, 0, 1))
    result['fraction'] = 1.0 if status == 'fully_covered' else 0.0 if status == 'outside_grid' else fraction
    return result


def contour_slab_widths(positions):
    """Use consecutive plane midpoints and half-interval extensions at the ends."""
    intervals = np.diff(np.asarray(positions, dtype=float))
    if not intervals.size:
        return np.zeros(len(positions))
    return np.r_[intervals[0], (intervals[:-1] + intervals[1:]) / 2., intervals[-1]]


def contour_geometry_volume(contours):
    """Integrate the parity-filled area between contour planes, in cm³."""
    if not contours:
        return None
    scatter = np.zeros((3, 3))
    for points in contours:
        centred = points - points.mean(axis=0)
        scatter += centred.T @ centred
    eigenvalues, axes = np.linalg.eigh(scatter)
    if eigenvalues[1] <= 1e-18:
        return None
    frame = axes[:, [1, 2, 0]]
    planes = {}
    for points in contours:
        local = points @ frame
        z = float(np.mean(local[:, 2]))
        if np.max(abs(local[:, 2] - z)) > .01:
            return None
        planes.setdefault(round(z, 3), []).append(local)
    if len(planes) < 2:
        return None
    positions = sorted(planes)
    areas = [_parity_plane_areas(planes[z], 0., 0.)[0] for z in positions]
    return float(_trapezoid(areas, positions) / 1000.)


def unbinned_plane_samples(plane, doseplane, dosegridpoints, dd, image):
    """Sample Gy using dicompyler's even/odd raster mask and independent support."""
    from dicompylercore import dvhcalc
    mask = np.zeros((dd['rows'], dd['columns']), dtype=bool)
    for contour in plane:
        polygon = [p[:2] for p in contour['data']]
        mask ^= dvhcalc.get_contour_mask(dd, image, dosegridpoints, polygon).astype(bool)
    samples = np.ma.array(doseplane * dd['dosegridscaling'], mask=~mask).compressed()
    if not np.isfinite(samples).all() or (samples < 0).any():
        raise ValueError('Unbinned in-mask dose samples must be finite and nonnegative')
    return samples, samples.size == np.count_nonzero(mask)


def plane_voxel_volume(dd, thickness):
    return (abs(np.mean(np.diff(dd['lut'][0]))) *
            abs(np.mean(np.diff(dd['lut'][1]))) * thickness / 1000.)


def unbinned_plane_summary(plane, doseplane, dosegridpoints, dd, image, thickness):
    samples, _ = unbinned_plane_samples(plane, doseplane, dosegridpoints, dd, image)
    doses, counts = np.unique(samples, return_counts=True)
    return doses, counts * plane_voxel_volume(dd, thickness)


def dose_sample_distribution(doses, volumes):
    """Sorted Gy, with reverse cumulative volume for exact threshold queries."""
    unique, groups = np.unique(doses, return_inverse=True)
    grouped = np.bincount(groups, weights=volumes, minlength=len(unique))
    cumulative = np.cumsum(grouped[::-1])[::-1]
    return unique, cumulative, grouped


def combine_dose_summaries(summaries):
    chunks = [(doses, volumes) for doses, volumes in summaries if len(doses)]
    if not chunks:
        raise ValueError('No supported in-mask dose samples for the unbinned summary')
    doses, cumulative, volumes = dose_sample_distribution(
        np.concatenate([doses for doses, _ in chunks]),
        np.concatenate([volumes for _, volumes in chunks]))
    if not np.isfinite(cumulative[0]) or cumulative[0] <= 0:
        raise ValueError('No positive in-mask volume for the unbinned summary')
    mean = float(np.dot(doses, volumes) / cumulative[0])
    return {'mean': min(float(doses[-1]), mean), 'max': float(doses[-1]),
            'distribution': (doses, cumulative)}


def weighted_plane_dvh(name, planes, dd, image, points):
    """Use each plane's physical volume with the existing 1 cGy binning."""
    from dicompylercore import dvh
    maxdose = int(dd['dosemax'] * dd['dosegridscaling'] * 100) + 1
    histogram = np.zeros(maxdose)
    summaries = []
    complete = True
    for contours, doseplane, thickness in planes:
        samples, supported = unbinned_plane_samples(contours, doseplane, points, dd, image)
        complete &= supported
        doses, counts = np.unique(samples, return_counts=True)
        voxel_volume = plane_voxel_volume(dd, thickness)
        summaries.append((doses, counts * voxel_volume))
        bins, _ = np.histogram(doses * 100., bins=maxdose, range=(0, maxdose), weights=counts)
        histogram += bins * voxel_volume
    histogram = np.trim_zeros(histogram, trim='b')
    if not histogram.size:
        histogram = np.array([0.])
    bins = np.arange(2) if histogram.size == 1 else np.arange(histogram.size + 1) / 100.
    result = dvh.DVH(counts=histogram, bins=bins, dvh_type='differential',
                     dose_units='Gy', name=name).cumulative
    @lru_cache(maxsize=1)
    def summary():
        return combine_dose_summaries(summaries)

    result.notes = {'_unbinned_dose_summary': summary,
                    'all_in_plane_samples_supported': complete}
    return result


def publish_derived_mask(directory, name, mask, ct_image, component_paths, config_path, definitions,
                         outcomes, ct_files, *, component_sha256=None):
    """Publish exact consumed mask plus a conservative complete dependency closure.

    All loaded component masks are bound, including inputs to nested derived
    structures. This can invalidate extra rows but never overlooks a dependency.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    components = []
    for path in sorted(set(component_paths)):
        identity = nifti_identity(path)
        if component_sha256 is not None and identity['sha256'] != component_sha256[path]:
            raise ValueError(f'Source mask changed after reading: {path}')
        components.append(identity)
    closure = {'schema': 'dvh-derived-mask-v1', 'name': name,
               'ct_grid': grid_identity(ct_image),
               'ct_sources': [{'path': str(Path(p).resolve()), 'sha256': sha256_file(p)} for p in ct_files],
               'components': components,
               'configuration': {'path': str(Path(config_path).resolve()), 'sha256': sha256_file(config_path)},
               'definitions': definitions, 'outcomes': outcomes,
               'implementation_sha256': sha256_file(Path(__file__).with_name('custom_structures.py'))}
    image = sitk.GetImageFromArray(np.asarray(mask, dtype=np.uint8)); image.CopyInformation(ct_image)
    key = hashlib.sha256(name.encode()).hexdigest()[:20]
    mask_path = directory / (key + '.nii.gz')
    temp = directory / (key + '.tmp.nii.gz')
    sitk.WriteImage(image, str(temp))
    identity = nifti_identity(temp)
    if not np.array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(temp))), mask):
        raise ValueError('Published derived mask bytes differ from consumed mask')
    temp.replace(mask_path)
    closure['mask'] = {'path': str(mask_path.resolve()), 'sha256': identity['sha256']}
    path = directory / (key + '.json')
    tmp = path.with_suffix('.tmp.json'); tmp.write_text(json.dumps(closure, sort_keys=True), encoding='utf-8'); tmp.replace(path)
    validate_derived_mask(path)
    return path


def validate_derived_mask(path, expected_sha256=None):
    path = Path(path)
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError('Derived mask closure bytes changed')
    closure = json.loads(path.read_text(encoding='utf-8'))
    if closure.get('schema') != 'dvh-derived-mask-v1':
        raise ValueError('Unknown derived mask provenance schema')
    if not closure.get('components') or not closure.get('definitions') or not closure.get('ct_sources'):
        raise ValueError('Incomplete derived-mask dependency closure')
    if not {'size', 'spacing', 'origin', 'direction'} <= closure.get('ct_grid', {}).keys():
        raise ValueError('Missing CT-grid identity')
    for item in closure['components'] + [closure['mask']]:
        if nifti_identity(item['path'])['sha256'] != item['sha256']:
            raise ValueError('Source or derived mask bytes changed')
    for item in closure['ct_sources'] + [closure['configuration']]:
        if sha256_file(item['path']) != item['sha256']:
            raise ValueError('CT or configuration bytes changed')
    if sha256_file(Path(__file__).with_name('custom_structures.py')) != closure.get('implementation_sha256'):
        raise ValueError('Derived-mask implementation changed')
    image = sitk.ReadImage(closure['mask']['path'])
    actual = grid_identity(image)
    if any(not np.allclose(actual[k], closure['ct_grid'][k], rtol=1e-6, atol=1e-5) for k in actual):
        raise ValueError('Derived mask does not use the recorded CT grid')
    return {'path': str(path.resolve()), 'sha256': sha256_file(path)}
