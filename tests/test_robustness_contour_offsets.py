import numpy as np
import pytest
import SimpleITK as sitk

from rtpipeline.radiomics_robustness import GeometricNotExtractable, randomize_contour


class FixedOffset:
    def __init__(self, radius, inward):
        self.radius = radius
        self.direction = 0.25 if inward else 0.75

    def uniform(self, low, high):
        assert low <= self.radius <= high
        return self.radius

    def random(self):
        return self.direction


def _dilate(mask, spacing, radius):
    sources = np.argwhere(mask)
    result = mask.copy()
    for point in np.argwhere(~mask):
        squared_distances = np.sum(((sources - point) * spacing[::-1]) ** 2, axis=1)
        result[tuple(point)] = np.any(squared_distances <= radius**2)
    return result


def _realize(mask, spacing, radius, *, inward):
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.SetSpacing(spacing)
    result = randomize_contour(image, radius, FixedOffset(radius, inward))
    assert result.GetSpacing() == spacing
    return sitk.GetArrayFromImage(result).astype(bool)


@pytest.mark.parametrize("radius", [1.0, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("spacing", [(1.0, 1.0, 3.0), (0.75, 1.25, 3.0)])
@pytest.mark.parametrize("touches_boundary", [False, True])
def test_contour_offset_matches_voxel_centre_morphology(radius, spacing, touches_boundary):
    box = np.zeros((9, 23, 25), dtype=bool)
    x0 = 0 if touches_boundary else 5
    box[2:7, 5:16, x0:x0 + 11] = True
    padding = ((0, 0), (0, 0), (1, 0))
    dilation = _dilate(np.pad(box, padding), spacing, radius)
    if touches_boundary:
        with pytest.raises(GeometricNotExtractable) as clipped:
            _realize(box, spacing, radius, inward=False)
        assert clipped.value.outcome.reason_code == "contour_outside_image"
        assert clipped.value.outcome.evidence["clipped_boundary_voxels"] == dilation[:, :, 0].sum()
    else:
        np.testing.assert_array_equal(
            _realize(box, spacing, radius, inward=False), dilation[:, :, 1:]
        )
    erosion = _realize(box, spacing, radius, inward=True)
    np.testing.assert_array_equal(erosion, ~_dilate(~box, spacing, radius))
    # Give the complement a background halo so production dilation can run
    # without clipping, then compare on the original image domain.
    halo = 5
    expanded_complement = np.pad(~box, halo)
    dilated_complement = _realize(expanded_complement, spacing, radius, inward=False)
    np.testing.assert_array_equal(erosion, ~dilated_complement[halo:-halo, halo:-halo, halo:-halo])
