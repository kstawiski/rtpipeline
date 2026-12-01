"""Bounded working storage for the direct NIfTI DVH path."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import BinaryIO, Callable
from weakref import ref

import numpy as np

from .custom_structures import CustomStructureProcessor


SPOOL_LIMIT_BYTES = 16 * 1024**2
_MIN_EDT_SPACING_MM = 1e-3
_MAX_EDT_SPACING_MM = 1e3
_MAX_EDT_SPAN_MM = 1e6
MaskBox = tuple[slice, slice, slice]


def mask_box(mask: np.ndarray, offset: MaskBox | None = None) -> MaskBox | None:
    """Return the tight box of nonzero voxels, in planning CT (Z, Y, X) indices."""
    planes = np.flatnonzero(np.any(mask, axis=(1, 2)))
    if not planes.size:
        return None
    rows = np.flatnonzero(np.any(mask, axis=(0, 2)))
    columns = np.flatnonzero(np.any(mask, axis=(0, 1)))
    starts = (0, 0, 0) if offset is None else tuple(s.start for s in offset)
    return tuple(slice(start + int(indices[0]), start + int(indices[-1]) + 1)
                 for start, indices in zip(starts, (planes, rows, columns)))


def _shape(box: MaskBox) -> tuple[int, int, int]:
    return tuple(s.stop - s.start for s in box)


def _relative(box: MaskBox, enclosing: MaskBox) -> MaskBox:
    return tuple(slice(s.start - outer.start, s.stop - outer.start)
                 for s, outer in zip(box, enclosing))


@dataclass
class PackedMask:
    """A nonempty box of bits in a shared, bounded-memory spool."""

    box: MaskBox
    spool: BinaryIO
    offset: int

    @classmethod
    def write(cls, box: MaskBox, mask: np.ndarray, spool: BinaryIO) -> PackedMask:
        packed = np.packbits(mask.astype(bool, copy=False), axis=-1)
        offset = spool.seek(0, 2)
        spool.write(np.ascontiguousarray(packed))
        return cls(box, spool, offset)

    def any(self, axis=None, out=None):
        # CustomStructureProcessor uses np.any(mask) to check its sources.
        # A PackedMask is stored only after the caller finds foreground.
        return True

    def unpack(self) -> np.ndarray:
        depth, height, width = _shape(self.box)
        packed_width = (width + 7) // 8
        self.spool.seek(self.offset)
        packed = np.frombuffer(self.spool.read(depth * height * packed_width), dtype=np.uint8)
        return np.unpackbits(packed.reshape(depth, height, packed_width),
                             axis=-1, count=width).view(bool)


class NiftiCustomStructureProcessor(CustomStructureProcessor):
    """Reuse source matching and outcomes while combining one packed source at a time."""

    def __init__(self, spacing, ct_shape, spool):
        super().__init__(spacing)
        self.ct_shape = ct_shape
        self.spool = spool
        self._combined_mask = None

    def source_candidates(self, names):
        requested = {source for config in self.custom_configs for source in config.source_structures}
        normalized = {self._normalize_name(source) for source in requested}
        return {name for name in names
                if name in requested or any(self._normalize_name(alias) in normalized
                                            for alias in self._alias_candidates(name))}

    def build_masks(self, available_masks):
        self.partial_structures.clear()
        self.structure_outcomes.clear()
        masks = {}
        for config in self.custom_configs:
            mask = self.process_custom_structure(config, available_masks)
            if mask is not None:
                box = mask_box(mask, self._box)
                packed = PackedMask.write(box, mask[_relative(box, self._box)], self.spool)
                masks[config.name] = available_masks[config.name] = packed
            del mask
        return masks

    def _combine(self, masks: list[PackedMask], operation: Callable) -> np.ndarray:
        self._box = tuple(slice(min(s.start for s in axis), max(s.stop for s in axis))
                          for axis in zip(*(mask.box for mask in masks)))
        result = np.zeros(_shape(self._box), dtype=bool)
        result[_relative(masks[0].box, self._box)] = masks[0].unpack()
        if len(masks) > 1:
            workspace = np.zeros_like(result)
            for mask in masks[1:]:
                workspace.fill(False)
                workspace[_relative(mask.box, self._box)] = mask.unpack()
                operation(result, workspace, out=result)
        # Keep the crop coordinates tied to this array without retaining it.
        self._combined_mask = (ref(result), self._box)
        return result

    def union(self, masks):
        return self._combine(masks, np.logical_or)

    def intersection(self, masks):
        return self._combine(masks, np.logical_and)

    def subtract(self, masks):
        if len(masks) < 2:
            raise ValueError("Subtract operation requires at least 2 masks")

        def subtract(result, source, *, out):
            np.logical_not(source, out=source)
            np.logical_and(result, source, out=out)

        return self._combine(masks, subtract)

    def xor(self, masks):
        return self._combine(masks, np.logical_xor)

    def apply_margin(self, mask, margin):
        if self.spacing is None:
            return super().apply_margin(mask, margin)

        # Match CustomStructureProcessor's effective scalar margin.
        distance = margin.uniform_mm
        if distance is None:
            distance = max(margin.anterior_mm, margin.posterior_mm, margin.left_mm,
                           margin.right_mm, margin.superior_mm, margin.inferior_mm)
        if distance == 0:
            return mask

        combined = self._combined_mask
        box = combined[1] if combined is not None and combined[0]() is mask else None
        grid_shape = self.ct_shape if box is not None else mask.shape
        tight = mask_box(mask, box)
        if tight is None:
            result = super().apply_margin(np.moveaxis(mask, 0, -1), margin)
            return np.moveaxis(result, -1, 0)

        # Dilation retains every foreground site and includes every voxel that
        # can reach one within the margin. Erosion only changes foreground
        # with a background site within the margin. The halo retains all such
        # sites and a spare voxel to stay away from the floating-point cutoff.
        # Clip at the CT edge: padding outside it would change erosion at the
        # edge. An all-foreground CT keeps SciPy's full-grid behavior.
        spacing = self.spacing[::-1]
        if (not isfinite(distance)
                or any(not (_MIN_EDT_SPACING_MM <= step <= _MAX_EDT_SPACING_MM
                            and (length - 1) * step <= _MAX_EDT_SPAN_MM)
                       for length, step in zip(grid_shape, spacing))):
            # Outside physical spacing and span bounds, retain the full-grid
            # transform's floating-point behaviour.
            halo = grid_shape
        else:
            halo = tuple(ceil(min(length, abs(distance) / step)) + 1
                         for length, step in zip(grid_shape, spacing))
        expanded = tuple(slice(max(0, s.start - pad), min(length, s.stop + pad))
                         for s, pad, length in zip(tight, halo, grid_shape))
        region = np.zeros(_shape(expanded), dtype=bool)
        region[_relative(tight, expanded)] = mask[tight if box is None else _relative(tight, box)]
        result = np.moveaxis(super().apply_margin(np.moveaxis(region, 0, -1), margin), -1, 0)
        if box is not None:
            self._box = expanded
            return result

        full_mask = np.zeros(grid_shape, dtype=result.dtype)
        full_mask[expanded] = result
        return full_mask
