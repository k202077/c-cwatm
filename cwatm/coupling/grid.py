# -------------------------------------------------------------------------
# Name:        coupling grid
# Purpose:     C-CWatM's regular longitude-latitude grid, as the coupling
#              layer describes it to a coupling library
#
# Created:     2026
# -------------------------------------------------------------------------
"""The grid of C-CWatM as the coupling layer sees it.

C-CWatM stores its state as 1-D vectors over the cells inside its mask
("compressed" maps), on a regular longitude-latitude grid whose rows run from
north to south. The coupling layer exchanges fields over the whole rectangle
of that grid in one fixed order, the *coupling order*: rows from south to
north, and within a row from west to east (longitude varies fastest).

`RegularGrid` describes the rectangle and translates between the two orders.
It holds no state of a coupling library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegularGrid:
    """A regular longitude-latitude grid with a mask of the modelled cells."""

    #: Longitudes of the cell edges in degrees, west to east, `nlon + 1` values
    lon_vertices: np.ndarray
    #: Latitudes of the cell edges in degrees, south to north, `nlat + 1` values
    lat_vertices: np.ndarray
    #: C-CWatM's mask, shaped `(nlat, nlon)` with rows from north to south;
    #: True marks a cell outside the modelled domain
    model_mask: np.ndarray

    @classmethod
    def from_mask_attributes(cls, x_west: float, y_north: float, cell: float,
                             ncol: int, nrow: int,
                             mask: np.ndarray) -> RegularGrid:
        """The grid C-CWatM's `maskmapAttr` and `maskinfo['mask']` describe.

        `x_west`/`y_north` are the coordinates of the upper left *corner* of
        the grid (not of a cell centre).
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (nrow, ncol):
            raise ValueError(
                f"mask has shape {mask.shape}, the grid {(nrow, ncol)}")
        lon_vertices = x_west + cell * np.arange(ncol + 1)
        lat_vertices = y_north - cell * np.arange(nrow, -1, -1)
        return cls(lon_vertices, lat_vertices, mask)

    @property
    def nlon(self) -> int:
        return len(self.lon_vertices) - 1

    @property
    def nlat(self) -> int:
        return len(self.lat_vertices) - 1

    @property
    def num_cells(self) -> int:
        return self.nlon * self.nlat

    @property
    def lon_cells(self) -> np.ndarray:
        """Longitudes of the cell centres in degrees, west to east."""
        return 0.5 * (self.lon_vertices[:-1] + self.lon_vertices[1:])

    @property
    def lat_cells(self) -> np.ndarray:
        """Latitudes of the cell centres in degrees, south to north."""
        return 0.5 * (self.lat_vertices[:-1] + self.lat_vertices[1:])

    @property
    def is_modelled(self) -> np.ndarray:
        """Whether each cell is inside the modelled domain, coupling order."""
        return ~self.model_mask[::-1].ravel()

    @property
    def num_modelled(self) -> int:
        return int(np.count_nonzero(~self.model_mask))

    def to_model(self, values: np.ndarray) -> np.ndarray:
        """A field in coupling order as C-CWatM's compressed vector."""
        field = np.asarray(values).reshape(self.nlat, self.nlon)[::-1]
        return field[~self.model_mask]

    def from_model(self, values: np.ndarray,
                   fill_value: float = 0.0) -> np.ndarray:
        """C-CWatM's compressed vector as a field in coupling order.

        Cells outside the modelled domain take `fill_value`.
        """
        field = np.full(self.model_mask.shape, fill_value, dtype=np.float64)
        field[~self.model_mask] = values
        return np.ascontiguousarray(field[::-1].ravel())
