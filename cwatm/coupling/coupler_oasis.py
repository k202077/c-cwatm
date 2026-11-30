# -------------------------------------------------------------------------
# Name:        coupler oasis
# Purpose:     The OASIS3-MCT implementation of C-CWatM's coupler
#
# Author:      Amelie Schmitt (original pyoasis_cpl module, 2025)
# Created:     2026 (ported to the coupling layer)
# -------------------------------------------------------------------------
"""The OASIS3-MCT implementation of C-CWatM's coupler.

The only module of C-CWatM that imports `pyoasis`. Ported from the former
`management_modules/pyoasis_cpl.py`: serial partition, grid written with
centres, corners and mask, one `pyoasis.Var` per field.

OASIS differs from YAC in ways this class hides from the rest of the layer:
the couples and the run length come from the `namcouple` file in the working
directory, a field's direction is fixed when it is declared, there is no
query of other components' definitions (`field_exists` assumes the
`namcouple` is right), and exchanges are labelled with the seconds since the
start of the run, which this class counts per field.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import NoReturn

import numpy as np

import pyoasis
from pyoasis import OASIS

from cwatm.coupling.coupler_base import (
    Coupler, Direction, Field)
from cwatm.coupling.grid import RegularGrid


class _OasisField:
    """A declared OASIS variable and its own clock."""

    def __init__(self, name: str, var, timestep: timedelta,
                 direction: Direction):
        self.name = name
        self.var = var
        self.timestep = timestep
        self.direction = direction
        self.num_exchanges = 0


class CouplerOasis(Coupler):
    """`Coupler` on OASIS3-MCT. Every method is documented in `Coupler`."""

    def __init__(self, comp_name: str, config_filename: str | None):
        """OASIS is initialised together with the component (`def_comp`);
        its configuration is the `namcouple` in the working directory."""
        super().__init__(comp_name)
        if config_filename and os.path.basename(config_filename) != "namcouple":
            raise self.error(
                "OASIS reads its configuration from ./namcouple; "
                f"'{config_filename}' cannot be used")
        self._component = None
        self._partition = None
        self._grid = None
        self._start = None

    def predef_comp(self, comp_name: str) -> None:
        raise self.error(
            f"component '{comp_name}' cannot be added: the OASIS coupler of "
            "C-CWatM supports a single component per process")

    def def_comp(self) -> None:
        self._component = pyoasis.Component(self.comp_name)

    @property
    def rank(self) -> int:
        return self._component.localcomm.rank

    @property
    def size(self) -> int:
        return self._component.localcomm.size

    def def_time(self, start: datetime, end: datetime) -> None:
        # The run length is $RUNTIME in namcouple; only the start is needed to
        # label exchanges.
        self._start = start

    def def_domain(self, grid_name: str, grid: RegularGrid) -> None:
        if self.size != 1:
            raise self.error(
                f"C-CWatM runs on one process, the component has {self.size}")
        self._grid = grid
        nlon, nlat = grid.nlon, grid.nlat
        self._partition = pyoasis.SerialPartition(nlon * nlat)
        # OASIS arrays are (nlon, nlat), latitude from south to north
        lat_2d, lon_2d = np.meshgrid(grid.lat_cells, grid.lon_cells)
        oasis_grid = pyoasis.Grid(grid_name, nlon, nlat, lon_2d, lat_2d,
                                  self._partition)
        # OASIS convention: 1 = masked
        oasis_grid.set_mask(
            (~grid.is_modelled).reshape(nlat, nlon).T.astype(np.int32))
        # corners counter-clockwise: SW, SE, NE, NW
        lon_v, lat_v = grid.lon_vertices, grid.lat_vertices
        clon = np.empty((nlon, nlat, 4))
        clat = np.empty((nlon, nlat, 4))
        clon[:, :, 0] = clon[:, :, 3] = lon_v[:-1, None]
        clon[:, :, 1] = clon[:, :, 2] = lon_v[1:, None]
        clat[:, :, 0] = clat[:, :, 1] = lat_v[None, :-1]
        clat[:, :, 2] = clat[:, :, 3] = lat_v[None, 1:]
        oasis_grid.set_corners(clon, clat)
        oasis_grid.write()

    def sync_def(self) -> None:
        """OASIS has no intermediate synchronisation; nothing to do."""

    def field_exists(self, comp_name: str, grid_name: str,
                     field_name: str) -> bool:
        return True

    def field_metadata(self, comp_name: str, grid_name: str,
                       field_name: str) -> str:
        return ""

    def def_field(self, field_name: str, timestep: timedelta, metadata: str,
                  direction: Direction) -> Field:
        mode = OASIS.OUT if direction is Direction.SOURCE else OASIS.IN
        var = pyoasis.Var(field_name, self._partition, mode)
        return _OasisField(field_name, var, timestep, direction)

    def enddef(self) -> None:
        self._component.enddef()

    def field_name(self, field: Field) -> str:
        return field.name

    def is_source(self, field: Field) -> bool:
        return field.direction is Direction.SOURCE

    def is_target(self, field: Field) -> bool:
        return field.direction is Direction.TARGET

    def field_datetime(self, field: Field) -> datetime:
        # Exchanges are labelled with the end of the interval they belong to
        # (as YAC with lag 1); OASIS itself is given the seconds of its start
        # (see `_seconds`), as the former interface did.
        return self._start + (field.num_exchanges + 1) * field.timestep

    def _seconds(self, field: _OasisField) -> int:
        return int((field.num_exchanges * field.timestep).total_seconds())

    def _to_oasis(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values).reshape(self._grid.nlat, self._grid.nlon).T

    def put(self, field: Field, values: np.ndarray) -> bool:
        data = pyoasis.asarray(np.ascontiguousarray(self._to_oasis(values)))
        field.var.put(self._seconds(field), data)
        field.num_exchanges += 1
        return True

    def get(self, field: Field, values: np.ndarray) -> bool:
        data = pyoasis.asarray(
            np.full((self._grid.nlon, self._grid.nlat), -1.0))
        field.var.get(self._seconds(field), data)
        field.num_exchanges += 1
        values[:] = np.asarray(data).T.ravel()
        return True

    def finalise(self) -> None:
        # pyoasis terminates OASIS when the component is destroyed
        component, self._component = self._component, None
        del component

    def abort(self, error: BaseException) -> NoReturn:
        try:
            import mpi4py
            mpi4py.rc.initialize = False
            mpi4py.rc.finalize = False
            from mpi4py import MPI
        except ImportError:
            os.abort()
        if MPI.Is_initialized() and not MPI.Is_finalized():
            MPI.COMM_WORLD.Abort(1)
        os.abort()
