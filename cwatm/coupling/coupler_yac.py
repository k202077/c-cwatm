# -------------------------------------------------------------------------
# Name:        coupler yac
# Purpose:     The YAC implementation of C-CWatM's coupler
#
# Created:     2026
# -------------------------------------------------------------------------
"""The YAC implementation of C-CWatM's coupler.

The only module of C-CWatM that imports `yac`. `coupler.create` imports it
when a run selects YAC, and only then.

Written against the Python bindings of YAC 3.20 (the version bundled with
ICON, which C-CWatM must match when coupled to ICON); it avoids the
convenience API added in YAC 3.21/3.22 (`Action.out_of_bound`,
`Action.update_only`, `yac.abort`).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import NoReturn

import numpy as np

import yac

from cwatm.coupling.coupler_base import (
    Coupler, CouplingError, Direction, Field)
from cwatm.coupling.grid import RegularGrid

_RECEIVED = (yac.Action.COUPLING, yac.Action.GET_FOR_RESTART)
_SENT = (yac.Action.COUPLING, yac.Action.PUT_FOR_RESTART)


def _seconds(step: timedelta) -> str:
    """`step` in whole seconds, as YAC takes it."""
    seconds = step.total_seconds()
    if seconds <= 0 or seconds != int(seconds):
        raise ValueError(f"{step} is not a positive whole number of seconds")
    return str(int(seconds))


class CouplerYac(Coupler):
    """`Coupler` on YAC. Every method is documented in `Coupler`."""

    def __init__(self, comp_name: str, config_filename: str | None):
        """No communicator: YAC splits `MPI_COMM_WORLD` itself (MPI handshake
        with the group "yac", compatible with ICON)."""
        super().__init__(comp_name)
        self._instance = yac.YAC()
        if config_filename:
            if not os.path.isfile(config_filename):
                raise self.error(
                    f"coupling configuration '{config_filename}' not found")
            self._instance.read_config_yaml(config_filename)
        self._comp = None
        self._predefined = {}
        self._grid_name = None
        self._points = None
        self._directions = {}

    def predef_comp(self, comp_name: str) -> None:
        self._predefined[comp_name] = self._instance.predef_comp(comp_name)

    def def_comp(self) -> None:
        self._comp = self._instance.def_comp(self.comp_name)

    @property
    def rank(self) -> int:
        return self._comp.rank

    @property
    def size(self) -> int:
        return self._comp.size

    def def_time(self, start: datetime, end: datetime) -> None:
        self._instance.def_datetime(start.isoformat(), end.isoformat())

    def def_domain(self, grid_name: str, grid: RegularGrid) -> None:
        if self.size != 1:
            raise self.error(
                f"C-CWatM runs on one process, the component has {self.size}")
        self._grid_name = grid_name
        yac_grid = yac.Reg2dGrid(
            grid_name, np.radians(grid.lon_vertices),
            np.radians(grid.lat_vertices), cyclic=[False, False])
        # Cells outside the catchment can never be valid (YAC design guide:
        # core mask), for received and sent fields alike.
        yac_grid.set_core_mask(grid.is_modelled, yac.Location.CELL)
        self._points = yac_grid.def_points(
            yac.Location.CELL, np.radians(grid.lon_cells),
            np.radians(grid.lat_cells))

    def sync_def(self) -> None:
        self._instance.sync_def()

    def field_exists(self, comp_name: str, grid_name: str,
                     field_name: str) -> bool:
        instance = self._instance
        return (comp_name in instance.component_names and
                grid_name in instance.get_comp_grid_names(comp_name) and
                field_name in instance.get_field_names(comp_name, grid_name))

    def field_metadata(self, comp_name: str, grid_name: str,
                       field_name: str) -> str:
        metadata = self._instance.get_field_metadata(
            comp_name, grid_name, field_name)
        if isinstance(metadata, bytes):
            metadata = metadata.decode()
        return metadata or ""

    def def_field(self, field_name: str, timestep: timedelta, metadata: str,
                  direction: Direction) -> Field:
        field = yac.Field.create(
            field_name, self._comp, self._points, 1, _seconds(timestep),
            yac.TimeUnit.SECOND)
        self._instance.def_field_metadata(
            self.comp_name, self._grid_name, field_name, metadata.encode())
        self._directions[field_name] = direction
        return field

    def enddef(self) -> None:
        self._instance.enddef()
        # The roles come from the coupling configuration; a role opposite to
        # the one the model assumes is a configuration error.
        for name, direction in self._directions.items():
            role = self._instance.get_field_role(
                self.comp_name, self._grid_name, name)
            wrong = (yac.ExchangeType.TARGET if direction is Direction.SOURCE
                     else yac.ExchangeType.SOURCE)
            if role == wrong:
                raise self.error(
                    f"field '{name}' is configured as {role.name.lower()}, "
                    f"C-CWatM uses it as {direction.value}")

    def field_name(self, field: Field) -> str:
        return field.name

    def is_source(self, field: Field) -> bool:
        return field.role == yac.ExchangeType.SOURCE

    def is_target(self, field: Field) -> bool:
        return field.role == yac.ExchangeType.TARGET

    def field_datetime(self, field: Field) -> datetime:
        return datetime.fromisoformat(field.datetime)

    def put(self, field: Field, values: np.ndarray) -> bool:
        action = field.put(np.ascontiguousarray(values, dtype=np.float64)
                           .reshape(1, -1))
        # YAC only warns about this, easily missed in a coupled run's output.
        if action == yac.Action.OUT_OF_BOUND:
            raise self.error(
                f"field '{field.name}' was put past the end of the run; the "
                "component and the configured end date disagree")
        return action in _SENT

    def get(self, field: Field, values: np.ndarray) -> bool:
        if not values.flags.c_contiguous or values.dtype != np.float64:
            raise TypeError("get needs a contiguous float64 buffer")
        _, action = field.get(values.reshape(1, -1))
        if action == yac.Action.OUT_OF_BOUND:
            raise self.error(
                f"field '{field.name}' was requested past the end of the run")
        return action in _RECEIVED

    def finalise(self) -> None:
        self._instance.cleanup()

    def abort(self, error: BaseException) -> NoReturn:
        # YAC 3.20's Python bindings offer no abort; end the whole MPI job, so
        # that ICON does not wait forever in a collective call or exchange.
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
