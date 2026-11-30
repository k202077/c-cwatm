# -------------------------------------------------------------------------
# Name:        coupling
# Purpose:     C-CWatM's basic coupling module
#
# Created:     2026
# -------------------------------------------------------------------------
"""C-CWatM's basic coupling module.

`Coupling` is the coupling layer as the model sees it: a context manager.
Its construction brings the coupling library up and registers the component.
`setup` describes the grid and the run period and runs the definition phase
over the partners of the run. On exit it shuts the coupling down, or aborts it
if the block raised. It holds no field name; the fields are in the partners.

Which partners a run has, and how, is the model's setting, handed over once as
a `CouplingConfig`; `setup` returns them as `Partners`. An optional partner the
run does not have is `None` there.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import NamedTuple, NoReturn

from cwatm.coupling import coupler
from cwatm.coupling.grid import RegularGrid
from cwatm.coupling.partner_base import Partner, Setup
from cwatm.coupling.partner_land import LandConfig, LandSurface

GRID_NAME = "ccwatm_grid"

_logger = logging.getLogger("cwatm.coupling")


@dataclass(frozen=True)
class CouplingConfig:
    """The partners of this run and how C-CWatM is coupled to them.

    A partner the run does not have is `None`; at least one must be given.
    """

    land: LandConfig | None = None

    def present(self) -> list[str]:
        return [name for name, cfg in vars(self).items() if cfg is not None]


class Partners(NamedTuple):
    """The partners of this run, `None` for those the run does not have."""

    land: LandSurface | None

    def present(self) -> list[Partner]:
        return [partner for partner in self if partner is not None]


class Coupling:
    """The coupling of C-CWatM, for the duration of a run.

    Created before the model has read its mask, which is why the setup is a
    method of its own.
    """

    def __init__(self, coupler_name: str, comp_name: str,
                 config_filename: str | None, config: CouplingConfig):
        """`coupler_name` selects the coupling library; see `coupler`."""
        if not logging.getLogger().handlers:
            logging.basicConfig(format=" [coupling] %(message)s",
                                level=logging.INFO, stream=sys.stdout)
        if not config.present():
            raise ValueError(f"[{comp_name}] a coupling without partners")
        cpl = coupler.create(coupler_name, comp_name, config_filename)
        self._coupler = cpl
        # Not yet inside a `with` block: `__exit__` would not abort.
        try:
            self._partners = Partners(
                land=(None if config.land is None
                      else LandSurface(cpl, config.land)))
            cpl.def_comp()
        except BaseException as error:
            self.abort(error)
        cpl.log(f"coupling initialised ({coupler_name}), partners: "
                + ", ".join(config.present()))

    @property
    def rank(self) -> int:
        return self._coupler.rank

    def setup(self, grid: RegularGrid, start: datetime, end: datetime,
              timestep: timedelta) -> Partners:
        """State the run period, describe the grid, let every partner define
        its fields, and end the definition phase.

        `start` is the start of the first model day, `end` the end of the
        last one.
        """
        try:
            cpl = self._coupler
            cpl.def_time(start, end)
            cpl.def_domain(GRID_NAME, grid)
            cpl.log(f"grid {GRID_NAME}: {grid.nlon} x {grid.nlat} cells, "
                    f"{grid.num_modelled} modelled; run {start.isoformat()} "
                    f"to {end.isoformat()}")

            setup = Setup(grid, timestep)
            partners = self._partners.present()
            for partner in partners:
                partner.define(setup)
            cpl.sync_def()
            for partner in partners:
                partner.define_after_sync(setup)
            cpl.enddef()
            cpl.log("definition phase ended")
            for partner in partners:
                partner.check()
        except BaseException as error:
            self.abort(error)
        return self._partners

    def __enter__(self) -> Coupling:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        """Shut the coupling down after a run that ended normally, abort it
        after an exception (shutting down would wait forever for the other
        processes)."""
        if exc_type is None:
            self._coupler.log("finalising coupling")
            self._coupler.finalise()
        else:
            self.abort(exc_value)
        return False

    def abort(self, error: BaseException) -> NoReturn:
        """Log `error` with its traceback, then abort the whole coupled run.

        Also for errors the model raises outside the `with` block once the
        coupling exists (e.g. while reading its input).
        """
        _logger.error("aborting the coupled run", exc_info=error)
        sys.stdout.flush()
        sys.stderr.flush()
        self._coupler.abort(error)
