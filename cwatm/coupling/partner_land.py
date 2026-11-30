# -------------------------------------------------------------------------
# Name:        land partner
# Purpose:     Everything C-CWatM exchanges with the land surface model that
#              forces it
#
# Created:     2026
# -------------------------------------------------------------------------
"""Everything C-CWatM exchanges with the land surface model that forces it.

The partner-specific coupling module for the land surface: ICON-Land (through
its ComIn plugin), Remo, or an offline forcing component. It does not name the
partner: which component provides a field is the coupling configuration's
business (YAC YAML file, OASIS namcouple), so the same module serves every one
of them.

To the model it is a way to receive the daily forcing at a day of the model's
own clock, already converted to C-CWatM's units and compressed to its
catchment cells, and to send back the irrigation water consumed on that day.

Field names keep those of the former OASIS interface (`ccwatm_recv_*`,
`ccwatm_send_IrrConsumpt`), so existing namcouple files remain valid.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from cwatm.coupling.coupler_base import Direction
from cwatm.coupling.partner_base import Partner, Setup

FIELD_RUNOFF = "ccwatm_recv_runoff"
FIELD_GW_RECHARGE = "ccwatm_recv_gwRecharge"
FIELD_EWREF = "ccwatm_recv_EWRef"
FIELD_ROOTZONE_SM = "ccwatm_recv_rootzoneSM"
FIELD_IRRIGATION = "ccwatm_send_IrrConsumpt"


@dataclass(frozen=True)
class LandConfig:
    """How C-CWatM is coupled to the land surface; settings of the model."""

    #: Whether groundwater recharge is received (else derived from runoff)
    with_gw_recharge: bool = True
    #: Whether the irrigation water consumption is sent back
    send_irrigation: bool = False
    #: Factors from the partner's units to C-CWatM's: runoff, recharge and
    #: open-water evaporation to m per day, root-zone soil moisture to the
    #: relative saturation (0-1)
    conv_runoff: float = 1.0
    conv_gw_recharge: float = 1.0
    conv_ewref: float = 1.0
    conv_rootzone_sm: float = 1.0


@dataclass(frozen=True)
class LandForcing:
    """The forcing of one model day, compressed to the catchment cells."""

    #: Whether new data arrived for this day
    received: bool
    #: Surface runoff in m day-1 (>= 0)
    runoff: np.ndarray
    #: Groundwater recharge in m day-1 (>= 0), None if not received
    gw_recharge: np.ndarray | None
    #: Open-water (reference) evaporation in m day-1
    ewref: np.ndarray
    #: Root-zone soil moisture as relative saturation (>= 0)
    rootzone_sm: np.ndarray


class LandSurface(Partner):
    """The land surface model, as C-CWatM is coupled to it."""

    def __init__(self, coupler, config: LandConfig):
        super().__init__(coupler)
        self.config = config

    def define(self, setup: Setup) -> None:
        coupler = self.coupler
        cfg = self.config
        self._grid = setup.grid

        def define(name, metadata, direction=Direction.TARGET):
            return coupler.def_field(name, setup.timestep, metadata, direction)

        self._received = {
            FIELD_RUNOFF: define(
                FIELD_RUNOFF,
                "standard_name: surface_runoff_flux\n"
                f"units: m day-1 after scaling by {cfg.conv_runoff}"),
            FIELD_EWREF: define(
                FIELD_EWREF,
                "long_name: open water evaporation (reference)\n"
                f"units: m day-1 after scaling by {cfg.conv_ewref}"),
            FIELD_ROOTZONE_SM: define(
                FIELD_ROOTZONE_SM,
                "long_name: root zone soil moisture relative to saturation\n"
                f"units: 1 after scaling by {cfg.conv_rootzone_sm}"),
        }
        if cfg.with_gw_recharge:
            self._received[FIELD_GW_RECHARGE] = define(
                FIELD_GW_RECHARGE,
                "long_name: groundwater recharge\n"
                f"units: m day-1 after scaling by {cfg.conv_gw_recharge}")
        # the receive buffers, in coupling order over the whole rectangle
        self._buffers = {name: np.zeros(setup.grid.num_cells)
                         for name in self._received}

        self._irrigation = None
        if cfg.send_irrigation:
            self._irrigation = define(
                FIELD_IRRIGATION,
                "long_name: irrigation water consumption, grid-cell mean\n"
                "units: m day-1",
                Direction.SOURCE)

    def define_after_sync(self, setup: Setup) -> None:
        """Nothing depends on other components' definitions."""

    def check(self) -> None:
        coupler = self.coupler
        for name, field in self._received.items():
            coupler.require_target(field, name)
        if self._irrigation is not None:
            coupler.warn_if_not_source(self._irrigation)
        coupler.log("land surface forcing is coupled: "
                    + ", ".join(self._received))

    @property
    def sends_irrigation(self) -> bool:
        return self._irrigation is not None

    def receive(self, when: datetime) -> LandForcing:
        """The forcing of the model day ending at `when`.

        C-CWatM exchanges after the partner has completed the day
        (compute-then-exchange, lag 1 in a YAC configuration), so an exchange
        is labelled with the end of the day it belongs to. Raises
        `CouplingError` if the coupled system labels the exchange with
        another time: then the lag or coupling period in the coupling
        configuration disagrees with the daily time step.
        """
        coupler = self.coupler
        cfg = self.config
        exchange_time = coupler.field_datetime(self._received[FIELD_RUNOFF])
        if exchange_time != when:
            raise coupler.error(
                f"{FIELD_RUNOFF} is exchanged for {exchange_time.isoformat()} "
                f"where C-CWatM is at {when.isoformat()}; the lag or coupling "
                "period of the couple disagrees with the daily time step")

        received = True
        for name, field in self._received.items():
            received &= coupler.get(field, self._buffers[name])

        def model(name, factor):
            return self._grid.to_model(self._buffers[name]) * factor

        gw_recharge = None
        if cfg.with_gw_recharge:
            gw_recharge = np.maximum(
                0., model(FIELD_GW_RECHARGE, cfg.conv_gw_recharge))
        return LandForcing(
            received=received,
            runoff=np.maximum(0., model(FIELD_RUNOFF, cfg.conv_runoff)),
            gw_recharge=gw_recharge,
            ewref=model(FIELD_EWREF, cfg.conv_ewref),
            rootzone_sm=np.maximum(
                0., model(FIELD_ROOTZONE_SM, cfg.conv_rootzone_sm)))

    def send_irrigation(self, consumption: np.ndarray) -> None:
        """Send the irrigation water consumed on the day just computed.

        `consumption` in m day-1 as grid-cell mean, compressed to the
        catchment cells.
        """
        self.coupler.put(self._irrigation,
                         self._grid.from_model(consumption, fill_value=0.0))
