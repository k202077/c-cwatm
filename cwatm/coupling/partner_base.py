# -------------------------------------------------------------------------
# Name:        partner base
# Purpose:     What a partner-specific coupling module is to C-CWatM
#
# Created:     2026
# -------------------------------------------------------------------------
"""What a partner-specific coupling module is to C-CWatM.

A partner is an object with one method per stage of the coupling's start.
`coupling.Coupling` calls each stage on every partner of the run, in order.
Two points separate the stages: the synchronisation of definitions and the
end of the definition phase. Adding a partner is adding a class and an entry
in `coupling.Partners`; the basic module does not learn its field names.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from datetime import timedelta

from cwatm.coupling.coupler_base import Coupler
from cwatm.coupling.grid import RegularGrid


@dataclass(frozen=True)
class Setup:
    """What the model describes about itself at setup, for every partner."""

    #: The grid of the model
    grid: RegularGrid
    #: The time step of the model (one day)
    timestep: timedelta


class Partner(abc.ABC):
    """A coupling partner of C-CWatM. It holds the handles of its fields."""

    def __init__(self, coupler: Coupler):
        self.coupler = coupler

    @abc.abstractmethod
    def define(self, setup: Setup) -> None:
        """Before the synchronisation: definitions that depend on nothing
        defined elsewhere."""

    @abc.abstractmethod
    def define_after_sync(self, setup: Setup) -> None:
        """After the synchronisation: definitions derived from what other
        components defined."""

    @abc.abstractmethod
    def check(self) -> None:
        """After the definition phase: checks that need the role of a field."""
