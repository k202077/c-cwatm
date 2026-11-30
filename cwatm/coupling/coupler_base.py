# -------------------------------------------------------------------------
# Name:        coupler base
# Purpose:     The contract every coupling library wrapper of C-CWatM fulfils
#
# Created:     2026
# -------------------------------------------------------------------------
"""The contract every coupler of C-CWatM fulfils.

`Coupler` is C-CWatM's wrapper around a coupling library, stated once as an
abstract base class. Python refuses to create an implementation that lacks one
of the abstract methods, so a further coupling library is a further subclass
whose completeness the language checks. The implementations are
`coupler_yac.CouplerYac` and `coupler_oasis.CouplerOasis`; `coupler.create`
picks one at run time.

Field handles are opaque: whatever `def_field` returns, the caller keeps and
passes back, and never looks into. Field values are 1-D arrays over the cells
of the grid in coupling order (see `grid.RegularGrid`).

The structure follows YAC's "Coupling Interface Design" guide and its
`examples/coupling_layer` (radiation component).
"""

from __future__ import annotations

import abc
import enum
import logging
from datetime import datetime, timedelta
from typing import Any, NoReturn

import numpy as np

from cwatm.coupling.grid import RegularGrid

_logger = logging.getLogger(__name__)

Field = Any


class Direction(enum.Enum):
    """Whether C-CWatM provides or receives a field."""

    SOURCE = "source"
    TARGET = "target"


class CouplingError(Exception):
    """The coupled system cannot run as configured.

    Raised, never caught by the layer. When it leaves the construction or the
    `with` block of `Coupling`, the layer aborts the coupler, which ends every
    process of the coupled run.
    """


class Coupler(abc.ABC):
    """A coupling library, as C-CWatM uses it.

    Created once per process. The constructor brings the library up (and
    reads the coupling configuration, if the library takes one at run time);
    `def_comp` then registers the component.
    """

    def __init__(self, comp_name: str):
        self.comp_name = comp_name

    @abc.abstractmethod
    def predef_comp(self, comp_name: str) -> None:
        """Register a further component on this process. Before `def_comp`."""

    @abc.abstractmethod
    def def_comp(self) -> None:
        """Register the component of the model."""

    @property
    @abc.abstractmethod
    def rank(self) -> int:
        """Position of this process within the component. After `def_comp`."""

    @property
    @abc.abstractmethod
    def size(self) -> int:
        """Number of processes of the component."""

    @abc.abstractmethod
    def def_time(self, start: datetime, end: datetime) -> None:
        """State the period of the run: from the start of the first model
        day to the end of the last one."""

    @abc.abstractmethod
    def def_domain(self, grid_name: str, grid: RegularGrid) -> None:
        """Describe the grid (held completely by this process) and the cell
        centres every field lives on. Cells outside the modelled domain are
        never valid."""

    @abc.abstractmethod
    def sync_def(self) -> None:
        """Distribute the definitions so far, without ending the definition
        phase."""

    @abc.abstractmethod
    def field_exists(self, comp_name: str, grid_name: str,
                     field_name: str) -> bool:
        """Whether another component defines this field. After `sync_def`."""

    @abc.abstractmethod
    def field_metadata(self, comp_name: str, grid_name: str,
                       field_name: str) -> str:
        """The metadata another component attached to a field, empty if none.
        After `sync_def`."""

    @abc.abstractmethod
    def def_field(self, field_name: str, timestep: timedelta, metadata: str,
                  direction: Direction) -> Field:
        """Declare one single-level field on the cell centres of the grid.

        `direction` says whether C-CWatM sends or receives it. Libraries that
        take the roles from their configuration only use it for checks.
        """

    @abc.abstractmethod
    def enddef(self) -> None:
        """End the definition phase. Once for the layer, after every partner
        has defined its fields."""

    @abc.abstractmethod
    def field_name(self, field: Field) -> str:
        """The name a field was defined with."""

    @abc.abstractmethod
    def is_source(self, field: Field) -> bool:
        """Whether some couple takes this field. After `enddef`."""

    @abc.abstractmethod
    def is_target(self, field: Field) -> bool:
        """Whether some couple provides this field. After `enddef`."""

    @abc.abstractmethod
    def field_datetime(self, field: Field) -> datetime:
        """The model time the next exchange of this field belongs to.

        Read before the exchange it labels: every exchange advances it.
        """

    @abc.abstractmethod
    def put(self, field: Field, values: np.ndarray) -> bool:
        """Offer one field. Returns whether data left. A put past the end of
        the run raises `CouplingError`."""

    @abc.abstractmethod
    def get(self, field: Field, values: np.ndarray) -> bool:
        """Receive one field into `values` (contiguous, written in place).

        Returns whether new data arrived; `values` is untouched otherwise.
        """

    @abc.abstractmethod
    def finalise(self) -> None:
        """Shut the library down. Only after a run that ended normally."""

    @abc.abstractmethod
    def abort(self, error: BaseException) -> NoReturn:
        """End every process of the coupled run because of `error`.

        Instead of `finalise`: the other processes may be waiting for this one
        in a collective call or an exchange, and would wait forever.
        """

    # Written against the abstract methods above.

    def error(self, message: str) -> CouplingError:
        """A configuration error of this component, ready to be raised."""
        return CouplingError(f"[{self.comp_name}] configuration: {message}")

    def log(self, message: str) -> None:
        """Report something, once for the component."""
        if self.rank == 0:
            _logger.info(message)

    def warn_if_not_source(self, field: Field) -> None:
        """Log if no couple takes this field. After `enddef`."""
        if not self.is_source(field):
            self.log(f"{self.field_name(field)} is the source of no couple, "
                     "nobody receives it")

    def require_target(self, field: Field, what: str) -> None:
        """Raise unless some couple provides this field. After `enddef`."""
        if not self.is_target(field):
            raise self.error(
                f"no couple provides '{self.field_name(field)}'; C-CWatM "
                f"requires {what} from its coupling partner")
