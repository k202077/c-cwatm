# -------------------------------------------------------------------------
# Name:        coupler
# Purpose:     Selects C-CWatM's coupling library at run time
#
# Created:     2026
# -------------------------------------------------------------------------
"""Selects C-CWatM's coupler at run time.

The contract is `coupler_base.Coupler`; this module knows the implementations
by name and creates the one a run asks for. Only the module of that
implementation is imported, so a run with OASIS never loads YAC and vice
versa.
"""

from __future__ import annotations

import importlib

from cwatm.coupling.coupler_base import Coupler, CouplingError

IMPLEMENTATIONS = {
    "yac": ("cwatm.coupling.coupler_yac", "CouplerYac"),
    "oasis": ("cwatm.coupling.coupler_oasis", "CouplerOasis"),
}


def create(coupler_name: str, comp_name: str,
           config_filename: str | None) -> Coupler:
    """Bring up the coupling library `coupler_name` names, for one component.

    `config_filename` is the run-time coupling configuration (YAC: YAML file;
    OASIS reads its `namcouple` from the working directory and ignores it).
    """
    if coupler_name not in IMPLEMENTATIONS:
        raise CouplingError(
            f"[{comp_name}] no coupling library called '{coupler_name}' is "
            f"available; choose one of {sorted(IMPLEMENTATIONS)}")
    module_name, class_name = IMPLEMENTATIONS[coupler_name]
    implementation = getattr(importlib.import_module(module_name), class_name)
    return implementation(comp_name, config_filename)
