# -------------------------------------------------------------------------
# Name:        model coupling
# Purpose:     Translates C-CWatM's settings and state into the terms of
#              its coupling layer (cwatm.coupling)
#
# Created:     2026
# -------------------------------------------------------------------------
"""C-CWatM's side of its coupling layer.

The settings file selects the coupling in section [COUPLING]:

* ``coupl_flag``: the coupling library, ``no_coupl`` (no coupling at all),
  ``yac_coupl`` or ``oasis_coupl``
* ``coupling_config``: the run-time coupling configuration (YAC: YAML file;
  OASIS: ``namcouple`` in the working directory, key optional)

and, per partner, whether the run is coupled to it (only with a library; at
least one partner then):

* ``coupl_land``: the forcing is received from a land surface model instead
  of read from files; ``True`` (default with a library) or ``False``
* ``coupl_irri`` (land partner only): ``no_irri`` (default), ``send_irri``
  (send ``act_totalIrrConsumption``, grid-cell mean) or ``send_irri_frac``
  (send the consumption per irrigated area, ``act_irrConsumption[2] + [3]``)

Unit conversion of the received forcing uses the factors of section [METEO]
(``runoff_conversion``, ``groundwater_conversion``, ``evaporation_conversion``,
``soilwater_conversion``). With ``OWE_meth = OWE`` open-water evaporation is
received; with ``OWE_meth = T`` the air temperature is received (plus
``Temp_offset`` to degree Celsius) and evaporation follows from Hamon, as for
file input.

This module is the only place of the model that knows the coupling layer's
classes; the hydrological modules see plain arrays.
"""

from __future__ import annotations

import datetime

from cwatm.management_modules.data_handling import (
    apply_bias_correction, checkOption)
from cwatm.management_modules.globals import (
    binding, dateVar, maskinfo, maskmapAttr)
from cwatm.management_modules.messages import CWATMError

COMP_NAME = "ccwatm"

_COUPLER_OF_FLAG = {"no_coupl": None, "yac_coupl": "yac",
                    "oasis_coupl": "oasis"}
_IRRIGATION_MODES = ("no_irri", "send_irri", "send_irri_frac")


def _setting(key: str, default: str | None = None) -> str | None:
    value = binding.get(key, default)
    return value.strip() if isinstance(value, str) else value


def coupler_name() -> str | None:
    """The coupling library the settings select, None for no coupling."""
    flag = _setting("coupl_flag", "no_coupl")
    if flag not in _COUPLER_OF_FLAG:
        raise CWATMError(
            f"Error: coupl_flag = {flag} is unknown; use one of "
            f"{', '.join(_COUPLER_OF_FLAG)}")
    return _COUPLER_OF_FLAG[flag]


def _partner_flag(key: str) -> bool:
    """Whether the run is coupled to the partner switched by `key`.

    Default: coupled if a coupling library is selected.
    """
    library = coupler_name()
    value = _setting(key)
    if value is None or value == "":
        return library is not None
    if value.lower() not in ("true", "false"):
        raise CWATMError(f"Error: {key} = {value} must be True or False")
    coupled = value.lower() == "true"
    if coupled and library is None:
        raise CWATMError(f"Error: {key} = True needs a coupling library "
                         "(coupl_flag = yac_coupl or oasis_coupl)")
    return coupled


def land_is_coupled() -> bool:
    """Whether the forcing is received from a coupled land surface model
    (instead of read from files)."""
    return _partner_flag("coupl_land")


def irrigation_mode() -> str:
    mode = _setting("coupl_irri", "no_irri")
    if mode not in _IRRIGATION_MODES:
        raise CWATMError(
            f"Error: coupl_irri = {mode} is unknown; use one of "
            f"{', '.join(_IRRIGATION_MODES)}")
    return mode


def _land_config():
    from cwatm.coupling import LandConfig

    def factor(key):
        try:
            return float(_setting(key))
        except (TypeError, ValueError):
            raise CWATMError(f"Error: [METEO] {key} must be a number "
                             "when the forcing is coupled")

    use_gw = _setting("use_GWrecharge", "True").lower() == "true"
    owe_meth = _setting("OWE_meth", "OWE")
    if owe_meth not in ("OWE", "T"):
        raise CWATMError("Error: with coupling, OWE_meth must be OWE (open water "
                         "evaporation received) or T (air temperature received, "
                         "evaporation from Hamon)")
    return LandConfig(
        with_gw_recharge=use_gw,
        send_irrigation=irrigation_mode() != "no_irri",
        open_water="evaporation" if owe_meth == "OWE" else "temperature",
        temperature_offset=factor("Temp_offset") if owe_meth == "T" else 0.0,
        conv_runoff=factor("runoff_conversion"),
        conv_gw_recharge=factor("groundwater_conversion") if use_gw else 1.0,
        conv_ewref=factor("evaporation_conversion") if owe_meth == "OWE" else 1.0,
        conv_rootzone_sm=factor("soilwater_conversion"))


def create_coupling():
    """Bring the coupling up and register the component, or None.

    Called as early as possible during the model's initialisation: the
    coupled partner waits for it.
    """
    name = coupler_name()
    land = land_is_coupled()
    if name is None:
        return None
    if irrigation_mode() != "no_irri":
        if not land:
            raise CWATMError("Error: coupl_irri needs the land surface "
                             "coupling (coupl_land = True)")
        if not checkOption("includeIrrigation"):
            raise CWATMError("Error: coupl_irri needs includeIrrigation = True")
    from cwatm.coupling import Coupling, CouplingConfig
    config = CouplingConfig(land=_land_config() if land else None)
    if not config.present():
        raise CWATMError(f"Error: coupl_flag = {_setting('coupl_flag')} but "
                         "no partner is coupled (coupl_land = False)")
    return Coupling(name, COMP_NAME, _setting("coupling_config"), config)


def run_period() -> tuple[datetime.datetime, datetime.datetime]:
    """Start of the first and end of the last model day."""
    first = dateVar["dateBegin"] + datetime.timedelta(
        days=dateVar["intStart"] - 1)
    end = dateVar["dateBegin"] + datetime.timedelta(days=dateVar["intEnd"])
    return first, end


def setup_coupling(coupling):
    """Describe grid and run period and end the definition phase.

    Needs the mask (after `loadsetclone`). Returns the partners.
    """
    from cwatm.coupling import RegularGrid
    grid = RegularGrid.from_mask_attributes(
        maskmapAttr["x"], maskmapAttr["y"], maskmapAttr["cell"],
        maskmapAttr["col"], maskmapAttr["row"], maskinfo["mask"])
    start, end = run_period()
    return coupling.setup(grid, start, end, datetime.timedelta(days=1))


def receive_forcing(model) -> None:
    """Receive the forcing of the current day into the model variables, if
    the land surface is coupled."""
    land = model.coupling_partners.land
    if land is None:
        return
    var = model.var
    # exchanges are labelled with the end of the model day (see LandSurface)
    end_of_day = dateVar["currDate"] + datetime.timedelta(days=1)
    forcing = land.receive(end_of_day)
    var.runoff = forcing.runoff
    if forcing.ewref is not None:
        var.EWRef = forcing.ewref
    else:
        # same open-water evaporation as for temperature read from files
        from cwatm.hydrological_modules.readmeteo import ewref_from_temperature
        var.EWRef = ewref_from_temperature(forcing.air_temperature)
    var.rootzoneSM = forcing.rootzone_sm
    if forcing.gw_recharge is not None:
        var.sum_gwRecharge = forcing.gw_recharge
    else:
        var.sum_gwRecharge = var.runoff * var.GWscale
    # as for forcing read from files (readmeteo.dynamic)
    if checkOption("bias_correct_runoff"):
        var.runoff = apply_bias_correction(
            var.runoff, var.quantile_bounds, var.correction_factors)


def send_irrigation(model) -> None:
    """Send the irrigation water consumed on the current day, if configured.

    After the water demand module has run.
    """
    land = model.coupling_partners.land
    if land is None or not land.sends_irrigation:
        return
    var = model.var
    if irrigation_mode() == "send_irri":
        consumption = var.act_totalIrrConsumption
    else:
        consumption = var.act_irrConsumption[2] + var.act_irrConsumption[3]
    land.send_irrigation(consumption)
