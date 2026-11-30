# -------------------------------------------------------------------------
# Name:        ccwatm_comin_plugin
# Purpose:     ICON side of the coupling between ICON-Land (JSBACH) and
#              C-CWatM: a ComIn plugin (Python, via ComIn's python_adapter)
#
# Created:     2026
# -------------------------------------------------------------------------
"""ComIn plugin coupling ICON-Land (JSBACH) to C-CWatM via YAC.

ICON itself is not modified. The plugin registers a YAC component of its own
(default name ``icon_land``) on ICON's processes and ICON's YAC instance, and
defines its fields on ICON's grid ``icon_atmos_grid`` (points
``cell_centers``), restricted to cells with land.

Sent every time step (YAC averages them to the coupling period configured in
the YAML file; units kg m-2 s-1 per m2 of land, unless stated otherwise):

=========================  ==================================================
field                      ICON variable (default, see --help)
=========================  ==================================================
surface_runoff             hydro_runoff_box
groundwater_recharge       hydro_drainage_box (drainage from the soil column)
open_water_evaporation     -hydro_evapopot_box (potential evaporation, upward
                           positive)
rootzone_soil_moisture     hydro_wtr_rootzone_rel_box (relative saturation, 1)
air_temperature            tas (2 m air temperature, K)
=========================  ==================================================

Which of them are used is the YAML configuration's choice. In the sprint setup
C-CWatM derives open-water evaporation from air_temperature (Hamon), because
JSBACH's potential evaporation is far above open-water evaporation over dry
land (about 25 mm/day over the Indus in January).

Received (option ``--irrigation``): ``irrigation``, the irrigation water
consumed by C-CWatM, in m day-1 as mean over the ICON cell. It is applied
during the following coupling period as additional liquid precipitation on the
land part of the cell: added to ``prlr`` after the microphysics (where JSBACH
takes its rain from) and removed again after the physics, so that ``prlr``
keeps its meaning outside the physics.

Exchange pattern: ICON computes, then exchanges; at the end of every step
the fields are put, then the irrigation is received. At the end of day d ICON
therefore puts the mean forcing of day d; C-CWatM receives it, computes day d
and returns its irrigation, which ICON applies on day d+1. Lag 1 on both sides
in the YAML configuration: exchanges are labelled with the end of the day.

ICON must run with YAC initialised and its coupling entry points active,
e.g. ``coupling_mode_nml: coupled_to_output = .TRUE.``, and be linked so that
the YAC Python module uses ICON's YAC (yac_* exported from the binary).

Usage in NAMELIST_atm::

    &comin_plugin_nml
      name           = "ccwatm"
      plugin_library = "libpython_adapter.so"
      options        = "/path/to/ccwatm_comin_plugin.py --irrigation"
    /
"""

import argparse
import sys

import numpy as np

import comin
from yac import YAC, Action, Field, Location, TimeUnit

ICON_GRID = "icon_atmos_grid"
ICON_POINTS = "cell_centers"
SECONDS_PER_DAY = 86400.0
WATER_DENSITY = 1000.0  # kg m-3

FIELD_IRRIGATION = "irrigation"

# field name -> (option, default ICON variable, sign, metadata)
EXPORTS = {
    "surface_runoff": (
        "runoff", "hydro_runoff_box", 1.0,
        "standard_name: surface_runoff_flux\nunits: kg m-2 s-1\n"
        "comment: per m2 of land"),
    "groundwater_recharge": (
        "drainage", "hydro_drainage_box", 1.0,
        "long_name: drainage from the soil column\nunits: kg m-2 s-1\n"
        "comment: per m2 of land"),
    "open_water_evaporation": (
        "evaporation", "hydro_evapopot_box", -1.0,
        "long_name: potential evaporation, upward positive\n"
        "units: kg m-2 s-1\ncomment: per m2 of land"),
    "rootzone_soil_moisture": (
        "soil_moisture", "hydro_wtr_rootzone_rel_box", 1.0,
        "long_name: root zone soil moisture relative to saturation\n"
        "units: 1"),
    "air_temperature": (
        "temperature", "tas", 1.0,
        "standard_name: air_temperature\nunits: K\n"
        "comment: 2 m, from which C-CWatM may derive open-water evaporation"),
}


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="ccwatm_comin_plugin",
        description="Couples ICON-Land to C-CWatM via YAC")
    parser.add_argument("--component", default="icon_land",
                        help="YAC component name of the plugin")
    parser.add_argument("--irrigation", action="store_true",
                        help="receive irrigation from C-CWatM and apply it")
    parser.add_argument("--land-fraction", default="sftlf",
                        help="ICON variable with the land area fraction")
    parser.add_argument("--precipitation", default="prlr",
                        help="ICON variable the irrigation is added to")
    for field, (option, default, _, _) in EXPORTS.items():
        parser.add_argument(f"--{option.replace('_', '-')}", default=default,
                            help=f"ICON variable sent as {field}")
    parser.add_argument("--list-variables", action="store_true",
                        help="print the variables ComIn exposes and stop")
    return parser.parse_args(argv)


ARGS = parse_args(comin.current_get_plugin_info().args)
RANK = comin.parallel_get_host_mpi_rank()
JG = 1


def log(message):
    if RANK == 0:
        print(f"[ccwatm_comin_plugin] {message}", flush=True)


class PluginError(RuntimeError):
    """The coupling cannot run as configured; python_adapter ends ICON."""


def fail(message):
    raise PluginError(f"ccwatm_comin_plugin: {message}")


def as_2d(variable):
    """A (nproma, nblks) view of a 2-D ICON variable, or of the (single)
    level of a 3-D one such as tas."""
    array = variable.to_3d
    if comin.COMIN_DIM_SEMANTICS_LEVEL in variable.dim_semantics:
        if array.shape[1] != 1:
            fail(f"{variable.descriptor[0]} has {array.shape[1]} levels, "
                 "a single one is expected")
        return array[:, 0, :]
    while array.ndim > 2:
        array = array[..., 0]
    return array


def to_cells(variable, num_cells):
    """The values of a 2-D variable in ICON's local cell order."""
    return np.ravel(as_2d(variable), order="F")[:num_cells]


if ARGS.list_variables:
    if RANK == 0:
        for name, jg in sorted(comin.var_list()):
            print(f"[ccwatm_comin_plugin] variable {name} (domain {jg})")
    fail("--list-variables given: stopping after listing the variables")

GLOBAL = comin.descrdata_get_global()
if GLOBAL.yac_instance_id == -1:
    fail("ICON runs without YAC; enable coupling, e.g. "
         "coupling_mode_nml: coupled_to_output = .TRUE.")
DOMAIN = comin.descrdata_get_domain(JG)
NUM_CELLS = DOMAIN.cells.ncells

# Registered now: the plugin's primary constructor runs after ICON has
# initialised YAC and before ICON defines its components.
YAC_INSTANCE = YAC.from_id(GLOBAL.yac_instance_id)
COMPONENT = YAC_INSTANCE.predef_comp(ARGS.component)


class State:
    """What the plugin keeps between entry points."""

    variables = {}
    land_fraction = None
    precipitation = None
    land = None
    fields = {}
    irrigation_field = None
    irrigation_rate = None  # kg m-2 s-1 per m2 of land, local cells
    irrigation_added = False
    buffer = None


@comin.EP_SECONDARY_CONSTRUCTOR
def secondary_constructor():
    names = [n for n, _ in comin.var_list()]

    def get(name, entry_points, flag):
        if name not in names:
            close = sorted(n for n in names if n.split("_")[0] ==
                           name.split("_")[0])[:40]
            fail(f"ICON exposes no variable '{name}'; similar: {close}")
        return comin.var_get(entry_points, (name, JG), flag)

    for field, (option, _, _, _) in EXPORTS.items():
        State.variables[field] = get(
            getattr(ARGS, option), [comin.EP_ATM_TIMELOOP_END],
            comin.COMIN_FLAG_READ)
    State.land_fraction = get(
        ARGS.land_fraction,
        [comin.EP_ATM_CPL_DEFCOMP_AFTER, comin.EP_ATM_TIMELOOP_END],
        comin.COMIN_FLAG_READ)
    if ARGS.irrigation:
        State.precipitation = get(
            ARGS.precipitation,
            [comin.EP_ATM_MICROPHYSICS_AFTER, comin.EP_ATM_PHYSICS_AFTER],
            comin.COMIN_FLAG_READ | comin.COMIN_FLAG_WRITE)
    log("sending " + ", ".join(
        f"{f} <- {getattr(ARGS, o)}" for f, (o, _, _, _) in EXPORTS.items())
        + (f"; irrigation -> {ARGS.precipitation}" if ARGS.irrigation
           else "; irrigation not coupled"))


@comin.EP_ATM_CPL_DEFCOMP_AFTER
def define_fields():
    timestep = comin.descrdata_get_timesteplength(JG)
    if timestep != int(timestep):
        fail(f"time step {timestep} s is not a whole number of seconds")
    timestep = str(int(timestep))

    State.land = to_cells(State.land_fraction, NUM_CELLS) > 0.0
    grid = YAC_INSTANCE.get_grid(ICON_GRID)
    points = grid.get_points(Location.CELL, ICON_POINTS)
    if points.size != NUM_CELLS:
        fail(f"{ICON_GRID} has {points.size} cells, domain 1 {NUM_CELLS}; "
             "only a single domain is supported")
    land_mask = grid.def_mask(Location.CELL, State.land.astype(np.int32),
                              name=f"{ARGS.component}_land")

    for field, (_, _, _, metadata) in EXPORTS.items():
        State.fields[field] = Field.create(
            field, COMPONENT, points, 1, timestep, TimeUnit.SECOND,
            masks=land_mask)
        YAC_INSTANCE.def_field_metadata(
            ARGS.component, ICON_GRID, field, metadata.encode())
    if ARGS.irrigation:
        State.irrigation_field = Field.create(
            FIELD_IRRIGATION, COMPONENT, points, 1, timestep,
            TimeUnit.SECOND, masks=land_mask)
        YAC_INSTANCE.def_field_metadata(
            ARGS.component, ICON_GRID, FIELD_IRRIGATION,
            b"long_name: irrigation water consumption, grid-cell mean\n"
            b"units: m day-1")
        State.irrigation_rate = np.zeros(NUM_CELLS)
        State.buffer = np.zeros((1, NUM_CELLS))
    log(f"component {ARGS.component}: fields on {ICON_GRID} "
        f"({int(State.land.sum())} land cells on rank 0), time step "
        f"{timestep} s")


@comin.EP_ATM_TIMELOOP_END
def exchange():
    for field, (_, _, sign, _) in EXPORTS.items():
        values = sign * to_cells(State.variables[field], NUM_CELLS)
        values = np.where(State.land, values, 0.0)
        action = State.fields[field].put(values.reshape(1, -1))
        if action == Action.OUT_OF_BOUND:
            fail(f"{field} put past the end of the coupled run")

    if State.irrigation_field is None:
        return
    _, action = State.irrigation_field.get(State.buffer)
    if action in (Action.COUPLING, Action.GET_FOR_RESTART):
        land_fraction = to_cells(State.land_fraction, NUM_CELLS)
        cell_mean = np.maximum(State.buffer[0], 0.0)  # m day-1
        with np.errstate(divide="ignore", invalid="ignore"):
            per_land = np.where(State.land, cell_mean / land_fraction, 0.0)
        State.irrigation_rate = per_land * WATER_DENSITY / SECONDS_PER_DAY
        if per_land.max() > 0.0:
            print(f"[ccwatm_comin_plugin] {comin.current_get_datetime()}: "
                  f"irrigation on {np.count_nonzero(per_land)} cells of rank "
                  f"{RANK}, max {per_land.max() * 1000.0:.3f} mm/day per land "
                  "area", flush=True)


@comin.EP_ATM_MICROPHYSICS_AFTER
def add_irrigation():
    if State.irrigation_rate is None or comin.current_get_domain_id() != JG:
        return
    precipitation = as_2d(State.precipitation)
    increment = np.zeros(precipitation.size)
    increment[:NUM_CELLS] = State.irrigation_rate
    precipitation += increment.reshape(precipitation.shape, order="F")
    State.irrigation_added = True


@comin.EP_ATM_PHYSICS_AFTER
def remove_irrigation():
    if not State.irrigation_added or comin.current_get_domain_id() != JG:
        return
    precipitation = as_2d(State.precipitation)
    increment = np.zeros(precipitation.size)
    increment[:NUM_CELLS] = State.irrigation_rate
    precipitation -= increment.reshape(precipitation.shape, order="F")
    State.irrigation_added = False
