#!/usr/bin/env python3
# -------------------------------------------------------------------------
# Name:        run_yac_forcing
# Purpose:     Offline land surface forcing for testing C-CWatM's YAC
#              coupling: reads daily forcing from netCDF files on a regular
#              longitude-latitude grid and sends it to C-CWatM via YAC
#
# Created:     2026
# -------------------------------------------------------------------------
"""Offline land surface forcing component for testing C-CWatM's YAC coupling.

Plays the role ICON-Land (via its ComIn plugin) has in the coupled system:
it offers, once per day, the fields

    surface_runoff, groundwater_recharge, open_water_evaporation,
    rootzone_soil_moisture

and optionally receives `irrigation` back. The values are read from daily
netCDF files on a regular longitude-latitude grid (e.g. the files C-CWatM reads
itself with coupl_flag = no_coupl), and sent unchanged: units are converted on
the C-CWatM side, as for file input. Which C-CWatM field each is coupled to is
the business of the YAC configuration file.

Like the diagnostic component of YAC's coupling_layer example, this test tool
is nothing but coupling and therefore uses `yac` directly instead of a
coupling layer.

Run together with C-CWatM, e.g.:

    srun --multi-prog prog.conf     # 0: python run_cwatm.py settings.ini
                                    # 1: python run_yac_forcing.py ...

Compute-then-exchange: the forcing of day d is put at the end of day d (YAC
lag 1), C-CWatM's irrigation of day d is received after that.
"""

import argparse
import datetime
import sys

import numpy as np
import xarray as xr

import yac

COMP_NAME = "land_forcing"
GRID_NAME = "land_forcing_grid"
FIELDS = ("surface_runoff", "groundwater_recharge", "open_water_evaporation",
          "rootzone_soil_moisture")
FIELD_IRRIGATION = "irrigation"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True,
                        help="YAC coupling configuration (YAML)")
    parser.add_argument("--start", required=True,
                        type=datetime.date.fromisoformat,
                        help="first day (YYYY-MM-DD), as C-CWatM's StepStart")
    parser.add_argument("--days", required=True, type=int,
                        help="number of days, as C-CWatM's run")
    for field in FIELDS:
        parser.add_argument(f"--{field.replace('_', '-')}", required=True,
                            metavar="FILE:VARIABLE",
                            help=f"daily input for {field}")
    parser.add_argument("--irrigation-out", metavar="FILE",
                        help="receive irrigation and write it to this file")
    return parser.parse_args(argv)


class DailyInput:
    """One variable of a daily netCDF file on a regular lon-lat grid."""

    def __init__(self, spec):
        filename, _, variable = spec.rpartition(":")
        self.ds = xr.open_dataset(filename)
        self.var = self.ds[variable]
        self.lon = self.ds["lon"].values
        self.lat = self.ds["lat"].values

    def day(self, date):
        """The values of `date` in coupling order (south to north rows)."""
        values = self.var.sel(time=np.datetime64(date), method="nearest")
        found = values["time"].values.astype("datetime64[D]")
        if found != np.datetime64(date, "D"):
            raise RuntimeError(f"{self.var.name}: no data for {date}")
        data = values.values.astype(np.float64)
        if self.lat[0] > self.lat[-1]:
            data = data[::-1]
        return data.ravel()


def regular_vertices(centres):
    """Cell edges of a regular axis given by its (ascending) centres."""
    step = (centres[-1] - centres[0]) / (len(centres) - 1)
    return centres[0] - 0.5 * step + step * np.arange(len(centres) + 1)


def main(argv=None):
    args = parse_args(argv)
    inputs = {field: DailyInput(getattr(args, field))
              for field in FIELDS}
    ref = inputs[FIELDS[0]]
    for field, inp in inputs.items():
        if inp.lon.shape != ref.lon.shape or inp.lat.shape != ref.lat.shape \
                or not np.allclose(inp.lon, ref.lon) \
                or not np.allclose(inp.lat, ref.lat):
            raise RuntimeError(f"{field}: grid differs from {FIELDS[0]}")

    start = datetime.datetime.combine(args.start, datetime.time())
    end = start + datetime.timedelta(days=args.days)

    instance = yac.YAC()
    instance.read_config_yaml(args.config)
    comp = instance.def_comp(COMP_NAME)
    instance.def_datetime(start.isoformat(), end.isoformat())

    lon = np.sort(ref.lon)
    lat = np.sort(ref.lat)
    grid = yac.Reg2dGrid(GRID_NAME, np.radians(regular_vertices(lon)),
                         np.radians(regular_vertices(lat)),
                         cyclic=[False, False])
    points = grid.def_points(yac.Location.CELL, np.radians(lon),
                             np.radians(lat))

    fields = {}
    for field, inp in inputs.items():
        valid = np.isfinite(inp.day(args.start))
        mask = grid.def_mask(yac.Location.CELL, valid.astype(np.int32),
                             name=f"valid_{field}")
        fields[field] = yac.Field.create(
            field, comp, points, 1, "86400", yac.TimeUnit.SECOND, masks=mask)
    irrigation = None
    if args.irrigation_out:
        irrigation = yac.Field.create(
            FIELD_IRRIGATION, comp, points, 1, "86400", yac.TimeUnit.SECOND)

    instance.enddef()
    print(f"[{COMP_NAME}] grid {len(lon)} x {len(lat)}, {args.days} days "
          f"from {args.start}", flush=True)

    received = []
    buffer = np.zeros((1, len(lon) * len(lat)))
    for day in range(args.days):
        date = args.start + datetime.timedelta(days=day)
        for field, inp in inputs.items():
            values = np.nan_to_num(inp.day(date), nan=0.0)
            action = fields[field].put(values.reshape(1, -1))
            if action == yac.Action.OUT_OF_BOUND:
                raise RuntimeError(f"{field} put past the end of the run")
        if irrigation is not None:
            _, action = irrigation.get(buffer)
            received.append(buffer[0].reshape(len(lat), len(lon)).copy())
        print(f"[{COMP_NAME}] {date} sent", flush=True)

    if irrigation is not None:
        times = [np.datetime64(args.start + datetime.timedelta(days=d))
                 for d in range(args.days)]
        xr.Dataset(
            {FIELD_IRRIGATION: (("time", "lat", "lon"), np.array(received),
                                {"units": "m day-1"})},
            coords={"time": times, "lat": lat, "lon": lon},
        ).to_netcdf(args.irrigation_out)

    instance.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
