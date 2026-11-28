"""Build spherical FVCOM saline COARE26Z forcing from checked regional ERA5 fields."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from surface_fluxes_core import sha256_file, write_json_atomic, write_surface_forcing_bundle


def utc_hour(text):
    utc = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if utc.utcoffset() != timedelta(0) or utc.minute or utc.second or utc.microsecond:
        raise ValueError("Expected a whole UTC hour")
    return np.datetime64(utc.astimezone(timezone.utc).replace(tzinfo=None), "h")


def source_fields(root, stack):
    health = json.loads((root / "health_check.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8-sig"))
    if not health.get("pass_all"):
        raise ValueError(f"Incomplete ERA5 source in {root}")
    records = sorted((v for v in manifest["chunks"].values() if v["state"] == "complete"),
                     key=lambda r: r["chunk"]["start"])
    datasets = []
    hashes = {}
    for row in records:
        path = root / row["output_path"]
        if sha256_file(path) != row["output_sha256"]:
            raise ValueError(f"Changed source {path.name}")
        hashes[path.name] = row["output_sha256"]
        datasets.append(stack.enter_context(xr.open_dataset(path)))
    data = xr.concat(datasets, dim="time", join="exact", combine_attrs="override")
    if np.any(np.diff(data.time.values) != np.timedelta64(1, "h")):
        raise ValueError("Discontinuous or duplicate ERA5 hourly clock")
    return data, hashes


def native_longitudes(lon):
    """Use the positive, continuous axis required by FVCOM's spherical WRF reader."""
    axis = np.mod(np.asarray(lon, dtype=float), 360.0)
    spacing = np.diff(axis)
    if axis.ndim != 1 or not len(spacing) or not np.isfinite(axis).all():
        raise ValueError("Expected a finite regional longitude axis")
    if np.any(np.abs(spacing) >= 180) or not (np.all(spacing > 0) or np.all(spacing < 0)):
        raise ValueError("Regional native WRF axis crosses the spherical longitude seam")
    return axis


def ocean_donors(mask, lat, lon, max_distance_km):
    if not np.isfinite(mask).all() or mask.min() < -1e-5 or mask.max() > 1.00001:
        raise ValueError("Invalid ERA5 land fraction")
    longitude, latitude = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    xyz = np.column_stack([(np.cos(latitude)*np.cos(longitude)).ravel(),
                           (np.cos(latitude)*np.sin(longitude)).ravel(), np.sin(latitude).ravel()])
    marine = np.flatnonzero(mask.ravel() <= 0.05)
    if not len(marine):
        raise ValueError("No open-water ERA5 cells")
    distance, nearest = cKDTree(xyz[marine]).query(xyz)
    km = 12742.0 * np.arcsin(np.minimum(1.0, distance/2))
    if km.max() > max_distance_km:
        raise ValueError(f"Marine donor exceeds distance cap ({km.max():.2f} km)")
    return np.unravel_index(marine[nearest], mask.shape), km.reshape(mask.shape)


def instantaneous_knots(hourly):
    """Keep linear meteorology unchanged at the extra accumulation knots."""
    increment = np.diff(hourly, axis=0)
    knots = np.empty((3*len(increment)+1, *hourly.shape[1:]), dtype=np.float32)
    knots[::3] = hourly
    knots[1::3] = hourly[:-1] + increment/60
    knots[2::3] = hourly[1:] - increment/60
    return knots


def interval_knots(accumulations, name):
    """Include one neighboring interval at both ends for identical restart seams."""
    if np.any(accumulations < 0):
        raise ValueError(f"Negative ERA5 {name} accumulation: {accumulations.min():g}")
    mean = accumulations.astype(np.float64) / 3600
    edge = np.minimum(mean[1:], mean[:-1])
    plateau = (3600*mean[1:-1] - 30*(edge[:-1]+edge[1:])) / 3540
    knots = np.empty((3*len(plateau)+1, *mean.shape[1:]), dtype=np.float32)
    knots[::3] = edge
    knots[1::3] = knots[2::3] = plateau
    return knots, mean[1:-1]


def verify_integral(path, name, target):
    with nc.Dataset(path) as file:
        stored = np.asarray(file[name][:], dtype=np.float64)
    actual = ((stored[:-1:3]+stored[3::3])/120 +
              59*(stored[1::3]+stored[2::3])/120)
    error = np.abs(actual-target)
    if np.any(error > 3e-7*np.maximum(target,1e-15)):
        raise ValueError(f"Hourly integral mismatch in {name}")
    return float(error.max())


def build(args):
    start, end = utc_hour(args.start), utc_hour(args.end)
    if end <= start or args.output.exists() or Path(args.case).name != args.case:
        raise ValueError("Require an increasing interval, a new destination and a case basename")
    hours = np.arange(start, end+np.timedelta64(1, "h"), np.timedelta64(1, "h"))
    n = len(hours)
    knots = np.empty(3*(n-1)+1, dtype="datetime64[m]")
    knots[::3], knots[1::3], knots[2::3] = hours, hours[:-1]+np.timedelta64(1,"m"), hours[1:]-np.timedelta64(1,"m")
    with ExitStack() as stack:
        source, hashes = source_fields(args.era5, stack)
        masks, mask_hashes = source_fields(args.mask, stack)
        lat, lon = source.latitude.values, source.longitude.values
        if not (np.array_equal(lat, masks.latitude) and np.array_equal(lon, masks.longitude)):
            raise ValueError("Mask and atmospheric grid differ")
        native_lon = native_longitudes(lon)
        land = masks.lsm.isel(time=0).values
        donors, distance = ocean_donors(land, lat, lon, args.max_donor_km)
        def values(name, t, marine=False):
            field = source[name].sel(time=t).transpose("time", "latitude", "longitude")
            if name in ("tp", "strd", "ssrd"):
                if field.attrs.get("interval_anchor") != "end" or field.attrs.get("interval_seconds") != 3600:
                    raise ValueError(f"Ambiguous interval for {name}")
            v = field.values
            return v[:, donors[0], donors[1]].reshape(v.shape) if marine else v

        instant = {name: values(name, hours, marine=name in ("sp","t2m","d2m"))
                   for name in ("u10","v10","sp","msl","t2m","d2m")}
        # The FVCOM COARE26Z caller multiplies Qsat(T,p) by RH/100.
        # Computing the ratio of saturation mixing terms recovers Qsat(Tdew,p).
        temp, dew, p = instant["t2m"]-273.15, instant["d2m"]-273.15, instant["sp"]/100.
        def qsat(celsius):
            vapor = 6.112*np.exp(17.502*celsius/(celsius+241.0))*(1.0007+3.46e-6*p)
            return .622*vapor/(p-.378*vapor)
        rh = 100*qsat(dew)/qsat(temp)
        accum_clock = np.append(hours, end+np.timedelta64(1,"h"))
        targets = {}
        flux = {}
        rain_support = getattr(args, "rain_support", "native")
        if rain_support not in ("native", "marine"):
            raise ValueError("Expected native or marine ERA5 precipitation support")
        for name in ("tp","ssrd","strd"):
            use_ocean_donor = name != "tp" or rain_support == "marine"
            flux[name], targets[name] = interval_knots(values(name, accum_clock, marine=use_ocean_donor), name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as stage:
            out = Path(stage)/"bundle"
            def write(pkg, clock, fields, units):
                bundle = write_surface_forcing_bundle(out,args.case,layout="structured",lat=lat,lon=native_lon,
                    times_utc=clock, fields=fields, units=units, packages=[pkg], wind_mode="speed",
                    heat_mode="bulk", external_wind_speed=True, file_layout="split",
                    pressure_reference="absolute", source="ERA5 hourly single levels")
                path = bundle.package_files[pkg]
                with nc.Dataset(path) as ds:
                    np.testing.assert_array_equal(ds["XLONG"][:],np.broadcast_to(native_lon,land.shape).astype("f4"))
                return path
            wind = write("wind",hours,{"eastward_wind":instant["u10"],"northward_wind":instant["v10"]},
                         {"eastward_wind":"m/s","northward_wind":"m/s"})
            pressure = write("pressure",hours,{"absolute_air_pressure":instant["msl"]},{"absolute_air_pressure":"Pa"})
            heat = write("heat",knots,{"air_temperature":instantaneous_knots(temp),
                         "relative_humidity":instantaneous_knots(rh),"absolute_air_pressure":instantaneous_knots(instant["sp"]),
                         "downward_longwave":flux["strd"],"downward_shortwave":flux["ssrd"]},
                         {"air_temperature":"C","relative_humidity":"%","absolute_air_pressure":"Pa",
                          "downward_longwave":"W/m2","downward_shortwave":"W/m2"})
            rain = write("freshwater",knots,{"precipitation":flux["tp"],"evaporation":np.zeros_like(flux["tp"])},
                         {"precipitation":"m/s","evaporation":"m/s"})
            errors = {var: verify_integral(path,var,targets[key]) for path,var,key in
                      ((heat,"short_wave","ssrd"),(heat,"long_wave","strd"),(rain,"Precipitation","tp"))}
            np.savez_compressed(out/"marine_support.npz", latitude=lat, longitude=lon, land_fraction=land,
                                donor_y=donors[0].reshape(land.shape), donor_x=donors[1].reshape(land.shape), distance_km=distance)
            write_json_atomic(out/"surface_manifest.json",{
                "schema":"fvcom_era5_ocean_bulk_v1","start":args.start,"end":args.end,
                "native_longitude_range_degrees_east":[float(native_lon.min()),float(native_lon.max())],
                "source_fields_sha256":hashes,"source_mask_sha256":mask_hashes,
                "files":{path.name:sha256_file(path) for path in (wind,pressure,heat,rain,out/"marine_support.npz")},
                "absolute_pressure_pa":{"momentum":"msl","bulk_thermodynamics":"sp"},
                "native_vapor":"Signed evaporation or condensation from runtime SST-dependent COARE26Z latent heat",
                "shortwave":"Downwelling solar irradiance, native saline albedo applied once",
                "rain_support":rain_support,"marine_donor_max_land_fraction":0.05,
                "marine_max_donor_km":float(distance.max()),"marine_replaced_count":int((land>0.05).sum()),
                "hourly_records":n,"flux_records":len(knots),"max_hourly_mean_readback_error":errors,
                "rh_min_max_percent":[float(rh.min()),float(rh.max())]})
            out.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("era5","mask","output"):
        parser.add_argument("--"+label, type=Path, required=True)
    for label in ("case","start","end"):
        parser.add_argument("--"+label, required=True)
    parser.add_argument("--max-donor-km",type=float,default=120.)
    parser.add_argument("--rain-support",choices=("native","marine"),default="native",
                        help="Use native ERA5 rainfall or the same nearest open-water donors as the heat forcing")
    build(parser.parse_args())
