"""Inventory native regional-ocean checkpoints and grid history with exact FVCOM clocks."""
import argparse
import csv
from datetime import timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from lake_physics import clocks, sha, utc


def array(variable, index=slice(None)):
    return np.ma.asarray(variable[index], dtype=np.float64).filled(np.nan)


def inspect_geometry(ref):
    area = array(ref["art1"])
    depth = array(ref["h"])
    sigma = array(ref["siglev"])
    if sigma.ndim == 1:
        sigma = np.broadcast_to(sigma[:, None], (len(sigma), len(depth)))
    fraction = -np.diff(sigma, axis=0)
    triangles = np.asarray(ref["nv"][:], dtype=np.int64).T-1
    if (len(area)!=len(depth) or triangles.shape[1]!=3 or triangles.min()<0 or triangles.max()>=len(depth)
        or not np.all(np.isfinite(area) & (area > 0)) or not np.all(np.isfinite(depth) & (depth > 0))
        or not np.all(fraction > 0) or not np.allclose(fraction.sum(axis=0),1,atol=2e-6)):
        raise ValueError("Invalid native volume geometry")
    depths = depth[triangles]
    ratios = np.abs(depths-np.roll(depths,1,axis=1))/(depths+np.roll(depths,1,axis=1))
    return area,depth,fraction,ratios.max(axis=1)


def inventory(file, i, geom):
    area,depth,fraction,rx = geom
    masks = []
    for field in ("wet_nodes","wet_cells"):
        wet = array(file[field],i)
        if not np.isin(wet,[0,1]).all() or not wet.any():
            raise ValueError(f"Invalid {field} in {file.filepath()}")
        masks.append(wet.astype(bool))
    wet, we = masks
    eta = array(file["zeta"],i)[wet]
    water = depth[wet]+eta
    if not np.all(np.isfinite(water) & (water>0)):
        raise ValueError("Invalid wet total depth")
    layer_volume = fraction[:,wet]*(area[wet]*water)
    salt = array(file["salinity"],i)[:,wet]
    temp = array(file["temp"],i)[:,wet]
    speed = np.hypot(array(file["u"],i)[:,we],array(file["v"],i)[:,we])
    barotropic_speed = np.hypot(array(file["ua"],i)[we],array(file["va"],i)[we])
    if not all(np.isfinite(a).all() for a in (salt,temp,speed,barotropic_speed)):
        raise ValueError("Wet temperature, salinity or current is missing")
    if salt.min()<0:
        raise ValueError("Invalid marine tracer state")
    steep = rx[we] > 0.2
    # Arithmetic mean in tracer space with native wet volume weights.
    total = layer_volume.sum(dtype=np.float64)
    salt_inventory = np.einsum("ij,ij->",salt,layer_volume)
    temp_inventory = np.einsum("ij,ij->",temp,layer_volume)
    wet_ids = np.flatnonzero(wet)+1
    return dict(wet_nodes=int(wet.sum()),wet_cells=int(we.sum()),volume_m3=float(total),
                salt_psu_m3=float(salt_inventory),temperature_degC_m3=float(temp_inventory),
                mean_temperature_C=float(temp_inventory/total),mean_salinity=float(salt_inventory/total),
                min_temperature_C=float(temp.min()),max_temperature_C=float(temp.max()),
                min_salinity=float(salt.min()),max_salinity=float(salt.max()),
                max_speed_ms=float(speed.max()),p95_speed_ms=float(np.percentile(speed,95)),
                steep_p95_speed_ms=float(np.percentile(speed[:,steep],95)) if steep.any() else None,
                mean_eta_m=float(np.average(eta,weights=area[wet])),
                min_eta_m=float(eta.min()),min_eta_node=int(wet_ids[eta.argmin()]),
                max_eta_m=float(eta.max()),max_eta_node=int(wet_ids[eta.argmax()]),
                max_depthmean_speed_m_s=float(barotropic_speed.max()),
                max_depthmean_speed_element=int(np.flatnonzero(we)[barotropic_speed.argmax()]+1))


def inspect(args):
    start,end = utc(args.start),utc(args.end)
    seconds = (end-start).total_seconds()
    if seconds<0 or args.cadence_seconds<=0 or seconds%args.cadence_seconds:
        raise ValueError("Period must contain a whole number of cadence intervals")
    clock = [start+timedelta(seconds=i*args.cadence_seconds) for i in range(1+int(seconds/args.cadence_seconds))]
    with nc.Dataset(args.geometry) as ref:
        geom = inspect_geometry(ref)
        identity = {name:array(ref[name]) for name in ("h","lon","lat","nv","siglev")}
    rows = {}
    sources = []
    for path in args.history:
        with nc.Dataset(path) as ds:
            for name,value in identity.items():
                latlon = name in ("lon","lat")
                if (ds[name].shape != value.shape or
                    not np.allclose(array(ds[name]),value,atol=(3e-5 if latlon else 1e-6),rtol=2e-7)):
                    raise ValueError(f"History and native geometry disagree in {name}")
            for i,t in enumerate(clocks(ds)):
                if t < start or t > end:
                    continue
                if t not in clock:
                    raise ValueError(f"Off-cadence history at {t}")
                item = inventory(ds,i,geom)
                if t in rows and rows[t] != item:
                    raise ValueError(f"Conflicting history records at {t}")
                rows[t]=item
        sources.append({"path":str(path),"bytes":path.stat().st_size})
    if len(rows)!=len(clock):
        missing = next(t for t in clock if t not in rows)
        raise ValueError(f"Missing {len(clock)-len(rows)} records, beginning {missing}")
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"history.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=["utc",*rows[clock[0]]])
        writer.writeheader()
        for t in clock:
            writer.writerow({"utc":t.isoformat(),**rows[t]})
    report={"status":"passed","first_utc":clock[0].isoformat(),"final_utc":clock[-1].isoformat(),
            "records":len(rows),"cadence_seconds":args.cadence_seconds,"geometry_sha256":sha(args.geometry),
            "history_sources":sources,"wet_volume_inventory":"native ART1 * (h + zeta) * layer fraction",
            "temperature_inventory_units":"degree_C m3; multiply by the native rho*Cp to compare energy",
            "max_speed_ms":max(r["max_speed_ms"] for r in rows.values())}
    (args.output/"history_check.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry",type=Path,required=True,help="Same-run native restart or history with ART1")
    parser.add_argument("--history",nargs="+",type=Path,required=True)
    parser.add_argument("--start",required=True)
    parser.add_argument("--end",required=True)
    parser.add_argument("--cadence-seconds",required=True,type=int)
    parser.add_argument("--output",required=True,type=Path)
    print(json.dumps(inspect(parser.parse_args()),indent=2))
