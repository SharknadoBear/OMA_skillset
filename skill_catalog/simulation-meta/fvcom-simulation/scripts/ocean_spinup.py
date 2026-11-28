"""Compare two native ocean spin-ups at coincident model times on one mesh."""
import argparse
import csv
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from lake_physics import clocks, utc
from ocean_history import array, inspect_geometry


def potential_density(s, t):
    """FVCOM DENS3 at zero sea pressure, kg/m3 (eqs_of_state.F, JACKET_MCDOUGALL)."""
    water = np.polynomial.polynomial.polyval(t, [999.842594, .06793952, -.009095290, .0001001685, -1.120083e-6, 6.536332e-9])
    linear = np.polynomial.polynomial.polyval(t, [.824493, -.00408990, 7.64380e-5, -8.24670e-7, 5.38750e-9])
    root = np.polynomial.polynomial.polyval(t, [-.00572466, .000102270, -1.65460e-6])
    return water + s*(linear + np.sqrt(s)*root + s*.00048314)


def mixed_layer(s, t, z):
    """Interpolate the first +0.03 kg/m3 crossing below the 10-m reference."""
    col = np.arange(s.shape[1])
    rho = potential_density(s,t)
    hi = np.argmax(z>=10., axis=0).clip(1, z.shape[0]-1)
    lo = hi-1
    eligible = (z[0] <= 10) & (z[-1] >= 10)
    ref = rho[lo,col]+(rho[hi,col]-rho[lo,col])*(10-z[lo,col])/(z[hi,col]-z[lo,col])
    crossed = (z>10.) & (rho >= ref+0.03)
    hi = np.argmax(crossed,axis=0).clip(1, z.shape[0]-1)
    lo = hi-1
    zlo = np.maximum(z[lo,col],10)
    rlo = np.where(z[lo,col]<10,ref,rho[lo,col])
    result = np.full(len(col),np.nan)
    good = eligible & crossed.any(axis=0) & (rho[hi,col]>rlo)
    result[good] = zlo[good]+((ref+.03-rlo)[good]*(z[hi,col]-zlo)[good]/
                               (rho[hi,col]-rlo)[good])
    return result


def compare(first, i, second, j, area, depth, fraction):
    wet = (array(first["wet_nodes"],i)==1) & (array(second["wet_nodes"],j)==1)
    if not wet.any():
        raise ValueError("Empty common wet support")
    temp = [array(ds["temp"],k)[:,wet] for ds,k in ((first,i),(second,j))]
    salt = [array(ds["salinity"],k)[:,wet] for ds,k in ((first,i),(second,j))]
    d = [depth[wet]+array(ds["zeta"],k)[wet] for ds,k in ((first,i),(second,j))]
    if not all(np.isfinite(a).all() for a in (*temp,*salt,*d)) or min(a.min() for a in d)<=0:
        raise ValueError("Invalid wet state")
    dz = [fraction[:,wet]*v for v in d]
    layer_volume = np.minimum(*dz)*area[wet]
    def rms(fields):
        return float(np.sqrt(np.average((fields[0]-fields[1])**2, weights=layer_volume)))
    mld = [mixed_layer(s,t,np.cumsum(layer,axis=0)-.5*layer) for s,t,layer in zip(salt,temp,dz)]
    valid = np.isfinite(mld[0]) & np.isfinite(mld[1])
    cover = valid.dot(area[wet])/area[wet].sum()
    return dict(common_wet_nodes=int(wet.sum()),temperature_3d_rms_C=rms(temp),salinity_3d_rms=rms(salt),
                mean_eta_difference_m=float(np.average(d[0]-d[1],weights=area[wet])),
                mld_common_area_fraction=float(cover),
                mld_mean_abs_m=(float(np.average(abs(mld[0][valid]-mld[1][valid]),weights=area[wet][valid]))
                                if valid.any() else None))


def records(files,start,end):
    rows={}
    last=None
    for path in files:
        with nc.Dataset(path) as ds:
            stamps=clocks(ds)
        if not len(stamps) or any(a>=b for a,b in zip(stamps,stamps[1:])):
            raise ValueError(f"Empty or unordered native segment {path}")
        if last is not None and stamps[0]<last:
            raise ValueError(f"Native segments overlap before their shared endpoint at {stamps[0]}")
        for i,t in enumerate(stamps):
            if start<=t<=end:
                if t in rows:
                    from hawaii_validation_segments import repeated
                    seam=repeated(rows[t],(path,i),"history")
                    if seam["decision"]!="keep_previous_identical":
                        raise ValueError(f"Different native fields at the shared endpoint {t}")
                else:
                    rows[t]=(path,i)
        last=stamps[-1]
    return rows


def run(args):
    start,end=utc(args.start),utc(args.end)
    first=records(args.first,start,end)
    second=records(args.second,start,end)
    if not first or set(first)!=set(second) or min(first)!=start or max(first)!=end:
        raise ValueError("Supply runs spanning the same complete comparison interval")
    ordered=sorted(first)
    if len(ordered)<2 or any((b-a).total_seconds()!=args.cadence_seconds for a,b in zip(ordered,ordered[1:])):
        raise ValueError("Incomplete common-period cadence")
    with nc.Dataset(args.geometry) as ref:
        area,depth,fraction,_=inspect_geometry(ref)
        identity={name:array(ref[name]) for name in ("lon","lat","h","nv","siglev")}
    checked=set()
    rows=[]
    for t in ordered:
        p,i=first[t]
        q,j=second[t]
        with nc.Dataset(p) as one, nc.Dataset(q) as two:
            for path,ds in ((p,one),(q,two)):
                if path not in checked:
                    for name,v in identity.items():
                        if ds[name].shape!=v.shape or not np.allclose(array(ds[name]),v,rtol=2e-7,atol=2e-6):
                            raise ValueError(f"Mismatched spin-up mesh at {name}")
                    checked.add(path)
            rows.append({"utc":t.isoformat(),**compare(one,i,two,j,area,depth,fraction)})
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"common_period.csv").open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows[-1]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry",type=Path,required=True)
    for name in ("first","second"):
        p.add_argument("--"+name,type=Path,nargs="+",required=True)
    p.add_argument("--start",required=True)
    p.add_argument("--end",required=True)
    p.add_argument("--cadence-seconds",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
