"""Interpolate registered TPXO scalar and depth-mean current harmonics on a spherical child."""

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from utide._time_conversion import _python_gregorian_datenum
from utide._ut_constants import constit_index_dict
from utide.constituent_selection import linearized_freqs
from utide.harmonics import ut_E

from build_fvcom_tides import UTIDE_NGFLAGS, _interpolate_native, sha256_file


def mesh_harmonics(grid, parent, output, fallback_degrees):
    """Use velocity harmonics converted using the registered staggered U/V depths."""
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.with_suffix(".partial.nc")
    with nc.Dataset(grid) as mesh,nc.Dataset(parent) as source,nc.Dataset(stage,"w") as out:
        lon,lat=(np.asarray(mesh[k][:],dtype=float) for k in ("lon","lat"))
        tri=np.asarray(mesh["nv"][:],dtype=int).T-1
        if np.ptp(lon)>180 or np.any(tri<0) or np.any(tri>=len(lon)):
            raise ValueError("Expected a regional child with contiguous longitudes and one-based triangles")
        names=list(source["constituent_name"][:])
        if len(set(names))!=len(names) or not all(x in constit_index_dict for x in names):
            raise ValueError("Duplicate or unsupported UTide names")
        for dim,size in (("node",len(lon)),("nele",len(tri)),("constituent",len(names))):
            out.createDimension(dim,size)
        out.createVariable("constituent_name",str,("constituent",))[:]=np.asarray(names,object)
        record={}
        for field,g,dim,units in (("elevation","z","node","m"),("velocity_u","u","nele","m/s"),
                                  ("velocity_v","v","nele","m/s")):
            dlon,dlat=(lon,lat) if dim=="node" else (lon[tri].mean(axis=1),lat[tri].mean(axis=1))
            re,im=(source[f"{field}_{part}"] for part in ("real","imaginary"))
            accepted={"m","meter","meters","metre","metres"} if units=="m" else {"m/s","ms-1","ms^-1","meter/s","meters/second"}
            if any(v.units.lower().replace(" ","") not in accepted for v in (re,im)):
                raise ValueError(f"Unexpected {field} units: {re.units}, {im.units}")
            coeff=re[:].filled(np.nan)+1j*im[:].filled(np.nan)
            coeff[:,np.asarray(source[f"mask_{g}"][:])==0]=np.nan
            mapped,flags=_interpolate_native(coeff,source[f"longitude_{g}"][:],source[f"latitude_{g}"][:],
                                            dlon,dlat,fallback_degrees)
            if (flags==2).any() or not np.isfinite(mapped).all():
                raise ValueError(f"Unresolved {field} at {np.count_nonzero(flags==2)} constituent/locations")
            for part,a in (("real",mapped.real),("imaginary",mapped.imag)):
                v=out.createVariable(f"{field}_{part}","f4",("constituent",dim),zlib=True,complevel=2)
                v.units=units; v[:]=a
            out.createVariable(field+"_flag","i1",("constituent",dim),zlib=True,complevel=2)[:]=flags
            record[field]={"bounded_nearest":int((flags==1).sum()),"bilinear":int((flags==0).sum())}
        out.native_frame="spherical east/north; velocities from own staggered wet transport depths"
        out.coefficient_convention="amplitude * exp(-i Greenwich phase lag)"
        out.grid_sha256=sha256_file(grid);out.source_sha256=sha256_file(parent)
        out.bounded_fallback_degrees=float(fallback_degrees)
        out.interpolation_qa=json.dumps(record)
    stage.replace(output)
    return record


def astronomical_signal(coeff, names, latitude, epoch_seconds, spacing=.10):
    """Use linear latitude interpolation of the UTide basis; evaluate independent off-knot exact checks."""
    lat=np.asarray(latitude); sec=np.asarray(epoch_seconds,dtype="int64")
    if sec.ndim!=1 or not len(sec) or not 0<spacing<=.1 or not np.isfinite(coeff).all():
        raise ValueError("Invalid astronomical reconstruction arguments")
    t=_python_gregorian_datenum(sec.astype("datetime64[s]"))
    tref=float(t.mean())
    indices=np.asarray([constit_index_dict[n] for n in names])
    freq=linearized_freqs(tref)[indices]
    y0=np.floor(lat.min()/spacing)*spacing
    nodes=y0+np.arange(int(np.ceil((lat.max()-y0)/spacing))+2)*spacing
    def basis(y,tt=t):
        return ut_E(tt,tref,freq,indices,float(y),list(UTIDE_NGFLAGS),[])
    bank=np.stack([basis(y) for y in nodes])
    group=np.clip(np.searchsorted(nodes,lat,side="right")-1,0,len(nodes)-2)
    out=np.empty((len(sec),len(lat)),dtype="f4")
    # Matrix products on grouped targets avoid a time × constituent × all-target temporary.
    for g in np.unique(group):
        ids=np.flatnonzero(group==g)
        w=(lat[ids]-nodes[g])/spacing
        c=coeff[:,ids]
        out[:,ids]=((bank[g]@c)*(1-w)+(bank[g+1]@c)*w).real
    pos=np.unique(np.linspace(0,len(lat)-1,min(17,len(lat)),dtype=int))
    stamps=np.unique(np.linspace(0,len(t)-1,min(7,len(t)),dtype=int))
    worst=0.
    for i in pos:
        exact=np.real(basis(lat[i],t[stamps])@coeff[:,i])
        worst=max(worst,float(np.max(abs(exact-out[stamps,i]))))
    if worst>1e-5:
        raise ValueError(f"UTide latitude reconstruction error {worst:g}")
    return out,worst


def timeseries(mapped,grid,output,start,end,minutes):
    """Write untapered tidal elevation and true east/north tidal velocities on exact child IDs."""
    if output.exists() or minutes<1:
        raise ValueError("Use a fresh output and positive clock interval")
    if not start.endswith("Z") or not end.endswith("Z"):
        raise ValueError("UTC timestamps required")
    lo,hi=[int(np.datetime64(x[:-1],"s").astype("int64")) for x in (start,end)]
    if (hi-lo)%(60*minutes) or hi<lo:
        raise ValueError("Endpoints must share the requested clock")
    clock=np.arange(lo,hi+1,minutes*60,dtype="i8")
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix(".partial.nc")
    with nc.Dataset(mapped) as f,nc.Dataset(grid) as g,nc.Dataset(temp,"w") as out:
        rib="child_node" in g.variables
        if f.grid_sha256!=(g.grid_sha256 if rib else sha256_file(grid)):
            raise ValueError("Harmonic product and requesting grid have different full-child identities")
        names=list(f["constituent_name"][:]);tri=np.asarray(g["nv"][:],dtype=int).T-1
        lat=np.asarray(g["lat"][:]);latc=np.asarray(g["latc"][:]) if "latc" in g.variables else lat[tri].mean(axis=1)
        ids={"node":np.asarray(g["child_node"][:],dtype=int)-1 if rib else np.arange(len(lat)),
             "nele":np.asarray(g["child_element"][:],dtype=int)-1 if rib else np.arange(len(latc))}
        for name,n in (("time",len(clock)),("node",len(lat)),("nele",len(latc))):
            out.createDimension(name,n)
        out.createVariable("time","i8",("time",))[:]=clock
        out["time"].units="seconds since 1970-01-01 00:00:00 UTC"
        errors={}
        for name,dim,latitude in (("elevation","node",lat),("velocity_u","nele",latc),("velocity_v","nele",latc)):
            ab=np.asarray(f[name+"_real"][:])[:,ids[dim]]+1j*np.asarray(f[name+"_imaginary"][:])[:,ids[dim]]
            v=out.createVariable(name,"f4",("time",dim),zlib=True,complevel=1)
            v.units=f[name+"_real"].units
            worst=0.
            for k in range(0,len(clock),240):
                section=slice(k,min(k+240,len(clock)))
                series,err=astronomical_signal(ab,names,latitude,clock[section])
                v[section]=series;worst=max(worst,err)
            errors[name]=worst
        out.grid_sha256=sha256_file(grid);out.coefficient_sha256=sha256_file(mapped)
        out.exact_point_check_max_errors=json.dumps(errors);out.constituents=" ".join(names)
    temp.replace(output)
    return {"sha256":sha256_file(output),"exact_check":errors,"records":len(clock)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid",type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native-harmonics",type=Path)
    mode.add_argument("--mapped-coefficients",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--nearest-wet-max-degrees",type=float,default=.35)
    p.add_argument("--start");p.add_argument("--end");p.add_argument("--minutes",type=int,default=6)
    a=p.parse_args()
    result=(mesh_harmonics(a.grid,a.native_harmonics,a.output,a.nearest_wet_max_degrees) if a.native_harmonics
            else timeseries(a.mapped_coefficients,a.grid,a.output,a.start,a.end,a.minutes))
    print(json.dumps(result,indent=2))
