"""Prepare reusable, audited GLORYS native-depth profiles for a full child or nesting ribbon."""

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from ocean_parent import OceanParent, bracketing, sha, source_path


def clock(value):
    if not value.endswith("Z"):
        raise ValueError("Supply UTC with a terminal Z")
    return int(np.datetime64(value[:-1],"s").astype("int64"))


def prepare(grid, source, output, start, end, max_km, tile=4096):
    path=source_path(source)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".partial.nc")
    metrics={}
    with nc.Dataset(grid) as mesh,nc.Dataset(path) as ds,nc.Dataset(tmp,"w") as out:
        ocean=OceanParent(ds)
        i,_=bracketing(ocean.clock,clock(start));j,_=bracketing(ocean.clock,clock(end))
        if start>end:
            raise ValueError("Reversed profile interval")
        times=np.arange(i,j+2)
        tri=np.array(mesh["nv"][:]).T-1
        lon,lat=(np.asarray(mesh[k][:],dtype=float) for k in ("lon","lat"))
        # Permit FVCOM geographic longitude east of Greenwich in [0,360).
        lon=lon-360*np.round((lon-ocean.lon.mean())/360)
        is_ribbon="child_node" in mesh.variables
        if "lonc" in mesh.variables:
            ex=np.asarray(mesh["lonc"][:],dtype=float); ex-=360*np.round((ex-ocean.lon.mean())/360)
            ey=np.asarray(mesh["latc"][:],dtype=float)
        else:
            ex,ey=lon[tri].mean(axis=1),lat[tri].mean(axis=1)
        depth=np.asarray(mesh["h"][:])
        for name,length in (("time",len(times)),("depth",len(ocean.z)),("node",len(lon)),("nele",len(ex)),("corner",4)):
            out.createDimension(name,length)
        out.createVariable("time","i8",("time",))[:]=ocean.clock[times]
        out["time"].units="seconds since 1970-01-01 00:00:00 UTC"
        out.createVariable("depth","f4",("depth",))[:]=ocean.z
        out["depth"].units="m";out["depth"].positive="down"
        for dim,pair,xy,h in (("node",("thetao","so"),(lon,lat),depth),("nele",("uo","vo"),(ex,ey),depth[tri].mean(axis=1))):
            size=len(xy[0])
            for key,data in (("longitude",xy[0]),("latitude",xy[1])):
                out.createVariable(dim+"_"+key,"f8",(dim,))[:]=data
            donor=out.createVariable(dim+"_donor","i4",("depth",dim,"corner"),zlib=True,complevel=2)
            weight=out.createVariable(dim+"_weight","f4",("depth",dim,"corner"),zlib=True,complevel=2)
            bottom=out.createVariable(dim+"_last_level","i2",(dim,))
            var={k:out.createVariable(k,"f4",("time","depth",dim),zlib=True,complevel=1,
                                      chunksizes=(1,len(ocean.z),min(256,size))) for k in pair}
            if dim=="node":
                ssh=out.createVariable("zos","f4",("time",dim),zlib=True,complevel=1)
                ssh.units=ds["zos"].units
            for k in pair:
                var[k].units=ds[k].units;var[k].standard_name=ds[k].standard_name
            # Reuse the stencil for every donor day. Only one tile's weights and one source field need RAM.
            distances=[];extensions=[];nearest=0
            for p in range(0,size,tile):
                sub=slice(p,min(size,p+tile))
                m=ocean.mapping(xy[0][sub],xy[1][sub],max_km)
                valid=np.arange(len(ocean.z))[:,None]<=m["last"]
                donor[:,sub,:]=np.where((m["weights"]>0)&valid[:,:,None],m["ids"]+1,0)
                weight[:,sub,:]=np.where(valid[:,:,None],m["weights"],0)
                bottom[sub]=m["last"]
                distances.append(m["distance"][valid].max())
                extensions.extend(np.maximum(h[sub]-ocean.z[m["last"]],0).tolist())
                nearest+=np.count_nonzero(m["nearest"] & valid)
                for it,st in enumerate(times):
                    for k in pair:
                        var[k][it,:,sub]=ocean.profiles(ds[k][st],m)
                    if dim=="node":
                        ssh[it,sub]=ocean.profiles(ds["zos"][st],m)[0]
            metrics[dim]=dict(count=size,maximum_donor_km=float(max(distances)),nearest_depth_locations=int(nearest),
                              potential_bottom_extension_m_quantiles=np.quantile(extensions,[0,.5,.95,.99,1]).tolist())
        out.horizontal_grid_sha256=sha(grid)
        out.parent_child_grid_sha256=mesh.grid_sha256 if is_ribbon else sha(grid)
        out.parent_sha256=sha(path);out.parent_manifest_sha256=sha(Path(source)/"manifest.json")
        out.longitude_count=len(ocean.lon);out.latitude_count=len(ocean.lat)
        out.donor_order="one-based linear latitude-major GLORYS cell; zero means unused"
        out.time_basis="UTC noon midpoint of original midnight-labelled daily means"
        out.boundary_geometry="ribbon" if is_ribbon else "full_child"
        out.spatial_audit=json.dumps(metrics);out.donor_limit_km=max_km
    tmp.replace(output)
    result=dict(schema="fvcom_ocean_profile_remap_v1",source=str(path),source_sha256=sha(path),
                grid_sha256=sha(grid),output_sha256=sha(output),min_utc=start,max_utc=end,spatial_audit=metrics)
    output.with_suffix(".json").write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("grid","source","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--start",required=True);p.add_argument("--end",required=True);p.add_argument("--max-donor-km",type=float,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.grid,a.source,a.output,a.start,a.end,a.max_donor_km),indent=2))
