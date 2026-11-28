"""Integrate signed depth-mean transport on land-to-land spherical FVCOM transects."""
import argparse
import csv
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from pyproj import CRS, Geod, Transformer
from shapely import LineString, STRtree, polygons

from ocean_history import array
from lake_physics import clocks, sha

SPHERE = Geod(a=6371000., f=0.)


def trace(ds, ends):
    lon = array(ds["lon"])
    lat = array(ds["lat"])
    tri = np.asarray(ds["nv"][:],int).T-1
    mid = SPHERE.npts(*ends[0], *ends[1], 1)[0]
    local = CRS.from_proj4(f"+proj=aeqd +lat_0={mid[1]} +lon_0={mid[0]} +R=6371000 +units=m")
    transform = Transformer.from_crs(local.geodetic_crs,local,always_xy=True)
    xy = np.column_stack(transform.transform(lon,lat))
    segment = LineString(np.column_stack(transform.transform(*np.array(ends).T)))
    shapes = polygons(xy[tri])
    tree = STRtree(shapes)
    rows=[]
    for idx in tree.query(segment,predicate="intersects"):
        cut = shapes[idx].intersection(segment)
        if cut.length < .001:
            continue
        a,b = np.asarray(cut.coords)[[0,-1]]
        unit = np.diff(np.array(segment.coords),axis=0)[0]/segment.length
        origin = np.asarray(segment.coords[0])
        dist = (np.array([a,b])-origin)@unit
        if dist[0]>dist[1]:
            a,b=b,a
            dist=dist[::-1]
        p,q = transform.transform(*a,direction="INVERSE"),transform.transform(*b,direction="INVERSE")
        az,_,length = SPHERE.inv(*p,*q)
        midpoint = (a+b)*.5
        g = xy[tri[idx]]
        ab = np.linalg.solve((g[1:]-g[0]).T,midpoint-g[0])
        weights=np.r_[1-ab.sum(),ab]
        if np.min(weights)<-1e-6:
            raise ValueError("Section midpoint outside cell")
        rows.append((dist[0],dist[1],int(idx),tri[idx],weights,length*np.cos(np.deg2rad(az)),-length*np.sin(np.deg2rad(az))))
    rows.sort(key=lambda r:r[0])
    if not rows or rows[0][0]<1 or segment.length-rows[-1][1]<1:
        raise ValueError("Both transect endpoints must lie on land")
    if any(abs(b[0]-a[1])>1. for a,b in zip(rows,rows[1:])):
        raise ValueError("Section intersects multiple water bodies or overlaps a shared edge")
    return {"face":np.array([r[2] for r in rows]),"nodes":np.stack([r[3] for r in rows]),
            "weights":np.stack([r[4] for r in rows]),"normal":np.array([r[5:] for r in rows]),
            "wet_section_width_m":rows[-1][1]-rows[0][0]}


def scan(section_file,geometry,history,output):
    definitions=json.loads(section_file.read_text(encoding="utf-8"))
    with nc.Dataset(geometry) as ds:
        tracks={k:trace(ds,ends) for k,ends in definitions.items()}
        h=array(ds["h"])
        geometry_vars={k:array(ds[k]) for k in ("nv","lon","lat")}
    output.mkdir(parents=True,exist_ok=True)
    meta={k:dict(endpoints_lon_lat=definitions[k],triangle_count=len(track["face"]),
                 wet_width_m=track["wet_section_width_m"],positive="to the right when looking from first endpoint to second") for k,track in tracks.items()}
    (output/"sections.json").write_text(json.dumps(dict(geometry_sha256=sha(geometry),sections=meta),indent=2))
    if not history:
        return
    series={}
    for path in history:
        with nc.Dataset(path) as ds:
            if not np.allclose(array(ds["h"]),h) or any(not np.allclose(array(ds[k]),v,rtol=1e-7,atol=2e-6) for k,v in geometry_vars.items()):
                raise ValueError("Section mesh and history differ")
            for i,t in enumerate(clocks(ds)):
                fields={name:array(ds[name],i) for name in ("zeta","ua","va","wet_cells")}
                for key,track in tracks.items():
                    face=track["face"]
                    dz=((h+fields["zeta"])[track["nodes"]]*track["weights"]).sum(axis=1)
                    uv=np.column_stack([fields[k][face] for k in ("ua","va")])
                    flags=fields["wet_cells"][face]
                    if not np.isin(flags,[0,1]).all():
                        raise ValueError("Invalid wet mask")
                    wet=flags==1
                    q=dz[wet]*(uv[wet]*track["normal"][wet]).sum(axis=1)
                    if not np.isfinite(q).all() or np.any(dz[wet]<=0):
                        raise ValueError("Invalid wet channel state")
                    item=(float(q.sum()),float(q[q>0].sum()),float(q[q<0].sum()))
                    index=(t.isoformat(),key)
                    if index in series and series[index]!=item:
                        raise ValueError("Conflicting overlap in channel history")
                    series[index]=item
    with (output/"channel_transport.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["utc","section","net_m3_s","positive_m3_s","negative_m3_s"])
        for (t,key),vals in sorted(series.items()):
            writer.writerow([t,key,*vals])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry",type=Path,required=True)
    p.add_argument("--sections",type=Path,required=True)
    p.add_argument("--history",type=Path,nargs="*")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    scan(a.sections,a.geometry,a.history,a.output)
