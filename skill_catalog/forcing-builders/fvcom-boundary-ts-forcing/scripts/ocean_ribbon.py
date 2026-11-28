"""Extract topological FVCOM nesting rings with explicit native step relaxation weights."""

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from ocean_parent import sha


def build(grid, output, internal_s, relaxation, template=None):
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    if (not np.isfinite(internal_s) or internal_s<=0 or not len(relaxation)
            or not np.isfinite(relaxation).all() or min(relaxation)<=0 or np.any(np.diff(relaxation)<=0)):
        raise ValueError("Require positive internal time step and outward-to-inward growing relaxation times")
    with nc.Dataset(grid) as mesh:
        tri=np.asarray(mesh["nv"][:],dtype=int).T-1
        obc=np.asarray(mesh["obc_nodes"][:],dtype=int)-1
        size=len(mesh.dimensions["node"])
        if tri.ndim!=2 or tri.shape[1]!=3 or np.any(tri<0) or np.any(tri>=size):
            raise ValueError("Invalid one-based native triangle connectivity")
        if not len(obc) or len(set(obc))!=len(obc) or np.any(obc<0) or np.any(obc>=size):
            raise ValueError("Invalid physical open boundary identities")
        ring=np.full(size,-1,dtype="i4")
        ring[obc]=0
        for j in range(len(relaxation)+1):
            adjacent=np.unique(tri[(ring[tri]==j).any(axis=1)])
            ring[adjacent[ring[adjacent]<0]]=j+1
        node=np.flatnonzero(ring>=0)
        cell=np.flatnonzero((ring[tri]>=0).all(axis=1))
        cring=ring[tri[cell]].min(axis=1)
        weights=np.array([1.,*[-np.expm1(-internal_s/t) for t in relaxation],0.])
        lon,lat,h=(np.array(mesh[name][:]) for name in ("lon","lat","h"))
        if not np.isfinite(lon).all() or not np.isfinite(lat).all() or np.ptp(lon)>180:
            raise ValueError("Use registered continuous longitude coordinates inside one regional branch")
        sl,sv=(np.asarray(mesh[name][:]) for name in ("siglay","siglev"))
        if (not np.isfinite(sl).all() or not np.isfinite(sv).all() or not np.allclose(sv[0],0)
                or not np.allclose(sv[-1],-1) or np.any(np.diff(sv,axis=0)>=0)):
            raise ValueError("Native child requires surface-first water columns on every node")
        slc=sl[:,tri[cell]].mean(axis=2); svc=sv[:,tri[cell]].mean(axis=2)
        loc=np.searchsorted(node,tri[cell]).T+1
        if not np.array_equal(node[loc.T-1],tri[cell]):
            raise ValueError("Ribbon connectivity no longer maps to original one-based IDs")
        if template:
            with nc.Dataset(template) as t:
                native_lon=np.asarray(t["lon"][:],dtype="f8")
                if native_lon.shape!=lon.shape:
                    raise ValueError("Native geometry template and grid node counts differ")
                longitude_error=(native_lon-lon+180.)%360.-180.
                if (not np.array_equal(t["nv"][:],tri.T+1)
                        or not np.allclose(t["lat"][:],lat,rtol=0,atol=1e-5)
                        or not np.allclose(longitude_error,0.,rtol=0,atol=2e-5)):
                    raise ValueError("Native geometry template and grid identity differ")
                for k in ("siglev","siglay","h"):
                    if not np.allclose(t[k][:],mesh[k][:],rtol=0,atol=1e-4):
                        raise ValueError(f"Native child {k} mismatch")
                geonodes={k:np.array(t[k][:])[node] for k in ("lon","lat","x","y","h")}
                geocells={k:np.array(t[k][:])[cell] for k in ("lonc","latc","xc","yc","h_center")}
                slc,svc=(np.array(t[k][:])[:,cell] for k in ("siglay_center","siglev_center"))
        else:
            # Grid preparation only; exact native floating-point x/y and cell centres are supplied at publication.
            geonodes={"lon":lon[node],"lat":lat[node],"h":h[node]}
            geocells={"lonc":lon[tri[cell]].mean(axis=1),"latc":lat[tri[cell]].mean(axis=1),
                      "h_center":h[tri[cell]].mean(axis=1)}
        temp=output.with_suffix(".partial.nc")
        with nc.Dataset(temp,"w") as f:
            for dim,n in (("node",len(node)),("nele",len(cell)),("siglay",len(sl)),("siglev",len(sv)),
                          ("three",3),("nobc",len(obc))):
                f.createDimension(dim,n)
            def write(name,axes,value,typ="f4"):
                f.createVariable(name,typ,axes)[:]=value
            # Preserve the full grid's coordinate precision when a preliminary ribbon is
            # used to place parent donors. Native runtime coordinates are supplied by the template.
            for k,v in geonodes.items():write(k,("node",),v,v.dtype)
            for k,v in geocells.items():write(k,("nele",),v,v.dtype)
            write("siglay",("siglay","node"),sl[:,node]);write("siglev",("siglev","node"),sv[:,node])
            write("siglay_center",("siglay","nele"),slc);write("siglev_center",("siglev","nele"),svc)
            write("nv",("three","nele"),loc,"i4")
            write("child_node",("node",),node+1,"i4");write("child_element",("nele",),cell+1,"i4")
            write("ordered_obc_local",("nobc",),np.searchsorted(node,obc)+1,"i4")
            write("node_ring",("node",),ring[node],"i4");write("cell_ring",("nele",),cring,"i4")
            write("node_weight",("node",),weights[ring[node]]);write("cell_weight",("nele",),weights[cring])
            f.grid_sha256=sha(grid);f.template_sha256=sha(template) if template else "preliminary"
            f.relaxation_seconds=json.dumps(relaxation);f.internal_step_seconds=internal_s
            f.weight_semantics="per native call. Tracers once per internal step; split-mode calls use these same dimensionless weights."
        temp.replace(output)
    return dict(nodes=len(node),elements=len(cell),node_ring_counts=np.bincount(ring[node]).tolist(),
                cell_ring_counts=np.bincount(cring).tolist(),sha256=sha(output))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--internal-step",required=True,type=float);p.add_argument("--relaxation-seconds",nargs="+",required=True,type=float)
    p.add_argument("--native-template",type=Path)
    a=p.parse_args();print(json.dumps(build(a.grid,a.output,a.internal_step,a.relaxation_seconds,a.native_template),indent=2))
