"""Integrate signed normal volume transport on the actual exterior ocean faces of a type-3 ribbon."""

import argparse
import csv
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from pyproj import Geod

from ocean_parent import sha
from ocean_clock import validate as validate_native_clock


def audit(ribbon,nesting,csv_path,reversal_start=None,require_native_clock=True):
    earth=Geod(ellps="WGS84")
    with nc.Dataset(ribbon) as grid,nc.Dataset(nesting) as f:
        clock=validate_native_clock(f) if require_native_clock else None
        if json.loads(f.source_bindings)["grid"]!=sha(ribbon):
            raise ValueError("Geometry differs from the nesting receipt")
        ob=np.asarray(grid["ordered_obc_local"][:],dtype=int)-1
        tri=np.asarray(f["nv"][:],dtype=int).T-1
        edges=np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
        faces=np.tile(np.arange(len(tri)),3)
        pairs,first,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
        keep=(counts==1)&np.isin(pairs,ob).all(axis=1)
        e=pairs[keep];edgecell=faces[first[keep]]
        child_nodes=np.asarray(grid["child_node"][:],dtype=int)
        child_cells=np.asarray(grid["child_element"][:],dtype=int)
        if not len(e) or not np.array_equal(np.unique(e),np.sort(ob)):
            raise ValueError("Some physical open nodes have no represented exterior edge")
        lon,lat=(np.asarray(f[k][:],dtype=float) for k in ("lon","lat"))
        lonc,latc=(np.asarray(f[k][:],dtype=float)[edgecell] for k in ("lonc","latc"))
        a,b=e.T
        direct,_,length=earth.inv(lon[a],lat[a],lon[b],lat[b])
        ccx,ccy,_=earth.fwd(lon[a],lat[a],direct,length/2)
        inang,_,_=earth.inv(ccx,ccy,lonc,latc)
        normal=np.radians(direct+90.)
        side=np.sign(np.cos(normal-np.radians(inang)))
        if (side==0).any():raise ValueError("Cannot orient a boundary face")
        east=-side*np.sin(normal);north=-side*np.cos(normal)
        dz=-np.diff(np.asarray(f["siglev_center"][:],dtype=float),axis=0)[:,edgecell]
        h=np.asarray(f["h"][:],dtype=float)
        worst=0.; values=[];total=[]
        previous_normal=None
        previous_stamp=None
        reversal=None
        csv_path.parent.mkdir(parents=True,exist_ok=True)
        with csv_path.open("w",newline="") as stream:
            writer=csv.writer(stream); writer.writerow(["utc","net_outward_m3_s","gross_outward_m3_s","gross_inward_m3_s","layer_net_outward_m3_s"])
            for i in range(len(f.dimensions["time"])):
                d=h+np.asarray(f["zeta"][i]); A=length*(d[a]+d[b])/2
                if (A<=0).any():raise ValueError("Dry ocean ribbon")
                normal_velocity=east*np.asarray(f["ua"][i])[edgecell]+north*np.asarray(f["va"][i])[edgecell]
                q=A*normal_velocity
                u,v=(np.asarray(f[k][i])[:,edgecell] for k in ("u","v"))
                q3=A*dz*(east*u+north*v)
                delta=float(np.max(abs(q-np.sum(q3,axis=0))))
                scale=float(np.max(abs(q3).sum(axis=0)))
                if delta>max(.05,scale*1.e-6):
                    raise ValueError(f"Native split-mode and 3D transport differ on a physical face by {delta:g} m3/s")
                worst=max(worst,delta)
                values.append([q.sum(),q.clip(min=0).sum(),(-q).clip(min=0).sum(),q3.sum()])
                stamp=b"".join(f["Times"][i]).decode().strip()
                if previous_stamp and reversal is None and (not reversal_start or previous_stamp>=reversal_start):
                    both=np.minimum(np.abs(previous_normal),np.abs(normal_velocity))
                    changes=np.flatnonzero((normal_velocity*previous_normal<0)&(both>1.e-4))
                    if len(changes):
                        k=changes[np.argmax(both[changes])]
                        reversal=dict(previous_utc=previous_stamp,utc=stamp,bounding_child_nodes=child_nodes[e[k]].tolist(),
                                      child_element=int(child_cells[edgecell[k]]),outward_normal_previous_m_s=float(previous_normal[k]),
                                      outward_normal_current_m_s=float(normal_velocity[k]),edge_length_m=float(length[k]))
                previous_stamp=stamp
                previous_normal=normal_velocity
                writer.writerow([stamp,*values[-1]])
                total.append(A.sum())
    values=np.asarray(values)
    ret={"schema":"fvcom_ocean_boundary_transport_check_v1","status":"verified","open_edges":len(e),"native_records":len(values),
         "nest_sha256":sha(nesting),"csv_sha256":sha(csv_path),"maximum_face_depth_mean_vs_layer_transport_m3_s":worst,"native_clock":clock,
         "gross_export_m3_s_min_max":[float(values[:,1].min()),float(values[:,1].max())],
         "gross_import_m3_s_min_max":[float(values[:,2].min()),float(values[:,2].max())],
         "area_m2_min_max":[float(min(total)),float(max(total))],
         "first_resolved_reversal":reversal,"reversal_search_after_utc":reversal_start}
    csv_path.with_suffix(".json").write_text(json.dumps(ret,indent=2));return ret


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ribbon","nest","output"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--reversal-start",help="First UTC from which to search edge-normal reversals, e.g. 2025-08-18T00:00:00")
    p.add_argument("--historical-numeric-only",action="store_true",
                   help="Reconstruct physical transport from archived parents predating native UTC metadata")
    a=p.parse_args();print(json.dumps(audit(a.ribbon,a.nest,a.output,a.reversal_start,not a.historical_numeric_only),indent=2))
