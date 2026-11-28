"""Build the fixed spherical geometry for an all-wet FVCOM startup continuity projection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np
from pyproj import Geod

RADIUS=6_371_000.
NATIVE_KEYS=("lon","lat","lonc","latc","h","h_center","nv","obc_nodes")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def numeric(var):
    value=var[:]
    if np.ma.getmaskarray(value).any() or not np.isfinite(value).all():
        raise ValueError("Missing native grid value: "+var.name)
    return np.asarray(value)


def identity(var):
    ar=np.asarray(numeric(var),order="C",dtype="<i4" if var.name in ("nv","obc_nodes") else "<f8")
    return {"dtype":ar.dtype.str,"shape":list(ar.shape),"dimensions":list(var.dimensions),
            "sha256":hashlib.sha256(ar.tobytes(order="C")).hexdigest()}


def geometry(f,native):
    if (getattr(f,"CoordinateSystem","")!="GeoReferenced" or f["nv"].dimensions!=("three","nele")
            or f["lon"].dimensions!=("node",) or f["h_center"].dimensions!=("nele",)
            or len(f.dimensions["time"])!=1):
        raise ValueError("Requires native geographic FVCOM node/face dimensions")
    center_roundoff={}
    for key in ("lon","lat","h","nv"):
        if identity(f[key])!=identity(native[key]):
            raise ValueError("FVCOM history and startup grids differ: "+key)
    # Native history recomputes triangle centers from its geographic mesh; a restart
    # serializes them independently. Both can round to adjacent float32 values.
    for key in ("lonc","latc","h_center"):
        x,y=(numeric(ds[key]) for ds in (f,native))
        if x.dtype!=y.dtype or x.dtype.kind!="f" or f[key].dimensions!=native[key].dimensions:
            raise ValueError("Inconsistent native face dimensions or precision: "+key)
        scaled=abs(x.astype("f8")-y)/abs(np.spacing(x))
        center_roundoff[key]=float(scaled.max())
        if center_roundoff[key]>1:
            raise ValueError("Native face coordinate or depth differs by more than one stored ULP: "+key)
    if native["art1"].dimensions!=("node",):
        raise ValueError("Native ART1 must use the original node dimension")
    art1=numeric(native["art1"]).astype("f8")
    if np.any(art1<=0):
        raise ValueError("Nonpositive native control area")
    for key in ("wet_nodes","wet_cells"):
        if not np.all(numeric(f[key])[0]==1):
            raise ValueError("Recertify the operator for a partially wet startup")
    lon,lat,clon,clat=(numeric(f[key]).astype("f8") for key in NATIVE_KEYS[:4])
    h=numeric(f["h"]);h_center=numeric(f["h_center"]);eta=np.asarray(f["zeta"][0])
    if not np.isfinite(eta).all() or np.any(h+eta<=0) or np.any(np.abs(lat)>=89.99):
        raise ValueError("Invalid wet geometry or latitude within the native special polar operator")
    tri=numeric(f["nv"]).T.astype(int)-1
    if np.any((tri<0)|(tri>=len(lon))) or len(np.unique(tri))!=len(lon):
        raise ValueError("Invalid one-based native connectivity")
    x,y=np.radians(lon),np.radians(lat)
    xyz=np.column_stack((np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)))
    vectors=xyz[tri]
    a,b,c=vectors.transpose(1,0,2)
    orient=np.einsum("ij,ij->i",a,np.cross(b,c))
    if np.any(orient>=0):
        raise ValueError("Geographic native triangles must use FVCOM's clockwise nv order")
    area=2*RADIUS**2*np.arctan2(-orient,1+(a*b+b*c+c*a).sum(axis=1))
    # mod_setup.F computes each spherical center by recursively bisecting all three arcs.
    vec=vectors.copy()
    for _ in range(40):
        mid=vec+np.roll(vec,-1,axis=1)
        vec=mid/np.linalg.norm(mid,axis=2)[:,:,None]
    cx=np.arctan2(vec[:,0,1],vec[:,0,0]);cy=np.arcsin(vec[:,0,2])
    dx=[];dy=[]
    for j in range(3):
        a,b=tri[:,(j+1)%3],tri[:,(j+2)%3]
        mid=xyz[a]+xyz[b]
        mx=np.arctan2(mid[:,1],mid[:,0]);my=np.arctan2(mid[:,2],np.hypot(mid[:,0],mid[:,1]))
        dx.append(RADIUS*np.cos(cy)*((mx-cx+np.pi)%(2*np.pi)-np.pi))
        dy.append(RADIUS*(my-cy))
    return tri,lon,lat,clon,clat,h_center,art1,area,np.array(dx),np.array(dy),center_roundoff


def external_edges(tri,obc,explicit):
    pairs=np.sort(np.stack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]],axis=1),axis=2).reshape(-1,2)
    all_edges,first,count=np.unique(pairs,axis=0,return_index=True,return_counts=True)
    if np.any(count>2):
        raise ValueError("Non-manifold native face edge")
    edges=all_edges[count==1];faces=first[count==1]//3
    if len(np.unique(obc))!=len(obc) or not len(obc) or not np.isin(obc,edges).all():
        raise ValueError("Every registered open node must belong to the exterior")
    if explicit:
        with explicit.open(newline="") as fp:
            items=[tuple(sorted((int(r["node_a"])-1,int(r["node_b"])-1))) for r in csv.DictReader(fp)]
        if len(set(items))!=len(items) or not set(items)<=set(map(tuple,edges)):
            raise ValueError("Explicit open edge list contains repeat or non-exterior edge")
        wanted=set(items)
        opened=np.array([tuple(e) in wanted for e in edges])
    else:
        opened=np.isin(edges,obc).all(axis=1)
        counts=np.bincount(edges[opened].ravel(),minlength=int(tri.max())+1)
        if not np.all(counts[obc]==2):
            raise ValueError("Open arc meets land: supply --open-edges with the exact wet open edge pairs")
    if not np.array_equal(np.unique(edges[opened]),np.sort(obc)):
        raise ValueError("Open edge coverage does not match the registered native OBC nodes")
    return edges[~opened],faces[~opened],edges[opened]


def fixed_ribbon(r,tri,obc,f):
    nodes=numeric(r["child_node"]).astype(int)-1
    faces=numeric(r["child_element"]).astype(int)-1
    nnode=len(f.dimensions["node"])
    if (np.any((nodes<0)|(nodes>=nnode)) or np.any((faces<0)|(faces>=len(tri))) or
            len(np.unique(faces))!=len(faces) or len(np.unique(nodes))!=len(nodes)):
        raise ValueError("Invalid parent ribbon node or face map")
    local=numeric(r["nv"]).T.astype(int)-1
    if np.any((local<0)|(local>=len(nodes))) or not np.array_equal(nodes[local],tri[faces]):
        raise ValueError("Ribbon-local connectivity refers to another child")
    ilocal=numeric(r["ordered_obc_local"]).astype(int)-1
    if np.any((ilocal<0)|(ilocal>=len(nodes))) or not np.array_equal(nodes[ilocal],obc):
        raise ValueError("Ribbon and child OBC order differ")
    for key in ("lon","lat","h"):
        x,y=numeric(r[key]).astype("f8"),numeric(f[key])[nodes]
        delta=(x-y+180)%360-180 if key=="lon" else x-y
        if np.any(abs(delta)>abs(np.spacing(y))):
            raise ValueError("Ribbon node differs from its registered native node: "+key)
    # A preliminary index ribbon carries arithmetic face means. Its full triangle
    # incidence and node coordinates uniquely identify each native face. Use only
    # native startup centers for spherical metrics and wall orientation.
    if getattr(r,"template_sha256","")!="preliminary":
        for k in ("lonc","latc","h_center"):
            x,y=numeric(r[k]).astype("f8"),numeric(f[k])[faces]
            delta=(x-y+180)%360-180 if k=="lonc" else x-y
            if np.any(abs(delta)>abs(np.spacing(y))):
                raise ValueError("Native and ribbon face-coordinate identities differ: "+k)
    weights=numeric(r["cell_weight"])
    if weights.shape!=faces.shape or np.any((weights<0)|(weights>1)) or not np.any(weights==1):
        raise ValueError("Invalid prescribed ribbon weights")
    return (faces[weights==1]+1).astype("i4")


def build(a):
    for path,expected in ((a.startup,a.startup_sha256),(a.ribbon,a.ribbon_sha256)):
        if sha(path)!=expected:
            raise ValueError("Input differs from registered SHA-256: "+str(path))
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    a.output_dir.parent.mkdir(parents=True,exist_ok=True)
    with nc.Dataset(a.startup) as f,nc.Dataset(a.history) as hist,nc.Dataset(a.ribbon) as r:
        tri,lon,lat,clon,clat,h_center,art1,area,dx,dy,center_roundoff=geometry(f,hist)
        obc=numeric(f["obc_nodes"]).astype(int)-1
        fixed=fixed_ribbon(r,tri,obc,f)
        e,cells,opened=external_edges(tri,obc,a.open_edges)
        earth=Geod(a=RADIUS,b=RADIUS);a0,b0=e.T
        strike,_,length=earth.inv(lon[a0],lat[a0],lon[b0],lat[b0])
        x,y,_=earth.fwd(lon[a0],lat[a0],strike,length/2)
        inward=earth.inv(x,y,clon[cells],clat[cells])[0]
        side=-np.sign(np.cos(np.radians(strike+90-inward)))
        normal=np.column_stack((side*np.sin(np.radians(strike+90)),side*np.cos(np.radians(strike+90))))
        if np.any(length<=0) or np.any(side==0):
            raise ValueError("Degenerate solid edge or ambiguous outward normal")
        counts=np.bincount(cells,minlength=len(tri))
        if np.any(counts>2):
            raise ValueError("Isolated three-wall face outside the connected regional mesh")
        with TemporaryDirectory(dir=a.output_dir.parent) as staging:
            root=Path(staging)/"data";root.mkdir()
            arrays=root/"native_projection_geometry.npz"
            np.savez_compressed(arrays,node_id=np.arange(1,len(lon)+1,dtype="i4"),element=np.arange(1,len(tri)+1,dtype="i4"),
                  nv=(tri+1).astype("i4"),node_area_m2=art1,triangle_area_m2=area,h_center=h_center,
                  half_edge_dx_m=dx,half_edge_dy_m=dy,ordered_obc=(obc+1).astype("i4"),fixed_ribbon_faces=fixed,
                  solid_edge_nodes=(e+1).astype("i4"),solid_edge_faces=(cells+1).astype("i4"),solid_edge_length_m=length,
                  solid_edge_outward_EN=normal,double_wall_faces=(np.flatnonzero(counts==2)+1).astype("i4"))
            coast=root/"shore_edges.csv"
            with coast.open("w",newline="") as stream:
                write=csv.writer(stream);write.writerow(["node_a","node_b","face","length_m","normal_E","normal_N"])
                for j,c in enumerate(cells):
                    write.writerow([*(e[j]+1),c+1,length[j],*normal[j]])
            report=dict(schema="fvcom_static_continuity_geometry_v1",status="verified",geometry_sha256=sha(arrays),
                        shoreline_sha256=sha(coast),startup_sha256=a.startup_sha256,ribbon_sha256=a.ribbon_sha256,
                        history_sha256=sha(a.history),open_edges_sha256=sha(a.open_edges) if a.open_edges else None,
                        history_face_maximum_stored_ulp=center_roundoff,
                        native_variable_identity={k:identity(f[k]) for k in NATIVE_KEYS},nodes=len(lon),faces=len(tri),
                        physical_obc=len(obc),open_edges=len(opened),wall_edges=len(e),fixed_faces=len(fixed),
                        double_wall_faces=int(np.sum(counts==2)),node_control_area_m2=float(art1.sum()),
                        indexing="One-based native node and face IDs. nv[face,vertex]. half_edge_dx_m[k,face] and dy point from the center to the midpoint of vertices (k+1)%3, (k+2)%3.")
            (root/"geometry.json").write_text(json.dumps(report,indent=2)+"\n")
            root.rename(a.output_dir)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for seq in ("startup","history","ribbon","output-dir"):
        p.add_argument("--"+seq,type=Path,required=True)
    for seq in ("startup-sha256","ribbon-sha256"):
        p.add_argument("--"+seq,required=True)
    p.add_argument("--open-edges",type=Path,help="Explicit 1-based wet open edge CSV, columns node_a,node_b")
    print(json.dumps(build(p.parse_args()),indent=2))
