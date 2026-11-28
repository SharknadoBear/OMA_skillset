"""Compare optional shipboard CODAS ensembles against wet FVCOM 3-D currents."""
import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from hawaii_validation import clock, guard_geometry, metrics
from lake_native_io import digest, require, values
from hawaii_validation_segments import index_native, ordered_inputs


def interpolate(depths,field,cell,depth):
    centers=depths[:,cell].T
    lo=((centers<depth[:,None]).sum(axis=1)-1).clip(0,len(field)-2)
    j=np.arange(len(cell))
    alpha=((depth-centers[j,lo])/(centers[j,lo+1]-centers[j,lo])).clip(0,1)
    return field[lo,cell]*(1-alpha)+field[lo+1,cell]*alpha


def main(a):
    q=json.loads(a.observations.read_bytes())
    require(q["geometry_sha256"]==digest(a.geometry),"ADCP geometry digest changed")
    path=a.observations.parent/q["path"]
    require(digest(path)==q["sha256"],"ADCP observations changed")
    df=pd.read_csv(path)
    histories,_,provenance=ordered_inputs(a)
    with netCDF4.Dataset(a.geometry) as g:
        series=index_native(histories,clock,"history",a.out/"shipboard_history_seams.json",provenance,
                            lambda ds:guard_geometry(ds,g))
    times=np.array(sorted(series))
    require(len(times)>0,"empty history")
    obs=df.epoch.to_numpy()
    right=np.searchsorted(times,obs).clip(0,len(times)-1)
    left=np.where(times[right]==obs,right,np.maximum(right-1,0))
    span=times[right]-times[left]
    good=(obs>=times[0])&(obs<=times[-1])&(span<=3600*a.max_gap_hours)
    frac=(obs-times[left])/np.maximum(1,span)
    uu=np.full((2,len(obs)),np.nan); vv=uu.copy()
    source={}
    for path in histories:
        used=[(j,i) for j,t in enumerate(times) for p,i in [series[t]] if p==path and
              (np.any(good&(left==j)) or np.any(good&(right==j)))]
        if not used:continue
        source[str(path)]=digest(path)
        with netCDF4.Dataset(path) as ds:
            tri=np.asarray(ds["nv"][:],int).T-1
            h=values(ds["h"][:]); sigma=values(ds["siglay"][:])
            for j,i in used:
                at=[np.flatnonzero(good&(idx==j)) for idx in (left,right)]
                rows=np.union1d(*at)
                cells=np.unique(df.cell_id.to_numpy(int)[rows])-1
                nodes=tri[cells]
                eta=values(ds["zeta"][i])
                col=(h+eta)[nodes].mean(axis=1)
                wet=np.all(np.isfinite(eta[nodes])&((h+eta)[nodes]>a.min_depth),axis=1)
                if "wet_cells" in ds.variables:wet &= values(ds["wet_cells"][i,cells])==1
                if "wet_nodes" in ds.variables:wet &= (values(ds["wet_nodes"][i])[nodes]==1).all(axis=1)
                depths=-sigma[:,nodes].mean(axis=2)*col[None,:]
                u,v=[values(ds[k][i,:,cells]) for k in ("u","v")]
                for side,which in enumerate(at):
                    if not len(which):continue
                    ind=np.searchsorted(cells,df.cell_id.to_numpy(int)[which]-1)
                    z=df.depth_m.to_numpy()[which]
                    accept=wet[ind]&(z>=0)&(z<=col[ind])
                    uu[side,which]=np.where(accept,interpolate(depths,u,ind,z),np.nan)
                    vv[side,which]=np.where(accept,interpolate(depths,v,ind,z),np.nan)
    df["model_u"]=uu[0]*(1-frac)+uu[1]*frac
    df["model_v"]=vv[0]*(1-frac)+vv[1]*frac
    df["depth_bin"]=pd.cut(df.depth_m,[0,50,100,200,400,800,1600,np.inf],include_lowest=True)
    result={}
    for (sonar,band),g in df.dropna(subset=["model_u","model_v"]).groupby(["instrument","depth_bin"],observed=True):
        result.setdefault(sonar,{})[str(band)]=dict(east=metrics(g.u_m_s,g.model_u),north=metrics(g.v_m_s,g.model_v),
            vector_rmse_m_s=float(np.sqrt(np.mean((g.u_m_s-g.model_u)**2+(g.v_m_s-g.model_v)**2))),
            ensembles=int(g.ensemble.nunique()))
    a.out.mkdir(exist_ok=True,parents=True)
    dest=a.out/"shipboard_adcp_pairs.csv.gz"
    df.to_csv(dest,index=False,compression={"method":"gzip","mtime":0})
    (a.out/"shipboard_adcp.json").write_text(json.dumps(dict(native_files=source,model_utc_epoch_range=times[[0,-1]].tolist(),
        observation_manifest_sha256=digest(a.observations),geometry_sha256=digest(a.geometry),pairs_sha256=digest(dest),
        status=q["data_status"],observed_rows=len(df),matched_rows=int(df.model_u.notna().sum()),
        vertical_coordinates="Native cell mean sigma times true instantaneous mean water depth. Endpoint hold within water column.",
        scores=result),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("geometry","observations","out"):p.add_argument("--"+key,type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--history",type=Path,nargs="+")
    group.add_argument("--segments",type=Path)
    p.add_argument("--max-gap-hours",type=float,default=6)
    p.add_argument("--min-depth",type=float,default=.1)
    main(p.parse_args())
