"""Score spherical FVCOM history against gauge, HFR and moving CTD observations.

Inputs are the checksum-bound fixed-station map and prepared observation tables.
Use --help for CLI options. Native history variables follow FVCOM 4.3 names.
"""
import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from lake_native_io import digest, require, station_clock, values
from hawaii_validation_segments import index_native, ordered_inputs


def clock(ds):
    if "Itime" in ds.variables and "Itime2" in ds.variables:
        seconds = (np.asarray(ds["Itime"][:], dtype="int64") - 40587) * 86400.
        times = seconds + np.asarray(ds["Itime2"][:], dtype="int64") / 1000
    elif "Times" in ds.variables:
        times = pd.to_datetime(netCDF4.chartostring(ds["Times"][:]), utc=True).as_unit("s").asi8
    else:
        raise ValueError("Full history requires split MJD or native Times")
    require(np.all(np.abs(times - np.rint(times)) < .002), "subsecond native history clock")
    times = np.rint(times).astype("int64")
    require(np.all(np.diff(times) > 0), "history file has duplicate or reversed UTC")
    return times


def guard_geometry(ds, geo):
    for k in ("lon", "lat", "h"):
        a, b = values(ds[k][:]), values(geo[k][:])
        require(a.shape == b.shape, f"unexpected {k} shape")
        delta = (a-b+180) % 360-180 if k == "lon" else a-b
        require(np.all(np.abs(delta) < (2e-3 if k == "h" else 3e-5)), f"history {k} disagrees with frozen mesh")
    require(np.array_equal(ds["nv"][:], geo["nv"][:]), "history native element order differs")
    require(np.allclose(ds["siglay"][:], geo["siglay"][:], atol=3e-6, rtol=0), "native sigma differs")
    require(ds["temp"].dimensions == ("time","siglay","node") and
            ds["salinity"].dimensions == ("time","siglay","node"), "unrecognized native T/S dimensions")
    require(ds["u"].dimensions == ("time","siglay","nele") and
            ds["v"].dimensions == ("time","siglay","nele"), "unrecognized native U/V dimensions")


def at_depth(samples, zeta, h, sigma, t, s, wet):
    """Interpolate a horizontal triangle on native sigma surfaces, then to CTD depth."""
    weights = samples[["w0","w1","w2"]].to_numpy()
    nodes = samples[["n0","n1","n2"]].to_numpy(int)
    depth = samples.depth_m.to_numpy()
    def horizontal(a):
        return np.einsum("kij,ij->ik", a[:,nodes], weights)
    total = h + zeta
    z = horizontal(-sigma * total)
    temp, salt = horizontal(t), horizontal(s)
    col = (total[nodes]*weights).sum(axis=1)
    valid = (wet[nodes].all(axis=1) & np.isfinite(z).all(axis=1) &
             (np.diff(z,axis=1)>0).all(axis=1) & (depth >= 0) & (depth <= col))
    i = np.arange(len(depth))
    lo = ((z < depth[:,None]).sum(axis=1)-1).clip(0,z.shape[1]-2)
    dz = z[i,lo+1] - z[i,lo]
    frac = np.divide(depth-z[i,lo],dz,out=np.zeros(len(i)),where=dz>0).clip(0,1)
    a = temp[i,lo]*(1-frac) + temp[i,lo+1]*frac
    b = salt[i,lo]*(1-frac) + salt[i,lo+1]*frac
    return np.where(valid,a,np.nan), np.where(valid,b,np.nan), (depth<z[:,0]) | (depth>z[:,-1])


def metrics(observed, modeled):
    a,b=np.asarray(observed,float),np.asarray(modeled,float)
    ok=np.isfinite(a+b)
    a,b=a[ok],b[ok]
    if not len(a):
        return {"n":0}
    d=b-a
    return dict(n=len(d), bias=float(d.mean()), rmse=float(np.sqrt(np.mean(d*d))),
                centered_rmse=float(np.sqrt(np.mean((d-d.mean())**2))), mae=float(np.abs(d).mean()),
                correlation=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None)


def gauge_scores(pairs):
    results={}
    for key,g in pairs.dropna(subset=["model_m"]).groupby("station"):
        results[str(key)] = dict(level=metrics(g.observed_m,g.model_m),
                                astronomical_reference=metrics(g.observed_m,g.astronomical_m))
    return results


def radar_pairs(radar, clocks, cells, surface, max_gap):
    """Pair observations with wet top-layer vectors on their native element."""
    times = radar.epoch.to_numpy()
    right = np.searchsorted(clocks, times).clip(0, len(clocks) - 1)
    exact = times == clocks[right]
    left = np.where(exact, right, np.maximum(right - 1, 0))
    span = clocks[right] - clocks[left]
    supported = (times >= clocks[0]) & (times <= clocks[-1]) & (span <= max_gap)
    indices = np.searchsorted(cells, radar.cell_id.to_numpy(dtype=int) - 1)
    weight = (times - clocks[left]) / np.maximum(span, 1)
    predicted = (1 - weight[:, None]) * surface[left, indices] + weight[:, None] * surface[right, indices]
    predicted[~supported] = np.nan
    return radar.assign(model_u=predicted[:, 0], model_v=predicted[:, 1], exact_native_clock=exact,
                        bracket_left_epoch=np.where(supported, clocks[left], np.nan),
                        bracket_right_epoch=np.where(supported, clocks[right], np.nan))


def vector_scores(pairs):
    result = {}
    for site, rows in pairs.groupby("site"):
        g = rows.dropna(subset=["model_u", "model_v", "u_m_s", "v_m_s"])
        stats = dict(available_vectors=len(rows), matched_vectors=len(g), unique_hours=g.epoch.nunique(),
                     native_elements=g.cell_id.nunique())
        if len(g):
            stats.update(east=metrics(g.u_m_s, g.model_u), north=metrics(g.v_m_s, g.model_v),
                         vector_rmse_m_s=float(np.sqrt(np.mean((g.u_m_s-g.model_u)**2 + (g.v_m_s-g.model_v)**2))))
        result[site] = stats
    return result


def station_levels(files, cadence, gauges, stations, wet_series, max_gap, min_depth, owners):
    records=[]
    clocks=np.asarray(sorted(wet_series))
    mask_history=np.array([wet_series[c] for c in clocks])
    for path in files:
        with netCDF4.Dataset(path) as ds:
            ts, _=station_clock(ds,cadence)
            keep=np.array([owners[int(t)]==(path,i) for i,t in enumerate(ts)])
            ids=[r.tobytes().decode("ascii").strip(" \x00") for r in ds["name_station"][:]]
            require(len(ids)==len(set(ids)), "duplicate native station identifiers")
            z=values(ds["zeta"][:])
            for i,s in enumerate(stations):
                key=s["id"]
                require(key in ids, f"station {key} absent from {path}")
                j=ids.index(key)
                require(abs((float(ds["lon"][j])-s["element_lon"]+180)%360-180)<5e-4 and
                        abs(float(ds["lat"][j])-s["element_lat"])<5e-4,"station geometry mismatch")
                right=np.searchsorted(clocks,ts).clip(0,len(clocks)-1)
                left=np.where(clocks[right]==ts,right,np.maximum(right-1,0))
                wet=(ts>=clocks[0]) & (ts<=clocks[-1]) & (clocks[right]-clocks[left]<=max_gap)
                wet &= mask_history[left,i] & mask_history[right,i] & (float(ds["h"][j])+z[:,j]>min_depth)
                records.append(pd.DataFrame(dict(epoch=ts[keep],station=key,model_m=np.where(wet,z[:,j],np.nan)[keep])))
    a=pd.concat(records).drop_duplicates()
    require(not a.duplicated(["epoch","station"]).any(),"overlapping station values disagree")
    return gauges.merge(a,on=["epoch","station"],how="left",validate="one_to_one")


def _score(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    qc=json.loads(args.observations.read_bytes())
    require(qc["geometry_sha256"]==digest(args.geometry) and qc["stations_sha256"]==digest(args.mapping),
            "observation package is bound to different geometry or station map")
    for k,v in qc["outputs"].items():
        require(digest(args.observations.parent/k)==v, f"observation table hash mismatch: {k}")
    stations=[s for s in json.loads(args.mapping.read_bytes())["stations"] if s["use"]=="MSL water level"]
    gauge=pd.read_csv(args.observations.parent/"gauges.csv.gz",dtype={"station":str})
    gauge["epoch"]=pd.to_datetime(gauge.utc,utc=True).array.as_unit("s").asi8
    radar=pd.read_csv(args.observations.parent/"hfr.csv.gz")
    glider=pd.read_csv(args.observations.parent/"sg513.csv.gz")
    history_files,station_files,segment_provenance=ordered_inputs(args)
    input_hashes={}
    with netCDF4.Dataset(args.geometry) as geo:
        tri=np.asarray(geo["nv"][:],int).T-1
        for path in history_files:
            input_hashes[str(path)]=digest(path)
        history=index_native(history_files,clock,"history",out/"history_seams.json",segment_provenance,
                             lambda ds:guard_geometry(ds,geo))
    clocks=np.array(sorted(history))
    require(len(clocks)>0,"no native times")
    model_start,model_end=int(clocks[0]),int(clocks[-1])
    # All prepared data are in the scoring month. Exclude spin-up records from the workload.
    n0=np.searchsorted(clocks,int(gauge.epoch.min()),"right")-1
    n1=np.searchsorted(clocks,int(gauge.epoch.max()),"left")+1
    clocks=clocks[max(0,n0):n1]
    if getattr(args,"require_month",False):
        begin=int(pd.Timestamp("2025-09-01",tz="UTC").timestamp())
        finish=int(pd.Timestamp("2025-10-01",tz="UTC").timestamp())
        require(begin in clocks and finish in clocks,"September validation requires both native endpoints")
        month=clocks[(clocks>=begin)&(clocks<=finish)]
        require(np.diff(month).max()<=args.max_gap_hours*3600,"September native history has a gap")
    radar_cells=np.unique(radar.cell_id.to_numpy(dtype=int)-1)
    require(np.all((radar_cells>=0)&(radar_cells<len(tri))),"radar mapped to an unavailable native element")
    radar_surface=np.full((len(clocks),len(radar_cells),2),np.nan)
    ct=glider.epoch.to_numpy()
    right=np.searchsorted(clocks,ct).clip(0,len(clocks)-1)
    left=np.where(clocks[right]==ct,right,np.maximum(right-1,0))
    span=clocks[right]-clocks[left]
    eligible=(ct>=clocks[0])&(ct<=clocks[-1])&(span<=args.max_gap_hours*3600)
    alpha=(ct-clocks[left])/np.maximum(span,1)
    tt=np.full((2,len(ct)),np.nan); ss=tt.copy()
    outer=np.zeros((2,len(ct)),bool)
    gcells=glider.cell_id.to_numpy(int)-1
    gnodes=np.unique(tri[gcells])
    for j in range(3):
        glider[f"n{j}"]=np.searchsorted(gnodes,tri[gcells,j])
    gauge_cells=np.array([s["cell_id"]-1 for s in stations])
    fixed=[]; wet_series={}
    times_by_path={}
    for j,t in enumerate(clocks):
        path,i=history[int(t)]
        times_by_path.setdefault(path,[]).append((j,int(t),i))
    for path,records in times_by_path.items():
        with netCDF4.Dataset(path) as ds:
            h=values(ds["h"][:])
            sig=values(ds["siglay"][:,gnodes])
            for j,t,i in records:
                z=values(ds["zeta"][i])
                wet_nodes=np.isfinite(z)&(z+h>args.min_depth)
                if "wet_nodes" in ds.variables:
                    wet_nodes &= values(ds["wet_nodes"][i])==1
                wet=wet_nodes[tri].all(axis=1)
                if "wet_cells" in ds.variables:
                    wet &= values(ds["wet_cells"][i])==1
                wet_series[t]=wet[gauge_cells]
                if not station_files:
                    fixed.extend(dict(epoch=t, station=s["id"],model_m=float(z[tri[c]].mean()) if wet[c] else np.nan)
                                 for s,c in zip(stations,gauge_cells))
                for component,k in enumerate(("u","v")):
                    velocity=values(ds[k][i,0,:])[radar_cells]
                    radar_surface[j,:,component]=np.where(wet[radar_cells],velocity,np.nan)
                at=[np.flatnonzero(eligible & (a==j)) for a in (left,right)]
                if any(map(len,at)):
                    T,S=[values(ds[k][i,:,gnodes]) for k in ("temp","salinity")]
                    for side,which in enumerate(at):
                        if len(which):
                            a,b,edge=at_depth(glider.iloc[which],z[gnodes],h[gnodes],sig,T,S,wet_nodes[gnodes])
                            tt[side,which]=np.where(wet[gcells[which]],a,np.nan)
                            ss[side,which]=np.where(wet[gcells[which]],b,np.nan)
                            outer[side,which]=edge
    if station_files:
        owners=index_native(station_files,lambda ds:station_clock(ds,args.station_cadence)[0],"station",
                            out/"station_seams.json",segment_provenance)
        for path in station_files:
            input_hashes[str(path)]=digest(path)
        gp=station_levels(station_files,args.station_cadence,gauge,stations,wet_series,
                          args.max_gap_hours*3600,args.min_depth,owners)
    else:
        gp=gauge.merge(pd.DataFrame(fixed),on=["epoch","station"],how="left",validate="one_to_one")
    glider["model_theta0_degC"]=tt[0]*(1-alpha)+tt[1]*alpha
    glider["model_salinity"]=ss[0]*(1-alpha)+ss[1]*alpha
    glider["outer_midpoint_hold"]=outer.any(axis=0)&np.isfinite(glider.model_salinity)
    glider["depth_bin"]=pd.cut(glider.depth_m,[0,50,100,200,300,500,np.inf],include_lowest=True)
    hourly=radar_pairs(radar,clocks,radar_cells,radar_surface,args.max_gap_hours*3600)
    vp=hourly[hourly.exact_native_clock]
    ts={}
    for name,g in glider.groupby("depth_bin",observed=True):
        means=g.dropna(subset=["model_salinity","model_theta0_degC"]).groupby("profile").mean(numeric_only=True)
        ts[str(name)]=dict(temperature_C=metrics(g.theta0_degC,g.model_theta0_degC),
            practical_salinity=metrics(g.practical_salinity,g.model_salinity),
            profile_mean_temperature_C=metrics(means.theta0_degC,means.model_theta0_degC),
            profile_mean_practical_salinity=metrics(means.practical_salinity,means.model_salinity))
    def put(frame,name):
        frame.to_csv(out/name,index=False,compression={"method":"gzip","mtime":0})
    put(gp.dropna(subset=["model_m"]),"gauge_pairs.csv.gz")
    put(glider.drop(columns=["n0","n1","n2"]),"glider_pairs.csv.gz")
    put(vp,"radar_pairs.csv.gz")
    put(hourly,"radar_hourly_pairs.csv.gz")
    matched=dict(gauges=int(gp.model_m.notna().sum()),glider=int(glider.model_salinity.notna().sum()),
                 radar=int((vp.model_u.notna()&vp.model_v.notna()).sum()))
    result=dict(schema="fvcom_ocean_instrument_validation_v1",status="verified",native_files=input_hashes,
        observation_manifest_sha256=digest(args.observations),geometry_sha256=digest(args.geometry),
        native_utc_range_seconds=[model_start,model_end],matched=matched,
        gauge_water_level_m=gauge_scores(gp), profile_depth_bins=ts, radar_m_s=vector_scores(vp),
        radar_hourly_m_s=vector_scores(hourly),
        seam_reports={k:digest(out/k) for k in (["history_seams.json","station_seams.json"] if station_files else ["history_seams.json"])},
        gauge_clock="native station with wet history at both bounding times and station total depth" if station_files
                    else "exact native full-field clock; wet element mean elevation",
        notes=["Datum offset remains in raw model-minus-station MSL bias; centered RMSE removes paired means.",
               "Glider T is surface-referenced potential temperature, salinity practical. Vertical thickness includes native zeta.",
               "HF radar represents the upper 0.5 m. The model comparison uses its top layer. radar_m_s uses coincident outputs. "
               "radar_hourly_m_s also uses linearly interpolated velocities between two wet outputs within the selected maximum gap."],
        outputs={n:digest(out/n) for n in ["gauge_pairs.csv.gz","glider_pairs.csv.gz","radar_pairs.csv.gz","radar_hourly_pairs.csv.gz"]})
    (out/"validation.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(matched))


def score(args):
    args.out.mkdir(parents=True,exist_ok=True)
    report=args.out/"validation.json"
    report.write_text(json.dumps({"schema":"fvcom_ocean_instrument_validation_v1","status":"checking"})+"\n")
    try:
        _score(args)
    except (ValueError, OSError, KeyError) as exc:
        report.write_text(json.dumps(dict(schema="fvcom_ocean_instrument_validation_v1",
            status="rejected",error=str(exc)),indent=2)+"\n")
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("observations","geometry","mapping","out"):
        p.add_argument("--"+k,type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--history",type=Path,nargs="+")
    group.add_argument("--segments",type=Path,help="fvcom_ocean_score_segments_v1 JSON preserving attempt order")
    p.add_argument("--station",type=Path,nargs="+")
    p.add_argument("--require-month",action="store_true",help="Require both September 2025 endpoints and bounded native clock gaps")
    p.add_argument("--station-cadence",type=int,default=360,help="Station output interval in seconds")
    p.add_argument("--max-gap-hours",type=float,default=6,help="Longest native history interval used for a CTD pair")
    p.add_argument("--min-depth",type=float,default=.05,help="Native minimum wet depth in metres")
    score(p.parse_args())


if __name__=="__main__":
    main()
