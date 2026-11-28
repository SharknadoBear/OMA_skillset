"""Fit model and measured elevations on identical clocks from the regional ocean validator."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fvcom_tidal_validation import FREQUENCIES_CPH, harmonic_fit, resolvability


def subtidal_levels(frame):
    """Compare hourly Godin-filtered levels on identical, fully supported windows."""
    hourly=frame.loc[frame.epoch%3600==0].set_index("epoch")[["model_m","observed_m"]].sort_index()
    if hourly.index.has_duplicates:
        raise ValueError("Duplicate paired hourly gauge clock")
    result={"filter_hours":[24,24,25],"hourly_centers":0}
    if hourly.empty:
        return result
    clock=np.arange(hourly.index[0],hourly.index[-1]+3600,3600,dtype=np.int64)
    weights=np.convolve(np.convolve(np.ones(24)/24,np.ones(24)/24),np.ones(25)/25)
    if len(clock)<len(weights):
        return result
    model,obs=hourly.reindex(clock).to_numpy(dtype=float).T
    model=np.convolve(model,weights,mode="valid")
    obs=np.convolve(obs,weights,mode="valid")
    valid=np.isfinite(model)&np.isfinite(obs)
    if not valid.any():
        return result
    half=len(weights)//2
    centers=clock[half:-half][valid]
    model,obs=model[valid],obs[valid]
    diff=model-obs
    result.update(hourly_centers=int(len(diff)),
                  first_center_utc=pd.to_datetime(centers[0],unit="s",utc=True).isoformat(),
                  last_center_utc=pd.to_datetime(centers[-1],unit="s",utc=True).isoformat(),
                  bias_m=float(diff.mean()),rmse_m=float(np.sqrt(np.mean(diff**2))),centered_rmse_m=float(diff.std()),
                  model_variability_m=float(model.std()),observed_variability_m=float(obs.std()),
                  correlation=float(np.corrcoef(model,obs)[0,1]) if len(model)>2 and min(model.std(),obs.std())>1e-12 else None)
    return result


def compare(pairs, constituents):
    unknown=set(constituents)-set(FREQUENCIES_CPH)
    if unknown or len(constituents)!=len(set(constituents)) or not constituents:
        raise ValueError(f"Provide unique supported tidal names. Unknown: {sorted(unknown)}")
    results={}
    for name,group in pairs.groupby("station"):
        frame=group.dropna(subset=["epoch","model_m","observed_m"]).sort_values("epoch")
        if frame.epoch.duplicated().any() or len(frame)<3:
            raise ValueError(f"Insufficient or duplicate gauge records at {name}")
        time=pd.to_datetime(frame.epoch,unit="s",utc=True)
        hours=(time.iloc[-1]-time.iloc[0]).total_seconds()/3600
        retained,unresolved=resolvability(constituents,hours)
        if not retained or len(frame)<2*len(retained)+1:
            raise ValueError(f"Insufficient harmonic support at {name}")
        mod=harmonic_fit(time,frame.model_m.to_numpy(),retained)
        obs=harmonic_fit(time,frame.observed_m.to_numpy(),retained)
        rows={}
        for k in retained:
            error=(mod[k]["phase_deg"]-obs[k]["phase_deg"]+180)%360-180
            rows[k]=dict(model_m=mod[k]["amplitude"],observed_m=obs[k]["amplitude"],
                         amplitude_error_m=mod[k]["amplitude"]-obs[k]["amplitude"],
                         model_phase_deg=mod[k]["phase_deg"],observed_phase_deg=obs[k]["phase_deg"],
                         phase_error_deg=error,phase_lag_error_minutes=error/(6*FREQUENCIES_CPH[k]))
        diff=frame.model_m.to_numpy()-frame.observed_m.to_numpy()
        results[str(name)]=dict(count=len(frame),start_utc=time.iloc[0].isoformat(),duration_hours=hours,
                                elevation_bias_m=float(diff.mean()),rmse_m=float(np.sqrt(np.mean(diff**2))),
                                centered_rmse_m=float(diff.std()),harmonics=rows,unresolved=unresolved,
                                subtidal=subtidal_levels(frame))
    if not results:
        raise ValueError("No paired model and observed water levels")
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",required=True,type=Path)
    p.add_argument("--constituents",required=True,nargs="+")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    names=[s.upper() for s in a.constituents]
    with a.pairs.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    scores=compare(pd.read_csv(a.pairs,dtype={"station":str}),names)
    out=dict(schema="regional_ocean_gauge_harmonics_v1",pairs_sha256=digest,priority=names,
             phase_reference="Lag from the first paired UTC epoch for each station",
             gauges=scores)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
