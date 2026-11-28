"""Compare Rayleigh-resolvable gauge harmonics on identical UTC and finite support."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from lake_native_io import digest


def harmonic_scores(table, comparison, tidal_scripts, names):
    if tidal_scripts:
        sys.path.insert(0,str(tidal_scripts))
    engine=importlib.import_module("fvcom_tidal_validation")
    frequencies=engine.FREQUENCIES_CPH
    if not names or set(names)-set(frequencies) or len(set(names))!=len(names):
        raise ValueError("unknown or duplicate constituent in requested priority")
    result={}
    for station, group in table.groupby("station"):
        group=group.dropna(subset=["observed_m",comparison]).sort_values("utc")
        t=pd.to_datetime(group.utc,utc=True)
        if len(t)<3:
            result[station]=dict(status="insufficient_paired_time",pairs=len(t));continue
        hours=(t-t.iloc[0]).dt.total_seconds().to_numpy()/3600.
        delta=np.diff(hours)
        if np.min(delta)<=0:
            raise ValueError("duplicate or reversed gauge clock")
        interval=float(np.median(delta))
        duration=hours[-1]
        coverage=len(t)/(1+duration/interval)
        record=dict(pairs=len(t),epoch_UTC=t.iloc[0].isoformat(),end_UTC=t.iloc[-1].isoformat(),
                    duration_hours=duration,median_interval_hours=interval,clock_coverage=coverage)
        result[station]=record
        # Six-hour history cannot robustly distinguish semidiurnal phase. Short test
        # windows and sparse tide records keep their time-domain score and no fit.
        if interval>1.001 or duration<14*24 or coverage<.70:
            record["status"]="insufficient_temporal_resolution_or_coverage";continue
        resolved,unresolved=engine.resolvability(names,duration)
        obs=engine.harmonic_fit(t,group.observed_m.to_numpy(float),resolved)
        mod=engine.harmonic_fit(t,group[comparison].to_numpy(float),resolved)
        record.update(status="fitted",rayleigh_cph=1/duration,unresolved=unresolved,components={})
        for name in resolved:
            aa,bb=obs[name],mod[name]
            record["components"][name]=dict(observed_amplitude_m=aa["amplitude"],comparison_amplitude_m=bb["amplitude"],
                amplitude_difference_m=bb["amplitude"]-aa["amplitude"],observed_phase_deg=aa["phase_deg"],
                comparison_phase_deg=bb["phase_deg"],phase_difference_deg=(bb["phase_deg"]-aa["phase_deg"]+180)%360-180,
                complex_amplitude_difference_m=float(np.hypot(bb["cos"]-aa["cos"],bb["sin"]-aa["sin"])))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",type=Path,required=True,help="Native gauge_pairs.csv.gz, or prepared gauges.csv.gz for a prediction-only reference assessment")
    p.add_argument("--comparison",choices=("model_m","astronomical_m"),default="model_m")
    p.add_argument("--tidal-scripts",type=Path,help="fvcom-tidal-validation scripts directory; omit if available on PYTHONPATH")
    p.add_argument("--constituents",nargs="+",default="M2 K1 O1 S2 N2 Q1 K2 P1 M4 MS4 MN4 MF MM".split())
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=pd.read_csv(a.pairs,dtype={"station":str})
    result=harmonic_scores(data,a.comparison,a.tidal_scripts,a.constituents)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(dict(schema="fvcom_hawaii_paired_harmonics_v1",pairs_sha256=digest(a.pairs),
        comparison=a.comparison,priority=a.constituents,
        phase_reference="Fit A*cos(omega*(t-first common UTC)-phase). Phase errors wrapped to [-180,180) degrees. One intercept, no nodal corrections; paired comparisons share reference and support.",
        stations=result),indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v["status"] for k,v in result.items()}))


if __name__=="__main__":
    main()
