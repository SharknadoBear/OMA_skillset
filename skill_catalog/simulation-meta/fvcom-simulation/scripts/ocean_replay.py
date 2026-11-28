"""Compare FVCOM ocean histories or restarts at the same native clocks and grid indices."""
import argparse
from datetime import timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from lake_physics import utc
from ocean_history import array
from ocean_spinup import records


FIELDS = {"zeta":"wet_nodes", "temp":"wet_nodes", "salinity":"wet_nodes",
          "ua":"wet_cells", "va":"wet_cells", "u":"wet_cells", "v":"wet_cells"}
STATIC = ("nv", "h", "lon", "lat", "siglev")


def compare(reference, replay, start, end, cadence, limits=None):
    start, end = utc(start), utc(end)
    span = (end-start).total_seconds()
    if span<0 or cadence<=0 or span%cadence:
        raise ValueError("Invalid expected native clock")
    clock = [start+timedelta(seconds=cadence*i) for i in range(1+int(span/cadence))]
    pair = [records(paths,start,end) for paths in (reference,replay)]
    if any(sorted(index)!=clock for index in pair):
        raise ValueError("Incomplete synchronized records")
    if limits is not None and (set(limits)!=set(FIELDS) or
            any(not np.isfinite(v) or v<0 for v in limits.values())):
        raise ValueError("Supply one finite nonnegative maximum error limit per field")
    verified = set()
    series = []
    totals = {name:[0,0.,0.] for name in FIELDS}
    locations = {}
    mismatches = dict(wet_nodes=0,wet_cells=0)
    for t in clock:
        (pa,i),(pb,j) = [idx[t] for idx in pair]
        with nc.Dataset(pa) as a,nc.Dataset(pb) as b:
            if (pa,pb) not in verified:
                for name in STATIC:
                    if a[name].dimensions != b[name].dimensions or not np.array_equal(array(a[name]),array(b[name])):
                        raise ValueError(f"Native geometry differs at {name}")
                verified.add((pa,pb))
            masks, delta, row = {}, {}, {"utc":t.isoformat()}
            for name in mismatches:
                one,two = array(a[name],i),array(b[name],j)
                if not np.isin(one,[0,1]).all() or not np.isin(two,[0,1]).all():
                    raise ValueError(f"Invalid native {name}")
                masks[name] = (one==1)&(two==1)
                if not masks[name].any():
                    raise ValueError(f"No common {name}")
                delta[name] = int(np.count_nonzero(one!=two))
                mismatches[name] += delta[name]
            for name,support in FIELDS.items():
                one,two = a[name],b[name]
                if one.dimensions != two.dimensions or one.dimensions[-1] != ("node" if support=="wet_nodes" else "nele"):
                    raise ValueError(f"Incompatible location of {name}")
                diff = array(two,j)[...,masks[support]]-array(one,i)[...,masks[support]]
                if not np.isfinite(diff).all():
                    raise ValueError(f"Nonfinite wet {name}")
                sq = float(np.vdot(diff,diff))
                peak_index = np.unravel_index(np.abs(diff).argmax(), diff.shape)
                signed = float(diff[peak_index])
                peak = abs(signed)
                location = {"node_id" if support=="wet_nodes" else "cell_id":
                            int(np.flatnonzero(masks[support])[peak_index[-1]])+1}
                if diff.ndim==2:
                    location["layer_from_surface"] = int(peak_index[0])+1
                row[name] = {"rms":float(np.sqrt(sq/diff.size)),"max_abs":peak,"peak_location":location}
                if name not in locations or peak>totals[name][2]:
                    locations[name] = {**location,"utc":t.isoformat(),"replay_minus_reference":signed}
                totals[name][0] += diff.size
                totals[name][1] += sq
                totals[name][2] = max(totals[name][2],peak)
            series.append({**row,"wet_mask_differences":delta})
    fields = {name:dict(samples=n,rms=float(np.sqrt(sq/n)),max_abs=peak,peak_location=locations[name])
              for name,(n,sq,peak) in totals.items()}
    status = "measured"
    if limits is not None:
        status = "passed" if not any(mismatches.values()) and all(fields[k]["max_abs"]<=v for k,v in limits.items()) else "failed"
    return dict(schema="fvcom_ocean_replay_v1",status=status,reference=list(map(str,reference)),replay=list(map(str,replay)),
                records=len(clock),wet_mask_differences=mismatches,fields=fields,max_abs_limits=limits,series=series)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","replay"):
        p.add_argument("--"+name,nargs="+",type=Path,required=True)
    p.add_argument("--start",required=True)
    p.add_argument("--end",required=True)
    p.add_argument("--cadence-seconds",type=int,required=True)
    p.add_argument("--limits",type=Path,help="JSON of predeclared maximum absolute differences for the seven prognostic fields")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    limits=json.loads(a.limits.read_bytes()) if a.limits else None
    result=compare(a.reference,a.replay,a.start,a.end,a.cadence_seconds,limits)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    raise SystemExit(int(result["status"]=="failed"))
