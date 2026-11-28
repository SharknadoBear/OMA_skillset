"""Read the first prescribed elevation tendency on the full child for a dated ocean startup."""
import argparse
from datetime import timedelta
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from lake_initial import complete, native_times, sha


def build(startup, sources, cadence, output):
    if cadence<=0 or not sources:
        raise ValueError("Supply positive knot spacing and dated full-child parent fields")
    with nc.Dataset(startup) as src:
        clocks=native_times(src)
        if len(clocks)!=1:
            raise ValueError("Expected one dated native startup record")
        center=clocks[0]
        eta=complete(src["zeta"],0)
        lon,lat=(complete(src[k]).astype(float) for k in ("lon","lat"))
        nv=complete(src["nv"])
        if center.microsecond:
            raise ValueError("Expected a native clock on whole UTC seconds")
    required=[center+timedelta(seconds=i*cadence) for i in (-1,0,1)]
    levels={}
    for path in sources:
        with nc.Dataset(path) as f:
            xx,yy=(complete(f[k]).astype(float) for k in ("lon","lat"))
            if (xx.shape!=lon.shape or yy.shape!=lat.shape or not np.array_equal(complete(f["nv"]),nv)
                    or np.any(abs((xx-lon+180.)%360.-180.)>2e-5) or np.any(abs(yy-lat)>2e-5)
                    or f["zeta"].dimensions!=("time","node")):
                raise ValueError(f"Parent node indexing differs from the native mesh in {path}")
            for i,date in enumerate(native_times(f)):
                if date in required:
                    value=complete(f["zeta"],i).astype(float)
                    if date in levels and not np.array_equal(levels[date],value):
                        raise ValueError(f"Conflicting parent elevations at {date}")
                    levels[date]=value
    if len(levels)!=3:
        raise ValueError("Need parent elevations one knot before, at and after startup")
    data=np.stack([levels[t] for t in required])
    if not np.array_equal(data[1].astype(eta.dtype),eta):
        raise ValueError("Starting parent elevations do not reproduce the actual native startup")
    output.mkdir(parents=True,exist_ok=True)
    file=output/"initial_ssh_tendency.npz"
    receipt=output/"initial_ssh_tendency.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    stamp=np.array([int(t.timestamp()) for t in required],dtype="i8")
    with file.open("xb") as stream:
        np.savez_compressed(stream,node_id=np.arange(1,len(eta)+1,dtype="i4"),epoch_utc_s=stamp,
                            zeta_knots_m=data.astype(eta.dtype),total_right_m_s=(data[2]-data[1])/cadence,
                            total_left_m_s=(data[1]-data[0])/cadence,total_central_m_s=(data[2]-data[0])/(2*cadence))
    report=dict(schema="fvcom_nodal_parent_ssh_tendency_v1",status="verified",utc=center.isoformat(),
                inputs=dict(startup=sha(startup),full_child_parent=[dict(path=str(p),sha256=sha(p)) for p in sources]),
                node_count=len(eta),utc_seconds=stamp.tolist(),npz_sha256=sha(file))
    receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--startup",type=Path,required=True)
    parser.add_argument("--sources",type=Path,nargs="+",required=True)
    parser.add_argument("--cadence-seconds",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.startup,args.sources,args.cadence_seconds,args.output),indent=2))
