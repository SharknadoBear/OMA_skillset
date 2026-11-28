"""Resolve ordered attempts and prove repeated native endpoints agree before deduplication."""
import json
from pathlib import Path

import netCDF4
import numpy as np

from lake_native_io import digest


def ordered_inputs(args):
    manifest=getattr(args,"segments",None)
    direct=getattr(args,"history",None)
    if manifest is None:
        if not direct:
            raise ValueError("provide --history or --segments")
        return list(direct),list(getattr(args,"station",None) or []),None
    if direct or getattr(args,"station",None):
        raise ValueError("use one source of native history and station file order")
    document=json.loads(manifest.read_bytes())
    if document.get("schema")!="fvcom_ocean_score_segments_v1" or not document.get("attempts"):
        raise ValueError("expected a nonempty fvcom_ocean_score_segments_v1 manifest")
    histories=[];stations=[];roles=[]
    for record in document["attempts"]:
        root=(manifest.parent/record["directory"]).resolve()
        h=[root/name for name in record["history"]] if "history" in record else sorted(root.glob("hawaii_[0-9][0-9][0-9][0-9].nc"))
        s=[root/name for name in record["station"]] if "station" in record else sorted(root.glob("hawaii_station_timeseries*.nc"))
        if not h or not all(p.is_file() for p in [*h,*s]):
            raise ValueError(f"native segment missing one or more declared products in {root}")
        receipts={p.name:digest(p) for p in (root/"attempt_manifest.json",root/"launch_identity.json") if p.is_file()}
        if record.get("receipt_sha256") and record["receipt_sha256"]!=receipts:
            raise ValueError(f"segment receipt hashes differ in {root}")
        roles.append(dict(directory=str(root),history=list(map(str,h)),station=list(map(str,s)),receipts=receipts))
        histories.extend(h);stations.extend(s)
    for files in (histories,stations):
        if len(files)!=len(set(files)):
            raise ValueError("file appears in more than one scored attempt")
    if stations and any(not r["station"] for r in roles):
        raise ValueError("station files must cover every listed attempt when station output is used")
    return histories,stations,dict(manifest_sha256=digest(manifest),attempts=roles)


FIELDS=("temp","salinity","zeta","u","v","ua","va","wet_nodes","wet_cells","ww","omega")


def write(path,report):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


def differences(a,b):
    """Count values/masks exactly, treating matching missing values as missing."""
    if a.shape!=b.shape:
        return dict(differing_shape=[list(a.shape),list(b.shape)])
    av=np.ma.asarray(a,dtype="float64").filled(np.nan)
    bv=np.ma.asarray(b,dtype="float64").filled(np.nan)
    mismatch=(av!=bv) & ~(np.isnan(av)&np.isnan(bv))
    finite=mismatch & np.isfinite(av) & np.isfinite(bv)
    return dict(different_values=int(mismatch.sum()),
        different_missingness=int((np.isnan(av)!=np.isnan(bv)).sum()),
        max_abs_difference=float(np.max(np.abs(av[finite]-bv[finite]))) if finite.any() else 0.)


def repeated(previous,following,kind):
    prev,i=previous;cur,j=following
    fields={}; absent=[]
    with netCDF4.Dataset(prev) as a,netCDF4.Dataset(cur) as b:
        if kind=="station":
            for name in ("name_station","lon","lat","h","siglay"):
                if name in a.variables or name in b.variables:
                    if name not in a.variables or name not in b.variables or not np.array_equal(a[name][:],b[name][:]):
                        fields[name]={"static_variable_changed":True}
        for key in FIELDS:
            present=[key in f.variables and "time" in f[key].dimensions for f in (a,b)]
            if all(present):
                if a[key].dimensions!=b[key].dimensions or a[key].dimensions[0]!="time":
                    fields[key]={"dimensions_changed":True}
                else:
                    fields[key]=differences(a[key][i],b[key][j])
            elif any(present):
                fields[key]={"availability_changed":True}
            else:
                absent.append(key)
    ok=bool(fields) and all(v.get("different_values")==0 for v in fields.values())
    return dict(previous_file=str(prev),previous_record=i,next_file=str(cur),next_record=j,
        fields=fields,absent_from_both=absent,decision="keep_previous_identical" if ok else "reject_mismatched_endpoint")


def index_native(files,reader,kind,out,provenance,geometry_guard=None):
    entries={};seams=[]
    report=dict(schema="fvcom_native_scoring_seams_v1",kind=kind,status="checking",ordered_attempts=provenance,
        seams=seams,files=[],deduplicated_records=0)
    last=None
    try:
        for path in files:
            with netCDF4.Dataset(path) as ds:
                if geometry_guard is not None:geometry_guard(ds)
                times=np.asarray(reader(ds),dtype="int64")
            if not len(times) or (np.diff(times)<=0).any():
                raise ValueError(f"nonmonotone or empty {kind} clock in {path}")
            report["files"].append(dict(path=str(path),first_epoch=int(times[0]),last_epoch=int(times[-1]),records=len(times)))
            if last is not None and times[0]<last:
                raise ValueError(f"{kind} segments overlap across more than one endpoint: {path} begins before previous end")
            for i,t in enumerate(times):
                t=int(t)
                if t in entries:
                    seam=repeated(entries[t],(path,i),kind)
                    seams.append(dict(epoch=t,**seam))
                    if seam["decision"]!="keep_previous_identical":
                        raise ValueError(f"different native {kind} endpoint at epoch {t}; see {out}")
                    report["deduplicated_records"]+=1
                else:
                    entries[t]=(path,i)
            last=int(times[-1])
        report.update(status="verified",unique_records=len(entries))
    except (OSError,KeyError,ValueError) as exc:
        report.update(status="rejected",error=str(exc))
        write(out,report)
        raise
    write(out,report)
    return entries
