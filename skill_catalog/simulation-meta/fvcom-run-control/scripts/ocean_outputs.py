"""Qualify native clock coverage and reusable 3-D checkpoints from a completed ocean attempt."""
import argparse
import csv
from datetime import timedelta
import json
from pathlib import Path

from audit_fvcom_production import (FAILURE, nc_audit, parse_namelist, parse_utc, required_fields,
                                    restart_state_audit, sha256, time_audit)
import netCDF4 as nc
from fvcom_time_anchor import audit_restart, exact_clock, resolve_anchor


def seconds(namelist, key):
    unit, val = namelist[key].split("=")
    scale = {"seconds":1, "minutes":60, "hours":3600,"days":86400}[unit.lower()]
    dt = float(val)*scale
    if not dt.is_integer() or dt<=0:
        raise ValueError(f"Expected a positive whole-second output interval at {key}")
    return int(dt)


def collect(attempt, accounting, histories, stations, restarts):
    attempt = attempt.resolve()
    facts = json.loads((attempt/"attempt_manifest.json").read_bytes())
    case = attempt/"case.json"
    launch = json.loads((attempt/"launch_identity.json").read_bytes())
    job = str(launch["job_id"])
    if (facts["schema"]!="fvcom_ocean_attempt_v1" or sha256(case)!=facts["case_sha256"]
        or any(facts.get(k)!=v for k,v in json.loads(case.read_bytes()).items())
        or any(launch[k]!=facts[k] for k in ("case_sha256","executable_sha256","mpi_ranks"))
        or (attempt.name!=facts["name"])):
        raise ValueError("Native launch, case and attempt differ")
    with accounting.open(newline="") as stream:
        rows = list(csv.DictReader(stream,delimiter="|"))
    for identifier in (job,job+".0"):
        matched=[r for r in rows if r.get("JobID",r.get("JobIDRaw"))==identifier]
        if len(matched)!=1 or matched[0]["State"]!="COMPLETED" or matched[0]["ExitCode"]!="0:0":
            raise ValueError(f"Expected successful Slurm accounting for {identifier}")
    model_stdout = (attempt/"stdout.log").read_text(errors="replace")
    if "TADA!" not in model_stdout or FAILURE.search(model_stdout):
        raise ValueError("FVCOM completion check failed")
    nml = attempt/(facts["case_name"]+"_run.nml")
    if sha256(nml)!=facts["namelist_sha256"]:
        raise ValueError("Namelist changed")
    params=parse_namelist(nml)
    start,end=map(parse_utc,(params["START_DATE"],params["END_DATE"]))
    if (start,end)!=tuple(parse_utc(facts[k]) for k in ("start_utc","end_utc")):
        raise ValueError("Case and namelist interval differ")
    step=float(params["EXTSTEP_SECONDS"])*int(params["ISPLIT"])
    anchor=resolve_anchor(params,nml,expected_sha256=facts["inputs"][params["STARTUP_FILE"]]["sha256"])
    length=(end-start).total_seconds()
    outputs={}
    for kind,paths,interval in (("grid",histories,"NC_OUT_INTERVAL"),("station",stations,"OUT_INTERVAL")):
        cadence=seconds(params,interval)
        if not paths or length%cadence or any(p.resolve().parent!=attempt.resolve() for p in paths):
            raise ValueError(f"Incomplete {kind} file specification")
        outputs[kind]=time_audit(paths,start,end,step,1+int(length/cadence),cadence,anchor=anchor,
                                 require_exact_clock=kind=="grid",require_station_clock=kind=="station")
    outputs["station_fields"]=nc_audit(stations,required_fields(params,"station"))
    dates = {}
    for p in restarts:
        if p.resolve().parent!=attempt.resolve():
            raise ValueError("Restart outside producing attempt")
        with nc.Dataset(p) as ds:
            clocks=exact_clock(ds)
        audit_restart(p,anchor,step,clocks[-1])
        for index,t in enumerate(clocks):
            if t in dates:
                raise ValueError(f"Ambiguous checkpoint {t}")
            dates[t] = (p,index)
    cadence = seconds(params,"RST_OUT_INTERVAL")
    first = parse_utc(params["RST_FIRST_OUT"])
    if not (start<=first<=end) or (end-first).total_seconds()%cadence:
        raise ValueError("Terminal restart must fall on the native restart schedule")
    expected = [first+timedelta(seconds=k*cadence) for k in range(1+int((end-first).total_seconds()/cadence))]
    if sorted(dates)!=expected:
        raise ValueError("Native checkpoint set differs from the scheduled dates")
    states=restart_state_audit(restarts,params)
    digests={Path(r["path"]):r["sha256"] for r in states}
    checkpoints=[dict(status="verified",path=str(dates[t][0].resolve()),record_index=dates[t][1],
                      sha256=digests[dates[t][0]],utc=t.isoformat(),job_id=job) for t in expected]
    return dict(schema="fvcom_ocean_outputs_v1",status="verified",job_id=job,case_sha256=facts["case_sha256"],
                accounting_sha256=sha256(accounting),time_anchor=anchor,outputs=outputs,checkpoints=checkpoints,
                restart_state=states)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("attempt","accounting","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("history","station","restart"):
        parser.add_argument("--"+name,nargs="+",type=Path,required=True)
    a=parser.parse_args()
    result=collect(a.attempt,a.accounting,a.history,a.station,a.restart)
    a.output.mkdir(parents=True,exist_ok=True)
    for name,value in (("outputs",result),("terminal_restart",result["checkpoints"][-1])):
        (a.output/(name+".json")).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
