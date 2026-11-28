"""Reduce the hourly native external, surface and tracer ledgers from a closed ocean run."""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime,timedelta,timezone

import numpy as np

from audit_fvcom_production import parse_namelist,parse_utc,sha256

STAGES=["between_steps","advection_and_depth","node_match","positivity","vertical_diffusion",
        "halo_exchange","physical_obc","nesting_and_final"]
LAYOUT={
  "marine_external":(2,["outward_m3","external_pe_m3","external_wet_pe_m3"]),
  "marine_surface":(2,["wet_area_seconds","sensible_J","latent_J","net_longwave_J","absorbed_shortwave_J",
                        "net_heat_J","applied_net_J","transmitted_bed_J","internal_rain_dew_m3",
                        "internal_evap_m3","freshwater_heat_J"]),
  "marine_vapor":(2,["raw_rain_m3","dew_m3","vapor_loss_m3","vapor_latent_J","source_latent_J"]),
  "nest_updates":(3,["all_rk_eta_m3","nest_salt_psu_m3","nest_temp_C_m3","accepted_perimeter_eta_m3","accepted_inner_eta_m3"]),
}
for code,units in ((1,"C_m3"),(2,"psu_m3")):
    LAYOUT["marine_tracer_"+str(code)]=(2,["volume_m3","initial_"+units,"final_"+units]+[s+"_"+units for s in STAGES])


def reduce(attempt,accounting,output):
    facts=json.loads((attempt/"attempt_manifest.json").read_bytes())
    launch=json.loads((attempt/"launch_identity.json").read_bytes())
    if facts.get("schema")!="fvcom_ocean_attempt_v1" or launch["case_sha256"]!=facts["case_sha256"] or sha256(attempt/"case.json")!=facts["case_sha256"]:
        raise ValueError("attempt and native launch identity differ")
    if facts["executable_sha256"]!=launch["executable_sha256"] or facts["mpi_ranks"]!=launch["mpi_ranks"]:
        raise ValueError("incorrect rank count or executable")
    job=str(launch["job_id"])
    with accounting.open(newline="") as stream:
        rows=[r for r in csv.DictReader(stream,delimiter="|") if r.get("JobID",r.get("JobIDRaw"))==job]
    if len(rows)!=1 or rows[0].get("State")!="COMPLETED" or rows[0].get("ExitCode")!="0:0":
        raise ValueError("require completed native Slurm parent accounting")
    if "TADA!" not in (attempt/"stdout.log").read_text(errors="replace"):
        raise ValueError("missing native completion marker")
    nml=attempt/(facts["case_name"]+"_run.nml")
    if sha256(nml)!=facts["namelist_sha256"]:raise ValueError("native namelist changed")
    v=parse_namelist(nml)
    start,end=parse_utc(v["START_DATE"]),parse_utc(v["END_DATE"])
    if any(parse_utc(facts[key])!=t for key,t in (("start_utc",start),("end_utc",end))):
        raise ValueError("namelist UTC differs from the frozen attempt")
    seconds=(end-start).total_seconds()
    if seconds%3600 or seconds<=0:raise ValueError("ledger qualification uses complete simulated hours")
    hours=int(seconds/3600)
    dte=float(v["EXTSTEP_SECONDS"])
    dti=dte*int(v["ISPLIT"])
    ranks=facts["mpi_ranks"]
    output.mkdir(parents=True,exist_ok=True)
    result={};identities={}
    for kind,(offset,columns) in LAYOUT.items():
        if kind=="nest_updates" and v["NESTING_ON"].upper()!="T":continue
        if kind in ("marine_surface","marine_vapor") and v["HEATING_CALCULATE_ON"].upper()!="T":continue
        paths=sorted(attempt.glob(kind+"_rank_*.dat"))
        rank_ids=[int(p.stem.split("_")[-1]) for p in paths]
        if rank_ids not in (list(range(ranks)),list(range(1,ranks+1))):raise ValueError("missing or duplicate "+kind+" rank")
        total=np.zeros((hours,len(columns)),dtype=np.float64)
        reference=None
        for path in paths:
            a=np.loadtxt(path,ndmin=2)
            if a.shape!=(hours,offset+len(columns)) or not np.all(np.isfinite(a)):raise ValueError("incomplete "+str(path))
            if reference is None:reference=a[:,:offset]
            if not np.array_equal(reference,a[:,:offset]):raise ValueError("inconsistent rank clock "+kind)
            if kind!="nest_updates":
                expected=np.arange(1,hours+1)*round(3600/(dte if kind=="marine_external" else dti))
                if not np.array_equal(a[:,0],expected):raise ValueError("incorrect time-step count "+kind)
            else:
                epoch=datetime(1858,11,17,tzinfo=timezone.utc)
                times=[epoch+timedelta(days=int(day),microseconds=int(us)) for day,us in a[:,1:3]]
                if times!=[start+timedelta(hours=i+1) for i in range(hours)]:raise ValueError("incorrect native UTC "+kind)
            total+=a[:,offset:]
            identities[path.name]=sha256(path)
        result[kind]=dict(zip(columns,total[-1].tolist()))
        with (output/(kind+".csv")).open("w",newline="") as stream:
            w=csv.writer(stream);w.writerow(["elapsed_hour",*columns]);w.writerows([i+1,*r] for i,r in enumerate(total.tolist()))
    closure={}
    for i,unit in ((1,"C_m3"),(2,"psu_m3")):
        v=result[f"marine_tracer_{i}"]
        closure[unit]=(v["final_"+unit]-v["initial_"+unit])-sum(v[s+"_"+unit] for s in STAGES)
    if "marine_vapor" in result:
        vapor=result["marine_vapor"]
        closure["signed_latent_identity_J"]=vapor["vapor_latent_J"]-vapor["source_latent_J"]
        ext=result["marine_external"]
        closure["expected_volume_change_m3"]=ext["external_pe_m3"]-ext["outward_m3"]+result["nest_updates"]["accepted_inner_eta_m3"]
    receipt=dict(schema="fvcom_ocean_ledger_v1",status="reduced",job_id=job,hours=hours,rank_count=ranks,
                 attempt=facts["name"],label=facts["label"],stage=facts["stage"],case_id=facts["case_id"],
                 start_utc=start.isoformat(),end_utc=end.isoformat(),attempt_sha256=sha256(attempt/"attempt_manifest.json"),
                 launch_sha256=sha256(attempt/"launch_identity.json"),
                 executable_sha256=facts["executable_sha256"],case_sha256=facts["case_sha256"],files=identities,
                 accounting_sha256=sha256(accounting),integrals=result,closure=closure)
    (output/"ledger.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("attempt","accounting","output"):p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(reduce(a.attempt,a.accounting,a.output)["closure"],indent=2))
