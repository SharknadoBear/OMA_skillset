"""Join independent native ocean-state inventories to the checked per-rank ledger receipt."""
import argparse
import csv
import json
from pathlib import Path

from lake_physics import sha, utc


def budget(history, receipt_path):
    with history.open(encoding="utf-8",newline="") as stream:
        snapshots=list(csv.DictReader(stream))
    receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    if not snapshots or receipt.get("schema")!="fvcom_ocean_ledger_v1" or receipt.get("status")!="reduced":
        raise ValueError("Expected independent native snapshots and a checked ocean ledger receipt")
    start,end=utc(snapshots[0]["utc"]),utc(snapshots[-1]["utc"])
    if (start!=utc(receipt["start_utc"]) or end!=utc(receipt["end_utc"])
        or (end-start).total_seconds()!=receipt["hours"]*3600):
        raise ValueError("Ledger and inventory intervals differ")
    terms=receipt["integrals"]
    closure=receipt["closure"]
    storage={k:float(snapshots[-1][k])-float(snapshots[0][k])
             for k in ("volume_m3","salt_psu_m3","temperature_degC_m3")}
    result={"job_id":receipt["job_id"],"case_sha256":receipt["case_sha256"],"hours":receipt["hours"],
            "start_utc":start.isoformat(),"end_utc":end.isoformat(),"ledger_sha256":sha(receipt_path),
            "history_csv_sha256":sha(history),"storage_change":storage,"operator_closure":closure}
    tracer={}
    for code,units,key in ((1,"C_m3","temperature_degC_m3"),(2,"psu_m3","salt_psu_m3")):
        stage=terms[f"marine_tracer_{code}"]
        value=stage["final_"+units]-stage["initial_"+units]
        tracer[key]={"native_change":value,"snapshot_minus_native_change":storage[key]-value,
                     "stage_sum_residual":closure[units]}
    result["independent_tracer_balance"]=tracer
    if "expected_volume_change_m3" in closure:
        ext=terms["marine_external"]
        signed=[-ext["outward_m3"],ext["external_pe_m3"],terms["nest_updates"]["accepted_inner_eta_m3"]]
        residual=storage["volume_m3"]-closure["expected_volume_change_m3"]
        gross=sum(map(abs,signed))
        result["volume_residual_m3"]=residual
        result["volume_residual_over_absolute_net_terms"]=residual/gross if gross else None
    if "marine_surface" in terms:
        surface=terms["marine_surface"]
        result["surface_heat_partition_residual_J"]=surface["net_heat_J"]-sum(surface[k] for k in
                    ("sensible_J","latent_J","net_longwave_J","absorbed_shortwave_J"))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("history-csv","ledger","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    report=budget(a.history_csv,a.ledger)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
