"""Sum checked FVCOM ocean budgets over contiguous restart segments."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
from math import fsum
from pathlib import Path

from lake_physics import sha, utc
from ocean_budget import budget


INVENTORIES = ("volume_m3", "salt_psu_m3", "temperature_degC_m3")


@dataclass
class Segment:
    start: datetime
    end: datetime
    identity: tuple
    start_sha: str
    start_record: int
    terminal_sha: str
    terminal_record: int
    job_id: str
    ledger_sha: str
    terms: dict
    begin_state: dict
    end_state: dict


def read(path):
    return json.loads(path.read_bytes())


def assemble(folders, attempts, start, end):
    """Keep storage jumps at restart boundaries separate from operator increments."""
    first, last = utc(start), utc(end)
    segments = []
    for folder in folders:
        ledger_path = folder / "ledger" / "ledger.json"
        ledger = read(ledger_path)
        outputs = read(folder / "outputs.json")
        name = ledger["attempt"]
        if Path(name).name != name:
            raise ValueError("Expected a single attempt directory name")
        manifest = attempts / name / "attempt_manifest.json"
        case = read(manifest)
        if (sha(manifest) != ledger["attempt_sha256"] or case["name"] != name
                or outputs["status"] != "verified" or outputs["job_id"] != ledger["job_id"]
                or outputs["case_sha256"] != ledger["case_sha256"] or outputs["case_sha256"] != case["case_sha256"]
                or outputs["accounting_sha256"] != ledger["accounting_sha256"]):
            raise ValueError("Checked output and native budget refer to different runs")
        checkpoints = outputs["checkpoints"]
        stop = utc(ledger["end_utc"])
        if (not checkpoints or utc(checkpoints[-1]["utc"]) != stop or checkpoints[-1]["status"] != "verified"
                or checkpoints[-1]["job_id"] != ledger["job_id"]):
            raise ValueError("Missing terminal restart at the segment endpoint")
        anchor = outputs["time_anchor"]
        start = utc(ledger["start_utc"])
        if (anchor["status"] != "verified" or anchor["method"] != "startup_restart" or utc(anchor["start_utc"]) != start
                or utc(case["start_utc"]) != start or utc(case["end_utc"]) != stop):
            raise ValueError("Budget interval differs from the verified native restart and case")
        history = folder / "history.csv"
        result = budget(history, ledger_path)
        with history.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        begin_state, end_state = [{k: float(row[k]) for k in INVENTORIES} for row in (rows[0], rows[-1])]
        start_sha = anchor["startup_restart_sha256"]
        scientific_inputs = {k: v["sha256"] for k, v in case["inputs"].items() if v["sha256"] != start_sha}
        if len(scientific_inputs) != len(case["inputs"]) - 1:
            raise ValueError("Expected one input matching the native startup restart")
        identity = (case["case_id"], case["binding_sha256"], case["executable_sha256"], scientific_inputs)
        segments.append(Segment(start, stop, identity, start_sha, anchor["startup_restart_record_index"],
                                checkpoints[-1]["sha256"], checkpoints[-1]["record_index"], result["job_id"], result["ledger_sha256"],
                                ledger["integrals"], begin_state, end_state))
    segments.sort(key=lambda segment: segment.start)
    if not segments or segments[0].start != first or segments[-1].end != last:
        raise ValueError("Segments do not cover the requested interval")
    sums = {}
    jumps = []
    ids = []
    previous = None
    for segment in segments:
        if segment.identity != segments[0].identity or segment.job_id in ids or segment.end <= segment.start:
            raise ValueError("Inconsistent science lineage or repeated native job")
        if previous:
            if (previous.end != segment.start or segment.start_sha != previous.terminal_sha
                    or segment.start_record != previous.terminal_record):
                raise ValueError("Noncontiguous clocks or unrelated incoming restart")
            jumps.append(dict(utc=segment.start.isoformat(), differences={
                key: segment.begin_state[key] - previous.end_state[key] for key in INVENTORIES}))
        ids.append(segment.job_id)
        active_terms = {}
        for group, fields in segment.terms.items():
            for key, value in fields.items():
                # These three tracer entries are instantaneous inventories.
                if group.startswith("marine_tracer_") and (key == "volume_m3" or key.startswith(("initial_", "final_"))):
                    continue
                active_terms[(group, key)] = value
        if sums and sums.keys() != active_terms.keys():
            raise ValueError("Segment operator sets differ")
        for key, value in active_terms.items():
            sums.setdefault(key, []).append(value)
        previous = segment
    total = {}
    for (group, key), values in sums.items():
        total.setdefault(group, {})[key] = fsum(values)
    storage = {k: segments[-1].end_state[k] - segments[0].begin_state[k] for k in INVENTORIES}
    seams = {k: fsum(j["differences"][k] for j in jumps) for k in INVENTORIES}
    ext = total["marine_external"]
    native_volume = fsum((-ext["outward_m3"], ext["external_pe_m3"], total["nest_updates"]["accepted_inner_eta_m3"]))
    native = {"volume_m3": native_volume, "temperature_degC_m3": fsum(total["marine_tracer_1"].values()),
              "salt_psu_m3": fsum(total["marine_tracer_2"].values())}
    return dict(start_utc=first.isoformat(), end_utc=last.isoformat(), job_ids=ids,
                segment_ledger_sha256=[s.ledger_sha for s in segments],
                endpoint_storage_change=storage, summed_native_increments=native, restart_jumps=jumps,
                summed_restart_jumps=seams, within_segment_residual={k: fsum((storage[k], -seams[k], -native[k]))
                                                                    for k in INVENTORIES}, integrated_terms=total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segment", nargs="+", required=True, type=Path, help="Checked segment audit directories")
    parser.add_argument("--attempts", required=True, type=Path, help="Root of the immutable native attempts")
    for name in ("start", "end"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = assemble(args.segment, args.attempts, args.start, args.end)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
