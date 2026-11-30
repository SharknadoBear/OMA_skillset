"""Dispatch a NOAA model request to the matching installed or repository connector."""
import argparse
import subprocess
import sys
from pathlib import Path

GREAT_LAKES = ("lsofs", "lmhofs", "leofs", "loofs")
COASTAL = ("cbofs", "ciofs", "dbofs", "nyofs", "sjrofs", "sscofs", "wcofs")
SYSTEMS = (*COASTAL, *GREAT_LAKES, "ww3")


def command(system, root, arguments):
    if system in GREAT_LAKES:
        skill, script = "great-lakes-ofs-fetcher", "great_lakes_ofs.py"
        if any(a == "--system" or a.startswith("--system=") for a in arguments):
            raise ValueError("the selected lake already sets --system")
        arguments = [*arguments, "--system", system]
    elif system in COASTAL:
        skill, script = f"{system}-fetcher", f"{system}_fetcher.py"
    elif system == "ww3":
        skill, script = "noaa-ww3-fetcher", "noaa_ww3_fetcher.py"
    else:
        raise ValueError(f"unknown NOAA system {system}")
    candidates = [parent / skill / "scripts" / script for parent in (root, root / "external-data-connectors")]
    for entry in candidates:
        if entry.is_file():
            return [sys.executable, str(entry), *arguments]
    raise FileNotFoundError(f"{skill} connector is missing under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills-root", type=Path, help="installed skills directory or repository skill_catalog")
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="native connector subcommand and its options")
    args = parser.parse_args()
    root = args.skills_root or Path(__file__).resolve().parents[2]
    if not args.skills_root and root.name == "simulation-meta":
        root = root.parent
    try:
        return subprocess.run(command(args.system, root, args.arguments or ["--help"])).returncode
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
