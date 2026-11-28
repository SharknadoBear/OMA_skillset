"""Package verified FVCOM source, native parser inputs and Perlmutter CPU build assets."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import shutil
import tarfile
import tempfile

import fvcom_build as build
import fvcom_profiles as profiles


def package(source_package, control_nml, combined_nml, river_nml, output, account, qos="debug", lake_nml=None,
            ocean_nml=None, ocean_fast_pressure=False):
    if ocean_fast_pressure and not ocean_nml:
        raise ValueError("--ocean-fast-pressure requires the spherical saline --ocean-nml")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]+", account) or qos not in {"debug", "regular"}:
        raise ValueError("Require an explicit Perlmutter CPU account and debug or regular QoS")
    if account.endswith("_g"):
        raise ValueError("Perlmutter CPU builds require a CPU allocation")
    source = build.load_json(source_package / "source_revision.json")
    if ocean_nml and (source.get("source_commit") != "f8e4b50d4fd51409febcefc763cbc5dca11870e2" or
                      source.get("source_archive_sha256") != "9e4112953050bc3f6b0ddec89c72aa3e87be9ee7dc9b5349f8f9f6228e06fd6d"):
        raise ValueError("Saline COARE nesting requires the audited FVCOM_MP source package")
    if build.sha256(source_package / "pinned_source.tgz") != source["source_archive_sha256"]:
        raise ValueError("Source tar differs from the source-revision inventory")
    if not re.fullmatch(r"[0-9a-f]{40}", source["source_commit"]):
        raise ValueError("Require the pinned source commit")
    with tarfile.open(source_package / "pinned_source.tgz") as tar:
        blobs = {}
        for item in tar:
            name = PurePosixPath(item.name)
            if not item.isfile() or name.is_absolute() or ".." in name.parts or item.name in blobs:
                raise ValueError("Expected unique, regular relative source files")
            with tar.extractfile(item) as f:
                blobs[item.name] = hashlib.file_digest(f, "sha256").hexdigest()
    inventory = {name: digest for digest, name in
                 (line.split(None, 1) for line in (source_package / "source_inventory_before.sha256").read_text().splitlines())}
    if blobs != inventory or len(blobs) != source["git_blobs"]:
        raise ValueError("Source tar contents differ from the original Git-blob inventory")
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    assets = Path(__file__).resolve().parents[1] / "assets"
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for name in ("source_revision.json", "source_inventory_before.sha256", "pinned_source.tgz", "no_plastic_guard.patch"):
            shutil.copyfile(source_package / name, stage / name)
        for name in ("perlmutter_build.sh", "perlmutter_make.inc", "perlmutter_mpi_netcdf.f90",
                     "perlmutter_dependencies.py", "fvcom_mp_sign_kind.patch", "fvcom_mp_debug_format.patch",
                     "fvcom_mp_fortran_portability.patch"):
            (stage / name).write_bytes((assets / name).read_bytes().replace(b"\r\n", b"\n"))
        for module in (profiles, build):
            (stage / Path(module.__file__).name).write_bytes(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n"))
        lake_profile = Path(profiles.__file__).with_name("fvcom_lake.py")
        if lake_profile.is_file():
            (stage/lake_profile.name).write_bytes(lake_profile.read_bytes().replace(b"\r\n", b"\n"))
        probes = (("control", control_nml), ("combined", combined_nml))
        if ocean_nml:
            if any((control_nml,combined_nml,lake_nml,river_nml)):
                raise ValueError("select the saline ocean build separately")
            probes = (("ocean", ocean_nml),)
            for path in (assets/"fvcom_mp_spherical_integer.patch",assets/"saline_ocean"/"patch_ocean.py",
                         assets/"saline_ocean"/"marine_heat_ledger.F",assets/"saline_ocean"/"marine_probe.f90",
                         assets/"saline_ocean"/"interp_probe.f90"):
                (stage/path.name).write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
            if ocean_fast_pressure:
                for name in ("build_fast.py","response.f90","clock.f90","native_probe.f90"):
                    path=assets/"saline_ocean"/"fast_pressure"/name
                    (stage/name).write_bytes(path.read_bytes().replace(b"\r\n",b"\n"))
        if lake_nml:
            if control_nml or combined_nml:
                raise ValueError("select one freshwater lake probe or the paired Columbia probes")
            probes = (("lake", lake_nml),)
            for name in ("fvcom_mp_lake_signed_donor.patch", "fvcom_mp_lake_surface_units.patch",
                         "fvcom_mp_spherical_integer.patch", "perlmutter_lake_probe.f90"):
                (stage/name).write_bytes((assets/name).read_bytes().replace(b"\r\n", b"\n"))
        if ocean_nml:
            transform = runpy.run_path(str(stage/"patch_ocean.py"))
            with tempfile.TemporaryDirectory(dir=output.parent) as check:
                tree = Path(check)
                with tarfile.open(stage/"pinned_source.tgz") as tar:
                    for name in transform["PIN"]:
                        (tree/name).write_bytes(tar.extractfile(name).read())
                transform["apply"](tree,tree/"source_patch.json")
        for label, path in probes:
            if not path:
                raise ValueError("supply the native namelist for every selected probe")
            text = path.read_text(encoding="utf-8-sig")
            edits = {"INPUT_DIR":"../input", "OUTPUT_DIR":"../output", "OBC_NODE_LIST_FILE":"expected_read_end.dat"}
            if label == "ocean":
                edits.update(STARTUP_FILE="expected_read_end.nc")
            elif label == "lake":
                edits.update(STARTUP_FILE="expected_read_end.nc", SIGMA_LEVELS_FILE="expected_read_end.dat",
                             RIVER_INFO_FILE="river.nml")
            else:
                build.check_cpu_reader(text, label)
            for key, value in edits.items():
                text, count = re.subn(r"(?mi)^(\s*" + key + r"\s*=\s*)[^\n]*$", lambda m: m[1]+"'"+value+"',", text)
                if count != 1:
                    raise ValueError(f"{label} native reader probe needs one {key}")
            (stage / f"probe_{label}_run.nml").write_text(text,encoding="utf-8",newline="\n")
        if not ocean_nml:
            if river_nml is None:
                raise ValueError("the river or lake parser requires a river companion")
            (stage / "river.nml").write_bytes(river_nml.read_bytes())
        job = ["#!/bin/bash -l", "#SBATCH --job-name=fvcom_cpu_build", "#SBATCH --account="+account,
               "#SBATCH --constraint=cpu", "#SBATCH --qos="+qos, "#SBATCH --nodes=1", "#SBATCH --ntasks=2",
               "#SBATCH --cpus-per-task=4", "#SBATCH --time=00:30:00", "#SBATCH --output=build_%j.log",
               "set -euo pipefail", 'exec bash "${1:-$SLURM_SUBMIT_DIR}/perlmutter_build.sh"']
        (stage/"build_cpu.sbatch").write_text("\n".join(job)+"\n",encoding="utf8",newline="\n")
        contents=sorted(stage.iterdir())
        (stage/"payload.sha256").write_text("".join(f"{build.sha256(f)}  {f.name}\n" for f in contents),
                                           encoding="ascii",newline="\n")
        with tarfile.open(output,"x:gz") as tf:
            for file in sorted(stage.iterdir()):
                tf.add(file,arcname=file.name,recursive=False)
    return {"sha256":build.sha256(output),"bytes":output.stat().st_size,"source_commit":source["source_commit"],
            "archive":str(output),"status":"prepared","compute_job_submitted":False}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source-package","output"):
        p.add_argument("--"+name, type=Path,required=True)
    for name in ("control-nml","combined-nml","lake-nml","ocean-nml","river-nml"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--account",required=True)
    p.add_argument("--ocean-fast-pressure",action="store_true",
                   help="Build a second DENS3 fast-clock pressure executable and run native differential qualification")
    p.add_argument("--qos",choices=("debug","regular"),default="debug")
    args=p.parse_args()
    print(json.dumps(package(**vars(args)),indent=2))
