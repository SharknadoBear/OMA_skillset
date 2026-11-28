"""Build the fast DENS3 external-pressure operator using a source-verified spherical saline executable."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PINS={"eqs_of_state.F":"43407b755d872297d67011b483ba1792a1a62f624ccff80777397761c449b04b",
      "baropg.F":"9c2cba375037fe3e1dc61c14db773a7ccc436a0821f1ca05bba924150b83e59a",
      "extuv_edge.F":"35a2799a84ab5b4b5da1c697059c39e13053702e1caf62b918d3cd41eb270fd1",
      "internal_step.F":"bd7ce6ea438169c3e07d48a1e56f965527d672f805d120f10a0668e3635a1a91"}
SOURCE_COMMIT="f8e4b50d4fd51409febcefc763cbc5dca11870e2"


def sha(p):
    with p.open("rb") as data:return hashlib.file_digest(data,"sha256").hexdigest()


def insert(text,before,prefix):
    if text.count(before)!=1:raise ValueError("source mismatch: "+before)
    return text.replace(before,prefix+"\n"+before)


def recipes(log, test):
    hits=[row for row in log if test(row)]
    if len(hits)!=1:raise ValueError(f"ambiguous native compiler recipe {hits[:2]}")
    return shlex.split(hits[0])


def stage(tree,out):
    for file,expected in PINS.items():
        if sha(tree/file)!=expected:raise ValueError("source pin differs: "+file)
    eos=(tree/"eqs_of_state.F").read_text()
    eos=eos[eos.index("  SUBROUTINE JACKET_MCDOUGALL_2D("):eos.index("  END SUBROUTINE JACKET_MCDOUGALL_2D")]
    const=eos[eos.index("    REAL(SP), PARAMETER :: A00"):eos.index("    ! SET DIMS USING MY S")].strip()
    body=eos[eos.index("          TEMP(1)=Q00"):eos.index("          !  Compute \"in situ\"")].strip().replace("MYRHO(I,K)=","rho0=")
    code=(HERE/"response.f90").read_text().replace("! [NATIVE_JMD_CONSTANTS]",const).replace("! [NATIVE_JMD_POLYNOMIAL]",body)
    (out/"response.f90").write_text(code)
    for file in ("clock.f90","native_probe.f90"):shutil.copy2(HERE/file,out/file)
    internal=(tree/"internal_step.F").read_text()
    internal=insert(internal,"  UARD = 0.0_SP","  CALL HI_PREP_FAST_PRESSURE")
    internal+="\nsubroutine HI_PREP_FAST_PRESSURE\n use marine_fast_pressure, only: prepare_fast_pressure\n call prepare_fast_pressure\nend subroutine\n"
    (out/"internal_step.F").write_text(internal)
    uv=(tree/"extuv_edge.F").read_text()
    uv=insert(uv,"   USE MOD_WD","   USE marine_fast_pressure, only: stage_fast_pressure")
    anchor="       UAF(I)  =  (UARK(I)*(H1(I)+ELRK1(I))-ALPHA_RK(K)*DTE*RESX(I)/ART(I))/(H1(I)+ELF1(I))"
    uv=insert(uv,anchor,"       CALL stage_fast_pressure(I,RESX(I),RESY(I))")
    (out/"extuv_edge.F").write_text(uv)


def build(evidence,out):
    source_binding=json.loads((evidence/"freeze.json").read_bytes())
    tree=Path(source_binding["build_source_dir"])
    parent_sha=source_binding["executable_sha256"]
    if (source_binding.get("schema")!="fvcom_saline_ocean_build_v1" or source_binding.get("source_commit")!=SOURCE_COMMIT
            or source_binding.get("status")!="frozen" or source_binding.get("fast_density_pressure")
            or Path(source_binding["native_executable"]).resolve()!=(tree/"fvcom_plased").resolve()
            or sha(tree/"fvcom_plased")!=parent_sha):
        raise ValueError("base executable mismatch")
    out.mkdir();stage(tree,out)
    log=(evidence/"build.log").read_text().splitlines()
    commands=[]
    flags=recipes(log,lambda s:s.startswith("ftn ") and " -c " in s and s.endswith(" external_step.f90"))[:-1]+["-I"+str(tree)]
    def run(cmd,cwd=out,stdout=None):
        commands.append([str(cwd),*map(str,cmd)])
        subprocess.run(list(map(str,cmd)),cwd=cwd,stdout=stdout,check=True)
    for stem in ("response","clock"):
        run([*flags,stem+".f90"])
    link=recipes(log,lambda s:s.startswith("ftn ") and s.endswith(" -o fvcom_plased"))
    for stem in ("internal_step","extuv_edge"):
        cpp=recipes(log,lambda s:s.startswith("/usr/bin/cpp ") and s.endswith(f" {stem}.F > {stem}.f90"))
        with (out/(stem+".f90")).open("wb") as f:run(cpp[:-2],stdout=f)
        run([*flags,stem+".f90"])
        obj=stem+".o"
        if link.count(obj)!=1:raise ValueError("unrecognized native link recipe")
        link[link.index(obj)]=str(out/obj)
    link[1:1]=[str(out/"response.o"),str(out/"clock.o")]
    link[-1]=str(out/"fvcom_fast_density")
    run(link,cwd=tree)
    run([*flags,"native_probe.f90"])
    run(["ftn","-O2","-o","probe","native_probe.o","clock.o","response.o",tree/"libfvcom.a",
         "-L"+str(tree/"libs/install/lib"),"-lmetis","-ljulian"])
    with (out/"probe.log").open("w") as f:run(["srun","--exact","-n1","-c1",out/"probe"],stdout=f)
    if "FVCOM_MARINE_FAST_PRESSURE_PASS" not in (out/"probe.log").read_text():raise RuntimeError("missing operator evidence")
    with (out/"blank.log").open("w") as f:run(["srun","--exact","-n1","-c1",out/"fvcom_fast_density","--create_namelist=blank"],stdout=f)
    # Original and newly emitted blank files retain independent identities.
    blank=out/"blank_run.nml"
    if not blank.is_file():
        possible=[v for v in out.glob("*nml") if v.is_file()]
        if len(possible)!=1:raise ValueError("missing/ambiguous native generated blank")
        blank=possible[0]
    if b"NML_HEATING_CALCULATED" not in blank.read_bytes():raise ValueError("native physics namelist missing")
    if blank.name=="blank_namelist.nml":
        shutil.copyfile(blank,out/"native_emitted_run.nml")
        blank=out/"native_emitted_run.nml"
    shutil.copyfile(blank,out/"blank_namelist.nml")
    obj={k:sha(out/k) for k in ("response.f90","clock.f90","internal_step.F","extuv_edge.F","native_probe.f90","probe.log")}
    trace={"schema":"fvcom_marine_fast_density_diagnostic_v1","qualified_parent":parent_sha,"native_input_source_hashes":PINS,
           "native_output_source_hashes":obj,"probe_sha256":sha(out/"probe.log"),"fresh_blank":blank.name,
           "fresh_blank_sha256":sha(blank),"commands":commands,"slurm_job":os.environ["SLURM_JOB_ID"],
           "method":"External momentum receives linearized compressibility at current stage height relative to the slow height anchor; native full slow gradient and all 3-D shear are preserved."}
    (out/"fast_density_pressure.json").write_text(json.dumps(trace,indent=2)+"\n")
    binding=dict(source_binding,build_kind="spherical_saline_ocean_fast_density_qualification",
                 job_id=trace["slurm_job"],parent_build_job_id=source_binding["job_id"],
                 frozen_at=datetime.now(timezone.utc).isoformat(),
                 native_executable=str(out/"fvcom_fast_density"),executable_sha256=sha(out/"fvcom_fast_density"),
                 blank_template_sha256=sha(out/"blank_namelist.nml"),
                 fast_density_pressure={"parent_executable_sha256":parent_sha,"source_receipt_sha256":sha(out/"fast_density_pressure.json"),
                                        "probe_sha256":trace["probe_sha256"],"slurm_job":trace["slurm_job"]})
    (out/"freeze.json").write_text(json.dumps(binding,indent=2)+"\n")
    print("FVCOM_FAST_PRESSURE_FROZEN",binding["executable_sha256"])


if __name__=="__main__":
    build(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
