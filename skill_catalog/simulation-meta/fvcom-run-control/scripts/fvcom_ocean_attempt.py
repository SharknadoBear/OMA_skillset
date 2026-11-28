"""Bind an ocean run to its checked Perlmutter executable, inputs and native namelist."""
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from fvcom_ocean import MODE, PROFILE, SOURCE_COMMIT, resolve
from audit_fvcom_production import parse_namelist, parse_utc, sha256

def safe_path(name,root):
    path=PurePosixPath(name)
    if not re.fullmatch(r"/[A-Za-z0-9_./+-]+",name) or ".." in path.parts or not path.is_relative_to(root):
        raise ValueError("expected native input or executable inside the study scratch directory")
    return str(path)


def required_files(values, stage):
    static=("GRID_FILE","DEPTH_FILE","SIGMA_LEVELS_FILE","CORIOLIS_FILE","SPONGE_FILE","OBC_NODE_LIST_FILE","STARTUP_FILE")
    forcing=("WIND_FILE","HEATING_CALCULATE_FILE","AIRPRESSURE_FILE","PRECIPITATION_FILE","NESTING_FILE_NAME","STATION_FILE")
    expected={"STARTUP_TYPE":"hotstart","INPUT_DIR":"./input/","OUTPUT_DIR":"./","GRID_FILE_UNITS":"degrees",
              "TEMPERATURE_ACTIVE":"T","SALINITY_ACTIVE":"T","BAROTROPIC":"F","OBC_ON":"F" if stage=="stratified_rest_closed" else "T",
              "AIRPRESSURE_ON":"T","WAVE_ON":"F","RIVER_NUMBER":"0","SEA_WATER_DENSITY_FUNCTION":"dens3",
              "OBC_ELEVATION_FORCING_ON":"F","OBC_TEMP_NUDGING":"F","OBC_SALT_NUDGING":"F","OBC_MEANFLOW":"F",
              "BAROCLINIC_PRESSURE_GRADIENT":"sigma levels","NC_SALT_TEMP":"T","NC_VELOCITY":"T"}
    nested_rest=stage=="nested_stratified_rest"
    active = stage not in {"stratified_rest","stratified_rest_closed","nested_stratified_rest"}
    for name in ("HEATING_CALCULATE_ON","WIND_ON","PRECIPITATION_ON","NESTING_ON"):
        expected[name]="T" if active else "F"
    if nested_rest:
        expected.update(NESTING_ON="T",NESTING_TYPE="3",HEATING_ON="F",STARTUP_TS_TYPE="set values",STARTUP_UV_TYPE="set values")
    nodes_at_rest=not active and values.get("OUT_STATION_TIMESERIES_ON","").upper()=="T"
    expected["OUT_STATION_TIMESERIES_ON"]="T" if active or nodes_at_rest else "F"
    if nodes_at_rest:
        expected.update(LOCATION_TYPE="node",OUT_WIND_VELOCITY="F")
    if active:
        expected.update(WIND_TYPE="speed",HEATING_FRESHWATER="F",NESTING_TYPE="3",AIRPRESSURE_KIND="variable",
                        HEATING_ON="F",COARE_VERSION="COARE26Z",STARTUP_TS_TYPE="set values",STARTUP_UV_TYPE="set values")
        if values["HEATING_CALCULATE_FILE"]==values["AIRPRESSURE_FILE"]:
            raise ValueError("marine thermodynamic pressure and dynamic MSLP must have separate native bindings")
    else:
        expected.update(AIRPRESSURE_KIND="constant")
        if float(values["AIRPRESSURE_VALUE"])!=101325.:raise ValueError("rest stage requires zero MSLP perturbation")
    for key,val in expected.items():
        if values.get(key,"").lower()!=val.lower(): raise ValueError("incompatible ocean namelist setting "+key)
    names={values[k] for k in static+(forcing if active else ())}
    if nested_rest:names.add(values["NESTING_FILE_NAME"])
    if nodes_at_rest: names.add(values["STATION_FILE"])
    if values["READ_GRID_EDGE_FROM_FILE"].upper()=="T": names.add(values["GRID_EDGE_FILE_NAME"])
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",x) for x in names):raise ValueError("expected flat native filenames")
    return names


def checked_fast_pressure(binding_path, native):
    metadata=native.get("fast_density_pressure")
    variant=native.get("build_kind")=="spherical_saline_ocean_fast_density_qualification"
    if not variant and metadata is None:
        if PurePosixPath(native["native_executable"]).name=="fvcom_fast_density":
            raise ValueError("fast-density executable is missing its qualified source and operator receipt")
        return None
    if not variant or not isinstance(metadata,dict):
        raise ValueError("fast-density executable requires its distinct qualified build identity")
    receipt_path=binding_path.with_name("fast_density_pressure.json")
    probe=binding_path.with_name("probe.log")
    blank=binding_path.with_name("blank_namelist.nml")
    receipt=json.loads(receipt_path.read_bytes())
    if (metadata.get("source_receipt_sha256")!=sha256(receipt_path) or metadata.get("probe_sha256")!=sha256(probe)
            or receipt.get("schema")!="fvcom_marine_fast_density_diagnostic_v1"
            or receipt.get("fresh_blank_sha256")!=sha256(blank) or native.get("blank_template_sha256")!=sha256(blank)
            or receipt.get("qualified_parent")!=metadata.get("parent_executable_sha256")
            or receipt.get("probe_sha256")!=metadata["probe_sha256"] or receipt.get("slurm_job")!=metadata.get("slurm_job")
            or not re.fullmatch("[0-9a-f]{64}",str(receipt["qualified_parent"]))
            or native["executable_sha256"]==receipt["qualified_parent"]
            or "FVCOM_MARINE_FAST_PRESSURE_PASS" not in probe.read_text()):
        raise ValueError("fast-density source, binary or native operator qualification differs from the binding")
    return metadata


def materialize(a):
    from fvcom_run_control import attempt_sbatch
    study=a.project
    req=resolve(json.loads((study/"request.json").read_text()))
    if req["execution"]["site"]!="perlmutter":
        raise ValueError("this saline-ocean executable and MPI launcher require Perlmutter CPU")
    native=json.loads(a.binding.read_text())
    if native.get("schema")!="fvcom_saline_ocean_build_v1" or native.get("source_commit")!=SOURCE_COMMIT or native.get("status")!="frozen":
        raise ValueError("expected source-locked spherical saline-ocean build")
    required_defines={"SPHERICAL","HEATING_CALCULATED","AIR_PRESSURE","MULTIPROCESSOR","SALINE_COARE_NEST"}
    if not required_defines.issubset(native.get("feature_defines",[])):raise ValueError("required ocean build operators are absent")
    site=req["perlmutter"]
    root=PurePosixPath(site["project_dir"])
    binary=safe_path(native["native_executable"],root)
    values=parse_namelist(a.namelist)
    names=required_files(values,a.stage)
    sources=json.loads(a.inputs.read_text())["files"]
    if set(sources)!=names:raise ValueError("input manifest differs from actual native files: "+str(sorted(set(sources)^names)))
    for name,item in sources.items():
        safe_path(item["path"],root)
        if not re.fullmatch(r"[a-f0-9]{64}",item["sha256"]):raise ValueError("invalid native file hash "+name)
    if not re.fullmatch(r"[a-f0-9]{64}",native["executable_sha256"]):raise ValueError("invalid executable hash")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.case_name):raise ValueError("invalid case name")
    if a.ranks<2 or a.nodes<1 or a.ranks>a.nodes*128 or a.nodes>a.ranks or not re.fullmatch(r"[0-9]{2,3}:[0-5][0-9]:[0-5][0-9]",a.walltime):
        raise ValueError("invalid Perlmutter CPU resources or wall clock")
    start,end=parse_utc(values["START_DATE"]),parse_utc(values["END_DATE"])
    if start>=end:raise ValueError("empty ocean time window")
    if req.get("profile")==PROFILE:
        first,last=(parse_utc(req["period"][key]) for key in ("analysis_start","analysis_end"))
        if a.stage=="production" and not first<=start<end<=last:
            raise ValueError("production segment outside the named analysis window")
    facts=dict(schema="fvcom_ocean_attempt_v1",mode=MODE,case_id=req["case_id"],site="perlmutter",stage=a.stage,
               case_name=a.case_name,account=site["account"],start_utc=values["START_DATE"],end_utc=values["END_DATE"],
               mpi_ranks=a.ranks,nodes=a.nodes,walltime=a.walltime,qos=a.qos,inputs=sources,
               executable=binary,executable_sha256=native["executable_sha256"],
               binding_sha256=sha256(a.binding),namelist_sha256=sha256(a.namelist),input_manifest_sha256=sha256(a.inputs))
    fast_pressure=checked_fast_pressure(a.binding,native)
    if fast_pressure:
        if (values.get("BAROCLINIC_PRESSURE_GRADIENT")!="sigma levels" or values.get("SEA_WATER_DENSITY_FUNCTION")!="dens3"
                or values.get("BAROTROPIC") not in ("F",".FALSE.")):
            raise ValueError("fast-pressure build requires baroclinic DENS3 and native sigma-level pressure")
        facts["fast_density_pressure"]=fast_pressure
    label=a.label or a.stage
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,43}",label):raise ValueError("invalid ocean stage label")
    facts["label"]=label
    body=(json.dumps(facts,sort_keys=True,indent=2)+"\n").encode()
    fingerprint=hashlib.sha256(body).hexdigest()
    aid=f"attempt_{label}_{fingerprint[:16]}"
    a.grid_case=req["grid_case"]
    a.execution_site="perlmutter"
    a.site_configuration={**site,"constraint":"cpu","qos":a.qos,"threads_per_rank":1}
    a.account=site["account"]
    a.module=native["build_environment"]["modules"]
    a.remote_executable=binary
    a.job_prefix="ocean"
    a.coare_inputs=sources
    a.coare_case_sha256=fingerprint
    directory=study/"run"/a.grid_case/"attempts"/aid
    directory.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage=Path(tmp)/"stage"
        stage.mkdir()
        (stage/"case.json").write_bytes(body)
        nml=a.case_name+"_run.nml"
        shutil.copyfile(a.namelist,stage/nml)
        checks=[(x["sha256"],"input/"+name) for name,x in sorted(sources.items())]
        checks += [(fingerprint,"case.json"),(facts["namelist_sha256"],nml),(facts["executable_sha256"],binary)]
        (stage/"runtime_checksums.sha256").write_text("".join(f"{digest}  {path}\n" for digest,path in checks),newline="\n")
        a.coare_checks_sha256=sha256(stage/"runtime_checksums.sha256")
        (stage/"job.sbatch").write_text(attempt_sbatch(a,aid,a.stage),newline="\n")
        facts.update(name=aid,remote_directory=str(root/"run"/a.grid_case/"attempts"/aid),job_sha256=sha256(stage/"job.sbatch"),case_sha256=fingerprint)
        (stage/"attempt_manifest.json").write_text(json.dumps(facts,indent=2,sort_keys=True)+"\n",newline="\n")
        if directory.exists():
            if any(not (directory/x.name).is_file() or sha256(directory/x.name)!=sha256(x) for x in stage.iterdir()):
                raise FileExistsError(directory)
        else:
            stage.rename(directory)
    return facts
