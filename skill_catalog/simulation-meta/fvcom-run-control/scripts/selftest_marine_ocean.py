"""Regional independence, signed physics, and immutable native staging regression."""
from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime,timezone

import fvcom_ocean as ocean
from fvcom_ocean_attempt import materialize, required_files, checked_fast_pressure
from audit_fvcom_production import sha256
from fvcom_run_control import evaluate_preparation_join
from ocean_ledger import LAYOUT,reduce


def fails(call):
    try:call()
    except (ValueError, FileExistsError):return
    raise AssertionError("bad input passed")


def main():
    root="/pscratch/example/case"
    request={"mode":ocean.MODE,"case_id":"example","grid_case":"example_mesh","execution":{"site":"perlmutter"},
             "period":{"analysis_start":"2031-04-01T00:00:00Z","analysis_end":"2031-04-03T00:00:00Z"},
             "perlmutter":{"account":"example","project_dir":root},"physics":{"sigma_layers":12}}
    got=ocean.resolve(request)
    assert got["grid_case"]=="example_mesh" and got["physics"]["physical_layer_count"]==11 and got["period"]==request["period"]
    fails(lambda:ocean.resolve({**request,"physics":{"sigma_layers":12,"sigma_levels":11}}))
    hi=ocean.resolve({"mode":ocean.MODE,"profile":ocean.PROFILE,"case_id":"example","perlmutter":request["perlmutter"]})
    assert hi["physics"]["sigma_levels"]==61 and hi["physics"]["physical_layer_count"]==60
    assert "sigma_layers" not in hi["physics"]
    values=dict(START_DATE="2031-04-01 00:00:00",END_DATE="2031-04-02 00:00:00",EXTSTEP_SECONDS="0.3",ISPLIT=10,
        STARTUP_TYPE="hotstart",INPUT_DIR="./input/",OUTPUT_DIR="./",GRID_FILE_UNITS="degrees",TEMPERATURE_ACTIVE="T",
        SALINITY_ACTIVE="T",BAROTROPIC="F",OBC_ON="T",AIRPRESSURE_ON="T",WAVE_ON="F",RIVER_NUMBER=0,
        SEA_WATER_DENSITY_FUNCTION="dens3",OBC_ELEVATION_FORCING_ON="F",OBC_TEMP_NUDGING="F",OBC_SALT_NUDGING="F",
        OBC_MEANFLOW="F",BAROCLINIC_PRESSURE_GRADIENT="sigma levels",NC_SALT_TEMP="T",NC_VELOCITY="T",WIND_TYPE="speed",
        HEATING_FRESHWATER="F",NESTING_TYPE=3,AIRPRESSURE_KIND="variable",HEATING_ON="F",COARE_VERSION="COARE26Z",
        STARTUP_TS_TYPE="set values",STARTUP_UV_TYPE="set values",READ_GRID_EDGE_FROM_FILE="F")
    for k in ("HEATING_CALCULATE_ON","WIND_ON","PRECIPITATION_ON","NESTING_ON","OUT_STATION_TIMESERIES_ON"):
        values[k]="T"
    files={}
    for k in ("GRID_FILE","DEPTH_FILE","SIGMA_LEVELS_FILE","CORIOLIS_FILE","SPONGE_FILE","OBC_NODE_LIST_FILE",
              "STARTUP_FILE","WIND_FILE","HEATING_CALCULATE_FILE","AIRPRESSURE_FILE","PRECIPITATION_FILE","NESTING_FILE_NAME","STATION_FILE"):
        name=k.lower()+".data"
        values[k]=name
        files[name]={"path":root+"/immutable/"+name,"sha256":"a"*64}
    rest={k:str(v) for k,v in values.items()}
    rest.update({k:"F" for k in ("HEATING_CALCULATE_ON","WIND_ON","PRECIPITATION_ON","NESTING_ON","OUT_STATION_TIMESERIES_ON")})
    rest.update(AIRPRESSURE_KIND="constant",AIRPRESSURE_VALUE="101325")
    static=required_files(rest,"stratified_rest")
    nested={**rest,"NESTING_ON":"T","NESTING_TYPE":"3","NESTING_FILE_NAME":"constant_ribbon.nc"}
    assert required_files(nested,"nested_stratified_rest")==static|{"constant_ribbon.nc"}
    for changed in ({"OBC_ON":"F"},{"WIND_ON":"T"},{"NESTING_ON":"F"},{"HEATING_ON":"T"},{"NESTING_TYPE":"2"}):
        fails(lambda:required_files({**nested,**changed},"nested_stratified_rest"))
    closed={**rest,"OBC_ON":"F"}
    assert required_files(closed,"stratified_rest_closed")==static
    monitored={**closed,"OUT_STATION_TIMESERIES_ON":"T","LOCATION_TYPE":"node","OUT_WIND_VELOCITY":"F"}
    assert required_files(monitored,"stratified_rest_closed")==static|{values["STATION_FILE"]}
    fails(lambda:required_files({**monitored,"LOCATION_TYPE":"cell"},"stratified_rest_closed"))
    fails(lambda:required_files(closed,"stratified_rest"))
    fails(lambda:required_files({**closed,"WIND_ON":"T"},"stratified_rest_closed"))
    fails(lambda:required_files(closed,"reader"))
    with TemporaryDirectory() as t:
        w=Path(t)
        for forcing_role in ("forcing_initialization","tpxo","tpxo_forcing"):
            manifests=[]
            for role in ("grid",forcing_role,"configuration_build"):
                path=w/(role+".json")
                path.write_text(json.dumps(dict(schema="role",worker=role,status="ready",artifact_root=role,
                    hashes={"result":"a"*64},provenance={},warnings=[],blocking_reasons=[],resume_token=role)))
                manifests.append(path)
            joined=evaluate_preparation_join(manifests,ocean_case=True)
            assert joined["ready"] and {x["worker"] for x in joined["workers"]}==set(ocean.ROLE_ROOTS)
        (w/"request.json").write_text(json.dumps(request))
        (w/"nml").write_text("".join(f"{k} = '{v}',\n" for k,v in values.items()))
        freeze=dict(schema="fvcom_saline_ocean_build_v1",source_commit=ocean.SOURCE_COMMIT,status="frozen",
                    feature_defines=["SPHERICAL","HEATING_CALCULATED","AIR_PRESSURE","MULTIPROCESSOR","SALINE_COARE_NEST"],
                    native_executable=root+"/source/fvcom",executable_sha256="b"*64,build_environment={"modules":[]})
        (w/"build").write_text(json.dumps(freeze))
        (w/"inputs").write_text(json.dumps({"files":files}))
        a=Namespace(project=w,binding=w/"build",inputs=w/"inputs",namelist=w/"nml",case_name="example",stage="reader",
                    ranks=128,nodes=1,qos="debug",walltime="00:12:00",label=None)
        first=materialize(a)
        assert first==materialize(a)
        assert "fast_density_pressure" not in first
        probe=w/"probe.log";probe.write_text("FVCOM_MARINE_FAST_PRESSURE_PASS\n")
        blank=w/"blank_namelist.nml";blank.write_text("&NML_HEATING_CALCULATED\n/\n")
        source=w/"fast_density_pressure.json"
        source.write_text(json.dumps({"qualified_parent":"b"*64,"schema":"fvcom_marine_fast_density_diagnostic_v1",
                                     "slurm_job":"202","probe_sha256":sha256(probe),"fresh_blank_sha256":sha256(blank)}))
        fast={**freeze,"build_kind":"spherical_saline_ocean_fast_density_qualification","executable_sha256":"c"*64,
              "blank_template_sha256":sha256(blank),
              "fast_density_pressure":{"parent_executable_sha256":"b"*64,"source_receipt_sha256":sha256(source),
                                       "slurm_job":"202","probe_sha256":sha256(probe)}}
        assert checked_fast_pressure(w/"build",fast)==fast["fast_density_pressure"]
        fails(lambda:checked_fast_pressure(w/"build",{**fast,"blank_template_sha256":"0"*64}))
        fails(lambda:checked_fast_pressure(w/"build",{**fast,"executable_sha256":"b"*64}))
        probe.write_text("stale native probe")
        fails(lambda:checked_fast_pressure(w/"build",fast))
        # Reuse a two-rank, complete-hour mocked archive to exercise the exact file/clock contract.
        a.ranks=2
        two=materialize(a)
        run=w/"run/example_mesh/attempts"/two["name"]
        (run/"launch_identity.json").write_text(json.dumps(dict(case_sha256=two["case_sha256"],mpi_ranks=2,
             executable_sha256=two["executable_sha256"],job_id="101")))
        (run/"stdout.log").write_text("TADA!\n")
        (run/"sacct.psv").write_text("JobID|State|ExitCode\n101|COMPLETED|0:0\n")
        mjd=(datetime(2031,4,1,tzinfo=timezone.utc)-datetime(1858,11,17,tzinfo=timezone.utc)).days
        for kind,(offset,columns) in LAYOUT.items():
            for rank in (1,2):
                path=run/f"{kind}_rank_{rank:05d}.dat"
                lines=[]
                for hr in range(1,25):
                    clocks=([hr*1200,mjd+hr//24,(hr%24)*3600*10**6] if offset==3 else
                            [hr*(12000 if kind=="marine_external" else 1200),hr*1200])
                    lines.append(" ".join(map(str,[*clocks,*([0]*len(columns))])))
                path.write_text("\n".join(lines)+"\n")
        assert reduce(run,run/"sacct.psv",w/"out")["closure"]["expected_volume_change_m3"]==0
        (run/"marine_external_rank_00002.dat").write_text("12000 1200 0 0 0\n")
        fails(lambda:reduce(run,run/"sacct.psv",w/"out"))
        a.ranks=256
        fails(lambda:materialize(a))
        a.ranks=128
        files[values["AIRPRESSURE_FILE"]]["path"]="/pscratch/other/pressure.nc"
        (w/"inputs").write_text(json.dumps({"files":files}))
        fails(lambda:materialize(a))
    print("PASS regional profiles, immutable inputs, layouts, rank-complete hourly budgets and truncation checks")


if __name__=="__main__":main()
