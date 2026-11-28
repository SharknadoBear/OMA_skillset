"""Render a native fully baroclinic saline-ocean stage from its executable's blank."""
import argparse
from datetime import timedelta
import math
from pathlib import Path
import re

import fvcom_namelist as n


def values(a):
    start,end=(n.parse_utc(getattr(a,key),key) for key in ("start","end"))
    seconds=(end-start).total_seconds()
    dt=a.extstep*a.isplit
    if seconds<=0 or a.isplit<1 or not math.isfinite(dt) or dt<=0:
        raise ValueError("invalid time step or window")
    for interval in (seconds,a.station_interval,a.grid_interval,a.restart_interval):
        if interval<=0 or abs(interval/dt-round(interval/dt))>1.e-7:
            raise ValueError("all requested output intervals and duration must divide into whole internal time steps")
    for name in (a.case,a.startup,a.wind,a.bulk,a.pressure,a.rain,a.nesting,a.station):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",name):
            raise ValueError("native file names and case must be flat basenames")
    if a.bulk==a.pressure:
        raise ValueError("bulk thermodynamic pressure and absolute MSLP require distinct native files")
    g={}
    def put(group, **items):
        def serialize(v):
            if isinstance(v,bool): return "T" if v else "F"
            return n.q(v) if isinstance(v,str) else str(v)
        g["NML_"+group]={k:serialize(v) for k,v in items.items()}
    first=n.nml_date(start)
    wet=a.initial_geometry or a.stratified_rest
    if (a.closed_coast or a.rest_stations) and not a.stratified_rest:
        raise ValueError("--closed-coast and --rest-stations require --stratified-rest")
    rest_nesting=getattr(a,"rest_nesting",None)
    if rest_nesting and (not a.stratified_rest or a.closed_coast or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",rest_nesting)):
        raise ValueError("--rest-nesting requires an open stratified-rest control and a flat native filename")
    put("CASE",CASE_TITLE="Spherical baroclinic saline ocean",TIMEZONE="UTC",DATE_FORMAT="YMD",
        DATE_REFERENCE="1858-11-17 00:00:00",START_DATE=first,END_DATE=n.nml_date(end))
    if a.initial_geometry:
        put("STARTUP",STARTUP_TYPE="coldstart",STARTUP_FILE="none",STARTUP_UV_TYPE="default",STARTUP_TS_TYPE="constant",
            STARTUP_T_VALS=20.0,STARTUP_S_VALS=35.0,STARTUP_TURB_TYPE="default")
    else:
        put("STARTUP",STARTUP_TYPE="hotstart",STARTUP_FILE=a.startup,STARTUP_UV_TYPE="set values",
            STARTUP_TS_TYPE="set values",STARTUP_TURB_TYPE="set values" if a.continuation else "default")
    put("IO",INPUT_DIR=a.input_dir,OUTPUT_DIR=a.output_dir,IREPORT=100,VISIT_ALL_VARS=False,
        WAIT_FOR_VISIT=False,USE_MPI_IO_MODE=False)
    put("INTEGRATION",EXTSTEP_SECONDS=a.extstep,ISPLIT=a.isplit,IRAMP=0,MIN_DEPTH=0.1,STATIC_SSH_ADJ=0.0)
    put("RESTART",RST_ON=True,RST_FIRST_OUT=n.nml_date(min(start+timedelta(seconds=a.restart_interval),end)),
        RST_OUT_INTERVAL=f"seconds={float(a.restart_interval)}",RST_OUTPUT_STACK=1)
    put("NETCDF",NC_ON=True,NC_FIRST_OUT=first,NC_OUT_INTERVAL=f"seconds={float(a.grid_interval)}",
        NC_OUTPUT_STACK=max(1,int(86400/a.grid_interval)),NC_SUBDOMAIN_FILES="FVCOM",NC_GRID_METRICS=True,
        NC_FILE_DATE=False,NC_VELOCITY=True,NC_SALT_TEMP=True,NC_TURBULENCE=False,NC_AVERAGE_VEL=True,
        NC_VERTICAL_VEL=True,NC_WIND_VEL=not wet,NC_WIND_STRESS=not wet,NC_ATM_PRESS=not wet,
        NC_EVAP_PRECIP=not wet,NC_SURFACE_HEAT=not wet,NC_GROUNDWATER=False,NC_BIO=False,NC_WQM=False,NC_VORTICITY=False)
    put("NETCDF_SURFACE",NCSF_ON=False)
    put("NETCDF_AV",NCAV_ON=False)
    put("SURFACE_FORCING",WIND_ON=not wet,WIND_TYPE="speed",WIND_KIND="variable",WIND_FILE=a.wind,
        HEATING_ON=False,HEATING_TYPE="flux",HEATING_KIND="variable",HEATING_FILE="none",
        AIRPRESSURE_ON=True,AIRPRESSURE_KIND="constant" if wet else "variable",
        AIRPRESSURE_VALUE=101325.,AIRPRESSURE_FILE=a.pressure,
        PRECIPITATION_ON=not wet,PRECIPITATION_KIND="variable",PRECIPITATION_FILE=a.rain,WAVE_ON=False)
    put("HEATING_CALCULATED",HEATING_CALCULATE_ON=not wet,HEATING_FRESHWATER=False,COARE_VERSION="COARE26Z",
        HEATING_CALCULATE_TYPE="flux",HEATING_CALCULATE_KIND="variable",HEATING_CALCULATE_FILE=a.bulk,
        ZUU=10.0,ZTT=2.0,ZQQ=2.0,HEATING_LONGWAVE_LENGTHSCALE_IN_HEATFLUX=0.35,
        HEATING_LONGWAVE_PERCTAGE_IN_HEATFLUX=0.58,HEATING_SHORTWAVE_LENGTHSCALE_IN_HEATFLUX=23.0)
    put("PHYSICS",HORIZONTAL_MIXING_TYPE="closure",HORIZONTAL_MIXING_KIND="constant",HORIZONTAL_MIXING_COEFFICIENT=.1,
        HORIZONTAL_PRANDTL_NUMBER=1.,VERTICAL_MIXING_TYPE="closure",VERTICAL_MIXING_COEFFICIENT=1e-6,
        VERTICAL_PRANDTL_NUMBER=1.,BOTTOM_ROUGHNESS_TYPE="orig",BOTTOM_ROUGHNESS_KIND="constant",
        BOTTOM_ROUGHNESS_LENGTHSCALE=.002,BOTTOM_ROUGHNESS_MINIMUM=.0025,CONVECTIVE_OVERTURNING=False,
        SCALAR_POSITIVITY_CONTROL=True,BAROTROPIC=False,BAROCLINIC_PRESSURE_GRADIENT="sigma levels",
        SEA_WATER_DENSITY_FUNCTION="dens3",TEMPERATURE_ACTIVE=True,SALINITY_ACTIVE=True,WETTING_DRYING_ON=True,
        SURFACE_WAVE_MIXING=False,FLUME_BOTTOM=False,FLUME_DRAG_COEF=0.,ADCOR_ON=True,RECALCULATE_RHO_MEAN=False,
        INTERVAL_RHO_MEAN="days=1.0",BACKWARD_ADVECTION=False,BACKWARD_STEP=-1,EQUATOR_BETA_PLANE=False,
        NOFLUX_BOT_CONDITION=False)
    put("RIVER_TYPE",RIVER_NUMBER=0,RIVER_KIND="variable",RIVER_TS_SETTING="specified",RIVER_INFLOW_LOCATION="node",
        RIVER_INFO_FILE="none")
    put("OPEN_BOUNDARY_CONTROL",OBC_ON=not a.closed_coast,OBC_NODE_LIST_FILE=a.case+"_obc.dat",OBC_ELEVATION_FORCING_ON=False,
        OBC_ELEVATION_FILE="none",OBC_TS_TYPE=1,OBC_TEMP_NUDGING=False,OBC_TEMP_FILE="none",OBC_SALT_NUDGING=False,
        OBC_SALT_FILE="none",OBC_MEANFLOW=False,OBC_MEANFLOW_FILE="none",OBC_LONGSHORE_FLOW_ON=False,
        OBC_LONGSHORE_FLOW_FILE="none",OBC_DEPTH_CONTROL_ON=False)
    put("GRID_COORDINATES",GRID_FILE=a.case+"_grd.dat",GRID_FILE_UNITS="degrees",PROJECTION_REFERENCE="none",
        SIGMA_LEVELS_FILE=a.case+"_sig.dat",DEPTH_FILE=a.case+"_dep.dat",CORIOLIS_FILE=a.case+"_cor.dat",
        SPONGE_FILE=a.case+"_spg.dat")
    put("GROUNDWATER",GROUNDWATER_ON=False,GROUNDWATER_TEMP_ON=False,GROUNDWATER_SALT_ON=False)
    put("LAG",LAG_PARTICLES_ON=False)
    put("ADDITIONAL_MODELS",DATA_ASSIMILATION=False,BIOLOGICAL_MODEL=False,SEDIMENT_MODEL=False,ICING_MODEL=False,
        ICE_MODEL=False,HIGH_LATITUDE_WAVE=False,PLASTIC_MODEL=False)
    put("PROBES",PROBES_ON=False,PROBES_NUMBER=0)
    put("BOUNDSCHK",BOUNDSCHK_ON=False)
    put("NCNEST",NCNEST_ON=False)
    put("NESTING",NESTING_ON=not wet or bool(rest_nesting),NESTING_TYPE="3",NESTING_BLOCKSIZE=2,
        NESTING_FILE_NAME=rest_nesting or a.nesting)
    put("STATION_TIMESERIES",OUT_STATION_TIMESERIES_ON=not wet or a.rest_stations,STATION_FILE=a.station,
        LOCATION_TYPE="node" if a.rest_stations else "cell",
        OUT_ELEVATION=True,OUT_VELOCITY_3D=True,OUT_VELOCITY_2D=True,OUT_SALT_TEMP=True,OUT_WIND_VELOCITY=not wet,
        READ_GRID_EDGE_FROM_FILE=a.read_adjacency,GRID_EDGE_FILE_NAME=a.case+"_grid_edge.dat",
        OUT_INTERVAL=f"seconds={float(a.station_interval)}")
    return g


def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("template","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    for key in ("start","end","case"):
        parser.add_argument("--"+key,required=True)
    for key in ("startup","wind","bulk","pressure","rain","nesting","station"):
        parser.add_argument("--"+key)
    for key,default in (("input-dir","./input/"),("output-dir","./")):
        parser.add_argument("--"+key,default=default)
    parser.add_argument("--extstep",required=True,type=float)
    parser.add_argument("--isplit",required=True,type=int)
    for key,default in (("station-interval",360),("grid-interval",10800),("restart-interval",86400)):
        parser.add_argument("--"+key,type=int,default=default)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--initial-geometry",action="store_true")
    modes.add_argument("--stratified-rest",action="store_true",
                        help="Read the supplied stratified hotstart with constant pressure and zero applied forcing")
    parser.add_argument("--closed-coast",action="store_true",help="Treat the outer perimeter as solid during a rest control")
    parser.add_argument("--rest-nesting",metavar="STATIC_RIBBON",
                        help="Apply a static type-3 ribbon with zero elevation and currents during the stratified-rest control")
    parser.add_argument("--rest-stations",action="store_true",help="Read the --station file as native node IDs during a rest control")
    for key in ("read-adjacency","continuation"):
        parser.add_argument("--"+key,action="store_true")
    a=parser.parse_args(argv)
    for key,suffix in (("startup","start.nc"),("wind","wind.nc"),("bulk","bulk.nc"),("pressure","pressure.nc"),
                       ("rain","rain.nc"),("nesting","nesting.nc"),("station","station.dat")):
        if getattr(a,key) is None: setattr(a,key,a.case+"_"+suffix)
    groups=values(a)
    rendered=n.render_template(a.template.read_text(encoding="latin1"),groups)
    if n.parse_values(rendered)!=groups: raise ValueError("ocean namelist failed round-trip audit")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists() and a.output.read_text()!=rendered: raise FileExistsError(a.output)
    a.output.write_text(rendered,encoding="ascii",newline="\n")
    return 0
