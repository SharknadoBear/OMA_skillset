"""Resolve open-ocean T/S scenarios independently of their regional profiles."""
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import PurePosixPath
import re

MODE = "baroclinic-temperature-salinity-tide-wind"
PROFILE = "main_hawaiian_islands_month"
STAGES = ("stratified_rest","stratified_rest_closed","nested_stratified_rest","reader","smoke","continuation","benchmark","spinup","production")
SOURCE_COMMIT = "f8e4b50d4fd51409febcefc763cbc5dca11870e2"
ROLE_ROOTS = {"grid":"agents/01_grid","forcing_initialization":"agents/02_forcing","configuration_build":"agents/03_configuration_build"}


def utc(value):
    if not isinstance(value,str):
        raise ValueError("supply an explicit UTC time")
    t=datetime.fromisoformat(value.replace("Z","+00:00"))
    if t.utcoffset()!=timedelta(0):
        raise ValueError("ocean stage clock must use UTC")
    return t


def settings(target, required, path=""):
    for name,value in required.items():
        if isinstance(value,dict):
            child=target.setdefault(name,{})
            if not isinstance(child,dict): raise ValueError(path+name+" must be an object")
            settings(child,value,path+name+".")
        elif name in target and (target[name]!=value or type(value) is bool and type(target[name]) is not bool):
            raise ValueError("incompatible ocean setting "+path+name)
        else:
            target[name]=deepcopy(value)


def resolve(request):
    r=deepcopy(request)
    if r.get("mode")!=MODE or r.get("profile") not in (None,PROFILE):
        raise ValueError("unexpected ocean scenario or profile")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",r.get("case_id","")):
        raise ValueError("ocean scenario requires a case_id")
    settings(r,{"physics":{"formulation":"three_dimensional_baroclinic","temperature_active":True,
                  "salinity_active":True}})
    if r.get("profile")==PROFILE:
        settings(r,{"grid_case":"retained_hawaii","grid_policy":"retained_only",
                    "period":{"analysis_start":"2025-09-01T00:00:00Z","analysis_end":"2025-10-01T00:00:00Z"},
                    "physics":{"sigma_levels":61,"physical_layer_count":60,"coordinates":"spherical","equation_of_state":"dens3"},
                    "execution":{"site":"perlmutter"},"perlmutter":{"constraint":"cpu","source_commit":SOURCE_COMMIT}})
    physics = r["physics"]
    levels = physics.get("sigma_levels", physics.get("sigma_layers"))
    if levels is not None:
        if type(levels) is not int or levels < 3 or physics.get("sigma_layers",levels) != levels:
            raise ValueError("sigma_levels and legacy sigma_layers count the same native interfaces")
        settings(physics, {"sigma_levels":levels,"physical_layer_count":levels-1})
    if not re.fullmatch(r"[A-Za-z0-9_-]+",r.get("grid_case","")):
        raise ValueError("supply the accepted ocean grid_case")
    r.setdefault("grid_policy","retained_only")
    if r["grid_policy"] not in {"retained_only","accepted_then_fresh","fresh_only"}:
        raise ValueError("invalid regional ocean grid_policy")
    a=r.get("period",{})
    if utc(a.get("analysis_start"))>=utc(a.get("analysis_end")):
        raise ValueError("analysis_end must follow analysis_start")
    if r.get("execution",{}).get("site")=="kestrel":
        from fvcom_profiles import site_configuration
        if not site_configuration(r).get("project_dir"):
            raise ValueError("supply the selected Kestrel project directory")
        return r
    if r.get("execution",{}).get("site")!="perlmutter":
        raise ValueError("select the regional ocean execution site")
    site=r.get("perlmutter",{})
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*",site.get("account","")) or site["account"].endswith("_g"):
        raise ValueError("supply a Perlmutter CPU account")
    root=site.get("project_dir","")
    if not re.fullmatch(r"/pscratch/[A-Za-z0-9_./+-]+",root) or ".." in PurePosixPath(root).parts:
        raise ValueError("supply the absolute Perlmutter study scratch directory")
    return r
