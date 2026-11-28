"""Extend a native structured MSLP clock by one donor hour at each end."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np

from era5_ocean_bulk import native_longitudes, source_fields, utc_hour
from surface_fluxes_core import sha256_file, write_json_atomic, write_surface_forcing_bundle


def build(era5, runtime, output, case):
    receipt=json.loads((runtime/"surface_manifest.json").read_text())
    name=case+"_aip.nc"
    if sha256_file(runtime/name)!=receipt["files"][name]:
        raise ValueError("Changed runtime MSLP")
    if output.exists() or Path(case).name != case:
        raise ValueError("Require a fresh output directory and a case basename")
    start,end=utc_hour(receipt["start"]),utc_hour(receipt["end"])
    hours=np.arange(start-np.timedelta64(1,"h"),end+np.timedelta64(2,"h"),np.timedelta64(1,"h"))
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as stage, ExitStack() as stack:
        folder=Path(stage)/"guard"
        fields,hashes=source_fields(era5,stack)
        pressure=fields.msl.sel(time=hours).transpose("time","latitude","longitude")
        write_surface_forcing_bundle(folder,case,layout="structured",lat=fields.latitude,lon=native_longitudes(fields.longitude),
            times_utc=hours,fields={"absolute_air_pressure":pressure.values},units={"absolute_air_pressure":"Pa"},
            packages=["pressure"],file_layout="split",pressure_reference="absolute",source="ERA5 hourly MSLP")
        with nc.Dataset(folder/name) as guard,nc.Dataset(runtime/name) as parent:
            for k in ("Itime","Itime2","air_pressure"):
                if not np.array_equal(guard[k][1:-1],parent[k][:]):
                    raise ValueError("Guard interior disagrees with runtime "+k)
            for k in ("XLONG","XLAT"):
                np.testing.assert_array_equal(guard[k][:],parent[k][:])
        write_json_atomic(folder/"guard.json",dict(source_sha256=hashes,sha256=sha256_file(folder/name),
                          native_mslp_sha256=receipt["files"][name],native_overlap_hours=len(hours)-2,
                          start_utc=str(hours[0])+"Z",end_utc=str(hours[-1])+"Z"))
        folder.rename(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("era5","runtime","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--case",required=True)
    a=p.parse_args()
    build(a.era5,a.runtime,a.output,a.case)
