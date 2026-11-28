"""Exercise daily seams, accumulation conservations and pressure roles in the ocean weather adapter."""
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import netCDF4 as nc
import numpy as np
import xarray as xr

from era5_ocean_bulk import build, interval_knots, native_longitudes, ocean_donors
from surface_fluxes_core import sha256_file


class OceanWeatherTest(unittest.TestCase):
    def test_native_spherical_longitude(self):
        np.testing.assert_array_equal(native_longitudes([-159,-158]), [201,202])
        np.testing.assert_array_equal(native_longitudes([201,202]), [201,202])
        with self.assertRaisesRegex(ValueError,"seam"):
            native_longitudes([-1,0,1])

    def test_hourly_conservation_and_restart(self):
        raw = np.array([0, 0, 8, 5, 0, 2, 0], dtype=float)[:, None, None]
        knots, target = interval_knots(raw, "rain")
        integrated = (knots[:-1:3]+knots[3::3])/120 + 59*(knots[1::3]+knots[2::3])/120
        np.testing.assert_allclose(integrated, target, rtol=3e-7)
        partial, _ = interval_knots(raw[2:], "rain")
        np.testing.assert_array_equal(knots[6:], partial)

    def test_marine_distance(self):
        with self.assertRaisesRegex(ValueError, "distance"):
            ocean_donors(np.array([[0,1],[0,1]]), np.array([0.,1.]), np.array([0.,1.]), 10.)

    def test_pipeline(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            times = np.arange("2025-08-17T23","2025-08-18T06",dtype="datetime64[h]")
            shape = (len(times),2,3)
            const = np.ones(shape, dtype="float32")
            vary = np.arange(len(times))[:,None,None]*const
            vals = {"t2m":300*const, "d2m":295*const, "sp":100000*const, "msl":101100*const,
                    "u10":5*const,"v10":-4*const,"ssrd":vary*90000,"strd":const*3600*330,"tp":vary*.0001}
            vals["sp"][:,0,1] = 80000
            vals["tp"][:,0,1] *= 10
            def cache(name, data, clock):
                ds = xr.Dataset({k:(("time","latitude","longitude"),v) for k,v in data.items()},
                                coords={"latitude":[20.,20.25],"longitude":[-159.,-158.75,-158.5],"time":clock})
                for k in {"tp","ssrd","strd"} & set(data):
                    ds[k].attrs.update(interval_anchor="end",interval_seconds=3600)
                directory = root/name
                directory.mkdir()
                fields = directory/"fields.nc"
                ds.to_netcdf(fields)
                rec = {"state":"complete","chunk":{"start":str(clock[0])},
                       "output_path":fields.name,"output_sha256":sha256_file(fields)}
                (directory/"run_manifest.json").write_text(json.dumps({"chunks":{"sample":rec}}))
                (directory/"health_check.json").write_text('{"pass_all":true}')
                return directory
            era = cache("weather",vals,times)
            mask = cache("mask",{"lsm":np.array([[[0,.9,0],[0,0,0]]])},times[:1])
            dest = root/"surface"
            args = Namespace(era5=era,mask=mask,start="2025-08-18T00:00:00Z",end="2025-08-18T04:00:00Z",
                             max_donor_km=100.,case="case",output=dest)
            build(args)
            report = json.loads((dest/"surface_manifest.json").read_text())
            self.assertEqual(report["flux_records"],13)
            self.assertEqual(report["marine_replaced_count"],1)
            for suffix,value in (("aip",101100),("hfx",100000)):
                with nc.Dataset(dest/f"case_{suffix}.nc") as ds:
                    np.testing.assert_array_equal(ds["air_pressure"][:],value)
                    np.testing.assert_array_equal(ds["XLONG"][0], [201,201.25,201.5])
            with nc.Dataset(dest/"case_emp.nc") as ds:
                np.testing.assert_array_equal(ds["Evaporation"][:],0)
                original_rain=np.asarray(ds["Precipitation"][:])
            self.assertEqual(report["rain_support"],"native")
            args.rain_support="marine"
            args.output=root/"marine_rain"
            build(args)
            with np.load(dest/"marine_support.npz") as donors, nc.Dataset(args.output/"case_emp.nc") as ds:
                expected=original_rain[:,donors["donor_y"],donors["donor_x"]]
                np.testing.assert_array_equal(ds["Precipitation"][:],expected)
                self.assertGreater(np.max(original_rain[:,0,1]-expected[:,0,1]),0)
                np.testing.assert_array_equal(ds["Evaporation"][:],0)
            for suffix in ("wnd","aip","hfx"):
                with nc.Dataset(dest/f"case_{suffix}.nc") as a, nc.Dataset(args.output/f"case_{suffix}.nc") as b:
                    for key in a.variables:
                        np.testing.assert_array_equal(a[key][:],b[key][:])
            self.assertTrue(65 < report["rh_min_max_percent"][0] < 85)


if __name__ == "__main__":
    unittest.main()
