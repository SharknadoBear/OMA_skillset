"""Offline integration and rejection tests for mesh-bound river forcing."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import netCDF4
import numpy as np

from build_barotropic_river import build, digest, second
from glofas_discharge import bind, series


class RiverTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.mesh = self.root / "grid.dat"
        self.dep = self.root / "depth.dat"
        self.obc = self.root / "obc.dat"
        xyh = ["0 0 3", "1 0 3", "2 0 2", "0 1 3", "1 1 3", "2 1 4"]
        self.mesh.write_text("Node Number = 6\nCell Number = 4\n"
                             "1 1 2 5\n2 1 5 4\n3 2 3 6\n4 2 6 5\n" +
                             "".join(f"{i} {line}\n" for i, line in enumerate(xyh, 1)))
        self.dep.write_text("Node Number = 6\n" + "\n".join(xyh) + "\n")
        self.obc.write_text("OBC Node Number = 2\n1 1 1\n2 4 1\n")
        self.mapping = {"mesh_sha256": digest(self.mesh), "obc_sha256": digest(self.obc),
                        "wet_depth_floor_m": 0.1, "cutoff_description": "east closure",
                        "gauge_to_cutoff_km": 1, "nodes": [{"node_id": 3, "width_m": .5},
                                                           {"node_id": 6, "width_m": .5}]}
        self.rows = [[f"2025-03-29T0{h}:00:00Z", x, x * 0.028316846592]
                     for h, x in enumerate([100, 300, 200])]
        self.start, self.end = second(self.rows[0][0]), second(self.rows[-1][0])
        self.source = {"schema": "usgs_continuous_discharge_v1", "site": "USGS-14246900",
                       "parameter_code": "72137", "units": "m3/s", "original_units": "ft^3/s",
                       "approval_counts": {"Provisional": 3}, "records": 3, "interval_seconds": 3600}

    def run_builder(self, startup=None):
        mapping_file = self.root / "mapping.json"
        mapping_file.write_text(json.dumps(self.mapping))
        table = self.root / "discharge.csv"
        with table.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_utc", "discharge_ft3s", "discharge_m3s"])
            writer.writerows(self.rows)
        raw = self.root / "response.json"
        raw.write_text("[]")
        self.source["series"] = {"path": table.name, "sha256": digest(table)}
        self.source["raw"] = {"path": raw.name, "sha256": digest(raw)}
        manifest = self.root / "source.json"
        manifest.write_text(json.dumps(self.source))
        return build(manifest, mapping_file, self.mesh, self.dep, self.obc,
                     self.start, self.end, 360, self.root / "product", freshwater_temperature_startup=startup)

    def make_startup(self):
        path=self.root/"startup.nc"
        with netCDF4.Dataset(path,"w") as ds:
            for k,n in (("time",1),("siglay",2),("siglev",3),("node",6)):
                ds.createDimension(k,n)
            days,ms=divmod(40587*86400000+self.start*1000,86400000)
            ds.createVariable("Itime","i4",("time",))[:]=days
            ds.createVariable("Itime2","i4",("time",))[:]=ms
            ds.createVariable("h","f4",("node",))[:]=np.loadtxt(self.dep,skiprows=1)[:,2]
            ds.createVariable("siglev","f4",("siglev","node"))[:]=np.tile([[0],[-.25],[-1]],(1,6))
            ds.createVariable("temp","f4",("time","siglay","node"))[:]=[[[5,6,7,8,9,10],[9,10,11,12,13,14]]]
        return path

    def test_glofas_daily_volume_and_reach_binding(self):
        raw = self.root / "daily.nc"
        with netCDF4.Dataset(raw, "w") as ds:
            for name, coords in (("longitude", [-124., -123.]), ("valid_time", [1., 2., 3.]), ("latitude", [46.])):
                ds.createDimension(name, len(coords))
                ds.createVariable(name, "f8", (name,))[:] = coords
            ds["valid_time"].units = "days since 2025-03-29 00:00:00"
            q = ds.createVariable("dis24", "f4", ("longitude", "valid_time", "latitude"))
            q.units = "m**3 s**-1"
            q[0, :, 0] = [200., 200., 200.]
            q[1, :, 0] = [0., 90., 15.]
        source = self.root / "glofas.json"
        bind([raw], "east", "reviewed outlet map", 46., -123., source)
        manifest = json.loads(source.read_text())
        self.mapping.pop("gauge_to_cutoff_km")
        self.mapping.update(reach_id="east", source_to_cutoff_km=1.5)
        mapping = self.root / "mapping.json"
        mapping.write_text(json.dumps(self.mapping))
        result = build(source, mapping, self.mesh, self.dep, self.obc, self.start,
                       self.start+3*86400, 360, self.root / "product")
        self.assertEqual(result["source"]["provider"], "glofas")
        self.assertEqual(result["source"]["files"][0]["sha256"], digest(raw))
        with netCDF4.Dataset(self.root / "product/river.nc") as ds:
            total = ds["river_flux"][:].astype(float).sum(axis=1)
            means = ((total[:-1] + total[1:]) * 0.5).reshape(3, -1).mean(axis=1)
            np.testing.assert_allclose(means, [0., 90., 15.], rtol=2e-7)
        with self.assertRaisesRegex(ValueError, "missing GloFAS day"):
            series(manifest, self.root, self.start-86400, self.start+86400, 360)
        self.mapping["reach_id"] = "wrong"
        mapping.write_text(json.dumps(self.mapping))
        with self.assertRaisesRegex(ValueError, "reach_id"):
            build(source, mapping, self.mesh, self.dep, self.obc, self.start,
                  self.start+86400, 360, self.root / "bad")
        with netCDF4.Dataset(raw, "a") as ds:
            ds["dis24"][1, 1, 0] = 10.
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            series(manifest, self.root, self.start, self.start+86400, 360)

    def test_freshwater_uses_zero_salt_and_depth_weighted_startup(self):
        path=self.make_startup()
        m=self.run_builder(path)
        self.assertEqual(m["tracers"]["salinity_psu"],0.)
        self.assertEqual(m["tracers"]["startup_sha256"],digest(path))
        with netCDF4.Dataset(self.root/"product/river.nc") as ds:
            self.assertTrue(np.all(ds["river_salt"][:]==0))
            np.testing.assert_array_equal(ds["river_temp"][:],np.tile([10.,13.],(len(ds.dimensions["time"]),1)))
            np.testing.assert_allclose(ds["river_flux"][10],[100*.028316846592,200*.028316846592])

    def test_freshwater_refuses_wrong_start(self):
        path=self.make_startup()
        with netCDF4.Dataset(path,"r+") as ds:
            ds["Itime2"][:]=1000
        with self.assertRaisesRegex(ValueError,"clock"):
            self.run_builder(path)

    def test_written_forcing(self):
        result = self.run_builder()
        self.assertEqual(result["river_number"], 2)
        self.assertAlmostEqual(result["nodes"][1]["weight"], 2 / 3)
        self.assertAlmostEqual(result["checks"]["source_volume_m3"], 450 * 3600 * 0.028316846592)
        self.assertAlmostEqual(result["checks"]["written_volume_m3"], result["checks"]["source_volume_m3"], places=2)
        nml = (self.root / "product/river.nml").read_text()
        self.assertEqual(nml.count("RIVER_VERTICAL_DISTRIBUTION = 'uniform'"), 2)
        with netCDF4.Dataset(self.root / "product/river.nc") as ds:
            self.assertEqual(ds.variables["time"].dtype, np.float64)
            np.testing.assert_allclose(ds["river_flux"][10], np.array([100, 200]) * 0.028316846592)
        with self.assertRaises(FileExistsError):
            self.run_builder()

    def test_obc_overlap(self):
        self.mapping["nodes"][0]["node_id"] = 1
        with self.assertRaisesRegex(ValueError, "solid-boundary"):
            self.run_builder()

    def test_dry_node(self):
        self.mapping["wet_depth_floor_m"] = 2.1
        with self.assertRaisesRegex(ValueError, "must be wet"):
            self.run_builder()

    def test_changed_mesh(self):
        self.mesh.write_text(self.mesh.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "hash differs"):
            self.run_builder()

    def test_bad_weights(self):
        self.mapping["nodes"][0]["width_m"] = -1
        with self.assertRaisesRegex(ValueError, "positive finite"):
            self.run_builder()

    def test_missing_coverage(self):
        self.end += 1
        with self.assertRaisesRegex(ValueError, "bracket"):
            self.run_builder()

    def test_source_gaps(self):
        self.rows.pop(1)
        self.source["records"] = 2
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_builder()

    def test_negative_flow(self):
        self.rows[1][2] *= -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.run_builder()

    def test_wrong_input_units(self):
        self.rows[1][2] = self.rows[1][1]
        with self.assertRaisesRegex(ValueError, "conversion"):
            self.run_builder()


if __name__ == "__main__":
    unittest.main()
