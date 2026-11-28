import unittest
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np

from ocean_history import inspect, inspect_geometry, inventory
from ocean_budget import budget
from ocean_period_budget import assemble
from lake_physics import sha
from ocean_replay import compare as replay, FIELDS
from ocean_spinup import mixed_layer, potential_density, run


def history(path, shift):
    with nc.Dataset(path,"w") as d:
        for key,n in dict(time=2,node=3,nele=1,three=3,siglev=4,siglay=3).items():
            d.createDimension(key,n)
        def var(name,dims,data):
            v=d.createVariable(name,"f8",dims)
            v[:]=data
            return v
        var("Itime",("time",),[0,0]).units="days since 2025-09-01 00:00:00"
        var("Itime2",("time",),[0,10800000])
        for name,values in dict(h=[60,60,60],lon=[-158.,-158.,-157.9],lat=[21.,21.1,21.],
                                art1=[1,2,3]).items():
            var(name,("node",),values)
        var("siglev",("siglev","node"),np.tile([0,-.25,-.5,-1],(3,1)).T)
        var("nv",("three","nele"),[[1],[2],[3]])
        var("zeta",("time","node"),np.zeros((2,3)))
        var("wet_nodes",("time","node"),np.ones((2,3)))
        var("wet_cells",("time","nele"),[[1],[1]])
        shape=(2,3,3)
        var("salinity",("time","siglay","node"),np.full(shape,35.))
        var("temp",("time","siglay","node"),np.tile(np.array([26.,24.,18.])[None,:,None],(2,1,3))+shift)
        for key in ("u","v"):
            var(key,("time","siglay","nele"),np.zeros((2,3,1)))
        for key in ("ua","va"):
            var(key,("time","nele"),np.zeros((2,1)))


class OceanHistoryTest(unittest.TestCase):
    def test_restart_segment_budgets(self):
        def store(path, record):
            path.write_text(json.dumps(record))
        times = ["2025-09-01T0"+str(i)+":00:00Z" for i in range(3)]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folders = []
            for i in range(2):
                job = str(i + 20)
                folder = root / job
                (folder/"ledger").mkdir(parents=True)
                folders.append(folder)
                manifest = folder/"attempt_manifest.json"
                inputs = {"ocean.nc":{"sha256":"e"*64}, "restart.nc":{"sha256":str(i)*64}}
                case = dict(case_id="hi", name=job, inputs=inputs, executable_sha256="f"*64,
                            binding_sha256="b"*64, case_sha256=str(i+4)*64, start_utc=times[i], end_utc=times[i+1])
                store(manifest, case)
                identification = dict(job_id=job, case_sha256=case["case_sha256"], accounting_sha256="a"*64)
                anchor = dict(status="verified", method="startup_restart", start_utc=times[i],
                              startup_restart_sha256=str(i)*64, startup_restart_record_index=0)
                terminal = dict(status="verified", utc=times[i+1], job_id=job, sha256=str(i+1)*64, record_index=0)
                store(folder/"outputs.json", dict(**identification, status="verified", time_anchor=anchor, checkpoints=[terminal]))
                terms = dict(marine_external=dict(outward_m3=2, external_pe_m3=5),
                             nest_updates=dict(accepted_inner_eta_m3=1),
                             marine_tracer_1=dict(volume_m3=100, initial_C_m3=2000+i*5, final_C_m3=2005+i*5,
                                                  vertical_diffusion_C_m3=5),
                             marine_tracer_2=dict(volume_m3=100, initial_psu_m3=3000+i*3, final_psu_m3=3003+i*3,
                                                  advection_and_depth_psu_m3=3))
                store(folder/"ledger/ledger.json", dict(**identification, schema="fvcom_ocean_ledger_v1", status="reduced",
                      attempt=job, attempt_sha256=sha(manifest), hours=1, start_utc=times[i], end_utc=times[i+1],
                      integrals=terms, closure=dict(C_m3=0, psu_m3=0, expected_volume_change_m3=4)))
                (folder/"history.csv").write_text("utc,volume_m3,salt_psu_m3,temperature_degC_m3\n"
                    f"{times[i]},{100+i*5},{3000+i*3},{2000+i*5}\n"
                    f"{times[i+1]},{104+i*5},{3003+i*3},{2005+i*5}\n")
            report = assemble(folders[::-1], root, times[0], times[2])
            self.assertEqual(report["summed_native_increments"], dict(volume_m3=8, salt_psu_m3=6, temperature_degC_m3=10))
            self.assertEqual(report["summed_restart_jumps"]["volume_m3"], 1)
            self.assertEqual(report["within_segment_residual"]["volume_m3"], 0)
            receipt = json.loads((folders[0]/"outputs.json").read_bytes())
            receipt["checkpoints"][0]["record_index"] = 1
            store(folders[0]/"outputs.json", receipt)
            with self.assertRaisesRegex(ValueError, "unrelated incoming restart"):
                assemble(folders, root, times[0], times[2])

    def test_wet_extrema_ids(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"rest.nc"
            history(path,0.)
            with nc.Dataset(path,"r+") as data:
                data["zeta"][1]=[100.,-2.,3.]
                data["wet_nodes"][1]=[0,1,1]
                data["ua"][1]=[3.]
                data["va"][1]=[4.]
                metrics=inventory(data,1,inspect_geometry(data))
            self.assertEqual((metrics["min_eta_m"],metrics["min_eta_node"]),(-2.,2))
            self.assertEqual((metrics["max_eta_m"],metrics["max_eta_node"]),(3.,3))
            self.assertEqual((metrics["max_depthmean_speed_m_s"],metrics["max_depthmean_speed_element"]),(5.,1))

    def test_restart_replay(self):
        with TemporaryDirectory() as folder:
            first,second=Path(folder)/"first.nc",Path(folder)/"second.nc"
            history(first,0.)
            history(second,0.01)
            clock=("2025-09-01T00:00:00Z","2025-09-01T03:00:00Z",10800)
            limits=dict.fromkeys(FIELDS,0.)
            self.assertEqual(replay([first],[first],*clock,limits)["status"],"passed")
            diff=replay([first],[second],*clock,limits)
            self.assertEqual(diff["status"],"failed")
            self.assertAlmostEqual(diff["fields"]["temp"]["rms"],0.01)
            self.assertEqual(diff["fields"]["temp"]["samples"],18)
            with nc.Dataset(second,"r+") as ds:
                ds["wet_nodes"][0,0]=0
            diff=replay([first],[second],*clock)
            self.assertEqual(diff["wet_mask_differences"]["wet_nodes"],1)
            self.assertEqual(diff["fields"]["temp"]["samples"],15)

    def test_identical_segment_endpoint(self):
        with TemporaryDirectory() as folder:
            a,b=Path(folder)/"first.nc",Path(folder)/"second.nc"
            history(a,0.)
            history(b,0.)
            with nc.Dataset(b,"r+") as d:
                d["Itime2"][:]=[10800000,21600000]
            clock=("2025-09-01T00:00:00Z","2025-09-01T06:00:00Z",10800)
            self.assertEqual(replay([a,b],[a,b],*clock)["records"],3)
            with nc.Dataset(b,"r+") as d:
                d["salinity"][0,2,1]=35.5
            with self.assertRaisesRegex(ValueError,"Different native fields"):
                replay([a,b],[a,b],*clock)

    def test_sigma_zero_and_threshold(self):
        np.testing.assert_allclose(potential_density(35.,0.),1028.10633,atol=2e-4)
        z=np.array([[5.,5.],[15.,15.],[25.,25.]])
        s=np.full(z.shape,35.0)
        t=np.array([[25.,25.],[25.,25.],[23.,25.]])
        mld=mixed_layer(s,t,z)
        self.assertTrue(15<mld[0]<25)
        self.assertTrue(np.isnan(mld[1]))

    def test_endpoints_and_inventory(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            a,b=root/"first.nc",root/"second.nc"
            history(a,0.)
            history(b,0.1)
            args=Namespace(start="2025-09-01T00:00:00Z",end="2025-09-01T03:00:00Z",cadence_seconds=10800,
                           geometry=a,history=[a],first=[a],second=[b],output=root/"validation")
            self.assertEqual(inspect(args)["records"],2)
            result=run(args)
            self.assertAlmostEqual(result["temperature_3d_rms_C"],.1)
            self.assertEqual(result["salinity_3d_rms"],0.)
            self.assertEqual(result["mld_common_area_fraction"],1.)
            args.end="2025-09-01T06:00:00Z"
            with self.assertRaisesRegex(ValueError,"Missing"):
                inspect(args)

    def test_hourly_native_budget(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            history_file=root/"history.csv"
            history_file.write_text("utc,volume_m3,salt_psu_m3,temperature_degC_m3\n"
                                    "2025-09-01T00:00:00Z,100,3000,2000\n"
                                    "2025-09-01T01:00:00Z,104,3003,2005\n")
            ledger_file=root/"ledger.json"
            proof=dict(schema="fvcom_ocean_ledger_v1",status="reduced",job_id="123",case_sha256="a"*64,
                       start_utc="2025-09-01T00:00:00Z",end_utc="2025-09-01T01:00:00Z",hours=1,
                       integrals={"marine_tracer_1":{"initial_C_m3":2000,"final_C_m3":2005},
                                  "marine_tracer_2":{"initial_psu_m3":3000,"final_psu_m3":3003},
                                  "marine_external":{"outward_m3":2,"external_pe_m3":5},
                                  "nest_updates":{"accepted_inner_eta_m3":1}},
                       closure={"C_m3":0,"psu_m3":0,"expected_volume_change_m3":4})
            ledger_file.write_text(json.dumps(proof))
            result=budget(history_file,ledger_file)
            self.assertEqual(result["volume_residual_m3"],0.)
            self.assertEqual(result["independent_tracer_balance"]["salt_psu_m3"]["snapshot_minus_native_change"],0.)
            proof["start_utc"]="2025-08-31T00:00:00Z"
            ledger_file.write_text(json.dumps(proof))
            with self.assertRaisesRegex(ValueError,"intervals differ"):
                budget(history_file,ledger_file)


if __name__=="__main__":
    unittest.main()
