"""Check dated multi-checkpoint qualification against independent native-format fixtures."""
from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ocean_outputs import collect
from selftest_audit_fvcom_production import START, END, state_file, sha256


class OceanOutputTest(unittest.TestCase):
    def test_segment_checkpoints_and_job(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            t=START+timedelta(minutes=6)
            ocean=root/"ocean_run.nml"
            ocean.write_text("\n".join(f"{k} = '{v}'," for k,v in {
                "START_DATE":START.isoformat(),"END_DATE":END.isoformat(),
                "EXTSTEP_SECONDS":1.2,"ISPLIT":2,"INPUT_DIR":".","STARTUP_TYPE":"hotstart",
                "STARTUP_FILE":"init.nc","OBC_ON":"T","WETTING_DRYING_ON":"T","OUT_SALT_TEMP":"F",
                "OUT_VELOCITY_3D":"F","NC_OUT_INTERVAL":"seconds=360","OUT_INTERVAL":"seconds=360",
                "RST_FIRST_OUT":t.isoformat(),"RST_OUT_INTERVAL":"seconds=360"}.items()))
            (root/"stdout.log").write_text("TADA!\n")
            start=root/"init.nc"
            hist=root/"grid.nc"
            stat=root/"station.nc"
            mid=root/"checkpoint1.nc"
            end=root/"checkpoint2.nc"
            state_file(start,[100],[START],complete=True)
            for output in (hist,stat):
                state_file(output,[100,250,400],[START,t,END],complete=False)
            state_file(mid,[250],[t],complete=True)
            state_file(end,[400],[END],complete=True)
            case=dict(schema="fvcom_ocean_attempt_v1",case_name="ocean",executable_sha256="a"*64,mpi_ranks=128,
                      start_utc=START.isoformat(),end_utc=END.isoformat(),namelist_sha256=sha256(ocean),
                      inputs={"init.nc":{"sha256":sha256(start)}})
            (root/"case.json").write_text(json.dumps(case))
            ident=sha256(root/"case.json")
            (root/"attempt_manifest.json").write_text(json.dumps(dict(**case,name=root.name,case_sha256=ident)))
            (root/"launch_identity.json").write_text(json.dumps(dict(job_id="123",case_sha256=ident,
                                                        executable_sha256=case["executable_sha256"],mpi_ranks=128)))
            accounting=root/"sacct.psv"
            header="JobID|State|ExitCode\n123|COMPLETED|0:0\n"
            accounting.write_text(header+"123.0|COMPLETED|0:0\n")
            args=[root,accounting,[hist],[stat]]
            result=collect(*args,[mid,end])
            self.assertEqual(result["outputs"]["station"]["record_count"],3)
            self.assertEqual(result["checkpoints"][-1]["sha256"],sha256(end))
            with self.assertRaisesRegex(ValueError,"scheduled dates"):
                collect(*args,[end])
            accounting.write_text(header+"123.0|FAILED|1:0\n")
            with self.assertRaisesRegex(ValueError,"123.0"):
                collect(*args,[mid,end])


if __name__=="__main__":
    unittest.main()
