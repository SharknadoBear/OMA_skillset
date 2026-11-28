"""Verify scalar/vector observation scoring with analytic moving profiles and a dry cell."""
from argparse import Namespace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import netCDF4
import numpy as np
import pandas as pd

from hawaii_validation import digest, radar_pairs, score
from hawaii_validation_adcp import main as score_adcp


def test(folder):
    start=1756684800
    clocks=np.array([0,10800,21600])
    top=np.array([[[0.,4.],[1.,0.]],[[3.,1.],[np.nan,np.nan]],[[6.,-2.],[1.,0.]]])
    samples=pd.DataFrame(dict(epoch=[0,3600,7200,10800,21600,25200,-3600],cell_id=[2,1,2,1,1,1,1]))
    interpolated=radar_pairs(samples,clocks,np.array([0,1]),top,10800)
    np.testing.assert_allclose(interpolated.model_u,[1.,1.,np.nan,3.,6.,np.nan,np.nan],equal_nan=True)
    np.testing.assert_allclose(interpolated.model_v,[0.,3.,np.nan,1.,-2.,np.nan,np.nan],equal_nan=True)
    assert interpolated.exact_native_clock.tolist()==[True,False,False,True,True,False,False]
    assert np.isnan(radar_pairs(samples,clocks,np.array([0,1]),top,7200).model_u.iloc[1])
    geo=folder/"grid.nc"
    model=folder/"native.nc"
    for path in (geo,model):
        with netCDF4.Dataset(path,"w") as f:
            for name,n in dict(node=4,nele=2,three=3,siglay=3,time=2).items():
                f.createDimension(name,n)
            def var(name,dims,val,kind="f8"):
                f.createVariable(name,kind,dims)[:]=val
            for k,x in dict(lon=[-158,-157.99,-158,-157.99],lat=[21,21,21.01,21.01],h=[100]*4).items():
                var(k,("node",),x)
            var("nv",("three","nele"),[[1,2],[3,3],[2,4]],"i4")
            sig=np.tile([[-.1],[-.5],[-.9]],(1,4));var("siglay",("siglay","node"),sig)
            if path==model:
                var("Itime",("time",),[start//86400+40587]*2,"i4")
                var("Itime2",("time",),[0,21600000],"i4")
                var("wet_nodes",("time","node"),np.ones((2,4)),"i4")
                var("wet_cells",("time","nele"),[[1,0],[1,0]],"i4")
                var("zeta",("time","node"),np.zeros((2,4)))
                for name,field in dict(temp=20+10*sig,salinity=34-sig).items():
                    var(name,("time","siglay","node"),np.array([field,field+2]))
                for k,x in [("u",.3),("v",-.4)]:
                    var(k,("time","siglay","nele"),np.full((2,3,2),x))
    row=dict(epoch=start+10800,depth_m=30.,w0=.2,w1=.3,w2=.5,theta0_degC=18.,practical_salinity=35.3,profile="d1")
    pd.DataFrame([dict(row,cell_id=1),dict(row,cell_id=2)]).to_csv(folder/"sg513.csv.gz",index=False)
    pd.DataFrame([dict(epoch=start+offset,site="fixture",cell_id=i,u_m_s=.3,v_m_s=-.4)
                  for offset in (0,3600) for i in (1,2)]).to_csv(folder/"hfr.csv.gz",index=False)
    utc=pd.to_datetime([start,start+21600],unit="s",utc=True)
    pd.DataFrame(dict(utc=utc,station="FIX",observed_m=0.,astronomical_m=0.)).to_csv(folder/"gauges.csv.gz",index=False)
    mapping=folder/"mapping.json"
    mapping.write_text(json.dumps(dict(stations=[dict(id="FIX",cell_id=1,element_lon=-158.,element_lat=21.,use="MSL water level")])))
    observations=folder/"observations.json"
    observations.write_text(json.dumps(dict(geometry_sha256=digest(geo),stations_sha256=digest(mapping),
        outputs={p.name:digest(p) for p in folder.glob("*.csv.gz")})))
    a=Namespace(observations=observations,geometry=geo,mapping=mapping,out=folder/"scores",history=[model],
                station=None,max_gap_hours=6.,min_depth=.1,station_cadence=360)
    score(a)
    r=json.loads((a.out/"validation.json").read_text())
    assert r["matched"]==dict(gauges=2,glider=1,radar=1)
    bin_scores=next(iter(r["profile_depth_bins"].values()))
    assert bin_scores["temperature_C"]["rmse"]<1e-8 and bin_scores["practical_salinity"]["rmse"]<1e-8
    assert r["radar_m_s"]["fixture"]["vector_rmse_m_s"]<1e-8
    assert r["radar_hourly_m_s"]["fixture"]["matched_vectors"]==2
    assert r["radar_hourly_m_s"]["fixture"]["available_vectors"]==4
    assert r["radar_hourly_m_s"]["fixture"]["vector_rmse_m_s"]<1e-8
    a.max_gap_hours=3.
    score(a)
    assert json.loads((a.out/"validation.json").read_text())["matched"]["glider"]==0
    sonar=pd.DataFrame([dict(epoch=start+10800, instrument="ship", ensemble=1, depth_m=30., cell_id=c,
                             u_m_s=.3,v_m_s=-.4) for c in (1,2)])
    sonar.to_csv(folder/"sonar.csv.gz",index=False)
    spec=folder/"sonar.json"
    spec.write_text(json.dumps(dict(geometry_sha256=digest(geo),path="sonar.csv.gz",
        sha256=digest(folder/"sonar.csv.gz"),data_status="Synthetic test")))
    score_adcp(Namespace(observations=spec,geometry=geo,history=[model],out=folder/"supplement",
                         max_gap_hours=6.,min_depth=.1))
    s=json.loads((folder/"supplement/shipboard_adcp.json").read_bytes())
    assert s["matched_rows"]==1 and next(iter(s["scores"]["ship"].values()))["vector_rmse_m_s"]<1e-8
    attempts=[]
    for window,beg in enumerate([0,21600]):
        sub=folder/str(window);sub.mkdir()
        hp=sub/"hawaii_0001.nc";shutil.copyfile(model,hp)
        if window:
            with netCDF4.Dataset(hp,"r+") as f:
                f["Itime2"][:]=[21600000,43200000]
                for key in ("temp","salinity"):f[key][:]=f[key][:]+2
        with netCDF4.Dataset(sub/"hawaii_station_timeseries.nc","w") as f:
            for key,n in dict(time=2,station=1,name_strlen=3).items():f.createDimension(key,n)
            f.createVariable("name_station","S1",("station","name_strlen"))[:]=np.array([list("FIX")],dtype="S1")
            t=f.createVariable("time","f8",("time",));t.units="seconds since 1970-01-01";t[:]=[start+beg,start+beg+21600]
            for key,val in dict(lon=-158.,lat=21.,h=100.).items():f.createVariable(key,"f8",("station",))[:]=[val]
            f.createVariable("zeta","f8",("time","station"))[:]=np.zeros((2,1))
        attempts.append(dict(directory=str(window)))
    seg=folder/"segments.json"
    seg.write_text(json.dumps(dict(schema="fvcom_ocean_score_segments_v1",attempts=attempts)))
    a.history=None;a.segments=seg;a.max_gap_hours=6;a.out=folder/"multisegment"
    score(a)
    for which in ("history","station"):
        seam=json.loads((a.out/(which+"_seams.json")).read_bytes())
        assert seam["deduplicated_records"]==1 and seam["unique_records"]==3
        assert seam["seams"][0]["decision"]=="keep_previous_identical"
    assert json.loads((a.out/"validation.json").read_bytes())["matched"]==r["matched"]
    with netCDF4.Dataset(folder/"1/hawaii_station_timeseries.nc","r+") as f:f["zeta"][0,0]=.02
    try:score(a)
    except ValueError as e:assert "different native station endpoint" in str(e)
    else:raise AssertionError("different station endpoint was silently dropped")
    with netCDF4.Dataset(folder/"1/hawaii_0001.nc","r+") as f:f["salinity"][0,0,0]+=1.
    try:score(a)
    except ValueError as e:assert "different native history endpoint" in str(e)
    else:raise AssertionError("different history endpoint was silently dropped")
    seam=json.loads((a.out/"history_seams.json").read_bytes())["seams"][0]
    assert seam["fields"]["salinity"]["different_values"]==1 and seam["fields"]["salinity"]["max_abs_difference"]==1.
    assert json.loads((a.out/"validation.json").read_bytes())["status"]=="rejected"


if __name__=="__main__":
    with TemporaryDirectory() as raw:
        test(Path(raw))
    print("Analytic wet/dry, profile/velocity, segment seam deduplication and mismatch evidence passed.")
