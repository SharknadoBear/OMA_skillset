"""Test real clock, pressure, depth endpoint masks, native depth averages and identical physical OBC."""

from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np

from build_ocean_parent import composition,sha,type1_elevation
from ocean_profiles import clock
from ocean_clock import set_metadata,validate as validate_clock
from ocean_ribbon import build
from ocean_parent import OceanParent, bracketing, check_parent_product
from build_ocean_parent import layer_weights


def test(root):
    grid=root/"grid.nc";tpl=root/"template.nc";profile=root/"profiles.nc";tide=root/"tide.nc";atm=root/"atm.nc"
    lon=np.array([-160.,-159.8,-160.,-159.8]);lat=np.array([20.,20.,20.2,20.2])
    tri=np.array([[1,2,3],[3,2,4]],dtype=int).T
    for file in (grid,tpl):
        with nc.Dataset(file,"w") as f:
            for d,n in (("node",4),("nele",2),("three",3),("siglay",2),("siglev",3),("nobc",2)):f.createDimension(d,n)
            def w(k,val,*dims,typ="f4"):f.createVariable(k,typ,dims)[:]=val
            coord_type="f8" if file==grid else "f4"
            w("lon",lon,"node",typ=coord_type);w("lat",lat,"node",typ=coord_type);w("nv",tri,"three","nele",typ="i4")
            w("h",np.full(4,100.),"node");w("obc_nodes",[1,2],"nobc",typ="i4")
            for key,v in (("siglev",[0,-.3,-1]),("siglay",[-.15,-.65])):
                w(key,np.repeat(np.array(v)[:,None],4,axis=1),key,"node")
                w(key+"_center",np.repeat(np.array(v)[:,None],2,axis=1),key,"nele")
            for k,v in (("x",lon*1e5),("y",lat*1e5)):w(k,v,"node")
            for k,v in (("xc",lon*1e5),("yc",lat*1e5),("lonc",lon),("latc",lat),("h_center",np.ones(4)*100)):
                w(k,v[tri-1].mean(axis=0),"nele")
    preliminary=root/"preliminary.nc";build(grid,preliminary,3,[1200,3600])
    with nc.Dataset(preliminary) as first:
        assert np.array_equal(first["lon"][:],lon)
        assert np.array_equal(first["lonc"][:],lon[tri-1].mean(axis=0))
        weights=first["node_weight"][:].astype("f8")
    half=root/"half_step.nc"
    build(grid,half,1.5,[1200,3600])
    with nc.Dataset(half) as new:
        w=new["node_weight"][:].astype("f8")
        assert np.allclose(w*(2.-w),weights,rtol=2e-7,atol=0.)
    with nc.Dataset(tpl,"r+") as native:
        native["lon"][:]=lon+2.
    for dt,relax,template in ((np.nan,[1200,3600],None),(3,[np.nan],None),(3,[1200,3600],tpl)):
        try: build(grid,root/"invalid.nc",dt,relax,template)
        except ValueError: pass
        else: raise AssertionError("Invalid relaxation or shifted native geometry accepted")
    with nc.Dataset(tpl,"r+") as native:
        native["lon"][:]=lon
    rib=root/"ring.nc";build(grid,rib,3,[1200,3600],tpl)
    sec=clock("2025-08-18T00:00:00Z")
    with nc.Dataset(profile,"w") as f:
        for k,n in (("time",2),("node",4),("nele",2),("depth",3)):f.createDimension(k,n)
        f.horizontal_grid_sha256=sha(rib)
        f.createVariable("time","i8",("time",))[:]=[sec-43200,sec+43200]
        f.createVariable("depth","f4",("depth",))[:]=[.5,50,200]
        for dim in ("node","nele"):
            f.createVariable(dim+"_last_level","i2",(dim,))[:]=2
            for k,v in (("latitude",lat),("longitude",lon)):
                f.createVariable(dim+"_"+k,"f8",(dim,))[:]=v if dim=="node" else v[tri-1].mean(axis=0)
        f.createVariable("zos","f4",("time","node"))[:]=.5
        for k,dim,vals in (("thetao","node",[27,21,8]),("so","node",[34.2,34.7,35]),
                           ("uo","nele",[.4,.1,-.2]),("vo","nele",[-.2,-.1,.1])):
            f.createVariable(k,"f4",("time","depth",dim))[:]=np.broadcast_to(np.array(vals)[None,:,None],(2,3,len(f.dimensions[dim])))
    with nc.Dataset(tide,"w") as f:
        for k,n in (("time",3),("node",4),("nele",2)):f.createDimension(k,n)
        f.grid_sha256=sha(rib);f.createVariable("time","i8",("time",))[:]=sec+np.arange(3)*360
        for k,d,v in (("elevation","node",.2),("velocity_u","nele",.1),("velocity_v","nele",.05)):
            f.createVariable(k,"f4",("time",d))[:]=v
    with nc.Dataset(atm,"w") as f:
        for k in ("time","south_north","west_east"):f.createDimension(k,2)
        x,y=np.meshgrid([-161.,-159.],[19.,21.]);f.createVariable("XLONG","f4",("south_north","west_east"))[:]=x
        f.createVariable("XLAT","f4",("south_north","west_east"))[:]=y
        f.createVariable("Itime","i4",("time",))[:]=sec//86400+40587
        f.createVariable("Itime2","i4",("time",))[:]=[0,3600000]
        v=f.createVariable("air_pressure","f4",("time","south_north","west_east"));v.units="Pa";v[:]=100325
    nest=root/"nest.nc";obc=root/"obc.nc"
    m=composition(rib,profile,tide,atm,nest,150)
    assert m["records"]==3 and m["maximum_depth_average_roundoff_m_s"]<1e-7
    type1_elevation(rib,nest,obc)
    with nc.Dataset(nest) as n,nc.Dataset(obc) as b:
        assert np.allclose(n["zeta"][:],.80,atol=.002)
        assert np.allclose(n["ua"][:],.3*n["u"][:,0]+.7*n["u"][:,1],atol=5e-8)
        assert np.allclose(n["va"][:],.3*n["v"][:,0]+.7*n["v"][:,1],atol=5e-8)
        assert np.array_equal(b["elevation"][:],n["zeta"][:,:2])
        assert np.all(n["u"][:,0]>n["u"][:,1]) and np.all(n["temp"][:,0]>n["temp"][:,1])
        assert np.all(n["weight_node"][:,:2]==1) and np.all(n["weight_node"][:,2:]<.01)
    with nc.Dataset(nest,"r+") as n:
        assert validate_clock(n)["records"]==3
        for key,attr in (("Times","time_zone"),("Itime","format"),("Itime2","units"),("time","time_zone")):
            n[key].delncattr(attr)
            try:
                validate_clock(n)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Unrecognized native clock accepted without {key}:{attr}")
            set_metadata(n)
        n["Itime2"][0]=1
        try:
            validate_clock(n)
        except ValueError:
            pass
        else:
            raise AssertionError("Disagreement between native UTC representations was accepted")


def donor_test(root):
    with nc.Dataset(root/"native_glorys.nc","w") as f:
        for dim,n in (("time",2),("depth",3),("latitude",5),("longitude",5)):
            f.createDimension(dim,n)
        for name,vector,units in (("time",[0,86400],"seconds since 2025-08-16 00:00:00"),
                                  ("depth",[.5,50,150],"m"),("latitude",np.arange(5)*.1+20,"degrees_north"),
                                  ("longitude",np.arange(5)*.1-160,"degrees_east")):
            v=f.createVariable(name,"f8",(name,));v[:]=vector;v.units=units
        f["depth"].positive="down"
        for key,std,unit in (("uo","eastward_sea_water_velocity","m s-1"),("vo","northward_sea_water_velocity","m s-1"),
                             ("thetao","sea_water_potential_temperature","degrees_C"),("so","sea_water_salinity","1e-3")):
            v=f.createVariable(key,"f4",("time","depth","latitude","longitude"),fill_value=np.nan)
            v.standard_name=std;v.units=unit
            a=np.ones((2,3,5,5))*np.array([24,15,8])[None,:,None,None]
            a[:,:,:,3]=np.nan
            if key=="vo":a[:,2,:,:]=np.nan
            v[:]=a
        v=f.createVariable("zos","f4",("time","latitude","longitude"));v.standard_name="sea_surface_height_above_geoid";v.units="m";v[:]=.5
        op=OceanParent(f)
        m=op.mapping([-159.84],[20.16],30)
        assert m["last"][0]==1 and np.allclose(m["weights"][:2].sum(axis=2),1)
        curve=op.profiles(f["thetao"][0],m)
        assert np.allclose(curve[:,0],[24,15,15])
        values,below,ex=layer_weights(op.z,[curve],m["last"],np.array([[.5],[30],[90]]),50)
        assert ex==40 and below==1 and values[0][-1,0]==15
        for action in (lambda:layer_weights(op.z,[curve],m["last"],np.array([[30],[110]]),50),
                       lambda:op.mapping([-159.6],[20.2],5),lambda:bracketing(op.clock,op.clock[0]-1)):
            try: action()
            except ValueError: pass
            else:raise AssertionError("Expected closed donor, extent or temporal guard rejection")


if __name__=="__main__":
    check_parent_product({"schema_version":"glorys_manifest_v1","source":{
        "product_id":"GLOBAL_MULTIYEAR_PHY_001_030","dataset_id":"cmems_mod_glo_phy_my_0.083deg_P1D-m"}})
    for archive in ("s3z,t3z,u3z,v3z,ssh/2025", "daily_netcdf/2025"):
        try:
            check_parent_product({"schema_version":"hycom_manifest_v1","source":{
                "product_id":"ESPC-D-V02","dataset_id":archive}})
        except ValueError as error:
            assert "pressure" in str(error) and "temperature" in str(error)
        else:
            raise AssertionError("Unnormalized hybrid-coordinate ocean source was accepted")
    with TemporaryDirectory() as d:
        test(Path(d));donor_test(Path(d))
    print("Ocean source composition, wet vertical fields, vector depth mean, pressure and exact type-1 subset passed.")
