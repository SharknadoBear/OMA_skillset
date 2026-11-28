"""Exercise a mixed open/solid mesh, fixed faces and native round-trip of a depth-uniform correction."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import netCDF4 as nc
import numpy as np

from ocean_projection_geometry import build,external_edges,sha
from ocean_momentum_start import encode


def expect_error(fn,match):
    try:
        fn()
    except ValueError as err:
        if match not in str(err):
            raise
    else:
        raise AssertionError("Expected rejection: "+match)


def run(folder):
    origin=folder/"start.nc";ribbon=folder/"ribbon.nc"
    lon=np.array([10.,10.,11.,11.,10.5],"f4");lat=np.array([20.,21.,21.,20.,20.5],"f4")
    tri=np.array([[1,2,5],[2,3,5],[3,4,5],[4,1,5]],dtype="i4")
    h=np.array([50,55,45,55,60],"f4")
    common={"lon":("node",lon),"lat":("node",lat),"h":("node",h),"lonc":("nele",lon[tri-1].mean(axis=1)),
            "latc":("nele",lat[tri-1].mean(axis=1)),"h_center":("nele",h[tri-1].mean(axis=1))}
    for p in (origin,ribbon):
        with nc.Dataset(p,"w") as f:
            for k,size in {"three":3,"nele":4,"node":5,"nobc":2}.items():f.createDimension(k,size)
            f.CoordinateSystem="GeoReferenced"
            f.createVariable("nv","i4",("three","nele"))[:]=tri.T
            for k,(dim,val) in common.items():f.createVariable(k,"f4",(dim,))[:]=val
            if p==ribbon:
                for k,dim,vec in (("child_node","node",np.arange(1,6)),("child_element","nele",np.arange(1,5)),
                                  ("ordered_obc_local","nobc",[1,2])):
                    f.createVariable(k,"i4",(dim,))[:]=vec
                f.createVariable("cell_weight","f4",("nele",))[:]=[1,1,.3,1]
            else:
                for k,size in (("time",None),("siglay",2),("siglev",3)):f.createDimension(k,size)
                f.createVariable("art1","f4",("node",))[:]=np.full(5,1e6)
                f.createVariable("obc_nodes","i4",("nobc",))[:]=[1,2]
                for k,dim in (("wet_nodes","node"),("wet_cells","nele")):
                    f.createVariable(k,"i4",("time",dim))[0]=1
                f.createVariable("zeta","f4",("time","node"))[0]=0
                f.createVariable("Itime","i4",("time",))[0]=40587
                f.createVariable("Itime2","i4",("time",))[0]=0
                f.createVariable("siglev_center","f4",("siglev","nele"))[:]=np.repeat(np.array([0.,-.25,-1.])[:,None],4,axis=1)
                for key in ("u","v"):
                    layer=np.repeat(np.array([.4,.0],dtype="f4")[:,None],4,axis=1)
                    f.createVariable(key,"f4",("time","siglay","nele"))[0]=layer
                    f.createVariable(key+"a","f4",("time","nele"))[0]=np.full(4,.1,dtype="f4")
    edge=folder/"open.csv"
    g=SimpleNamespace(startup=origin,history=origin,ribbon=ribbon,output_dir=folder/"geometry",
                      startup_sha256=sha(origin),ribbon_sha256=sha(ribbon),open_edges=None)
    expect_error(lambda:build(g),"supply --open-edges")
    # A wholly open exterior component has a unique closed-loop edge set.
    walls,_,open_loop=external_edges(tri-1,np.arange(4),None)
    assert len(walls)==0 and len(open_loop)==4
    g.open_edges=edge;edge.write_text("node_a,node_b\n1,5\n")
    expect_error(lambda:build(g),"non-exterior")
    edge.write_text("node_a,node_b\n1,2\n")
    geometry=build(g)
    assert (geometry["open_edges"],geometry["wall_edges"],geometry["fixed_faces"])==(1,3,3)
    assert geometry["native_variable_identity"]["nv"]["shape"]==[3,4]
    copied=folder/"changed_grid.nc"
    import shutil
    shutil.copyfile(origin,copied)
    with nc.Dataset(copied,"r+") as bad:
        bad["h"][1]=999.
    saved=g.history;g.history=copied;g.output_dir=folder/"invalid_geometry"
    expect_error(lambda:build(g),"grids differ: h")
    g.history=saved
    target=folder/"target.npz";arrays=folder/"adjusted.npz";binding=folder/"projection.json"
    def source_target(stamp):
        np.savez(target,node_id=np.arange(1,6),epoch_utc_s=np.array([-10,0,10])+stamp,zeta_knots_m=np.zeros((3,5),"f4"))
    source_target(0)
    with nc.Dataset(origin) as f:
        ua,va=(np.asarray(f[k][0]).copy() for k in ("ua","va"))
    ua[2]+=.2;va[2]-=.12
    def packet():
        np.savez(arrays,element=np.arange(1,5),ua=ua,va=va)
        binding.write_text(json.dumps({"norm":"velocity","start_sha256":sha(origin),"nopen_faces":3,
            "target_sha256":sha(target),"momentum_successor_arrays_sha256":sha(arrays)}))
    a=SimpleNamespace(original=origin,projection=binding,arrays=arrays,target=target,ribbon=ribbon,
                      output=folder/"altered.nc",receipt=folder/"readback.json")
    packet()
    ua[0]+=.1;packet();expect_error(lambda:encode(a),"changed weight-one")
    assert not a.output.exists() and not a.receipt.exists()
    ua[0]=np.float32(.1);source_target(30);packet();expect_error(lambda:encode(a),"native startup UTC")
    source_target(0);packet();result=encode(a)
    assert result["fixed_ribbon_faces"]==3 and result["physics"]["u"]["max_vertical_shear_change_m_s"]<1e-7
    with nc.Dataset(origin) as x,nc.Dataset(a.output) as y:
        assert np.array_equal(y["ua"][0],ua) and np.array_equal(y["va"][0],va)
        assert np.array_equal(y["zeta"][:],x["zeta"][:]) and np.isclose(y["u"][0,0,2],.6)
    print("Verified explicit mixed-arc geometry, protected faces, source UTC, shear and split-mode round-trip.")


if __name__=="__main__":
    with TemporaryDirectory() as temp:run(Path(temp))
