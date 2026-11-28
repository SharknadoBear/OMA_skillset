"""Encode and verify a registered depth-uniform momentum correction in a spherical all-wet FVCOM hotstart."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import netCDF4 as nc
import numpy as np
from ocean_projection_geometry import fixed_ribbon

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def encode(a):
    binding=json.loads(a.projection.read_bytes())
    if (sha(a.original)!=binding["start_sha256"] or sha(a.arrays)!=binding["momentum_successor_arrays_sha256"]
            or sha(a.target)!=binding["target_sha256"]):
        raise ValueError("Projection, target tendency or original startup identity differs")
    if binding["norm"]!="velocity":
        raise ValueError("Expected a registered area-weighted velocity projection")
    if a.output.resolve()==a.receipt.resolve() or a.output.exists() or a.receipt.exists():
        raise ValueError("Use separate new output and receipt paths")
    if len({a.original.resolve(),a.target.resolve(),a.arrays.resolve(),a.projection.resolve(),a.ribbon.resolve()})!=5:
        raise ValueError("Supply distinct original, date-specific target, adjusted arrays, decision and ribbon")
    with np.load(a.arrays) as field:
        wants={k:field[k].copy() for k in ("ua","va","element")}
    diag={}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as tmp,nc.Dataset(a.original) as src:
        src.set_auto_mask(False)
        unchanged_count=len(src.variables)-4
        if (getattr(src,"CoordinateSystem","")!="GeoReferenced" or len(src.dimensions["time"])!=1 or
                any(np.any(src[key][0]!=1) for key in ("wet_cells","wet_nodes"))):
            raise ValueError("Expected a one-record, all-wet, native spherical FVCOM startup")
        tri=np.asarray(src["nv"][:],int).T-1;obc=np.asarray(src["obc_nodes"][:],int)-1
        with nc.Dataset(a.ribbon) as ribbon:
            lock=fixed_ribbon(ribbon,tri,obc,src)-1
        if len(lock)!=binding["nopen_faces"]:
            raise ValueError("Registered count disagrees with the fixed open-boundary face set")
        with np.load(a.target) as target:
            if (not np.array_equal(target["node_id"],np.arange(1,len(src.dimensions["node"])+1)) or
                    not np.array_equal(target["zeta_knots_m"][1],src["zeta"][0])):
                raise ValueError("Projection target elevation or native node indexing differs from the startup")
            times=np.asarray(target["epoch_utc_s"])
            model_msec=(int(src["Itime"][0])-40587)*86400000+int(src["Itime2"][0])
            if times.shape!=(3,) or np.any(np.diff(times)<=0) or times[1]*1000!=model_msec:
                raise ValueError("Source target knots do not bracket the exact native startup UTC")
        if not np.array_equal(wants["element"],np.arange(1,len(src.dimensions["nele"])+1)):
            raise ValueError("Unregistered native element order")
        draft=Path(tmp)/a.output.name
        shutil.copyfile(a.original,draft)
        with nc.Dataset(draft,"r+") as f:
            f.set_auto_mask(False)
            for axis in ("u","v"):
                key=axis+"a"
                orig_mean=np.asarray(src[key][0],dtype="f8")
                new_mean=np.asarray(wants[key],dtype="f8")
                if (new_mean.shape!=orig_mean.shape or src[axis].dimensions!=("time","siglay","nele")
                        or src[key].dimensions!=("time","nele")):
                    raise ValueError("Invalid native momentum dimensions")
                delta=new_mean-orig_mean
                if not np.isfinite(delta).all() or np.any(delta[lock]!=0):
                    raise ValueError("Nonfinite correction or changed weight-one ribbon")
                f[key][0]=wants[key]
                for k in range(len(f.dimensions["siglay"])):
                    f[axis][0,k]=(np.asarray(src[axis][0,k],dtype="f8")+delta).astype("f4")
        with nc.Dataset(draft) as f:
            f.set_auto_mask(False)
            if src.ncattrs()!=f.ncattrs() or any(src.getncattr(k)!=f.getncattr(k) for k in f.ncattrs()):
                raise ValueError("Global provenance changed")
            for k in src.variables:
                x,y=src[k],f[k]
                if (x.dtype!=y.dtype or x.dimensions!=y.dimensions or x.ncattrs()!=y.ncattrs() or
                        any(not np.array_equal(x.getncattr(attr),y.getncattr(attr)) for attr in x.ncattrs())):
                    raise ValueError("Variable header changed: "+k)
                if k not in ("u","v","ua","va") and not np.array_equal(x[:],y[:]):
                    raise ValueError("Unexpected variable change: "+k)
            for axis in ("u","v"):
                key=axis+"a";mean=np.asarray(f[key][0],dtype="f8")
                if not np.array_equal(mean,wants[key]):
                    raise ValueError("Native barotropic velocity readback differs")
                delta=mean-np.asarray(src[key][0],dtype="f8")
                layer_mean=np.zeros_like(mean);precision=0.;shear_error=0.;prev=None
                for k in range(len(f.dimensions["siglay"])):
                    v,w=(np.asarray(x[axis][0,k],dtype="f8") for x in (f,src))
                    actual=v-w
                    if not np.array_equal(v[lock],w[lock]):
                        raise ValueError("Weight-one layer velocity changed")
                    precision=max(precision,float(np.max(abs(actual-delta))))
                    if prev is not None:
                        shear_error=max(shear_error,float(np.max(abs(actual-prev))))
                    prev=actual
                    dz=np.asarray(f["siglev_center"][k],dtype="f8")-np.asarray(f["siglev_center"][k+1],dtype="f8")
                    layer_mean+=dz*v
                metric={"max_layer_delta_roundoff_m_s":precision,"max_vertical_shear_change_m_s":shear_error,
                        "max_depth_mean_mismatch_m_s":float(np.max(abs(layer_mean-mean)))}
                tol=max(2e-7,2*np.finfo(f[axis].dtype).eps*max(np.abs(mean)))
                if max(metric.values())>tol:
                    raise ValueError(metric)
                metric["encoded_tolerance_m_s"]=float(tol)
                diag[axis]=metric
        draft.replace(a.output)
    result=dict(schema="fvcom_projected_momentum_start_v1",status="verified",scope="input preparation",
                original_sha256=binding["start_sha256"],arrays_sha256=sha(a.arrays),projection_sha256=sha(a.projection),
                target_tendency_sha256=binding["target_sha256"],ribbon_sha256=sha(a.ribbon),fixed_ribbon_faces=len(lock),
                other_variables_identical=unchanged_count,physics=diag,
                output=str(a.output),output_sha256=sha(a.output))
    a.receipt.write_text(json.dumps(result,indent=2)+"\n")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--startup","--original",dest="original",type=Path,required=True)
    for k in ("projection","arrays","ribbon","target","output","receipt"):
        p.add_argument("--"+k,type=Path,required=True)
    print(json.dumps(encode(p.parse_args()),indent=2))
