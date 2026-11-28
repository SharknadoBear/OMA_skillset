"""Verify the exact native UTC readers or issue a metadata-only corrected nesting file."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import netCDF4 as nc
import numpy as np

MJD="days since 1858-11-17 00:00:00"
MSEC="msec since 00:00:00"
FORMAT="defined reference date"
NATIVE_ATTRS={"Times":{"time_zone":"UTC"},"Itime":{"units":MJD,"format":FORMAT,"time_zone":"UTC"},
              "Itime2":{"units":MSEC,"time_zone":"UTC"},
              "time":{"long_name":"time","units":MJD,"format":FORMAT,"time_zone":"UTC"}}


def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def set_metadata(f,template=None):
    for key,attributes in NATIVE_ATTRS.items():
        for attr,value in attributes.items():
            if template is not None:
                value=template[key].getncattr(attr)
            f[key].setncattr(attr,value)


def validate(f):
    t=f["Times"];i=f["Itime"];j=f["Itime2"];v=f["time"]
    if (t.dtype!=np.dtype("S1") or t.dimensions!=("time","DateStrLen")
            or len(f.dimensions["DateStrLen"])!=26 or not f.dimensions["time"].isunlimited()):
        raise ValueError("Native Times requires NC_CHAR(time,DateStrLen=26) on unlimited time")
    if any(k.dimensions!=("time",) for k in (i,j,v)) or i.dtype!=np.dtype("i4") or j.dtype!=np.dtype("i4") or v.dtype.kind!="f":
        raise ValueError("Invalid native UTC clock dimensions or types")
    for k in (t,i,j,v):
        if getattr(k,"time_zone",None)!="UTC":raise ValueError(f"Native {k.name}:time_zone must be UTC")
    for k in (i,v):
        if getattr(k,"format",None) not in ("modified julian day (MJD)",FORMAT) or getattr(k,"units",None)!=MJD:
            raise ValueError(f"Invalid native MJD reference on {k.name}")
    if getattr(j,"units",None)!=MSEC:raise ValueError("Invalid native Itime2 millisecond units")
    chars=np.ascontiguousarray(t[:]).view("S26").reshape(-1).astype("U26")
    days=np.asarray(i[:],dtype="i8");ms=np.asarray(j[:],dtype="i8")
    epoch=((days-40587)*86400000+ms).astype("datetime64[ms]")
    if (not len(days) or np.any((ms<0)|(ms>=86400000)) or np.any(np.diff(epoch)<=np.timedelta64(0,"ms"))
            or not np.array_equal(chars,np.datetime_as_string(epoch.astype("datetime64[us]"),unit="us"))):
        raise ValueError("Explicit UTC character and integer clocks disagree")
    true=days+ms/86400000.
    if not np.array_equal(np.asarray(v[:]),true.astype(v.dtype)):raise ValueError("Floating MJD clock disagrees")
    return {"primary_recognized_reader":"TMtype_CHAR_DATE","secondary_recognized_reader":"TMtype_INT2_MJD",
            "records":len(days),"first":chars[0],"last":chars[-1],"float_time_type":str(v.dtype)}


def same_data(source,modified):
    """Identical HDF5 chunks prove identical arrays without deflating the entire 3-D record twice."""
    import h5py
    count=0
    with h5py.File(source,"r") as a,h5py.File(modified,"r") as b:
        if set(a)!=set(b):raise ValueError("Dataset inventory changed")
        for k in a:
            x,y=a[k],b[k]
            if x.shape!=y.shape or x.dtype!=y.dtype or x.chunks!=y.chunks:
                raise ValueError("Storage layout changed for "+k)
            if x.chunks is None:
                if not np.array_equal(x[...],y[...]):raise ValueError("Contiguous data changed for "+k)
            else:
                if x.id.get_num_chunks()!=y.id.get_num_chunks():raise ValueError("Chunk count changed for "+k)
                for j in range(x.id.get_num_chunks()):
                    off=x.id.get_chunk_info(j).chunk_offset
                    if x.id.read_direct_chunk(off)!=y.id.read_direct_chunk(off):
                        raise ValueError(f"Data changed for {k} at chunk {off}")
                    count+=1
    return count


def upgrade(source,template,destination,expected_source,expected_template):
    if sha(source)!=expected_source or sha(template)!=expected_template:raise ValueError("Unregistered scientific source or template")
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    draft=destination.with_name(destination.name+"."+uuid.uuid4().hex+".partial")
    shutil.copyfile(source,draft)
    with nc.Dataset(template) as native,nc.Dataset(draft,"r+") as out:
        set_metadata(out,native)
    with nc.Dataset(draft) as final:
        qa=validate(final)
        fields=len(final.variables)
    chunks=same_data(source,draft)
    draft.replace(destination)
    return dict(schema="fvcom_ocean_native_clock_successor_v1",status="verified",source_sha256=expected_source,
                template_sha256=expected_template,scientific_fields_unchanged=True,variables=fields,
                complete_stored_chunks_identical=chunks,clock=qa,output_sha256=sha(destination),output=str(destination))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True);parser.add_argument("--template",type=Path)
    parser.add_argument("--output",type=Path);parser.add_argument("--source-sha");parser.add_argument("--template-sha")
    parser.add_argument("--receipt",type=Path)
    a=parser.parse_args()
    if a.output:
        if not all((a.template,a.source_sha,a.template_sha,a.receipt)):parser.error("Upgrade requires template, both SHA values and receipt")
        result=upgrade(a.source,a.template,a.output,a.source_sha,a.template_sha)
        a.receipt.write_text(json.dumps(result,indent=2,default=str))
    else:
        with nc.Dataset(a.source) as src:result=validate(src)
    print(json.dumps(result,indent=2,default=str))
