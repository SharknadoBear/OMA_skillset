"""Compose spherical FVCOM parent fields and type-3 nesting on an explicitly sampled clock."""

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from ocean_parent import bracketing, finite, sha
from ocean_clock import set_metadata,validate as verify_native_clock


def gravity(lat):
    r=np.deg2rad(lat)
    return (9.780327*(1+.0053024*np.sin(r)**2-.0000058*np.sin(2*r)**2)).astype("f4")


def write_clock(f, clock):
    f.createDimension("time",None); f.createDimension("DateStrLen",26)
    days=clock//86400+40587
    for k,typ,a,unit in (("time","f8",days+(clock%86400)/86400,"days since 1858-11-17 00:00:00"),
                         ("Itime","i4",days,"days since 1858-11-17 00:00:00"),
                         ("Itime2","i4",clock%86400*1000,"msec since 00:00:00"),("iint","i4",np.arange(len(clock))+1,"1")):
        v=f.createVariable(k,typ,("time",));v.units=unit;v[:]=a
    text=np.datetime_as_string(clock.astype("datetime64[s]"),unit="us")
    f.createVariable("Times","S1",("time","DateStrLen"))[:]=np.asarray(text,"S26").view("S1").reshape(-1,26)
    set_metadata(f)
    verify_native_clock(f)


class Pressure:
    def __init__(self,f,lon,lat):
        if f["air_pressure"].units.lower() not in ("pa","pascal","pascals"):
            raise ValueError("Absolute meteorological pressure must use Pa")
        self.v=f["air_pressure"]
        self.clock=(np.asarray(f["Itime"][:],dtype="i8")-40587)*86400+np.asarray(f["Itime2"][:],dtype="i8")//1000
        if self.v.dimensions==("time","node"):
            if np.max(abs((finite(f["lon"][:])-lon+180)%360-180))>2e-5 or np.max(abs(finite(f["lat"][:])-lat))>2e-5:
                raise ValueError("Nodal atmospheric series has a different target grid")
            self.indices=None
        else:
            if self.v.dimensions!=("time","south_north","west_east"):
                raise ValueError("Use native structured or geographically identical nodal pressure")
            xx,yy=(finite(f[k][0] if f[k].ndim==3 else f[k][:]) for k in ("XLONG","XLAT"))
            x=xx[0] if xx.ndim==2 else xx
            y=yy[:,0] if yy.ndim==2 else yy
            if not np.allclose(xx,x) or not np.allclose(yy,y[:,None] if yy.ndim==2 else y):
                raise ValueError("Expected a rectilinear ERA5 absolute pressure grid")
            tx=lon-360*np.round((lon-np.mean(x))/360)
            if (np.diff(x)<=0).any() or (np.diff(y)<=0).any() or (tx<x[0]).any() or (tx>x[-1]).any() or (lat<y[0]).any() or (lat>y[-1]).any():
                raise ValueError("Structured pressure grid does not bracket target")
            ix=np.clip(np.searchsorted(x,tx)-1,0,len(x)-2); iy=np.clip(np.searchsorted(y,lat)-1,0,len(y)-2)
            fx=(tx-x[ix])/(x[ix+1]-x[ix]);fy=(lat-y[iy])/(y[iy+1]-y[iy])
            c=iy*len(x)+ix
            self.indices=np.stack((c,c+1,c+len(x),c+len(x)+1))
            self.weights=np.stack(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
        self.i=None

    def at(self,sec):
        i,f=bracketing(self.clock,sec)
        if i!=self.i:
            def nodes(j):
                p=finite(self.v[j]).ravel()
                return p if self.indices is None else np.sum(self.weights*p[self.indices],axis=0)
            self.p,self.q=nodes(i),nodes(i+1)
            if not np.all((self.p>80000)&(self.p<110000)&(self.q>80000)&(self.q<110000)):
                raise ValueError("Pressure in Pa outside physically supported range")
            self.i=i
        return self.p*(1-f)+self.q*f


def layer_weights(z,values,last,depth,max_extension):
    """Interpolate each sigma physical depth, retaining bounded constant endpoint values."""
    extension=depth[-1]-z[last]
    if not np.isfinite(depth).all() or depth.min()<0 or not np.all(np.diff(depth,axis=0)>0):
        raise ValueError("Nonpositive water column or reversed native layers")
    if extension.max()>max_extension:
        raise ValueError(f"Deep endpoint extension {extension.max():.2f} m exceeds frozen {max_extension:g} m")
    k=np.clip(np.searchsorted(z,depth)-1,0,len(z)-2)
    w=np.clip((depth-z[k])/(z[k+1]-z[k]),0,1)
    n=np.arange(len(last))
    v=[((1-w)*a[k,n]+w*a[k+1,n]).astype("f4") for a in values]
    return v, int(np.count_nonzero(depth>z[last])), max(0.,float(extension.max()))


def composition(geometry,profile,tides,surface,output,max_extension,template=None):
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError(output)
    partial=output.with_suffix(".partial.nc")
    bound={"grid":sha(geometry),"profiles":sha(profile),"tides":sha(tides),"pressure":sha(surface)}
    if template:bound["native_template"]=sha(template)
    with nc.Dataset(geometry) as g,nc.Dataset(profile) as p,nc.Dataset(tides) as tide,nc.Dataset(surface) as atm,nc.Dataset(partial,"w") as out:
        if p.horizontal_grid_sha256!=bound["grid"] or tide.grid_sha256!=bound["grid"]:
            raise ValueError("Profile, tide and geometry identities differ")
        ribbon="child_node" in g.variables
        if ribbon and not template and getattr(g,"template_sha256","preliminary")=="preliminary":
            raise ValueError("Native nesting requires child runtime coordinates; provide --native-template")
        times=np.asarray(tide["time"][:],dtype="i8")
        ptime=np.asarray(p["time"][:],dtype="i8");z=finite(p["depth"][:])
        node=np.asarray(g["child_node"][:],dtype=int)-1 if ribbon else np.arange(len(g.dimensions["node"]))
        cell=np.asarray(g["child_element"][:],dtype=int)-1 if ribbon else np.arange(len(g.dimensions["nele"]))
        tri=np.asarray(g["nv"][:],dtype=int).T-1
        for d in ("node","nele","siglay","siglev","three"):
            out.createDimension(d,len(g.dimensions[d]))
        for key in ("lon","lat","h","nv","siglay","siglev","lonc","latc","h_center","siglay_center","siglev_center","x","y","xc","yc"):
            if key in g.variables:
                v=g[key]; out.createVariable(key,"i4" if key=="nv" else "f4",v.dimensions)[:]=v[:]
        if template:
            with nc.Dataset(template) as nt:
                if not np.array_equal(nt["nv"][:,cell],node[tri].T+1):
                    raise ValueError("Native template connectivity differs on selected child")
                for key,ids,dim in [(k,node,"node") for k in ("x","y","lon","lat","h","siglay","siglev")]+[(k,cell,"nele") for k in ("xc","yc","lonc","latc","h_center","siglay_center","siglev_center")]:
                    v=nt[key]; value=finite(v[:]) if not ribbon else finite(v[:])[...,ids]
                    if key not in out.variables:out.createVariable(key,"f4",v.dimensions)
                    if key in ("h","siglay","siglev") and not np.allclose(out[key][:],value,atol=1e-4,rtol=0):
                        raise ValueError(f"Template {key} changed")
                    out[key][:]=value
        lon,lat,h=(finite(out[k][:]) for k in ("lon","lat","h"))
        if np.max(abs((finite(p["node_longitude"][:])-lon+180)%360-180))>2e-5 or not np.allclose(finite(p["node_latitude"][:]),lat,rtol=0,atol=2e-5):
            raise ValueError("Runtime node positions exceed source rounding tolerance")
        if "latc" in out.variables:
            dx=(finite(p["nele_longitude"][:])-finite(out["lonc"][:])+180)%360-180
            dy=finite(p["nele_latitude"][:])-finite(out["latc"][:])
            if np.max(np.hypot(dx*np.cos(np.radians(finite(out["latc"][:]))),dy)*111320)>60:
                raise ValueError("Runtime face positions differ by over 60 m; rebuild parent fields on exact centres")
        sl=finite(out["siglay"][:]);sv=finite(out["siglev"][:])
        sc=finite(out["siglay_center"][:]) if "siglay_center" in out.variables else sum(sl[:,v] for v in tri.T)/3
        vc=finite(out["siglev_center"][:]) if "siglev_center" in out.variables else sum(sv[:,v] for v in tri.T)/3
        dz=-np.diff(vc,axis=0)
        if (dz<=0).any() or not np.allclose(dz.sum(axis=0),1,atol=2e-6):
            raise ValueError("Invalid native layer thickness")
        write_clock(out,times)
        for k,d,unit in (("zeta",("node",),"m"),("ib_head",("node",),"m"),
                         ("ua",("nele",),"m/s"),("va",("nele",),"m/s"),("u",("siglay","nele"),"m/s"),
                         ("v",("siglay","nele"),"m/s"),("temp",("siglay","node"),"degrees_C"),("salinity",("siglay","node"),"1e-3")):
            v=out.createVariable(k,"f4",("time",*d),zlib=True,complevel=1)
            v.units=unit
        if ribbon:
            for key,dim in (("weight_node","node"),("weight_cell","nele")):
                v=out.createVariable(key,"f4",("time",dim),zlib=True,complevel=1)
                source_key="node_weight" if dim=="node" else "cell_weight"
                v[:]=np.broadcast_to(g[source_key][:],(len(times),len(g.dimensions[dim])))
        pressure=Pressure(atm,lon,lat)
        lastnode,lastcell=(np.asarray(p[k+"_last_level"][:],dtype=int) for k in ("node","nele"))
        grav=gravity(lat);cached=None;worst_extension=0.;extra=0;max_uv_mean=0.
        for it,t in enumerate(times):
            i,f=bracketing(ptime,t)
            if cached!=i:
                first={k:finite(p[k][i]) for k in ("thetao","so","zos","uo","vo")}
                diff={k:finite(p[k][i+1])-v for k,v in first.items()}; cached=i
            def at(k):return first[k]+f*diff[k]
            ib=(101325.-pressure.at(t))/(1025.*grav)
            eta=at("zos")+finite(tide["elevation"][it])+ib
            depth=h+eta
            nodez=-sl*depth
            cellz=-sc*depth[tri].mean(axis=1)
            (temp,salt),exn,delta=layer_weights(z,(at("thetao"),at("so")),lastnode,nodez,max_extension)
            (u,v),exc,de=layer_weights(z,(at("uo"),at("vo")),lastcell,cellz,max_extension)
            worst_extension=max(worst_extension,delta,de);extra+=exn+exc
            u+=finite(tide["velocity_u"][it]);v+=finite(tide["velocity_v"][it])
            ua=np.sum(u*dz,axis=0).astype("f4");va=np.sum(v*dz,axis=0).astype("f4")
            max_uv_mean=max(max_uv_mean,float(np.max(abs(ua-np.sum(dz*u,axis=0)))),float(np.max(abs(va-np.sum(dz*v,axis=0)))))
            for key,val in (("temp",temp),("salinity",salt),("u",u),("v",v),("ua",ua),("va",va),("zeta",eta),("ib_head",ib)):
                if not np.isfinite(val).all():raise ValueError(f"Nonfinite mapped {key}")
                out[key][it]=val
        out.CoordinateSystem="GeoReferenced"
        out.datum="GLORYS absolute dynamic topography retained, zero common offset; TPXO tide and explicit pressure head once."
        out.source_bindings=json.dumps(bound)
        out.sigma_depth_interpolation="Linear on actual instantaneous h+zeta, nearest endpoint below/above donor centres"
        out.velocity_definition="Earth east/north, GLORYS depth-resolved plus single horizontally mapped TPXO barotropic velocity"
    partial.replace(output)
    result=dict(schema="fvcom_spherical_ocean_parent_v1",status="verified",files=bound,output=str(output),
                output_sha256=sha(output),records=len(times),first_seconds=int(times[0]),last_seconds=int(times[-1]),
                maximum_endpoint_extension_m=worst_extension,layer_locations_below_parent=int(extra),
                possible_layer_locations=int((len(node)+len(cell))*len(sl)*len(times)),maximum_depth_average_roundoff_m_s=max_uv_mean,
                datum_offset_m=0,ib_reference_pa=101325,rho_reference=1025,native_gravity="latitude dependent")
    output.with_suffix(".json").write_text(json.dumps(result,indent=2));return result


def type1_elevation(ribbon, nested, destination):
    """Use exactly the physical elevations applied to the ordered child OBC in the nesting product."""
    if destination.exists():raise FileExistsError(destination)
    with nc.Dataset(ribbon) as g,nc.Dataset(nested) as f:
        if json.loads(f.source_bindings)["grid"]!=sha(ribbon):
            raise ValueError("Nesting stage uses different ribbon geometry")
        local=np.asarray(g["ordered_obc_local"][:],dtype=int)-1
        child=np.asarray(g["child_node"][:],dtype=int)[local]
        if len(child)!=len(set(child)):
            raise ValueError("Duplicated physical OBC identity")
        sec=(np.asarray(f["Itime"][:],dtype="i8")-40587)*86400+np.asarray(f["Itime2"][:],dtype="i8")//1000
        draft=destination.with_suffix(".partial.nc")
        with nc.Dataset(draft,"w",format="NETCDF3_64BIT_OFFSET") as out:
            out.createDimension("nobc",len(child))
            write_clock(out,sec)
            out.createVariable("obc_nodes","i4",("nobc",))[:]=child
            v=out.createVariable("elevation","f4",("time","nobc"));v.units="meters"
            for begin in range(0,len(sec),256):
                block=slice(begin,min(len(sec),begin+256))
                v[block]=np.asarray(f["zeta"][block])[:,local]
            out.source="Exact physical OBC subset of the type-3 parent including IB once"
        with nc.Dataset(draft) as check:
            if not np.array_equal(check["obc_nodes"][:],child):raise ValueError("Identity changed at publication")
            for begin in range(0,len(sec),256):
                block=slice(begin,min(len(sec),begin+256))
                if not np.array_equal(check["elevation"][block],np.asarray(f["zeta"][block])[:,local]):
                    raise ValueError("Published type-1 and type-3 elevations differ")
    draft.replace(destination)
    return dict(path=str(destination),sha256=sha(destination),records=len(sec),nodes=len(child),max_mismatch_m=0.)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    for name in ("grid","profiles","tides","pressure","output"):q.add_argument("--"+name,type=Path,required=True)
    q.add_argument("--max-vertical-extension",type=float,required=True);q.add_argument("--native-template",type=Path)
    q.add_argument("--type1-output",type=Path)
    a=q.parse_args()
    report=composition(a.grid,a.profiles,a.tides,a.pressure,a.output,a.max_vertical_extension,a.native_template)
    if a.type1_output:
        report["physical_obc"]=type1_elevation(a.grid,a.output,a.type1_output)
        a.output.with_suffix(".json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
