"""Populate a verified spherical FVCOM hotstart from mapped ocean analysis and tide fields."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np

from freshwater import gravity, reference_columns
from lake_initial import MJD, complete, native_times, sha, utc, verify_reader_layout


def dens3(s,t,p):
    """Pinned FVCOM JACKET_MCDOUGALL_2D. Potential temperature, practical salinity, pressure in bar."""
    t,s,p=(np.asarray(a,dtype="f4") for a in (t,s,p))
    if np.any(s<0) or np.any(p<0):
        raise ValueError("Negative salinity or gauge pressure")
    root=np.sqrt(s)
    rho=(999.842594+t*(.06793952+t*(-.009095290+t*(.0001001685+t*(-.000001120083+t*.000000006536332)))))
    rho+=s*((.824493+t*(-.00408990+t*(.000076438+t*(-.000000824670+t*.00000000538750))))
            +root*(-.00572466+t*(.000102270-t*.00000165460))+s*.00048314)
    k0=(19659.33+t*(144.4304+t*(-1.706103+t*(.009648704-t*.00004190253))))
    k0+=s*((52.84855+t*(-.3101089+t*(.006283263-t*.00005084188)))
           +root*(.3886640+t*(.009085835-t*.0004619924)))
    k1=(3.186519+t*(.02212276+t*(-.0002984642+t*.000001956415)))
    k1+=s*(.006704388+t*(-.0001847318+t*.0000002059331)+root*.0001480266)
    k2=.0002102898+t*(-.00001202016+t*.0000001394680)+s*(-.000002040237+t*(.00000006128773+t*.0000000006207323))
    bulk=k0+p*(k1+p*k2)
    return (rho*bulk/(bulk-p)-1000.)*.001


def fixed_profile_reference(specification, sigma, depth, latitude):
    """Evaluate an external physical-depth profile at each layer's resting depth."""
    path, depth_key, temp_key, salt_key = specification
    keys = [depth_key, temp_key, salt_key]
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(set(keys)) != 3 or not set(keys).issubset(reader.fieldnames or []):
            raise ValueError("Supply three distinct columns for depth, potential temperature and practical salinity")
        profile = np.array([[float(row[key]) for key in keys] for row in reader])
    if len(profile) < 2 or not np.isfinite(profile).all():
        raise ValueError("Reference profile requires at least two complete finite samples")
    z, t, s = profile.T
    if z[0] < 0 or np.any(np.diff(z) <= 0) or t.min() < -3 or t.max() > 45 or s.min() < 0 or s.max() > 45:
        raise ValueError("Check physical-depth order, potential temperature in Celsius and practical salinity")
    resting_depth = -sigma.astype("f8") * depth
    if np.any(resting_depth <= 0) or np.any(np.diff(resting_depth, axis=0) <= 0):
        raise ValueError("Expected positive-downward, ordered wet layer centers")
    temperature = np.interp(resting_depth, z, t).astype("f4")
    salinity = np.interp(resting_depth, z, s).astype("f4")
    pressure = (-sigma * depth) * gravity(latitude) * 1.025 * .01
    density = dens3(salinity, temperature, pressure)
    details = dict(method="external_fixed_depth_profile", reference_surface_m=0.,
                   source_sha256=sha(path), columns=keys, samples=len(z),
                   source_depth_range_m=[float(z[0]), float(z[-1])],
                   shallow_endpoint_holds=int(np.count_nonzero(resting_depth < z[0])),
                   deep_endpoint_holds=int(np.count_nonzero(resting_depth > z[-1])))
    return [temperature, salinity, density], details


def freeze(template, fields, output, minimum, umol, prandtl, reference_profile=None):
    if output.exists() or min(minimum,umol,prandtl)<=0:
        raise ValueError("Use a new output file and positive native initialization parameters")
    output.parent.mkdir(parents=True,exist_ok=True)
    with nc.Dataset(fields) as f,nc.Dataset(template) as t:
        verify_reader_layout(t)
        if len(t.dimensions["time"])!=1 or getattr(t,"CoordinateSystem","")!="GeoReferenced":
            raise ValueError("Expected a single-record native spherical restart template")
        if not np.array_equal(t["nv"][:],f["nv"][:]) or not np.allclose(t["h"][:],f["h"][:],rtol=0,atol=1e-4):
            raise ValueError("Mapped fields and native restart use different child geometry")
        if np.max(abs((complete(t["lon"])-complete(f["lon"])+180.)%360.-180.))>2e-5 or not np.allclose(t["lat"][:],f["lat"][:],atol=2e-5,rtol=0):
            raise ValueError("Native and parent geographic indexing differ")
        sig=complete(t["siglay"])
        if not np.allclose(sig,complete(f["siglay"]),rtol=0,atol=1e-6):
            raise ValueError("Vertical grid mismatch")
        target=native_times(f)[0]
        get=lambda k: complete(f[k],0)
        h=complete(t["h"]);tri=complete(t["nv"]).astype(int).T-1
        eta=get("zeta");d=h+eta;g=gravity(complete(t["lat"]))
        # The common native wet/dry initialization clamps exposed nodes to a positive minimum depth.
        if np.any(d<minimum-1e-5):
            raise ValueError("Mapped initial free surface violates native positive-depth floor")
        wet=d>minimum+1e-5; cells=wet[tri].all(axis=1)
        if not wet.all():
            raise ValueError("This offshore bootstrap requires all initially wet cells; supply a wet/dry-specific adapter")
        salt,temp=get("salinity"),get("temp")
        if np.min(salt)<0 or np.max(salt)>45 or np.min(temp)<-3 or np.max(temp)>45:
            raise ValueError("Mapped science fields outside physical limits")
        rho=dens3(salt,temp,(-sig)*d*g*1.025*.01)
        pot=dens3(salt,temp,np.zeros_like(temp))*1000.
        inverted=np.maximum(-np.diff(pot,axis=0),0)
        density_screen={
            "reference_pressure_bar":0,
            "interfaces":int(inverted.size),
            "inversions_over_0p005_kg_m3":int(np.count_nonzero(inverted>.005)),
            "largest_potential_density_inversion_kg_m3":float(inverted.max()),
            "potential_density_anomaly_kg_m3_min_max":[float(pot.min()),float(pot.max())],
            "surface_minus_bottom_temperature_C_quantiles":np.quantile(temp[0]-temp[-1],[0,.5,.95,1]).tolist(),
        }
        del pot,inverted
        if reference_profile is None:
            refs,diagnostic=reference_columns(sig,h,eta,wet,[temp,salt,rho])
        else:
            refs,diagnostic=fixed_profile_reference(reference_profile,sig,h,complete(t["lat"]))
        static=set(k for k,v in t.variables.items() if "time" not in v.dimensions)
        state={"temp":temp,"salinity":salt,"rho1":rho,"tmean1":refs[0],"smean1":refs[1],"rmean1":refs[2],
               "zeta":eta,"et":eta,"el_press":get("ib_head"),"u":get("u"),"v":get("v"),"ua":get("ua"),"va":get("va"),
               "wet_nodes":wet,"wet_nodes_prev_int":wet,"wet_cells":cells,"wet_cells_prev_int":cells,
               "wet_cells_prev_ext":cells}
        for key in ("omega","ww","tauc","viscofm","viscofh","inundation_cells"):
            if key in t.variables:
                state[key]=np.zeros(t[key].shape[1:],dtype=t[key].dtype)
        for key,interior in dict(km=2*umol,kq=2*umol,kh=2*umol/prandtl,l=1,q2=1e-8,q2l=1e-8).items():
            a=np.zeros(t[key].shape[1:],dtype="f4");a[1:-1]=interior;state[key]=a
        stamp=target.strftime("%Y-%m-%dT%H:%M:%S.%f"); interval=target-MJD
        state.update(iint=0,time=interval.total_seconds()/86400,Itime=interval.days,
                     Itime2=interval.seconds*1000+interval.microseconds//1000)
        ignored={"Times","file_date"}
        unknown=set(t.variables)-static-set(state)-ignored
        if unknown:
            raise ValueError(f"Unclassified native restart variables: {sorted(unknown)}")
        with TemporaryDirectory(dir=output.parent) as folder:
            draft=Path(folder)/output.name
            shutil.copyfile(template,draft)
            with nc.Dataset(draft,"r+") as out:
                for k,val in state.items():
                    if not np.isfinite(val).all():
                        raise ValueError(f"Nonfinite initial state {k}")
                    if "time" in out[k].dimensions:
                        out[k][0]=val
                    else:out[k][:]=val
                for k in ignored.intersection(out.variables):
                    out[k][0]=np.frombuffer(stamp.encode(),dtype="S1")
                out.source="GLORYS daily co-located ocean profiles, registered TPXO, spherical absolute air pressure"
                out.history="Bounded deep-ocean native DENS3 hotstart "+stamp
            with nc.Dataset(draft) as fcheck:
                if native_times(fcheck)!=[target]:
                    raise ValueError("Native startup clock round-trip mismatch")
                for k,v in state.items():
                    a=fcheck[k][0] if "time" in fcheck[k].dimensions else fcheck[k][:]
                    if not np.array_equal(a,np.asarray(v,dtype=fcheck[k].dtype)):
                        raise ValueError(f"Native startup write differs: {k}")
            draft.replace(output)
    result=dict(schema="fvcom_deep_ocean_initial_v1",status="verified",utc=stamp,
                template_sha256=sha(template),mapped_parent_sha256=sha(fields),startup_sha256=sha(output),
                rho_anomaly_range=[float(rho.min()),float(rho.max())],density_reference=diagnostic,
                potential_density_screen=density_screen,
                unobserved_vertical_velocity="zero initialization; GLORYS has only horizontal currents",
                turbulence="native default",static_geometry="retained native spherical restart coordinates, cor and sponge")
    output.with_suffix(".json").write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("template","fields","output"):p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--minimum-depth",type=float,required=True);p.add_argument("--vertical-mixing",type=float,required=True)
    p.add_argument("--vertical-prandtl",type=float,required=True)
    p.add_argument("--reference-profile",nargs=4,metavar=("CSV","DEPTH_M","POTENTIAL_T_C","PRACTICAL_S"),
                   help="Use the named CSV columns as a fixed common static profile for all lead-in dates")
    a=p.parse_args();print(freeze(a.template,a.fields,a.output,a.minimum_depth,a.vertical_mixing,a.vertical_prandtl,
                                  a.reference_profile)["startup_sha256"])
