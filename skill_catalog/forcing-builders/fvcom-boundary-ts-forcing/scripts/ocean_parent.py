"""Bounded wet-ocean GLORYS12 interpolation for spherical FVCOM nodes and faces."""

import hashlib
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finite(values):
    return np.ma.asarray(values, dtype="f8").filled(np.nan)


def xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)))


def source_path(folder):
    folder = Path(folder)
    health = json.loads((folder / "health_report.json").read_bytes())
    manifest = json.loads((folder / "manifest.json").read_bytes())
    check_parent_product(manifest)
    path = folder / "subset.nc"
    if not (health["pass"] and health["complete"] and manifest["complete"]
            and health["plan_hash"] == manifest["plan_hash"] and sha(path) == manifest["assembled"]["sha256"]):
        raise ValueError("GLORYS subset does not match its checked provider receipt")
    return path


def check_parent_product(manifest):
    source = manifest.get("source", {})
    if (manifest.get("schema_version") != "glorys_manifest_v1"
            or source.get("product_id") != "GLOBAL_MULTIYEAR_PHY_001_030"
            or source.get("dataset_id") != "cmems_mod_glo_phy_my_0.083deg_P1D-m"):
        raise ValueError(
            "Deep-ocean TPXO/pressure composition requires the daily GLORYS12 reanalysis. "
            "Native HYCOM ESPC-D-V02 contains tide and atmospheric-pressure forcing. "
            "Its daily detided archive also requires independent pressure, datum, and potential-temperature evidence."
        )


def source_clock(ds):
    t = ds["time"]
    dates = nc.num2date(t[:], t.units, calendar=getattr(t,"calendar","standard"),
                        only_use_cftime_datetimes=False)
    origin = np.array([np.datetime64(d.isoformat(),"s") for d in dates])
    if np.any(np.diff(origin) != np.timedelta64(1,"D")) or np.any(origin != origin.astype("datetime64[D]")):
        raise ValueError("Expected consecutive daily GLORYS files with midnight UTC calendar labels")
    return (origin + np.timedelta64(12,"h")).astype("int64")


def bracketing(times, seconds):
    t = np.asarray(times)
    if len(t)<2 or seconds < t[0] or seconds > t[-1] or np.any(np.diff(t)<=0):
        raise ValueError("Time not bracketed by ordered native parent samples")
    i = np.clip(np.searchsorted(t,seconds,side="right")-1,0,len(t)-2)
    return int(i), float((seconds-t[i])/(t[i+1]-t[i]))


class OceanParent:
    """A spatial stencil retains bounded connected ocean donors with common paired masks."""

    def __init__(self, ds):
        self.ds = ds
        self.clock = source_clock(ds)
        self.lon,self.lat,self.z = (finite(ds[n][:]) for n in ("longitude","latitude","depth"))
        if any(np.any(np.diff(v)<=0) for v in (self.lon,self.lat,self.z)) or self.z[0]<0:
            raise ValueError("Expected increasing rectilinear longitude, latitude and positive-down depth")
        contract={"thetao":"sea_water_potential_temperature","so":"sea_water_salinity",
                  "uo":"eastward_sea_water_velocity","vo":"northward_sea_water_velocity"}
        for key,std in contract.items():
            var=ds[key]
            accepted={std,"sea_water_practical_salinity"} if key=="so" else {std}
            if var.dimensions!=("time","depth","latitude","longitude") or var.standard_name not in accepted:
                raise ValueError(f"Unsupported parent field or frame: {key} {var.dimensions} {var.standard_name}")
            units={"thetao":{"degrees_C","degree_Celsius","degrees_Celsius"},"so":{"1e-3","PSU"},
                   "uo":{"m s-1","m/s","m s^-1"},"vo":{"m s-1","m/s","m s^-1"}}
            if var.units not in units[key]:
                raise ValueError(f"Unexpected {key} units: {var.units}")
        if ds["zos"].dimensions!=("time","latitude","longitude") or ds["zos"].units!="m":
            raise ValueError("Unsupported GLORYS dynamic-height field")
        if (ds["zos"].standard_name!="sea_surface_height_above_geoid" or ds["depth"].units!="m"
            or ds["depth"].positive.lower()!="down"):
            raise ValueError("Parent vertical and sea-level references must be confirmed")
        # Support must remain common for both velocity components and both tracers.
        wet=np.isfinite(finite(ds["thetao"][0]))
        self.wet=wet
        for key in ("so","uo","vo"):
            self.wet &= np.isfinite(finite(ds[key][0]))
        self.wet &= np.isfinite(finite(ds["zos"][0]))[None]
        self.wet=np.logical_and.accumulate(self.wet,axis=0)
        lo,la=np.meshgrid(self.lon,self.lat)
        self.sphere=xyz(lo.ravel(),la.ravel())
        self.trees=[]
        for plane in self.wet:
            cc,ncomp=label(plane)
            if ncomp:
                # The offshore parent is the largest four-connected Pacific pool at this depth.
                # Exclude isolated basins and disconnected parent pockets.
                main=1+np.argmax(np.bincount(cc.ravel())[1:])
                ids=np.flatnonzero(cc.ravel()==main)
                plane[:]=cc==main
                self.trees.append((ids,cKDTree(self.sphere[ids])))
            else:
                self.trees.append((None,None))

    def mapping(self, longitude, latitude, distance_km):
        t_lon,t_lat=map(np.asarray,(longitude,latitude))
        if not np.all((t_lon>=self.lon[0]) & (t_lon<=self.lon[-1]) &
                      (t_lat>=self.lat[0]) & (t_lat<=self.lat[-1])) or distance_km<=0:
            raise ValueError("Donor box must surround every target and distance bound must be positive")
        ix=np.clip(np.searchsorted(self.lon,t_lon)-1,0,len(self.lon)-2)
        iy=np.clip(np.searchsorted(self.lat,t_lat)-1,0,len(self.lat)-2)
        fx=(t_lon-self.lon[ix])/(self.lon[ix+1]-self.lon[ix])
        fy=(t_lat-self.lat[iy])/(self.lat[iy+1]-self.lat[iy])
        c=iy*len(self.lon)+ix
        corners=np.column_stack((c,c+1,c+len(self.lon),c+len(self.lon)+1))
        weight=np.column_stack(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
        pos=xyz(t_lon,t_lat)
        corner_dist=12742.0176*np.arcsin(np.minimum(1,np.linalg.norm(self.sphere[corners]-pos[:,None],axis=2)/2))
        shape=(len(self.z),len(t_lon),4)
        ids=np.zeros(shape,dtype="i4"); w=np.zeros(shape,dtype="f4")
        valid=np.zeros(shape[:2],dtype=bool); nearest=np.zeros(shape[:2],dtype=bool)
        farthest=np.zeros(shape[:2],dtype="f4")
        for k,(wet,tree) in enumerate(self.trees):
            if tree is None:
                continue
            eligible=self.wet[k].ravel()[corners] & (corner_dist<=distance_km)
            weights=weight*eligible
            sums=weights.sum(axis=1); regular=sums>0
            w[k,regular]=weights[regular]/sums[regular,None]
            ids[k]=corners
            farthest[k]=np.max(np.where(weights>0,corner_dist,0),axis=1)
            vacant=np.flatnonzero(~regular)
            if vacant.size:
                d,j=tree.query(pos[vacant])
                km=12742.0176*np.arcsin(np.minimum(1,d/2))
                possible=km<=distance_km
                vi=vacant[possible]
                ids[k,vi,0]=wet[j[possible]]; w[k,vi,0]=1
                nearest[k,vi]=True; farthest[k,vi]=km[possible]
            valid[k]=(w[k].sum(axis=1)>0)
        valid=np.logical_and.accumulate(valid,axis=0)
        if not valid[0].all():
            raise ValueError(f"{np.count_nonzero(~valid[0])} target points outside bounded surface wet support")
        last=valid.sum(axis=0)-1
        return dict(ids=ids,weights=w,last=last,nearest=nearest,distance=farthest)

    def profiles(self, values, mapping):
        src=finite(values).reshape(-1,len(self.lon)*len(self.lat))
        ids=mapping["ids"][:len(src)]
        weights=mapping["weights"][:len(src)]
        gathered=src[np.arange(len(src))[:,None,None],ids]
        used=np.arange(len(src))[:,None] <= mapping["last"]
        if np.any(~np.isfinite(gathered) & (weights>0) & used[:,:,None]):
            raise ValueError("Parent mask or value changed at an active wet donor")
        out=np.sum(np.where(weights>0,gathered,0)*weights,axis=2)
        return out[np.minimum(np.arange(len(src))[:,None],mapping["last"][None,:]),np.arange(len(mapping["last"]))]

    def layers(self, profile, mapping, depth, max_extension):
        if depth.ndim!=2 or np.any(~np.isfinite(depth)) or np.any(depth<0) or np.any(np.diff(depth,axis=0)<0):
            raise ValueError("Target layer depths must be finite, nonnegative and surface-first")
        extension=np.maximum(depth[-1]-self.z[mapping["last"]],0)
        if np.max(extension)>max_extension:
            raise ValueError(f"Target extends {np.max(extension):.1f} m below bounded donor; limit {max_extension:g} m")
        k=np.clip(np.searchsorted(self.z,depth)-1,0,len(self.z)-2)
        f=np.clip((depth-self.z[k])/(self.z[k+1]-self.z[k]),0,1)
        c=np.arange(depth.shape[1])
        return ((1-f)*profile[k,c]+f*profile[k+1,c]).astype("f4")
