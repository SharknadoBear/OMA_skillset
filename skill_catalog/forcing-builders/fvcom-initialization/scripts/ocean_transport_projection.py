"""Fit an FVCOM spherical all-wet startup to the child shoreline and nodal continuity."""
import argparse
import hashlib
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

from lake_initial import complete, native_times, sha


def percentiles(values):
    return dict(zip(("min", "p50", "p95", "p99", "max"), np.quantile(values, [0, .5, .95, .99, 1]).tolist()))


def flux_matrices(triangles, node_count, column, dx, dy):
    """TGE directed half-edges, EXTEL_EDGE signs, spherical FVCOM radius."""
    faces = np.arange(len(triangles))
    nodes, cells, east, north = [], [], [], []
    for side in range(3):
        a, b = triangles[:, (side+1)%3], triangles[:, (side+2)%3]
        for sign, ids in ((1, a), (-1, b)):
            nodes.append(ids)
            cells.append(faces)
            east.append(-sign*column*dy[side])
            north.append(sign*column*dx[side])
    index = np.concatenate(nodes), np.concatenate(cells)
    shape = node_count, len(faces)
    ex = sparse.coo_matrix((np.concatenate(east), index), shape=shape).tocsr()
    ey = sparse.coo_matrix((np.concatenate(north), index), shape=shape).tocsr()
    return ex, ey


def constrained_current(ex, ey, area, art1, u, v, tendency, open_nodes, locked, wall, normal):
    """Project both velocity components in the area-weighted squared-speed norm."""
    nx,ny = normal.T
    pxx,pyy,pxy = np.ones(len(area)),np.ones(len(area)),np.zeros(len(area))
    pxx[wall],pyy[wall],pxy[wall] = ny**2,nx**2,-nx*ny
    corners = np.bincount(wall,minlength=len(area))>1
    pxx[corners] = pyy[corners] = pxy[corners] = 0
    u0, v0 = pxx*u+pxy*v, pxy*u+pyy*v
    on_both = np.isin(wall,locked)
    eps = max(np.finfo(u.dtype).eps,np.finfo(v.dtype).eps)
    normal_speed = abs(u[wall]*nx+v[wall]*ny)
    if np.any(normal_speed[on_both] > 64*eps*np.hypot(u[wall],v[wall])[on_both]+1e-12):
        raise ValueError("Prescribed offshore velocity crosses an incident solid shore")
    if np.any(np.hypot(u[locked],v[locked])[corners[locked]]>1e-12):
        raise ValueError("A prescribed two-wall corner has nonzero velocity")
    u0[locked],v0[locked] = u[locked],v[locked]
    pxx[locked] = pyy[locked] = pxy[locked] = 0
    interior = np.ones(len(art1), dtype=bool)
    interior[open_nodes] = False
    ax,ay = ex[interior],ey[interior]
    dx,dy,cross = (sparse.diags(p/area) for p in (pxx,pyy,pxy))
    gx = dx@ax.T+cross@ay.T
    gy = cross@ax.T+dy@ay.T
    matrix = (ax@gx+ay@gy).tocsr()
    movable = matrix.diagonal()>0
    if not movable.any():
        raise ValueError("No adjustable interior water columns")
    domain_area = art1[interior]
    rhs = (tendency*art1)[interior]-ax@u0-ay@v0
    reduced = matrix[movable][:,movable]
    reduced.eliminate_zeros()
    count,region = connected_components(reduced, directed=False)
    free = movable.copy()
    offsets = np.zeros_like(rhs)
    compatibility = []
    all_ids = np.flatnonzero(movable)
    for component in range(count):
        ids = all_ids[region==component]
        part = matrix[ids][:,ids]
        row_sum = np.asarray(part.sum(axis=1)).ravel()
        scale_bound = np.asarray(abs(part).sum(axis=1)).max()
        fixed_net_flux = abs(row_sum).max()<=128*np.finfo(float).eps*scale_bound
        offset = -rhs[ids].sum()/domain_area[ids].sum() if fixed_net_flux else 0.
        offsets[ids] = offset
        rhs[ids] += offset*domain_area[ids]
        if fixed_net_flux:
            free[ids[domain_area[ids].argmax()]] = False
        compatibility.append(dict(nodes=len(ids), area_m2=float(domain_area[ids].sum()),
                                  fixed_net_flux=bool(fixed_net_flux), uniform_storage_rate_offset_m_s=float(offset)))
    # A component with fixed net flux has one arbitrary multiplier constant.
    multiplier = np.zeros_like(rhs)
    if free.any():
        sub = matrix[free][:,free]
        scale = sparse.diags(1/np.sqrt(sub.diagonal()))
        multiplier[free] = scale@spsolve((scale@sub@scale).tocsc(), scale@rhs[free])
    new_u,new_v = (u0+gx@multiplier).astype(u.dtype), (v0+gy@multiplier).astype(v.dtype)
    def measure(e,n):
        mismatch = ((ex@e+ey@n)/art1-tendency)[interior]
        return dict(normal_solid_m_s=percentiles(abs(e[wall]*nx+n[wall]*ny)) if len(wall) else {},
                    raw_storage_error_m_s=percentiles(abs(mismatch)),
                    compatible_storage_error_m_s=percentiles(abs(mismatch[movable]-offsets[movable])),
                    max_speed_m_s=float(np.hypot(e,n).max()))
    if (not np.isfinite(new_u).all() or not np.isfinite(new_v).all()
            or not np.array_equal(new_u[locked],u[locked]) or not np.array_equal(new_v[locked],v[locked])):
        raise ValueError("Nonfinite result or a modified fixed offshore velocity")
    momentum_eps = max(np.finfo(new_u.dtype).eps,np.finfo(new_v.dtype).eps)
    final_rate = (ax@new_u+ay@new_v)/domain_area
    tolerance = 64*momentum_eps*(abs(ax)@abs(new_u)+abs(ay)@abs(new_v))/domain_area+1e-9
    if not np.all(abs(final_rate[movable]-tendency[interior][movable]-offsets[movable])<=tolerance[movable]):
        raise ValueError("Encoded currents fail the reachable nodal storage constraints")
    if not np.all(abs(new_u[wall]*nx+new_v[wall]*ny)<=64*momentum_eps*np.hypot(new_u[wall],new_v[wall])+1e-12):
        raise ValueError("Encoded currents fail the solid-shore normal constraint")
    evidence = dict(raw=measure(u,v), projected=measure(new_u,new_v), compatibility=compatibility,
                    immutable_interior_nodes=(np.flatnonzero(interior)[~movable]+1).tolist(),
                    immutable_area_m2=float(domain_area[~movable].sum()),
                    immutable_storage_residual_m3_s=float((final_rate[~movable]-tendency[interior][~movable])@domain_area[~movable]),
                    speed_correction_m_s=percentiles(np.hypot(new_u-u,new_v-v)))
    return new_u,new_v,evidence


def verify_mesh(source, receipt):
    required = ("lon", "lat", "lonc", "latc", "h", "h_center", "nv", "obc_nodes")
    for name in required:
        entry = receipt["native_variable_identity"][name]
        actual = source[name]
        values = np.asarray(complete(actual), dtype=entry["dtype"], order="C")
        if (list(actual.dimensions)!=entry["dimensions"] or list(actual.shape)!=entry["shape"]
                or hashlib.sha256(values.tobytes(order="C")).hexdigest()!=entry["sha256"]):
            raise ValueError("Different native grid at "+name)


def run(args):
    geometry_receipt = json.loads(args.geometry_receipt.read_bytes())
    target_receipt = json.loads(args.tendency_receipt.read_bytes())
    start_sha, geom_sha, target_sha = map(sha, (args.startup,args.geometry,args.tendency))
    if (geometry_receipt["status"]!="verified" or geom_sha!=geometry_receipt["geometry_sha256"]
            or target_receipt["status"]!="verified" or target_sha!=target_receipt["npz_sha256"]
            or target_receipt["inputs"]["startup"]!=start_sha):
        raise ValueError("Input files differ from their geometry or tendency receipts")
    args.output.mkdir(exist_ok=True, parents=True)
    output, binding = args.output/"momentum.npz", args.output/"projection.json"
    if output.exists() or binding.exists():
        raise FileExistsError("Choose a new output directory for this projection")
    with nc.Dataset(args.startup) as src, np.load(args.geometry) as g, np.load(args.tendency) as forcing:
        verify_mesh(src,geometry_receipt)
        if any(not np.all(complete(src[k],0)==1) for k in ("wet_nodes","wet_cells")):
            raise ValueError("The projection requires an initially all-wet FVCOM mesh")
        times = native_times(src)
        seconds = forcing["epoch_utc_s"]
        if len(times)!=1 or seconds.shape!=(3,) or seconds[1]!=times[0].timestamp() or np.any(np.diff(seconds)<=0):
            raise ValueError("Require the startup time bracketed by the parent clock")
        eta = complete(src["zeta"],0).astype("f8")
        tri = complete(src["nv"]).T.astype(int)-1
        open_nodes = complete(src["obc_nodes"]).astype(int)-1
        u,v = (complete(src[k],0) for k in ("ua","va"))
        nodes = np.arange(1,len(eta)+1)
        elements = np.arange(1,len(tri)+1)
        if (not np.array_equal(nodes,forcing["node_id"]) or not np.array_equal(nodes,g["node_id"])
                or not np.array_equal(elements,g["element"]) or not np.array_equal(tri+1,g["nv"])
                or not np.array_equal(forcing["zeta_knots_m"][1],eta)):
            raise ValueError("Node order, triangle indexing or initial SSH differs")
        target = forcing["total_right_m_s"]
        knots = forcing["zeta_knots_m"].astype(float)
        interval = seconds[2]-seconds[1]
        rounding = 4*np.finfo("f4").eps*np.maximum(1,np.max(abs(knots),axis=0))/interval
        if target.shape!=eta.shape or not np.all(abs(target-(knots[2]-eta)/interval)<=rounding):
            raise ValueError("Nodal tendency differs from the first prescribed forward interval")
        area,art1 = (g[k].astype(float) for k in ("triangle_area_m2","node_area_m2"))
        dx,dy = (g[k].astype(float) for k in ("half_edge_dx_m","half_edge_dy_m"))
        locked = g["fixed_ribbon_faces"].astype(int)-1
        wall = g["solid_edge_faces"].astype(int)-1
        normal = g["solid_edge_outward_EN"].astype(float)
        column = complete(src["h_center"]).astype(float)+eta[tri].mean(axis=1)
        if (np.any(column<=0) or area.shape!=u.shape or art1.shape!=eta.shape
                or not np.all(np.isfinite(area)&(area>0)) or not np.all(np.isfinite(art1)&(art1>0))
                or dx.shape!=(3,len(area)) or dy.shape!=dx.shape or not np.isfinite([dx,dy]).all()
                or np.any(locked<0) or np.any(locked>=len(area)) or np.any(wall<0) or np.any(wall>=len(area))
                or len(np.unique(locked))!=len(locked)
                or normal.shape!=(len(wall),2) or not np.allclose(np.linalg.norm(normal,axis=1),1,atol=1e-9,rtol=0)):
            raise ValueError("Invalid volumes, solid walls or offshore velocity constraints")
        ex,ey = flux_matrices(tri,len(eta),column,dx,dy)
        new_u,new_v,result = constrained_current(ex,ey,area,art1,u,v,target,open_nodes,locked,wall,normal)
    with output.open("xb") as stream:
        np.savez_compressed(stream,ua=new_u,va=new_v,element=elements.astype("i4"))
    result.update(schema="fvcom_initial_transport_projection_v1",status="computed",norm="velocity",
                  nopen_faces=len(locked),start_sha256=start_sha,geometry_sha256=geom_sha,
                  target_sha256=target_sha,momentum_successor_arrays_sha256=sha(output),
                  reduction="Minimize area-weighted squared depth-mean current change, preserving prescribed offshore currents.")
    binding.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("startup","geometry","geometry-receipt","tendency","tendency-receipt","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(run(parser.parse_args()),indent=2,allow_nan=False))
