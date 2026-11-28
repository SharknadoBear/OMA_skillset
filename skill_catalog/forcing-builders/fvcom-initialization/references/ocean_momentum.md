# Native geometry and momentum startup

The optional continuity workflow uses the startup's geographic grid, the solver's native nodal `art1` in square metres, a registered type-3 index ribbon, and the target free-surface tendency on its native UTC knots. It applies to one-record, all-wet spherical regional starts. Supply a current native history from the same grid. Its `lon`, `lat`, `h`, and original one-based face connectivity must match the restart exactly. Independently serialized face centres and centre depths may differ by one floating-point unit in their stored precision.

```sh
python scripts/ocean_projection_geometry.py --startup raw_start.nc --startup-sha256 START_SHA --history native_history.nc --ribbon ribbon.nc --ribbon-sha256 RIBBON_SHA --open-edges ocean_edges.csv --output-dir fixed_geometry
```

The CSV columns `node_a,node_b` give one physical open exterior edge per row, using one-based native IDs. Supply it when an open arc meets a land boundary and for disjoint mixed arcs. All OBC nodes must occur on a listed exterior edge. When each open boundary forms an entire closed exterior component, the builder can infer its open edge set from the native OBC nodes. It validates the ribbon's local face topology against its global child IDs. The native startup provides the spherical metric geometry even when an index ribbon uses preliminary arithmetic face centres.

`native_projection_geometry.npz` contains `solid_edge_nodes`, `solid_edge_faces`, `solid_edge_length_m`, `solid_edge_outward_EN`, `fixed_ribbon_faces`, `double_wall_faces`, `ordered_obc`, `node_area_m2`, `triangle_area_m2`, `half_edge_dx_m`, `half_edge_dy_m`, `h_center`, `nv`, `node_id` and `element`. Node and face IDs are one-based. Static half edges use the pinned spherical solver's radius and center-to-great-circle-midpoint convention. For date-specific continuity, use each face's `h_center + mean(zeta[vertices])`. The geometry receipt includes canonical hashes of the native variables and every input file.

The projection produces a packet with adjusted `ua`, `va` in m/s and ordered one-based `element` in an NPZ. The associated JSON decision binds `norm="velocity"`, `start_sha256`, `target_sha256`, `nopen_faces` and `momentum_successor_arrays_sha256`. The target NPZ supplies `node_id`, three bracketing UTC `epoch_utc_s` knots and `zeta_knots_m` ordered by knot and native node. The center knot must equal the starting UTC and water-level field.

```sh
python scripts/ocean_transport_tendency.py --startup raw_start.nc --sources full_child_parent_elevation.nc --cadence-seconds 360 --output source_tendency
python scripts/ocean_transport_projection.py --startup raw_start.nc --geometry fixed_geometry/native_projection_geometry.npz --geometry-receipt fixed_geometry/geometry.json --tendency source_tendency/initial_ssh_tendency.npz --tendency-receipt source_tendency/initial_ssh_tendency.json --output projected
python scripts/ocean_momentum_start.py --startup raw_start.nc --projection projected/projection.json --arrays projected/momentum.npz --target source_tendency/initial_ssh_tendency.npz --ribbon ribbon.nc --output adjusted_start.nc --receipt adjusted_start.json
python scripts/selftest_ocean_momentum_start.py
python scripts/selftest_ocean_transport_projection.py
```

Map the prescribed tide, dynamic topography and inverse-barometer elevation onto the full native child at startup and its two neighboring knots. Supply those elevations, in metres, to the tendency reader. The projection minimizes the area-weighted squared change in depth-mean current, preserves prescribed offshore faces and enforces tangency on each solid edge. Its receipt identifies immobile corner nodes and the uniform storage correction for each connected water region where fixed offshore flux constrains the domain integral. Review those residuals alongside the independent parent water budget.

The encoder applies each adjusted depth-mean velocity increment through every sigma layer and checks split-mode closure using the stored sigma thicknesses. It verifies all unit-weight faces, final vertical shear, variable metadata, every other data field, and the resulting file checksum. Inspect the correction magnitude, shoreline compatibility, resolved velocity gradients and area- and volume-weighted measures before a paired native run. Eligibility for a longer experiment depends on the observed model response.
