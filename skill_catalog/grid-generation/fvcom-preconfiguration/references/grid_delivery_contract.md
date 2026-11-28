# Grid delivery input contract

`fvcom_grid_delivery_contract_v1` is the complete, immutable handoff from grid
generation to FVCOM preconfiguration. Relative paths resolve from the contract
file. Hash ordered node arrays as compact JSON, such as `[1,2,3]`, with
SHA-256.

```json
{
  "schema_version": "fvcom_grid_delivery_contract_v1",
  "mesh": {
    "path": "fvcom_grid.2dm",
    "sha256": "...",
    "node_count": 56856,
    "triangle_count": 104010,
    "coordinate_crs": "EPSG:4326",
    "horizontal_crs": "EPSG:32615",
    "horizontal_units": "m"
  },
  "open_boundaries": [
    {
      "obc_id": "obc_001",
      "nodestring_id": 1,
      "node_ids": [1, 2, 3],
      "node_order_sha256": "...",
      "obc_type": "prescribed"
    }
  ],
  "excluded_nodestring_ids": [],
  "sigma": {"levels": 10, "type": "UNIFORM"}
}
```

`mesh.coordinate_crs` describes the source 2DM. `mesh.horizontal_crs` and
`mesh.horizontal_units` describe the projected metric geometry used for
edge lengths and sponge distances. The default runtime convention,
`"runtime_coordinates": "projected_meters"`, writes those projected coordinates.
Use `"runtime_coordinates": "spherical_degrees"` with EPSG:4326 source nodes
and a spherical FVCOM executable. GRD, DEP and COR then carry longitude and
latitude in degrees. The manifest records both frames. The sponge radius
retains metre units. Set the native namelist's GRID_FILE_UNITS to degrees.

Every node list must exactly equal its SMS nodestring, including orientation
and order. Different OBCs may not share nodes. A closed ocean perimeter uses
`"cyclic": true` and lists every boundary node once. For a GENERALIZED
vertical grid, `sigma` accepts `levels` (interfaces), `type`, `du`, `dl`,
`min_constant_depth`, `ku`, `kl`, `zku`, and `zkl`. Thicknesses and
transition depth use metres. The middle layers must have positive thickness.
The pinned FVCOM text scanner identifies a real RHS by a literal decimal
point, including in exponent notation. The writer preserves that marker for
every scalar and thickness vector. Each cap can have zero layers or 2–150
layers. The native vector reader rejects a single entry. A physical header
record must fit its 400-character input buffer.

An attempt override uses `fvcom_sponge_profile_v1`:

```json
{
  "schema_version": "fvcom_sponge_profile_v1",
  "attempt_id": "attempt_0002",
  "open_boundaries": {
    "obc_001": {"radius_multiplier": 2.0, "coefficient_multiplier": 0.5}
  }
}
```

Each rule may set `radius_m` or `radius_multiplier`, and `coefficient` or
`coefficient_multiplier`. Omitted OBCs retain their baseline. Unknown OBC IDs,
nonpositive controls, stale hashes, and attempt-ID mismatches fail closed.
