# Deep ocean parent contract

Use the same frozen spherical child mesh, native geometry, time clock, datum and component identities for initialization and nesting. Daily published GLORYS12 requires a successful glorys-fetcher manifest and independent health check for zos, thetao, so, uo and vo. The spatial subset surrounds the entire child mesh. Parent daily means use the middle of their original UTC calendar day. Acquire at least one bounding daily sample on either side of every model clock.

```text
python scripts/ocean_ribbon.py --grid child.nc --native-template native_start.nc --internal-step 3 --relaxation-seconds 1200 3600 --output ribbon.nc
python scripts/ocean_profiles.py --grid ribbon.nc --source checked_glorys --start 2025-09-01T00:00:00Z --end 2025-09-02T00:00:00Z --max-donor-km 40 --output profiles.nc
python scripts/build_ocean_parent.py --grid ribbon.nc --profiles profiles.nc --tides sampled_tpxo.nc --pressure meteorological_pressure.nc --max-vertical-extension 1000 --output nesting.nc
python scripts/check_ocean_transport.py --ribbon ribbon.nc --nest nesting.nc --output open_transport.csv
python scripts/selftest_ocean_parent.py
```

The grid has native spherical lon/lat, bathymetry h, one-based nv(three,nele), surface-first siglev/siglay at nodes, and ordered obc_nodes. Build the type-3 ribbon from graph layers of physical OBC nodes and include each complete child triangle. Each location carries the original node or face ID. Native x/y, face centres, depths, physical sigma and native indexing must match the child. A preliminary ribbon permits source acquisition before a native geometry template exists; provide the corresponding --native-template to the final composer.

Each dimensionless relaxation factor is applied per native operator call. The outermost nodes and cells touching them use unit weight. For the supplied internal-step duration and each specified inner time constant, the weight equals 1 − exp(−dt/τ); the final edge tapers to zero. FVCOM applies the same weights more frequently to external-mode fields. Check the actual split time step, damping, volume and reflection. Match time-clamped elevation separately if the case enables an independent type-1 elevation reader. The optional --type1-output product reuses the exact nested values at the ordered physical OBC.

The donor file preserves linear cell indices, weights, branch, largest connected four-neighbour ocean pool at each level, and last supported depth. Horizontal weights are paired across T/S and U/V. They sum to one over retained wet donors and use only the declared spherical distance bound. Review coastal interpolation and the local source resolution. Vertical interpolation is monotone in depth below the local moving free surface on the native sigma grid. Below the deepest supported donor centre retain its endpoint, bounded by the explicit metre cap. Review the actual number of extrapolated layer locations and largest extension. Published practical salinity and potential temperature are transferred directly.

Compose each ocean height from the geoid-referenced dynamic topography, zero-mean harmonic tide and a single inverse-barometer head at absolute MSLP. The supported convention applies a common zero datum offset, 101325 Pa reference, 1025 kg/m³ and spherical FVCOM latitude-dependent gravity. Use this only for a parent without explicit astronomical tides or IB and a native reader applying physical water levels. Retain the mean dynamic-height gradient. Map structured absolute pressure bilinearly or supply nodal pressures with identical geography. Report observation datum offsets separately.

The Copernicus catalogue identifies geoid-referenced sea level, potential temperature, salinity and earth-relative currents for the selected reanalysis. Section 2 of the published monthly sea-level evaluation explicitly identifies both tides and the inverse-barometer response as absent in GLORYS12v1. [Copernicus product definition](https://data.marine.copernicus.eu/product/GLOBAL_MULTIYEAR_PHY_001_030/description) · [Sea-level component conventions](https://doi.org/10.3390/jmse13122379)

The sampled TPXO file supplies elevation(time,node), velocity_u(time,nele), velocity_v(time,nele), Unix-second UTC and its grid_sha256. Add the depth-mean tidal currents to all GLORYS layers once. Native ua/va integrate using the child face sigma thickness (DZ1). The transport checker recovers the actual open exterior edges, orients each outward using its wet neighbouring cell and compares signed transport integrated from ua/va and individual layers. It writes gross export/import and net export in m³/s. The selection of pressure convention, ocean circulation, corrective transport and tolerance belongs to the case.

### HYCOM ESPC-D-V02 compatibility

The 2025 split native archives carry practical salinity (`s3z/salinity`), temperature labelled `sea_water_temperature` (`t3z/water_temp`), earth-east and earth-north currents (`u3z/water_u`, `v3z/water_v`, m/s) every three hours and `ssh/surf_el` (m) hourly. The positive-down published depth grid spans 0–5000 m. The operational system includes eight astronomical constituents and atmospheric pressure; reusing its native height and currents unchanged would count forcing twice. The provider labels its separate `daily_netcdf` archive detided. That designation alone does not establish removal of atmospheric-pressure effects, a shared height datum or the potential-temperature convention. The coupled deep-ocean builder explicitly rejects either raw product. The separate estuarine scalar salinity adapter may use a verified `s3z` subset.

A future normalized deep-ocean adapter needs a hashed, common-clock manifest covering all split fields and both guards; donor-specific tide removal in SSH and E/N currents; a documented datum and pressure adjustment; and potential temperature labelled by the producer or calculated from verified in-situ temperature, practical salinity and physical pressure. Its verification should preserve terminal depth support, vertical shear, component signs and the UTC basis of instantaneous samples or daily means. [HYCOM product description, variables, forcing and daily archive](https://www.hycom.org/dataserver/espc-d-v02/global-analysis)

## Native UTC file time

The nesting writer emits `Times(time,DateStrLen=26)` as NC_CHAR with `time_zone="UTC"`. The native reader also recognizes its int32 MJD day and UTC millisecond pairs. The secondary variables require the native units, format and time-zone attributes. The writer checks every stored character, integer and floating-point timestamp for agreement.

```sh
python scripts/ocean_clock.py --source native_nesting.nc
```

An existing NetCDF4/HDF5 nesting file with valid numeric time can acquire the clock attributes of an accepted native restart through `--template`, `--output`, `--source-sha`, `--template-sha` and `--receipt`. This operation preserves the source, checks all stored data before publishing the successor and requires h5py for direct HDF5 chunk comparison.
