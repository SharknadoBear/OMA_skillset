# Choosing a NOAA model source

At request planning, match the domain, dates, quantity and intended use. The forcing-data agent inventories the matching archive, retains product type, cycle, lead, UTC, units and source hashes, then returns the connector's extraction and health records to the lead. Keep observations for independent validation. Operational analyses and forecasts provide separate model comparisons. Prioritize the request's chosen product and report coverage gaps.

| System | Coverage | Data available to this workflow |
| --- | --- | --- |
| CBOFS | Chesapeake Bay | ROMS fields and stations, including water level, salinity and currents |
| CIOFS | Cook Inlet | ROMS wet-point series of elevation, currents, temperature or salinity |
| DBOFS | Delaware Bay | ROMS fields and station comparisons, including currents and salinity |
| NYOFS | New York Harbor and New Jersey | POM coarse or fine grid and stations, subject to archive coverage |
| SJROFS | St. Johns River | EFDC fields and stations with model-specific vertical and current conventions |
| SSCOFS | Salish Sea and Columbia River | Native FVCOM fields and stations; eligible estuarine initialization when the native reader contract passes |
| WCOFS | U.S. West Coast | ROMS temperature, salinity and elevation. This connector omits velocity |
| LSOFS, LMHOFS, LEOFS, LOOFS | Superior, Michigan–Huron, Erie, Ontario | Native FVCOM fields and station records; same-mesh freshwater initialization requires the native geometry, clock and field checks |
| WW3 | Historical global and regional wave grids | Archived wave statistics or spectra for sea-state context; the hydrodynamic modes do not implement wave coupling |

Use the same Python environment as the selected connector. From this meta-skill, for example:

```sh
python scripts/noaa_reference.py cbofs inventory --request chesapeake.json --run-dir refs/cbofs
python scripts/noaa_reference.py lsofs inventory --time 2025-07-01T00:00:00Z --product fields --output refs/lsofs.json
python scripts/noaa_reference.py ciofs --help
```

The dispatcher passes the native connector's arguments, output paths and exit status through. Use the selected connector's SKILL.md for its request format, storage estimate, retrieval, extraction and health checks. Follow its archive policy when hindcast fields and cycle forecasts overlap. Only enable additional products for the paper experiment if separately requested outside its frozen scoring protocol.

For comparison, extract matched times and wet locations, match vertical level and reference datum, rotate vector directions where necessary, and report the paired sample count and coverage. For forcing or initialization, use a named adapter accepting the donor grid, vertical coordinate, variables and clock. For example, the estuary initializer consumes native FVCOM fields, whereas the regional ocean boundary writer has its own GLORYS/HYCOM contracts. Preserve unsupported donor requests as unresolved and keep usable model-reference products available. Atmospheric model sources use the weather configuration's HRRR/CFS routes separately.
