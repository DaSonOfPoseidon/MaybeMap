# MaybeMap

Builds **one interactive HTML map** of the service territory. Zones, city limits, every
serviced town, and dispatch drive times are layers on the same map, and each one
switches on and off independently, so you can stack whatever you need at the time.

```bash
uv sync --python 3.14
uv run python buildMap.py        # -> output/maybe_map.html
```

The output is a single self-contained file. Open it in a browser, or send it to someone.
It needs internet access only for Leaflet, the basemap tiles and the route line of a picked
destination. Drive times are baked in.

## Folders

```
buildMap.py              # entrypoint
maybemap/                # the build
  config.py              # every path and setting
  sources/               # readers: KMZ zones, city export, dispatch roster
  geocoding.py           # Geoapify + OSM boundary lookups (cached)
  routing.py             # OSRM server, drive-time matrix and tech-to-town table (cached)
  payload.py             # everything the page draws, as one JSON document
  page.py                # inlines payload + web/ into the single HTML file
  web/                   # the page: template.html, app.css, app.js (Leaflet 1.9.4)
tests/
data/     (not tracked)  # inputs you maintain
cache/    (not tracked)  # lookups the build can always redo
output/   (not tracked)  # maybe_map.html
```

`data/`, `cache/` and `output/` are gitignored. The data is business data, and the other
two are rebuilt by the build. Deleting `cache/` is safe; the next build just takes longer.

## Inputs (`data/`)

| File | What it is |
|---|---|
| `serviced_cities.csv` | The MBS cities query: `City, State, County, Region, Latitude, Longitude, Customers, Residential Customers, Business Customers, Service Mix, Active Addresses, Tasks 6 Mo`. One row per town. An `.xlsx` works too; point `CITY_DATA_PATH` at it. |
| `MO_Zones.kmz` | The zone polygons, exported from ArcGIS. Colors come from the KML styles. |
| `tech_info.csv` | The MBS techs query: `Tech, Town, State, Active, Tech ID, Primary Region, Departments`. Town may be blank (see below), but a Town needs its State: a Town with no State stops the build and names the row. Rows with `Active` = N are skipped. A plain `Tech, Town, State` roster also works. |
| `dispatch_staging.csv` | `Type, Town, State`: one row per staging site. Each Type becomes its own switch. A Town needs its State: a Town with no State stops the build and names the row. |
| `region_hubs.csv` | Optional. `Region, Hub, State`: the town a region's hub should be, overriding the customer-count rule (see below). A Hub needs its State. |

Column names are matched case-insensitively, and CSVs may be plain UTF-8 or Excel's
"CSV UTF-8". The roster CSVs are optional; without them the dispatch layer routes town to
town with no techs, and there is no staging section.

A town with `Latitude`/`Longitude` in the export is placed exactly there. A town without
them, or with impossible or 0 values, is geocoded instead. Geocoding a town the cache has not
seen needs a [Geoapify](https://www.geoapify.com/) key in `.env` (see `.env.example`).
Nothing else needs a key.

## Layers

Every section of the sidebar is a layer with its own switch. The **Territory**,
**Coverage** and **Dispatch** buttons in the header are shortcuts that flip those
switches. They are not separate views.

- **Zones**: the KMZ zones in their own colors. Each zone has its own switch, and there
  are switches for labels and fill strength.
- **City outlines**: real OSM city limits for every town that has a region. They are
  shaded in their zone's color while Zones is on, and in their region's color otherwise.
- **City dots**: a dot for every serviced town, in its region's color, sized by customer
  count (dots come in the same customer-count groups as the Customers filter, 10,000+ being the
  largest). Towns with no region are gray, and their switch (Unassigned, under Regions)
  starts off, so the gray dots stay hidden until it is turned on.
- **Filters**: customer count, service type and region. These apply to both dots
  and outlines.
- **Dispatch**: pins for every town that has a region, plus every tech's home town. Tech
  towns inside the service area stay the normal teal; only a town that is not in the city
  export, where a tech lives, is orange, and it shows no tech names on the map (its card
  still lists them). Route lines can show each town's closest towns, its nearest tech, or
  the selected town's three closest, all labeled with road miles and drive time.
- **Staging sites**: badges on the staging towns, one switch per type.
- **Basemap**: Gray, Satellite or Streets, with optional place names. Gray turns dark with the page theme.

In the town search, each result shows its state; Enter opens the first result and Escape clears the box.
Click any dot, outline or pin to open its card. The card shows customer detail, region and
zone, the **3 closest techs** (every town gets them, timed from each tech's home town), the
3 closest dispatch towns by drive time, Google Maps links, and **notes**. For a dispatch town, a
**Drive time from** search sits right under the town search, above the card, for the drive time to
any other dispatch town. The map also draws the road route to the town picked there (see
[Route line](#route-line)). Notes are saved in that browser only; use **Export CSV** to back them
up or share them, and **Import** to load them elsewhere. Imports also accept the old
dispatch map's `Market, Notes` export.

Layer settings are remembered per browser, so the map reopens the way it was left.
Clicking the logo (a home icon when no logo is set) resets the map: every switch, filter and
option goes back to its default, the open town and searches close, and the view returns to the
zones. Notes, folded sections and the theme are kept.

The legend sits at the foot of the sidebar, with the map's build date under it. The page follows the
system's light or dark setting. The small button beside the build date switches between light and dark, and
the browser remembers it; switching back to the system's own theme goes back to following the system.

Each section of the sidebar (except the town search and the selected-town cards) has a chevron
beside its header that folds it down to the header, so the panel can be kept short. Folding
never changes a layer's switch, and the browser remembers which sections are folded.

## Branding

The repo ships a neutral look. A company's title, colors, logo and fonts are set in `.env`
(see `.env.example`), and the logo and font files go in the gitignored `data/` folder, so
nothing company-specific is committed. Every variable is optional.

| Variable | What it sets |
|---|---|
| `MAP_TITLE` | The header title and browser tab |
| `BRAND_COLOR_DARK` | Header and headings |
| `BRAND_COLOR_PRIMARY` | Switches, active buttons and links |
| `BRAND_COLOR_SECONDARY` | The header gradient's far end (defaults to the primary) |
| `BRAND_COLOR_ACCENT` | The header's bottom rule and the active preset |
| `BRAND_LOGO` | A `.png`, `.svg` or `.webp` logo for the dark header |
| `BRAND_FONT_HEADING`, `BRAND_FONT_BODY` | `.woff2` fonts (variable fonts cover every weight) |

Colors must be hex (`#20245C`). Paths are relative to the project root. The logo and fonts
are inlined into the page, so branding adds nothing for it to load. A bad color
or a missing file stops the build before any lookups run, and names the variable.

## Which towns are in the dispatch set

A town is in the dispatch set if it has a Region in the export, or if it is a tech's
home town. Tech towns are always added, so a technician is never unroutable. The build
prints which tech towns had no region. To add any other town to dispatch, give it a
region in the export.

A tech with no Town is placed at the **hub of their Primary Region**: the region's town
with the most customers (the export's `Customers` count). Their card says so, since drive
times from there are an estimate of where they start. A town with no count is skipped. A
tie goes to the town whose name is a whole word of the region's name ("Ash" is not in
"Nashville-Lebanon"), then to the name first in order. The build prints each hub it picked
this way, so you can confirm it. To pick a different town, add a row to
`data/region_hubs.csv` (`Region,Hub,State`); a row always wins over the counts. A row whose
Region is not a region in the export (matched exactly, as the export spells it) stops the
build and names it, so a typo can't go unnoticed. If a Primary Region lists several regions
separated by commas, the tech is placed at the **first** one's hub, and the build prints the
tech and the region it chose. A region where no town has a count and no row names a hub
stops the build, naming the region and the file to edit, but only when a tech with no Town
needs that region. A tech with
neither a Town nor a known region can't be placed. The build names them, and so does the
dispatch section of the page.

The **Departments** buttons in the dispatch section choose which techs count. They decide
which orange pins show (a town outside the service area, where a counted tech lives) and
which tech names appear on labels. In-service teal pins keep their look. "Nearest tech"
route lines and each card's "3 closest techs" only consider counted techs, so with only TC
on, they are the closest TC techs. A tech with no department in the export always counts.
The roster has no street address, so a tech starts from their home town (or their region's
hub).

## Drive times

Drive times come from OSRM's `table` service, using the fastest route between town
centers with no live traffic. They are fetched **at build time** and cached per pair in
`cache/osrm_matrix.json`. A rebuild with the same towns makes no requests. A new town
only needs its own row and column fetched, sent in blocks of up to 50 places
(`OSRM_CHUNK`), so with around 90 towns that comes to about three requests. The cards' "3
closest techs" need one more table: from each tech's home town to every town outside the
dispatch set (dispatch towns already have theirs in the matrix). It is fetched and cached
the same way, so the first build after upgrading makes a one-time batch of requests, and a
new tech town only needs its own row. If OSRM cannot answer, the build stops
rather than write a map with missing drive times.

The dispatch mode's lines (closest town, nearest tech, the selected town's closest) are
straight connectors. They are not road shapes.

## Route line

With a town open and a destination picked under **Drive time from**, the map draws the road
route between them as a magenta line, and the legend names it "Driving route". It shows
whichever layers are on, and picking a destination zooms to it.

This is the one thing the page asks for while it is viewed, apart from Leaflet and the
tiles. The viewer's browser sends the OSRM server the coordinates of those two town
centers (the open town's and the destination's), and nothing about customers, techs or
notes. Like any web request, it also shows the server the viewer's IP address. A loaded
route is kept until the page is closed. If the server does not answer within 15 seconds,
or answers with an error, the sidebar says the route line could not be loaded and offers
**Retry**; the miles and minutes stay, since they were baked in by the build.

## Using another OSRM server

Both the build's drive times and the page's route line use the public OSRM demo server,
`https://router.project-osrm.org`. To use another, set `OSRM_URL` in `.env` (a path
prefix is kept, such as `https://maps.example.com/osrm`) and rebuild.

- The page asks the server from each viewer's browser, so it has to be reachable from
  there, not just from the build machine, and it has to allow cross-origin requests (stock
  OSRM does).
- The address is readable in the page, so it can hold no user name, password, query or
  fragment. A value that is not an `http` or `https` URL with a host stops the build before
  any lookups run.
- Drive times already in `cache/osrm_matrix.json` are kept after a switch. Delete that file
  to fetch them again from the new server.

## City boundaries

Outlines come from Nominatim (with the county, to separate cities from same-named
counties), with an Overpass fallback. They are cached in `cache/osm_boundaries.json`.
Missing a few boundaries is normal, and those towns just keep their dot. If Overpass (the
fallback) is unreachable, the affected towns are drawn as dots for that build only. The
build names them in a warning and asks again next time, and each request waits at most
`OSM_REQUEST_TIMEOUT_S` (30 s). A long unbroken
run of misses stops the build, because it means the lookup is broken
(`OSM_MAX_CONSECUTIVE_FALLBACKS`).

## Quality checks

```bash
uv run ruff check . && uv run black --check . && uv run pytest
```

The tests stub every network call. Business data never enters the tests: the KMZ tests use a generated KMZ in the same ArcGIS format.
