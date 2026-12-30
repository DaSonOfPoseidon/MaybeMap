# Shared configuration for the map build.

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Inputs you maintain, lookups the build can always redo, and the finished map
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Data sources
# Either a .csv or a .xlsx; the loader dispatches on the suffix
CITY_DATA_PATH = DATA_DIR / "serviced_cities.csv"
KMZ_PATH = DATA_DIR / "MO_Zones.kmz"
# The MBS techs query: Tech, Town, State, Active, Tech ID, Primary Region,
# Departments. A tech with no Town is placed at their region's hub town: the member
# town with the most customers, unless REGION_HUBS_PATH names another.
DISPATCH_TECHS_PATH = DATA_DIR / "tech_info.csv"
# Type,Town,State -- one row per staging site, e.g. Generator,Warrensburg,MO
DISPATCH_STAGING_PATH = DATA_DIR / "dispatch_staging.csv"
# Optional. Region,Hub,State -- the hub town for a region, winning over the customer count
REGION_HUBS_PATH = DATA_DIR / "region_hubs.csv"

OUTPUT_PATH = OUTPUT_DIR / "maybe_map.html"

# Towns the export lists with no region. They still get a dot so the whole service
# footprint shows, but no boundary lookup and no place in the dispatch set.
UNASSIGNED_GROUP_LABEL = "Unassigned"
UNASSIGNED_GROUP_COLOR = "#9e9e9e"

# One color per region, assigned in region order. Twenty well-separated hues --
# tab20's light/dark pairs were too easy to confuse once regions sat side by side.
REGION_PALETTE = [
    "#1f77b4",
    "#e6550d",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#393b79",
    "#f5a623",
    "#00897b",
    "#ad1457",
    "#6d4c41",
    "#3f51b5",
    "#7cb342",
    "#c2185b",
    "#0097a7",
    "#ff7043",
    "#5e35b1",
]

# Customer-count groups as (label, low, high, dot radius in px): high is inclusive and the
# last is open-ended. One list sets both the sidebar's customer filter and the size of each
# town's dot, so the two cannot drift apart. They are contiguous and ascend in low and radius,
# and the steps grow faster at the top because readers underestimate large circles.
# They start at 0 so a town the export lists with no customers is still filterable;
# only a town with no count at all escapes the filter.
CUSTOMER_BUCKETS = [
    ("0-5", 0, 5, 3),
    ("6-24", 6, 24, 4),
    ("25-99", 25, 99, 5),
    ("100-499", 100, 499, 6),
    ("500-999", 500, 999, 7),
    ("1k-5k", 1000, 4999, 8.5),
    ("5k-10k", 5000, 9999, 10),
    ("10k+", 10000, None, 12),
]
# Service Mix values the filter knows; anything else is left out of that filter
SERVICE_TYPES = {
    "Business Only": "business",
    "Residential Only": "residential",
    "Mixed": "mixed",
}

# Override any zone color read from the KML PolyStyle, keyed by zone label
ZONE_COLOR_OVERRIDES: dict[str, str] = {}

# City outlines are simplified to this tolerance before they are embedded. Well
# under a pixel at statewide zoom, and it keeps the page a few hundred kB.
OUTLINE_SIMPLIFY_M = 50
# Coordinates are snapped to this grid in degrees (~1 m) for the same reason
COORD_PRECISION = 1e-5

# OSM data fetching
SEARCH_RADIUS_M = 40000
MAX_CANDIDATE_AREA_M2 = 3_000_000_000

# A failed Overpass request must never be mistaken for "this town has no boundary"
OSM_FETCH_RETRIES = 3  # attempts per query before the run gives up
OSM_FETCH_RETRY_PAUSE_S = 5.0  # base pause between attempts, scaled by attempt number
# Per-request wait for Nominatim and Overpass. The library default is 180s, which
# with retries let one town hold a build for 18 minutes while Overpass was overloaded.
OSM_REQUEST_TIMEOUT_S = 30
# Genuine coverage gaps are scattered; an unbroken run of them means the lookup is
# broken, not that Missouri stopped having city limits.
OSM_MAX_CONSECUTIVE_FALLBACKS = 8

# Drive times come from OSRM's table service, fetched at build time and cached per
# pair, so the page shows them whether or not the server is up. Only the route line
# is looked up when the page is viewed. This is the public demo server; OSRM_URL in
# .env names another one for both (routing.osrm_url).
OSRM_BASE_URL = "https://router.project-osrm.org"
# The demo server caps a table request at 100 coordinates; sources and destinations
# are chunked so each request carries at most twice this many.
OSRM_CHUNK = 50
OSRM_RETRIES = 3
OSRM_RETRY_PAUSE_S = 5.0
