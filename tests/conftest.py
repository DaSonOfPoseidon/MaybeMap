# Shared fixtures: a generated spreadsheet and a pre-seeded geocode cache, so the
# tests need neither a Geoapify key nor network access.

import zipfile

import pandas as pd
import pytest

from maybemap import geocoding, routing
from maybemap.states import state_full

# City, State, Group, Customers, Service Mix, lat, lon. The last entry sits well
# outside Missouri. The counts are small and only reach the first few customer groups;
# the region-hub tests depend on these exact numbers, so don't widen them to cover every group.
FIXTURE_CITIES = [
    ("Kansas City", "MO", "Group 1: West", 8, "Mixed", 39.0997, -94.5786),
    ("Columbia", "MO", "Group 2: Central", 25, "Mixed", 38.9517, -92.3341),
    ("Saint Louis", "MO", "Group 3: East", 3, "Business Only", 38.6270, -90.1994),
    ("Chicago", "IL", "Group 4: Illinois", 1, "Residential Only", 41.8781, -87.6298),
]

# Same shape, but with no region -- what most of the CSV export looks like
FIXTURE_UNASSIGNED = [
    ("Springfield", "MO", "", 2, "Business Only", 37.2090, -93.2923),
    ("Joplin", "MO", "", 1, "Residential Only", 37.0842, -94.5133),
    ("Cape Girardeau", "MO", "", 12, "Mixed", 37.3059, -89.5181),
]


def _customer_split(count, mix):
    # Residential / business halves that add back up to the town's customer count.
    # Tasks 6 Mo is deliberately left out of the fixture: the export can carry some
    # of the optional columns and not others.
    if mix == "Business Only":
        return 0, count
    if mix == "Residential Only":
        return count, 0
    return count - count // 2, count // 2


@pytest.fixture
def spreadsheet(tmp_path):
    # The older export: a customer count and nothing else. It is the coverage for
    # every optional column being absent.
    path = tmp_path / "cities.xlsx"
    pd.DataFrame(
        [(c, s, g, n) for c, s, g, n, _, _, _ in FIXTURE_CITIES],
        columns=["City", "State", "Group", "Customers"],
    ).to_excel(path, index=False, engine="openpyxl")
    return path


@pytest.fixture
def city_csv(tmp_path):
    # Shaped like the real MBS export: caps names, a Region column rather than
    # Group, towns with no region at all, and the per-town service detail.
    path = tmp_path / "cities.csv"
    pd.DataFrame(
        [
            (c.upper(), "SOME", s, g, n, n, mix, *_customer_split(n, mix))
            for c, s, g, n, mix, _, _ in [*FIXTURE_CITIES, *FIXTURE_UNASSIGNED]
        ],
        columns=[
            "City",
            "County",
            "State",
            "Region",
            "Customers",
            "Active Addresses",
            "Service Mix",
            "Residential Customers",
            "Business Customers",
        ],
    ).to_csv(path, index=False)
    return path


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    # .env may hold a real Geoapify key, so an unstubbed lookup would really go
    # out. Any call that reaches the network fails the test instead.
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network; stub the lookup")

    monkeypatch.setattr(geocoding.SESSION, "get", refuse)
    monkeypatch.setattr(routing.SESSION, "get", refuse)
    monkeypatch.setattr(geocoding.ox, "geocode_to_gdf", refuse)
    monkeypatch.setattr(geocoding.ox, "features_from_point", refuse)


@pytest.fixture(autouse=True)
def neutral_branding(monkeypatch):
    # A developer's .env branding must never change what the tests see
    from maybemap import branding

    for var in ["MAP_TITLE", "BRAND_LOGO", "BRAND_FONT_HEADING", "BRAND_FONT_BODY"] + [
        v for v, _ in branding.COLORS.values()
    ]:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def default_osrm_server(monkeypatch):
    # A developer's .env OSRM_URL must never change what the tests see. Importing
    # routing, above, is what loads .env, so it has already happened
    monkeypatch.delenv("OSRM_URL", raising=False)


@pytest.fixture(autouse=True)
def isolated_caches(monkeypatch, tmp_path):
    # Every test starts from empty caches that live in its own temp folder, so a
    # developer's real cache can neither answer a lookup nor be written to
    monkeypatch.setattr(geocoding, "GEOCODE_CACHE", {})
    monkeypatch.setattr(geocoding, "BOUNDARY_WKT", {})
    monkeypatch.setattr(geocoding, "GEOCODE_CACHE_PATH", tmp_path / "geocodes.json")
    monkeypatch.setattr(geocoding, "BOUNDARY_CACHE_PATH", tmp_path / "boundaries.json")


@pytest.fixture
def seeded_cache(monkeypatch):
    # Keyed the way geocoding keys it -- on the spelled-out state name
    for city, state, _, _, _, lat, lon in [*FIXTURE_CITIES, *FIXTURE_UNASSIGNED]:
        key = f"{city}, {state_full(state)}"
        monkeypatch.setitem(geocoding.GEOCODE_CACHE, key, {"lat": lat, "lon": lon})


@pytest.fixture
def stub_city_boundaries(monkeypatch):
    # Keeps the boundary tests off the network and out of the real boundary cache,
    # which happens to hold the fixture cities and would otherwise hide a regression.
    from shapely.geometry import Point

    from maybemap.sources import cities

    fetched = []

    def fetch(city, state, pt, progress="", county="", use_overpass=True):
        fetched.append(city)
        return Point(-92.5, 38.9).buffer(0.05)

    monkeypatch.setattr(cities, "get_cached_osm_polygon", lambda *a, **k: geocoding.NOT_CACHED)
    monkeypatch.setattr(cities, "cache_osm_polygon", lambda *a, **k: None)
    monkeypatch.setattr(cities, "fetch_osm_city_polygon", fetch)
    return fetched


# Three zones shaped like the ArcGIS export: no <name>, the label only in the
# <description> table, and the color in a shared PolyStyle (aabbggrr). Rectangles
# roughly over Missouri, so the fixture cities land in the zones they would really
# be in and Chicago lands in none.
FIXTURE_ZONES = [
    ("MO West", "7fff7000", (-95.7, 36.0, -93.0, 40.6)),
    ("MO East", "7f00aaff", (-91.5, 36.0, -89.2, 40.6)),
    ("MO Central", "7fa80084", (-93.0, 36.0, -91.5, 40.6)),
]


def _placemark(index, label, box):
    x0, y0, x1, y1 = box
    ring = " ".join(f"{x},{y},0" for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    return f"""<Placemark id="ID_{index}"><name></name>
<description><![CDATA[<table><tr><td>Area</td><td>{label}</td></tr></table>]]></description>
<styleUrl>#Style{index}</styleUrl>
<Polygon><outerBoundaryIs><LinearRing><coordinates>{ring}</coordinates></LinearRing>
</outerBoundaryIs></Polygon></Placemark>"""


@pytest.fixture(scope="session")
def kmz_path(tmp_path_factory):
    styles = "".join(
        f'<Style id="Style{i}"><PolyStyle><color>{color}</color></PolyStyle></Style>'
        for i, (_, color, _) in enumerate(FIXTURE_ZONES)
    )
    marks = "".join(_placemark(i, label, box) for i, (label, _, box) in enumerate(FIXTURE_ZONES))
    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"{styles}<Folder>{marks}</Folder></Document></kml>"
    )
    path = tmp_path_factory.mktemp("kmz") / "zones.kmz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("doc.kml", kml)
        # ArcGIS ships a stylesheet beside the KML; the loader has to skip it
        archive.writestr("layer.xsl", "<xsl/>")
    return path
