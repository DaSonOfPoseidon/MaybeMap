# The page's pure helpers (notes CSV, drive-to search, closest techs, orange pins), run under Node.
# Skipped without Node.

import json
import re
import shutil
import subprocess

import pytest

from maybemap import colors
from maybemap.config import CUSTOMER_BUCKETS
from maybemap.page import WEB_DIR

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

NAMES = (
    "FORMULA_LEAD",
    "guardFormula",
    "unguardFormula",
    "escapeCSV",
    "csvParse",
    "importNotes",
    "matchPlaces",
    "closestTechs",
    "outsideService",
    "namedTechs",
    "techOn",
    "activeTechs",
    "pinIsOrange",
    "directoryHits",
    "collapsedSet",
    "MISSING_DOT",
    "dotRadius",
    "THEMES",
    "themeFrom",
    "toggleTheme",
    "effectiveTheme",
    "basemapKey",
    "routeUrl",
    "routePoints",
)


def _helpers() -> str:
    # Each helper is a top-level declaration: a one-liner, or a block that closes
    # with "}" at column 0
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    parts = []
    for name in NAMES:
        match = re.search(
            rf"^(?:const {name} = .*?;$|function {name}\(.*?(?:\}}$(?=\n(?!\s))))",
            source,
            re.M | re.S,
        )
        assert match, f"{name} not found in app.js"
        parts.append(match.group(0))
    return "\n".join(parts)


def _run(expr: str, prelude: str = ""):
    # prelude declares the page globals a helper reads (techs, state)
    script = prelude + "\n" + _helpers() + f"\nprocess.stdout.write(JSON.stringify({expr}));"
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


NOTES = [
    "=SUM(A1)",
    "-2 trucks",
    "+1 contact",
    "@ the gate",
    "'=already quoted",
    "''-two",
    "it's fine",
    "plain, with comma",
    'say "hi"\nline two',
]


def test_formula_cells_are_neutralized():
    cells = _run(f"{json.dumps(NOTES[:4])}.map(escapeCSV)")
    assert all(c.startswith("'") for c in cells)


def test_every_note_survives_export_then_import():
    back = _run(
        f"{json.dumps(NOTES)}.map(n => unguardFormula(csvParse('h\\r\\n' + escapeCSV(n))[1][0]))"
    )
    assert back == NOTES


KEYS = ["Zzone|ZZ", "Zztwin|ZZ", "Zztwin|YY"]


def _import(table, keys=KEYS):
    return _run(f"importNotes({json.dumps(table)}, {json.dumps(keys)})")


def test_import_notes_throws_on_an_empty_table():
    with pytest.raises(subprocess.CalledProcessError) as err:
        _import([])
    assert "Expected Town and Notes columns" in err.value.stderr


def test_import_notes_throws_without_a_notes_column():
    with pytest.raises(subprocess.CalledProcessError) as err:
        _import([["Town", "State"], ["Zzone", "ZZ"]])
    assert "Expected Town and Notes columns" in err.value.stderr


def test_import_notes_takes_a_non_blank_cell():
    out = _import([["Town", "State", "Notes"], ["zzone", "zz", "Call ahead"]])
    assert out["updates"] == {"Zzone|ZZ": "Call ahead"}
    assert out["imported"] == 1
    assert out["skippedBlank"] == 0


def test_import_notes_skips_a_blank_cell_and_does_not_count_it():
    table = [["Town", "State", "Notes"], ["Zzone", "ZZ", " \t "], ["Zztwin", "YY", "Gate code"]]
    out = _import(table)
    assert out["updates"] == {"Zztwin|YY": "Gate code"}
    assert out["imported"] == 1
    assert out["skippedBlank"] == 1


def test_import_notes_skips_a_missing_cell():
    out = _import([["Town", "State", "Notes"], ["Zzone", "ZZ"]])
    assert out["updates"] == {}
    assert out["imported"] == 0
    assert out["skippedBlank"] == 1


def test_import_notes_takes_a_unique_name_with_no_state_column():
    out = _import([["Town", "Notes"], ["Zzone", "Hello"]])
    assert out["updates"] == {"Zzone|ZZ": "Hello"}
    assert out["ambiguous"] == []


def test_import_notes_skips_an_ambiguous_name_and_reports_it_once():
    table = [["Town", "Notes"], ["Zztwin", "One"], ["ZZTWIN", "Two"], ["Zzone", "Three"]]
    out = _import(table)
    assert out["updates"] == {"Zzone|ZZ": "Three"}
    assert out["imported"] == 1
    assert out["ambiguous"] == ["Zztwin"]


def test_import_notes_skips_an_ambiguous_name_with_a_blank_state():
    out = _import([["Town", "State", "Notes"], ["Zztwin", " ", "One"]])
    assert out["updates"] == {}
    assert out["ambiguous"] == ["Zztwin"]


def test_import_notes_matches_the_given_state_for_an_ambiguous_name():
    out = _import([["Town", "State", "Notes"], ["Zztwin", "YY", "One"]])
    assert out["updates"] == {"Zztwin|YY": "One"}
    assert out["ambiguous"] == []


def test_import_notes_does_not_report_a_blank_ambiguous_row():
    out = _import([["Town", "Notes"], ["Zztwin", ""]])
    assert out["ambiguous"] == []
    assert out["skippedBlank"] == 1


def test_import_notes_ignores_an_unknown_town():
    out = _import([["Town", "State", "Notes"], ["Zznowhere", "ZZ", "x"]])
    assert out["updates"] == {}
    assert out["imported"] == 0


def test_import_notes_reads_the_old_market_header():
    out = _import([[" Market ", "Notes"], ["Zzone", "Old backup"]])
    assert out["updates"] == {"Zzone|ZZ": "Old backup"}


def test_import_notes_still_unguards_a_formula_cell():
    out = _import([["Town", "State", "Notes"], ["Zzone", "ZZ", "'=SUM(A1)"]])
    assert out["updates"] == {"Zzone|ZZ": "=SUM(A1)"}


def test_import_notes_does_not_change_its_input():
    table = [["Town", "Notes"], ["Zzone", "Hi"]]
    t, keys = json.dumps(table), json.dumps(KEYS)
    expr = f"(() => {{ const t = {t}; importNotes(t, {keys}); return t; }})()"
    assert _run(expr) == table


PLACES = [
    {"name": "Zz Alpha", "state": "ZZ"},
    {"name": "Alphaville", "state": "ZZ"},
    {"name": "Beta Alpha", "state": "YY"},
    {"name": "Gamma <b>x</b>", "state": "ZZ"},
    {"name": "Delta", "state": "YY"},
]


def _match(q, exclude=-1, *extra):
    args = ", ".join(json.dumps(a) for a in (PLACES, q, exclude, *extra))
    return _run(f"matchPlaces({args}).map(j => {json.dumps([p['name'] for p in PLACES])}[j])")


def test_match_places_is_case_insensitive_and_ranks_prefixes_first():
    # "alpha" is a prefix of Alphaville and a substring of the other two
    assert _match("  ALPHA ") == ["Alphaville", "Beta Alpha", "Zz Alpha"]


def test_match_places_matches_the_state_too():
    assert _match("delta, yy") == ["Delta"]


def test_match_places_excludes_the_start_town():
    assert _match("alpha", 1) == ["Beta Alpha", "Zz Alpha"]


def test_match_places_respects_the_limit():
    assert _match("a", -1, 2) == ["Alphaville", "Beta Alpha"]
    assert len(_match("a")) == 5


def test_match_places_gives_nothing_for_an_empty_query():
    assert _match("") == []
    assert _match("   ") == []


def test_match_places_keeps_markup_in_a_name_as_data():
    assert _match("<b>") == ["Gamma <b>x</b>"]


def _closest(rows, *extra):
    args = ", ".join(json.dumps(a) for a in (rows, *extra))
    return _run(f"closestTechs({args}).map(r => r.tech.name)")


def _row(tech, s, m=0, here=False):
    return {"tech": {"name": tech}, "s": s, "m": m, "here": here}


def test_closest_techs_sorts_by_time_then_distance_then_name():
    rows = [
        _row("d", 900, 5),
        _row("c", 600, 9),
        _row("b", 600, 7),
        _row("a2", 600, 7),
        _row("a1", 600, 7),
    ]
    assert _closest(rows) == ["a1", "a2", "b"]


def test_closest_techs_limits_to_n_and_defaults_to_three():
    rows = [_row(c, i) for i, c in reversed(list(enumerate("abcde")))]
    assert _closest(rows) == ["a", "b", "c"]
    assert _closest(rows, 1) == ["a"]
    assert _closest(rows, 10) == ["a", "b", "c", "d", "e"]


def test_closest_techs_handles_fewer_than_n_and_none():
    assert _closest([]) == []
    assert _closest([_row("only", 5)]) == ["only"]


def test_closest_techs_puts_a_tech_based_here_first_and_keeps_two_in_one_town():
    rows = [_row("far", 3000, 40), _row("z", 0, 0, True), _row("a", 0, 0, True)]
    assert _closest(rows) == ["a", "z", "far"]


def test_closest_techs_does_not_change_its_input():
    rows = [_row("b", 2), _row("a", 1)]
    names = "r.map(x => x.tech.name)"
    got = _run(f"(() => {{ const r = {json.dumps(rows)}; closestTechs(r); return {names}; }})()")
    assert got == ["b", "a"]


# A tech town with no row in the city export (city is null) is outside the service area
IN_EXPORT = {"name": "Zz Inside", "city": 7}
OUTSIDE = {"name": "Zz Outside", "city": None}


def test_outside_service_needs_no_export_row_and_an_active_tech():
    assert _run(f"outsideService({json.dumps(OUTSIDE)}, 1)") is True
    assert _run(f"outsideService({json.dumps(OUTSIDE)}, 3)") is True


def test_outside_service_is_false_with_no_active_tech():
    # The department filter can hide every tech of a town
    assert _run(f"outsideService({json.dumps(OUTSIDE)}, 0)") is False


def test_outside_service_is_false_for_a_town_in_the_export():
    assert _run(f"outsideService({json.dumps(IN_EXPORT)}, 2)") is False
    # City id 0 is a real export row, not "no row"
    assert _run('outsideService({"city": 0}, 2)') is False


def test_orange_pins_name_no_techs_and_teal_pins_keep_theirs():
    techs = [{"name": "Zz One"}, {"name": "Zz Two"}]
    assert _run(f"namedTechs({json.dumps(OUTSIDE)}, {json.dumps(techs)})") == []
    assert _run(f"namedTechs({json.dumps(IN_EXPORT)}, {json.dumps(techs)})") == techs
    assert _run(f"namedTechs({json.dumps(OUTSIDE)}, [])") == []


# The orange pin rule has one source of truth: pinIsOrange. Labels and search swatches use it
ZZ_TECHS = [
    {"name": "Zz One", "departments": ["Zz Dept"]},
    {"name": "Zz Two", "departments": ["Zz Other"]},
]
PIN_PRELUDE = (
    f"const techs = {json.dumps(ZZ_TECHS)};"
    " const state = { depts: { 'Zz Dept': true, 'Zz Other': false } };"
)


def _orange(place: dict) -> bool:
    return _run(f"pinIsOrange({json.dumps(place)})", PIN_PRELUDE)


def test_in_service_tech_town_is_not_an_orange_pin():
    assert _orange({**IN_EXPORT, "techs": [0]}) is False


def test_outside_town_with_an_active_tech_is_an_orange_pin():
    assert _orange({**OUTSIDE, "techs": [0]}) is True


def test_outside_town_with_no_active_tech_is_not_an_orange_pin():
    # No techs at all, and a tech whose only department is switched off
    assert _orange({**OUTSIDE, "techs": []}) is False
    assert _orange({**OUTSIDE, "techs": [1]}) is False


# directoryHits: the town search's hit list, shared by the result rows and Enter
HIT_PRELUDE = """
const NOTES = { 'zzb|ZZ': 'moved the zzneedle', };
const getNote = key => NOTES[key] || '';
const searchIndex = [
  { key: 'zzb|ZZ', t: { name: 'Zzb', techs: [] }, text: 'zzb zz' },
  { key: 'zza|ZY', t: { name: 'Zza', techs: [] }, text: 'zza zy' },
  { key: 'zzc|ZY', t: { name: 'Zzc', techs: [1] }, text: 'zzc zy' },
];
"""


def _hit_keys(q: str) -> list[str]:
    return _run(f"directoryHits({json.dumps(q)}).map(s => s.key)", HIT_PRELUDE)


def test_directory_hits_put_tech_towns_first_then_sort_by_name():
    assert _hit_keys("zz") == ["zzc|ZY", "zza|ZY", "zzb|ZZ"]


def test_directory_hits_match_notes_and_the_state():
    assert _hit_keys("zzneedle") == ["zzb|ZZ"]
    assert _hit_keys("zy") == ["zzc|ZY", "zza|ZY"]
    assert _hit_keys("nomatch") == []


def test_directory_hits_are_empty_for_a_blank_query():
    # The rows show nothing for a blank box, so Enter must not open "the first town"
    assert _hit_keys("") == []


def test_unassigned_region_starts_off_and_the_others_on():
    # The page's own DEFAULTS, run with stand-ins for the payload it reads: the gray
    # Unassigned dots start hidden, and every real region's switch starts on
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    block = re.search(r"^const DEFAULTS = \{.*?^\};$", source, re.M | re.S)
    assert block, "DEFAULTS not found in app.js"
    prelude = (
        "const D = { unassignedLabel: 'Unassigned', buckets: [], serviceTypes: [], departments: [],"
        " regions: [{ name: 'North' }, { name: 'South' }, { name: 'Unassigned' }] };\n"
        "const zoneNames = [];\n"
        "const regionNames = D.regions.map(r => r.name);\n"
        "const stagingTypes = [];\n"
        "const allOn = names => Object.fromEntries(names.map(n => [n, true]));\n" + block.group(0)
    )
    assert _run("DEFAULTS.regionsOn", prelude) == {
        "North": True,
        "South": True,
        "Unassigned": False,
    }


COLLAPSE_IDS = ["zonesSection", "basemapSection"]


def _collapsed(saved):
    return _run(f"collapsedSet({json.dumps(saved)}, {json.dumps(COLLAPSE_IDS)})")


def test_collapsed_set_ignores_a_missing_or_non_array_value():
    assert _collapsed(None) == []
    assert _collapsed("zonesSection") == []
    assert _collapsed({"zonesSection": True}) == []
    assert _collapsed(7) == []


def test_collapsed_set_drops_non_strings_and_unknown_ids():
    assert _collapsed([1, None, ["zonesSection"], "gone", "basemapSection"]) == ["basemapSection"]


def test_collapsed_set_keeps_a_valid_id_once():
    assert _collapsed(["zonesSection", "zonesSection"]) == ["zonesSection"]
    assert _collapsed([]) == []


# The buckets as the build writes them into the payload: the filter and the dot size share them
PAYLOAD_BUCKETS = json.dumps(
    [{"label": label, "lo": lo, "hi": hi, "r": r} for label, lo, hi, r in CUSTOMER_BUCKETS]
)


def _radii(counts):
    return _run(f"{json.dumps(counts)}.map(n => dotRadius(n, {PAYLOAD_BUCKETS}))")


def test_dot_radius_is_a_group_per_customer_count_and_handles_missing_counts():
    missing = _run("MISSING_DOT")
    assert missing == 2.5
    # No count, an empty count, a negative one and NaN (JSON turns it into null) get the missing dot
    bad = _run(f"[null, undefined, NaN, 0, -5].map(n => dotRadius(n, {PAYLOAD_BUCKETS}))")
    assert bad == [missing] * 5
    # Every group boundary: the last count of a group and the first of the next
    edges = _radii([1, 5, 6, 24, 25, 99, 100, 499, 500, 999, 1000, 4999, 5000, 9999, 10000, 26705])
    assert edges == [3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8.5, 8.5, 10, 10, 12, 12]
    # Anything past the top group stays in it, and a fractional count falls into the group below
    assert _radii([26705, 1e9]) == [12, 12]
    assert _radii([0.5, 5.5, 24.5]) == [3, 3, 4]
    # Growing with the count, every radius finite and above the missing dot
    radii = _radii([1, 10, 50, 100, 250, 500, 1000, 5000, 10000, 26705])
    assert radii == sorted(radii)
    assert all(missing < r < 100 for r in radii)
    # Medium, large and XL towns get clearly different dots
    assert len(set(_radii([100, 500, 1000, 5000, 10000]))) == 5


def test_the_toggle_flips_the_page_and_returns_to_following_the_system():
    cases = [
        ("auto", False, "dark"),
        ("dark", False, "auto"),
        ("auto", True, "light"),
        ("light", True, "auto"),
        # A stored dark while the system is dark: the page is dark, so it flips to light
        ("dark", True, "light"),
        ("light", False, "dark"),
        ("sepia", False, "dark"),
    ]
    for mode, system_dark, want in cases:
        assert _run(f"toggleTheme({json.dumps(mode)}, {json.dumps(system_dark)})") == want


def test_a_saved_theme_outside_the_three_falls_back_to_auto():
    values = [None, "", "Dark", "sepia", 3, {"a": 1}, ["dark"], True]
    assert _run(f"{json.dumps(values)}.map(themeFrom)") == ["auto"] * len(values)
    assert _run("['auto', 'dark', 'light'].map(themeFrom)") == ["auto", "dark", "light"]
    # A bad saved value is treated as auto, so the first click flips away from the system's theme
    assert _run("toggleTheme('sepia', false)") == "dark"


def test_auto_follows_the_system_and_a_forced_theme_ignores_it():
    cases = [
        ("auto", True, "dark"),
        ("auto", False, "light"),
        ("dark", False, "dark"),
        ("light", True, "light"),
        ("sepia", True, "dark"),
    ]
    for mode, system_dark, want in cases:
        assert _run(f"effectiveTheme({json.dumps(mode)}, {json.dumps(system_dark)})") == want


def test_only_gray_swaps_its_tiles_on_a_dark_page():
    pairs = "[['gray', true], ['gray', false], ['satellite', true], ['streets', true]]"
    assert _run(f"{pairs}.map(a => basemapKey(...a))") == [
        "grayDark",
        "gray",
        "satellite",
        "streets",
    ]


def test_staging_flag_colors_keep_white_text_at_aaa():
    # The flags and the swatch letters are white text on these colors
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    block = re.search(r"const STAGING_COLORS = .*?\nconst FALLBACK_STAGING = .*?;", source, re.S)
    found = re.findall(r"#[0-9a-f]{6}", block.group(0))
    assert len(found) == 7
    for color in found:
        assert colors.contrast("#ffffff", color) >= 7, color


# Just enough DOM for renderLegend: the elements it builds, their classes, styles and text
LEGEND_PRELUDE = """
const document = {
  createElement: tag => ({
    tag, style: {}, children: [],
    append(...c) { this.children.push(...c); },
  }),
  createTextNode: text => ({ text }),
};
const box = document.createElement('div');
box.replaceChildren = () => { box.children = []; };
const $ = () => box;
const D = { zones: { features: [
  { properties: { label: 'Zz Zone', color: '#123456' } },
  { properties: { label: 'Zz Hidden', color: '#654321' } },
] } };
const state = {
  layers: { zones: true, dots: true, outlines: true, dispatch: true },
  zonesOn: { 'Zz Zone': true, 'Zz Hidden': false },
};
let drive = null;
const legend = mode => {
  state.routeMode = mode;
  renderLegend();
  return box.children.map(s => [s.children[0].className, s.children[0].style, s.children[1].text]);
};
"""


def _legend(mode: str) -> list:
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    functions = []
    for name in ("el", "renderLegend"):
        match = re.search(rf"^function {name}\(.*?^\}}$", source, re.M | re.S)
        assert match, f"{name} not found in app.js"
        functions.append(match.group(0))
    return _run(f"legend({json.dumps(mode)})", LEGEND_PRELUDE + "\n".join(functions))


def test_legend_draws_every_swatch_with_its_class_and_style():
    fixed = [
        ["sw", {"background": "#123456"}, "Zz Zone"],
        [
            "sw",
            {"background": "linear-gradient(90deg,#1f77b4,#e6550d,#2ca02c)"},
            "Town colors = region",
        ],
        ["sw", {"background": "#9e9e9e", "borderRadius": "50%"}, "No region"],
        ["dot tech", {}, "Tech home outside the service area"],
        ["dot", {}, "Dispatch town"],
    ]
    assert _legend("none") == fixed
    assert _legend("neighbors") == [*fixed, ["ln", {}, "Closest town"]]
    assert _legend("staff") == [*fixed, ["ln staff", {}, "Nearest tech"]]
    assert _legend("selected") == [
        *fixed,
        ["ln", {"borderTop": "4px solid #ffcf3d"}, "Selected town's closest"],
    ]


def test_route_url_puts_lon_before_lat_and_the_start_first():
    got = _run('routeUrl("https://zz.test/zz", {lat: 38.5, lon: -93.25}, {lat: 39, lon: -94})')
    assert got == (
        "https://zz.test/zz/route/v1/driving/-93.25,38.5;-94,39?overview=full&geometries=geojson"
    )


def test_route_points_turns_lon_lat_into_lat_lon():
    answer = {
        "code": "Ok",
        "routes": [{"geometry": {"coordinates": [[-93.25, 38.5], [-93.5, 38.75], [-94, 39]]}}],
    }
    assert _run(f"routePoints({json.dumps(answer)})") == [[38.5, -93.25], [38.75, -93.5], [39, -94]]


def _ok(coordinates: str) -> str:
    return f"{{code: 'Ok', routes: [{{geometry: {{coordinates: {coordinates}}}}}]}}"


@pytest.mark.parametrize(
    "answer",
    [
        "undefined",
        "null",
        "'<html>'",
        "{}",
        "{code: 'NoRoute', message: 'Impossible route'}",
        "{code: 'NoRoute', routes: [{geometry: {coordinates: [[1, 2], [3, 4]]}}]}",
        "{code: 'Ok'}",
        "{code: 'Ok', routes: []}",
        "{code: 'Ok', routes: [{}]}",
        "{code: 'Ok', routes: [{geometry: 'zz_encoded_polyline'}]}",
        _ok("[]"),
        _ok("[[1, 2]]"),
        _ok("'zz'"),
        _ok("[[1, 2], null]"),
        _ok("[[1, 2], [3]]"),
        _ok("[[1, 2], ['3', 4]]"),
        _ok("[[1, 2], [3, null]]"),
        _ok("[[1, 2], [NaN, 4]]"),
        _ok("[[1, 2], [3, Infinity]]"),
    ],
)
def test_route_points_throws_on_anything_but_a_line(answer):
    attempt = f"routePoints({answer}); return false;"
    assert _run(f"(() => {{ try {{ {attempt} }} catch (e) {{ return true; }} }})()") is True


def test_legend_names_the_driving_route_only_while_its_line_is_drawn():
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    functions = "\n".join(_function(source, name) for name in ("el", "renderLegend"))
    entry = ["ln drive", {}, "Driving route"]

    def legend(drive: str) -> list:
        return _run(
            f"(drive = {drive}, legend('none'))",
            LEGEND_PRELUDE + functions + "\nstate.layers = {};",
        )

    assert legend("null") == []
    # Loading or failed: a pair with no line yet
    assert legend("{url: 'zz'}") == []
    # Whichever layers are on
    assert legend("{url: 'zz', points: [[1, 2], [3, 4]]}") == [entry]


# The driving route run for real: the page's own section of app.js and the functions that
# reach it, over a fake DOM, Leaflet, clock and fetch
ROUTE_PRELUDE = """
const fake = tag => ({
  tag, children: [], value: '', hidden: false, listeners: {}, style: {},
  append(...c) { this.children.push(...c); },
  replaceChildren(...c) { this.children = c; },
  addEventListener(type, f) { this.listeners[type] = f; },
  setAttribute() {}, scrollTo() {},
});
const document = { createElement: fake };
const nodes = {};
const $ = sel => nodes[sel] || (nodes[sel] = fake(sel));
const D = {
  osrmUrl: 'https://zz.test/zz',
  dispatch: {
    meters: [[0, 1, 2], [1, 0, 3], [2, 3, 0]],
    seconds: [[0, 1, 2], [1, 0, 3], [2, 3, 0]],
  },
};
const places = [
  { name: 'Zz A', state: 'ZZ', lat: 38, lon: -93 },
  { name: 'Zz B', state: 'ZZ', lat: 39, lon: -94 },
  { name: 'Zz C', state: 'ZZ', lat: 37, lon: -92 },
];
const keyOf = (name, st) => name + '|' + st;
const [A, B, C] = places.map(p => keyOf(p.name, p.state));
const OUTSIDE = 'Zz Out|ZZ';
const placeIdxByKey = new Map(places.map((p, i) => [keyOf(p.name, p.state), i]));
const townInfo = key => {
  const pi = placeIdxByKey.has(key) ? placeIdxByKey.get(key) : -1;
  return { key, pi, ...(pi >= 0 ? places[pi] : { name: 'Zz Out', state: 'ZZ', lat: 1, lon: 1 }) };
};
const group = () => {
  const g = {
    layers: [], addTo: () => g,
    clearLayers() { g.layers = []; },
    eachLayer(f) { g.layers.forEach(f); },
  };
  return g;
};
const log = [];
const L = {
  layerGroup: group,
  polyline: (points, options) => {
    const line = {
      points, options,
      addTo(g) { g.layers.push(line); return line; },
      bringToFront() { log.push('raise ' + options.weight); },
    };
    return line;
  },
  latLngBounds: points => ({ bounds: points }),
};
const fits = [];
const map = { fitBounds: (b, o) => fits.push([b, o]), hasLayer: () => false, removeLayer() {} };
let legends = 0;
const renderLegend = () => { legends++; };
const timers = [];
const setTimeout = (f, ms) => timers.push({ f, ms, cleared: false }) - 1;
const clearTimeout = i => { timers[i].cleared = true; };
const requests = [];
const fetch = (url, options) =>
  new Promise((resolve, reject) => requests.push({ url, options, resolve, reject }));
const tick = () => new Promise(done => setImmediate(done));
const geometry = d => ({ coordinates: [[-93, d], [-94, d + 1]] });
const line = d => ({ code: 'Ok', routes: [{ geometry: geometry(d) }] });
const answer = async (i, data = line(38), status = 200) => {
  requests[i].resolve({ ok: status === 200, status, json: async () => data });
  await tick();
};

let selectedKey = null, driveToKey = null, driveToFor = null;
const highlight = {};
const state = { routeMode: 'none', layers: { dispatch: true } };
const DEFAULTS = {};
const startBounds = 'start';
const renderPins = () => {}, renderRoutes = () => {}, renderDirectory = () => {}, update = () => {};
const rowEntry = () => fake('row');
"""

ROUTE_STEPS = """
driveToSection();
const [input, list, result] = nodes['#driveTo'].children;
nodes['#driveToSearch'] = input;
nodes['#driveToSuggest'] = list;
nodes['#driveToResult'] = result;
const open = key => { selectedKey = key; renderDriveTo(); };
// Picking from the suggestions, as a viewer does
const pick = key => {
  input.value = key.split('|')[0];
  input.listeners.input();
  list.children[0].listeners.click();
};
const drawn = () => driveRouteLayer.layers.map(l => l.points);
const status = () => driveStatus.children.map(c => c.textContent);
const retry = () => driveStatus.children[1].listeners.click();
const clearButton = () => result.children[0].children.find(c => c.textContent === '✕');
"""


def _function(source: str, name: str) -> str:
    match = re.search(rf"^(?:async )?function {name}\(.*?^\}}$", source, re.M | re.S)
    assert match, f"{name} not found in app.js"
    return match.group(0)


def _drive(body: str):
    # body is the inside of an async function; what it returns comes back
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    start = source.index("// ---------- Driving route ----------")
    section = source[start : source.index("\n// ---------- ", start + 1)]
    functions = [
        _function(source, name)
        for name in (
            "el",
            "matchPlaces",
            "driveToSection",
            "renderDriveTo",
            "clearSelection",
            "resetMap",
        )
    ]
    script = "\n".join([ROUTE_PRELUDE, section, *functions, ROUTE_STEPS])
    script += f"\n(async () => {{ {body} }})().then(v => process.stdout.write(JSON.stringify(v)));"
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


LINE_38 = [[38, -93], [39, -94]]
FAILED = ["Couldn't load the route line.", "Retry"]
LOADING = ["Loading route…"]


def test_a_picked_destination_is_looked_up_once_and_drawn():
    got = _drive("""
        open(A);
        const before = requests.length;
        pick(B);
        const loading = [status(), drawn().length];
        // A department change redraws the card: same pair, no second request
        renderDriveTo();
        await answer(0);
        const count = legends;
        renderDriveTo();
        const o = requests[0].options;
        return {
          before, loading, requests: requests.map(r => r.url), drawn: drawn(), status: status(),
          fetch: [o.credentials, o.referrerPolicy, o.signal.aborted],
          timers: timers.map(t => [t.ms, t.cleared]),
          lines: driveRouteLayer.layers.map(l => l.options),
          fits, legends: [count, legends],
          shown: result.children.includes(driveStatus),
        };
    """)
    assert got["before"] == 0
    assert got["loading"] == [LOADING, 0]
    assert got["requests"] == [
        "https://zz.test/zz/route/v1/driving/-93,38;-94,39?overview=full&geometries=geojson"
    ]
    assert got["drawn"] == [LINE_38, LINE_38]
    assert got["status"] == []
    assert got["fetch"] == ["omit", "no-referrer", False]
    assert got["timers"] == [[15000, True]]
    casing, road = got["lines"]
    assert casing["color"] == "#fff" and casing["weight"] > road["weight"]
    for options in (casing, road):
        assert options["pane"] == "routes" and options["interactive"] is False
    assert "OSRM" in road["attribution"] and "OpenStreetMap" in road["attribution"]
    # The redraw after the answer changed nothing: one fit, one legend redraw
    assert got["fits"] == [[{"bounds": LINE_38}, {"padding": [20, 20]}]]
    assert got["legends"] == [1, 1]
    assert got["shown"] is True


def test_a_late_answer_for_the_old_destination_is_ignored():
    got = _drive("""
        open(A);
        pick(B);
        pick(C);
        const aborted = requests[0].options.signal.aborted;
        await answer(0, line(10));
        const late = [drawn(), status(), legends];
        requests[0].reject(new Error('AbortError'));
        await tick();
        await answer(1);
        return { aborted, late, drawn: drawn(), n: requests.length, fits: fits.length };
    """)
    assert got["aborted"] is True
    assert got["late"] == [[], LOADING, 0]
    assert got["drawn"] == [LINE_38, LINE_38]
    assert got["n"] == 2 and got["fits"] == 1


def test_a_failed_request_for_the_old_destination_does_not_mark_the_new_one():
    got = _drive("""
        open(A);
        pick(B);
        pick(C);
        requests[0].reject(new Error('AbortError'));
        await tick();
        return status();
    """)
    assert got == LOADING


@pytest.mark.parametrize(
    "fail",
    [
        "await answer(0, line(38), 429);",
        "await answer(0, line(38), 503);",
        "await answer(0, {code: 'NoRoute'});",
        "await answer(0, {code: 'Ok', routes: [{geometry: {coordinates: [[1, 2]]}}]});",
        # Offline
        "requests[0].reject(new TypeError('Failed to fetch')); await tick();",
        # Not JSON
        "requests[0].resolve({ok: true, json: async () => JSON.parse('<html>')}); await tick();",
        # No answer in 15 s: the timer aborts the request
        "timers[0].f(); if (!requests[0].options.signal.aborted) throw new Error('not aborted');"
        " requests[0].reject(new Error('AbortError')); await tick();",
    ],
    ids=["429", "503", "no-route", "one-point", "offline", "bad-json", "timeout"],
)
def test_a_failed_lookup_says_so_and_can_be_retried(fail):
    got = _drive(f"""
        open(A);
        pick(B);
        {fail}
        const failed = [status(), drawn(), legends];
        const row = result.children[0].children.length;
        // A redraw keeps the message and does not ask again on its own
        renderDriveTo();
        const redrawn = [status(), requests.length];
        retry();
        const retrying = [status(), requests.length];
        await answer(1);
        return {{ failed, row, redrawn, retrying, drawn: drawn(), status: status() }};
    """)
    assert got["failed"] == [FAILED, [], 0]
    # The miles and minutes row and its clear button stay
    assert got["row"] == 2
    assert got["redrawn"] == [FAILED, 1]
    assert got["retrying"] == [LOADING, 2]
    assert got["drawn"] == [LINE_38, LINE_38] and got["status"] == []


def test_a_loaded_route_is_kept_and_a_failed_one_is_not():
    got = _drive("""
        open(A);
        pick(B);
        await answer(0);
        pick(C);
        await answer(1, line(38), 500);
        pick(B);
        const back = [requests.length, drawn(), status(), fits.length];
        pick(C);
        return { back, n: requests.length, status: status(), drawn: drawn() };
    """)
    # B came from memory (and a pick zooms to it); C's failure was not kept
    assert got["back"] == [2, [LINE_38, LINE_38], [], 2]
    assert got["n"] == 3 and got["status"] == LOADING and got["drawn"] == []


EXITS = {
    "close": "clearSelection();",
    "clear-destination": "clearButton().listeners.click();",
    "reset": "resetMap();",
    "town-without-drive-times": "open(OUTSIDE);",
    "start-is-the-destination": "open(B);",
}


@pytest.mark.parametrize("leave", EXITS.values(), ids=EXITS)
def test_the_line_goes_on_every_way_out(leave):
    got = _drive(f"""
        open(A);
        pick(B);
        await answer(0);
        const before = [drawn().length, legends];
        {leave}
        return {{ before, after: [drawn(), status(), legends, requests.length] }};
    """)
    assert got["before"] == [2, 1]
    assert got["after"] == [[], [], 2, 1]


@pytest.mark.parametrize("leave", EXITS.values(), ids=EXITS)
def test_leaving_while_loading_aborts_and_ignores_the_answer(leave):
    got = _drive(f"""
        open(A);
        pick(B);
        {leave}
        const aborted = requests[0].options.signal.aborted;
        await answer(0);
        return {{ aborted, after: [drawn(), status(), legends, requests.length, fits.length] }};
    """)
    assert got["aborted"] is True
    # Only reset fits the map, back to the start view
    assert got["after"][:4] == [[], [], 0, 1]
    assert got["after"][4] == (1 if leave == "resetMap();" else 0)


def test_opening_a_town_again_restores_its_line_without_zooming():
    got = _drive("""
        open(A);
        pick(B);
        await answer(0);
        clearSelection();
        open(A);
        return { drawn: drawn(), n: requests.length, fits: fits.length };
    """)
    assert got == {"drawn": [LINE_38, LINE_38], "n": 1, "fits": 1}


def test_only_a_pick_zooms_to_the_route():
    got = _drive("""
        open(A);
        pick(B);
        // Another start town opens before the answer: its line must not move the map
        open(C);
        await answer(1);
        const other = fits.length;
        // Picking the destination already drawn zooms to it again
        pick(B);
        return { other, again: fits.length, n: requests.length };
    """)
    assert got == {"other": 0, "again": 1, "n": 2}


def test_redrawn_connectors_go_under_the_driving_route():
    source = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    prelude = """
    const places = [{}, {}];
    const nearest = i => [{ j: 1 - i }];
    const log = [];
    const addConnector = () => log.push('connector');
    const routeLayer = { clearLayers() {} };
    const lines = [9, 5].map(w => ({ bringToFront: () => log.push(w) }));
    const driveRouteLayer = { eachLayer(f) { lines.forEach(f); } };
    const placeIdxByKey = new Map([['zz', 0]]);
    const selectedKey = 'zz';
    const state = { layers: { dispatch: true }, routeCount: 1 };
    """ + _function(source, "renderRoutes")
    for mode in ("neighbors", "staff", "selected"):
        got = _run(f"(state.routeMode = '{mode}', renderRoutes(), log)", prelude)
        # The casing first, so it stays under its line
        assert got == ["connector", 9, 5], mode
