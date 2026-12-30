'use strict';
// One map, independent layers. Every layer reads from the payload the build inlined.
// Besides Leaflet and the tiles, the page asks for one thing: the road line of the route to
// the picked destination (the Driving route section).
const D = JSON.parse(document.getElementById('map-data').textContent);
const places = D.dispatch.places;
const techs = D.dispatch.techs;
const cities = D.cities;
const $ = sel => document.querySelector(sel);

// ---------- Storage: per-viewer conveniences only, every access guarded ----------
const STATE_KEY = 'maybemap_state_v1';
const NOTES_KEY = 'maybemap_notes_v1';
const COLLAPSE_KEY = 'maybemap_collapsed_v1';
// The viewer's theme choice. The head script in the template reads the same key before the first paint
const THEME_KEY = 'maybemap_theme_v1';
function readStore(key) { try { return JSON.parse(localStorage.getItem(key) || 'null'); } catch (e) { return null; } }
function writeStore(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch (e) { return false; } }

const zoneNames = D.zones.features.map(f => f.properties.label);
const regionNames = D.regions.map(r => r.name);
const stagingTypes = D.staging.map(s => s.type);
const allOn = names => Object.fromEntries(names.map(n => [n, true]));

const DEFAULTS = {
  layers: { zones: true, outlines: true, dots: false, dispatch: false },
  zonesOn: allOn(zoneNames),
  zoneLabels: true,
  zoneOpacity: 'medium',
  buckets: D.buckets.map(() => true),
  mix: allOn(D.serviceTypes.map(t => t.key)),
  // The Unassigned region (towns with no region) starts off: its gray dots stay hidden until
  // the viewer turns its switch on. Every other region starts on
  regionsOn: Object.fromEntries(regionNames.map(n => [n, n !== D.unassignedLabel])),
  routeMode: 'neighbors',
  routeCount: 1,
  techNames: true,
  townNames: false,
  stagingOn: Object.fromEntries(stagingTypes.map(t => [t, false])),
  depts: allOn(D.departments),
  basemap: 'gray',
  placeLabels: true,
};

// Options with a fixed set of values: a saved value outside the set (an old
// version's, or hand-edited storage) falls back to the default instead of
// leaving no basemap or a route mode nothing handles
const CHOICES = {
  zoneOpacity: ['light', 'medium', 'strong'],
  routeMode: ['neighbors', 'staff', 'selected', 'none'],
  routeCount: [1, 2],
  basemap: ['gray', 'satellite', 'streets'],
};

// Saved state only overrides keys it still has the right shape for, so a zone or
// region added since the last visit starts visible rather than undefined.
function mergeState(saved) {
  const s = structuredClone(DEFAULTS);
  if (!saved || typeof saved !== 'object') return s;
  for (const [k, v] of Object.entries(DEFAULTS)) {
    const got = saved[k];
    if (got === undefined || got === null) continue;
    if (Array.isArray(v)) { if (Array.isArray(got) && got.length === v.length) s[k] = got.map(Boolean); }
    else if (typeof v === 'object') { for (const name of Object.keys(v)) if (typeof got[name] === 'boolean') s[k][name] = got[name]; }
    else if (CHOICES[k]) { if (CHOICES[k].includes(got)) s[k] = got; }
    else if (typeof got === typeof v) s[k] = got;
  }
  return s;
}
const state = mergeState(readStore(STATE_KEY));
function persist() { writeStore(STATE_KEY, state); }

let notes = readStore(NOTES_KEY);
if (!notes || typeof notes !== 'object' || Array.isArray(notes)) notes = {};
const getNote = key => (typeof notes[key] === 'string' ? notes[key] : '');

// ---------- Lookups ----------
const keyOf = (name, st) => name + '|' + st;
const cityByKey = new Map(cities.map(c => [keyOf(c.name, c.state), c]));
const placeIdxByKey = new Map(places.map((p, i) => [keyOf(p.name, p.state), i]));
const zoneByLabel = new Map(D.zones.features.map(f => [f.properties.label, f.properties]));
const regionColor = new Map(D.regions.map(r => [r.name, r.color]));
const allKeys = [...new Set([...cityByKey.keys(), ...placeIdxByKey.keys()])];
// Where each tech place's row sits in dispatch.toCity, and where each town outside the dispatch
// set has its column
const techRowOfPlace = new Map(D.dispatch.techPlaces.map((p, k) => [p, k]));
const toCityCol = new Map(D.dispatch.toCity.ids.map((id, k) => [id, k]));
let selectedKey = null;
// The destination picked in the "Drive time to…" sidebar section (#driveToSection, built by
// driveToSection()). Picking a town sets it, and renderDriveTo() redraws the answer from it. It
// outlives the open town, so another start town shows the time from there. Only the ✕ button
// resets it to null: closing the card or changing the selection leaves it
let driveToKey = null;

function townInfo(key) {
  const city = cityByKey.get(key) || null;
  const pi = placeIdxByKey.has(key) ? placeIdxByKey.get(key) : -1;
  const place = pi >= 0 ? places[pi] : null;
  const src = city || place;
  return { key, city, pi, place, name: src.name, state: src.state, lat: src.lat, lon: src.lon, techs: place ? place.techs.map(i => techs[i]) : [] };
}

function esc(s) {
  return String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const miles = m => Math.round(m / 1609.344 * 10) / 10;
function duration(s) { const min = Math.round(s / 60); return min >= 60 ? Math.floor(min / 60) + 'h ' + String(min % 60).padStart(2, '0') + 'm' : min + ' min'; }
const fmt = n => (n === null || n === undefined ? '—' : Number(n).toLocaleString());
const mapsPlace = t => 'https://www.google.com/maps/search/?api=1&query=' + encodeURIComponent(t.lat + ',' + t.lon);
function directions(a, b) {
  return 'https://www.google.com/maps/dir/?api=1&origin=' + encodeURIComponent(a.lat + ',' + a.lon) +
    '&destination=' + encodeURIComponent(b.lat + ',' + b.lon) + '&travelmode=driving';
}

// ---------- Techs and the department filter ----------
// A tech counts when any of their departments is switched on; one the export
// gave no department is never filtered out
const techOn = t => !t.departments.length || t.departments.some(d => state.depts[d]);
const activeTechs = p => p.techs.map(i => techs[i]).filter(techOn);
// Names for a label or row; a crowded base (a region hub can hold a dozen) is a count
function techList(list, max = 2) {
  return list.length <= max ? list.map(t => t.name).join(', ') : list.length + ' techs';
}

// ---------- Filters shared by dots and outlines ----------
function bucketIndex(n) {
  if (n === null || n === undefined) return -1;
  return D.buckets.findIndex(b => n >= b.lo && (b.hi === null || n <= b.hi));
}
function cityPasses(c) {
  if (!state.regionsOn[c.region]) return false;
  // A town the export gave no count, or no known service mix, is never hidden by that filter
  const b = bucketIndex(c.customers);
  if (b >= 0 && !state.buckets[b]) return false;
  if (c.mixKey && state.mix[c.mixKey] === false) return false;
  return true;
}

// ---------- Map, panes and basemaps ----------
const map = L.map('map', { zoomControl: true, zoomSnap: 0.25 });
// Panes stack finest-on-top, so hover and click always resolve to the most
// specific thing under the cursor: pin, then dot, then outline, then zone.
for (const [name, z] of [['zones', 405], ['outlines', 415], ['dots', 425], ['routes', 435], ['basemapLabels', 445], ['highlight', 450]]) {
  const pane = map.createPane(name);
  pane.style.zIndex = z;
  if (name === 'basemapLabels' || name === 'highlight') pane.style.pointerEvents = 'none';
}
const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/';
const BASEMAPS = {
  gray: {
    base: L.tileLayer(ESRI + 'Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}', { attribution: 'Tiles © Esri', maxNativeZoom: 16, maxZoom: 19 }),
    labels: L.tileLayer(ESRI + 'Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}', { pane: 'basemapLabels', maxNativeZoom: 16, maxZoom: 19 }),
  },
  satellite: {
    base: L.tileLayer(ESRI + 'World_Imagery/MapServer/tile/{z}/{y}/{x}', { attribution: 'Imagery © Esri and contributors', maxZoom: 19 }),
    labels: L.tileLayer(ESRI + 'Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}', { pane: 'basemapLabels', maxZoom: 19 }),
  },
  // Esri bakes its place names into the street tiles, so there is no overlay to switch.
  // OSM's own tile server is not used: it 403s requests with no Referer (file:// maps).
  streets: {
    base: L.tileLayer(ESRI + 'World_Street_Map/MapServer/tile/{z}/{y}/{x}', { attribution: 'Tiles © Esri', maxZoom: 19 }),
    labels: null,
  },
  // The Gray choice on a dark page. It is not a basemap choice of its own: basemapKey picks it for 'gray'
  grayDark: {
    base: L.tileLayer(ESRI + 'Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', { attribution: 'Tiles © Esri', maxNativeZoom: 16, maxZoom: 19 }),
    labels: L.tileLayer(ESRI + 'Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', { pane: 'basemapLabels', maxNativeZoom: 16, maxZoom: 19 }),
  },
};

// Open on the zones: that is the territory, and towns outside it are context
const zonesBounds = L.geoJSON(D.zones).getBounds();
const startBounds = zonesBounds.isValid() ? zonesBounds : L.latLngBounds(cities.map(c => [c.lat, c.lon]));
map.fitBounds(startBounds, { padding: [20, 20] });

// ---------- Zones ----------
const OPACITY = { light: 0.18, medium: 0.32, strong: 0.5 };
const zoneLayers = new Map();
const zoneLabelLayers = new Map();
for (const f of D.zones.features) {
  const p = f.properties;
  const layer = L.geoJSON(f, { pane: 'zones' });
  layer.bindTooltip(() => '<b>' + esc(p.label) + '</b><small>' + zoneCityCount(p.label) + ' towns</small>', { sticky: true, className: 'hover-tip' });
  zoneLayers.set(p.label, layer);
  zoneLabelLayers.set(p.label, L.marker(p.anchor, {
    pane: 'basemapLabels', interactive: false, keyboard: false,
    icon: L.divIcon({ className: 'zone-label', html: '<span style="background:' + p.label_bg + ';color:' + p.label_ink + '">' + esc(p.label) + '</span>', iconSize: [0, 0] }),
  }));
}
function zoneCityCount(label) { return cities.filter(c => c.zone === label).length; }

function renderZones() {
  for (const [label, layer] of zoneLayers) {
    const p = zoneByLabel.get(label);
    const on = state.layers.zones && state.zonesOn[label];
    layer.setStyle({ color: p.edge, weight: 1.6, opacity: 0.95, fillColor: p.color, fillOpacity: OPACITY[state.zoneOpacity] });
    toggle(layer, on);
    toggle(zoneLabelLayers.get(label), on && state.zoneLabels);
  }
}
function toggle(layer, on) {
  if (on && !map.hasLayer(layer)) layer.addTo(map);
  else if (!on && map.hasLayer(layer)) map.removeLayer(layer);
}

// ---------- City outlines and dots ----------
function hoverTip(c) {
  const note = getNote(keyOf(c.name, c.state)) ? ' 📝' : '';
  const where = [c.regioned ? c.region : 'No region', c.zone].filter(Boolean).join(' · ');
  return '<b>' + esc(c.name) + ', ' + esc(c.state) + note + '</b><small>' + esc(where) + (c.customers !== null ? ' · ' + c.customers + ' customers' : '') + '</small>';
}
const outlineLayers = new Map();
for (const f of D.outlines.features) {
  const c = cities[f.properties.city];
  const layer = L.geoJSON(f, { pane: 'outlines' });
  layer.bindTooltip(() => hoverTip(c), { sticky: true, className: 'hover-tip' });
  layer.on('click', () => select(keyOf(c.name, c.state), false));
  outlineLayers.set(c.id, layer);
}
function outlineColor(c) {
  // Against a zone fill, a darker shade of that zone reads as part of it; on its own
  // the region color is the more useful signal
  if (state.layers.zones && c.zone && state.zonesOn[c.zone]) return zoneByLabel.get(c.zone).edge;
  return c.color;
}
function renderOutlines() {
  for (const [id, layer] of outlineLayers) {
    const c = cities[id];
    const color = outlineColor(c);
    layer.setStyle({ color, weight: 1.2, opacity: 0.95, fillColor: color, fillOpacity: 0.5 });
    toggle(layer, state.layers.outlines && cityPasses(c));
  }
}

// Dot size comes from the same customer-count groups as the filter buttons: each bucket carries its
// dot radius in px (`r`), so the dots and the filter cannot drift apart
// A town with no count (or a zero one) gets this dot, smaller than the first group's
const MISSING_DOT = 2.5;
function dotRadius(n, buckets = D.buckets) {
  if (!Number.isFinite(n) || n <= 0) return MISSING_DOT;
  // The last group whose floor the count reaches; only `lo` is used, so a fractional count falls into
  // the group below instead of between two
  let r = buckets[0].r;
  for (const b of buckets) if (n >= b.lo) r = b.r;
  return r;
}
const dotLayers = cities.map(c => {
  const m = L.circleMarker([c.lat, c.lon], {
    pane: 'dots', radius: dotRadius(c.customers),
    color: '#fff', weight: 1.2, fillColor: c.color, fillOpacity: 0.92,
  });
  m.bindTooltip(() => hoverTip(c), { className: 'hover-tip', direction: 'top', offset: [0, -6] });
  m.on('click', () => select(keyOf(c.name, c.state), false));
  return m;
});
// Big towns are drawn first so they never hide a small one on top of them; `cities` keeps its order
// (ids are indexes), only this drawing order is sorted
const dotOrder = cities.map((c, i) => i).sort((a, b) => (cities[b].customers || 0) - (cities[a].customers || 0));
function renderDots() {
  let added = false;
  for (const i of dotOrder) {
    const on = state.layers.dots && cityPasses(cities[i]);
    if (on && !map.hasLayer(dotLayers[i])) added = true;
    toggle(dotLayers[i], on);
  }
  // A dot added later lands on top of the others, so restack when one came back
  if (added) for (const i of dotOrder) if (map.hasLayer(dotLayers[i])) dotLayers[i].bringToFront();
}

// ---------- Dispatch ----------
function nearest(i, n, techsOnly) {
  const out = [];
  for (let j = 0; j < places.length; j++) {
    if (techsOnly ? !activeTechs(places[j]).length : j === i) continue;
    out.push({ j, m: D.dispatch.meters[i][j], s: D.dispatch.seconds[i][j] });
  }
  return out.sort((a, b) => a.s - b.s || a.m - b.m).slice(0, n);
}
// The n closest of [{tech, m, s, here}]: least drive time, then distance, then name. A
// tech based in the town itself is 0 and 0, so they come first without a special case
function closestTechs(rows, n = 3) {
  return [...rows].sort((a, b) => a.s - b.s || a.m - b.m || a.tech.name.localeCompare(b.tech.name)).slice(0, n);
}
// Indexes of the places a search matches: a substring of "name, state", prefix
// matches first, then by name. The start town and an empty query give nothing
function matchPlaces(list, q, excludeIndex, limit = 8) {
  q = String(q).trim().toLowerCase();
  if (!q) return [];
  const hits = [];
  list.forEach((p, j) => {
    const text = (p.name + ', ' + p.state).toLowerCase();
    if (j !== excludeIndex && text.includes(q)) hits.push({ j, prefix: text.startsWith(q), name: p.name });
  });
  hits.sort((a, b) => Number(b.prefix) - Number(a.prefix) || a.name.localeCompare(b.name));
  return hits.slice(0, limit).map(h => h.j);
}
// A town with no row in the city export (city is null) is outside the service area. With a tech
// living there it is the one pin drawn orange; every other pin is the normal teal
const outsideService = (p, activeCount) => p.city === null && activeCount > 0;
// The one rule for an orange pin, shared by the icon, the label box and the search swatch
const pinIsOrange = p => outsideService(p, activeTechs(p).length);
// The techs a pin names on the map. An orange pin names none, so its label and hover
// show the town only (the town card still lists them)
function namedTechs(p, on) {
  return outsideService(p, on.length) ? [] : on;
}
const pinLayer = L.layerGroup();
const routeLayer = L.layerGroup();
function pinIcon(outside, selected) {
  return L.divIcon({
    className: '', html: '<div class="pin' + (outside ? ' tech' : '') + (selected ? ' selected' : '') + '"></div>',
    iconSize: outside ? [21, 21] : [17, 17], iconAnchor: outside ? [10, 10] : [8, 8],
  });
}
const pins = places.map((p, i) => {
  const mk = L.marker([p.lat, p.lon], { icon: pinIcon(false, false) }).addTo(pinLayer);
  mk.on('click', () => select(keyOf(p.name, p.state), false));
  return mk;
});
function pinLabel(p) {
  const parts = [];
  const on = namedTechs(p, activeTechs(p));
  const tech = on.length && state.techNames;
  if (tech) parts.push('<span class="name">' + esc(techList(on)) + '</span>');
  if (state.townNames || (tech && !compactLabels())) parts.push('<span class="twn">' + esc(p.name) + '</span>');
  return parts.join(' <span>—</span> ');
}
function pinTitle(p) {
  const note = getNote(keyOf(p.name, p.state)) ? ' 📝' : '';
  const on = namedTechs(p, activeTechs(p));
  return (on.length ? techList(on) + ' — ' : '') + p.name + note;
}
// Permanent labels are placed greedily: techs first, each taking the first side of
// its pin (right, left, above, below) that does not cover a label already placed.
// A tech pin is always labeled, on its least-crowded side if every side is taken; a
// plain town (an orange pin included) that finds no room keeps a hover label instead.
const LABEL_SIDES = [
  { direction: 'right', offset: [8, 0], box: (pt, w, h) => [pt.x + 10, pt.y - h / 2, w, h] },
  { direction: 'left', offset: [-8, 0], box: (pt, w, h) => [pt.x - 10 - w, pt.y - h / 2, w, h] },
  { direction: 'top', offset: [0, -10], box: (pt, w, h) => [pt.x - w / 2, pt.y - 12 - h, w, h] },
  { direction: 'bottom', offset: [0, 10], box: (pt, w, h) => [pt.x - w / 2, pt.y + 12, w, h] },
];
const overlap = (a, b) => Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])) *
  Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
// Zoomed out to the whole state, the western techs sit a few pixels apart, so
// their labels drop the town name until there is room for it
const compactLabels = () => map.getZoom() < 8;
function labelText(p) {
  const on = namedTechs(p, activeTechs(p));
  if (on.length && state.techNames) return techList(on) + (compactLabels() ? '' : ' — ' + p.name);
  return p.name;
}
function renderPins() {
  const placed = [];
  const active = places.map(p => activeTechs(p).length);
  const outside = places.map(pinIsOrange);
  // Only techs a pin names get label priority: an orange pin is labeled like a plain town.
  // count orders the labels only; the pin and label colors come from outside[]
  const count = places.map((p, i) => (outside[i] ? 0 : active[i]));
  const order = places.map((p, i) => i).sort((a, b) => count[b] - count[a]);
  for (const i of order) {
    const p = places[i];
    const mk = pins[i];
    // The department filter decides which pins are orange, so the icon follows it
    mk.setIcon(pinIcon(outside[i], selectedKey === keyOf(p.name, p.state)));
    mk.setZIndexOffset(active[i] > 0 ? 500 : 0);
    if (mk.getTooltip()) mk.unbindTooltip();
    const label = pinLabel(p);
    let side = null;
    if (label) {
      const pt = map.latLngToContainerPoint([p.lat, p.lon]);
      const w = labelText(p).length * 6.8 + 20, h = 24;
      const crowding = LABEL_SIDES.map(sd => placed.reduce((sum, r) => sum + overlap(r, sd.box(pt, w, h)), 0));
      const best = crowding.indexOf(Math.min(...crowding));
      if (crowding[best] === 0 || count[i]) side = LABEL_SIDES[best];
      if (side) placed.push(side.box(pt, w, h));
    }
    if (side) {
      mk.bindTooltip(label, { permanent: true, direction: side.direction, offset: side.offset, className: outside[i] ? 'techlabel' : 'marketlabel', opacity: 0.97 });
    } else {
      mk.bindTooltip(esc(pinTitle(p)), { direction: 'top', offset: [0, -8], className: 'hover-tip' });
    }
  }
}
function addConnector(i, j, theme) {
  const a = places[i], b = places[j];
  const m = D.dispatch.meters[i][j], s = D.dispatch.seconds[i][j];
  const color = theme === 'staff' ? '#ffa63a' : theme === 'selected' ? '#ffcf3d' : '#55ccea';
  const line = L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
    pane: 'routes', color, weight: theme === 'selected' ? 5 : 2.7, opacity: 0.9, dashArray: theme === 'selected' ? null : '6 7',
  }).addTo(routeLayer);
  line.bindPopup('<b>' + esc(a.name) + ' → ' + esc(b.name) + '</b><br>' + miles(m) + ' mi · ' + duration(s) +
    '<br><small>Connector, not the road shape</small><br><a href="' + directions(a, b) + '" target="_blank" rel="noopener">Drive directions in Google Maps ↗</a>');
  L.tooltip({ permanent: true, direction: 'center', className: 'edge-label', interactive: false })
    .setLatLng([(a.lat + b.lat) / 2, (a.lon + b.lon) / 2]).setContent(miles(m) + ' mi · ' + duration(s)).addTo(routeLayer);
}
function renderRoutes() {
  routeLayer.clearLayers();
  if (!state.layers.dispatch || state.routeMode === 'none') return;
  const seen = new Set();
  const add = (i, j, theme) => {
    if (i === j) return;
    const k = Math.min(i, j) + '-' + Math.max(i, j);
    if (seen.has(k)) return;
    seen.add(k);
    addConnector(i, j, theme);
  };
  if (state.routeMode === 'selected') {
    const pi = selectedKey && placeIdxByKey.has(selectedKey) ? placeIdxByKey.get(selectedKey) : -1;
    if (pi >= 0) for (const e of nearest(pi, 3, false)) add(pi, e.j, 'selected');
  } else {
    const staff = state.routeMode === 'staff';
    for (let i = 0; i < places.length; i++) for (const e of nearest(i, staff ? 1 : state.routeCount, staff)) add(i, e.j, staff ? 'staff' : 'market');
  }
  // The connectors were just added on top of the driving route: put it back above them, casing first
  driveRouteLayer.eachLayer(l => l.bringToFront());
}
function updateEdgeLabelVisibility() {
  // Statewide, a label on every connector is a wall of text; they appear once
  // zoomed in, and always for the handful of lines the selected town draws
  map.getContainer().classList.toggle('hide-edge-labels', map.getZoom() < 9 && state.routeMode !== 'selected');
}
map.on('zoomend', () => { updateEdgeLabelVisibility(); if (state.layers.dispatch) renderPins(); });
function renderDispatch() {
  toggle(pinLayer, state.layers.dispatch);
  toggle(routeLayer, state.layers.dispatch);
  renderPins();
  renderRoutes();
  updateEdgeLabelVisibility();
}

// ---------- Staging ----------
// Dark enough for white flag text at AAA contrast (7:1)
const STAGING_COLORS = { generator: '#8a4702', outage: '#a7263b', warehouse: '#564baa' };
const FALLBACK_STAGING = ['#006358', '#6d4c41', '#ab1550', '#455a64'];
const stagingColor = (t, i) => STAGING_COLORS[t.toLowerCase()] || FALLBACK_STAGING[i % FALLBACK_STAGING.length];
const stagingLayer = L.layerGroup().addTo(map);
function renderStaging() {
  stagingLayer.clearLayers();
  const byPlace = new Map();
  D.staging.forEach((s, i) => {
    if (!state.stagingOn[s.type]) return;
    for (const pi of s.places) {
      if (!byPlace.has(pi)) byPlace.set(pi, []);
      byPlace.get(pi).push({ type: s.type, color: stagingColor(s.type, i) });
    }
  });
  for (const [pi, tags] of byPlace) {
    const p = places[pi];
    const html = '<div class="stage-flag-list">' + tags.map(t =>
      '<div class="stage-flag" style="background:' + t.color + '"><span class="stage-mini">' + esc(t.type.slice(0, 3).toUpperCase()) + '</span> ' + esc(t.type) + ' staging</div>').join('') + '</div>';
    L.marker([p.lat, p.lon], { icon: L.divIcon({ className: 'stage-anchor', html, iconSize: [0, 0], iconAnchor: [0, 0] }), interactive: false, keyboard: false, zIndexOffset: 1100 }).addTo(stagingLayer);
  }
}

// ---------- Basemap ----------
// Only Gray has a dark set of tiles; Satellite and Streets look the same in both themes
function basemapKey(choice, dark) { return choice === 'gray' && dark ? 'grayDark' : choice; }
function renderBasemap() {
  const active = basemapKey(state.basemap, effectiveTheme(themeMode, systemDark.matches) === 'dark');
  for (const [name, bm] of Object.entries(BASEMAPS)) {
    toggle(bm.base, name === active);
    if (bm.labels) toggle(bm.labels, name === active && state.placeLabels);
  }
}

// ---------- Driving route ----------
// The road line from the open town to the picked destination, from the OSRM server the build wrote into the
// payload: the page's one lookup at view time. syncDriveRoute() is the one place that decides what is drawn,
// and renderDriveTo() calls it on every way out
const ROUTE_TIMEOUT_MS = 15000;
const ROUTE_CREDIT = 'Route: OSRM, © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';
const driveRouteLayer = L.layerGroup().addTo(map);
// Lines that loaded, by request URL, for as long as the page is open. A failed lookup is never kept
const driveRoutes = new Map();
// The pair being shown: {url, from, to, points once loaded, fit, abort}, or null
let drive = null;
// The lookup's state, which renderDriveTo() puts under its answer
const driveStatus = el('div', 'drive-status');
driveStatus.setAttribute('role', 'status');
function routeUrl(base, a, b) {
  return base + '/route/v1/driving/' + a.lon + ',' + a.lat + ';' + b.lon + ',' + b.lat + '?overview=full&geometries=geojson';
}
// The road line of an OSRM route answer, as [lat, lon] pairs. Throws unless the answer is Ok and holds a
// line: anything else is a failed lookup, never a route with nothing in it
function routePoints(data) {
  const line = data && data.code === 'Ok' && data.routes && data.routes[0] && data.routes[0].geometry && data.routes[0].geometry.coordinates;
  if (!Array.isArray(line) || line.length < 2) throw new Error('No route line in the answer');
  return line.map(c => {
    if (!Array.isArray(c) || !Number.isFinite(c[0]) || !Number.isFinite(c[1])) throw new Error('Bad point in the route line');
    return [c[1], c[0]];
  });
}
function showDriveStatus(text, retry) {
  driveStatus.replaceChildren();
  if (!text) return;
  driveStatus.append(el('span', '', text));
  if (!retry) return;
  const btn = el('button', 'action secondary', 'Retry');
  btn.type = 'button';
  btn.addEventListener('click', retry);
  driveStatus.append(btn);
}
// from and to are towns ({lat, lon}), or null for no line. The pair already shown is left alone, so a redraw
// of the card never asks again
function syncDriveRoute(from, to) {
  const url = from && to ? routeUrl(D.osrmUrl, from, to) : null;
  if (url === (drive ? drive.url : null)) return;
  if (drive && drive.abort) drive.abort.abort();
  const drawn = Boolean(drive && drive.points);
  driveRouteLayer.clearLayers();
  drive = url ? { url, from, to } : null;
  showDriveStatus('');
  if (drawn) renderLegend();
  if (!drive) return;
  if (driveRoutes.has(url)) drawDriveRoute(driveRoutes.get(url));
  else loadDriveRoute();
}
async function loadDriveRoute() {
  const want = drive;
  const abort = new AbortController();
  want.abort = abort;
  const timer = setTimeout(() => abort.abort(), ROUTE_TIMEOUT_MS);
  showDriveStatus('Loading route…');
  try {
    const res = await fetch(routeUrl(D.osrmUrl, want.from, want.to), { signal: abort.signal, credentials: 'omit', referrerPolicy: 'no-referrer' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const points = routePoints(await res.json());
    // A late answer for a pair no longer shown is dropped
    if (drive !== want) return;
    driveRoutes.set(want.url, points);
    showDriveStatus('');
    drawDriveRoute(points);
  } catch (e) {
    if (drive === want) showDriveStatus("Couldn't load the route line.", loadDriveRoute);
  } finally {
    clearTimeout(timer);
  }
}
function drawDriveRoute(points) {
  drive.points = points;
  const style = { pane: 'routes', interactive: false, opacity: 1 };
  // A wider white casing under the magenta keeps it apart from the straight connectors
  L.polyline(points, { ...style, color: '#fff', weight: 9 }).addTo(driveRouteLayer);
  L.polyline(points, { ...style, color: '#d4007a', weight: 5, attribution: ROUTE_CREDIT }).addTo(driveRouteLayer);
  renderLegend();
  fitDriveRoute();
}
// Zooms to the line once, and only for a destination the viewer just picked
function fitDriveRoute() {
  if (!drive || !drive.fit || !drive.points) return;
  drive.fit = false;
  map.fitBounds(L.latLngBounds(drive.points), { padding: [20, 20] });
}
function fitPickedRoute() {
  if (drive) drive.fit = true;
  fitDriveRoute();
}

// ---------- Selection ----------
const highlight = L.circleMarker([0, 0], { pane: 'highlight', radius: 14, color: '#ffcf3d', weight: 4, fill: false, interactive: false });
// fromSearch is true only for a click on a result in the main town search: that keeps the query
// (so other results can be tried) and redraws the list so the picked row shows .active. Any other
// way in (a pin, a region, a closest-town or tech row, the drive-time answer) empties the search
function select(key, fly, fromSearch) {
  selectedKey = key;
  if (!fromSearch) $('#townFilter').value = '';
  renderDirectory();
  const t = townInfo(key);
  highlight.setLatLng([t.lat, t.lon]);
  // The ring clears a big dot; a tech's home town with no dot keeps the plain ring
  highlight.setRadius(t.city ? Math.max(14, dotRadius(t.city.customers) + 6) : 14);
  if (!map.hasLayer(highlight)) highlight.addTo(map);
  if (fly) map.flyTo([t.lat, t.lon], Math.max(map.getZoom(), 10), { duration: 0.5 });
  renderCard();
  renderPins();
  if (state.routeMode === 'selected') renderRoutes();
  updateEdgeLabelVisibility();
  $('#selectedSection').hidden = false;
  // On the phone's short bottom sheet the destination and the card header must stay in view: scroll to
  // the first of them that is shown (its heading names the town), not past the search results
  const first = window.matchMedia('(max-width: 850px)').matches
    ? [$('#driveToSection'), $('#selectedSection')].find(x => !x.hidden) : null;
  $('.sidebar').scrollTo({ top: first ? first.offsetTop : 0, behavior: 'smooth' });
}
function clearSelection() {
  selectedKey = null;
  if (map.hasLayer(highlight)) map.removeLayer(highlight);
  $('#selectedSection').hidden = true;
  renderDriveTo();
  renderPins();
  if (state.routeMode === 'selected') renderRoutes();
}

function fact(value, label) {
  const f = el('div', 'fact');
  f.append(el('b', '', value), el('small', '', label));
  return f;
}
function rowEntry(rank, t, e) {
  const row = el('button', 'rowentry');
  row.type = 'button';
  const num = el('div', 'num', String(rank));
  const detail = el('div', 'detail');
  const dest = places[e.j];
  const destTechs = activeTechs(dest);
  detail.append(el('b', '', dest.name),
    el('small', '', destTechs.length ? 'Tech: ' + techList(destTechs) : 'Dispatch town'));
  const val = el('div', 'value');
  val.append(el('b', '', miles(e.m) + ' mi'), el('small', '', duration(e.s)));
  val.append(routeLink(t, dest));
  row.append(num, detail, val);
  row.addEventListener('click', () => select(keyOf(dest.name, dest.state), true));
  return row;
}
function routeLink(from, to) {
  const a = el('a', '', 'Google route ↗');
  a.href = directions(from, to); a.target = '_blank'; a.rel = 'noopener';
  a.addEventListener('click', ev => ev.stopPropagation());
  return a;
}
// Drive time from a tech's home place p to the open town: the matrix for a dispatch town,
// the tech table for one outside it. null when the payload has neither
function timeFromPlace(p, t) {
  if (t.pi >= 0) return { m: D.dispatch.meters[p][t.pi], s: D.dispatch.seconds[p][t.pi] };
  const col = t.city ? toCityCol.get(t.city.id) : undefined;
  const row = techRowOfPlace.get(p);
  if (col === undefined || row === undefined) return null;
  return { m: D.dispatch.toCity.meters[row][col], s: D.dispatch.toCity.seconds[row][col] };
}
// "3 closest techs": every active tech, timed from their home town (or region hub) to this town
function closestTechsSection(t) {
  const rows = [];
  for (const tech of techs.filter(techOn)) {
    const time = timeFromPlace(tech.place, t);
    if (!time) return null;
    rows.push({ tech, m: time.m, s: time.s, here: tech.place === t.pi });
  }
  const wrap = el('div');
  wrap.append(el('div', 'field-label', 'Closest techs'));
  if (!rows.length) {
    wrap.append(el('p', 'route-note', 'No techs in the selected departments.'));
    return wrap;
  }
  closestTechs(rows).forEach((r, i) => {
    const home = places[r.tech.place];
    const row = el('button', 'rowentry');
    row.type = 'button';
    const detail = el('div', 'detail');
    detail.append(el('b', '', r.tech.name), el('small', '', [
      r.tech.departments.join(', ') || 'No department',
      r.tech.basis === 'region' ? home.name + ' (region hub)' : home.name,
    ].join(' · ')));
    const val = el('div', 'value');
    val.append(el('b', '', r.here ? 'Here' : miles(r.m) + ' mi'), el('small', '', r.here ? 'Based in this town' : duration(r.s)));
    if (!r.here) val.append(routeLink(home, t));
    row.append(el('div', 'num tech', String(i + 1)), detail, val);
    row.addEventListener('click', () => select(keyOf(home.name, home.state), true));
    wrap.append(row);
  });
  return wrap;
}
// "Drive time to…": a search over the dispatch towns, and the one answer picked from it. It sits under
// the town search, outside the card: built once here, and renderDriveTo() redraws only the answer, so a
// department change (which re-renders the card) never wipes what is being typed
let driveToFor = null;
function driveToSection() {
  const wrap = $('#driveTo');
  const input = el('input', 'select');
  input.id = 'driveToSearch';
  input.type = 'search';
  input.placeholder = 'Search dispatch towns';
  input.autocomplete = 'off';
  const list = el('div', 'suggest');
  list.id = 'driveToSuggest';
  const pick = j => {
    driveToKey = keyOf(places[j].name, places[j].state);
    input.value = '';
    list.replaceChildren();
    renderDriveTo();
    fitPickedRoute();
  };
  const hits = () => selectedKey ? matchPlaces(places, input.value, townInfo(selectedKey).pi) : [];
  input.addEventListener('input', () => {
    list.replaceChildren();
    for (const j of hits()) {
      const btn = el('button', 'town');
      btn.type = 'button';
      btn.append(el('span', '', places[j].name + ', ' + places[j].state));
      btn.addEventListener('click', () => pick(j));
      list.append(btn);
    }
    if (input.value.trim() && !list.children.length) list.append(el('div', 'more', 'No matches.'));
  });
  input.addEventListener('keydown', ev => {
    if (ev.key === 'Enter') {
      const first = hits()[0];
      if (first !== undefined) { ev.preventDefault(); pick(first); }
    } else if (ev.key === 'Escape') {
      input.value = '';
      list.replaceChildren();
    }
  });
  const result = el('div');
  result.id = 'driveToResult';
  wrap.append(input, list, result);
}
function renderDriveTo() {
  const section = $('#driveToSection');
  const t = selectedKey ? townInfo(selectedKey) : null;
  section.hidden = !(t && t.pi >= 0);
  $('#driveToResult').replaceChildren();
  // A different town (or none) starts with an empty search; the same town keeps what was typed
  if (section.hidden || driveToFor !== selectedKey) {
    $('#driveToSearch').value = '';
    $('#driveToSuggest').replaceChildren();
  }
  driveToFor = section.hidden ? null : selectedKey;
  if (section.hidden) { syncDriveRoute(null, null); return; }
  $('#driveToFrom').textContent = t.name + ', ' + t.state;
  const j = driveToKey !== null && placeIdxByKey.has(driveToKey) ? placeIdxByKey.get(driveToKey) : -1;
  if (j < 0) { syncDriveRoute(null, null); return; }
  const row = el('div', 'driveto-result');
  if (j === t.pi) {
    row.append(el('p', 'route-note', 'Same town: ' + places[j].name + ', ' + places[j].state + '.'));
  } else {
    row.append(rowEntry('→', t, { j, m: D.dispatch.meters[t.pi][j], s: D.dispatch.seconds[t.pi][j] }));
  }
  const clear = el('button', 'clear', '✕');
  clear.type = 'button';
  clear.title = 'Clear this destination';
  clear.setAttribute('aria-label', 'Clear the drive-time destination');
  clear.addEventListener('click', () => { driveToKey = null; renderDriveTo(); });
  row.append(clear);
  $('#driveToResult').append(row);
  // The start town itself has no route to draw
  if (j === t.pi) { syncDriveRoute(null, null); return; }
  syncDriveRoute(t, places[j]);
  $('#driveToResult').append(driveStatus);
}
driveToSection();
function renderCard() {
  const box = $('#selectedCard');
  box.replaceChildren();
  if (!selectedKey) return;
  const t = townInfo(selectedKey);
  const c = t.city;
  box.append(el('h2', 'card-title', t.name + ', ' + t.state));
  const sub = el('p', 'card-sub');
  const where = c ? [c.county ? c.county + ' County' : null, c.regioned ? c.region : 'No region', c.zone].filter(Boolean).join(' · ')
    : 'Tech home town, outside the service area';
  sub.append(document.createTextNode(where));
  box.append(sub);

  if (c) {
    const facts = el('div', 'facts');
    facts.append(fact(fmt(c.customers), 'Customers'), fact(fmt(c.active), 'Active addresses'), fact(fmt(c.tasks), 'Tasks, 6 months'), fact(c.mix || '—', 'Service mix'));
    if (c.residential !== null && c.business !== null) facts.append(fact(fmt(c.residential), 'Residential'), fact(fmt(c.business), 'Business'));
    box.append(facts);
  }

  if (t.techs.length) {
    box.append(el('div', 'field-label', 'Techs based here'));
    const list = el('div', 'tech-list');
    for (const tech of t.techs) {
      const row = el('div', 'tech-row' + (techOn(tech) ? '' : ' off'));
      row.append(el('b', '', tech.name));
      const bits = [tech.departments.join(', ') || 'No department', tech.region];
      if (tech.basis === 'region') bits.push('at region hub');
      row.append(el('small', '', bits.filter(Boolean).join(' · ')));
      list.append(row);
    }
    box.append(list);
  }

  if (t.pi >= 0) {
    box.append(el('div', 'field-label', 'Closest towns'));
    nearest(t.pi, 3, false).forEach((e, i) => box.append(rowEntry(i + 1, t, e)));
  }
  const closest = closestTechsSection(t);
  if (closest) box.append(closest);
  if (t.pi < 0) {
    box.append(el('p', 'route-note', 'No drive times for towns without a region.'));
  }

  const links = el('div', 'btnrow');
  links.style.marginTop = '10px';
  const g = el('a', 'action secondary', 'Open in Google Maps ↗');
  g.href = mapsPlace(t); g.target = '_blank'; g.rel = 'noopener';
  links.append(g);
  box.append(links);

  const label = el('label', 'field-label', 'Notes for this town');
  label.htmlFor = 'townNotes';
  label.style.display = 'block';
  const area = el('textarea');
  area.id = 'townNotes';
  area.placeholder = 'Add a note (no passwords)';
  area.value = getNote(selectedKey);
  const saveState = el('div', 'save-state', 'Saved automatically in this browser.');
  area.addEventListener('input', () => {
    if (area.value) notes[selectedKey] = area.value; else delete notes[selectedKey];
    saveState.textContent = writeStore(NOTES_KEY, notes) ? 'Saved' : 'Could not save in this browser. Export the notes to keep them.';
  });
  box.append(label, area, saveState);
  renderDriveTo();
}

// ---------- Search ----------
const searchIndex = allKeys.map(key => {
  const t = townInfo(key);
  const c = t.city;
  return { key, t, text: [t.name, t.state, t.techs.map(x => x.name + ' ' + (x.id || '')).join(' '), c ? c.region : '', c && c.zone ? c.zone : ''].join(' ').toLowerCase() };
});
// The search's hit list, in the order its rows show: renderDirectory() draws it and Enter opens its first
function directoryHits(q) {
  if (!q) return [];
  return searchIndex.filter(s => s.text.includes(q) || getNote(s.key).toLowerCase().includes(q))
    .sort((a, b) => Number(b.t.techs.length > 0) - Number(a.t.techs.length > 0) || a.t.name.localeCompare(b.t.name));
}
function renderDirectory() {
  const q = $('#townFilter').value.trim().toLowerCase();
  const box = $('#directory');
  box.replaceChildren();
  if (!q) return;
  const hits = directoryHits(q);
  for (const s of hits.slice(0, 30)) {
    const btn = el('button', 'town' + (s.key === selectedKey ? ' active' : ''));
    btn.type = 'button';
    btn.append(el('i', 'dot' + (s.t.place && pinIsOrange(s.t.place) ? ' tech' : '')),
      el('span', '', s.t.name + ', ' + s.t.state + (getNote(s.key) ? ' 📝' : '')));
    btn.addEventListener('click', () => select(s.key, true, true));
    box.append(btn);
  }
  if (hits.length > 30) box.append(el('div', 'more', (hits.length - 30) + ' more'));
  if (!hits.length) box.append(el('div', 'more', 'No matches.'));
}
$('#townFilter').addEventListener('input', renderDirectory);
// Like the drive-time search: Enter opens the first result shown (as a search-result pick, so the query
// stays), Escape clears the box and the list
$('#townFilter').addEventListener('keydown', ev => {
  if (ev.key === 'Enter') {
    const first = directoryHits($('#townFilter').value.trim().toLowerCase())[0];
    if (first !== undefined) { ev.preventDefault(); select(first.key, true, true); }
  } else if (ev.key === 'Escape') {
    $('#townFilter').value = '';
    renderDirectory();
  }
});

// ---------- Sidebar controls ----------
function swatchToggle(color, title, hint, checked, onChange, letter) {
  const label = el('label', 'swatch-toggle');
  label.style.setProperty('--stage', color);
  const sw = el('span', 'swatch', letter || '');
  sw.setAttribute('aria-hidden', 'true');
  const text = el('span');
  text.append(el('b', '', title));
  if (hint) text.append(el('small', '', hint));
  const input = el('input');
  input.type = 'checkbox';
  input.setAttribute('role', 'switch');
  input.checked = checked;
  input.setAttribute('aria-label', title);
  input.addEventListener('change', () => onChange(input.checked));
  label.append(sw, text, input);
  return { label, input };
}
const zoneInputs = new Map();
for (const f of D.zones.features) {
  const p = f.properties;
  const { label, input } = swatchToggle(p.color, p.label, zoneCityCount(p.label) + ' towns', state.zonesOn[p.label], on => { state.zonesOn[p.label] = on; update(); });
  zoneInputs.set(p.label, input);
  $('#zoneToggles').append(label);
}
const regionInputs = new Map();
for (const r of D.regions) {
  const n = cities.filter(c => c.region === r.name).length;
  const { label, input } = swatchToggle(r.color, r.name, n + (n === 1 ? ' town' : ' towns'), state.regionsOn[r.name], on => { state.regionsOn[r.name] = on; update(); });
  regionInputs.set(r.name, input);
  $('#regionToggles').append(label);
}
const stagingInputs = new Map();
D.staging.forEach((s, i) => {
  const where = s.places.map(pi => places[pi].name).join(' · ');
  const { label, input } = swatchToggle(stagingColor(s.type, i), s.type + ' staging', where, state.stagingOn[s.type], on => { state.stagingOn[s.type] = on; update(); }, s.type[0].toUpperCase());
  stagingInputs.set(s.type, input);
  $('#stagingToggles').append(label);
});
if (!D.staging.length) $('#stagingSection').hidden = true;

D.buckets.forEach((b, i) => {
  const n = cities.filter(c => bucketIndex(c.customers) === i).length;
  const btn = el('button');
  btn.type = 'button';
  btn.append(document.createTextNode(b.label), el('small', '', n + ' towns'));
  btn.addEventListener('click', () => { state.buckets[i] = !state.buckets[i]; update(); });
  $('#bucketButtons').append(btn);
});
for (const t of D.serviceTypes) {
  const n = cities.filter(c => c.mixKey === t.key).length;
  const btn = el('button');
  btn.type = 'button';
  btn.dataset.value = t.key;
  btn.append(document.createTextNode(t.label), el('small', '', n + ' towns'));
  btn.addEventListener('click', () => { state.mix[t.key] = !state.mix[t.key]; update(); });
  $('#mixButtons').append(btn);
}

for (const d of D.departments) {
  const n = techs.filter(t => t.departments.includes(d)).length;
  const btn = el('button');
  btn.type = 'button';
  btn.dataset.value = d;
  btn.append(document.createTextNode(d), el('small', '', n + (n === 1 ? ' tech' : ' techs')));
  // The open card's closest techs and the search swatches depend on the department filter too
  btn.addEventListener('click', () => { state.depts[d] = !state.depts[d]; update(); renderCard(); renderDirectory(); });
  $('#deptButtons').append(btn);
}
if (!D.departments.length) $('#deptSection').hidden = true;
if (D.dispatch.unplaced.length) {
  $('#unplacedNote').hidden = false;
  $('#unplacedNote').textContent = 'Not on the map (no town and no known region in the tech export): ' + D.dispatch.unplaced.join(', ') + '.';
}

for (const name of Object.keys(state.layers)) {
  $('#layer-' + name).addEventListener('change', e => { state.layers[name] = e.target.checked; update(); });
}
$('#zoneLabels').addEventListener('change', e => { state.zoneLabels = e.target.checked; update(); });
$('#showTechNames').addEventListener('change', e => { state.techNames = e.target.checked; update(); });
$('#showTownNames').addEventListener('change', e => { state.townNames = e.target.checked; update(); });
$('#placeLabels').addEventListener('change', e => { state.placeLabels = e.target.checked; update(); });
$('#count').addEventListener('change', e => { state.routeCount = Number(e.target.value); update(); });
document.querySelectorAll('#zoneOpacity button').forEach(b => b.addEventListener('click', () => { state.zoneOpacity = b.dataset.value; update(); }));
document.querySelectorAll('#basemapButtons button').forEach(b => b.addEventListener('click', () => { state.basemap = b.dataset.value; update(); }));
document.querySelectorAll('#modeButtons button').forEach(b => b.addEventListener('click', () => {
  state.routeMode = b.dataset.mode;
  if (state.routeMode !== 'none') state.layers.dispatch = true;
  update();
}));
document.querySelectorAll('[data-all]').forEach(b => b.addEventListener('click', () => {
  const on = b.dataset.on === '1';
  const target = { zones: state.zonesOn, regions: state.regionsOn, staging: state.stagingOn }[b.dataset.all];
  for (const k of Object.keys(target)) target[k] = on;
  update();
}));
$('#clearSelection').addEventListener('click', clearSelection);

// Presets only flip the master switches; every option underneath is left as it was
const PRESETS = {
  territory: { zones: true, outlines: true, dots: false, dispatch: false },
  coverage: { zones: true, outlines: false, dots: true, dispatch: false },
  dispatch: { zones: true, outlines: false, dots: false, dispatch: true },
};
document.querySelectorAll('[data-preset]').forEach(b => b.addEventListener('click', () => {
  Object.assign(state.layers, PRESETS[b.dataset.preset]);
  update();
}));

function setSeg(sel, isActive) {
  document.querySelectorAll(sel + ' button').forEach((b, i) => {
    const on = isActive(b, i);
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
}
function renderControls() {
  for (const name of Object.keys(state.layers)) {
    $('#layer-' + name).checked = state.layers[name];
    document.querySelector('.layer[data-layer="' + name + '"]').classList.toggle('off', !state.layers[name]);
  }
  for (const [k, input] of zoneInputs) input.checked = state.zonesOn[k];
  for (const [k, input] of regionInputs) input.checked = state.regionsOn[k];
  for (const [k, input] of stagingInputs) input.checked = state.stagingOn[k];
  $('#zoneLabels').checked = state.zoneLabels;
  $('#showTechNames').checked = state.techNames;
  $('#showTownNames').checked = state.townNames;
  $('#placeLabels').checked = state.placeLabels;
  $('#placeLabels').disabled = !BASEMAPS[state.basemap].labels;
  $('#count').value = String(state.routeCount);
  $('#count').disabled = state.routeMode !== 'neighbors';
  setSeg('#zoneOpacity', b => b.dataset.value === state.zoneOpacity);
  setSeg('#basemapButtons', b => b.dataset.value === state.basemap);
  setSeg('#modeButtons', b => b.dataset.mode === state.routeMode);
  setSeg('#bucketButtons', (b, i) => state.buckets[i]);
  setSeg('#mixButtons', b => state.mix[b.dataset.value]);
  setSeg('#deptButtons', b => state.depts[b.dataset.value]);
  for (const [name, preset] of Object.entries(PRESETS)) {
    const match = Object.entries(preset).every(([k, v]) => state.layers[k] === v);
    document.querySelector('[data-preset="' + name + '"]').classList.toggle('active', match);
  }

  const visibleZones = zoneNames.filter(z => state.zonesOn[z]).length;
  const filtered = cities.filter(cityPasses);
  const techCount = techs.filter(techOn).length;
  $('#zonesHint').textContent = visibleZones + ' of ' + zoneNames.length + ' zones';
  $('#outlinesHint').textContent = D.outlines.features.filter(f => cityPasses(cities[f.properties.city])).length + ' of ' + D.outlines.features.length + ' towns';
  $('#dotsHint').textContent = filtered.length + ' of ' + cities.length + ' towns';
  $('#dispatchHint').textContent = places.length + ' towns, ' + techCount + ' techs';
  // The Streets tiles carry their own place names, so the switch has nothing to do there
  $('#placeLabels').closest('label').title = BASEMAPS[state.basemap].labels ? '' : 'Streets already shows place names';
}

function renderLegend() {
  const box = $('#legend');
  box.replaceChildren();
  const item = (cls, text, style = {}) => {
    const swatch = el('i', cls);
    Object.assign(swatch.style, style);
    const s = el('span');
    s.append(swatch, document.createTextNode(text));
    box.append(s);
  };
  if (state.layers.zones) for (const f of D.zones.features) if (state.zonesOn[f.properties.label]) item('sw', f.properties.label, { background: f.properties.color });
  if (state.layers.dots || state.layers.outlines) item('sw', 'Town colors = region', { background: 'linear-gradient(90deg,#1f77b4,#e6550d,#2ca02c)' });
  if (state.layers.dots) item('sw', 'No region', { background: '#9e9e9e', borderRadius: '50%' });
  if (state.layers.dispatch) {
    item('dot tech', 'Tech home outside the service area');
    item('dot', 'Dispatch town');
    if (state.routeMode === 'neighbors') item('ln', 'Closest town');
    if (state.routeMode === 'staff') item('ln staff', 'Nearest tech');
    if (state.routeMode === 'selected') item('ln', 'Selected town\'s closest', { borderTop: '4px solid #ffcf3d' });
  }
  // The picked destination's line shows whichever layers are on
  if (drive && drive.points) item('ln drive', 'Driving route');
}

// ---------- Notes export / import ----------
// A cell starting with = + - @ (or a tab or CR) is a formula to Excel and its kin,
// and notes can arrive from anyone's import, so those get a leading apostrophe.
// Apostrophes already in front of such a cell get one more, so the import can
// always take exactly one away and every note survives the round trip unchanged.
const FORMULA_LEAD = /^'*[=+\-@\t\r]/;
function guardFormula(s) { return FORMULA_LEAD.test(s) ? "'" + s : s; }
function unguardFormula(s) { return s.startsWith("'") && FORMULA_LEAD.test(s.slice(1)) ? s.slice(1) : s; }
function escapeCSV(v) {
  const s = guardFormula(String(v ?? ''));
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}
function csvParse(s) {
  const rows = []; let fields = [], cur = '', quoted = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '"') { if (quoted && s[i + 1] === '"') { cur += '"'; i++; } else quoted = !quoted; }
    else if (ch === ',' && !quoted) { fields.push(cur); cur = ''; }
    else if ((ch === '\n' || ch === '\r') && !quoted) {
      if (ch === '\r' && s[i + 1] === '\n') i++;
      fields.push(cur); cur = '';
      if (fields.some(v => v.trim() !== '')) rows.push(fields);
      fields = [];
    } else cur += ch;
  }
  if (quoted) throw new Error('Unclosed quote in CSV');
  fields.push(cur);
  if (fields.some(v => v.trim() !== '')) rows.push(fields);
  return rows;
}
// Merges a parsed notes CSV (header row first) into updates for the given town keys ("Name|ST").
// A blank or missing Notes cell is skipped, so it never erases a saved note. A name with no state
// that matches more than one key is skipped and reported, not guessed.
function importNotes(table, keys) {
  if (!table.length) throw new Error('Expected Town and Notes columns');
  const head = table[0].map(h => h.trim().toLowerCase());
  // "Market" is the column the old dispatch map exported, so its backups import too
  const ti = head.indexOf('town') >= 0 ? head.indexOf('town') : head.indexOf('market');
  const si = head.indexOf('state'), ni = head.indexOf('notes');
  if (ti < 0 || ni < 0) throw new Error('Expected Town and Notes columns');
  const updates = {}, ambiguous = [];
  let imported = 0, skippedBlank = 0;
  for (const cells of table.slice(1)) {
    const raw = String(cells[ni] ?? '');
    if (!raw.trim()) { skippedBlank++; continue; }
    const shown = String(cells[ti] || '').trim();
    const name = shown.toLowerCase();
    const st = si >= 0 ? String(cells[si] || '').trim().toUpperCase() : '';
    const hits = keys.filter(k => { const [n, s] = k.split('|'); return n.toLowerCase() === name && (!st || s === st); });
    if (hits.length > 1) {
      if (!ambiguous.some(a => a.toLowerCase() === name)) ambiguous.push(shown);
      continue;
    }
    if (hits.length === 1) { updates[hits[0]] = unguardFormula(raw); imported++; }
  }
  return { updates, imported, skippedBlank, ambiguous };
}
function download(text, name) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv;charset=utf-8' }));
  const a = el('a'); a.href = url; a.download = name;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('#notesExport').addEventListener('click', () => {
  const rows = [['Town', 'State', 'Technician', 'Notes']];
  for (const key of Object.keys(notes).sort()) {
    if (!getNote(key) || !allKeys.includes(key)) continue;
    const t = townInfo(key);
    rows.push([t.name, t.state, t.techs.map(x => x.name).join(', '), getNote(key)]);
  }
  download('\uFEFF' + rows.map(r => r.map(escapeCSV).join(',')).join('\r\n'), 'Town_Notes.csv');
});
$('#notesImportBtn').addEventListener('click', () => $('#notesImportInput').click());
$('#notesImportInput').addEventListener('change', async e => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  try {
    const { updates, imported, skippedBlank, ambiguous } = importNotes(csvParse((await f.text()).replace(/^\uFEFF/, '')), allKeys);
    Object.assign(notes, updates);
    writeStore(NOTES_KEY, notes);
    renderCard();
    renderPins();
    renderDirectory();
    // CSV text goes into the alert as plain text, never into markup
    let msg = 'Imported notes for ' + imported + ' towns.';
    if (skippedBlank) msg += '\nSkipped ' + skippedBlank + ' rows with a blank Notes cell.';
    if (ambiguous.length) msg += '\nAdd a State column for: ' + ambiguous.join(', ');
    alert(msg);
  } catch (err) {
    alert('Could not import notes: ' + err.message);
  } finally {
    e.target.value = '';
  }
});

// ---------- Collapsible sidebar sections ----------
// Which sections start collapsed: the saved ids that name a real section. Anything else in the
// saved value (a non-array, non-strings, ids from an older page) is ignored
function collapsedSet(saved, ids) {
  if (!Array.isArray(saved)) return [];
  return [...new Set(saved.filter(id => typeof id === 'string' && ids.includes(id)))];
}
const collapseSections = [...document.querySelectorAll('.section .collapse-btn')].map(b => b.closest('.section'));
// Collapse is a sidebar view setting, not a layer switch: nothing here touches state or redraws the map
function setCollapsed(section, collapsed) {
  const btn = section.querySelector('.collapse-btn');
  section.classList.toggle('collapsed', collapsed);
  btn.setAttribute('aria-expanded', String(!collapsed));
  btn.setAttribute('aria-label', (collapsed ? 'Expand ' : 'Collapse ') + btn.dataset.name);
}
function toggleCollapsed(section) {
  setCollapsed(section, !section.classList.contains('collapsed'));
  writeStore(COLLAPSE_KEY, collapseSections.filter(s => s.classList.contains('collapsed')).map(s => s.id));
}
for (const id of collapsedSet(readStore(COLLAPSE_KEY), collapseSections.map(s => s.id))) setCollapsed($('#' + id), true);
collapseSections.forEach(section => section.querySelector('.collapse-btn').addEventListener('click', () => toggleCollapsed(section)));

// ---------- Theme ----------
// Auto follows the system; Dark and Light force one (the button only offers light and dark). Stored text is
// untrusted, so only these three are accepted
const THEMES = ['auto', 'dark', 'light'];
function themeFrom(saved) { return THEMES.includes(saved) ? saved : 'auto'; }
function effectiveTheme(mode, systemDark) { return themeFrom(mode) === 'auto' ? (systemDark ? 'dark' : 'light') : themeFrom(mode); }
// A click flips the page to the other theme. When that is the system's own theme the choice is cleared (auto), so
// the page goes back to following the system and there is no separate Auto state to land on
function toggleTheme(mode, systemDark) {
  const target = effectiveTheme(mode, systemDark) === 'dark' ? 'light' : 'dark';
  return target === (systemDark ? 'dark' : 'light') ? 'auto' : target;
}
// The theme is a viewer preference like notes and the collapsed sections: it is not in DEFAULTS, so the
// reset leaves it alone
let themeMode = themeFrom(readStore(THEME_KEY));
const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
function applyTheme() {
  if (themeMode === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = themeMode;
  const btn = $('#themeToggle');
  const shown = effectiveTheme(themeMode, systemDark.matches);
  const label = shown === 'dark' ? 'Switch to light mode' : 'Switch to dark mode';
  btn.dataset.mode = shown;
  btn.setAttribute('aria-label', label);
  btn.title = label;
  renderBasemap();
}
$('#themeToggle').addEventListener('click', () => {
  themeMode = toggleTheme(themeMode, systemDark.matches);
  writeStore(THEME_KEY, themeMode);
  applyTheme();
});
// In auto the system's own switch (an OS schedule, say) flips the page, so the icon and the gray tiles follow it
if (systemDark.addEventListener) systemDark.addEventListener('change', applyTheme);

// ---------- Wiring ----------
function update() {
  renderBasemap();
  renderZones();
  renderOutlines();
  renderDots();
  renderDispatch();
  renderStaging();
  renderControls();
  renderLegend();
  persist();
}
// The logo resets the map: every switch, filter and option back to its default, the open town, the
// drive-time destination and the searches closed, and the starting view. What the viewer wrote and how
// they arranged the sidebar (collapsed sections) are theirs, so they stay
function resetMap() {
  for (const k of Object.keys(DEFAULTS)) state[k] = structuredClone(DEFAULTS[k]);
  driveToKey = null;
  clearSelection();
  $('#townFilter').value = '';
  renderDirectory();
  update();
  map.fitBounds(startBounds, { padding: [20, 20] });
  $('.sidebar').scrollTo({ top: 0 });
}
$('#resetMap').addEventListener('click', resetMap);
$('#title').textContent = D.title;
$('#updated').textContent = 'Updated ' + D.builtAt;
applyTheme();
update();
