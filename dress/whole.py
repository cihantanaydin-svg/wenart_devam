"""The whole building furnished by itself. What the architect drew or a project laid out by hand stays where it is; an equal room takes the same furniture, turned or mirrored; every other room gets a layout by the rule of its use,
the way an interior architect works: beds with their head at a quiet wall, the sofa opposite the television, wardrobes and shelves on closed walls, doors open, ways 80 cm. No random number: the same places in all styles.
    python3 -m dress.whole <project>          prints the different rooms and floors, draws every floor with its furniture: <work>/whole_<floor>.png
    python3 -m dress.whole <project> dry [style,style] [room,room]      builds all furniture without cloth and tests it (dress/check.py); cloth instead of dry: with it, slow"""
from __future__ import annotations
import copy, hashlib, itertools, json, math, os, pickle, re, sys, time
from dataclasses import dataclass, field, replace
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep
from clay.solid import polys
from . import tags
from .comfort import turned
from .layout import Item

STYLES = ("scandinavian", "japandi", "modern_minimal", "mediterranean", "classic", "industrial")
WORD = dict(living="living", dining="dining", kitchen="kitchen", bath="bathroom", bed="bedroom", dressing="dressing", hall="hall", stairs="stairs", laundry="laundry", garage="garage", office="study", shop="shop", balcony="balcony", store="store", studio="studio", play="playroom", meeting="meeting", technical="technical", lift="lift", shaft="shaft", room="room")
OUT = ("lift", "shaft", "balcony")                                # no picture, no furniture
PUBLIC = ("stairs", "lift", "shaft", "shop", "store", "garage", "technical")          # these part one flat from the next


@dataclass
class Different:
    """one really different room of the building"""
    name: str               # for files: second_kitchen, attic_living, basement_store2
    key: str                # the room that is shown: it lies on a floor that is furnished (floors)
    keys: list              # all rooms equal to it, itself first
    kind: str               # what the kit calls its use (site["kinds"])
    area: float
    storey: str


@dataclass
class Floor:
    """one really different floor. As a list it is the names of its storeys, the shown one first"""
    name: str
    storey: str             # the storey that is furnished and shown
    storeys: list           # all storeys that look like it, the shown one first
    z0: float
    z1: float
    keys: list = field(default_factory=list)          # the rooms of the shown storey

    def __iter__(self): return iter(self.storeys)


# ------------------------------------------------------------------ the building as its furnisher sees it
class House:
    """rooms, openings and obstacles of the group that is shown; found once for each site"""
    def __init__(self, site, S):
        from .furnish import Furnish
        self.site, self.S = site, S; self.F = Furnish(site, S.MAIN, [], dict(stuff={}, pieces={}, decor={})); self.rooms = self.F.rooms; self.gap = self.F.gap; self.K = site["kinds"]; self._solid = {}; self._low = {}; self._drawn = None
        self.storeys = list(dict.fromkeys(r.storey for r in self.rooms.values()))

    def solid(self, r):
        """what stands in a room already and where its floor is open: (stairs and guards, holes, the floor before the first and after the last step of a stair)"""
        if r.key not in self._solid:
            f = r.area.buffer(-.02); P = [p for p in self.F.parts if p.kind in ("stair", "guard", "equipment", "furniture", "timber")]; at = lambda P, h: tags.cut_at(P, r.z0 + h) & f; up = unary_union([at(P, h) for h in (.10, .35, .60, .95, 1.3, 1.6, 1.85)]).buffer(.02); under = tags.cut_at([p for p in self.F.parts if p.kind in ("slab", "beam", "wall", "column", "paving", "stair")], r.z0 - .03)
            hole = unary_union([q for q in polys(r.area.buffer(-.05) - under.buffer(.01)) if q.area > .15]); hole = hole.buffer(.05, join_style=2) & f if hole.area < .7 * r.area.area else Polygon()
            steps = [p for p in P if p.kind == "stair"]; foot = [q for q in polys(at(steps, .10)) if q.area > .02]; rest = at(steps, .30); foot = [k for q in foot for k in polys(q - rest.buffer(.01)) if k.area > .06]; way = [k.buffer(.75, join_style=2) & f - up for k in foot]
            if hole.area > .4:                                   # the head of a stair from below: the side of the opening without a guard or a wall
                rail = at([p for p in P if p.kind == "guard"], .5).buffer(.16); free = [l for q in polys(hole) for l in _lines(q.exterior.difference(rail).difference(r.area.exterior.buffer(.16))) if l.length > .5]; way += [(l.buffer(.8, cap_style=2) & f) - hole.buffer(-.02) for l in free]
            way = [max(q, key=lambda k: k.area).buffer(.14, join_style=2) & f for w in way for q in [polys((w - up).buffer(-.15, join_style=2))] if q]; self._solid[r.key] = up, hole, [q for q in way if q.area > .2]          # not the slits between two treads
        return self._solid[r.key]

    def low(self, r, h):
        """where the ceiling is lower than h over the floor (under a roof, a stair)"""
        if r.key not in self._low:
            x0, y0, x1, y1 = r.area.bounds; s = .15; X, Y = np.arange(x0 + s / 2, x1, s), np.arange(y0 + s / 2, y1, s); inside = prep(r.area); H = {}
            for x in X:
                for y in Y:
                    if inside.contains(Point(x, y)): k = self.F.ray((x, y, r.z0 + .25), (0, 0, 1), 6); H[x, y] = k[0] + .25 if k else 9.0
            self._low[r.key] = s, H
        s, H = self._low[r.key]; c = [box(x - s / 2 - .01, y - s / 2 - .01, x + s / 2 + .01, y + s / 2 + .01) for (x, y), k in H.items() if k < h]; return unary_union(c) if len(c) > 2 else Polygon()

    def height(self, r, x, y):
        k = self.F.ray((x, y, r.z0 + .25), (0, 0, 1), 6); return k[0] + .25 if k else r.z1 - r.z0

    def beyond(self, r, q):
        """the room behind a door of this one"""
        for d in (.12, .2, .3, .42, .55):
            p = Point(q.mid - q.n * d); k = next((o for o in self.rooms.values() if o is not r and o.storey == r.storey and o.area.buffer(.01).contains(p)), None)
            if k: return k

    def flats(self):
        """the rooms of each storey in groups: whoever is joined by inner doors lives together; stairs, shops and stores part one flat from the next"""
        if hasattr(self, "_flats"): return self._flats
        up = {k: k for k in self.rooms}
        def root(k):
            while up[k] != k: k = up[k]
            return k
        for k, r in self.rooms.items():
            if self.K[k] in PUBLIC: continue
            N = [o for q in self.gap[k] if not q.glass for o in [self.beyond(r, q)] if o]
            if not [q for q in self.gap[k] if not q.glass]: N = sorted((o for o in self.rooms.values() if o is not r and o.storey == r.storey and self.K[o.key] not in PUBLIC and o.area.distance(r.area) < .3), key=lambda o: -o.area.buffer(.3).intersection(r.area).area)[:1]          # no door found: it belongs to the room it shares most wall with
            for o in N:
                if self.K[o.key] not in PUBLIC: up[root(k)] = root(o.key)
        G = {}; [G.setdefault(root(k), []).append(k) for k in self.rooms if self.K[k] not in PUBLIC]; self._flats = list(G.values()); return self._flats

    def flat_of(self, key): return next((f for f in self.flats() if key in f), [key])

    def drawn(self, r):
        """the pieces of furniture the architect drew in a room: [box]. A project names the sheet of a storey and its furniture layers: DRAWN = {storey: (sheet, layers)} in scene.py"""
        if self._drawn is None:
            from .layout import pieces
            self._drawn = {}
            for st, (sheet, layer) in getattr(self.S, "DRAWN", {}).items():
                a = unary_union([q.area for q in self.rooms.values() if q.storey == st]).bounds; self._drawn[st] = [box(*b) for b, es in _split(pieces([e for e in sheet.ents(layer=layer, box=a) if e.kind not in ("text", "hatch", "point")], sheet.pts, near=.004), sheet) if len(es) > 2]          # two circles are the number of a flat
        return [b for b in self._drawn.get(r.storey, []) if r.area.buffer(.06).intersection(b).area > .7 * b.area]


def _split(P, sheet):
    """a counter with hob, sink and fridge touches them: every closed line and every block of lines counts by itself too"""
    out = [(b, e) for b, e in P if .05 < (b[2] - b[0]) * (b[3] - b[1])]
    for b, es in P:
        if max(b[2] - b[0], b[3] - b[1]) > 2 and len(es) > 4:
            q = [e for e in es if np.ptp(sheet.pts(e), axis=0).max() < 1.4]
            from .layout import pieces
            out += [(c, k) for c, k in pieces(q, sheet.pts, near=.004) if .12 < (c[2] - c[0]) * (c[3] - c[1])]
    return out


def _lines(g): return [l for l in getattr(g, "geoms", [g]) if l.geom_type == "LineString" and not l.is_empty]


def house(site, S):
    """the building with a sensible use for every room (site["kinds"] is filled in place)"""
    if site.get("_house") is None: site["_house"] = House(site, S); _uses(site["_house"])
    return site["_house"]


def uses(site, S):
    """a sensible use for every room, written into site["kinds"] and site["cover"]: called before the building is built, for floors and walls ask for the use of their room. Safe to call again"""
    house(site, S); return site["kinds"]


def _uses(H):
    K, site = H.K, H.site; stairs = [box(b[0], b[1], b[3], b[4]) for p in H.F.parts if p.kind == "stair" for b in [p.solid.bounding_box()]]
    for k, r in H.rooms.items():
        t = tags.kind_of(r.texts); up, hole, _ = H.solid(r); stair = up.area + hole.area > 1.2 and any(r.area.buffer(.1).intersects(q) for q in stairs)
        if t in ("lift", "stairs", "technical", "studio") and K[k] in ("room", "hall", "store"): K[k] = t
        elif K[k] == "room" and t != "room": K[k] = t
        if K[k] in ("room", "hall") and tags.kind_of(r.texts) == "room" and not any(re.search("ODA", q) for q in r.texts):          # nothing written that helps
            doors, glass = sum(not q.glass for q in H.gap[k]), sum(q.glass for q in H.gap[k])
            if stair: K[k] = "stairs"
            elif r.area.area < 1.2: K[k] = "shaft"
            elif K[k] == "room" and not glass: K[k] = "hall" if doors > 1 else "store" if doors or r.area.area > 4 else "shaft"
    for f in H.flats():
        R = [H.rooms[k] for k in f if K[k] == "room"]; has = lambda k: [q for q in f if K[q] == k]; named = lambda r: 0 if any(re.search(r"(?<![A-ZÇĞİÖŞÜ.])ODA\b", t) for t in r.texts) else 1; R.sort(key=lambda r: (named(r), -r.area.area))
        if R and not has("living") and (has("kitchen") or len(f) > 4): r = max(R, key=lambda r: r.area.area); K[r.key] = "living"; R.remove(r)
        if R and not has("bed"): K[R[0].key] = "bed"; R = R[1:]
        for r in R: q = r.area.minimum_rotated_rectangle.exterior.coords; wide = min(math.dist(q[0], q[1]), math.dist(q[1], q[2])); K[r.key] = "bed" if r.area.area >= 7.2 and wide > 1.9 else "office"
    for k, r in H.rooms.items():                                # a room on another storey right over or under one whose use the project gave has the same use
        o = next((o for o in H.rooms.values() if o is not r and o.key in getattr(H.S, "FURNISHED", ()) and o.area.intersection(r.area).area > .95 * o.area.union(r.area).area and o.texts == r.texts), None)
        if o and K[k] in ("room", "bed", "office", "living"): K[k] = K[o.key]
    for k, r in H.rooms.items(): site["cover"][k] = tags.cover_of(r.texts, K[k])


def word(H, r):
    """the use in plain English"""
    k = H.K[r.key]; t = " ".join(r.texts).upper()
    if k == "bath": return "bathroom" if "BANYO" in t else "wc" if re.search(r"\bWC\b|W\.C|TUVALET", t) else "shower" if re.search("DU[SŞ]", t) else "bathroom" if r.area.area > 2.4 else "wc"
    return "sitting" if k == "living" and "OTURMA" in t else "office" if k == "office" and re.search(r"B[UÜ]RO|OF[Iİ]S|YAZIHANE|M[UÜ]D[UÜ]R", t) else WORD.get(k, k)


# ------------------------------------------------------------------ equal rooms, equal floors
def _turns(a, b):
    """the eight ways to lay the outline of one room on another -> (point -> point, mirrored, quarter turns)"""
    ca, cb = np.array(a.envelope.centroid.coords[0]), np.array(b.envelope.centroid.coords[0])
    for m in (1, -1):
        for q in range(4): c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[q]; yield np.array([[c * m, -s], [s * m, c]], float), ca, cb, m, q


def _lay(g, T): A, ca, cb = T[:3]; o = cb - A @ ca; return affinity.affine_transform(g, [A[0, 0], A[0, 1], A[1, 0], A[1, 1], o[0], o[1]])


def fits(H, a, b, need=.93):
    """how room a is laid on room b so that outlines, stairs, windows and doors agree -> turn, or None: they are different"""
    if abs(a.area.area - b.area.area) > .06 * max(a.area.area, b.area.area) or word(H, a) != word(H, b): return None
    ga, gb = ([q for q in H.gap[r.key] if q.glass] for r in (a, b)); da, db = ([q for q in H.gap[r.key] if not q.glass] for r in (a, b)); best = None
    if len(ga) != len(gb) or abs(len(da) - len(db)) > 1: return None
    fa, fb = (r.area.buffer(-.05, join_style=2).buffer(.05, join_style=2) - H.solid(r)[0] - H.solid(r)[1] for r in (a, b))
    for T in _turns(a.area, b.area):
        g = _lay(fa, T); iou = g.intersection(fb).area / g.union(fb).area
        if iou < need: continue
        at = lambda q: T[0] @ (q.mid - T[1]) + T[2]; hit = lambda A, B, far: sum(any(np.linalg.norm(at(p) - q.mid) < far for q in B) for p in A)
        if hit(ga, gb, .5) < len(ga): continue
        v = iou + (hit(da, db, .5) / len(da) if da else 1); best = (v, T) if best is None or v > best[0] + 1e-6 else best
    return best and best[1]


def floors(site, S):
    """the really different floors: the same rooms at the same places with the same stairs are the same floor"""
    H = house(site, S)
    if not hasattr(H, "_floors"):
        laid = {}
        for i in S.layout(site): laid.setdefault(H.rooms[i.room].storey if i.room in H.rooms else "", set()).add(i.room)
        by = {s: [r for r in H.rooms.values() if r.storey == s and H.K[r.key] not in OUT] for s in H.storeys}; free = lambda r: r.area - H.solid(r)[0] - H.solid(r)[1]; same = lambda a, b: a.area.intersection(b.area).area > .9 * a.area.union(b.area).area and free(a).intersection(free(b)).area > .93 * free(a).union(free(b)).area and word(H, a) == word(H, b); G = []
        for s, L in by.items():
            g = next((g for g in G if len(by[g[0]]) == len(L) and all(any(same(a, b) for b in by[g[0]]) for a in L)), None); g.append(s) if g else G.append([s])
        H._floors = []
        for g in G: s = max(g, key=lambda s: (len(laid.get(s, ())), -g.index(s))); L = [r for r in H.rooms.values() if r.storey == s]; H._floors.append(Floor(tags._slug(s), s, [s] + [k for k in g if k != s], min(r.z0 for r in L), max(r.z1 for r in L), [r.key for r in by[s]]))
    return H._floors


def unique(site, S):
    """the really different rooms: same use, same outline (turned or mirrored), same windows and doors = the same room. One is shown for all of them, on a furnished floor: one with a layout by hand or drawn, else the one on the best floor"""
    H = house(site, S)
    if hasattr(H, "_unique"): return H._unique
    laid = {i.room for i in S.layout(site)}; F = floors(site, S); shown = [k for f in F for k in f.keys]; at = {k: n for n, f in enumerate(F) for k in f.keys}; light = lambda k: any(q.glass for q in H.gap[k])
    order = sorted((k for k in H.rooms if H.K[k] not in OUT and H.rooms[k].area.area >= 1.1), key=lambda k: (k not in laid, k not in shown, H.rooms[k].z0 < 1.0, not light(k), at.get(k, 9), list(H.rooms).index(k))); G = []
    for k in order:
        g = next((g for g in G if fits(H, H.rooms[k], H.rooms[g[0]])), None); g.append(k) if g else G.append([k])
    out = []; had = {}
    for g in sorted(G, key=lambda g: (H.rooms[g[0]].z0, list(H.rooms).index(g[0]))):
        r = H.rooms[g[0]]; n = f"{tags._slug(r.storey)}_{word(H, r)}"; had[n] = had.get(n, 0) + 1; out.append(Different(n + (str(had[n]) if had[n] > 1 else ""), r.key, g, H.K[r.key], round(r.area.area, 1), r.storey))
    H._unique = out; return out


# ------------------------------------------------------------------ sizes
ASK = dict(sofa3=(2.3, 2.0, 1.8), sofa2=(1.7, 1.5), armchair=(.82,), coffee=(1.0, .8), night=(.45,), chair=(None,), deskchair=(None,), table=(1.2, 1.4, 1.6, 1.8, 2.1), table_small=(.7, .8, 1.1), desk=(1.0, 1.2, 1.4), console=(1.2,))


def sizes(fresh=False):
    """how much floor the largest model of the six styles covers: {name: {wanted width: [width, depth]}}; measured once, kept beside the library"""
    from . import assets, comfort as C, render
    P = {s: render.style(s) for s in STYLES}; key = hashlib.md5(json.dumps([[P[s]["pieces"].get(k) for k in ASK] for s in STYLES], sort_keys=True).encode()).hexdigest(); f = f"{assets.STORE}/sizes.json"
    if os.path.exists(f) and not fresh:
        d = json.load(open(f))
        if d.get("key") == key: return d["sizes"]
    from .furnish import Furnish
    out = {k: {str(w): [0, 0] for w in W} for k, W in ASK.items()}
    for s in STYLES:
        F = Furnish.__new__(Furnish); F.S, F.P, F.D = P[s]["stuff"], P[s]["pieces"], P[s]["decor"]; F.made = []; F.items = []; F.rooms = {}; F.put = lambda g, *a, **k: g
        for k, W in ASK.items():
            if k not in F.P: continue
            for w in W: q = C.size(F, k, w); o = out[k][str(w)]; o[0], o[1] = max(o[0], round(q[0], 3)), max(o[1], round(q[1], 3))
    json.dump(dict(key=key, sizes=out), open(f, "w"), indent=1); return out


_SZ = {}


def big(name, w=None):
    """floor covered by a piece of the wanted width in the style that needs most"""
    if not _SZ: _SZ.update(sizes())
    T = _SZ[name]
    if w is None or "None" in T: return next(iter(T.values()))
    k = min(T, key=lambda q: abs(float(q) - w)); v = [max(v, a) for v, a in zip(T[k], (w, 0))]; return [min(v[0], w * 1.17), v[1]] if name.startswith("table") else v          # a wider model gives way to a table of the kit (comfort.table)


# ------------------------------------------------------------------ one room
@dataclass
class Move:
    """a proposal: some pieces that belong together, what they cover, and the floor that must stay free for them"""
    score: float
    items: list
    solid: list
    keep: list
    soft: list = field(default_factory=list)          # of these: sofas and armchairs
    air: list = field(default_factory=list)           # floor of a dining table on which no sofa and no armchair stands


class Plan:
    """one room while it is furnished"""
    def __init__(self, H, r):
        from .furnish import _edges
        self.H, self.r, self.kind = H, r, H.K[r.key]; up, hole, steps = H.solid(r); self.clean = max(polys(r.area.buffer(-.06, join_style=2).buffer(.06, join_style=2)), key=lambda q: q.area).simplify(.03); self.stop = unary_union([up, hole]); self.steps = steps
        self.roof = H.low(r, 2.15).area > .3; self.free = self.clean.buffer(.012, join_style=2) - self.stop; self.gaps = H.gap[r.key]; self.doors = [q for q in self.gaps if not q.glass]; self.glass = [q for q in self.gaps if q.glass]; from . import comfort as C
        self.C = C; self.exits = [replace(q, a=e[0], b=e[1]) if q.glass else q for q in self.gaps for e in [C.leaf(H.F, r, q) if q.glass and C.is_door(H.F, r, q) else not q.glass and q.w < 3.2] if e]; wet = self.kind == "bath"; self.zones = []          # of a wall of glass the leaf that opens
        for q in self.exits:
            u = (q.b - q.a) / q.w; k = .0 if q.glass else .03; deep = .80 if q.glass else min(max(q.w, .75), 1.0) if not wet else .76; a, b = (q.a - u * k, q.b + u * k) if not wet else (q.mid - u * min(.365, q.w / 2), q.mid + u * min(.365, q.w / 2)); self.zones.append(Polygon([a - q.n * .05, b - q.n * .05, b + q.n * deep, a + q.n * deep]))
        self.panes = [(q.z0 - r.z0, Polygon([q.a - u * .04, q.b + u * .04, q.b + u * .04 + q.n * .75, q.a - u * .04 + q.n * .75])) for q in self.glass for u in [(q.b - q.a) / q.w]]          # the floor before the windows: nothing tall stands there, not even beside its own wall
        self.path = unary_union([Polygon([q.a, q.b, q.b + q.n * 1.55, q.a + q.n * 1.55]) for q in self.doors if q.w < 1.6])          # what one sees and walks to first behind a door
        self.shut = unary_union(self.zones + steps); self.walls = self.lines(_edges(self.clean)); self.light = np.mean([q.mid for q in self.glass], 0) if self.glass else None; self.lowest = {}; self.drawn = H.drawn(r); self.tall = (self.clean - self.stop - self.under(1.5)).area          # where one stands upright

    # ---- walls
    def lines(self, E):
        """the walls of the room, a recess of less than a hand (a window, a casing) joined to its wall: [(left end, direction along it, direction into the room, length)]; left as seen from a piece that stands with its back to it.
        Under a roof a wall lower than 1.25 m moves in to the line where one can sit and lie; what is lower than that stands at the wall itself (self.knee)"""
        out = []
        for a, b, n in sorted(E, key=lambda e: -np.linalg.norm(e[1] - e[0])):
            u = np.array([-n[1], n[0]]); s = sorted((a @ u, b @ u)); g = next((g for g in out if g[1] @ n > .9995 and -.14 < a @ n - g[2] < .035), None)
            if g: g[3] = min(g[3], s[0]); g[4] = max(g[4], s[1])
            else: out.append([u, n, a @ n, *s])
        out = [(n * o + u * s0, u, n, s1 - s0) for u, n, o, s0, s1 in out if s1 - s0 > .35]; self.knee = []
        if self.roof:
            for k, (a, u, n, L) in enumerate(out):
                high = lambda d: float(np.median([self.H.height(self.r, *(a + u * t + n * d)) for t in np.linspace(.15, L - .15, 7)]))
                if high(.08) < 1.25: self.knee.append((a, u, n, L)); d = next((d for d in np.arange(.1, 1.7, .05) if high(d) >= 1.25), 0.0); out[k] = (a + n * d, u, n, L)
        return out

    def at(self, wall, t, d): a, u, n, _ = wall; return a + u * t + n * d

    def face(self, n): return math.degrees(math.atan2(n[0], -n[1])) % 360

    def on(self, wall, far=.35):
        """openings of a wall: [(from, to, gap)]"""
        a, u, n, L = wall; return [(*sorted(((q.a - a) @ u, (q.b - a) @ u)), q) for q in self.gaps if q.n @ n > .9 and -1.7 < (q.mid - a) @ n < far and -.3 < (q.mid - a) @ u < L + .3]

    def behind(self, wall, t0, t1, high):
        """openings right behind a piece that is as high as `high`: (doors, glass)"""
        O = [q for p0, p1, q in self.on(wall) if min(p1, t1) - max(p0, t0) > .05 and q.z0 - self.r.z0 < high]; return [q for q in O if not q.glass], [q for q in O if q.glass]

    def under(self, h):
        if h not in self.lowest: self.lowest[h] = self.H.low(self.r, h) if self.roof else Polygon()
        return self.lowest[h]

    ease = 0          # 1: under a roof too low for a comfortable plan the pieces only have to fit

    def ok(self, solid, high=0.0, hard=False):
        """does it stand on free floor, clear of doors, under a ceiling that is high enough. hard: `high` is the height of the piece itself"""
        return self._in(solid) and solid.intersection(self.shut).area < .004 and (not high or not self.roof or solid.intersection(self.under(high if hard or not self.ease else round(high * .74, 2))).area < .02 * solid.area)

    def dims(self, solid, high):
        """does a piece as high as this stand before a window"""
        return high > 1.3 and any(z < high - .02 and solid.intersection(p).area > 1e-4 for z, p in self.panes)

    def beside(self, wall, w, deep, high):
        """places for the middle of a tall piece where it ends right beside the light of a window"""
        a, u, n, L = wall; out = []
        for z, p in self.panes:
            c = np.asarray(p.exterior.coords) - a; t, k = c @ u, c @ n
            if z < high - .02 and k.min() < deep and k.max() > .02: out += [float(t.min()) - w / 2 - .012, float(t.max()) + w / 2 + .012]
        return [t for t in out if w / 2 < t < L - w / 2]

    def outer(self, wall):
        """does the wall end at a corner that stands into the room (a pier, a shaft): (at its left, at its right end)"""
        a, u, n, L = wall; inside = lambda t, d: self.clean.contains(Point(*(a + u * t + n * d))); return tuple(inside(t, .10) and inside(t, -.10) for t in (-.12, L + .12))

    def moved(self, wall): return any(np.allclose(k[1], wall[1]) and np.linalg.norm(k[0] - wall[0]) > .05 and abs((k[0] - wall[0]) @ wall[1]) < .05 for k in self.knee)

    def backed(self, wall, t0, t1, least=.72):
        """does a real wall stand behind this stretch (a line from pier to pier is none)"""
        if self.moved(wall): return True                        # under a roof it stands before the low wall
        l = LineString([self.at(wall, t0 + .02, 0), self.at(wall, t1 - .02, 0)]); return l.intersection(self.clean.exterior.buffer(.10)).length + sum(l.intersection(LineString(i).buffer(.10)).length for i in self.clean.interiors) > least * l.length

    def cloth(self, s):
        """would a bed or a desk stand in a curtain: right under a window hangs a blind (dress/furnish.py dress_window), beside it cloth down to the floor"""
        for q in self.glass:
            l = LineString([q.a, q.b])
            if q.z1 - q.z0 < .8 or q.z0 > self.r.z0 + .5 and s.intersection(l.buffer(.25)).area > .036: continue
            u = (q.b - q.a) / q.w
            if Polygon([q.a - u * .42, q.b + u * .42, q.b + u * .42 + q.n * .24, q.a - u * .42 + q.n * .24]).intersection(s).area > .004: return True
        return False

    def head(self, zone, h):
        """can one stand or sit where one uses a piece"""
        return not self.roof or self.ease > 0 or zone.intersection(self.under(h)).area < .5 * zone.area

    def _in(self, g):
        if not hasattr(self, "_prep"): self._prep = prep(self.free)
        return self._prep.contains(g)

    def rect(self, x, y, w, d, face, cx=0.0, cy=0.0):
        """a rectangle of w x d in the frame of a piece (dress/comfort.py turned, but quick: there are ten thousands of them)"""
        a = math.radians(face); c, s = math.cos(a), math.sin(a); return Polygon([(x + c * p - s * q, y + s * p + c * q) for p, q in ((cx - w / 2, cy - d / 2), (cx + w / 2, cy - d / 2), (cx + w / 2, cy + d / 2), (cx - w / 2, cy + d / 2))])

    def along(self, wall, w, step=.10):
        """places for the middle of a piece of width w along a wall: both corners first"""
        L = wall[3]; a, b = w / 2 + .015, L - w / 2 - .015
        return [] if b < a - .03 else [(a + b) / 2] if b < a + .02 else sorted({round(t, 3) for t in (a, b, *np.arange(a, b, step))})

    def item(self, kind, x, y, w, d, face, **opt): return Item(kind, self.r.key, float(x), float(y), float(w), float(d), float(face), self.r.z0, opt)

    def sun(self, p): return float(np.linalg.norm(np.asarray(p) - self.light)) if self.light is not None else 0.0

    def hint(self, solids):
        """how well pieces lie on what the architect drew"""
        v = 0.0
        for s in solids:
            for b in self.drawn: k = s.intersection(b).area / s.union(b).area; v += max(0.0, k - .3) * 5
        return v

    # ---- search
    def solve(self, wants, width=24, most=70):
        """one want after the other, the best combinations stay; the first that leaves every way open wins. wants: [(proposals of (state) -> [Move], must it be there)]"""
        states = [Move(0.0, [], [], [])]; near = lambda A, B: any(a.intersects(b) for a in A for b in B)
        for f, must, *few in wants:                             # few: a slow search goes on from so many states only
            new = []; states = states[:few[0]] if few else states
            for s in states:
                n = 0
                for m in sorted(f(s), key=lambda m: -m.score):
                    if n >= (most if len(states) > 3 else 900): break
                    if any(a.intersection(b).area > .002 for a in m.solid for b in s.solid + s.keep) or any(a.intersection(b).area > .002 for a in m.keep for b in s.solid) or near(m.air, s.soft) or near(s.air, m.soft): continue
                    new.append(Move(s.score + m.score, s.items + m.items, s.solid + m.solid, s.keep + m.keep, s.soft + m.soft, s.air + m.air)); n += 1
                if not must or not n: new.append(replace(s, score=s.score - (6 if must else 0)))
            new.sort(key=lambda s: -s.score); new = self.spread(new, 6 * width); good = list(itertools.islice((s for s in new if self.walk(s, .62)), width)); states = good if len(good) > 2 else good + [s for s in new if s not in good][:width - len(good)]          # what closes a way is of no use, however good it looks
        best = None                                             # ways of 80 cm are worth a little less furniture, not a bad plan: 65 cm beside a bed is well
        for way, less in ((.76, 0), (.62, 1.2), (.52, 3.0)):
            s = next((s for s in states if self.walk(s, way)), None)
            if s and (best is None or s.score - less > best[0]): best = s.score - less, s, way
        self.way = best[2] if best else 0; return best[1] if best else states[0]

    def spread(self, S, n):
        """the best states, but not twenty times the same one moved by a hand"""
        out = []; had = {}
        for s in S:
            k = tuple((i.kind, round(i.x / .5), round(i.y / .5), round(i.face / 45)) for i in s.items[-3:])
            if had.get(k, 0) >= 2: continue
            had[k] = had.get(k, 0) + 1; out.append(s)
            if len(out) >= n: break
        return out

    def walk(self, s, way):
        """can one walk from every door to every other one, to each stair and to the front of each piece"""
        f = (self.clean - self.stop - self.under(1.1 if self.ease else 1.7) if self.roof else self.clean - self.stop) - unary_union(s.solid); W = polys(f.buffer(-way / 2)); P = [Point(q.mid + q.n * (way / 2 + .06)) for q in self.exits] + [k.centroid for k in self.steps]
        if not W: return not s.solid
        near = lambda g, w, e: w.distance(g) < e; best = [w for w in W if all(near(p, w, .16 if j < len(self.exits) else .40) for j, p in enumerate(P))] if P else [max(W, key=lambda q: q.area)]
        return bool(best) and any(all(k.buffer(.40).intersects(w) for k in s.keep if k.area > .05) for w in best)


# ------------------------------------------------------------------ what stands where: proposals
def one(P, kind, W, d, hi, front, rate, off=.012, use=1.0, window=False, walls=None, stand=1.75, **opt):
    """proposals for one piece with its back to a wall. W: widths, the wanted one first; front: free floor before it; rate(w, wall, t, place) -> score; window: may it stand under a window whose sill is higher than itself"""
    out = []
    for w in W:
        for wall in P.walls if walls is None else walls:
            f = P.face(wall[2]); end = P.outer(wall) if hi > 1.5 else (False, False)
            for t in P.along(wall, w) + (P.beside(wall, w, d + off, hi) if hi > 1.3 else []):
                x, y = P.at(wall, t, d / 2 + off); s = P.rect(x, y, w, d, f)
                if not P.ok(s, hi, True) or not P.head(P.rect(x, y, w * use, front, f, 0, -d / 2 - front / 2), stand): continue
                if hi > .9 and not P.backed(wall, t - w / 2, t + w / 2): continue
                D, G = P.behind(wall, t - w / 2, t + w / 2, hi)
                if D or G and not (window and all(q.z0 - P.r.z0 > hi - .04 for q in G)) or P.dims(s, hi): continue
                less = 1.0 * (hi > .7 and s.intersection(P.path).area > .02) + .6 * (end[0] and t - w / 2 < .20 or end[1] and wall[3] - t - w / 2 < .20)          # not right before the door one comes in by; flush with a corner that stands into the room it looks like a partition
                out.append(Move(rate(w, wall, t, np.array([x, y])) - less, [P.item(kind, x, y, w, d, f, **opt)], [s], [P.rect(x, y, w * use, front, f, 0, -d / 2 - front / 2 - .001)]))
    return [m for m in out if P.free.buffer(.03).contains(m.keep[0]) or m.keep[0].intersection(P.free).area > .93 * m.keep[0].area]


def doorward(P, wall): return sum(1 for _, _, q in P.on(wall) if not q.glass)


def beds(P, W):
    """bed with its night tables: head at a wall without door, not under a window, both sides free"""
    out = []; nw, nd = max(.44, big("night")[0]), max(.42, big("night")[1]); nw, nd = min(nw, .62), min(nd, .52)
    for w in W:
        d, kind = (2.10, "bed2") if w > 1.3 else (2.04, "bed1")
        for wall in P.walls:
            f = P.face(wall[2]); n, L = wall[2], wall[3]
            for t in P.along(wall, w + .32, .05):          # a hand beside it at a wall: there the duvet hangs
                x, y = P.at(wall, t, d / 2 + .02); s = P.rect(x, y, w + .05, d + .02, f)
                if not P.ok(s, 1.0, True) or P.roof and P.rect(x, y, w, .5, f, 0, d / 2 - .25).intersection(P.under(1.2)).area > .02: continue
                hang = P.rect(x, y, w * .9, .22, f, 0, -d / 2 - .12)          # over the foot hangs the duvet: no wall and no cabinet right there
                if hang.intersection(P.free).area < .97 * hang.area: continue
                D, G = P.behind(wall, t - w / 2, t + w / 2, 1.0)
                if D or not P.backed(wall, t - w / 2, t + w / 2, .9): continue
                D2, G2 = P.behind(wall, t - w / 2, t + w / 2, 2.4); base = 4.0 - 2.2 * P.cloth(s) + (w - .9) * 1.6 - 1.6 * len(G) - 1.1 * len(G2) - .8 * min(1, doorward(P, wall)); sides = []
                for e in (-1, 1):                               # what each side offers: way and table
                    k = P.rect(x, y, .50, 1.45, f, e * (w / 2 + .03 + .25), -.28); way = k.intersection(P.free).area > .97 * k.area; nx, ny = P.at(wall, t + e * (w / 2 + .05 + nw / 2), nd / 2 + .02); q = P.rect(nx, ny, nw, nd, f); D3, G3 = P.behind(wall, t + e * (w / 2 + .05) + min(0, e * nw), t + e * (w / 2 + .05) + max(0, e * nw), .8); sides.append((e, k if way else None, (nx, ny, q) if P.ok(q, .9) and not D3 and not G3 else None))
                foot = P.rect(x, y, w * .8, .62, f, 0, -d / 2 - .32); foot = foot if foot.intersection(P.free).area > .95 * foot.area else None
                for pick in ((0, 1), (0,), (1,)):
                    S_ = [sides[k] for k in pick]
                    if any(k[1] is None for k in S_): continue
                    if len(pick) == 1 and w > 1.45 and kind == "bed2": v = base - 2.6
                    elif len(pick) == 1: v = base + (.8 if kind == "bed1" else -1.6) + (.9 if kind == "bed1" and min(t - w / 2, L - t - w / 2) < .20 and sides[1 - pick[0]][1] is None else 0)
                    else: v = base + (.8 if kind == "bed2" else -.3)
                    N = [k[2] for k in S_ if k[2]]; v += (.55 if kind == "bed2" else .4) * len(N) + 1.0 * (kind == "bed2" and len(N) == 2) + (.3 if foot is not None else -1.3 if len(S_) == 2 else -.4)
                    if kind == "bed2" and len(N) == 2: v -= .25 * abs(t - L / 2) / max(L, 1)
                    e = min((float(np.linalg.norm(q.mid - (x, y))) for q in P.doors), default=2); v += .25 * min(e, 3) + (.8 if P.roof and P.H.height(P.r, *(np.array([x, y]) + n * .2)) > 1.9 else 0)
                    if P.light is not None: v += .3 * abs(float(n @ _unit(P.light - (x, y))) < .8)          # the window at the side of the bed
                    for end in ((foot, None) if kind == "bed1" and foot is not None else (foot,)):          # at the foot of a single bed may stand a wardrobe: one gets in from the side
                        out.append(Move(v - .5 * (end is not foot), [P.item(kind, x, y, w, d, f)] + [P.item("night", a, b, nw, nd, f) for a, b, _ in N], [s] + [q for _, _, q in N], [k[1] for k in S_] + [hang] + ([end] if end is not None else [])))
    return out


def _unit(v): return v / max(np.linalg.norm(v), 1e-9)


def low(P, W=(2.4, 2.0, 1.6, 1.2), d=.52):
    """under a roof: a low cabinet with its back at the low outer wall, as high as the slope lets it. Where that wall is lower than 60 cm it stands on the line where the slope is 60 cm high, and its sides go on to the slope (dress/furnish.py eaves)"""
    out = []
    for wall in P.knee if P.roof else ():
        a, u, n, L = wall; hang = lambda k: float(np.percentile([P.H.height(P.r, *(a + u * t + n * k)) for t in np.linspace(.10, L - .10, 15)], 20)); far = next((float(k) for k in np.arange(.02, 1.2, .04) if hang(k) >= .60), None)
        if far is None: continue
        far = 0.0 if far < .05 else far; h = min(.92, round(hang(far + .03) - .03, 2)); out += one(P, "closet", W, d, h, .55, lambda w, wall, t, p: 1.0 + .6 * w + .3 * (min(t - w / 2, wall[3] - t - w / 2) < .06), off=far + .012, walls=[wall], stand=.95, high=h, **(dict(eaves=far) if far else {}))
    return out


def wardrobe(P, W=(2.4, 2.0, 1.6, 1.2, .9), d=.60, front=.72):
    def rate(w, wall, t, p): return .9 + 1.1 * w + .35 * min(1, doorward(P, wall)) + .12 * min(P.sun(p), 4) + (.45 if min(t - w / 2, wall[3] - t - w / 2) < .06 else 0) - (.5 if any(q.glass for _, _, q in P.on(wall)) else 0)
    return one(P, "closet", W, d, 2.42 if P.roof else 2.1, front, rate)


def desks(P, W=(1.2, 1.0), d=.62, kind="desk", high=.80, base=1.6):
    d = max(d, min(.72, big("desk", W[0])[1])) if kind == "desk" else d
    def rate(w, wall, t, p): return base + .5 * (w - 1) - .22 * min(P.sun(p), 4) + (.25 if min(t - w / 2, wall[3] - t - w / 2) < .06 else 0)
    out = one(P, kind, W, d, high, .72, rate, window=True, use=.7, stand=1.4, walls=[k for k in P.walls if not P.moved(k)] if P.knee else None); chair = lambda i: P.rect(i.x, i.y, .62, .40 if kind == "desk" else .56, i.face, .04, -i.d / 2 - (.20 if kind == "desk" else .28))
    for wall in P.knee:                                         # under a slope as near to the low wall as someone who sits there and a screen on it allow, not a metre before it
        for off in (.02, .15, .30, .45, .60, .80):
            k = [m for m in one(P, kind, W, d, high, .72, rate, window=True, use=.7, stand=1.4, off=off, walls=[wall]) for i in m.items if P.rect(i.x, i.y, .5, .5, i.face, 0, -i.d / 2 - .25).intersection(P.under(1.35)).area < .02 and P.rect(i.x, i.y, .4, .20, i.face).intersection(P.under(1.02)).area < .01]
            if k: out += [replace(m, score=m.score + .5 - .5 * off) for m in k]; break
    return [replace(m, score=m.score - 1.5 * P.cloth(m.solid[0])) for m in out if chair(m.items[0]).intersection(P.shut).area < .004]          # nor does its chair stand in a door


def shelves(P, W=(1.8, 1.5, 1.2, .9), base=.5, d=.34, front=.55):
    return one(P, "shelf", W, d, 2.12, front, lambda w, wall, t, p: base + .7 * w - .3 * doorward(P, wall) + .1 * min(P.sun(p), 3) - (.8 if any(q.glass and q.z0 < P.r.z0 + 2 for _, _, q in P.on(wall)) else 0) + (.3 if min(t - w / 2, wall[3] - t - w / 2) < .06 else 0))


def group(P, chairs=2, want=("sofa3", "sofa2")):
    """sofa, low table, television on the wall it looks at, armchairs at the side of the table"""
    out = []; cw, cd = big("coffee", 1.0); aw, ad = big("armchair"); room = P.clean.area
    for kind, W in (("sofa3", (2.3, 2.0, 1.8)), ("sofa2", (1.7, 1.5))):
        if kind not in want: continue
        for w in W:
            sw, sd = big(kind, w)
            for wall in P.walls:
                f = P.face(wall[2]); u, n, L = wall[1], wall[2], wall[3]; own = doorward(P, wall)
                for off in (.10, .24, *((.5, .7) if P.roof else ()), .9, 1.4, 1.9, 2.4, 2.9, 3.4, 3.9):
                    if off > .75 and room < 20: continue
                    for t in (P.along(wall, sw, .20) if off < .5 else P.along(wall, sw, .125)):
                        c = P.at(wall, t, sd / 2 + off); s = P.rect(*c, sw, sd, f)
                        if not P.ok(s, 1.15) or off < .5 and not P.backed(wall, t - sw / 2, t + sw / 2): continue
                        _, G = P.behind(wall, t - sw / 2, t + sw / 2, 1.0) if off < .5 else ([], []); _, G2 = P.behind(wall, t - sw / 2, t + sw / 2, 2.3) if off < .5 else ([], [])
                        if G and off < .2: continue
                        front = c + n * sd / 2; m = front + n * (.42 + cd / 2); ct = P.rect(*m, cw, cd, f)
                        if not P.ok(ct): continue
                        base = 5.5 + 1.1 * (w - 1.5) - 1.1 * len(G) - .35 * len(G2) + (.5 if off < .5 else -.4 if off > .5 and L > 2.5 else 0) - (.5 if own and off < .5 else 0) - .15 * abs(t - L / 2) / max(L, 1)
                        view = None                             # the wall it looks at
                        for o in P.walls:
                            if o[2] @ n > -.99: continue
                            q = float((o[0] - front) @ n); s0 = float((c - o[0]) @ o[1])
                            if not 1.75 < q - .45 < 4.4: continue
                            for tw in (2.0, 1.6, 1.3):
                                for dx in (0, .2, -.2, .4, -.4, .6, -.6):
                                    p = P.at(o, s0 + dx, .43 / 2 + .012); k = P.rect(*p, tw, .43, P.face(o[2]))
                                    if s0 + dx < tw / 2 or s0 + dx > o[3] - tw / 2 or not P.ok(k, 1.25, True): continue
                                    if not P.backed(o, s0 + dx - tw / 2, s0 + dx + tw / 2): continue
                                    D_, G_ = P.behind(o, s0 + dx - tw / 2, s0 + dx + tw / 2, 1.5)
                                    if D_ or G_: continue
                                    v = 2.2 + .5 * (tw - 1.3) - .9 * abs(dx) - .35 * abs(q - .45 - 2.8) - .5 * min(1, doorward(P, o)) - (.4 if any(g.glass for _, _, g in P.on(o)) else 0)
                                    if view is None or v > view[0]: view = v, p, tw, k, P.face(o[2])
                                if view and view[2] >= tw: break
                        I = [P.item(kind, *c, w, sd, f), P.item("coffee", *m, 1.0, max(.55, min(cd, .7)), f)]; S_ = [s, ct]; K_ = [P.rect(*c, sw * .8, .40, f, 0, -sd / 2 - .2)]
                        if view: base += view[0]; I.append(P.item("tv", *view[1], view[2], .43, view[4])); S_.append(view[3])
                        put = []; right = u                     # armchairs beside the low table, turned to it, or before it on both sides of the way to the television
                        for e in (-1, 1):
                            for dx, dy, a in ((cw / 2 + .46 + ad / 2, .10, 90), (cw / 2 + .30 + ad / 2, .75, 60), (cw / 2 + .10 + aw / 2, 1.05, 28)):
                                p = m + right * e * dx + n * dy; fa = f + 180 + e * (a if a != 28 else 28); fa = f + 180 + e * a; k = P.rect(*p, aw, ad, fa)
                                if not P.ok(k, 1.15) or any(k.buffer(.06).intersects(q) for q in S_) or view and k.buffer(.28).intersects(S_[2]): continue
                                L_ = P.rect(*p, aw * .8, .36, fa, 0, -ad / 2 - .18)
                                if L_.intersection(P.free).area < .95 * L_.area: continue
                                put.append((e, P.item("armchair", *p, .82, .82, fa % 360), k)); break
                        for keep in ({0: [()], 1: [(), (0,), (1,)], 2: [(), (0,), (1,), (0, 1)]}[min(chairs, 2)]):
                            q = [k for k in put if (k[0] > 0) in [bool(j) for j in keep]]
                            if len(q) < len(keep): continue
                            out.append(Move(base + (0, .8, 1.15)[len(q)] + .4 * P.hint([s]), I + [k[1] for k in q], S_ + [k[2] for k in q], K_, [s] + [k[2] for k in q]))
    return out


def both(P, G, food):
    """sofa group and dining table found together: one after the other the first takes the place of the second. G: the groups, food: the tables (table, every=True)"""
    from shapely import STRtree
    def cells(M, c):
        had = {}
        for m in sorted(M, key=lambda m: -m.score): had.setdefault(tuple((i.kind, i.w, round(i.x / c), round(i.y / c), round(i.face / 45)) for i in m.items), m)
        return list(had.values())
    def f(state):
        S_, K_ = unary_union(state.solid).buffer(-.01), unary_union(state.keep).buffer(-.01); one_ = lambda L: unary_union(L).buffer(-.01); A = cells([m for m in G if not any(q.intersects(S_) or q.intersects(K_) for q in m.solid) and not any(q.intersects(S_) for q in m.keep)], .20); B = cells(food(state), .30)
        alone = lambda M: [m for m in M if P.walk(Move(0, [], state.solid + m.solid, state.keep + m.keep), .62)]; A, B = alone(A), alone(B)          # most of them close a way already by themselves
        if not A or not B: return []
        bad = np.zeros((len(A), len(B)), bool); a_, b_ = ({k: np.array([one_(getattr(m, k)) for m in M], object) for k in ("solid", "keep", "soft", "air")} for M in (A, B))
        for p, q in (("solid", "solid"), ("solid", "keep"), ("keep", "solid"), ("soft", "air")): j, i = STRtree(a_[p]).query(b_[q], predicate="intersects"); bad[i, j] = True
        v = np.array([m.score for m in A])[:, None] + np.array([m.score for m in B])[None]; v[bad] = -99; out = []
        for k in np.argsort(-v, axis=None, kind="stable")[:2500]:
            i, j = divmod(int(k), len(B)); a, b = A[i], B[j]
            if v[i, j] < -50 or len(out) >= 30: break
            if P.walk(Move(0, [], state.solid + a.solid + b.solid, state.keep + a.keep + b.keep), .62): out.append(Move(float(v[i, j]), a.items + b.items, a.solid + b.solid, a.keep + b.keep, a.soft, b.air))
        return out
    return f


def table(P, kinds, near=None, base=3.0, kind="dining", every=False):
    """a table with its chairs. kinds: [(w, d, seats)], the wanted one first; near: a point it should stand near to (the kitchen). It stands in the free middle, or with one end at a wall. every: smaller ones too where the wanted one fits"""
    def f(state):
        out = []; free = P.free - unary_union(state.solid + [k.buffer(-.30, join_style=2) if k.area > 1.2 else k for k in state.keep]) if state.solid else P.free          # who cooks and who sits share a part of the floor before a counter
        if not hasattr(P, "_axis"): r = P.clean.minimum_rotated_rectangle.exterior.coords; P._axis = math.degrees(math.atan2(r[1][1] - r[0][1], r[1][0] - r[0][0]))
        x0, y0, x1, y1 = free.bounds; X, Y = np.arange(x0 + .3, x1 - .2, .15), np.arange(y0 + .3, y1 - .2, .15); by = near if near is not None else next((np.array([i.x, i.y]) for i in state.items if i.kind == "run"), None)          # near the kitchen, also where that is a counter in the same room
        for k, (w, d, n) in enumerate(kinds):
            need = min(max(d, big("table", w)[1] if kind == "dining" else d), d + .17) + 2 * (.88 if kind == "dining" else .80 if n > 2 or w > 1.0 else .74); a_ = [P._axis, P._axis + 90]; mw = max(w, big("table" if kind != "breakfast" else "table_small", w)[0] if w > .75 else w); got = 0
            for a in a_:
                L = [(x, y) for x in X for y in Y]
                for wall in P.walls:                            # one end at a wall
                    if abs(math.cos(math.radians(P.face(wall[2]) - a))) < .02 and n <= 4: L += [tuple(P.at(wall, t, mw / 2 + .02)) for t in np.arange(need / 2, wall[3] - need / 2 + .01, .15)]
                if not L: continue
                zw = mw if n <= 4 else mw + 2 * (.62 if n <= 6 else .7); C_ = np.array(L)[:, None, :] + np.array(P.rect(0, 0, zw, need, a).exterior.coords)[None]; G = shapely.polygons(C_); hit = np.nonzero(shapely.contains(free, G) & (shapely.area(shapely.intersection(G, P.shut)) < .06))[0]
                for x, y in (L[h] for h in hit):
                    s = P.rect(x, y, mw, d, a)
                    if not P.ok(s, 1.5) or P.roof and P.rect(x, y, w, d + 2 * .97, a).intersection(P.under(1.3)).area > .03: continue          # who gets up from a chair needs 60 cm behind it under 1.3 m of slope
                    p = np.array([x, y]); v = base - .9 * k - (n < 4 <= kinds[0][2]) - .10 * min(P.sun(p), 5) - (.16 * float(np.linalg.norm(p - by)) if by is not None else 0) + .25 * min(P.clean.exterior.distance(s), .9) + P.hint([s]); out.append(Move(v, [P.item(kind, x, y, w, d, a % 360, seats=n)], [s], [P.rect(x, y, min(mw, w), need, a)], [], [s.buffer(.75, quad_segs=3), P.rect(x, y, mw - .1, d + 2 * 1.25, a)] + ([P.rect(x, y, mw + 2 * 1.25, d, a)] if n > 4 else []))); got += 1          # a sofa stays 75 cm away from the table and from its chairs in use
            if got > 40 and not every: break
        return out
    return f


# ---- kitchen
def counter(P, wall, room=.85, d=.62):
    """the stretches of a wall where a counter can stand and be used"""
    out = []; a, u, n, L = wall; O = P.on(wall); last = None
    for t in np.arange(0, L - .049, .05):
        k = Polygon([P.at(wall, t + .002, .01), P.at(wall, t + .048, .01), P.at(wall, t + .048, d), P.at(wall, t + .002, d)]); w = Polygon([P.at(wall, t + .002, d), P.at(wall, t + .048, d), P.at(wall, t + .048, d + room), P.at(wall, t + .002, d + room)])
        ok = P.ok(k, .98, True) and w.intersection(P.free).area > .9 * w.area and not any(p0 < t + .05 and p1 > t and (not q.glass or q.z0 < P.r.z0 + .88) for p0, p1, q in O)
        if ok and last is not None: out[-1][1] = t + .05
        elif ok: out.append([t, t + .05])
        last = t if ok else None
    return [(float(p), float(q)) for p, q in out if q - p > .55]


def kitchen(P, least=1.8):
    """a counter with sink, hob and dishwasher, fridge and ovens at its end, in one line or round a corner"""
    out = []; S_ = {k: counter(P, w) for k, w in enumerate(P.walls)}; r = P.r; whole_ = unary_union([b.boundary for b in P.drawn]) if P.drawn else None; big_ = max(P.drawn, key=lambda b: b.area) if P.drawn else None
    def rate(wall, t0, t1):
        strip = Polygon([P.at(wall, t0, 0), P.at(wall, t1, 0), P.at(wall, t1, .75), P.at(wall, t0, .75)]); v = min(t1 - t0, 4.8) * .9 - .5 * doorward(P, wall)
        if whole_ is not None: v += 7 * whole_.intersection(strip).length / max(whole_.length, .1)
        wet = [o for o in P.H.rooms.values() if o.storey == r.storey and P.H.K[o.key] in ("bath", "kitchen") and o is not r and o.area.distance(LineString([P.at(wall, t0, 0), P.at(wall, t1, 0)])) < .35]; return v + .5 * bool(wet) + .5 * any(q.glass and q.z0 > r.z0 + .85 for _, _, q in P.on(wall))
    for k, wall in enumerate(P.walls):
        a, u, n, L = wall; f = P.face(n)
        for t0, t1 in S_[k]:
            if big_ is not None and rate(wall, t0, t1) > 4 and max(big_.bounds[2] - big_.bounds[0], big_.bounds[3] - big_.bounds[1]) > 1.8:          # as long as the architect drew it
                e = [(np.asarray(p) - a) @ u for p in big_.exterior.coords]; h0, h1 = max(t0, min(e)), min(t1, max(e)); t0, t1 = (h0 if h0 - t0 > .25 else t0, h1 if t1 - h1 > .25 else t1) if h1 - h0 > 1.8 else (t0, t1)
            t0, t1 = t0 + .012, t1 - .012
            if t1 - t0 < least: continue
            v = rate(wall, t0, t1); two = []                    # a second leg round the corner when the first one is short
            if t1 - t0 < 3.6:
                for j, o in enumerate(P.walls):
                    if abs(o[2] @ n) > .05 or j == k: continue
                    for e, end in ((-1, t0), (1, t1)):
                        c = P.at(wall, end, 0); s = float((c - o[0]) @ o[1]); far = abs(float((c - o[0]) @ o[2]))
                        if far > .06: continue
                        g = 1 if o[1] @ n > 0 else -1; lo = s + g * .62
                        for p0, p1 in S_[j]:
                            q0, q1 = (max(p0, lo), min(p1, lo + 2.4)) if g > 0 else (max(p0, lo - 2.4), min(p1, lo))
                            if q1 - q0 > .75 and abs((q0 if g > 0 else q1) - lo) < .06: two.append((o, q0, q1, e, g))
            for leg in [None] + two:
                for tall_end in (-1, 1):
                    if leg and leg[3] == tall_end: continue     # the tall units stand at the free end
                    whole = t1 - t0 + (leg[2] - leg[1] if leg else 0); tw = 1.25 if whole > 4.9 else .66 if whole > 2.35 else 0; draw = next((b for b in P.drawn if .55 < b.bounds[2] - b.bounds[0] < .95 and .55 < b.bounds[3] - b.bounds[1] < .95 and b.intersects(Polygon([P.at(wall, t0, .1), P.at(wall, t1, .1), P.at(wall, t1, .5), P.at(wall, t0, .5)]))), None)
                    tw = max(.66, min(1.25, tw)) if draw is not None and tw else tw; tw = .70 if draw is not None and tw else tw
                    if tw and P.roof:                           # under a roof the tall units want the high end, or they are left out
                        c = t0 + tw / 2 if tall_end < 0 else t1 - tw / 2
                        if min(P.H.height(r, *P.at(wall, c + e * (tw / 2 - .03), d)) for e in (-1, 0, 1) for d in (.05, .58)) < 2.34: tw = 0
                    if tw and P.dims(P.rect(*P.at(wall, t0 + tw / 2 if tall_end < 0 else t1 - tw / 2, .31), tw, .62, f), 2.2):          # nor do they stand before a window: at the other end, or none
                        if tall_end > 0 or leg: continue
                        tw = 0
                    if not tw and tall_end > 0: continue
                    b0, b1 = (t0 + tw, t1) if tall_end < 0 else (t0, t1 - tw); I, S2, K2 = [], [], []; sc = v + (.5 if leg else 0) + (.5 if tw else 0)
                    if tw: c = P.at(wall, t0 + tw / 2 if tall_end < 0 else t1 - tw / 2, .31); q = P.rect(*c, tw - .004, .62, f); I.append(P.item("tall", *c, tw - .004, .62, f)); S2.append(q); K2.append(P.rect(*c, tw, .7, f, 0, -.31 - .35)); sc += 1.5 * (draw is not None and q.intersection(draw).area > .5 * draw.area) - .7 * any(p1 > (t0 if tall_end < 0 else t1 - tw) and p0 < (t0 + tw if tall_end < 0 else t1) for p0, p1, g in P.on(wall) if g.glass)
                    c = P.at(wall, (b0 + b1) / 2, .30); o = fit_out(P, wall, b0, b1, drawn=[b for b in P.drawn if b is not draw], leg=leg and leg[3], cold=not tw); I.append(P.item("run", *c, b1 - b0, .60, f, **o)); S2.append(P.rect(*c, b1 - b0, .62, f)); K2.append(P.rect(*c, b1 - b0 - .1, .85, f, 0, -.31 - .43))
                    if leg: w2, q0, q1 = leg[:3]; c = P.at(w2, (q0 + q1) / 2, .30); g2 = (f + 90 * round((P.face(w2[2]) - f) / 90)) % 360; o2 = fit_out(P, w2, q0, q1, plain=True); "hob" not in o and q1 - q0 > 1.1 and o2.update(hob=round(float(np.clip((q1 - q0) / 2 + .1 * leg[4], .56, q1 - q0 - .56)) if q1 - q0 > 1.14 else (q1 - q0) / 2, 3)); I.append(P.item("run", *c, q1 - q0, .60, g2, **o2)); S2.append(P.rect(*c, q1 - q0 - .03, .60, g2)); K2.append(P.rect(*c, q1 - q0 - .5, .8, g2, 0, -.72)); sc -= 3 * ("hob" not in o and "hob" not in o2)          # square to the first leg, the worktop reaches the slanting wall; the hob goes there when the first leg only holds the sink
                    out.append(Move(sc, I, S2, K2))
    return out


def fit_out(P, wall, b0, b1, drawn=(), plain=False, leg=None, cold=False):
    """where sink, dishwasher, hob and wall cabinets go in a counter from b0 to b1 of a wall. The sink under the window or as drawn, the hob 90 cm from it, nothing before a window. cold: no tall unit in this kitchen, so its fridge stands under the counter"""
    w = b1 - b0; G = [(p0 - b0, p1 - b0, q) for p0, p1, q in P.on(wall) if q.glass and q.z0 < P.r.z0 + 2.2]; o = {}; a, u, n, _ = wall; tall = lambda t, h, d=.35: P.H.height(P.r, *P.at(wall, b0 + t, d)) > h if P.roof else True
    if not plain:
        lo, hi = (.62 if leg == -1 else 0), w - (.62 if leg == 1 else 0); el, er = ((.36 if leg == e else .56 if hi - lo > 1.85 else .42) for e in (-1, 1)); cold = cold and hi - lo > 2.1; far = .76 if cold and hi - lo < 2.6 else .85; frost = lambda s, h: next((x for x in ((lo + .32, hi - .32) if h > s else (hi - .32, lo + .32)) if abs(x - h) > .61 and abs(x - s) > .575), None) if cold else None          # 25 cm of worktop on both sides of the hob; a fridge under the counter at its end, away from the hob
        T = [t for t in np.arange(lo + .42, hi - .41, .05)]; S0 = [float((np.array(b.centroid.coords[0]) - a) @ u - b0) for b in drawn if .55 < _wide(b, u) < 1.35 and .35 < _wide(b, n) < .70]; H0 = [float((np.array(b.centroid.coords[0]) - a) @ u - b0) for b in drawn if .40 < _wide(b, u) < .64 and .40 < _wide(b, n) < .64]
        mid = [(g0 + g1) / 2 for g0, g1, q in G]; best = None; at = {}; high = lambda t: at.setdefault(round(t, 2), P.H.height(P.r, *P.at(wall, b0 + t, .75)) if P.roof else 9)          # under a slope hob and sink go where one can stand
        for s in T:
            for h in np.arange(lo + el, hi - er + .01, .05):
                if abs(h - s) < min(far, .40 * (hi - lo)): continue
                v = 1.5 * (frost(s, h) is not None) - 2.2 * min((abs(s - m) for m in mid), default=abs(s - (lo + .36 * (hi - lo))) * .3) - .5 * abs(abs(h - s) - 1.25) - (3 if any(g0 - .25 < h < g1 + .25 for g0, g1, _ in G) else 0) - (2.5 * min(abs(s - k) for k in S0) if S0 else 0) - (2.5 * min(abs(h - k) for k in H0) if H0 else 0) - 7 * max(0.0, 1.75 - high(h)) - 4 * max(0.0, 1.6 - high(s))
                if best is None or v > best[0] + 1e-9: best = v, float(s), float(h)
        if best:
            _, s, h = best; o.update(sink=round(s, 3), hob=round(h, 3)); e = -1 if h > s else 1; k = frost(s, h); k is not None and o.update(fridge=round(k, 3))
            for k in (e, -e):
                x = s + k * .60
                if lo + .31 < x < hi - .31 and abs(x - h) > .61 and abs(x - o.get("fridge", 99)) > .605: o["dish"] = round(x, 3); break
        elif w > .9: o["sink"] = round((lo + hi) / 2, 3)
    cut = sorted([(g0 - .06, g1 + .06) for g0, g1, _ in G]); up = []; t = 0.0
    for c0, c1 in cut + [(w, w)]:
        if min(c0, w) - t > .42: up.append((round(t, 3), round(min(c0, w), 3)))
        t = max(t, c1)
    if P.roof: up = [q for q in up if all(tall(x, 2.32, .1) for x in np.linspace(q[0], q[1], 5))]
    up = [k for q in up for k in _lit(P, wall, b0, q)]
    if up: o["upper"] = up
    F = [t for t in (.30, .66, w * .5, w - .75, w - .35)]; o["still"] = [(round(float(t), 2), k) for t, k in zip(F, ("bowl", "plates") if plain else ("coffee", "jars", "boards", "kettle", "herbs")) if tall(t, 1.32, .12) and tall(max(.05, t - .16), 1.32, .12)]; return o          # nothing on the worktop pierces the slope


def _lit(P, wall, b0, q):
    """a row of wall cabinets, cut where it would stand before a window of the wall round the corner"""
    T = [t for t in np.arange(q[0], q[1] - .049, .05) if not P.dims(Polygon([P.at(wall, b0 + t + a, c) for a, c in ((.001, .01), (.049, .01), (.049, .36), (.001, .36))]), 2.2)]
    if len(T) == len(np.arange(q[0], q[1] - .049, .05)): return [q]
    return [(round(float(T[0]), 3), round(float(T[-1]) + .05, 3))] if T and T[-1] - T[0] > .40 and len(T) > (T[-1] - T[0]) / .05 - 1 else []


def _wide(b, u): q = np.asarray(b.exterior.coords) @ u; return float(np.ptp(q))


# ---- bath
def glazed(P, x, y, w, d, f):
    """which sides of a shower stand open: (panes, width left open), None where its back is no wall"""
    edge = P.clean.exterior.buffer(.07); side = {k: P.rect(x, y, *a, f, *c) for k, a, c in (("back", (w * .8, .02), (0, d / 2 + .01)), ("left", (.02, d * .8), (-w / 2 - .01, 0)), ("right", (.02, d * .8), (w / 2 + .01, 0)))}; at = {k: s.intersection(edge).area > .75 * s.area for k, s in side.items()}
    if not at["back"]: return None
    open_ = [k for k in ("left", "right") if not at[k]]; return ("front", *open_), (.45 if w < 1.05 else .55) if open_ else (.50 if w < 1.05 else .60)


def showers(P, sizes, base=2.5, tub=False):
    out = []; high = (.62 if P.ease else 1.35) if tub else 2.02
    for n, (w, d) in enumerate(sizes):
        for wall in P.walls:
            f = P.face(wall[2])
            for t in P.along(wall, w, .08):
                x, y = P.at(wall, t, d / 2 + .004); s = P.rect(x, y, w, d, f)
                if not P.ok(s, high, True): continue
                g = glazed(P, x, y, w, d, f)
                if g is None or P.behind(wall, t - w / 2, t + w / 2, 2.1)[0]: continue
                G = P.behind(wall, t - w / 2, t + w / 2, 2.1)[1]; v = base - .35 * n - .5 * len(G) - .7 * (len(g[0]) - 2 if len(g[0]) > 2 else 0) + .8 * (len(g[0]) == 1) + .2 * min(min((float(np.linalg.norm(q.mid - (x, y))) for q in P.doors), default=1.5), 2) + P.hint([s])
                if len(g[0]) > 2: continue
                keep = P.rect(x, y, w * .6, .50, f, 0, -d / 2 - .26); out.append(Move(v, [P.item("tub", x, y, w, d, f) if tub else P.item("shower", x, y, w, d, f, glass=g[0], door=g[1])], [s], [keep] if keep.intersection(P.free).area > .85 * keep.area else [P.rect(x, y, w, .02, f, 0, -d / 2)]))
    return out


def basins(P, W, base=1.6):
    """vanities (from 90 cm), single basins, a slim one for a guest wc"""
    out = []
    for n, w in enumerate(W):
        kind, d = ("vanity", .50) if w >= .9 else ("basin", .45) if w > .47 else ("basin", .22)
        for wall in P.walls:
            f = P.face(wall[2])
            for t in P.along(wall, w, .08 if d > .3 else .04):
                x, y = P.at(wall, t, d / 2 + .004); s = P.rect(x, y, w, d, f)
                if not P._in(s) or s.intersection(P.shut).area > (.03 if d < .3 else .012) or P.roof and s.intersection(P.under(1.05 if P.ease else 1.95)).area > .01: continue
                D, G = P.behind(wall, t - w / 2, t + w / 2, 2.0)
                if D: continue
                see = max((float(_unit(np.array([x, y]) - q.mid) @ q.n) for q in P.doors), default=0); keep = P.rect(x, y, w * .8 if d > .3 else .28, .50 if d > .3 else .42, f, 0, -d / 2 - (.26 if d > .3 else .22))
                if keep.intersection(P.free).area < .93 * keep.area: continue
                M = Move(base - .45 * n - 1.3 * len(G) + .5 * see - 14 * s.buffer(.05).intersection(P.shut).area + P.hint([s]), [P.item(kind, x, y, w, d, f, **(dict(bowls=(0.0,)) if kind == "vanity" and w < 1.5 else dict(bowls=(-w / 4, w / 4)) if kind == "vanity" else {}))], [s], [keep]); out += [M] if d > .3 and w >= .9 else [replace(M, score=M.score + .5, solid=[P.rect(x, y, w + .32, d, f)]), M]          # with air beside it for the lamp of the mirror, if there is any
    return out


def pans(P, base=2.0):
    out = []; w, d = .44, .56
    for wall in P.walls:
        f = P.face(wall[2])
        for t in P.along(wall, w + .26, .08) + [x for x in P.along(wall, w + .12, 9)[:2]]:
            x, y = P.at(wall, t, d / 2 + .004); s = P.rect(x, y, w, d, f); body = P.rect(x, y, w + .18, d, f)
            if not P.ok(s, 1.55) or body.intersection(P.free).area < .985 * body.area: continue
            D, G = P.behind(wall, t - w / 2, t + w / 2, 1.2); G2 = P.behind(wall, t - w / 2, t + w / 2, 2.0)[1]
            if D or G: continue
            keep = P.rect(x, y, .56, .48, f, 0, -d / 2 - .25)
            if keep.intersection(P.free).area < .93 * keep.area: continue
            first = max((float(_unit(np.array([x, y]) - q.mid) @ q.n) for q in P.doors), default=0); out.append(Move(base - .25 * len(G2) - .35 * first + P.hint([s]), [P.item("wc", x, y, w, d, f)], [P.rect(x, y, w + .10, d, f)], [keep]))
    return out


# ------------------------------------------------------------------ the rule of each use
def rule(P):
    """what a room of this use needs, in the order of its weight -> [(proposals, must it be there)]"""
    H, r, k, A = P.H, P.r, P.kind, P.clean.area - P.stop.area; flat = H.flat_of(r.key); K = H.K; t = " ".join(r.texts).upper(); has = lambda q: [o for o in flat if K[o] == q]; w = word(H, r); L = lambda f: (lambda s: f); near = lambda q: next((np.array(o.area.centroid.coords[0]) for o in (H.rooms[j] for j in has(q))), None)
    if k == "bed":
        main = max(has("bed"), key=lambda o: (bool(re.search(r"EB|E\.\s?Y", " ".join(H.rooms[o].texts))), H.rooms[o].area.area), default=r.key) == r.key; child = re.search(r"[CÇ]OCUK|[CÇ]\.\s?Y", t)
        if main and A > 7.5 or not child and A > 10.5: return [(L(beds(P, (1.7, 1.6, 1.5, 1.4))), True), (L(wardrobe(P, front=.66) + low(P)), True)] + ([(L(desks(P)), False)] if P.tall > 10 else [])
        return [(L(beds(P, (1.0, .92))), True), (L(wardrobe(P, (2.0, 1.6, 1.2, .9), front=.62)), True), (L(desks(P)), False)] + ([(L(shelves(P, (1.2, .9))), False)] if A > 10 else [])
    if k == "living":
        cook = re.search(r"M\.?\s?N[Iİ][SŞ]|MUTFAK|MTF", t) or not has("kitchen") and "OTURMA" not in t; first = [(L(kitchen(P)), True)] if cook else []; eat = lambda **k: table(P, [(1.8, .9, 6), (1.6, .9, 6), (1.4, .8, 4), (1.2, .8, 4), (.8, .8, 2)][0 if A > 26 else 2 if A > 17 else 3:], near=near("kitchen"), base=4.5, **k); food = not has("dining") and A > 14 and not ("OTURMA" in t and len(has("living")) > 1); sit = group(P, 2 if A > 17 else 1); rest = [(L(shelves(P, base=.2)), False)]
        P.other = first + [(both(P, sit, eat(every=True)), True, 3)] + rest if food else None; return first + [(L(sit), True)] + ([(eat(), False)] if food else []) + rest          # other: items tries sofa and table together too, the better room counts
    if k == "dining": return [(table(P, [(2.4, 1.0, 8), (2.1, 1.0, 8), (1.8, .9, 6), (1.6, .9, 6), (1.4, .8, 4), (1.2, .8, 4)], base=5), True)]
    if k == "kitchen": return [(L(kitchen(P)), True)] + ([(table(P, ([(1.2, .75, 4)] if A > 10.5 else []) + [(.8, .75, 2), (.7, .7, 2)], kind="breakfast", base=2.2), False)] if A > 7.5 else [])
    if k == "bath":
        if w == "wc": return [(L(pans(P, 3)), True), (L(basins(P, ((.6,) if A > 2.6 else ()) + (.45, .40))), True)]
        if w == "shower": return [(L(showers(P, [(1.2, .8), (1.0, .8), (.95, .7), (.8, .8), (.7, .7)], 4)), True)] + ([(L(pans(P, 1.0)), False)] if A > 2.4 and not has_wc(H, flat) else []) + [(L(basins(P, (.45, .40), 1.0)), False)]
        S_ = [(1.7, .75), (1.6, .7)]; wash = [(L((showers(P, S_, 1.8 if P.roof else 3.4, tub=True) if P.roof or A > 5.2 and not P.drawn else []) + showers(P, ([(1.2, .9)] if A > 4 else []) + [(1.0, .8), (.9, .9), (.8, .8), (.75, .75), (.7, .7)])), True)]; return wash + [(L(pans(P)), True), (L(basins(P, ((1.4,) if A > 7 else ()) + ((1.2,) if A > 5 else ()) + ((.9,) if A > 4 else ()) + (.6, .55, .45))), True)]
    if k == "hall": return [(L(wardrobe(P, (2.4, 2.0, 1.6, 1.2, .9), .58, .95)), False)] if A > 6 else [(L(wardrobe(P, (1.6, 1.2, .9), .38, .92)), False)] if A > 3.5 else []
    if k == "office":
        n = int(np.clip(A / 6.5, 1, 6)) if re.search(r"B[UÜ]RO|OF[Iİ]S", t) else 1
        if n > 1: return ([(table(P, [(2.4, 1.1, 8), (1.8, 1.0, 6)], kind="meeting", base=4), False)] if A > 34 else []) + [(L(desks(P, (1.5, 1.3), .72, "worktop")), k == 0) for k in range(n)] + [(L(shelves(P, base=1.0)), False)] * 2
        return [(L(desks(P, (1.4, 1.2, 1.0), base=3)), True), (L(shelves(P, (1.5, 1.2, .9), base=1.0) + low(P)), False)] + ([(L(seat(P)), False)] if A > 6 else [])
    if k == "studio": return [(L(desks(P, (1.4, 1.2, 1.0), base=3)), True), (L(seat(P)), False), (L(shelves(P, (1.5, 1.2, .9), base=1.0)), False)]
    if k == "play": return [(L(group(P, 1)), False), (L(one(P, "toys", (1.6, 1.2), .40, .8, .6, lambda w, wall, t, p: 2 + w, window=True)), True), (table(P, [(.9, .6, 4)], kind="playtable", base=2), True), (L(shelves(P)), False)]
    if k == "meeting": return [(table(P, [(3.2, 1.2, 10), (2.4, 1.1, 8), (1.8, 1.0, 6), (1.4, .9, 4)], kind="meeting", base=5), True), (L(shelves(P)), False)]
    if k == "dressing": return [(L(wardrobe(P, front=.7)), j == 0) for j in range(3)]
    if k == "store": return [(racks(P), False)] * int(np.clip(round(A / 5), 1, 9))
    if k == "laundry": return [(L(one(P, "laundry", (2.4, 1.9, 1.3), .62, .95, .8, lambda w, wall, t, p: 2 + w, window=True)), True), (L(one(P, "rack", (1.2, .9), .40, 1.95, .6, lambda w, wall, t, p: .5 + w)), False)]
    if k == "garage": return [(park(P), j == 0) for j in range(int(np.clip(A // 13, 1, 12)))]
    return []


def racks(P):
    """racks stand in a row, side by side along the long closed walls"""
    foot = unary_union([k.buffer(.28, join_style=2) for k in P.steps]); shaft = [(a + u * .3 * l, u, n, L - .3 * l - .3 * q) for a, u, n, L in P.walls for l, q in [P.outer((a, u, n, L))] if not (l and q)]          # not at a pier or a shaft that stands into the room, nor flush with such a corner: there they look as if they stood free
    base = [m for m in one(P, "rack", (2.0, 1.6, 1.2, .9), .46, 1.95, .75, lambda w, wall, t, p: w + .16 * min(wall[3], 8) + .3 * (min(t - w / 2, wall[3] - t - w / 2) < .06), use=.9, walls=shaft) if not m.solid[0].intersects(foot)]          # 1 m free before a stair
    G = np.array([m.solid[0] for m in base], object); F_ = np.array([m.items[0].face for m in base]); V = np.array([m.score for m in base])
    def f(state):
        v = V.copy()
        for o in state.items: gap = shapely.distance(G, turned(o.x, o.y, o.w, o.d, o.face)); v += np.where(gap < .002, -50, 0) +  np.where((gap < .12) & (np.cos(np.radians(F_ - o.face)) > .99), 1.2, 0) - np.where((gap >= .12) & (gap < .7), .8, 0)
        return [replace(base[k], score=float(v[k])) for k in np.argsort(-v, kind="stable")[:220] if v[k] > -9] if len(base) else []
    return f


def has_wc(H, flat): return any(H.K[o] == "bath" and re.search(r"WC|W\.C|BANYO", " ".join(H.rooms[o].texts).upper()) for o in flat)


def seat(P):
    """a place to read: a small sofa, or one armchair in a corner with light"""
    aw, ad = big("armchair"); sw, sd = big("sofa2", 1.5); rate = lambda b: lambda w, wall, t, p: b - .2 * min(P.sun(p), 4) - .4 * doorward(P, wall); S_ = one(P, "sofa2", (1.5,), sd, 1.1, .6, rate(2.2), off=.08, window=True)
    for m in S_: m.solid = [P.rect(m.items[0].x, m.items[0].y, sw, sd, m.items[0].face)]
    return [m for m in S_ if P.ok(m.solid[0])] + one(P, "armchair", (aw,), ad, 1.1, .5, rate(1.2), off=.12, window=True)


def park(P):
    def f(state):
        out = []; r = P.clean.minimum_rotated_rectangle.exterior.coords; a0 = math.degrees(math.atan2(r[1][1] - r[0][1], r[1][0] - r[0][0])); x0, y0, x1, y1 = P.clean.bounds; O = [q.mid for q in P.exits if q.w > 1.9]
        for a in (a0, a0 + 90, a0 + 180, a0 + 270):
            for x in np.arange(x0 + .9, x1 - .85, .2):
                for y in np.arange(y0 + .9, y1 - .85, .2):
                    s = P.rect(x, y, 1.85, 4.45, a); z = P.rect(x, y, 2.45, 4.7, a)
                    if P.ok(s, 1.7) and z.intersection(P.free).area > .97 * z.area: v = np.array([math.sin(math.radians(a)), -math.cos(math.radians(a))]); out.append(Move(3 + .5 * max((float(_unit(o - (x, y)) @ v) for o in O), default=0) - .05 * math.hypot(x - x0, y - y0), [P.item("car", x, y, 1.85, 4.45, a % 360)], [s], [P.rect(x, y, .45, 2.0, a, -1.16, 0)]))
        return out
    return f


# ------------------------------------------------------------------ the furniture of the building
_ME = b"rules 2 " + open(__file__, "rb").read()          # the rules as they were when this program started


def carry(H, L, a, b, T):
    """the furniture of room a laid into room b, turned or mirrored as the room is"""
    A, ca, cb, m, q = T; out = []
    for i in L:
        i = copy.deepcopy(i); v = np.array([math.sin(math.radians(i.face)), -math.cos(math.radians(i.face))]); x, y = A @ (np.array([i.x, i.y]) - ca) + cb; v = A @ v; f = math.degrees(math.atan2(v[0], -v[1])) % 360; o = {k: j for k, j in i.opt.items() if k not in ("settled", "pair", "turn")}; w = i.w
        if m < 0:                                                # seen in a mirror left and right change places
            for k in ("sink", "hob", "dish", "fridge"):
                if k in o: o[k] = w - o[k]
            if "upper" in o: o["upper"] = [(w - p1, w - p0) for p0, p1 in o["upper"]][::-1]
            if "still" in o and isinstance(o["still"], list): o["still"] = [(w - t, k) for t, k in o["still"]]
            if "joint" in o: o["joint"] = tuple(o["joint"])[::-1]
            if "bowls" in o: o["bowls"] = tuple(-k for k in o["bowls"])[::-1]
            if "glass" in o: o["glass"] = tuple(dict(left="right", right="left").get(k, k) for k in o["glass"])
            if "open" in o and isinstance(o["open"], str): o["open"] = dict(left="right", right="left")[o["open"]]
            if i.kind == "tub_corner": f, i.w, i.d = (f - 90) % 360, i.d, i.w
        out.append(replace(i, room=b.key, x=float(x), y=float(y), face=f, z=b.z0, opt=o))
    return out


def clear(P, L, old=None):
    """do these pieces stand free in this room: on its floor, not in its doors. old: the room they come from and its pieces; what a layout by hand allows itself there it may do here"""
    def off(P, i): s = turned(i.x, i.y, i.w, i.d, i.face); return max([s.area - s.intersection(P.free.buffer(.05)).area - .03 * s.area] + [s.intersection(z).area - .012 for z in P.zones])
    high = lambda i: i.opt.get("high", dict(closet=2.1, shelf=2.1, tall=2.25, rack=1.95).get(i.kind, 0))
    if any(P.dims(turned(i.x, i.y, i.w, i.d, i.face), high(i)) for i in L): return False          # the window of this room lies a little elsewhere
    return all(off(P, i) < max(0.0, off(old[0], j) + .03 if old and off(old[0], j) > 0 else 0) + 1e-6 for i, j in zip(L, old[1] if old else L) if i.kind != "free")


def items(S, site, fresh=False):
    """the furniture of every room on every shown floor: drawn or laid out by hand first, then carried over to equal rooms, then by rule. Kept in <work>/whole.pkl as long as rooms and rules stay the same"""
    H = house(site, S); base = S.layout(site); h = hashlib.sha256(_ME + json.dumps(sizes(), sort_keys=True).encode()); [h.update(f"{k} {H.K[k]} {r.area.wkt} {[(q.mid.round(2).tolist(), q.glass) for q in H.gap[k]]}".encode()) for k, r in H.rooms.items()]; h.update(repr([(i.kind, i.room, round(i.x, 3), round(i.y, 3), round(i.face), i.w, i.d) for i in base]).encode()); h = h.hexdigest(); f = f"{site['out']}/whole.pkl"
    if os.path.exists(f) and not fresh:
        k, own, notes = pickle.load(open(f, "rb"))
        if k == h: H.notes = notes; return base + own
    laid = {}; [laid.setdefault(i.room, []).append(i) for i in base]; own = []; H.notes = {}; U = {k: u for u in unique(site, S) for k in u.keys}; done = {k: [copy.deepcopy(i) for i in v] for k, v in laid.items()}
    order = sorted((k for q in floors(site, S) for k in q.keys if k not in laid), key=lambda k: (U.get(k) is None or U[k].key != k, H.rooms[k].z0))
    for k in order:
        r = H.rooms[k]
        if H.K[k] in OUT or H.K[k] in ("stairs", "technical") or r.area.area < 1.1: continue
        P = Plan(H, r); new = None
        if H.K[k] == "shop":                                    # it is fitted out by the kit (dress/comfort.py shop): only the floor before its inner stair is kept
            own += [P.item("free", *q.centroid.coords[0], q.bounds[2] - q.bounds[0], q.bounds[3] - q.bounds[1], 0) for q in P.steps]; H.notes[k] = "fitted out by the kit"; continue
        for j in (U[k].keys if k in U else []):
            if j == k or j not in done or not done[j]: continue
            T = fits(H, H.rooms[j], r); c = carry(H, done[j], H.rooms[j], r, T) if T else None
            if c and clear(P, c, (Plan(H, H.rooms[j]), done[j])): new = c; H.notes[k] = f"as {j}"; break
        if new is None:
            best = None
            for P.ease in (0, 1) if P.roof else (0,):
                P.other = None; R = rule(P)
                for W_ in (R, P.other) if P.other else (R,):
                    s = P.solve(W_); v = s.score > 0, P.way >= .6, P.way > 0, s.score
                    if best is None or v > best[0]: best = v, s, P.way
                if R and best[0][0] and best[0][1]: break
            new = best[1].items; H.notes[k] = f"by rule, ways {best[2] * 100:.0f} cm" if new else "nothing fits"
        done[k] = new; own += new
    tmp = f"{f}.{os.getpid()}"; pickle.dump((h, own, H.notes), open(tmp, "wb")); os.replace(tmp, f); return S.layout(site) + copy.deepcopy(own)


# ------------------------------------------------------------------ rooms the kit had no hand for
def room_stairs(F, r, its):
    """a stair hall: nothing that narrows it. A mat before every door of a flat, light, a plant where a corner is left over"""
    for q in F.gap[r.key]:
        if q.glass or not .85 < q.w < 1.25: continue
        k = next((o for d in (.12, .2, .3, .42) for o in F.rooms.values() if o is not r and o.z0 == r.z0 and o.area.contains(Point(q.mid - q.n * d))), None)
        if k and F.s["kinds"][k.key] in ("hall", "living", "office", "kitchen") and F.level(r, turned(*(q.mid + q.n * .40), .8, .5, math.degrees(math.atan2(q.n[0], -q.n[1])))): F.doormat(*(q.mid + q.n * .40), r.z0, math.degrees(math.atan2(q.n[0], -q.n[1])))
    x0, y0, x1, y1 = r.area.bounds; put = []; inner = r.area.buffer(-.35)
    for x in np.arange(x0 + .4, x1, .3):                        # lamps where there is a ceiling: over the landing, not in the well
        for y in np.arange(y0 + .4, y1, .3):
            if inner.contains(Point(x, y)) and all(math.dist((x, y), p) > 1.5 for p in put) and all(h and abs(h[0] - .5) < .05 for a, b in ((0, 0), (.13, 0), (-.13, 0), (0, .13), (0, -.13)) for h in [F.ray((x + a, y + b, r.z1 - .5), (0, 0, 1), 1.2)]): put.append((x, y))
    if put: F.spots(r, put, 3300)
    else: from .comfort import wall_lamps; wall_lamps(F, r)          # no flat ceiling, as under a roof: two lamps on the walls


def room_store(F, r, its):
    """a store of a house: plain metal racks with boxes, baskets and bins, lamps at the ceiling"""
    for k, i in enumerate(i for i in its if i.kind == "rack"): rack(F, r, i, k)
    x0, y0, x1, y1 = r.area.bounds; F.spots(r, [(x, y) for x in np.arange(x0 + .8, x1, 2.2) for y in np.arange(y0 + .8, y1, 2.2) if r.area.buffer(-.4).contains(Point(x, y))], 4000)


def rack(F, r, i, seed=0):
    """posts of angle steel, five boards, and what people keep: cartons, lidded boxes, baskets, a few jars; every one another size, with air between them"""
    from .shapes import Group
    g = Group("bookcase"); s = F.S; m = s["metal"]; X, D = i.w / 2, i.d / 2; H = min(1.95, r.z1 - r.z0 - .12); n = 5; h = (H - .12) / n; rng = np.random.default_rng([sum(map(ord, i.room)) % 997, seed]); card = [dict(kind="lacquer", colour=c, gloss=.12) for c in ("#b8996f", "#c4a77e", "#a98a62")]; bins = [dict(kind="lacquer", colour=c, gloss=.35) for c in ("#d9d6cd", "#7c858a", "#4c5358", "#a9aca6")]; weave = s.get("cane", dict(kind="cane", colour="#b58f60"))
    for x in ((-X, X) if i.w < 1.3 else (-X, 0, X)):
        for y in (-D, D): e, q = -1 if x > 0 else 1, -1 if y > 0 else 1; x_ = x if x else -.02; g.block((min(x_, x_ + e * .035), min(y, y + q * .003), 0), (max(x_, x_ + e * .035), max(y, y + q * .003), H), m, 0); g.block((min(x_, x_ + e * .003), min(y, y + q * .035), 0), (max(x_, x_ + e * .003), max(y, y + q * .035), H), m, 0)
    for k in range(n + 1): z = .12 + k * h - (.0 if k < n else .012); g.block((-X + .002, -D + .002, z - .03), (X - .002, -D + .005, z), m, 0); g.block((-X + .002, D - .005, z - .03), (X - .002, D - .002, z), m, 0); g.block((-X + .004, -D + .005, z - .012), (X - .004, D - .005, z), s["wood"] if k % 5 else m, .001, grain=0)
    for k in range(n):
        x, z = -X + .06, .12 + k * h + .0005
        while x < X - .25:
            c = rng.random(); w = min(float(rng.uniform(.26, .48)), X - .05 - x); d = float(rng.uniform(.30, i.d - .06)); e = float(rng.uniform(.45, .82)) * (h - .05); y = float(rng.uniform(-.02, .02))
            if c < .42:
                b = card[int(rng.integers(3))]; g.block((x, y - d / 2, z), (x + w, y + d / 2, z + e), b, .002); g.block((x + w / 2 - .024, y - d / 2 - .0006, z + e * .55), (x + w / 2 + .024, y + d / 2, z + e + .0006), dict(kind="lacquer", colour="#cdb78f", gloss=.5), 0)          # a carton with its tape
                if e < .5 * h and rng.random() < .7: q = w * .8; g.block((x + .03, y - d * .4, z + e + .001), (x + .03 + q, y + d * .4, z + e + min(.8 * e, h - e - .07)), card[int(rng.integers(3))], .002)
            elif c < .74: b = bins[int(rng.integers(4))]; g.loft([np.c_[_rr(w * a, d * a, .03) + (x + w / 2, y), np.full(28, z + v)] for v, a in ((0, .88), (e - .03, .97), (e - .028, 1.0), (e, 1.0), (e + .004, .96))], b, smooth=35)          # a bin with its lid
            elif c < .88: g.loft([np.c_[_rr(w * a, d * a, .05) + (x + w / 2, y), np.full(28, z + v)] for v, a in ((0, .86), (e * .6, .97), (e * .8, 1.0), (e * .8, .95), (e * .3, .90))], weave, smooth=40)          # a basket
            x += w + float(rng.uniform(.02, .16))
    F.put(g, i.x, i.y, r.z0, i.face)


def _rr(w, d, r):
    """a rectangle with round corners, 28 points"""
    k = np.linspace(0, math.pi / 2, 7); c = lambda x, y, a: np.c_[x + r * np.cos(k + a), y + r * np.sin(k + a)]; return np.vstack([c(w / 2 - r, d / 2 - r, 0), c(-w / 2 + r, d / 2 - r, math.pi / 2), c(-w / 2 + r, -d / 2 + r, math.pi), c(w / 2 - r, -d / 2 + r, 1.5 * math.pi)])


def room_garage(F, r, its):
    """cars in their places, a rack at a wall, even light"""
    from . import garden as G
    P = []
    for k, i in enumerate(i for i in its if i.kind == "car"): x, y = F.f.out([(i.x, i.y)])[0]; v = np.array([math.sin(math.radians(i.face)), -math.cos(math.radians(i.face))]); p, q = F.f.out([(i.x, i.y), (i.x + v[0], i.y + v[1])]); w = q - p; P.append((float(x), float(y), r.z0 + F.f.dz, math.degrees(math.atan2(w[0], -w[1])), ("graphite", "compact silver", "white")[k % 3] if "white" in G.PAINT else ("graphite", "compact silver")[k % 2]))
    from .build import collection
    if P: G.cars(P, collection("furniture"))
    room_store(F, r, its)


def room_play(F, r, its):
    """a room to play in: a low table with stools, open boxes, soft seats"""
    from . import things as T
    from .shapes import Group
    s = F.S; rest = [i for i in its if i.kind not in ("toys", "playtable")]; F.room_living(r, rest)
    for i in its:
        if i.kind == "playtable":
            g = Group("table"); g.block((-i.w / 2, -i.d / 2, .48), (i.w / 2, i.d / 2, .505), s["wood"], .006); [g.lathe([(.020, 0), (.026, .47)], s["wood"], at=(x, y, 0), n=20) for x in (-i.w / 2 + .06, i.w / 2 - .06) for y in (-i.d / 2 + .06, i.d / 2 - .06)]; F.put(g, i.x, i.y, r.z0, i.face)
            for k, (x, y) in enumerate(((-.24, -.46), (.22, -.48), (-.20, .47), (.26, .45))): q = Group("stool"); q.lathe([(.0005, .27), (.15, .27), (.155, .28), (.155, .295), (.15, .30), (.0005, .30)], s[("wool", "accent", "linen", "wood")[k]] if k < 3 and ("wool", "accent", "linen")[k] in s else s["wood"], n=48); [q.tube([(.10 * math.cos(a), .10 * math.sin(a), .27), (.125 * math.cos(a), .125 * math.sin(a), 0)], .012, s["wood"], n=12) for a in np.radians([30, 150, 270])]; F.put(q, *F.off(i, x, y), r.z0, 0)
        elif i.kind == "toys":
            g = Group("bookcase"); X, D, h = i.w / 2, i.d / 2, .72; n = max(2, round(i.w / .4)); L = i.w / n; m = s["wood"]; rng = np.random.default_rng(5); [g.block((-X + k * L - (.009 if 0 < k < n else 0 if k == 0 else .018), -D, 0), (-X + k * L + (.009 if 0 < k < n else .018 if k == 0 else 0), D, h), m, .001) for k in range(n + 1)]; [g.block((-X, -D, z), (X, D, z + .018), m, .001, grain=0) for z in (.02, .36, h - .018)]
            for k in range(n):
                for z in (.04, .38):
                    if rng.random() < .62: c = s[str(rng.choice([q for q in ("accent", "linen", "wool") if q in s]))]; T.pad(g, (-X + k * L + .025, -D + .012, z), (-X + (k + 1) * L - .025, D - .02, z + .22), c, .02, .004)
                    else: T.books(g, (-X + k * L + .04, 0, z), 5, lying=False, seed=int(rng.integers(99)), tones=F.D.get("books", ("#d8cfc0",)))
            F.put(g, i.x, i.y, r.z0, i.face)


def room_technical(F, r, its):
    """a plant room: only light, its machines are not in the clay"""
    F.spots(r, [r.area.representative_point().coords[0]], 4000)


# ------------------------------------------------------------------ balconies and roof terraces
def decks(F):
    """the floors of a building in the open, closed by guards or low walls, at least 90 cm deep, that one enters through a door of a room -> [(outline, level, [floor before each door], share of the outline that is guarded)]"""
    from . import comfort as C
    if "_decks" in vars(F): return F._decks
    out = []; P = F.parts; solid = [p for p in P if p.kind in ("wall", "column", "beam", "guard", "roof", "frame", "glass", "door", "timber", "stair", "equipment", "furniture")]; ground = [p for p in P if p.kind in ("slab", "paving", "roof", "wall", "beam", "stair")]; cut = {}
    for r in F.rooms.values():
        for q in F.gap[r.key]:
            if q.glass and not C.is_door(F, r, q) or any(o is not r and abs(o.z0 - r.z0) < .4 and o.area.buffer(.05).contains(Point(q.mid - q.n * d)) for o in F.rooms.values() for d in (.3, .5, .7)): continue
            s = next(((q.mid - q.n * d, k) for d in (.75, .60, .95, .50) for k in [F.ray((*(q.mid - q.n * d), r.z0 + 1.0), (0, 0, -1), 1.5)] if k and k[1][2] > .97 and .6 < k[0] < 1.35), None)
            if not s: continue
            z = round(r.z0 + 1.0 - s[0 + 1][0], 3); k = next((c for c in cut if abs(c - z) < .03), None)
            if k is None: k = z; cut[k] = tags.cut_at(ground, z - .02).buffer(.004, join_style=2) - unary_union([tags.cut_at(solid, z + h) for h in (.06, .45, .75)]).buffer(.012, join_style=2) - unary_union([o.reach for o in F.rooms.values() if abs(o.z0 - r.z0) < .4])
            g = next((p for p in polys(cut[k].buffer(-.04, join_style=2).buffer(.04, join_style=2)) if p.buffer(.02).contains(Point(s[0]))), None)
            if g is None or g.buffer(-.44).is_empty or g.area < 1.6: continue
            leaf = C.leaf(F, r, q) if q.w > 1.7 else (q.a, q.b); a, b = leaf or (q.a, q.b); door = Polygon([a, b, b - q.n * 1.10, a - q.n * 1.10]); d = next((d for d in out if abs(d[1] - z) < .03 and d[0].intersection(g).area > .5 * g.area), None)
            if d: d[2].append(door); continue
            shut = lambda h: g.exterior.intersection(tags.cut_at([p for p in P if p.kind in ("guard", "wall", "column", "roof", "glass", "frame", "door", "beam")], z + h).buffer(.16)).length / g.exterior.length; shut(1.7) < .85 and out.append((g, z, [door], shut(.45)))          # closed up to the head it is a room without a name, no balcony
    F._decks = [d for d in out if d[3] > .75]; return F._decks


def open_air(F):
    """the last step of furnishing a whole building: what the project puts outside by hand, then every balcony and roof terrace it left bare: a table with four chairs, on a smaller one two chairs with a small table, one or two pots. Doors and the way along them stay free. Seen from above (dress/floors.py) only what stands on the building is kept"""
    H = F.s.get("_house")
    if H is None or getattr(F, "aired", False) or F.f is not F.s["frames"][H.S.MAIN]: return
    import bpy
    F.aired = True; above = "lamp_over" in vars(F); had = len(F.made); old = set(bpy.context.scene.objects) if above else (); at = lambda g: F.f.into(np.array([[*g.root.location][:2]]))[0]
    if hasattr(H.S, "outside"): H.S.outside(F)
    if above:
        keep = []
        for g in (g for g in F.made[had:] if hasattr(g, "root")):
            p = at(g); z = g.root.location.z - F.f.dz; k = F.ray((*p, z + .25), (0, 0, -1), .6)
            if k: keep.append(g)
        F.made[had:] = keep; own = {o for g in F.made for o in g.obs} | {g.root for g in F.made if hasattr(g, "root")}; [bpy.data.objects.remove(o) for o in set(bpy.context.scene.objects) - old - own]          # what lies in the store of the plants stays
    hand = [(Point(at(g)), g.root.location.z - F.f.dz) for g in F.made[had:] if hasattr(g, "root")]
    for n, (g, z, doors, _) in enumerate(sorted(decks(F), key=lambda d: (round(d[1], 1), -d[0].area))):
        if any(abs(z - h) < .8 and g.buffer(.05).contains(p) for p, h in hand): continue
        deck(F, g, z, doors, n)


def deck(F, g, z, doors, n):
    """furniture for one terrace (outline g at the level z). n: which one it is; every one is another household's"""
    free = g.buffer(-.07, join_style=2) - unary_union(doors); r = g.minimum_rotated_rectangle.exterior.coords; e = max(zip(r, r[1:]), key=lambda k: math.dist(*k)); a0 = math.degrees(math.atan2(e[1][1] - e[0][1], e[1][0] - e[0][0])); x0, y0, x1, y1 = g.bounds; mid = np.array(g.centroid.coords[0]); door = unary_union(doors); full = []
    P = np.stack(np.meshgrid(np.arange(x0 + .1, x1, .08), np.arange(y0 + .1, y1, .08)), -1).reshape(-1, 2); P = P[shapely.contains_xy(g, P)]; view = np.array(door.centroid.coords[0]) if not door.is_empty else mid
    def place(w, d, rate, turns=(0, 90, 180, 270), cross=False):
        """the best place for a rectangle of w x d, its front to -y; cross: for a table with a chair at each of its four sides, d = how wide these are"""
        best = None; shapely.prepare(free)
        for t in turns:
            q = np.array((turned(0, 0, w, d, a0 + t) | turned(0, 0, d, w, a0 + t) if cross else turned(0, 0, w, d, a0 + t)).exterior.coords); hit = P[shapely.contains(free, shapely.polygons(P[:, None] + q[None]))]
            for c in hit: v = rate(c, a0 + t); best = (v, c, a0 + t) if best is None or v > best[0] else best
        return best
    ahead = lambda f: np.array([math.sin(math.radians(f)), -math.cos(math.radians(f))]); edge = g.exterior; far = lambda c: min(float(np.linalg.norm(c - view)), 4.0)
    if g.area > 8.5 and (b := place(2.44, .68, lambda c, f: .8 * min(edge.distance(Point(c)), 1.6) - .25 * float(np.linalg.norm(c - mid)), (45, 0), True) or place(2.10, .68, lambda c, f: min(edge.distance(Point(c)), 1.6), (45, 0), True)):          # a round table and four chairs
        c, f = b[1], b[2]; k = .50 if free.buffer(.02).contains(turned(*c, 2.44, .68, f) | turned(*c, .68, 2.44, f)) else .36; F.table_out(*map(float, c), z, k, .73, ("bowl", "glass") if n % 2 else ("glass", "book")); [F.seat_out(*map(float, c + ahead(f + 90 * i) * -(k + .31)), z, f + 90 * i + (4, -5, 2, -3)[i], w=.62) for i in range(4)]; full.append(Point(c).buffer(k + .70))
        s = place(1.62, 1.75, lambda c, f: far(c) - .8 * edge.distance(Point(c - ahead(f) * .8)), (0, 90, 180, 270)) if g.area > 20 and not (free := free - full[0].buffer(.55)).is_empty else None          # a really large one has a sofa too
        if s: c, f = s[1], s[2]; b_ = c - ahead(f) * .42; F.seat_out(*map(float, b_), z, f, 1.55, "outdoor sofa", pillow=1); F.table_out(*map(float, c + ahead(f) * .58), z, .27, .36, ("book", "bowl")); full.append(turned(*c, 1.62, 1.75, f))
    elif b := place(1.62, .95, lambda c, f: .5 * far(c) - 1.5 * edge.distance(Point(c - ahead(f) * .47)) + .2 * float(ahead(f) @ _unit(mid - c)), (0, 90, 180, 270)) if g.area > 3.2 else None:          # two chairs side by side, their backs to a wall or a guard, the table between them
        c, f = b[1], b[2]; u = np.array([math.cos(math.radians(f)), math.sin(math.radians(f))]); [F.seat_out(*map(float, c + u * s * .52 - ahead(f) * .04), z, f - 7 * s, w=.60) for s in (-1, 1)]; F.table_out(*map(float, c + ahead(f) * .10), z, .19, .44, ("glass",) if n % 2 else ("book",)); full.append(turned(*c, 1.62, .95, f))
    elif b := place(2.05, .72, lambda c, f: .5 * far(c) - edge.distance(turned(*c, 2.05, .72, f)), (0, 90)):          # a slim balcony: they look at each other along it
        c, f = b[1], b[2]; u = np.array([math.cos(math.radians(f)), math.sin(math.radians(f))]); [F.seat_out(*map(float, c + u * s * .62), z, f - 90 * s, w=.60) for s in (-1, 1)]; F.table_out(*map(float, c + u * .0), z, .17, .44, ("glass",)); full.append(turned(*c, 2.05, .72, f))
    elif b := place(.72, .90, lambda c, f: far(c), (0, 90, 180, 270)): F.seat_out(*map(float, b[1]), z, b[2], w=.62); full.append(turned(*b[1], .72, .90, b[2]))
    C_ = np.asarray(g.simplify(.12).exterior.coords)[:-1]; put = []          # pots in the corners, away from the doors
    for i, c in enumerate(C_):
        a, b = C_[i - 1] - c, C_[(i + 1) % len(C_)] - c; a, b = _unit(a), _unit(b); p = c + (a + b) * .34
        if abs(a @ b) < .5 and g.buffer(-.24).contains(Point(p)) and door.distance(Point(p)) > .32 and not any(q.distance(Point(p)) < .26 for q in full): put.append(p)
    put.sort(key=lambda p: -far(p))
    for k, p in enumerate(put[:2 if g.area > 5 else 1]): F.pot_out(*map(float, p), z, n + 3 * k + 1, 1.5 if g.area > 8 else 1.25, size=.95 if g.area > 8 else .72, grass=(k + n) % 2 == 1)


# ------------------------------------------------------------------ to look at it
COL = dict(bed2=(196, 206, 226), bed1=(196, 206, 226), night=(222, 214, 196), closet=(214, 196, 170), shelf=(204, 186, 160), rack=(190, 190, 186), desk=(222, 200, 166), worktop=(222, 200, 166), sofa3=(190, 212, 190), sofa2=(190, 212, 190), armchair=(206, 224, 200), coffee=(228, 214, 186), tv=(170, 170, 176), dining=(232, 208, 170), breakfast=(232, 208, 170), meeting=(232, 208, 170), run=(222, 222, 214), tall=(196, 196, 190), wc=(236, 244, 250), basin=(206, 228, 240), vanity=(206, 228, 240), shower=(190, 220, 236), tub=(190, 220, 236), laundry=(222, 222, 214))


def picture(H, f, L, path, px=1700):
    """one floor from above: outlines, names, furniture with a line at its front, doors with their floor, windows"""
    from clay import look
    R = [H.rooms[k] for k in H.rooms if H.rooms[k].storey == f.storey]; b = np.array([r.area.bounds for r in R]); c = look.Canvas((b[:, 0].min() - .5, b[:, 1].min() - .5, b[:, 2].max() + .5, b[:, 3].max() + .5), px); U = {k: u.name for u in H._unique for k in u.keys}
    for r in R:
        c.poly(r.area, (250, 249, 245), (70, 70, 70), 2); up, hole, way = H.solid(r)
        if not up.is_empty: c.poly(up, (214, 208, 200), (150, 140, 130))
        if not hole.is_empty: c.poly(hole, (120, 116, 112), (90, 90, 90))
        if H.K[r.key] not in OUT and H.low(r, 1.9).area > .3: c.poly(H.low(r, 1.9) & r.area, (232, 226, 238), None)
        P = Plan(H, r) if H.K[r.key] not in OUT and r.area.area > 1.1 else None
        for z in P.zones + P.steps if P else (): c.poly(z & r.area.buffer(.1), (253, 236, 222), None)
        for q in H.gap[r.key]: c.line([q.a, q.b], (40, 130, 220) if q.glass else (230, 90, 30), 5)
    for i in L:
        if i.room not in H.rooms or H.rooms[i.room].storey != f.storey: continue
        g = turned(i.x, i.y, i.w, i.d, i.face); i.kind == "free" and c.poly(g, None, (190, 190, 190)) or i.kind != "free" and c.poly(g, COL.get(i.kind, (220, 220, 220)), (90, 80, 70), 1); a = math.radians(i.face); u, v = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)]); p = np.array([i.x, i.y]) + v * (i.d / 2 - .03)
        if i.kind != "free": c.line([p - u * i.w * .45, p + u * i.w * .45], (200, 50, 50), 2)
        for k, col in (("sink", (40, 110, 200)), ("hob", (20, 20, 20)), ("dish", (120, 160, 120)), ("fridge", (150, 90, 170))):
            if k in i.opt: q = np.array([i.x, i.y]) + u * (i.opt[k] - i.w / 2); c.poly(turned(*q, .5, .42, i.face), None, col, 2)
        if i.kind in ("dining", "breakfast", "meeting"): c.poly(turned(i.x, i.y, i.w, i.d + 1.5, i.face), None, (220, 200, 170), 1)
        c.text((i.x - .16, i.y - .05), i.kind, (60, 50, 40), 11)
    for r in R: q = r.area.representative_point(); c.text((r.area.bounds[0] + .08, r.area.bounds[3] - .24), f"{U.get(r.key, r.key.split('/')[-1])} {r.area.area:.1f}", (40, 80, 170), 14)
    c.grid(1); c.save(path); return path


def dry(S, site, styles, only=None, cloth=False):
    """all furniture of the shown floors in some styles, without cloth (quick) or with it (a duvet hangs a hand wider than its bed): errors, clashes, places nobody can use"""
    import bpy, traceback
    from . import check, furnish as FF, render as R, things as T
    if not cloth: T.drape = lambda *a, **k: None; T.duvet = lambda g, *a, **k: g.block((-.5, -.5, .5), (.5, .5, .55), dict(kind="lacquer", colour="#cccccc")); T.cushion = lambda g, w, h, t, mat, at=(0, 0, 0), **k: g.block((at[0] - w / 2, at[1] - .05, at[2]), (at[0] + w / 2, at[1] + .05, at[2] + h), mat); T.rug = lambda g, w, d, s, how="loop", **k: g.block((-w / 2, -d / 2, 0), (w / 2, d / 2, .01), dict(kind="lacquer", colour="#cccccc")); FF.W.loops = lambda *a, **k: None
    H = house(site, S); shown = [k for f in floors(site, S) for k in f.keys if H.K[k] not in OUT]; bad = 0
    for st in styles:
        while int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6 < 5: time.sleep(5)
        bpy.ops.wm.read_factory_settings(use_empty=True); f = FF.Furnish(site, S.MAIN, items(S, site), R.style(st)); t = time.time(); f.levers = lambda: None
        for k in shown:
            if only and k not in only and H.K[k] not in only: continue
            n = len(f.made)
            try: f.run([k])
            except Exception as x: bad += 1; print("!!", st, k, H.K[k], type(x).__name__, x); print("".join(traceback.format_exc().splitlines(True)[-7:]))
            if len(f.made) - n < 3: print(f"  !! {k} ({H.K[k]}) has only {len(f.made) - n} things")
        print(f"{st}: {len(f.made)} things in {time.time() - t:.0f} s"); bad += len(check.clashes(f))
    return bad


def main(a):
    import importlib
    S = importlib.import_module(f"projects.{a[0]}.scene"); t = time.time(); site = S.site(); H = house(site, S); U = unique(site, S); F = floors(site, S); print(f"{a[0]}: {len(H.rooms)} rooms, {len(U)} different ones, {len(F)} different floors ({time.time() - t:.0f} s)")
    if len(a) > 1 and a[1] in ("dry", "cloth"): sys.exit(1 if dry(S, site, a[2].split(",") if len(a) > 2 else STYLES, a[3].split(",") if len(a) > 3 else None, a[1] == "cloth") else 0)
    for f in F: print(f"  floor {f.name}: {', '.join(f.storeys)}  {f.z0:.2f} to {f.z1:.2f}")
    t = time.time(); L = items(S, site, fresh="fresh" in a); print(f"  furnished in {time.time() - t:.0f} s")
    for u in U: n = [i.kind for i in L if i.room == u.key]; print(f"  {u.name:24s} {u.kind:9s} {u.area:6.1f} m2  x{len(u.keys)}  {u.key:22s} {H.notes.get(u.key, 'by hand' if n else ''):24s} {', '.join(n)}")
    for f in F: print("  ", picture(H, f, L, f"{site['out']}/whole_{f.name}.png"))


if __name__ == "__main__": main(sys.argv[1:])
