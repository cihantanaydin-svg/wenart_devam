"""Rooms found from the finished clay, and a tag on every face of the building: which space it looks at, and wall, floor, ceiling or reveal.
A surface may be split for its tag, it is never moved (dress/check.py proves it on the finished scene)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree
from clay.solid import clean, polys
from clay.world import mesh

BODY = ("wall", "glass", "frame", "slab")       # what closes a room at the height of a door head


def cut_at(parts, z):
    """the outline of some parts at one height"""
    out = []
    for p in parts:
        b = p.solid.bounding_box()
        if b[2] < z < b[5]:
            q = [Polygon(c) for c in p.solid.slice(float(z)).to_polygons() if len(c) > 2]
            q = [(g.buffer(0), g.exterior.is_ccw) for g in q]; full, open_ = unary_union([g for g, k in q if k]), unary_union([g for g, k in q if not k]); out.append(unary_union([full - open_, *(g for g, k in q if k and any(g.within(h) for h, j in q if not j))]))          # a column that stands free in a room lies in the hole of the outer walls
    return unary_union(out)


@dataclass
class Room:
    key: str                # ground/living
    storey: str
    area: object            # outline in the frame of the building
    z0: float
    z1: float
    texts: list = field(default_factory=list)
    reach: object = None    # the outline with the inner half of its window openings


@dataclass
class Storey:
    name: str
    z0: float               # finished floor
    z1: float               # underside of the ceiling
    texts: list = field(default_factory=list)     # [((x, y), text)] written on the plan
    names: dict = field(default_factory=dict)     # {key: (x, y) or a text of the plan}; rooms without an entry keep the first text
    high: tuple = ()        # more heights to cut at, over the door heads: a beam or an arch there parts two rooms


def spaces(parts, storeys, least=.6):
    """the rooms of a building in its own frame. A room is what the walls close at the height of the door heads: there every door has its lintel and every window its glass"""
    out = []; body = {}
    for s in storeys:                                           # a storey too low for a cut over its door heads (under a roof): there the closed leaves part the rooms
        h = s.z1 - s.z0; hs = [s.z0 + q for q in (1.1, 2.16, 2.3) if q < h - .02] + list(s.high); P = [p for p in parts if p.kind in BODY]
        shut = unary_union([cut_at(P + ([p for p in parts if p.kind == "door"] if z > s.z0 + 2.2 or h < 2.3 else []), z).buffer(.004, join_style=2) for z in hs]); hull = unary_union([Polygon(g.exterior) for g in polys(shut)])
        free = [g.buffer(.004, join_style=2) for g in polys(hull - shut) if g.area > least]; full = unary_union(free + [shut]); body[s.name] = full
        # the openings between room and outside: what is free at some height inside the body but belongs to no room; the glass splits it into an inner and an outer half
        halves = []
        for z in np.arange(s.z0 + .12, s.z1 - .03, .22):
            air = full - unary_union(free) - cut_at([p for p in parts if p.kind in BODY + ("door",)], z).buffer(.001, join_style=2); halves += [g for g in polys(clean(air, .03)) if g.area > 1e-3]
        rooms = []
        for g in free:
            t = [w for q, w in s.texts if g.buffer(.05).contains(Point(q))]; key = next((k for k, at in s.names.items() if (any(re.search(at, w) for w in t) if isinstance(at, str) else g.contains(Point(at)))), None)
            rooms.append(Room(f"{s.name}/{key or _slug(next((q for q in t if not re.match(r'[A-Z]:', q)), 'room'))}", s.name, g, s.z0, s.z1, t))
        seen = {}
        for r in rooms: seen.setdefault(r.key, []).append(r)
        for k, q in seen.items():
            for i, r in enumerate(q[1:], 2): r.key = f"{k}{i}"
        near = STRtree([r.area.buffer(.006) for r in rooms]) if rooms else None; add = {r.key: [] for r in rooms}
        for g in halves:
            hit = [rooms[i] for i in near.query(g) if rooms[i].area.buffer(.006).intersection(g).area > 1e-5] if near is not None else []
            if hit: add[max(hit, key=lambda r: r.area.buffer(.006).intersection(g).area).key].append(g.buffer(.002, join_style=2))
        for r in rooms: r.reach = unary_union([r.area, clean(unary_union([r.area.buffer(.006, join_style=2)] + add[r.key]), .03).simplify(.004) - unary_union([q.area for q in rooms if q is not r])])
        out += rooms
    return out, body


def _slug(t):
    t = t.lower().translate(str.maketrans("çğıöşüİâ", "cgiosuia")); return re.sub(r"[^a-z0-9]+", "_", t).strip("_") or "room"


# ------------------------------------------------------------------ faces
@dataclass
class Faces:
    """the surface of one part, cut into pieces with one tag each"""
    V: np.ndarray           # n x 3 x 3 corners, world
    space: list             # "out" or the key of a room, one per triangle
    side: list              # wall, floor, ceiling, reveal
    src: np.ndarray         # which triangle of the clay it comes from


def _and(a, b):
    try: return a & b
    except shapely.errors.GEOSException: return shapely.intersection(shapely.make_valid(a), shapely.make_valid(b), grid_size=1e-7)


def _all(g):
    """every polygon, however small: a scrap left out is a hole in the building"""
    return [g] if g.geom_type == "Polygon" and not g.is_empty else [p for q in getattr(g, "geoms", []) for p in _all(q)]


def _tri(g):
    """triangles of a flat outline"""
    out = []
    for q in _all(g):
        if len(q.exterior.coords) == 4 and not q.interiors: out.append(np.asarray(q.exterior.coords)[:3]); continue
        try: t = shapely.constrained_delaunay_triangles(q)
        except Exception: t = shapely.constrained_delaunay_triangles(q.buffer(0))
        out += [np.asarray(k.exterior.coords)[:3] for k in _all(t)]
    return [t for t in out if abs((t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0]) > 1e-15]


def tag(part_solid, rooms, back=None, off=.015):
    """back: the frame of the placed building (rooms are in it). Upright and level faces are cut where the room beside them ends, all others are taken whole"""
    V, F = mesh(part_solid); W = V[F]; L = W.copy()
    if back is not None: L[:, :, :2] = back.into(W[:, :, :2].reshape(-1, 2)).reshape(-1, 3, 2); L[:, :, 2] -= back.dz
    n = np.cross(L[:, 1] - L[:, 0], L[:, 2] - L[:, 0]); a = np.linalg.norm(n, axis=1); n = n / np.maximum(a, 1e-30)[:, None]
    lo, hi = L.reshape(-1, 3).min(0) - .1, L.reshape(-1, 3).max(0) + .1; R = [r for r in rooms if r.z0 < hi[2] and r.z1 > lo[2] and r.reach.intersects(box(*lo[:2], *hi[:2]))]
    out = Faces([], [], [], [])
    mirror = back is not None and back.m; n = -n if mirror else n          # a mirrored copy turns every face round: without this its floors are ceilings
    wide = a / np.maximum(np.max([np.linalg.norm(L[:, k] - L[:, k - 1], axis=1) for k in range(3)], axis=0), 1e-12)      # a needle thinner than 2 mm is never cut
    def put(T, sp, side, i):
        """T in the frame of the building -> world, looking the same way as the face it comes from"""
        T = np.asarray(T); m = np.cross(T[1] - T[0], T[2] - T[0])
        if m @ n[i] < 0: T = T[::-1]
        if back is not None: T = np.c_[back.out(T[:, :2]), T[:, 2] + back.dz]
        out.V.append(T[::-1] if mirror else T); out.space.append(sp); out.side.append(side); out.src.append(i)
    for i in range(len(L)):
        T = L[i]
        if a[i] < 1e-12: continue
        if not R: out.V.append(W[i]); out.space.append("out"); out.side.append("wall" if abs(n[i][2]) < .5 else "floor" if n[i][2] > 0 else "ceiling"); out.src.append(i); continue
        if abs(n[i][2]) > .5 and wide[i] > .002:                   # level or sloping: cut in plan with the outlines of the rooms, new corners on the plane of the face
            z = float(T[:, 2].mean()) + off * np.sign(n[i][2]); side = "slope" if abs(n[i][2]) < .9999 else "floor" if n[i][2] > 0 else "ceiling"; g = Polygon(T[:, :2]); g = g if g.is_valid else g.buffer(0); rest = g
            up = lambda q: np.c_[q, T[0, 2] - ((q - T[0, :2]) @ n[i][:2]) / n[i][2]]
            for r in R:
                if not r.z0 - .3 < z < r.z1 + .02 or not r.reach.intersects(g): continue
                c = rest & r.reach
                if c.area < 1e-6: continue
                inner = c & r.area; hem = _and(clean(c - r.area, .012), c); inner = inner | (c - r.area - hem); rest = rest - r.reach; s = side if side == "slope" or z < r.z0 + .1 or side == "ceiling" and z > r.z1 - .1 else "sill"
                for q in _tri(inner): put(up(q), r.key, s, i)
                for q in _tri(hem): put(up(q), r.key, ("sill" if n[i][2] > 0 else "reveal") if z > r.z0 + .1 else "floor", i)
            if rest.area > g.area * (1 - 1e-9): put(T, "out", side, i)
            else:
                for q in _tri(rest): put(up(q), "out", side, i)
        elif abs(n[i][2]) < 1e-7 and wide[i] > .002:                              # upright: cut where the room before it changes, along the wall and in height
            u = np.array([-n[i][1], n[i][0]]); u /= np.linalg.norm(u); o = T[0, :2]; s = (T[:, :2] - o) @ u; g = Polygon(np.c_[s, T[:, 2]]); g = g if g.is_valid else g.buffer(0); rest = g
            line = LineString([o + u * (s.min() - .001) + n[i][:2] * off, o + u * (s.max() + .001) + n[i][:2] * off]); lift = lambda q: np.c_[o + q[:, :1] * u, q[:, 1]]
            for r in R:
                if r.z1 < T[:, 2].min() or r.z0 > T[:, 2].max(): continue
                for shape, side in ((r.area, "wall"), (r.reach - r.area, "reveal")):
                    k = line & shape
                    for l in getattr(k, "geoms", [k]):
                        if l.is_empty or l.length < 1e-4: continue
                        t = sorted(((np.asarray(c) - o) @ u for c in (l.coords[0], l.coords[-1])))
                        c = rest & box(t[0], r.z0 - .001, t[1], r.z1 + .001)
                        if c.area < 1e-7: continue
                        rest = rest - box(t[0], r.z0 - .001, t[1], r.z1 + .001)
                        for q in _tri(c): put(lift(q), r.key, side, i)
            if rest.area > g.area * (1 - 1e-9): put(T, "out", "wall", i)
            else:
                for q in _tri(rest): put(lift(q), "out", "wall", i)
        else:
            c = T.mean(0) + n[i] * off; r = next((r for r in R if r.z0 - .3 < c[2] < r.z1 + .02 and r.reach.contains(Point(c[:2]))), None)
            out.V.append(W[i]); out.space.append(r.key if r else "out"); out.side.append("slope" if abs(n[i][2]) > .1 else "wall"); out.src.append(i)
    out.V, out.src = np.asarray(out.V), np.asarray(out.src); return out


def whole(site, cache=None):
    """the tags of all plain parts (walls, slabs, roofs ..) -> {number of the part: Faces}; four at a time, kept in a file as long as clay and rooms stay the same"""
    import hashlib, os, pickle
    from multiprocessing import get_context
    w = site["world"]; todo = [i for i, p in enumerate(w.parts) if p.kind not in ("plant", "frame", "door", "guard", "timber", "equipment", "pipe", "furniture", "glass", "water", "ground")]
    for g, R in site["rooms"].items():                          # whatever a project adds to the reach of a room (openings from the plan): it ends at the outer face of the walls, or a room finish shows on the facade
        for r in R:
            k = site.get("hull", {}).get(g, {}).get(r.storey)
            if k is not None and not r.reach.within(k.buffer(.004, join_style=2)): r.reach = r.reach & k.buffer(.003, join_style=2)
    h = hashlib.sha256(open(__file__, "rb").read())
    for i in todo: h.update(mesh(w.parts[i].solid)[0].tobytes())
    for g in sorted(site["rooms"]): [h.update((r.key + f" {r.z0:.3f} {r.z1:.3f} " + shapely.set_precision(r.reach, 1e-4).wkt).encode()) for r in site["rooms"][g]]
    h = h.hexdigest()
    if cache and os.path.exists(cache):
        k, out = pickle.load(open(cache, "rb"))
        if k == h: return out
    global _SITE; _SITE = site; todo.sort(key=lambda i: -w.parts[i].solid.num_tri())
    with get_context("fork").Pool(min(4, os.cpu_count())) as pool: out = dict(pool.imap_unordered(_one, todo, chunksize=1))
    if cache: pickle.dump((h, out), open(cache, "wb"), protocol=5)
    return out


def _one(i):
    p = _SITE["world"].parts[i]; return i, tag(p.solid, _SITE["rooms"].get(p.group, []), _SITE["frames"].get(p.group))


# ------------------------------------------------------------------ what the plan texts say
KIND = [("lift", "ASANS"), ("studio", r"\bC\.?\s?A\.?\s?ODA|[CÇ]ATI\s?(ARASI|KATI|ODA)"), ("play", r"\bOYUN|AKT[Iİ]V[Iİ]TE|HOB[Iİ]\b|SPOR"), ("living", "YA[SŞ]AM|SALON|OTURMA|L[IİV]+NG|S[Iİ]NEMA"), ("dining", "YEMEK"), ("kitchen", "MUTFAK|MTF"), ("bath", r"BANYO|DU[SŞ]|\bWC\b|W\.C|TUVALET|LAVABO|LAV\.|HAMAM"), ("bed", r"YATAK|\bYAT\.|\bY\.\s?ODA|[CÇ]OCUK|EBEVEYN|M[IİS]+SAF[IİS]+R|KAPICI|H[Iİ]ZMET[CÇL]"), ("dressing", "G[Iİ]Y[Iİ]N|SOYUNMA"),
        ("technical", r"H[Iİ]DROL[Iİ]K|MAK[Iİ]?NE?\b|MAK\.|JENERAT|TRAFO|ELEKTR[Iİ]K|SAYA[CÇ]|HAVUZ D|SU DEPO"), ("stairs", r"MERD[Iİ]VEN|SAHANLIK|KA[CÇ]I[SŞ]|KAT HOL"), ("hall", r"\bHOL\b|HOL[UÜ]|ANTRE|KOR[Iİ]DOR|G[Iİ]R[Iİ][SŞ]|GALER[Iİ]|R[UÜ]ZGAR|VEST[Iİ]Y|FUAYE|LOB[Iİ]"), ("laundry", "[UÜ]T[UÜ]|[CÇ]AMA[SŞ]IR"), ("garage", "GARAJ|OTOPARK"), ("meeting", "TOPLANTI|SEM[Iİ]NER"), ("office", "OF[Iİ]S|B[UÜ]RO|[CÇ]ALI[SŞ]MA|M[UÜ]D[UÜ]R|SEKRETER|K[UÜ]T[UÜ]PHANE|YAZIHANE"), ("shop", "D[UÜ]KKAN|MA[GĞ]AZA|MARKET|KAFE|LOKANTA"), ("balcony", "BALKON|TERAS|VERANDA"),
        ("store", "DEPO|KAT KAL|K[Iİ]LER|SI[GĞ]INAK|TES[Iİ]SAT|KAZAN|AR[SŞ][Iİ]V|ARD[Iİ]YE|ODUNLUK|K[OÖ]M[UÜ]R")]
COVER = [("parquet", "PARKE|LAM[Iİ]NAT|AH[SŞ]AP"), ("ceramic", r"SERAM[Iİ]K|KARO|FAYANS|MOZA[Iİ]K|MERMER|GRAN[Iİ]T|TRAVERTEN"), ("concrete", r"[SŞ]AP|BETON|EPOKS[Iİ]")]


def kind_of(texts, default="room"):
    t = " ".join(texts).upper(); return next((k for k, p in KIND if re.search(p, t)), default)


def cover_of(texts, kind):
    t = " ".join(texts).upper(); return next((k for k, p in COVER if re.search(p, t)), "parquet" if kind in ("living", "dining", "bed", "dressing", "office", "room", "studio", "play", "meeting") else "concrete" if kind in ("garage", "store", "technical", "lift") else "ceramic")
