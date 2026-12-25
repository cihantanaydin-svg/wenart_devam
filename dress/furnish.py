"""Rooms are furnished from the drawn layout: the same places in every style, other models. What a style owns stands in its file (stuff, pieces, decor); what a kind of thing needs around it stands here."""
from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import clean, polys
from . import things as T, ware as W
from .layout import FACE, Item
from .shapes import Group


@dataclass
class Gap:
    """an opening in the wall of a room: a window or a door"""
    a: np.ndarray           # its two ends on the inner wall face, left to right seen from inside
    b: np.ndarray
    n: np.ndarray           # into the room
    z0: float
    z1: float
    glass: bool

    @property
    def w(self): return float(np.linalg.norm(self.b - self.a))
    @property
    def mid(self): return (self.a + self.b) / 2


def gaps(room, parts, near=.42):
    """windows, glass doors and doors of a room, found in the clay (frame of the building). A window is its glass: panes in one plane side by side; its place on the wall is the wall face beside it"""
    from clay.world import mesh
    panes = []
    for p in parts:
        if p.kind != "glass": continue
        for c in p.solid.decompose():
            b = c.bounding_box()
            if not room.z0 - .1 < (b[2] + b[5]) / 2 < room.z1 or room.area.distance(Point((b[0] + b[3]) / 2, (b[1] + b[4]) / 2)) > near: continue
            V, F = mesh(c); N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); f = np.abs(N[:, 2]) < 1e-6 * np.linalg.norm(N, axis=1) + 1e-12; n = N[f][np.linalg.norm(N[f], axis=1).argmax()][:2]; n = n / np.linalg.norm(n); m = V[:, :2].mean(0)
            if not room.area.buffer(.01).contains(Point(m + n * near)): n = -n
            if not room.area.buffer(.01).contains(Point(m + n * near)): continue
            u = np.array([n[1], -n[0]]) * -1; panes.append([n, float(m @ n), float((V[:, :2] @ u).min()), float((V[:, :2] @ u).max()), b[2], b[5], u])
    G = []; panes.sort(key=lambda q: q[2])
    for q in panes:
        g = next((g for g in G if g[0] @ q[0] > .99 and abs(g[1] - q[1]) < .08 and q[2] < g[3] + .16), None)
        if g: g[3] = max(g[3], q[3]); g[2] = min(g[2], q[2]); g[4] = min(g[4], q[4]); g[5] = max(g[5], q[5])
        else: G.append(list(q))
    out = []
    for n, o, t0, t1, z0, z1, u in G:
        if t1 - t0 < .3: continue                             # the glass strip of a post
        inside = room.area.buffer(-.008); d = next((k for k in np.arange(0, .6, .01) if any(inside.contains(Point(n * (o + k) + u * t)) for t in (t0 - .16, t1 + .16))), .1); p, q = n * (o + d - .008) + u * (t0 - .05), n * (o + d - .008) + u * (t1 + .05); out.append(Gap(p, q, n, float(z0) - .05, float(z1) + .05, True))
    E = _edges(room.area)
    for q in polys(clean(room.reach - room.area, .07)):
        c = np.asarray(q.representative_point().coords[0]); a, b, n = min(E, key=lambda e: LineString(e[:2]).distance(q)); u = (b - a) / np.linalg.norm(b - a); t = (np.asarray(q.exterior.coords) - a) @ u; g = Gap(a + u * t.min(), a + u * t.max(), n, room.z0, room.z0 + 2.1, False)
        if .5 < g.w < 3.5 and not any(np.linalg.norm(w.mid - g.mid) < w.w / 2 for w in out): out.append(g)
    return out


def _edges(area):
    """walls of a room: (start, end, direction into the room), left to right seen from inside"""
    out = []
    for r in [area.exterior, *area.interiors]:
        q = np.asarray(r.simplify(.01).coords)
        for a, b in zip(q, q[1:]):
            if np.linalg.norm(b - a) < .02: continue
            u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]])
            if not area.contains(Point((a + b) / 2 + n * .01)): n = -n
            left = np.array([-n[1], n[0]])                      # seen from inside, looking at the wall, x runs to the right
            out.append((a, b, n) if (b - a) @ left < 0 else (b, a, n)) if False else out.append((a, b, n) if (b - a) @ np.array([n[1], -n[0]]) < 0 else (b, a, n))
    return out


class Furnish:
    """fills one building. frame: its place in the world; items: the drawn pieces"""
    def __init__(self, site, group, items, style, seed=1):
        self.s, self.g, self.items, self.st = site, group, items, style; self.f = site["frames"][group]; self.S = style["stuff"]; self.P = style["pieces"]; self.D = style["decor"]; self.rooms = {r.key: r for r in site["rooms"][group]}; self.parts = site["world"].home(self.f, group); self.seed = seed; self.made = []; self.busy = {}; self.gap = {k: gaps(r, self.parts) for k, r in self.rooms.items()}

    # ---- placing
    def put(self, g, x, y, z, face=0.0):
        """face: degrees, 0 = front to -y of the building"""
        a = math.radians(face); v = np.array([math.sin(a), -math.cos(a)]); p, q = self.f.out([(x, y), (x + v[0], y + v[1])]); w = q - p; g.put(*map(float, p), z + self.f.dz, math.atan2(w[0], -w[1])); self.made.append(g); return g

    def wall(self, g, gap_or_edge, t, z):
        """hangs a thing on a wall: t metres from its left end"""
        a, n = (gap_or_edge.a, gap_or_edge.n) if isinstance(gap_or_edge, Gap) else (gap_or_edge[0], gap_or_edge[2]); b = gap_or_edge.b if isinstance(gap_or_edge, Gap) else gap_or_edge[1]; u = (b - a) / np.linalg.norm(b - a); p = a + u * t; return self.put(g, *p, z, math.degrees(math.atan2(n[0], -n[1])))

    def piece(self, name, it=None, x=None, y=None, z=None, face=None, w=None, d=None, seed=0, key=None):
        """a thing of the style's furniture family"""
        p = dict(self.P[key or name]); g = Group(name); x, y, z, face = (v if v is not None else getattr(it, k) for v, k in ((x, "x"), (y, "y"), (z, "z"), (face, "face"))); w = w or (it.w if it else None)
        if "id" in p: T.model(g, p["id"], w=None if p.get("own") else w, turn=math.radians(p.get("turn", 0)), dyes=p.get("dye"))
        elif "make" in p: getattr(self, "make_" + p["make"])(g, w, d or (it.d if it else None), p, seed)
        self.put(g, x, y, z, face); return g

    def off(self, it, dx, dy):
        """a point beside a drawn piece: dx to its right, dy to its back (as seen by someone who sits in it: front is -y)"""
        a = math.radians(it.face); return it.x + dx * math.cos(a) - dy * math.sin(a), it.y + dx * math.sin(a) + dy * math.cos(a)

    # ---- the whole
    def run(self, rooms=None, lamps=False):
        self.lamps = True
        for k, r in self.rooms.items():
            if rooms and k not in rooms: continue
            kind = self.s["kinds"][k]; its = [i for i in self.items if i.room == k]; f = getattr(self, "room_" + kind, None)
            if f: f(r, its)
            self.trim(r)
        return self.made

    # ---- free space
    def taken(self, r):
        """what already stands in a room, and the way of its doors"""
        return unary_union([_foot(i) for i in self.items if i.room == r.key and i.kind != "coffee"] + self.busy.get(r.key, []) + [Point(q.mid + q.n * .35).buffer(max(.45, q.w / 2)) for q in self.gap[r.key] if not q.glass or q.z0 < r.z0 + .2])

    def hold(self, r, x, y, k): self.busy.setdefault(r.key, []).append(Point(x, y).buffer(k))

    def corners(self, r, size=.35, most=2):
        """free corners of a room, the ones with most light first"""
        T_ = self.taken(r); q = np.asarray(r.area.simplify(.2).exterior.coords)[:-1]; L = [w for w in self.gap[r.key] if w.glass]; out = []
        for i, c in enumerate(q):
            a, b = q[i - 1] - c, q[(i + 1) % len(q)] - c; a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            if abs(a @ b) > .5: continue
            p = c + (a + b) * (size + .06)
            if not r.area.buffer(-size).contains(Point(p)) or T_.distance(Point(p)) < size: continue
            out.append((min([np.linalg.norm(p - w.mid) for w in L] + [9]), tuple(p)))
        return [p for _, p in sorted(out)][:most]

    def free_walls(self, r, least=1.0, low=1.15):
        """stretches of wall without window, door or tall furniture -> [(edge, from, to)], longest first"""
        out = []; tall = [_foot(i).buffer(.12) for i in self.items if i.room == r.key and i.kind in ("closet", "shower", "tall", "tv", "dresser")]
        for e in _edges(r.area.simplify(.06)):
            a, b, n = e; L = np.linalg.norm(b - a); u = (b - a) / L; cut = [(0, .12), (L - .12, L)]
            for q in self.gap[r.key]:
                if abs(q.n @ n) > .9 and abs((q.mid - a) @ n) < .35: t = (q.a - a) @ u, (q.b - a) @ u; k = .42 if q.glass else .14; cut.append((min(t) - k, max(t) + k))
            for f in tall:
                c = f.intersection(LineString([a + n * .1, b + n * .1]))
                if not c.is_empty: t = [(np.asarray(p) - a) @ u for p in c.coords]; cut.append((min(t), max(t)))
            t = 0.0
            for c0, c1 in sorted(cut) + [(L, L)]:
                if c0 - t > least: out.append((e, t, c0))
                t = max(t, c1)
        return sorted(out, key=lambda q: q[1] - q[2])

    def hang(self, r, walls, n=1, big=None, seed=0):
        """pictures in the middle of a free wall, their middle at eye height"""
        A = self.D.get("pictures", {}); s = A.get("size", [.70, 1.0]); kinds = A.get("kinds", ["shapes", "leaf", "horizon", "line"])
        for k, (e, t0, t1) in enumerate(walls[:n]):
            m = 2 if t1 - t0 > 2 * s[0] + .5 else 1; w = m * s[0] + (m - 1) * .09
            for i in range(m): g = Group("picture"); T.picture(g, *s, self.S, kinds[(seed + k + i) % len(kinds)], seed + 3 * k + i, frame=A.get("frame", "wood")); self.wall(g, e, (t0 + t1) / 2 - w / 2 + s[0] / 2 + i * (s[0] + .09), r.z0 + 1.55 - s[1] / 2)

    # ---- in every room
    def trim(self, r):
        """skirting along every wall that stands on the floor; switch beside each door"""
        from .tags import cut_at
        kind = self.s["kinds"][r.key]; sk = self.D.get("skirting", {}); h, t = sk.get("high", .08), sk.get("thick", .014)
        if kind in ("bath", "garage", "store") or not h: return
        solid = cut_at([p for p in self.parts if p.kind in ("wall", "frame", "stair", "door")], r.z0 + .05).buffer(.004); m = self.S[sk.get("mat", "trim")]
        for a, b, n in _edges(r.area):
            L = np.linalg.norm(b - a); u = (b - a) / L; line = LineString([a - n * .003, b - n * .003]); k = line & solid
            for l in getattr(k, "geoms", [k]):
                if l.is_empty or l.length < .05: continue
                s = sorted(((np.asarray(c) - a) @ u for c in (l.coords[0], l.coords[-1]))); g = Group("skirting"); g.block((s[0], -t, 0), (s[1], 0, h), m, .002); self.wall(g, (a, b, n), 0, r.z0 + .001)
        for q in self.gap[r.key]:
            if q.glass or q.w > 1.4: continue
            e = min(_edges(r.area), key=lambda e: LineString(e[:2]).distance(Point(q.mid))); L = np.linalg.norm(e[1] - e[0]); u = (e[1] - e[0]) / L; t0 = (q.a - e[0]) @ u; t1 = (q.b - e[0]) @ u
            for t in (t1 + .16, t0 - .16):
                if .06 < t < L - .06: self.wall(self.switch(), e, t, r.z0 + 1.05); break

    def switch(self, n=1):
        g = Group("switch"); m = self.S.get("switch", T.WHITE); g.block((-.0405, -.009, -.0405), (.0405, 0, .0405), m, .002); g.block((-.030, -.0125, -.030), (.030, -.008, .030), m, .0015); return g

    def socket(self, r, e, t, z=.30, n=2):
        g = Group("socket"); m = self.S.get("switch", T.WHITE)
        for i in range(n): x = i * .071; g.block((x - .036, -.008, -.036), (x + .036, 0, .036), m, .002); g.lathe([(.0205, 0), (.0205, .0085)], m, at=(x, 0, 0), n=32).rotation_euler = (math.pi / 2, 0, 0); g.lathe([(.0185, 0), (.0185, .0088)], dict(kind="lacquer", colour="#d5d3cd", gloss=.4), at=(x, 0, 0), n=32).rotation_euler = (math.pi / 2, 0, 0)
        self.wall(g, e, t, r.z0 + z)

    def dress_window(self, r, q, seed=0):
        """long curtains where the wall below is free, else a blind"""
        c = self.D.get("curtains", {}); kind = self.s["kinds"][r.key]
        if c.get("none"): return
        e = min(_edges(r.area), key=lambda e: LineString(e[:2]).distance(Point(q.mid)) + 9 * (abs(e[2] @ q.n) < .9)); L = np.linalg.norm(e[1] - e[0]); u = (e[1] - e[0]) / L; t0, t1 = (q.a - e[0]) @ u, (q.b - e[0]) @ u; side = c.get("side", .28); lo, hi = max(t0 - side, .03), min(t1 + side, L - .03); top = min(q.z1 + c.get("over", .14), r.z1 - .06); g = Group("curtains"); T.curtains(g, hi - lo, top - r.z0, self.S, seed=seed, sheer=c.get("sheer", True) and q.z0 > r.z0 + .3, rail=c.get("rail", "metal"), stack=c.get("stack", .30)); self.wall(g, e, (lo + hi) / 2, r.z0)

    def lamp_over(self, x, y, r, name="pendant", drop=None, seed=0):
        p = self.P[name]; g = Group(name); drop = drop or p.get("drop", .7)
        if "id" in p: T.model(g, p["id"], own=True)
        else: T.pendant(g, drop, self.S, p.get("shade", "dome"), p.get("size", .45), on=self.lamps, mat=p.get("mat", "shade"))
        return self.put(g, x, y, r.z1, 0)

    def spots(self, r, P):
        for x, y in P: g = Group("spot"); T.downlight(g, self.S, on=self.lamps); self.put(g, x, y, r.z1, 0)

    def pot(self, r, x, y, name="plant", seed=0):
        p = self.P[name]; g = Group(name); T.model(g, p["id"], h=p.get("high"), dyes=p.get("dye"), part=p.get("part")); return self.put(g, x, y, r.z0, seed * 77 % 360)

    # ---- rooms
    def room_living(self, r, its):
        one = lambda k: next((i for i in its if i.kind == k), None); sofas = [i for i in its if i.kind in ("sofa3", "sofa2", "sofa_corner")]; chairs = [i for i in its if i.kind == "armchair"]; ct = one("coffee")
        seat = sofas + chairs + ([ct] if ct else [])
        if seat:
            U = unary_union([_foot(i) for i in seat]).bounds; R = self.D["rug"]; m = R.get("in", .30); a, b, c, d = U[0] + m, U[1] + m, U[2] - m, U[3] - m; g = Group("rug"); T.rug(g, c - a, d - b, self.S, R.get("how", "loop"), seed=self.seed, mark=MARKS.get(R.get("mark"))); self.put(g, (a + c) / 2, (b + d) / 2, r.z0, 0)
        for k, i in enumerate(sofas): g = self.piece(i.kind, i); self.cushions(i, g, k)
        for k, i in enumerate(chairs): self.piece("armchair", i, face=i.face + (-1) ** k * self.D.get("loose", 4), seed=k)
        if ct: g = self.piece("coffee", ct); self.style_top(ct, g, "coffee")
        tv = one("tv")
        if tv: self.media(r, tv)
        if sofas and "side" in self.P:                          # beside the long sofa, where the two sofas meet: small table and reading lamp
            a = sofas[0]; k = 1
            if len(sofas) > 1: p, q = (self.off(a, e * (a.w / 2 + .33), .05) for e in (1, -1)); k = 1 if math.dist(p, (sofas[1].x, sofas[1].y)) < math.dist(q, (sofas[1].x, sofas[1].y)) else -1
            x, y = self.off(a, k * (a.w / 2 + .33), .08)
            if r.area.buffer(-.2).contains(Point(x, y)): g = self.piece("side", a, x=x, y=y, face=a.face); self.hold(r, x, y, .3); h = Group("cup"); z = g.size[2]; T.books(h, (.0, .02, 0), 1, seed=5, tones=self.D.get("books", ("#d8cfc0",)), big=.8); T.bowl(h, (.02, .02, .03), .04, .075, self.S["pot2"], t=.003); self.put(h, x, y, r.z0 + z, a.face + 20)
            x, y = self.off(a, k * (a.w / 2 + .42), a.d / 2 - .02 if r.area.buffer(-.25).contains(Point(self.off(a, k * (a.w / 2 + .42), a.d / 2 - .02))) else .30)
            if "floorlamp" in self.P: self.piece("floorlamp", a, x=x, y=y, face=a.face + k * 40); self.hold(r, x, y, .25)
        if "pendant" in self.P: o = ct or (sofas or chairs)[0]; self.lamp_over(o.x, o.y, r)
        for k, (x, y) in enumerate(self.corners(r, .38, self.D.get("plants", 2))): self.pot(r, x, y, "plant2" if k == 0 and "plant2" in self.P else "plant", seed=k + 1); self.hold(r, x, y, .35)
        self.hang(r, self.free_walls(r, 1.0), 2, seed=self.seed)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass: self.dress_window(r, q, k)

    def cushions(self, it, g, k=0):
        """a few cushions against the back, never in a row like soldiers"""
        C = self.D["cushions"]; seat = self.P[it.kind].get("seat", .44); back = self.P[it.kind].get("back", .30); w = g.size[0]; arm = self.P[it.kind].get("arm", .16); sets = [(-1, 0, 0), (-1, 1, .24), (1, 2, 0)] if it.kind == "sofa3" else [(1, 0, 0), (1, 1, .22)]; rng = np.random.default_rng(self.seed + k)
        for side, c, inn in sets:
            q = C[c % len(C)]; s = q.get("size", [.48, .48]); h = Group("cushion"); x = side * (w / 2 - arm - s[0] / 2 - .02 - inn); T.cushion(h, s[0], s[1], q.get("full", .16), self.S[q["mat"]], at=(x, g.size[1] / 2 - back - .07 - inn * .45, seat), tilt=.30 + inn * .3, turn=-side * (.12 + rng.uniform(0, .12)), seed=c + 5 * k, chop=.18); self.put(h, it.x, it.y, it.z, it.face)

    def style_top(self, it, g, what):
        """a tray, books and one tall thing: two groups, the rest of the top stays free"""
        z = g.size[2]; w, d = g.size[0], g.size[1]; h = Group("still life"); s = self.seed; q = T.books(h, (-w * .20, d * .05, 0), 2, seed=s, turn=math.pi / 2 if w > d else 0, tones=self.D.get("books", ("#d8cfc0", "#7d8b83", "#efe9dd"))); T.bowl(h, (-w * .20, d * .05, q), .065, .05, self.S["pot2"]); T.vase(h, (w * .22, -d * .04, 0), T.VASES[self.D.get("vase", "round")], self.S["pot"], .85); T.stems(h, (w * .22, -d * .04, .16), .42, 9, seed=s, kind=self.D.get("stems", "leaf")); self.put(h, it.x, it.y, it.z + z, it.face)

    def media(self, r, it):
        """the low cabinet with the television on it, drawn at the wall"""
        g = Group("media"); w, d = it.w, min(it.d, .46); s = self.S; h = .46; leg = .12; g.block((-w / 2, -d / 2, leg), (w / 2, d / 2, h), s["wood"], .002); W.fronts(g, -w / 2 + .02, w / 2 - .02, leg + .02, h - .02, -d / 2 + .002, s, n=max(3, round(w / .6)), how=self.D.get("fronts", "slab"), mat="wood", pull="none"); [g.tube([(x, y, 0), (x, y, leg)], .009, s["metal"], n=12) for x in (-w / 2 + .12, w / 2 - .12) for y in (-d / 2 + .06, d / 2 - .06)]
        tw = min(1.45, w * .62); th = tw * .565; g.block((-tw / 2, .04, h + .07), (tw / 2, .075, h + .07 + th), dict(kind="lacquer", colour="#0b0c0d", gloss=.35), .003); g.add([(-tw / 2 + .006, .0395, h + .077), (tw / 2 - .006, .0395, h + .077), (tw / 2 - .006, .0395, h + .064 + th), (-tw / 2 + .006, .0395, h + .064 + th)], [(0, 1, 2, 3)], dict(kind="lacquer", colour="#050606", gloss=.93), smooth=0); [g.block((x - .012, -.06, h), (x + .012, .10, h + .008), T.BLACK, .003) for x in (-tw * .36, tw * .36)]; [g.block((x - .008, .045, h), (x + .008, .060, h + .08), T.BLACK, .001) for x in (-tw * .36, tw * .36)]
        T.books(g, (w * .40, 0, h), 3, seed=self.seed + 3, tones=self.D.get("books", ("#d8cfc0", "#7d8b83"))); T.vase(g, (-w * .42, 0, h), T.VASES["bottle"], s["pot2"], .9); self.put(g, it.x, it.y, it.z, it.face)

    def room_bath(self, r, its):
        for i in its:
            g = Group(i.kind); b = self.D["bath"]; s = self.S; how = b.get("tap", "deck"); y0 = i.d / 2
            if i.kind == "vanity":
                W.vanity(g, i.w, i.d, s, bowls=i.opt.get("bowls", (0.0,)), top=b.get("top", .80), front=b.get("front", "front"), tap_=how, fluted=b.get("fluted", False), open_=i.opt.get("open", 0), up=b.get("up", .12)); m = b.get("mirror", dict(shape="round", frame="wood", size=[.8, .8]))
                for x in i.opt.get("bowls", (0.0,)): W.mirror(g, *m["size"], s, m["shape"], m.get("frame"), at=(x, 0, 1.52))
                W.bottles(g, (i.opt.get("still", i.w * .30), -i.d * .42, b.get("top", .80)), s, seed=self.seed)
            elif i.kind == "wc": W.wc(g, s, b.get("plate", "tap"))
            elif i.kind == "shower": W.shower(g, i.w, i.d, s, glass=i.opt.get("glass", ("front",)), door=i.opt.get("door", 0), head=b.get("head", "round"))
            elif i.kind == "tub_corner": o = corner_tub(i.w, i.d); W.tub(g, o, s, h=.55); W.towel(g, (i.w * .02, -i.d / 2 - .012, .535), .34, .42, s, back=.05, seed=3) if False else None; [setattr(q, "location", (0, 0, 0)) for q in ()]; self.put(g, i.x, i.y, i.z, i.face); continue
            elif i.kind == "rail": W.ladder(g, .5, 1.45, s); W.towel(g, (0, -.055, 1.02), s=s, w=.40, seed=2)
            x, y = self.off(i, 0, y0); self.put(g, x, y, i.z, i.face)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass and self.D["bath"].get("blind", True): g = Group("blind"); roman(g, q.w - .02, q.z1 - q.z0, self.S, drop=.30); self.wall(g, q, q.w / 2, q.z0)
        x0, y0, x1, y1 = r.area.bounds; n = max(1, round((x1 - x0) / 1.4)); m = max(1, round((y1 - y0) / 1.4)); self.spots(r, [(x, y) for x in np.linspace(x0, x1, 2 * n + 1)[1::2] for y in np.linspace(y0, y1, 2 * m + 1)[1::2] if r.area.buffer(-.2).contains(Point(x, y))])


def roman(g, w, h, s, drop=.3):
    """a folded linen blind at the top of a window (z = 0 is the sill, h the head)"""
    n = 4; f = drop / n
    for i in range(n): z = h - .02 - i * f * .55; X = np.array([[(x, -.02 - .012 * math.sin(math.pi * v) - .006 * i, z - f * v) for x in np.linspace(-w / 2, w / 2, 6)] for v in np.linspace(0, 1, 9)]); g.sheet(X, np.dstack([X[..., 0], X[..., 2]]), s["curtain"])
    g.block((-w / 2, -.035, h - .03), (w / 2, -.008, h - .003), T.WHITE, .002)


def corner_tub(w, d, n=36):
    """the drawn corner bath: two straight sides on the walls (left and back), a round front"""
    t = np.linspace(-math.pi / 2, 0, n); a, b = w * .62, d * .62; arc = np.c_[w / 2 - a + a * np.cos(t), -d / 2 + b + b * np.sin(t)]; r = .06; k = np.linspace(0, math.pi / 2, 7)
    c = lambda x, y, a0: np.c_[x + r * np.cos(k + a0), y + r * np.sin(k + a0)]; return np.vstack([arc, c(w / 2 - r, d / 2 - r, 0), c(-w / 2 + r, d / 2 - r, math.pi / 2), c(-w / 2 + r, -d / 2 + r, math.pi)])


def _foot(i):
    from shapely import affinity
    return affinity.rotate(box(i.x - i.w / 2, i.y - i.d / 2, i.x + i.w / 2, i.y + i.d / 2), i.face, origin=(i.x, i.y))


MARKS = {None: None, "stripe": lambda u, v: (np.abs((v * 9) % 1 - .5) < .035) & (np.abs(u) < .47), "grid": lambda u, v: (np.abs((v * 8) % 1 - .5) < .03) | (np.abs((u * 6) % 1 - .5) < .03), "border": lambda u, v: (np.abs(np.abs(u) - .455) < .008) | (np.abs(np.abs(v) - .44) < .011), "diamond": lambda u, v: (np.abs(((u * 5 + v * 7) % 1) - .5) < .035) | (np.abs(((u * 5 - v * 7) % 1) - .5) < .035)}
