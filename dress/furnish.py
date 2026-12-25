"""Rooms are furnished from the drawn layout: the same places in every style, other models. What a style owns stands in its file (stuff, pieces, decor); what a kind of thing needs around it stands here."""
from __future__ import annotations
import math
import numpy as np
import shapely
from dataclasses import dataclass
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import clean, polys
from . import things as T, ware as W
from .layout import FACE, Item
from .shapes import Group, outline, pebble


@dataclass
class Gap:
    """an opening in the wall of a room: a window or a door"""
    a: np.ndarray           # its two ends on the inner wall face, left to right seen from inside
    b: np.ndarray
    n: np.ndarray           # into the room
    z0: float
    z1: float
    glass: bool
    deep: float = 0.0       # how far the pane lies behind the wall face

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
        inside = room.area.buffer(-.008); d = next((k for k in np.arange(0, .6, .01) if any(inside.contains(Point(n * (o + k) + u * t)) for t in (t0 - .16, t1 + .16))), .1); p, q = n * (o + d - .008) + u * (t0 - .05), n * (o + d - .008) + u * (t1 + .05); out.append(Gap(p, q, n, float(z0) - .05, float(z1) + .05, True, float(d - .008)))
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
        for k, r in self.rooms.items():                         # a door belongs to the rooms on both of its sides
            for j, q in self.rooms.items():
                if j == k or q.z0 != r.z0: continue
                for g in list(self.gap[j]):
                    if g.glass or r.area.distance(Point(g.mid)) > .45 or any(not h.glass and np.linalg.norm(h.mid - g.mid) < .55 for h in self.gap[k]): continue
                    e = min(_edges(r.area), key=lambda e: LineString(e[:2]).distance(Point(g.mid)) + (abs(e[2] @ g.n) < .9) * 9); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); t = sorted(((p - e[0]) @ u for p in (g.a, g.b))); self.gap[k].append(Gap(e[0] + u * t[0], e[0] + u * t[1], e[2], g.z0, g.z1, False))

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
        if "id" in p: T.model(g, p["id"], w=None if p.get("own") else w, turn=math.radians(p.get("turn", 0)), dyes=p.get("dye"), most=p.get("most", .12))
        elif "make" in p: getattr(self, "make_" + p["make"])(g, w, d or (it.d if it else None), p, seed)
        self.put(g, x, y, z, face); return g

    def off(self, it, dx, dy):
        """a point beside a drawn piece: dx to its right, dy to its back (as seen by someone who sits in it: front is -y)"""
        a = math.radians(it.face); return it.x + dx * math.cos(a) - dy * math.sin(a), it.y + dx * math.sin(a) + dy * math.cos(a)

    class home:
        """a placed thing in its own frame for a moment, so that cloth can fall on it"""
        def __init__(self, g): self.g = g
        def __enter__(self): r = self.g.root; self.m = r.matrix_world.copy(); self.l, self.a = r.location.copy(), r.rotation_euler.copy(); r.location = (0, 0, 0); r.rotation_euler = (0, 0, 0); bpy_view(); return [o for o in self.g.obs if o.type == "MESH"]
        def __exit__(self, *_): self.g.root.location, self.g.root.rotation_euler = self.l, self.a; bpy_view()

    # ---- the whole
    def run(self, rooms=None, lamps=False):
        self.lamps = True
        for k, r in self.rooms.items():
            if rooms and k not in rooms: continue
            kind = self.s["kinds"][k]; its = [i for i in self.items if i.room == k]; f = getattr(self, "room_" + kind, None)
            if f: f(r, its)
            self.trim(r); self.handles(r)
        self.levers(); return self.made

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

    def hang(self, r, walls, n=1, up=0.0, seed=0):
        """pictures in the middle of a free wall, their middle at eye height"""
        A = self.D.get("pictures", {}); s = A.get("size", [.70, 1.0]); kinds = A.get("kinds", ["shapes", "leaf", "horizon", "line"])
        for k, (e, t0, t1) in enumerate(walls[:n]):
            m = 2 if t1 - t0 > 2 * s[0] + .5 else 1; w = m * s[0] + (m - 1) * .09
            for i in range(m): g = Group("picture"); T.picture(g, *s, self.S, kinds[(seed + k + i) % len(kinds)], seed + 3 * k + i, frame=A.get("frame", "wood")); self.wall(g, e, (t0 + t1) / 2 - w / 2 + s[0] / 2 + i * (s[0] + .09), r.z0 + 1.55 + up - s[1] / 2)

    # ---- offices and what else a plan can hold
    def room_office(self, r, its):
        for k, i in enumerate(its):
            if i.kind in ("worktop", "desk"): self.desk(r, i, office=True)
            elif i.kind == "meeting": self.table_set(r, i, "meeting" if "meeting" in self.P else "table", "chair_meeting" if "chair_meeting" in self.P else "chair", i.opt.get("seats", 6)); [self.lamp_over(*self.off(i, (q - .5) * i.w * .5, 0), r, "pendant_table") for q in (0, 1)]
            elif i.kind == "shelf": self.shelf(r, i, k)
            elif i.kind == "closet": self.closet(r, i)
            elif i.kind == "reception": self.reception(r, i)
        lounge = [i for i in its if i.kind in ("sofa3", "sofa2", "sofa_corner", "armchair", "coffee")]
        if lounge: self.room_living(r, lounge)
        else:
            for k, q in enumerate(self.gap[r.key]):
                if q.glass: self.dress_window(r, q, 50 + k)
            for k, (x, y) in enumerate(self.corners(r, .38, 2)): self.pot(r, x, y, "plant2" if k == 0 else "plant", seed=k + 3)
            self.hang(r, self.free_walls(r, 1.2), 1, seed=self.seed + 2)
        x0, y0, x1, y1 = r.area.bounds; n, m = max(1, round((x1 - x0) / 2.2)), max(1, round((y1 - y0) / 2.2)); self.spots(r, [(x, y) for x in np.linspace(x0, x1, 2 * n + 1)[1::2] for y in np.linspace(y0, y1, 2 * m + 1)[1::2] if r.area.buffer(-.3).contains(Point(x, y))], 3600)

    room_shop = room_office

    def shelf(self, r, i, seed=0, high=2.1):
        """an open bookcase, two thirds full: books in groups, some lying, a few objects, some air"""
        g = Group("bookcase"); w, d = i.w, min(max(i.d, .28), .40); m = self.S["wood"]; n = max(1, round(w / .85)); L = w / n; t = .022; rows = 6; H = min(high, r.z1 - r.z0 - .1); h = (H - .08) / rows; [g.block((-w / 2 + k * L - (t / 2 if 0 < k < n else 0 if k == 0 else t), -d / 2, 0), (-w / 2 + k * L + (t / 2 if 0 < k < n else t if k == 0 else 0), d / 2, H), m, .001) for k in range(n + 1)]; [g.block((-w / 2, -d / 2 + .002, .06 + q * h), (w / 2, d / 2, .06 + q * h + t), m, .001, grain=0) for q in range(rows + 1)]; g.block((-w / 2, d / 2 - .006, .06), (w / 2, d / 2, H), m, 0); rng = np.random.default_rng(self.seed + seed + 60); tones = self.D.get("books", ("#d8cfc0", "#7d8b83"))
        for k in range(n):
            for q in range(rows):
                x, z, c = -w / 2 + k * L + .03, .06 + q * h + t, rng.random()
                if c < .62: used = T.books(g, (x + .01, -.01, z), int(rng.integers(6, 15)), lying=False, seed=int(rng.integers(1, 999)), tones=tones); x += used + .04
                if c > .5 and x < -w / 2 + (k + 1) * L - .26: (T.books(g, (x + .12, 0, z), int(rng.integers(2, 4)), seed=int(rng.integers(1, 999)), tones=tones, big=.85) if rng.random() < .5 else T.vase(g, (x + .10, 0, z), T.VASES[str(rng.choice(["bottle", "round", "jug"]))], self.S[str(rng.choice(["pot", "pot2"]))], min(.85, (h - .05) / .31)))
        self.put(g, i.x, i.y, r.z0, i.face)

    def reception(self, r, i):
        g = Group("reception"); X, d = i.w / 2, i.d; s = self.S; W.fronts(g, -X, X, .08, 1.06, -d / 2 + .02, s, n=max(2, round(i.w / .5)), how="flute", mat="wood", pull="none"); g.block((-X, -d / 2 + .02, .0), (X, -d / 2 + .06, 1.06), s["wood"], 0); [g.block((x, -d / 2 + .02, 0), (x + .04, d / 2, 1.06), s["wood"], .002) for x in (-X, X - .04)]; g.block((-X - .02, -d / 2 - .01, 1.06), (X + .02, -d / 2 + .30, 1.10), s["stone"], .003); g.block((-X + .04, -d / 2 + .06, .72), (X - .04, d / 2, .75), s["wood"], .002); T.laptop(g, (.3, .10, .75), math.pi); T.vase(g, (-X + .35, -d / 2 + .14, 1.10), T.VASES["round"], s["pot"], .8); T.stems(g, (-X + .35, -d / 2 + .14, 1.24), .5, 9, seed=3, kind=self.D.get("stems", "leaf")); self.put(g, i.x, i.y, r.z0, i.face)

    def curtains_only(self, skip=()):
        """rooms nobody looks into still have curtains and a lamp: no house has black holes for windows"""
        for k, r in self.rooms.items():
            if k in skip or self.s["kinds"][k] in ("garage", "store", "hall"): continue
            for j, q in enumerate(self.gap[k]):
                if q.glass and q.z1 - q.z0 > .8: self.dress_window(r, q, 70 + j)
            c = shapely.maximum_inscribed_circle(r.area).coords[0]
            if any(q.glass for q in self.gap[k]) and "pendant" in self.P: self.lamp_over(*c, r, "pendant")

    # ---- in every room
    def trim(self, r):
        """skirting along every wall that stands on the floor; switch beside each door"""
        from .tags import cut_at
        kind = self.s["kinds"][r.key]; sk = self.D.get("skirting", {}); h, t = sk.get("high", .08), sk.get("thick", .014)
        if kind in ("bath", "garage", "store") or not h: return
        solid = cut_at([p for p in self.parts if p.kind in ("wall", "stair")], r.z0 + .05).buffer(.004); m = self.S[sk.get("mat", "trim")]
        for a, b, n in _edges(r.area):
            L = np.linalg.norm(b - a); u = (b - a) / L; line = LineString([a - n * .003, b - n * .003]); k = line & solid
            for l in getattr(k, "geoms", [k]):
                if l.is_empty or l.length < .05: continue
                s = sorted(((np.asarray(c) - a) @ u for c in (l.coords[0], l.coords[-1]))); g = Group("skirting"); g.block((s[0], -t, 0), (s[1], 0, h), m, .002); self.wall(g, (a, b, n), 0, r.z0 + .001)
        if kind in ("living", "bed", "dining", "office"):
            for e, t0, t1 in self.free_walls(r, .8)[:2]: self.socket(r, e, t0 + .22, .30, 2)
        for q in self.gap[r.key]:
            if q.glass or q.w > 1.4: continue
            e = min(_edges(r.area), key=lambda e: LineString(e[:2]).distance(Point(q.mid))); L = np.linalg.norm(e[1] - e[0]); u = (e[1] - e[0]) / L; t0 = (q.a - e[0]) @ u; t1 = (q.b - e[0]) @ u
            for t in (t1 + .16, t0 - .16):
                if .06 < t < L - .06: self.wall(self.switch(), e, t, r.z0 + 1.05); break

    def cable(self, r, x, y):
        """from a lamp over the floor to a socket at the nearest wall"""
        p = np.array([x, y]); e = min((e for e in _edges(r.area.simplify(.03)) if np.linalg.norm(e[1] - e[0]) > .5), key=lambda e: LineString(e[:2]).distance(Point(p))); a, b, n = e; u = (b - a) / np.linalg.norm(b - a); t = float(np.clip((p - a) @ u + .16, .15, np.linalg.norm(b - a) - .15)); q = a + u * t; g = Group("cable"); m = p + (q - p) * .5 + u * .07
        g.tube([(p[0], p[1], .012), (*(p + (m - p) * .5), .004), (*m, .004), (*(q + n * .03), .004), (*(q + n * .022), .05), (*(q + n * .03), .20), (*(q + n * .03), .295)], .0032, dict(kind="lacquer", colour="#2a2a29", gloss=.3), n=8, soft=3); self.made.append(g); import bpy; f = self.f
        for o in g.obs: v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, :2] = f.out(v[:, :2]); v[:, 2] += r.z0 + f.dz; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); o.data.update()
        self.socket(r, e, t, .30, 2)

    def handles(self, r):
        """window handles inside, pulls on glass doors: a building without them looks like a model"""
        m = self.S.get("handle", self.S["metal"])
        for q in self.gap[r.key]:
            if not q.glass or q.z1 - q.z0 < .5: continue
            g = Group("handle"); d = q.deep; low = q.z0 < r.z0 + .3
            if low: [g.block((x - .012, d - .052, .92), (x + .012, d - .040, 1.18), m, .004) for x in ((q.w / 2 + .05,) if q.w < 2.4 else (q.w / 2 - .05, q.w / 2 + .05))]; [g.tube([(x, d - .046, z), (x, d - .018, z)], .006, m) for x in ((q.w / 2 + .05,) if q.w < 2.4 else (q.w / 2 - .05, q.w / 2 + .05)) for z in (.96, 1.14)]
            else: z = (q.z1 - q.z0) * .42; x = q.w / 2 if q.w > .9 else q.w - .085; g.block((x - .014, d - .030, z - .035), (x + .014, d - .020, z + .035), m, .003); g.tube([(x, d - .025, z), (x, d - .058, z), (x, d - .062, z - .012), (x, d - .062, z - .115)], .0072, m, n=14, soft=1)
            self.wall(g, q, 0, q.z0 if not low else r.z0)

    def levers(self):
        """lever handles on every inner door leaf, on both sides, at the end away from its hinge"""
        from clay.world import mesh
        hard = unary_union([r.area for r in self.rooms.values()])
        for p in self.parts:
            if p.kind != "door": continue
            for c in p.solid.decompose():
                V, _ = mesh(c); z0, z1 = V[:, 2].min(), V[:, 2].max()
                if not 1.8 < z1 - z0 < 2.7: continue
                q = V[:, :2]; m = q.mean(0); w, E = np.linalg.eigh(np.cov((q - m).T)); u = E[:, 1]; n = np.array([-u[1], u[0]]); L, th = np.ptp(q @ u), np.ptp(q @ n)
                if not (.55 < L < 1.3 and th < .09): continue
                ends = [m + u * L / 2, m - u * L / 2]; near = [min(min(np.linalg.norm(e - k) for k in (g.a, g.b)) for r in self.rooms.values() if r.z0 - .1 < z0 < r.z1 for g in self.gap[r.key] if not g.glass) if any(not g.glass for r in self.rooms.values() if r.z0 - .1 < z0 < r.z1 for g in self.gap[r.key]) else 0 for e in ends]; free = ends[int(np.argmax(near))]; v = (m - free) / np.linalg.norm(m - free); a = free + v * .065
                for s_ in (-1, 1): g = Group("lever"); f = n * s_; k = self.S.get("handle", self.S["metal"]); g.lathe([(.025, 0), (.025, .007), (.022, .009)], k, n=28).rotation_euler = (math.pi / 2, 0, 0); x = 1 if v @ np.array([-f[1], f[0]]) > 0 else -1; g.tube([(0, 0, 0), (0, -.048, 0), (x * .012, -.052, 0), (x * .125, -.052, 0)], .0085, k, n=16, soft=1); g.lathe([(.024, 0), (.024, .006), (.021, .008)], k, at=(0, 0, -.075), n=28).rotation_euler = (math.pi / 2, 0, 0); self.put(g, *(a + f * (th / 2 - .0005)), z0 + 1.05, math.degrees(math.atan2(f[0], -f[1])))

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
        u = (q.b - q.a) / q.w; side = c.get("side", .28); inside = r.area.buffer(.004); reach = lambda p, v: next((k - .02 for k in np.arange(.04, side + .04, .02) if not inside.contains(Point(p + v * k + q.n * .06))), side); lo, hi = -max(0, reach(q.a, -u)), q.w + max(0, reach(q.b, u)); top = min(q.z1 + c.get("over", .14), r.z1 - .06)
        g = Group("curtains"); T.curtains(g, hi - lo, top - r.z0, self.S, seed=seed, sheer=c.get("sheer", True) and q.z0 > r.z0 + .3, rail=c.get("rail", "metal"), stack=c.get("stack", .30)); self.wall(g, q, (lo + hi) / 2, r.z0)

    def lamp_over(self, x, y, r, name="pendant", drop=None, seed=0):
        p = self.P[name]; g = Group(name); drop = drop or p.get("drop", .7)
        if "id" in p: T.model(g, p["id"], own=True)
        else: T.pendant(g, drop, self.S, p.get("shade", "dome"), p.get("size", .45), on=self.lamps, mat=p.get("mat", "shade"))
        return self.put(g, x, y, r.z1, 0)

    def spots(self, r, P, kelvin=2900):
        for x, y in P: g = Group("spot"); T.downlight(g, self.S, on=self.lamps, kelvin=kelvin); self.put(g, x, y, r.z1, 0)

    def pot(self, r, x, y, name="plant", seed=0):
        p = self.P[name]; g = Group(name); T.model(g, p["id"], h=p.get("high"), dyes=p.get("dye"), part=p.get("part")); return self.put(g, x, y, r.z0, seed * 77 % 360)

    # ---- rooms
    def room_living(self, r, its):
        one = lambda k: next((i for i in its if i.kind == k), None); sofas = sorted((i for i in its if i.kind in ("sofa3", "sofa2", "sofa_corner")), key=lambda i: -i.w); chairs = [i for i in its if i.kind == "armchair"]; ct = one("coffee")
        seat = sofas + chairs + ([ct] if ct else [])
        if seat:
            U = unary_union([_foot(i) for i in seat]).bounds; R = self.D["rug"]; m = R.get("in", .30); a, b, c, d = U[0] + m, U[1] + m, U[2] - m, U[3] - m; g = Group("rug"); T.rug(g, c - a, d - b, self.S, R.get("how", "loop"), seed=self.seed, mark=MARKS.get(R.get("mark"))); self.put(g, (a + c) / 2, (b + d) / 2, r.z0, 0)
        for k, i in enumerate(sofas): g = self.piece(i.kind if i.kind in self.P else "sofa3", i, w=i.w if i.kind in self.P else min(i.w, 2.3)); self.cushions(i, g, k); k == 0 and self.D.get("throw", True) and self.throw(i, g)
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
            if "floorlamp" in self.P: self.piece("floorlamp", a, x=x, y=y, face=a.face + k * 40); self.hold(r, x, y, .25); self.cable(r, x, y)
        if "pendant" in self.P: o = ct or (sofas or chairs)[0]; self.lamp_over(o.x, o.y, r)
        for k, (x, y) in enumerate(self.corners(r, .38, self.D.get("plants", 2))): self.pot(r, x, y, "plant2" if k == 0 and "plant2" in self.P else "plant", seed=k + 1); self.hold(r, x, y, .35)
        self.hang(r, self.free_walls(r, 1.0), 2, seed=self.seed)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass: self.dress_window(r, q, k)

    def cushions(self, it, g, k=0):
        """a few cushions against the back, never in a row like soldiers"""
        C = self.D["cushions"]; p = self.P.get(it.kind, self.P["sofa3"]); seat = p.get("seat", .44); back = p.get("back", .30); w = g.size[0]; arm = p.get("arm", .16); sets = [(1, 0, 0), (1, 1, .24)] if it.kind != "sofa2" else [(1, 0, 0), (1, 1, .22)]; rng = np.random.default_rng(self.seed + k)
        with self.home(g) as on:
            h = Group("cushion"); lay = []
            for side, c, inn in sets: q = C[c % len(C)]; s = q.get("size", [.48, .48]); x = side * (w / 2 - arm - s[0] / 2 - .03 - inn); lay.append(T.cushion(h, s[0], s[1], q.get("full", .17), self.S[q["mat"]], at=(x, g.size[1] / 2 - back - .16 - inn * .5, seat + .03), tilt=.26 + inn * .3, turn=-side * (.14 + rng.uniform(0, .14)), seed=c + 5 * k, chop=.10, on=on + lay))
        self.put(h, it.x, it.y, it.z, it.face)

    def throw(self, it, g):
        """a wool throw that falls over arm, seat and back near one end of the sofa"""
        p = self.P.get(it.kind, self.P["sofa3"]); w, d, h = g.size; arm = p.get("arm", .12); q = Group("throw")
        with self.home(g) as on: T.drape(q, on, 1.05, 1.55, (-w / 2 + arm + .28, -.10, h + .10), self.S[self.D.get("throw_mat", "knit")], turn=.24, seed=self.seed, frames=80, cell=.024, thick=.008, stiff=.12)
        self.put(q, it.x, it.y, it.z, it.face)

    def still(self, g, it, name="still life"):
        """a group for things on a thing: at(x, y) gives the height of its top there"""
        h = Group(name); h.at = lambda x, y, r=.05: T.top_at(g, x, y, r) or g.size[2]; return h

    def style_top(self, it, g, what):
        """books with a bowl and one tall thing: two groups, the rest of the top stays free"""
        w, d = g.size[0], g.size[1]; s = self.seed
        with self.home(g):
            h = self.still(g, it); x, y = -w * .24, -d * .10; z = h.at(x, y, .13); q = T.books(h, (x, y, z + .001), 2, seed=s, turn=.35, tones=self.D.get("books", ("#d8cfc0", "#7d8b83", "#efe9dd")), big=.82); T.bowl(h, (x + .01, y, z + q + .001), .065, .05, self.S["pot2"]); x, y = w * .24, d * .10; z = h.at(x, y, .06); T.vase(h, (x, y, z), T.VASES[self.D.get("vase", "round")], self.S["pot"], .80); T.stems(h, (x, y, z + .13), .44, 9, seed=s, kind=self.D.get("stems", "leaf"))
        self.put(h, it.x, it.y, it.z, it.face)

    def media(self, r, it):
        """the low cabinet with the television on it, drawn at the wall"""
        g = Group("media"); w, d = it.w, min(it.d, .46); s = self.S; h = .46; leg = .12; g.block((-w / 2, -d / 2, leg), (w / 2, d / 2, h), s["wood"], .002); W.fronts(g, -w / 2 + .02, w / 2 - .02, leg + .02, h - .02, -d / 2 + .002, s, n=max(3, round(w / .6)), how=self.D.get("fronts", "slab"), mat="wood", pull="none"); [g.tube([(x, y, 0), (x, y, leg)], .009, s["metal"], n=12) for x in (-w / 2 + .12, w / 2 - .12) for y in (-d / 2 + .06, d / 2 - .06)]
        tw = min(1.45, w * .62); th = tw * .565; g.block((-tw / 2, .04, h + .07), (tw / 2, .075, h + .07 + th), dict(kind="lacquer", colour="#0b0c0d", gloss=.35), .003); g.add([(-tw / 2 + .006, .0395, h + .077), (tw / 2 - .006, .0395, h + .077), (tw / 2 - .006, .0395, h + .064 + th), (-tw / 2 + .006, .0395, h + .064 + th)], [(0, 1, 2, 3)], dict(kind="lacquer", colour="#050606", gloss=.93), smooth=0); [g.block((x - .012, -.06, h), (x + .012, .10, h + .008), T.BLACK, .003) for x in (-tw * .36, tw * .36)]; [g.block((x - .008, .045, h), (x + .008, .060, h + .08), T.BLACK, .001) for x in (-tw * .36, tw * .36)]
        T.books(g, (w * .40, 0, h), 3, seed=self.seed + 3, tones=self.D.get("books", ("#d8cfc0", "#7d8b83"))); T.vase(g, (-w * .42, 0, h), T.VASES["bottle"], s["pot2"], .9); self.put(g, it.x, it.y, it.z, it.face)

    def _at(self, f, g, at, *a):
        """a maker of a wall thing used as a part of another one"""
        q = Group(g.name, g.col); f(q, self.S, *a)
        for o in q.obs: o.location = (o.location.x + at[0], o.location.y + at[1], o.location.z + at[2])
        g.obs += q.obs

    def joints(self, r):
        """silicone where tiles meet in a corner and at the floor, a slim metal edge where they turn outwards"""
        m = self.S.get("joint", dict(kind="lacquer", colour="#d6d1c6", gloss=.35)); e = _edges(r.area.simplify(.004)); q = np.asarray(r.area.simplify(.004).exterior.coords)[:-1]; ccw = r.area.exterior.is_ccw
        for a, b, n in e: L = float(np.linalg.norm(b - a)); g = Group("joint"); g.add([(0, 0, 0), (L, 0, 0), (L, -.005, 0), (0, -.005, 0), (0, 0, .005), (L, 0, .005)], [(3, 2, 5, 4), (0, 3, 4), (1, 5, 2)], m, smooth=0); self.wall(g, (a, b, n), 0, r.z0 + .0005)
        for i, c in enumerate(q):
            a, b = q[i - 1] - c, q[(i + 1) % len(q)] - c
            if min(np.linalg.norm(a), np.linalg.norm(b)) < .03: continue
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); inner = (a[0] * b[1] - a[1] * b[0] < 0) == ccw; g = Group("joint"); H = r.z1 - r.z0 - .01
            if inner: P = [(0, 0), tuple(a * .005), tuple(b * .005)]; g.add([(x, y, z) for z in (0, H) for x, y in P], [(1, 2, 5, 4), (2, 1, 4, 5)], m, smooth=0)
            else: k = .009; P = [tuple(a * k - b * .0012), tuple(-a * .0012 - b * .0012), tuple(b * k - a * .0012)]; g.add([(x, y, z) for z in (0, H) for x, y in P], [(0, 1, 4, 3), (1, 2, 5, 4), (1, 0, 3, 4), (2, 1, 4, 5)], self.S.get("trim_edge", dict(kind="lacquer", colour="#dedad0", gloss=.6)), smooth=0)
            f = self.f; self.made.append(g)
            for o in g.obs: v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, :2] = f.out(v[:, :2] + c); v[:, 2] += r.z0 + f.dz; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); o.data.update()

    def bath_extras(self, r, its):
        """what makes a bathroom lived in: warm towels, a mat, a stool by the bath, something green"""
        s = self.S; W_ = _at_wall(self, r, .56, .16)
        if W_: e, t = W_[len(W_) // 2]; g = Group("towel rail"); W.ladder(g, .5, 1.45, s); W.towel(g, (0, -.055, 1.20), s=s, w=.41, drop=.56, seed=2); W.towel(g, (0, -.055, .66), s=s, w=.36, drop=.40, back=.3, mat="towel2" if "towel2" in s else "towel", seed=5); self.wall(g, e, t, r.z0); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); self.hold(r, *(e[0] + u * t + e[2] * .1), .3)
        wet = next((i for i in its if i.kind.startswith("tub")), None) or next((i for i in its if i.kind == "shower"), None)
        if wet:
            for a, k in ((0, 1), (90, -1), (-90, -1)):         # the mat lies in front of the bath, where there is room
                x, y = self.off(wet, *((0, -wet.d / 2 - .34) if k > 0 else (math.copysign(wet.w / 2 + .34, a), 0))); f = Point(x, y).buffer(.26)
                if r.area.contains(f) and self.taken(r).distance(Point(x, y)) > .22: g = Group("mat"); T.rug(g, .78, .50, dict(s, rug=dict(s["rug"], colour=self.D["bath"].get("mat", s["rug"]["colour"]))), "tuft", seed=3, high=.014); self.put(g, x, y, r.z0, wet.face + (90 if k < 0 else 0)); break
        if wet and wet.kind.startswith("tub"):
            for e, t in _at_wall(self, r, .36, .36, .3):
                u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); c = e[0] + u * t + e[2] * .20
                if math.dist(c, (wet.x, wet.y)) < 1.35: g = Group("stool"); g.loft(pebble(outline(.33, .33, .16, 8), .42, .455, .010), s["wood"]); [g.tube([(.10 * math.cos(q), .10 * math.sin(q), .43), (.145 * math.cos(q), .145 * math.sin(q), 0)], .013, s["wood"]) for q in np.radians([45, 135, 225, 315])]; W.rolls(g, (0, 0, .456), .15, s, n=1, l=.26); self.put(g, *c, r.z0, 20); self.hold(r, *c, .2); break
        v = next((i for i in its if i.kind in ("vanity", "basin")), None)
        if v and v.w > 1.0: g = Group("plant"); T.model(g, "potted_plant_04", h=.24); x, y = self.off(v, -v.w / 2 + .13, v.d / 2 - .14); self.put(g, x, y, r.z0 + self.D["bath"].get("top", .80), 0)

    # ---- eating
    def table_set(self, r, it, table, chair, seats, far=.10):
        """a table with chairs at their drawn places: `far` = how far they stand off the edge"""
        g = self.piece(table, it); w, d = g.size[0], g.size[1]; long = w >= d; n = max(1, (seats - 2) // 2) if seats > 4 else seats // 2; P = []
        for k in range(n): t = (k - (n - 1) / 2) * (w / (n + (.25 if n > 1 else 0))); P += [(t, -d / 2 - far, 0), (t, d / 2 + far, 180)]
        if seats > 4: P += [(-w / 2 - far, 0, 270), (w / 2 + far, 0, 90)]
        rng = np.random.default_rng(self.seed + 7)
        for k, (dx, dy, a) in enumerate(P): x, y = self.off(it, dx, dy); self.piece(chair, x=x, y=y, z=it.z, face=it.face + a + 180 + rng.uniform(-6, 6), w=None, seed=k)
        return g

    def room_dining(self, r, its):
        for i in its:
            if i.kind != "dining": continue
            seats = i.opt.get("seats", 6); R = self.D.get("rug_dining")
            if R: g = Group("rug"); f = _foot(i).bounds; T.rug(g, f[2] - f[0] + 1.5, f[3] - f[1] + 1.4, self.S, R.get("how", "tuft"), seed=4, mark=MARKS.get(R.get("mark")), high=.007); self.put(g, i.x, i.y, r.z0, 0)
            t = self.table_set(r, i, "table", "chair", seats); z = r.z0 + t.size[2]; g = Group("centre"); T.vase(g, (-.12, 0, 0), T.VASES[self.D.get("vase", "round")], self.S["pot"], 1.1); T.stems(g, (-.12, 0, .2), .62, 11, seed=9, kind=self.D.get("stems", "leaf")); T.bowl(g, (.36, .03, 0), .15, .075, self.S["pot2"]); fruit(g, (.36, .03, .018), self.D.get("fruit", "#c9a24a")); [T.candle(g, (.02 + .11 * k, -.05 + .05 * k, 0), .20 - .05 * k, holder=self.S["metal"]) for k in range(2)]; self.put(g, i.x, i.y, z, i.face)
            m = self.P.get("pendant_table", self.P.get("pendant", {})).get("count", 2); [self.lamp_over(*self.off(i, (k - (m - 1) / 2) * i.w * .46, 0), r, "pendant_table" if "pendant_table" in self.P else "pendant") for k in range(m)]
        for k, q in enumerate(self.gap[r.key]):
            if q.glass: self.dress_window(r, q, 20 + k)
        if "sideboard" in self.P:                               # the longest free wall takes a sideboard with a picture over it
            for e, t0, t1 in self.free_walls(r, 1.7)[:1]:
                g = Group("sideboard"); p = self.P["sideboard"]; T.model(g, p["id"], w=min(t1 - t0 - .3, p.get("w", 1.6)), dyes=p.get("dye")); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); c = e[0] + u * (t0 + t1) / 2 + e[2] * (g.size[1] / 2 + .02)
                if self.taken(r).distance(Point(c)) > g.size[1] / 2 + .55 or True: a = math.degrees(math.atan2(e[2][0], -e[2][1])); self.put(g, *c, r.z0, a); h = Group("still life"); T.vase(h, (-g.size[0] * .34, 0, 0), T.VASES["tall"], self.S["pot2"]); T.stems(h, (-g.size[0] * .34, 0, .3), .5, 7, seed=12, kind="grass"); T.books(h, (g.size[0] * .30, 0, 0), 3, seed=14, tones=self.D.get("books", ("#d8cfc0",))); self.put(h, *c, r.z0 + g.size[2], a); self.hold(r, *c, .5); self.hang(r, [(e, t0, t1)], 1, seed=6, up=max(0, g.size[2] - .62))
        for k, (x, y) in enumerate(self.corners(r, .38, 1)): self.pot(r, x, y, "plant", seed=9)

    # ---- sleeping
    def room_bed(self, r, its):
        beds = [i for i in its if i.kind.startswith("bed")]; c = self.D.get("bed", {}); one = len(beds) < 2
        for k, i in enumerate(beds):
            g = Group("bed"); bed(g, i.w - .06, i.d - .02, self.S, c, seed=k, sleepers=2 if i.w > 1.3 else 1); self.put(g, i.x, i.y, i.z, i.face)
            if i.w > 1.3 and self.D.get("rug_bed", True): h = Group("rug"); T.rug(h, i.w + 1.3, 1.7, self.S, self.D.get("rug_bed_how", "tuft"), seed=8 + k); x, y = self.off(i, 0, -i.d * .30); self.put(h, x, y, r.z0, i.face)
            else: h = Group("rug"); T.rug(h, .7, 1.3, self.S, "tuft", seed=8 + k); x, y = self.off(i, (i.w / 2 + .42) * (-1 if k else 1), -.2); self.put(h, x, y, r.z0, i.face) if len(beds) > 1 and k == 0 else [_drop(o) for o in h.obs]
        for k, i in enumerate(q for q in its if q.kind == "night"):
            g = self.piece("night", i, w=None); z = i.z + g.size[2]; h = self.piece("tablelamp", i, z=z, face=i.face + 20 * (-1) ** k, w=None); b = Group("still life"); T.books(b, (.13 * (-1) ** k, -.06, 0), 2, seed=20 + k, tones=self.D.get("books", ("#d8cfc0",)), big=.72); self.put(b, i.x, i.y, z, i.face); glow_shade(self, h, i, z)
        for i in its:
            if i.kind == "desk": self.desk(r, i)
            elif i.kind == "dresser": self.media(r, i) if i.opt.get("tv") else self.piece("dresser", i)
            elif i.kind == "closet": self.closet(r, i)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass: self.dress_window(r, q, 30 + k)
        if beds:
            b = beds[0]; e = min(_edges(r.area.simplify(.06)), key=lambda e: LineString(e[:2]).distance(Point(self.off(b, 0, b.d / 2)))); L = np.linalg.norm(e[1] - e[0]); u = (e[1] - e[0]) / L; mid = np.mean([(np.array([q.x, q.y]) - e[0]) @ u for q in beds]); hw = (.95 if one else 1.0)
            if not any(q.glass and abs(q.n @ e[2]) > .9 and abs((q.mid - e[0]) @ e[2]) < .4 and abs((q.mid - e[0]) @ u - mid) < 1.4 for q in self.gap[r.key]): self.hang(r, [(e, mid - hw, mid + hw)], 1, seed=self.seed + int(b.x), up=.22)
            self.lamp_over(r.area.centroid.x if not one else self.off(b, 0, -b.d * .1)[0], r.area.centroid.y if not one else self.off(b, 0, -b.d * .1)[1], r, "pendant_bed" if "pendant_bed" in self.P else "pendant")
        for k, (x, y) in enumerate(self.corners(r, .36, 1)): self.pot(r, x, y, "plant", seed=4)

    def desk(self, r, i, office=False):
        g = self.piece("desk", i, w=max(i.w, .9), **({"key": "worktop"} if office and "worktop" in self.P else {})); z = i.z + min(g.size[2], .78); x, y = self.off(i, .05, -i.d / 2 - .12); self.piece("officechair" if office and "officechair" in self.P else "deskchair" if "deskchair" in self.P else "chair", x=x, y=y, z=i.z, face=i.face + 180 + 12, w=None); h = Group("work"); T.laptop(h, (.02, -.02, 0), .08); T.books(h, (-.36, .05, 0), 3, seed=31, tones=self.D.get("books", ("#d8cfc0",)), big=.8); cup(h, (.27, .02, 0), self.S["pot2"]); self.put(h, i.x, i.y, z, i.face)

    def closet(self, r, i):
        """a wardrobe from the floor to over head height; doors in the style's front"""
        c = self.D.get("closet", {}); g = Group("wardrobe"); h = min(c.get("high", 2.36), r.z1 - r.z0 - .06); w, d = i.w, max(i.d, .52) if i.d > .4 else i.d; m = self.S[c.get("mat", "closet" if "closet" in self.S else "front")]; g.block((-w / 2, -d / 2 + .022, .0), (w / 2, d / 2, h), m, .002); g.block((-w / 2 + .01, -d / 2 + .06, 0), (w / 2 - .01, -d / 2 + .062, .07), T.BLACK, 0); W.fronts(g, -w / 2, w / 2, .07, h - .012, -d / 2 + .022, dict(self.S, closet=m), n=max(1, round(w / .5)), how=c.get("how", self.D.get("fronts", "slab")), mat="closet", pull=c.get("pull", "bar")); self.put(g, i.x, i.y, i.z, i.face)

    room_dressing = lambda self, r, its: [self.closet(r, i) for i in its if i.kind == "closet"]

    # ---- cooking
    def room_kitchen(self, r, its):
        K = self.D.get("kitchen", {})
        for i in its:
            if i.kind == "run": self.run_(r, i, K)
            elif i.kind == "tall": self.tall(r, i, K)
            elif i.kind == "breakfast": g = self.table_set(r, i, "table_small", "chair", i.opt.get("seats", 4), .08); h = Group("centre"); T.bowl(h, (0, 0, 0), .16, .08, self.S["pot"]); fruit(h, (0, 0, .02), self.D.get("fruit", "#c9a24a")); self.put(h, i.x, i.y, r.z0 + g.size[2], i.face); self.lamp_over(i.x, i.y, r, "pendant_table" if "pendant_table" in self.P else "pendant")
        for k, q in enumerate(self.gap[r.key]):
            if q.glass and q.z0 > r.z0 + .3: g = Group("blind"); roman(g, q.w - .04, q.z1 - q.z0, self.S, .26); self.wall(g, q, q.w / 2, q.z0)
        x0, y0, x1, y1 = r.area.bounds; self.spots(r, [(x, y) for x in np.linspace(x0, x1, 7)[1::2] for y in np.linspace(y0, y1, 7)[1::2] if r.area.buffer(-.2).contains(Point(x, y))])

    def run_(self, r, i, K):
        """a counter with its cabinets. opt: sink, hob, dish = place along it from its left end; upper: list of (from, to) with wall cabinets; joint: length at an end that runs into another counter: (left, right)"""
        g = Group("counter"); s = self.S; o = i.opt; w, d = i.w, i.d; X = w / 2; top = .90; t = K.get("top", .03); y0 = d / 2; how = K.get("fronts", self.D.get("fronts", "slab")); pull = K.get("pull", "bar"); jl, jr = o.get("joint", (0, 0)); f = -d / 2 + .045; mat = K.get("mat", "kitchen" if "kitchen" in s else "front"); s = dict(s, kitchen=s[mat])
        k_ = s["kitchen"]; g.block((-X, f, .10), (X, y0, top - .26), k_, 0); g.block((-X, f, top - .26), (X, f + .018, top - t), k_, 0); [g.block((x, f - .021, 0), (x + .018, y0, top - t), k_, .001, grain=2) for x, j in ((-X - .001, jl), (X - .017, jr)) if not j]; g.block((-X, f + .05, 0), (X, f + .055, .10), k_, 0); hole = None          # the box is open under the worktop, there hangs the sink
        if "sink" in o: c = -X + o["sink"]; hole = (c - .27, c + .27, -d / 2 + .10, d / 2 - .13)
        a = -d / 2 + .005; m = s["stone"] if "worktop" not in s else s["worktop"]
        if hole: [g.block((p[0], p[1], top - t), (p[2], p[3], top), m, .0015) for p in ((-X, a, hole[0], y0), (hole[1], a, X, y0), (hole[0], a, hole[1], hole[2]), (hole[0], hole[3], hole[1], y0))]; steel = dict(kind="metal", colour="#c4c6c6", gloss=.62) if not K.get("dark_sink") else dict(kind="lacquer", colour="#3a3b3a", gloss=.3); x0, x1, b0, b1 = hole; [g.block(p, q, steel, .002) for p, q in (((x0, b0, top - .22), (x1, b1, top - .215)), ((x0 - .001, b0, top - .22), (x0 + .003, b1, top - t)), ((x1 - .003, b0, top - .22), (x1 + .001, b1, top - t)), ((x0, b0 - .001, top - .22), (x1, b0 + .003, top - t)), ((x0, b1 - .003, top - .22), (x1, b1 + .001, top - t)))]; g.lathe([(.0005, 0), (.038, 0), (.04, .003), (.0005, .002)], steel, at=((x0 + x1) / 2, (b0 + b1) / 2, top - .2145)); W.tap(g, ((x0 + x1) / 2, b1 + .055, top), s, "deck", .34, .21); W.bottles(g, (x1 + .08, b1 + .03, top), s, 5, ("pump",))
        else: g.block((-X, a, top - t), (X, y0, top), m, .0015)
        cuts = sorted({-X + jl, X - jr} | {-X + o[k] + e * .30 for k in ("hob", "dish") if k in o for e in (-1, 1)}); 
        for p, q in zip(cuts, cuts[1:]):
            if q - p < .12: continue
            mid = (p + q) / 2 + X; hob = "hob" in o and abs(mid - o["hob"]) < .29; dish = "dish" in o and abs(mid - o["dish"]) < .29
            if hob and K.get("oven_under", True): oven(g, p, q, .13, top - t - .02, f, s)
            elif dish: W.fronts(g, p, q, .10, top - t - .012, f, s, n=1, how=how, mat="kitchen", pull=pull)
            else: n = max(1, round((q - p) / .60)); W.fronts(g, p, q, .10, top - t - .012, f, s, n=n, how=how, mat="kitchen", pull=pull, row=1 if (hole and p < (hole[0] + hole[1]) / 2 < q) else 3 if n == 1 else 1)
        if "hob" in o: c = -X + o["hob"]; g.block((c - .295, -d / 2 + .06, top), (c + .295, d / 2 - .06, top + .005), dict(kind="lacquer", colour="#08090a", gloss=.95), .002); [g.lathe([(u, 0), (u + .0012, .0003), (u + .0024, 0)], dict(kind="lacquer", colour="#8d8f90", gloss=.3), at=(c + x, y, top + .0051), n=48) for x, y, u in ((-.145, .10, .09), (.145, .10, .075), (-.145, -.12, .075), (.145, -.12, .105))]; pan(g, (c - .145, .10, top + .006), s)
        bs = K.get("splash", "splash" if "splash" in s else "stone"); up = o.get("upper", []); bh = K.get("splash_high", .55)
        for p, q in up or ([(0, w)] if o.get("back") else []): g.block((-X + p, y0 - .012, top), (-X + q, y0 - .001, top + bh), s[bs], .001)
        um = K.get("upper_mat"); s = dict(s, kitchen=s[um]) if um else s
        for p, q in up:
            z0 = top + bh; h = K.get("upper_high", .78); ud = .35; g.block((-X + p, y0 - ud + .02, z0), (-X + q, y0, z0 + h), s["kitchen"], 0); W.fronts(g, -X + p, -X + q, z0, z0 + h, y0 - ud + .02, s, n=max(1, round((q - p) / .5)), how=how, mat="kitchen", pull=pull if pull != "bar" else "none"); g.block((-X + p + .05, y0 - .20, z0 - .008), (-X + q - .05, y0 - .17, z0 - .001), dict(kind="glow", kelvin=3000, strength=.8), 0)
        if "hob" in o and up and K.get("hood", True): c = -X + o["hob"]; z = top + bh; g.block((c - .299, y0 - .36, z - .034), (c + .299, y0 - .01, z - .001), s.get("hood", dict(kind="metal", colour="#b9bbbb", gloss=.6)), .003); g.block((c - .299, y0 - .385, z - .028), (c + .299, y0 - .355, z - .004), dict(kind="lacquer", colour="#17181a", gloss=.7), .002); [g.lathe([(.0005, -.0345), (.022, -.0345)], dict(kind="glow", kelvin=3000, strength=2.5), at=(c + e * .2, y0 - .10, z)) for e in (-1, 1)]
        g.deep = d
        for (x, what) in o.get("still", []): still(self, g, (-X + x, y0 - .20, top), what)
        self.put(g, i.x, i.y, r.z0, i.face)

    def tall(self, r, i, K):
        """fridge and oven behind tall fronts, a column of their own beside the counter"""
        g = Group("tall units"); s = dict(self.S); how = K.get("fronts", self.D.get("fronts", "slab")); mat = K.get("tall_mat", K.get("mat", "kitchen" if "kitchen" in s else "front")); s["kitchen"] = s[mat]; w, d = i.w, i.d; X = w / 2; h = K.get("high", 2.25); f = -d / 2 + .02; g.block((-X, f, .10), (X, d / 2, h), s["kitchen"], .001); g.block((-X, f + .05, 0), (X, f + .055, .10), s["kitchen"], 0); c = X - .60 if w > 1.1 else X; pull = K.get("pull", "bar"); W.fronts(g, -X, c, .10, h - .003, f, s, n=max(1, round((c + X) / .7)), how=how, mat="kitchen", pull=pull)
        if w > 1.1: W.fronts(g, c, X, .10, .68, f, s, n=1, how=how, mat="kitchen", pull=pull, row=2); oven(g, c, X, .69, 1.28, f, s); oven(g, c, X, 1.29, 1.68, f, s, small=True); W.fronts(g, c, X, 1.69, h - .003, f, s, n=1, how=how, mat="kitchen", pull="none")
        self.put(g, i.x, i.y, r.z0, i.face)

    # ---- hall and the rest
    def room_hall(self, r, its):
        for i in its:
            if i.kind == "closet": self.closet(r, i)
        done = False
        for e, t0, t1 in self.free_walls(r, 1.2):
            if "console" in self.P and not done:
                g = Group("console"); p = self.P["console"]; T.model(g, p["id"], w=min(t1 - t0 - .2, p.get("w", 1.2)), dyes=p.get("dye")); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); c = e[0] + u * (t0 + t1) / 2 + e[2] * (g.size[1] / 2 + .015)
                if self.walk(r, c, e[2], g.size[1]): done = True; a = math.degrees(math.atan2(e[2][0], -e[2][1])); self.put(g, *c, r.z0, a); h = Group("still life"); T.vase(h, (-.36, 0, 0), T.VASES["round"], self.S["pot"]); T.stems(h, (-.36, 0, .2), .5, 9, seed=3, kind=self.D.get("stems", "leaf")); T.bowl(h, (.30, 0, 0), .10, .05, self.S["wood"]); self.put(h, *c, r.z0 + g.size[2], a); m = Group("mirror"); q = self.D["bath"].get("mirror", {}); W.mirror(m, .8, .8, self.S, q.get("shape", "round"), q.get("frame", "wood"), at=(0, 0, 0)); self.wall(m, e, (t0 + t1) / 2, r.z0 + 1.62)
                else: [_drop(o) for o in g.obs]
        c = shapely.maximum_inscribed_circle(r.area).coords[0]; self.lamp_over(*c, r, "pendant_hall" if "pendant_hall" in self.P else "pendant") if r.z1 - r.z0 > 2.6 else None

    def walk(self, r, c, n, d, least=.80):
        """is a passage of 80 cm left in front of a thing at the wall"""
        a = np.asarray(c) + n * (d / 2 + .02); return r.area.buffer(-.02).contains(LineString([a, a + n * least])) and self.taken(r).distance(LineString([a, a + n * least])) > 0

    def room_laundry(self, r, its):
        for i in its:
            if i.kind == "laundry": i.opt.setdefault("sink", i.w * .30); self.run_(r, i, self.D.get("kitchen", {}))

    def room_balcony(self, r, its): pass

    # ---- outside
    def lounge(self, x, y, z, face, w=2.0, chairs=((-1.15, -1.35, 142), (1.15, -1.35, 218)), table=(0, -1.15)):
        """a sofa, two chairs and a low table for a terrace: slim frame, thick cushions"""
        s = self.S; fr = s["outframe"] if "outframe" in s else s["metal"]; pads = s["outpad"] if "outpad" in s else s["linen"]; it = Item("lounge", "out", x, y, w, .85, face, z)
        def seat(W_, name):
            g = Group(name); X = W_ / 2; r = .018; [g.block((a - r, b - r, 0), (a + r, b + r, .60 if b > 0 else .60), fr, .003) for a in (-X + r, X - r) for b in (-.40, .38)]; [g.block((-X, b - r, .22), (X, b + r, .26), fr, .003) for b in (-.40, .38)]; [g.block((a - r, -.40, .56), (a + r, .40, .60), fr, .003) for a in (-X + r, X - r)]; [g.block((a - r, -.40, .22), (a + r, .40, .26), fr, .003) for a in (-X + r, X - r)]; [g.block((-X, .37, z_), (X, .385, z_ + .035), fr, .002) for z_ in (.34, .44, .54, .64)]; n = max(1, round(W_ / .8)); L = (W_ - .09) / n
            for k in range(n): T.pad(g, (-X + .045 + k * L, -.40, .265), (-X + .045 + (k + 1) * L, .30, .42), pads, .045, .016); T.cushion(g, L - .02, .46, .15, pads, at=(-X + .045 + (k + .5) * L, .22, .42), tilt=.20, seed=k)
            return g
        self.put(seat(w, "outdoor sofa"), x, y, z, face)
        for dx, dy, a in chairs: p, q = self.off(it, dx, dy); self.put(seat(.80, "outdoor chair"), p, q, z, face + a)
        g = Group("outdoor table"); g.lathe([(.29, .33), (.31, .335), (.31, .355), (.29, .36)], s["outtop"] if "outtop" in s else s["stone"]); g.lathe([(.15, 0), (.15, .012), (.03, .02), (.03, .335)], fr); T.bowl(g, (.05, .06, .36), .10, .05, s["pot2"]); T.books(g, (-.11, -.05, .36), 1, seed=2, big=.8); p, q = self.off(it, *table); self.put(g, p, q, z, face)

    def lamp_wall(self, x, y, z, face, how=None):
        g = Group("wall lamp"); W.sconce(g, self.S, how or self.D.get("sconce", "tube")); return self.put(g, x, y, z, face)

    def doormat(self, x, y, z, face): g = Group("doormat"); g.block((-.40, -.25, 0), (.40, .25, .014), dict(kind="photo", tex="hessian_230", dye="#8a7350", relief=3.0, scale=1.6), .004); self.put(g, x, y, z, face)

    def pot_out(self, x, y, z, k=0, high=1.5, size=1.0, grass=False):
        """a tall outdoor pot with an olive, or a lower one with grasses"""
        from . import garden as K
        g = Group("outdoor pot"); m = self.S["outpot"] if "outpot" in self.S else self.S["pot2"]; h = .52 * size; q = size; g.lathe([(.17 * q, 0), (.18 * q, .005), (.235 * q, h - .02), (.24 * q, h), (.222 * q, h), (.215 * q, h - .06), (.0005, h - .06)], m); g.lathe([(.0005, h - .055), (.214 * q, h - .055)], dict(kind="photo", tex="wood_chips", val=.6)); self.put(g, x, y, z, 0)
        if grass: p = self.f.out([(x, y)])[0]; o = K.tall_grass([(float(p[0]) + .05 * math.cos(2.1 * i) * q, float(p[1]) + .05 * math.sin(2.1 * i) * q, .1, .55) for i in range(4)], f"pot grass {k}", seed=11 + k); o.location.z = z + self.f.dz + h - .06; return
        id, part = self.D.get("outplant", ["island_tree_01", None]); c, s = K.plant(id, "1k", part); p = self.f.out([(x, y)])[0]; K.copies(c, [(float(p[0]), float(p[1]), z + self.f.dz + h - .06, 2.1 * k, high / s[2])], g.col, "pot plant")

    def lounger(self, x, y, z, face, seed=0):
        s = self.S; fr = s["outframe"] if "outframe" in s else s["metal"]; pads = s["outpad"] if "outpad" in s else s["linen"]; g = Group("lounger"); X, Y = .34, .98; [g.block((a - .02, -Y, .24), (a + .02, Y, .30), fr, .004) for a in (-X, X)]; [g.block((a - .02, b - .02, 0), (a + .02, b + .02, .24), fr, .004) for a in (-X, X) for b in (-Y + .12, Y - .25)]; [g.block((-X, b, .27), (X, b + .05, .285), fr, .002) for b in np.linspace(-Y, .20, 12)]; T.pad(g, (-X + .01, -Y + .02, .295), (X - .01, .28, .375), pads, .03, .008); o = T.pad(g, (-X + .01, 0, 0), (X - .01, .74, .08), pads, .03, .008); import mathutils; o.data.transform(mathutils.Matrix.Translation((0, .27, .30)) @ mathutils.Matrix.Rotation(math.radians(38), 4, "X")); o = g.block((-X, 0, -.02), (X, .74, -.002), fr, .002); o.data.transform(mathutils.Matrix.Translation((0, .27, .30)) @ mathutils.Matrix.Rotation(math.radians(38), 4, "X"))
        a = math.radians(38); [g.tube([(x, .27 + .50 * math.cos(a), .28 + .50 * math.sin(a)), (x, .27 + .50 * math.cos(a) + .20, .27)], .011, s["metal"], n=10) for x in (-X + .03, X - .03)]          # the stays of the back
        if seed % 2 == 0: o = W.rolls(g, (0, 0, 0), .16, s, n=1, r=.055, l=.44); import mathutils; q = g.obs[-1]; q.data.transform(mathutils.Matrix.Translation((0, .27 + .66 * math.cos(a) - .05, .30 + .66 * math.sin(a) + .055)) @ mathutils.Matrix.Rotation(math.pi / 2, 4, "Z"))
        self.put(g, x, y, z, face)

    def room_bath(self, r, its):
        for i in its:
            g = Group(i.kind); b = self.D["bath"]; s = self.S; how = b.get("tap", "deck"); y0 = i.d / 2
            if i.kind == "vanity":
                W.vanity(g, i.w, i.d, s, bowls=i.opt.get("bowls", (0.0,)), top=b.get("top", .80), front=b.get("front", "front"), tap_=how, fluted=b.get("fluted", False), open_=i.opt.get("open", 0), up=b.get("up", .12)); m = b.get("mirror", dict(shape="round", frame="wood", size=[.8, .8]))
                for x in i.opt.get("bowls", (0.0,)):
                    W.mirror(g, *m["size"], s, m["shape"], m.get("frame"), at=(x, 0, 1.52))
                    [self._at(W.sconce, g, (x + e * (m["size"][0] / 2 + .13), 0, 1.58), b.get("lamp", "globe"), 3400) for e in (-1, 1) if abs(x + e * (m["size"][0] / 2 + .13)) < i.w / 2 + .05]
                W.bottles(g, (i.opt.get("still", i.w * .30), -i.d * .42, b.get("top", .80)), s, seed=self.seed)
            elif i.kind == "basin":
                W.basin(g, (0, -.21, .74), .48, .38, .13); g.tapmat = s["tap"]; g.block((-.26, -.42, .70), (.26, 0, .74), s["stone"], .003); W.fronts(g, -.25, .25, .36, .70, -.40, s, n=1, how=self.D.get("fronts", "slab"), pull="none"); g.block((-.25, -.40, .36), (.25, 0, .70), s["wood"], 0); W.tap(g, (.0, -.045, .74), s, "deck", .27, .14); m = b.get("mirror", {}); W.mirror(g, .55, .7 if m.get("shape") != "round" else .55, s, m.get("shape", "round"), m.get("frame", "wood"), at=(0, 0, 1.52))
            elif i.kind == "wc": W.wc(g, s, b.get("plate", "tap"))
            elif i.kind == "shower": W.shower(g, i.w, i.d, s, glass=i.opt.get("glass", ("front",)), door=i.opt.get("door", 0), head=b.get("head", "round"))
            elif i.kind == "tub_corner": W.tub(g, corner_tub(i.w, i.d), s, h=.55); W.filler(g, -.10, i.d / 2 + i.opt.get("wall", .02), .74, s); self.put(g, i.x, i.y, i.z, i.face); continue
            elif i.kind == "tub": W.tub(g, outline(i.w, i.d, .5 * min(i.w, i.d) * b.get("round", .75), 14), s, h=.56); W.filler(g, 0, i.d / 2 + .01, .76, s); self.put(g, i.x, i.y, i.z, i.face); continue
            elif i.kind == "rail": W.ladder(g, .5, 1.45, s); W.towel(g, (0, -.055, 1.02), s=s, w=.40, seed=2)
            x, y = self.off(i, 0, y0); self.put(g, x, y, i.z, i.face)
        self.bath_extras(r, its); self.joints(r)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass and self.D["bath"].get("blind", True): g = Group("blind"); roman(g, q.w - .02, q.z1 - q.z0, self.S, drop=.30); self.wall(g, q, q.w / 2, q.z0)
        x0, y0, x1, y1 = r.area.bounds; n = max(1, round((x1 - x0) / 1.4)); m = max(1, round((y1 - y0) / 1.4)); self.spots(r, [(x, y) for x in np.linspace(x0, x1, 2 * n + 1)[1::2] for y in np.linspace(y0, y1, 2 * m + 1)[1::2] if r.area.buffer(-.2).contains(Point(x, y))], 3600)


def _at_wall(F, r, w, d, low=0.0):
    """places for a thing of w x d against a free wall of a room -> [(edge, t)], where it touches nothing and keeps the way free"""
    from shapely import affinity
    T_ = unary_union([_foot(i).buffer(.04) for i in F.items if i.room == r.key] + F.busy.get(r.key, []) + [Point(q.mid + q.n * .3).buffer(max(.4, q.w / 2 + .05)) for q in F.gap[r.key] if not q.glass]); out = []
    for e in _edges(r.area.simplify(.04)):
        a, b, n = e; L = np.linalg.norm(b - a); u = (b - a) / L
        for t in np.arange(w / 2 + .04, L - w / 2 - .03, .08):
            p = a + u * t; f = Polygon([p - u * w / 2 + n * .01, p + u * w / 2 + n * .01, p + u * w / 2 + n * d, p - u * w / 2 + n * d])
            if f.intersects(T_) or not r.area.buffer(.005).contains(f) or any(q.glass and abs(q.n @ n) > .9 and abs((q.mid - a) @ n) < .3 and abs((q.mid - a) @ u - t) < (q.w + w) / 2 for q in F.gap[r.key]): continue
            out.append((e, t))
    return out


def _drop(o):
    import bpy
    bpy.data.objects.remove(o)


def glow_shade(F, h, i, z):
    """light in a library lamp: a bulb in the middle of its shade"""
    g = Group("lamp light"); T.bulb(g, (0, 0, h.size[2] * .74), 6, r=.022); F.put(g, i.x, i.y, z, i.face)


def cup(g, at, m): x, y, z = at; g.lathe([(.024, 0), (.036, .008), (.041, .045), (.040, .085), (.037, .085), (.037, .05), (.0005, .012)], m, at=at); g.tube([(x + .038, y, z + .07), (x + .066, y, z + .066), (x + .066, y, z + .032), (x + .038, y, z + .024)], .0045, m, soft=2)


def fruit(g, at, colour, n=5):
    """lemons, each lying its own way"""
    r = np.random.default_rng(5)
    for k in range(n):
        a = k * 2.51; R = r.uniform(.026, .029); L = R * r.uniform(1.38, 1.5); t = np.linspace(0, math.pi, 26); prof = [(max(R * math.sin(q) ** .92 * (1 - .0 * q), .0004), -math.cos(q) * L + (.006 if q > 2.7 else -.005 if q < .35 else 0) * (1 if q > 2.7 or q < .35 else 0)) for q in t]; o = g.lathe(prof, dict(kind="fruit", colour=colour), n=32, smooth=70); q = .0 if k == 4 else .052; o.location = (at[0] + q * math.cos(a), at[1] + q * math.sin(a), at[2] + (.062 if k == 4 else .030)); o.rotation_euler = (math.pi / 2 + r.uniform(-.25, .25), r.uniform(-.2, .2), a + r.uniform(.6, 2.2)); g.tube([(0, 0, L + .003), (.001, 0, L + .008)], .0022, dict(kind="lacquer", colour="#6b6a3a", gloss=.1), n=7); q_ = g.obs[-1]; q_.location, q_.rotation_euler = o.location, o.rotation_euler


def pan(g, at, s): g.lathe([(.075, 0), (.098, .004), (.10, .01), (.10, .10), (.103, .103), (.097, .10), (.097, .012), (.0005, .008)], s.get("pan", dict(kind="lacquer", colour="#3b4643", gloss=.6)), at=at); g.lathe([(.104, .104), (.09, .115), (.04, .124), (.012, .126), (.012, .138), (.018, .142), (.0005, .147)], s.get("pan", dict(kind="lacquer", colour="#3b4643", gloss=.6)), at=at); [g.tube([(at[0] + e * .10, at[1] - .03, at[2] + .075), (at[0] + e * .13, at[1] - .02, at[2] + .078), (at[0] + e * .13, at[1] + .02, at[2] + .078), (at[0] + e * .10, at[1] + .03, at[2] + .075)], .006, T.BLACK, soft=1) for e in (-1, 1)]


def oven(g, x0, x1, z0, z1, y, s, small=False):
    a, b = x0 + .003, x1 - .003; bl = dict(kind="lacquer", colour="#0c0d0e", gloss=.92); g.block((a, y - .022, z0), (b, y, z1), dict(kind="lacquer", colour="#1a1b1c", gloss=.55), .002); g.block((a + .004, y - .0245, z0 + .004), (b - .004, y - .021, z1 - .105 if not small else z1 - .08), bl, .001); g.block((a + .004, y - .0245, z1 - (.10 if not small else .075)), (b - .004, y - .021, z1 - .004), bl, .001); z = z1 - (.125 if not small else .10); g.tube([(a + .05, y - .062, z), (b - .05, y - .062, z)], .008, s["tap"]); [g.tube([(x, y - .062, z), (x, y - .02, z)], .006, s["tap"]) for x in (a + .08, b - .08)]; g.block(((a + b) / 2 - .05, y - .0250, z1 - .066), ((a + b) / 2 + .05, y - .0246, z1 - .038), dict(kind="glow", kelvin=9000, strength=.02), 0)


def still(F, g, at, what):
    """what stands on a worktop"""
    x, y, z = at; s = F.S; al = s["tap"]
    if what == "boards": [_lean(g, (x + .10 * k, y + .13 - .025 * k, z), .22 - .03 * k, .36 - .07 * k, s["wood"], .16) for k in range(2)]
    elif what == "jars": [(g.lathe([(.045, 0), (.047, .004), (.047, h), (.043, h + .006), (.0445, h), (.0445, .006), (.0005, .005)], dict(kind="glass", still=True), at=(x + .105 * k, y, z)), g.lathe([(.0438, .008), (.0438, h * .72), (.0005, h * .72)], dict(kind="photo", tex=t, scale=.3), at=(x + .105 * k, y, z)), g.lathe([(.047, h + .002), (.047, h + .022), (.0005, h + .024)], s["wood"], at=(x + .105 * k, y, z))) for k, (h, t) in enumerate(((.18, "gravel_floor"), (.14, "sand_03"), (.10, "gravel_floor_04")))]
    elif what == "kettle": g.lathe([(.08, 0), (.085, .006), (.083, .05), (.066, .15), (.052, .175), (.05, .178), (.045, .185), (.010, .19), (.010, .205), (.014, .212), (.0005, .216)], s.get("kettle", T.BLACK), at=at); g.tube([(x - .055, y, z + .17), (x - .12, y, z + .19), (x - .125, y, z + .10), (x - .08, y, z + .05)], .009, s["wood"], soft=2); g.tube([(x + .068, y, z + .06), (x + .11, y, z + .09), (x + .12, y, z + .15), (x + .145, y, z + .155)], np.array([.011] * 4), s.get("kettle", T.BLACK))
    elif what == "coffee": b = T.BLACK; g.block((x - .10, y - .12, z), (x + .10, y + .14, z + .03), b, .006); g.block((x - .10, y + .02, z + .03), (x + .10, y + .14, z + .30), b, .01); g.block((x - .10, y - .12, z + .22), (x + .10, y + .03, z + .32), al, .01); g.lathe([(.018, 0), (.018, .03), (.03, .03), (.03, .045)], al, at=(x, y - .06, z + .175)); cup(g, (x, y - .06, z + .032), s["pot"])
    elif what == "herbs": T.model(g, "potted_plant_04", at=(x, y, z)); 
    elif what == "bowl": T.bowl(g, at, .13, .08, s["pot"]); fruit(g, (x, y, z + .018), F.D.get("fruit", "#e0b93a"))
    elif what == "vase": T.vase(g, at, T.VASES["jug"], s["pot"], .85); T.stems(g, (x, y, z + .12), .46, 9, seed=17, kind=F.D.get("stems", "leaf"))
    elif what == "plates": [g.lathe([(.05, 0), (.052, .003), (.125 - .003 * k, .016), (.127 - .003 * k, .019), (.12, .018), (.05, .006), (.0005, .006)], s["pot"], at=(x, y, z + .0075 * k), n=48) for k in range(5)]; [T.bowl(g, (x + .30, y, z + .022 * k), .075, .05, s["pot"], t=.004) for k in range(3)]
    elif what == "cloth": W.towel(g, (x, -g.deep / 2 - .008, z - .055), .30, .42, s, back=.04, mat="linen", seed=4, thick=.004)


def _lean(g, at, w, h, m, tilt):
    import mathutils
    o = g.block((-w / 2, -.009, 0), (w / 2, .009, h), m, .006); o.data.transform(mathutils.Matrix.Translation(at) @ mathutils.Matrix.Rotation(-tilt, 4, "X"))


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


# ------------------------------------------------------------------ beds
def bed(g, w, l, S, conf, seed=0, sleepers=2):
    """a whole bed: frame, mattress, fitted sheet, filled duvet turned back, two rows of pillows (never more than five pieces), a throw over the foot"""
    how = conf.get("frame", "wood"); X = w / 2; Y = l / 2; top = .54; m = S[conf.get("mat", "wood")]; hb = conf.get("head", .98); t = .09 if how == "soft" else .035
    if how == "soft":
        T.pad(g, (-X - .03, -Y, .07), (X + .03, Y - t, .33), m, .03, .0); n = conf.get("fields", 2); f = (w + .10) / n; [T.pad_up(g, -X - .05 + i * f, -X - .05 + (i + 1) * f, .07, hb, Y - t, Y, m) for i in range(n)]; [g.block((x - .03, y - .03, 0), (x + .03, y + .03, .08), S["metal"], .003) for x in (-X + .06, X - .06) for y in (-Y + .08, Y - .1)]
    elif how == "iron":
        r = .013; k = S["metal"]
        for y, h in ((Y - .02, hb + .1), (-Y + .02, .62)):
            [g.tube([(x, y, 0), (x, y, h)], .018, k) for x in (-X - .01, X + .01)]; [g.tube([(-X, y, z), (X, y, z)], r, k) for z in (h - .02, .36)]; [g.tube([(x, y, .36), (x, y, h - .02)], .008, k, n=10) for x in np.linspace(-X, X, 9)[1:-1]]
        [g.block((x - .015, -Y, .24), (x + .015, Y, .32), k, .003) for x in (-X, X)]; g.block((-X, -Y + .03, .26), (X, Y - .03, .30), S["wood"], .002)
    else:
        for a, b in (((-X - .025, -Y - .025, .17), (X + .025, -Y, .33)), ((-X - .025, -Y, .17), (-X, Y - t, .33)), ((X, -Y, .17), (X + .025, Y - t, .33))): g.block(a, b, m, .004)
        g.block((-X, -Y, .25), (X, Y - t, .30), m, .002); [g.block((x - .025, y - .025, 0), (x + .025, y + .025, .18), m, .006) for x in (-X + .02, X - .02) for y in (-Y + .04, Y - .1)]
        if how == "rattan": g.block((-X - .03, Y - t, .17), (-X + .03, Y, hb), m, .008); g.block((X - .03, Y - t, .17), (X + .03, Y, hb), m, .008); g.block((-X, Y - t, hb - .06), (X, Y, hb), m, .008); g.block((-X, Y - .02, .4), (X, Y - .012, hb - .05), dict(kind="photo", tex="hessian_230", dye="#d9b98a", relief=2.5, scale=2.2), 0)
        else: n = conf.get("boards", 3); h = (hb - .17) / n; [g.block((-X - .025, Y - t, .17 + i * h), (X + .025, Y, .17 + (i + 1) * h - .004), m, .004) for i in range(n)]
    mt = T.pad(g, (-X + .015, -Y + .015, .33), (X - .015, Y - t - .005, top), S["sheet"], .05, .008); solid = Group("solid", g.col); solid.block((-X + .02, -Y + .02, .1), (X - .02, Y - t, top + .002), S["sheet"], .04); d_ = T.duvet(g, solid.obs, w + .46, l * .80 + .24, (0, -Y - .12, top + .05), S[conf.get("duvet", "linen")], .30, conf.get("puff", 1.0), seed); d_["tag"] = "duvet"; bpy_view()
    P = conf.get("pillows", [["sheet", .70, .50], ["linen", .62, .46]]); z = top + .02; k = sleepers; back = Y - t; hard = Group("hard", g.col); hard.block((-X - .05, back - .004, .1), (X + .05, Y, max(hb, .9)), S["sheet"], .01); on = solid.obs + hard.obs; lay = []
    for row, (mat, pw, ph) in enumerate(P[:2]):
        tilt = (.44, .58)[row]; pw = min(pw, (w - .06) / k); yb = back - ph * math.sin(tilt) - .10 - row * .20
        for i in range(k): lay.append(T.cushion(g, pw, ph, .17 - .02 * row, S[mat], at=((i - (k - 1) / 2) * (w / k) * (.96 - .05 * row), yb, z + .02), tilt=tilt, turn=(-1) ** i * (.04 + .04 * row), seed=seed * 9 + row * 3 + i, chop=.06, on=on + lay))
    if conf.get("bolster", True): T.cushion(g, .52 if k == 2 else .42, .32, .15, S[conf.get("accent", "accent")], at=(.04, back - .50 - .33, z + .10), tilt=.70, turn=.07, seed=seed + 40, on=on + lay + [o for o in g.obs if o.get("tag") == "duvet"])
    if conf.get("throw", True): T.drape(g, solid.obs + [o for o in g.obs if o.get("tag") == "duvet"], w + .46, .66, (.05, -Y + .44, top + .24), S[conf.get("throw_mat", "wool")], turn=.06, seed=seed, frames=60, cell=.024, thick=.008, stiff=.25)
    import bpy
    for o in solid.obs + hard.obs: bpy.data.objects.remove(o)
    g.top = top; return g


def bpy_view():
    import bpy
    bpy.context.view_layer.update()
