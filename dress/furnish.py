"""Rooms are furnished from the drawn layout: the same places in every style, other models. What a style owns stands in its file (stuff, pieces, decor); what a kind of thing needs around it stands here."""
from __future__ import annotations
import math, re
import numpy as np
import shapely
from dataclasses import dataclass
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay.solid import clean, polys
from . import cloth, comfort as C, things as T, ware as W
from .layout import FACE, Item
from .shapes import Group, outline, pebble, ring
from .build import FLAT
from .stuff import even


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
    full: float = 1.0       # how much of its rectangle the pane fills: a gable, a slanting head, a pane in the slope of a roof fill less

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
            u = np.array([n[1], -n[0]]) * -1; w = V[:, :2] @ u; a = np.linalg.norm(N, axis=1); panes.append([n, float(m @ n), float(w.min()), float(w.max()), b[2], b[5], u, float(a[N[:, :2] @ n > .99 * a].sum() / 2 / max(np.ptp(w) * (b[5] - b[2]), 1e-9))])
    G = []; panes.sort(key=lambda q: q[2])
    for q in panes:
        g = next((g for g in G if g[0] @ q[0] > .99 and abs(g[1] - q[1]) < .08 and q[2] < g[3] + .16), None)
        if g: g[3] = max(g[3], q[3]); g[2] = min(g[2], q[2]); g[4] = min(g[4], q[4]); g[5] = max(g[5], q[5]); g[7] = min(g[7], q[7])
        else: G.append(list(q))
    out = []; G = [g for g in G if not any(h is not g and h[0] @ g[0] > .99 and .02 < h[1] - g[1] < .5 and min(g[3], h[3]) - max(g[2], h[2]) > .6 * (g[3] - g[2]) and h[5] - h[4] > g[5] - g[4] for h in G)]          # the pane of a railing before a window is no second window
    for n, o, t0, t1, z0, z1, u, full in G:
        if t1 - t0 < .3: continue                             # the glass strip of a post
        inside = room.area.buffer(-.008); d = next((k for k in np.arange(0, .6, .01) if any(inside.contains(Point(n * (o + k) + u * t)) for t in (t0 - .16, t1 + .16))), .1); p, q = n * (o + d - .008) + u * (t0 - .05), n * (o + d - .008) + u * (t1 + .05); out.append(Gap(p, q, n, float(z0) - .05, float(z1) + .05, True, float(d - .008), full))
    E = _edges(room.area)
    for q in polys(clean(room.reach - room.area, .07)):
        c = np.asarray(q.representative_point().coords[0]); a, b, n = min(E, key=lambda e: LineString(e[:2]).distance(q)); u = (b - a) / np.linalg.norm(b - a); t = (np.asarray(q.exterior.coords) - a) @ u; g = Gap(a + u * t.min(), a + u * t.max(), n, room.z0, room.z0 + 2.1, False)
        if .5 < g.w < 3.5 and not any(np.linalg.norm(w.mid - g.mid) < w.w / 2 for w in out): out.append(g)
    return out


def shut_doors(room, parts, had, near=.32):
    """doors whose leaf stands in the clay without a recess in the wall: a sliding door before it, an outer door flush with its inner face"""
    out = []
    for p in parts:
        if p.kind != "door": continue
        for c in p.solid.decompose():
            b = c.bounding_box()
            if b[5] - b[2] < 1.7 or not room.z0 - .1 < b[2] < room.z0 + .32 or room.area.distance(box(b[0], b[1], b[3], b[4])) > near: continue
            V = np.asarray(c.to_mesh().vert_properties)[:, :2]; m = (V.min(0) + V.max(0)) / 2; w, E = np.linalg.eigh(np.cov((V - V.mean(0)).T)); u = E[:, 1]; L = float(np.ptp(V @ u)); m = m + u * ((V @ u).min() / 2 + (V @ u).max() / 2 - m @ u)
            if not .55 < L < 2.2 or float(np.ptp(V @ E[:, 0])) > .4 or any(np.linalg.norm(g.mid - m) < max(.6, g.w / 2) for g in had + out): continue
            a, e, n = min(_edges(room.area), key=lambda e: LineString(e[:2]).distance(Point(m)) + (abs(e[2] @ u) > .3) * 9); v = (e - a) / np.linalg.norm(e - a); t = (m - a) @ v
            if abs((m - a) @ n) > near or not L * .3 < t < np.linalg.norm(e - a) - L * .3: continue
            out.append(Gap(a + v * (t - L / 2), a + v * (t + L / 2), n, room.z0, room.z0 + 2.1, False))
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
        for k, r in self.rooms.items(): self.gap[k] += shut_doors(r, self.parts, self.gap[k])

    # ---- placing
    def put(self, g, x, y, z, face=0.0):
        """face: degrees, 0 = front to -y of the building"""
        a = math.radians(face); v = np.array([math.sin(a), -math.cos(a)]); p, q = self.f.out([(x, y), (x + v[0], y + v[1])]); w = q - p; g.put(*map(float, p), z + self.f.dz, math.atan2(w[0], -w[1])); self.made.append(g); return g

    def wall(self, g, gap_or_edge, t, z):
        """hangs a thing on a wall: t metres from its left end"""
        a, n = (gap_or_edge.a, gap_or_edge.n) if isinstance(gap_or_edge, Gap) else (gap_or_edge[0], gap_or_edge[2]); b = gap_or_edge.b if isinstance(gap_or_edge, Gap) else gap_or_edge[1]; u = (b - a) / np.linalg.norm(b - a); p = a + u * t; p = p + n * self.skin_at(p, n, z); return self.put(g, *p, z, math.degrees(math.atan2(n[0], -n[1])))

    def skin_at(self, p, n, z, big=True):
        """how thick the panel on the wall is at this spot (0 without one). big: also the mouldings, on which a picture lies, while a switch sits on the wall between them"""
        return max([t for a, b, m, t, z0, z1, *frames in getattr(self, "skins", []) if (big or not frames) and m @ n > .99 and abs((p - a) @ m) < .02 and z0 - .01 <= z <= z1 and -.01 < (p - a) @ (b - a) / np.linalg.norm(b - a) < np.linalg.norm(b - a) + .01] or [0.0])

    def moulded(self, p, n, z, w, h, air=.012):
        """does a plate of w x h with its middle at p, z lie on a moulding of the wall (whole inside a field or whole outside it is well)"""
        for a, u, m, x0, x1, z0, z1, bar in getattr(self, "fields", []):
            if m @ n < .99 or abs((p - a) @ m) > .04: continue
            t = float((p - a) @ u); s0, s1, h0, h1 = t - w / 2 - air, t + w / 2 + air, z - h / 2 - air, z + h / 2 + air
            if s1 < x0 or s0 > x1 or h1 < z0 or h0 > z1: continue
            if bar or not (s0 > x0 + .034 and s1 < x1 - .034 and h0 > z0 + .034 and h1 < z1 - .034): return True
        return False

    def ray(self, p, v, far):
        """the first thing of the building seen from a point: (distance, direction of its face, kind of part), or None. Frame of the building"""
        if not hasattr(self, "_tree"):
            from clay.world import mesh
            from mathutils.bvhtree import BVHTree
            V, F, K, n = [], [], [], 0
            for p_ in self.parts:
                if p_.kind in ("water", "ground", "paint", "garden"): continue
                a, b = mesh(p_.solid); V.append(a); F.append(b + n); K += [p_.kind] * len(b); n += len(a)
            self._tree, self._kind = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True), K
        q, m, i, d = self._tree.ray_cast([float(k) for k in p], [float(k) for k in v], far); return None if q is None else (d, np.array(m), self._kind[i])

    def flat(self, p, n, z, w, h):
        """the real wall behind a thing of w x h with its middle at p, z (p: on or near the simplified line of the wall, n: into the room) -> (place on the wall, its direction), or None where the thing would not lie on one flat wall:
        a corner, a column, a beam, a door or a stair in the way"""
        n = n / np.linalg.norm(n); u = np.array([-n[1], n[0]]); D = []; m0 = None
        for dx in np.linspace(-w / 2, w / 2, max(3, int(w / .14) + 1)):
            for dz in np.linspace(-h / 2, h / 2, max(3, int(h / .14) + 1)):
                s = self.ray((*(p + n * .30 + u * dx), z + dz), (*-n, 0), .62)
                if s is None or s[2] not in ("wall", "column", "beam") or s[1][:2] @ n < .97: return None
                if dz > h / 2 - 1e-6 and (k := self.ray((*(p + n * .30 + u * dx), z + dz), (0, 0, -1), 4)) and k[2] == "roof": return None          # this spot lies over the slope of the roof
                m0 = s[1] if m0 is None else m0; D.append((*(p + n * (.30 - s[0]) + u * dx), z + dz))
        D = np.array(D); m = m0[:2] / np.linalg.norm(m0[:2]); far = (D[:, :2] - D[0, :2]) @ m
        if np.abs(far).max() > .002: return None
        q = p + m * ((D[0, :2] - p) @ m); return q + m * self.skin_at(q, m, z, max(w, h) > .3), m

    def over(self, p, n, z, off=.22):
        """how much air is over a spot before a wall (under a flight of stairs it is little)"""
        s = self.ray((*(np.asarray(p) + n * off), z), (0, 0, 1), 9); return s[0] if s else 9.0

    def spot(self, r, e, t, z, w, h, far=.6, step=.05):
        """the place nearest to t metres along a wall where a plate of w x h lies flat on it, free of tall furniture -> (t, place, direction) or None"""
        a, b, n = e; L = np.linalg.norm(b - a); u = (b - a) / L; tall = [_foot(i).buffer(.01) for i in self.items if i.room == r.key and i.kind in ("closet", "tall", "shower", "tv", "dresser", "shelf") or i.room == r.key and i.kind == "run" and z < r.z0 + .95]
        for k in np.arange(0, far + 1e-6, step):
            for q in ((t,) if k == 0 else (t + k, t - k)):
                if not w / 2 + .02 < q < L - w / 2 - .02 or any(f.distance(Point(a + u * q + n * .06)) < w / 2 for f in tall): continue
                s = self.flat(a + u * q, n, z, w + .03, h + .03)
                if s and not self.moulded(s[0], s[1], z, w, h): return q, *s

    def stick(self, g, s, z): return self.put(g, *s[-2], z, math.degrees(math.atan2(s[-1][0], -s[-1][1])))

    def lay(self, g, z):
        """a thing whose points are places of the building already: only the place and turn of the building are added"""
        for o in g.obs: v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, :2] = self.f.out(v[:, :2]); v[:, 2] += z + self.f.dz; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); o.data.update()
        self.made.append(g); return g

    def panels(self, r, its):
        """thin things on the wall before anything stands in front of it (3 cm at most). decor.panels: {living: {how, where, high, mat ..}, bed: .., all: ..}
        frames = fields of slim moulding on every free stretch, a low and a high one; slats = upright battens on a dark felt; boards = flat veneer with fine joints. where: all, or head = only behind bed, long sofa or television"""
        kind = self.s["kinds"][r.key]; C = self.D.get("panels", {}); c = C.get(kind, C.get("all") if kind in ("living", "dining", "bed", "hall", "office") else None); self.skins = getattr(self, "skins", []); self.fields = getattr(self, "fields", [])
        if not c or c.get("how", "none") == "none": return
        m = self.S[c.get("mat", "trim")]; how = c["how"]; top = min(c.get("high", 9), 2.0 if self.roofed(r) else r.z1 - r.z0 - c.get("gap", .14)); heads = [i for i in its if i.kind.startswith("bed") or i.kind in ("tv", "sofa3")]; heads = sorted(heads, key=lambda i: (not i.kind.startswith("bed"), i.kind != "tv"))[:1]; E = _edges(r.area.simplify(.012))
        for e in E:
            a, b, n = e; L = float(np.linalg.norm(b - a)); u = (b - a) / L
            if c.get("where") == "head":
                if not heads: continue
                i = heads[0]; q = np.array(self.off(i, 0, i.d / 2))
                if abs((q - a) @ n) > .25 or not -.05 < (q - a) @ u < L + .05: continue
            cut = [(0.0, 0.0), (L, L)]
            for q in self.gap[r.key]:
                if abs(q.n @ n) > .9 and abs((q.mid - a) @ n) < .35: t = (q.a - a) @ u, (q.b - a) @ u; cut.append((min(t) - c.get("off", .10), max(t) + c.get("off", .10)))
            for i in its:                                       # built-in things stand on the bare wall
                if i.kind in ("closet", "tall", "run", "shelf"):
                    k = _foot(i).intersection(LineString([a + n * .10, b + n * .10]).buffer(.02))
                    if not k.is_empty: t = [(np.asarray(p) - a) @ u for p in k.exterior.coords] if k.geom_type == "Polygon" else [(np.asarray(p) - a) @ u for q in k.geoms for p in q.exterior.coords]; cut.append((min(t) - .02, max(t) + .02))
            t = 0.0; free = []
            for c0, c1 in sorted(cut):
                if min(c0, L) - t > .34: free.append((t, min(c0, L)))          # an opening that lies past the end of this wall does not make the wall longer
                t = max(t, c1)
            free = [q for t0, t1 in free for q in self.runs(a, u, n, t0, t1, r.z0 + .16, r.z0 + min(top, 2.0)) if q[1] - q[0] > .34]
            def clear(d, t0, t1, a=a, u=u, n=n):
                """what stood at the wall moves off it by the thickness of the panel"""
                for i in its:
                    q = np.array(self.off(i, 0, i.d / 2)); fw = np.array([math.sin(math.radians(i.face)), -math.cos(math.radians(i.face))]); far = (q - a) @ n
                    if fw @ n > .95 and -.12 < far < d and t0 - max(.1, i.w / 2 - .02) < (q - a) @ u < t1 + max(.1, i.w / 2 - .02): i.x += n[0] * (d - far); i.y += n[1] * (d - far)
            for t0, t1 in free:
                g = Group("wall panel"); w = t1 - t0
                if how == "frames":
                    k = max(1, round((w - .12) / c.get("wide", 1.05))); f = (w - .12 * (k + 1)) / k; prof = ((.030, .008), (.022, .016), (.010, .011)); low = c.get("low", .82)
                    if f < .12: continue
                    for q in range(k):
                        x0 = t0 + .12 + q * (f + .12); x1 = x0 + f
                        for z0, z1 in ((.17, low - .10), (low + .08, top)) if low else ((.17, top),):
                            self.fields.append((a, u, n, x0, x1, r.z0 + z0, r.z0 + z1, False))
                            for wide, deep in prof[:2]:
                                o = (prof[0][0] - wide) / 2; [g.block(p, v, m, .0015) for p, v in (((x0 + o, -deep, z0 + o), (x0 + o + wide, 0, z1 - o)), ((x1 - o - wide, -deep, z0 + o), (x1 - o, 0, z1 - o)), ((x0 + o + wide, -deep, z0 + o), (x1 - o - wide, 0, z0 + o + wide)), ((x0 + o + wide, -deep, z1 - o - wide), (x1 - o - wide, 0, z1 - o)))]
                    if low: self.fields.append((a, u, n, t0, t1, r.z0 + low - .032, r.z0 + low + .022, True)); g.block((t0, -.020, low - .012), (t1, 0, low + .022), m, .004); g.block((t0, -.012, low - .032), (t1, 0, low - .010), m, .003)
                    self.wall(g, e, 0, r.z0); self.skins.append((a + u * t0, a + u * t1, n, .0172, r.z0, r.z0 + top, "frames")); clear(.021, t0, t1); continue
                if how == "slats":
                    d, wide, step = .027, c.get("batten", .027), c.get("step", .040); g.block((t0, -.006, .0), (t1, 0, top), self.S.get("felt", dict(kind="lacquer", colour="#1b1a19", gloss=.05)), 0); k = int((w - wide) / step); [g.block((x, -d, .0), (x + wide, -.006, top), m, .0015, grain=2) for x in np.linspace(t0, t1 - wide, k + 1)]
                else: d = .018; k = max(1, round(w / c.get("wide", .60))); f = w / k; rows = c.get("rows", 1); [g.block((t0 + q * f + (.002 if q else 0), -d, j * top / rows + .001), (t0 + (q + 1) * f - .002, 0, (j + 1) * top / rows - .002), m, .001, grain=2) for q in range(k) for j in range(rows)]
                self.wall(g, e, 0, r.z0); self.skins.append((a + u * t0, a + u * t1, n, d, r.z0, r.z0 + top)); clear(d + .004, t0, t1)

    def runs(self, a, u, n, t0, t1, z0, z1, step=.06):
        """the stretches between t0 and t1 along a wall that really are one flat wall from z0 to z1"""
        out = []; last = None
        for t in np.arange(t0 + .02, t1 - .019, step):
            s = self.flat(a + u * t, n, (z0 + z1) / 2, .03, z1 - z0); d = None if s is None or s[1] @ n < .9995 else round(float((s[0] - a) @ n), 3)
            if d is not None and last is not None and abs(d - last) < .003: out[-1][1] = t
            elif d is not None: out.append([t, t])
            last = d
        return [(t0 if p - t0 < .05 else p, t1 if t1 - q < step + .03 else q) for p, q in out]

    def casing(self, r):
        """a flat or moulded trim round every inner door opening, where the wall beside it is wide enough"""
        c = self.D.get("casing")
        if not c or self.s["kinds"][r.key] in ("garage", "store", "bath", "technical", "lift"): return
        w, t = c.get("wide", .08), c.get("thick", .016); m = self.S[c.get("mat", "trim")]
        for q in self.gap[r.key]:
            if q.glass or q.w > 1.3 or r.z1 - q.z1 < w + .05: continue
            e = min(_edges(r.area), key=lambda e: LineString(e[:2]).distance(Point(q.mid)) + (abs(e[2] @ q.n) < .9) * 9); L = np.linalg.norm(e[1] - e[0]); u = (e[1] - e[0]) / L; t0, t1 = sorted(((q.a - e[0]) @ u, (q.b - e[0]) @ u)); z = self.head(q, r) - r.z0
            if t0 < w + .01 or t1 > L - w - .01 or not z: continue
            if any(self.flat(e[0] + u * t, e[2], r.z0 + h, a, b) is None for t, h, a, b in ((t0 - w / 2, z / 2 + .05, w * .8, z - .2), (t1 + w / 2, z / 2 + .05, w * .8, z - .2), ((t0 + t1) / 2, z + w / 2, t1 - t0, w * .7))): continue
            g = Group("door trim"); [g.block(a, b, m, .003) for a, b in (((t0 - w, -t, 0), (t0, 0, z)), ((t1, -t, 0), (t1 + w, 0, z)), ((t0 - w, -t, z), (t1 + w, 0, z + w)))]
            if c.get("cap"): g.block((t0 - w - .015, -t - .012, z + w), (t1 + w + .015, 0, z + w + .024), m, .004)
            self.wall(g, e, 0, r.z0); self.cased = getattr(self, "cased", {}); self.cased.setdefault(r.key, []).extend(Polygon([e[0] + u * a - e[2] * .03, e[0] + u * b - e[2] * .03, e[0] + u * b + e[2] * .06, e[0] + u * a + e[2] * .06]) for a, b in ((t0 - w, t0), (t1, t1 + w)))          # the skirting ends at them

    def head(self, q, r):
        """how high a door opening really is: the underside of the wall over it"""
        from .tags import cut_at
        solid = [p for p in self.parts if p.kind in ("wall", "column", "beam")]; p = Point(q.mid - q.n * .03)
        for z in np.arange(1.95, min(2.6, r.z1 - r.z0 - .05), .01):
            if cut_at(solid, r.z0 + float(z)).buffer(.005).contains(p): return r.z0 + float(z) - .005
        return r.z0

    def piece(self, name, it=None, x=None, y=None, z=None, face=None, w=None, d=None, seed=0, key=None):
        """a thing of the style's furniture family"""
        p = self.P[key or name]; p = dict(p[self.count % len(p)] if isinstance(p, list) else p); g = Group(name); x, y, z, face = (v if v is not None else getattr(it, k) for v, k in ((x, "x"), (y, "y"), (z, "z"), (face, "face"))); w = w or (it.w if it else None)
        if "id" in p: T.model(g, p["id"], w=None if p.get("own") else p.get("w", w), turn=math.radians(p.get("turn", 0)), dyes=p.get("dye"), most=p.get("most", .12))
        elif "make" in p: getattr(self, "make_" + p["make"])(g, w, d or (it.d if it else None), p, seed)
        self.put(g, x, y, z, face); return g

    def own(self, r, d):
        """lists in a style are alternatives: the first bedroom takes the first of each, the second the next .."""
        k = [q for q in self.rooms if self.s["kinds"][q] == self.s["kinds"][r.key]].index(r.key); return {a: v[k % len(v)] if isinstance(v, list) and v and a not in ("pillows", "size") else v for a, v in d.items()}

    def off(self, it, dx, dy):
        """a point beside a drawn piece: dx to its right, dy to its back (as seen by someone who sits in it: front is -y)"""
        a = math.radians(it.face); return it.x + dx * math.cos(a) - dy * math.sin(a), it.y + dx * math.sin(a) + dy * math.cos(a)

    class home:
        """a placed thing in its own frame for a moment, so that cloth can fall on it"""
        def __init__(self, g): self.g = g
        def __enter__(self): r = self.g.root; self.m = r.matrix_world.copy(); self.l, self.a = r.location.copy(), r.rotation_euler.copy(); r.location = (0, 0, 0); r.rotation_euler = (0, 0, 0); bpy_view(); return [o for o in self.g.obs if o.type == "MESH"]
        def __exit__(self, *_): self.g.root.location, self.g.root.rotation_euler = self.l, self.a; bpy_view()

    # ---- the whole
    lamps = True
    count = 0          # which one of its kind a room is: pieces given as a list change from room to room

    def run(self, rooms=None, lamps=False):
        import bpy
        from . import whole
        self.lamps = True
        for k, r in self.rooms.items():
            self.count = [q for q in self.rooms if self.s["kinds"][q] == self.s["kinds"][k]].index(k)
            if rooms and k not in rooms: continue
            kind = self.s["kinds"][k]; its = [i for i in self.items if i.room == k]; f = getattr(self, "room_" + kind, None)
            [self.settle(i) for i in its]; C.usable(self, r, its); self.panels(r, its); self.casing(r)
            if f: f(r, its)
            self.trim(r); self.handles(r)
            fine = [(o, n, m.render_levels) for o in bpy.data.objects for n, m in enumerate(o.modifiers) if m.type == "SUBSURF" and m.show_viewport]          # the fine skin of cloth is for the picture only: Blender keeps what it worked out for the screen, half a gigabyte for every bed, until the modifier is gone for a moment
            for o, n, _ in fine: o.modifiers.remove(o.modifiers[n])
            if fine: bpy.context.view_layer.update()
            for o, n, q in fine: m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = q; m.show_viewport = False; o.modifiers.move(len(o.modifiers) - 1, n)
        self.levers(); whole.open_air(self); return self.made

    # ---- free space
    def taken(self, r):
        """what already stands in a room, and the way of its doors"""
        return unary_union([_foot(i).buffer(.62 if i.kind == "dining" else 0) for i in self.items if i.room == r.key and i.kind != "coffee"] + self.busy.get(r.key, []) + [Point(q.mid + q.n * .35).buffer(max(.45, q.w / 2)) for q in self.gap[r.key] if not q.glass or q.z0 < r.z0 + .2] + C.door_zones(self, r, .75, .02, wide=True))

    def hold(self, r, x, y, k): self.busy.setdefault(r.key, []).append(Point(x, y).buffer(k))

    def corners(self, r, size=.35, most=2):
        """free corners of a room, the ones with most light first"""
        T_ = self.taken(r); q = np.asarray(r.area.simplify(.2).exterior.coords)[:-1]; L = [w for w in self.gap[r.key] if w.glass]; out = []
        for i, c in enumerate(q):
            a, b = q[i - 1] - c, q[(i + 1) % len(q)] - c; a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            if abs(a @ b) > .5: continue
            p = c + (a + b) * (size + .06)
            if not r.area.buffer(-size).contains(Point(p)) or T_.distance(Point(p)) < size: continue
            down = [self.ray((*(p + np.array(e) * size * .7), r.z0 + .6), (0, 0, -1), 1.2) for e in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]; up = self.ray((*p, r.z0 + .2), (0, 0, 1), 1.5)
            if up or any(h is None or h[2] == "stair" or abs(h[0] - .6) > .12 for h in down): continue          # on the steps of a stair, over its opening, under the low end of a roof
            out.append((min([np.linalg.norm(p - w.mid) for w in L] + [9]), tuple(p)))
        return [p for _, p in sorted(out)][:most]

    def free_walls(self, r, least=1.0, low=1.15):
        """stretches of wall without window, door or tall furniture -> [(edge, from, to)], longest first"""
        out = []; tall = [_foot(i).buffer(.12) for i in self.items if i.room == r.key and i.kind in ("closet", "shower", "tall", "tv", "dresser", "shelf")]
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

    def hang(self, r, walls, n=1, up=0.0, seed=0, near=None, pair=True):
        """pictures in the middle of a free wall (or as near to a place as they can), their middle at eye height: only where all of them lie on one flat wall with 10 cm of it all round and nothing slopes over them; two, one, or one smaller, else none"""
        A = self.D.get("pictures", {}); full = A.get("size", [.70, 1.0]); done = 0; low = self.roofed(r); cook = unary_union([_foot(i).buffer(.25) for i in self.items if i.room == r.key and i.kind in ("run", "laundry")])          # none over a hob or a sink
        prints = self.__dict__.setdefault("prints", {}).setdefault(r.key, []); air = .12          # between two that hang side by side
        for e, t0, t1 in walls:
            if done >= n: break
            u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); got = None; s = self.ray((*(e[0] + u * (t0 + t1) / 2 + e[2] * .05), r.z0 + 1.5), (*e[2], 0), 6); fit = min(1.0, max(.40, .42 * (s[0] if s else 6)) / full[0]); size = [q * fit for q in full]; K = self.in_fields(r, e, t0, t1, size, up, near, pair)          # in a narrow hall one stands right before it: a small print
            if K is not None:                                   # a wall with mouldings: each picture in the middle of a field, or two in the middle of a wide one
                for (q, m, z, k), (art, no) in zip(K, self.motifs(r, len(K))): g = Group("picture"); T.picture(g, size[0] * k, size[1] * k, self.S, art, no, frame=A.get("frame", "wood")); self.stick(g, (q, m), z - size[1] * k / 2); prints.append((q, m, size[0] * k)); done += 1
                continue
            for m, k, z in [(m, k, r.z0 + 1.55 + up - d) for m, k in ([(2, 1.0)] if pair and fit > .95 and t1 - t0 > 2 * size[0] + .5 else []) + [(1, 1.0), (1, .72)] + ([(1, .55)] if low else []) for d in ((0, .12, .24) if low else (0,))]:          # under a slope it may hang a little lower
                w, h = m * size[0] * k + (m - 1) * air, size[1] * k; mid = (t0 + t1) / 2; way = max(0, (t1 - t0 - w) / 2 - .1); aim = mid if near is None else (np.asarray(near) - e[0]) @ u
                for t in sorted(np.r_[mid, np.arange(mid - way, mid + way, .1)], key=lambda t: abs(t - aim)):
                    s = self.flat(e[0] + u * t, e[2], z, w + .20, h + .20)
                    if s and not cook.intersects(Point(s[0] + s[1] * .15).buffer(w / 2)) and (low or z + self.over(s[0], s[1], z) - r.z0 > 2.3) and z + h / 2 < r.z1 - .12 and not any(b @ s[1] > .9 and abs((q - s[0]) @ b) < .3 and np.linalg.norm(q - s[0]) < (w + c) / 2 + .25 for q, b, c in prints): got = s; break
                if got: break
            if not got: continue
            v = np.array([-got[1][1], got[1][0]])
            for i, (art, no) in enumerate(self.motifs(r, m)): g = Group("picture"); T.picture(g, size[0] * k, h, self.S, art, no, frame=A.get("frame", "wood")); p = got[0] + v * (-w / 2 + size[0] * k * (.5 + i) + i * air); prints.append((p, got[1], size[0] * k)); self.stick(g, (p, got[1]), z - h / 2)
            done += 1

    def motifs(self, r, m=1):
        """the next m prints of a room -> [(motif, number)]. The choice runs over the whole building: every place where a picture may hang has a number of its own (living rooms first, then where one sleeps and works, halls last; the same number whichever rooms are built), and the number is the seed of the print. Paintings and photos (names with a colon) hang once; when all of them are used the motifs we draw ourselves go on. Two side by side are of one family"""
        K = self.D.get("pictures", {}).get("kinds", ["shapes", "leaf", "line", "horizon", "branch", "arches", "stones"]); own = [k for k in K if ":" not in k] or ["botany"]
        if not hasattr(self, "_places"):
            kind = self.s["kinds"]; order = dict(living=0, dining=0, bed=1, meeting=1, office=2, studio=2, play=2, hall=3); laid = {self.rooms[i.room].storey for i in self.items if i.room in self.rooms}; R = sorted((k for k in self.rooms if kind.get(k) in order), key=lambda k: (self.rooms[k].storey not in laid, order[kind[k]])); P = [(k, j) for k in R for j in range(1 + (order[kind[k]] == 0))]; self._places = {q: i for i, q in enumerate(P + [(k, j) for j in range(6) for k in R if (k, j) not in set(P)])}; self._hung = {}
        out = []
        for _ in range(m): j = self._hung.get(r.key, 0); self._hung[r.key] = j + 1; no = self._places.get((r.key, j), 997 + 13 * j + sum(map(ord, r.key))); out.append((K[no] if no < len(K) else own[(no - len(K)) % len(own)], no))
        one = next((k for k, _ in out if ":" not in k), None); return [(one, no) for _, no in out] if one and m > 1 else out

    def in_fields(self, r, e, t0, t1, size, up, near, pair):
        """a wall with fields of moulding: where its pictures hang -> [(place, direction, height of the middle, scale)], or None for a wall without fields. One over a sofa or a table in the field right behind it; where two fields meet there, one in each; in a wide field two with the same margins"""
        a, b, n = e; u = (b - a) / np.linalg.norm(b - a); F_ = [((q[0] - a) @ u + q[3], (q[0] - a) @ u + q[4], q[5], q[6]) for q in getattr(self, "fields", []) if not q[7] and q[2] @ n > .99 and abs((q[0] - a) @ n) < .10 and r.z0 + 1.4 < q[6] < r.z1 + .1]; F_ = [q for q in F_ if t0 - .15 < (q[0] + q[1]) / 2 < t1 + .15 or q[0] < (t0 + t1) / 2 < q[1]]
        if not F_: return None
        aim = (t0 + t1) / 2 if near is None else float(np.clip((np.asarray(near) - a) @ u, t0, t1)); F_.sort(key=lambda q: abs((q[0] + q[1]) / 2 - aim)); w, h = size; one = F_[0]; wide = lambda q: q[1] - q[0]; mid = lambda q: (q[0] + q[1]) / 2; out = []
        def put(t, q, k):
            z = float(np.clip(r.z0 + 1.55 + up, q[2] + .12 + h * k / 2, q[3] - .12 - h * k / 2)); s = self.flat(a + u * t, n, z, w * k + .04, h * k + .04)
            if s and (self.roofed(r) or z + self.over(s[0], s[1], z) - r.z0 > 2.3) and not self.moulded(s[0], s[1], z, w * k, h * k, .05): out.append((s[0] - s[1] * self.skin_at(s[0], s[1], z), s[1], z, k)); return True
        most = lambda q: min((q[3] - q[2] - .24) / h, 1.3)          # how large it may be in a field
        if wide(one) > 2.2:                                     # one field as wide as the wall: where the furniture is, not where the field has its middle
            for m, k in (((2, 1.0),) if pair else ()) + ((1, 1.0), (1, .8)):
                L = m * w * k + (m - 1) * .12; t = float(np.clip(aim, one[0] + L / 2 + .15, one[1] - L / 2 - .15))
                if L + .3 < wide(one) and k <= most(one) and all([put(t + (i - (m - 1) / 2) * (w * k + .12), one, k) for i in range(m)]): return out
                out.clear()
            return out
        two = [q for q in F_[1:] if abs(wide(q) - wide(one)) < .12 * wide(one) and (mid(q) - aim) * (mid(one) - aim) < 0]
        for q in [one, two[0]] if pair and two and abs(mid(one) - aim) > .30 * wide(one) else [one]: k = min(most(q), (wide(q) - .30) / w); k >= .5 and put(mid(q), q, k)
        return out

    # ---- offices and what else a plan can hold
    def room_office(self, r, its):
        for k, i in enumerate(its):
            if i.kind in ("worktop", "desk"): self.desk(r, i, office=True, home=i.w < 1.7 and sum(j.kind in ("worktop", "desk") for j in its) == 1)
            elif i.kind == "meeting": self.table_set(r, i, "meeting" if "meeting" in self.P else "table", "chair_meeting" if "chair_meeting" in self.P else "chair", i.opt.get("seats", 6)); C.lamp(self, i, r, .75, 2)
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

    def room_shop(self, r, its):
        """a shop as one sees it from the street: drawn counters and shelves; the rest is a quiet fit-out of the kit: counter, goods, a table or two, lamps; even light, no curtains"""
        fit = C.shop(self, r, its)
        for k, i in enumerate(its): self.shelf(r, i, k) if i.kind == "shelf" else self.reception(r, i) if i.kind == "reception" else self.desk(r, i, office=True) if i.kind in ("desk", "worktop") else None
        full = [_foot(i).buffer(.7) for i in its]
        if not fit and not any(i.kind == "shelf" for i in its):
            for n, (e, t0, t1) in enumerate(self.free_walls(r, 1.6)):
                u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); c = e[0] + u * (t0 + t1) / 2 + e[2] * .21; it = Item("shelf", r.key, *map(float, c), min(t1 - t0 - .2, 4.2), .34, math.degrees(math.atan2(e[2][0], -e[2][1])), r.z0)
                if r.area.contains(_foot(it)) and all(LineString([q.a, q.b]).distance(Point(c)) > 1.5 for q in self.gap[r.key] if q.glass) and not any(_foot(it).intersects(q) for q in full): self.shelf(r, it, n); full.append(_foot(it).buffer(.7))
        x0, y0, x1, y1 = r.area.bounds; self.spots(r, [(x, y) for x in np.arange(x0 + 1, x1, 1.9) for y in np.arange(y0 + 1, y1, 1.6) if r.area.buffer(-.4).contains(Point(x, y))], 3500)

    def shelf(self, r, i, seed=0, high=2.1):
        """an open bookcase, two thirds full: books in groups, some lying, a few objects, some air. Its boards end inside the side panels, or their ends show as bands on them"""
        g = Group("bookcase"); w, d = i.w, min(max(i.d, .28), .40); m = self.S["wood"]; n = max(1, round(w / .85)); L = w / n; t = .022; rows = 6; H = min(high, r.z1 - r.z0 - .1); h = (H - .08) / rows; [g.block((-w / 2 + k * L - (t / 2 if 0 < k < n else 0 if k == 0 else t), -d / 2, 0), (-w / 2 + k * L + (t / 2 if 0 < k < n else t if k == 0 else 0), d / 2, H), m, .001) for k in range(n + 1)]; [g.block((-w / 2 + .004, -d / 2 + .002, .06 + q * h), (w / 2 - .004, d / 2 - .001, .06 + q * h + t), m, .001, grain=0) for q in range(rows + 1)]; g.block((-w / 2 + .004, d / 2 - .006, .06), (w / 2 - .004, d / 2 - .001, H - .002), m, 0); rng = np.random.default_rng(self.seed + seed + 60); tones = self.D.get("books", ("#d8cfc0", "#7d8b83"))
        for k in range(n):
            for q in range(rows):
                x, z, c = -w / 2 + k * L + .03, .06 + q * h + t, rng.random()
                if c < .62: used = T.books(g, (x + .01, -.01, z), int(rng.integers(6, 15)), lying=False, seed=int(rng.integers(1, 999)), tones=tones); x += used + .04
                if c > .5 and x < -w / 2 + (k + 1) * L - .26: (T.books(g, (x + .12, 0, z), int(rng.integers(2, 4)), seed=int(rng.integers(1, 999)), tones=tones, big=.85) if rng.random() < .5 else T.vase(g, (x + .10, 0, z), T.VASES[str(rng.choice(["bottle", "round", "jug"]))], self.S[str(rng.choice(["pot", "pot2"]))], min(.85, (h - .05) / .31)))
        self.put(g, i.x, i.y, r.z0, i.face)

    def reception(self, r, i):
        g = Group("reception"); X, d = i.w / 2, i.d; s = self.S; W.fronts(g, -X, X, .08, 1.06, -d / 2 + .02, s, n=max(2, round(i.w / .5)), how="flute", mat="wood", pull="none"); g.block((-X, -d / 2 + .02, .0), (X, -d / 2 + .06, 1.06), s["wood"], 0); [g.block((x, -d / 2 + .02, 0), (x + .04, d / 2, 1.06), s["wood"], .002) for x in (-X, X - .04)]; g.block((-X - .02, -d / 2 - .01, 1.06), (X + .02, -d / 2 + .30, 1.10), s["stone"], .003); g.block((-X + .04, -d / 2 + .06, .72), (X - .04, d / 2, .75), s["wood"], .002); T.laptop(g, (.3, .10, .75), math.pi); i.w > 2 and C.monitor(g, (X * .45, .02, .80), math.pi, None); C.bunch(self, g, (-X + .35, -d / 2 + .14, 1.10), "round", s["pot"], .8, .42, 9, seed=3); self.put(g, i.x, i.y, r.z0, i.face)

    def curtains_only(self, skip=(), outside=()):
        """rooms nobody looks into still have curtains and a lamp: no house has black holes for windows. outside: the views from outside; only they see such a cloth in a furnished room"""
        for k, r in self.rooms.items():
            if k in skip or self.s["kinds"][k] in ("garage", "store", "hall", "stairs", "technical", "lift"): continue
            if self.s["kinds"][k] == "shop": self.room_shop(r, [i for i in self.items if i.room == k]); continue
            for j, q in enumerate(self.gap[k]):
                if q.glass and q.z1 - q.z0 > .8 and self.s["kinds"][k] not in ("bath", "kitchen"): self.dress_window(r, q, 70 + j, sheer=False)
            c = shapely.maximum_inscribed_circle(r.area).coords[0]
            if any(q.glass for q in self.gap[k]) and "pendant" in self.P: self.lamp_over(*c, r, "pendant")
        C.life(self, [k for k in self.rooms if k not in skip], seed=self.seed)
        if not self.D.get("curtains", {}).get("sheer", True):          # a style without light curtains
            for o in C.life(self, [k for k in self.rooms if k in skip and self.s["kinds"][k] not in ("bath", "kitchen")], seed=self.seed): o["only"] = ",".join(outside)

    # ---- in every room
    def trim(self, r):
        """skirting along every wall where it really meets the floor (that may lie behind the beam which ends the room higher up), round columns and through open arches; sockets; a switch at the lock side of each door"""
        from . import whole
        from .tags import _tri, cut_at
        kind = self.s["kinds"][r.key]; sk = self.D.get("skirting", {}); h, t = sk.get("high", .08), sk.get("thick", .014)
        if kind in ("bath", "garage", "store", "technical", "lift") or not h: return
        z = r.z0 + .04; body = unary_union([q for q in polys(cut_at([p for p in self.parts if p.kind in ("wall", "column", "beam", "stair")], z)) if q.area > .012]); leaf = [q for q in polys(cut_at([p for p in self.parts if p.kind == "door"], z)) if q.distance(r.area) < .4]; stop = cut_at([p for p in self.parts if p.kind in ("door", "frame", "glass", "guard")], z)
        stop = unary_union([stop] + getattr(self, "cased", {}).get(r.key, [])); up = lambda p: (lambda s: r.z0 + 1.2 - s[0] if s else r.z0)(self.ray((*p, r.z0 + 1.2), (0, 0, -1), 1.3))
        for q in polys(cut_at([p for p in self.parts if p.kind == "stair"], z)):          # along the side of a flight, not across the front of its first step
            c = np.asarray(q.simplify(.004).exterior.coords)[::1 if q.exterior.is_ccw else -1]
            for a, b in zip(c, c[1:]):
                l = np.linalg.norm(b - a); n = np.array([b[1] - a[1], a[0] - b[0]]) / max(l, 1e-9); m = (a + b) / 2
                if l > .04 and up(m - n * .34) > up(m - n * .05) + .1: e = (b - a) / l * .02; stop = stop | Polygon([a - e - n * .01, b + e - n * .01, b + e + n * .05, a - e + n * .05])
        for a, b, n, d, z0, z1, *frames in getattr(self, "skins", []):
            if z0 < z < z1 and not frames: body = body | Polygon([a - n * .01, b - n * .01, b + n * d, a + n * d])
        for q in self.gap[r.key]:                               # none beyond a pane, none in the opening of a door that has a leaf
            if q.glass or not any(k.area.buffer(.02).contains(Point(q.mid - q.n * .5)) for k in self.rooms.values() if k.z0 == r.z0): u = (q.b - q.a) / q.w; d = max(q.deep, .02); stop = stop | Polygon([q.a - u * .4 - q.n * d, q.b + u * .4 - q.n * d, q.b + u * .4 - q.n * (d + .5), q.a - u * .4 - q.n * (d + .5)])
            elif any(k.distance(Point(q.mid)) < q.w * .75 for k in leaf): u = (q.b - q.a) / q.w; stop = stop | Polygon([q.a - u * .012 - q.n * .003, q.b + u * .012 - q.n * .003, q.b + u * .012 - q.n * .45, q.a - u * .012 - q.n * .45])
        floor = cut_at([p for p in self.parts if p.kind in ("slab", "stair", "beam", "wall", "column", "paving")], r.z0 - .03); hole = [q for q in polys(r.area.buffer(-.05) - floor.buffer(.01)) if q.area > .15]          # over a stair well or a hall of two storeys there is no floor to follow
        if sum(q.area for q in hole) < .7 * r.area.area: stop = stop | unary_union([q.buffer(.07, join_style=2) for q in hole])
        stop = unary_union([stop] + [g.buffer(.03, join_style=2) for g, z_, *_ in whole.decks(self) if abs(z_ - r.z0) < .4])          # none on the terrace side of a thin wall
        air = r.area.buffer(.30, join_style=2) - unary_union([q.area for q in self.rooms.values() if q is not r and q.z0 == r.z0]) - body - stop; air = unary_union([q for q in polys(air) if q.intersects(r.area.buffer(-.02))]); done = self.skirt = getattr(self, "skirt", {}); had = done.get(r.z0, Polygon()); m = self.S[sk.get("mat", "trim")]; body = body.simplify(.0008)
        for t, h in sk.get("steps", [[t, h]]):
            for q in polys((body.buffer(t, join_style=2) - body) & air.buffer(.0005) - had):
                if q.area < 3e-4 or q.buffer(-t * .3).is_empty: continue
                q = q.simplify(.0006); g = Group("skirting"); V, F, uv = [], [], []
                for c in (q.exterior, *q.interiors):
                    c = np.asarray(c.coords)[::1 if (c.is_ccw == (c is q.exterior)) else -1]; L = 0.0
                    for a, b in zip(c, c[1:]): k = len(V); l = float(np.linalg.norm(b - a)); V += [(*a, 0), (*b, 0), (*b, h), (*a, h)]; F.append((k, k + 1, k + 2, k + 3)); uv += [(L, 0), (L + l, 0), (L + l, h), (L, h)]; L += l
                for c in _tri(q): k = len(V); V += [(*p, h) for p in _ccw(c)]; F.append((k, k + 1, k + 2)); uv += [(p[0], p[1]) for p in V[-3:]]
                g.add(V, F, m, smooth=0, uv=uv); self.lay(g, r.z0 + .0005)
            done[r.z0] = done.get(r.z0, Polygon()) | (body.buffer(t, join_style=2) - body) & air
        if kind in ("living", "bed", "dining", "office"):
            for e, t0, t1 in self.free_walls(r, .8)[:2]: self.socket(r, e, t0 + .30, .30, 2, max(.6, t1 - t0 - .4))
        for q in self.gap[r.key]:                               # beside the door of a lift: a small steel plate with the button that calls it, on the wall or on a broad frame
            if q.glass or not any(self.s["kinds"][k] == "lift" and o.z0 == r.z0 and o.area.distance(Point(q.mid)) < .6 and o.area.distance(Point(q.mid + q.n * .3)) > o.area.distance(Point(q.mid - q.n * .3)) for k, o in self.rooms.items()): continue
            u = (q.b - q.a) / q.w; z = r.z0 + 1.10
            for p in [e + s * u * t for t in (.09, .13, .18, .25, .32) for e, s in ((q.b, 1), (q.a, -1))]:
                h = [self.ray((*(p + u * dx + q.n * .30), z + dz), (*-q.n, 0), .55) for dx in (-.045, 0, .045) for dz in (-.11, .11)]
                if not all(h) or max(k[0] for k in h) - min(k[0] for k in h) > .001 or any(k[1][:2] @ q.n < .99 for k in h): continue
                g = Group("lift button"); m = dict(kind="metal", colour="#8d8f90", gloss=.55, metal=.9); g.block((-.035, -.006, -.095), (.035, 0, .095), m, .002); turn = lambda o: setattr(o, "rotation_euler", (math.pi / 2, 0, 0)); turn(g.lathe([(.0165, .005), (.0165, .0085), (.0150, .0095), (.0005, .0095)], m, at=(0, 0, -.03), n=40)); turn(g.lathe([(.0195, .0055), (.0195, .0072), (.0172, .0072), (.0172, .0055)], dict(kind="glow", kelvin=3000, strength=1.0), at=(0, 0, -.03), n=40)); self.stick(g, (p + q.n * (.30 - h[0][0]), q.n), z); break
        put = []
        for q in self.gap[r.key]:
            if q.glass or q.w > 1.4: continue
            e = min(_edges(r.area), key=lambda e: LineString(e[:2]).distance(Point(q.mid)) + (abs(e[2] @ q.n) < .9) * 9); L = np.linalg.norm(e[1] - e[0]); u = (e[1] - e[0]) / L; t0, t1 = sorted(((q.a - e[0]) @ u, (q.b - e[0]) @ u)); k = min(leaf, key=lambda k: k.distance(Point(q.mid)), default=None); right = k is None or k.distance(Point(e[0] + u * t0)) < k.distance(Point(e[0] + u * t1))          # the lock is where the hinge is not
            sides = [(e, t1 + .16), (e, t0 - .16)] if right else [(e, t0 - .16), (e, t1 + .16)]; sides += [(f, t) for f in _edges(r.area) if abs(f[2] @ q.n) < .3 for t in (.16, np.linalg.norm(f[1] - f[0]) - .16) if np.linalg.norm(f[0] + (f[1] - f[0]) / np.linalg.norm(f[1] - f[0]) * t - q.mid) < q.w / 2 + .5]
            for f, t in sides:
                s = self.spot(r, f, t, r.z0 + 1.05, .081, .081, .30 if getattr(self, "fields", None) else .14, .02)
                if s:
                    if all(np.linalg.norm(s[1] - p) > (1.8 if kind == "hall" else .6) for p in put): self.stick(self.switch(), s, r.z0 + 1.05); put.append(s[1])          # a hall with six doors has two or three switches, not six
                    break

    def cable(self, r, x, y):
        """from a lamp over the floor to a socket at the nearest wall"""
        p = np.array([x, y]); E = [e for e in _edges(r.area.simplify(.03)) if np.linalg.norm(e[1] - e[0]) > .5]; s = None
        for e in sorted(E, key=lambda e: LineString(e[:2]).distance(Point(p))):
            a, b, n = e; u = (b - a) / np.linalg.norm(b - a); s = self.spot(r, e, float(np.clip((p - a) @ u + .16, .15, np.linalg.norm(b - a) - .15)), r.z0 + .30, .142, .072, .8)
            if s: break
        if not s: return
        _, q, n = s; g = Group("cable"); m = p + (q - p) * .5 + u * .07; g.tube([(p[0], p[1], .012), (*(p + (m - p) * .5), .004), (*m, .004), (*(q + n * .03), .004), (*(q + n * .022), .05), (*(q + n * .03), .20), (*(q + n * .03), .295)], .0032, dict(kind="lacquer", colour="#2a2a29", gloss=.3), n=8, soft=3); self.lay(g, r.z0); self.socket(r, e, s[0], .30, 2)

    def handles(self, r):
        """window handles inside, pulls on glass doors: a building without them looks like a model"""
        m = self.S.get("handle", self.S["metal"])
        for q in self.gap[r.key]:
            if not q.glass or q.z1 - q.z0 < .5 or q.full < .75: continue
            g = Group("handle"); low = q.z0 < r.z0 + .3; z = 1.05 if low else (q.z1 - q.z0) * .42; b = self.stile(q, (r.z0 if low else q.z0) + z)
            if b is None or low and not self.leads(q, r): continue                              # a fixed pane has no handle
            x, d = b
            if low: g.block((x - .012, d - .034, z - .13), (x + .012, d - .022, z + .13), m, .004); [g.tube([(x, d - .028, z + k), (x, d, z + k)], .006, m) for k in (-.09, .09)]
            else: g.block((x - .014, d - .010, z - .035), (x + .014, d, z + .035), m, .003); g.tube([(x, d - .005, z), (x, d - .038, z), (x, d - .042, z - .012), (x, d - .042, z - .115)], .0072, m, n=14, soft=1)
            self.wall(g, q, 0, q.z0 if not low else r.z0)

    def leads(self, q, r):
        """does a glass wall down to the floor open? On an upper storey only where a floor or a railing stands outside"""
        from .tags import cut_at
        from clay.solid import polys
        if r.z0 < 1.5 or not any(o.z0 < r.z0 - 2 for o in self.rooms.values()): return True
        c = self.__dict__.setdefault("_leads", {}); see = Polygon([q.a - q.n * .10, q.b - q.n * .10, q.b - q.n * .95, q.a - q.n * .95]); K = [("slab", -.05), ("slab", -.12), ("slab", -.20), ("slab", -.35), ("guard", .55), ("guard", .85)]
        for what, z in K:
            k = what, round(r.z0 + z, 2)
            if k not in c: c[k] = [p for p in polys(cut_at([p for p in self.parts if (p.kind == "guard") == (what == "guard") and (what == "guard" or p.kind not in ("glass", "frame", "door"))], k[1])) if what == "guard" or p.area > .3]
            field = see if what == "guard" else Polygon([q.a - q.n * .55, q.b - q.n * .55, q.b - q.n * .75, q.a - q.n * .75])
            if sum(p.intersection(field).area for p in c[k]) > (.0008 if what == "guard" else .4 * field.area): return True
        return False

    def stile(self, q, z):
        """the upright bar of the clay on which the handle of a window or a glass door sits, at height z: (place along the opening, depth of its face), or None. The bar between two leaves nearest to the middle; without one the side of the frame"""
        from .tags import cut_at
        from clay.solid import polys
        u = (q.b - q.a) / q.w; out = []; field = Polygon([q.a + q.n * .12, q.b + q.n * .12, q.b - q.n * .60, q.a - q.n * .60]); done = self.__dict__.setdefault("_bars", {}); k = round(z, 2)
        if k not in done: done[k] = [p for p in polys(cut_at([p for p in self.parts if p.kind in ("frame", "door")], z)) if p.area < .06]
        for p in done[k]:
            if not p.intersects(field): continue
            c = np.asarray(p.exterior.coords); t, s = (c - q.a) @ u, (c - q.a) @ -q.n
            if .024 < np.ptp(t) < .30 and np.ptp(s) > .02 and -.03 < t.mean() < q.w + .03: out.append((t.mean(), s[np.abs(t - t.mean()) < np.ptp(t) * .6].min(), np.ptp(t)))
        mid = [b for b in out if .16 * q.w < b[0] < .84 * q.w]; b = min(mid, key=lambda b: (abs(b[0] / q.w - .5) - 2 * b[2]), default=None) or (min(out, key=lambda b: -b[0]) if q.w < 1.1 and out else None); return b and (float(b[0]), float(b[1]))

    def levers(self):
        """a lever on both sides of every door leaf people use, at the end away from its hinge. A leaf may be one solid with its frame, as thick as the wall: then the leaf is the thin part in its middle.
        A grip that the clay has stays the only one on its side and gets the rose it sits on; the side without one gets the same grip at the same place, so that all doors of a house are of one family. The entrance door of a flat has a spyhole"""
        from types import SimpleNamespace as part
        from clay.world import mesh
        from .tags import cut_at
        flats = sum(v == "kitchen" for v in self.s["kinds"].values()) > 1; leaves = [(p, c) for p in self.parts if p.kind == "door" and not re.search(r"partition|\blift\b|elevator", p.full.lower()) for c in p.solid.decompose()]; small = []; turn = lambda o: setattr(o, "rotation_euler", (math.pi / 2, 0, 0))
        for p, c in leaves:                                     # a pull that is a solid of its own
            b = c.bounding_box()
            if max(b[3] - b[0], b[4] - b[1]) < .35 and b[5] - b[2] < 1.5: small.append(np.array(b))
        kin = None                                              # the bar of this house: outline from above (x from its neck to the hinge, y out of the leaf), height. Doors that have one come first, all others take after them
        for own_, p, c in [(k, p, c) for k in (True, False) for p, c in leaves]:
            V, _ = mesh(c); z0, z1 = V[:, 2].min(), V[:, 2].max()
            if not 1.2 < z1 - z0 < 2.7: continue
            q = V[:, :2]; m = q.mean(0); w, E = np.linalg.eigh(np.cov((q - m).T)); u = E[:, 1]; n = np.array([-u[1], u[0]]); m = m + u * ((q - m) @ u).min() / 2 + u * ((q - m) @ u).max() / 2 + n * (((q - m) @ n).min() + ((q - m) @ n).max()) / 2; L, th = np.ptp(q @ u), np.ptp(q @ n)
            if not .55 < L < 2.2 or th > .36: continue
            R = [r for r in self.rooms.values() if r.z0 - .1 < z0 < r.z1 and r.area.distance(Point(m)) < .6]; grip = _grips(c, m, u, n, z0); zc = grip[1] if grip else z0 + 1.05 if z1 - z0 > 1.45 else z0 + .75 * (z1 - z0)
            if bool(grip) != own_ or not R or L > 1.42 and not grip or not grip and any(abs(((b[:2] + b[3:5]) / 2 - m) @ u) < L / 2 + .1 and abs(((b[:2] + b[3:5]) / 2 - m) @ n) < .25 and z0 < (b[2] + b[5]) / 2 < z1 for b in small): continue          # a door that has its handle in the clay gets no second one
            g = unary_union(cut_at([part(solid=c)], zc + (.06 if grip else 0)))
            def hit(t):
                """from where to where the door is solid across, t metres from its middle"""
                k = g.intersection(LineString([m + u * t - n * th, m + u * t + n * th])); return min((sorted((np.asarray(e) - m) @ n for e in (h.coords[0], h.coords[-1])) for h in getattr(k, "geoms", [k]) if h.length > .01), key=lambda e: abs(sum(e)), default=None)
            mid = hit(0.0) or hit(.08) or not any(e.glass and np.linalg.norm(e.mid - m) < .5 for r in R for e in self.gap[r.key]) and hit(.22)          # a leaf with a narrow light in its middle
            if not mid or mid[1] - mid[0] > .105: continue          # a glazed door, the casing without its leaf, or no leaf at this height
            if grip: at, D = float(np.mean([k[1] for k in grip[0].values()])), next(iter(grip[0].values()))[0]
            else:
                thin = lambda t: (lambda e: e and abs(e[1] - e[0] - (mid[1] - mid[0])) < .012)(hit(t)); lo, hi = (next((k for k in np.arange(0, .16, .01) if thin(e * (L / 2 - k - .002))), .05) if th >= .096 else 0.0 for e in (-1, 1)); ends = [L / 2 - hi, -(L / 2 - lo)]; P = [m + u * e for e in ends]
                if th < .096: near = [min((min(np.linalg.norm(e - k) for k in (g_.a, g_.b)) for r in R for g_ in self.gap[r.key] if not g_.glass), default=0) for e in P]          # an open leaf: the end that stands free
                else: near = [min(min(np.linalg.norm(e - np.asarray(k)) for k in r.area.simplify(.02).exterior.coords) for r in R) for e in P]          # a closed one: its hinge is on the side of the cross wall
                e = ends[int(np.argmax(near))]; at = e - math.copysign(max(.065, .012 - kin[0].bounds[0]) if kin else .065, e)          # a bar that reaches past its neck stays clear of the frame
            X = [(t, hit(t)) for t in at + np.arange(-.09, .0901, .003)]; flat = []          # the rose lies on one flat face, not half in the field of a panelled leaf
            for (t0, a), (t1, b) in zip(X, X[1:]):
                if a and b and max(abs(a[0] - b[0]), abs(a[1] - b[1])) < .001:
                    if flat and abs(flat[-1][1] - t0) < 1e-6: flat[-1][1] = t1
                    else: flat.append([t0, t1])
            flat = [f for f in flat if f[1] - f[0] > .034]; rad = lambda f: min(.027, (f[1] - f[0]) / 2 - .001); put = lambda f: (lambda k: float(np.clip(at, f[0] + k, f[1] - k)))(min((f[1] - f[0]) / 2, rad(f) + .014)); f = min(flat, key=lambda f: abs(put(f) - at), default=None); ro, rose = (put(f), rad(f)) if f else (at, .027); at = at if grip else ro
            face = hit(ro); bar = bool(grip) and grip[2] < .05 and np.ptp(np.asarray(D.exterior.coords) @ u) >= .075          # a plain bar without its rose; a knob or a grip with its own plate needs nothing
            if not face: continue
            way = -math.copysign(1, at)
            if bar: q_ = next(iter(grip[0])); X = np.asarray(D.exterior.coords) - m; mine = kin = Polygon(np.c_[(X @ u - at) * way, -(X @ n * q_ - (-face[0] if q_ < 0 else face[1]))]), grip[2]
            else: mine = kin
            out = [next((r for r in self.rooms.values() if r.z0 - .1 < z0 < r.z1 for d in (.12, .2, .3) if r.area.contains(Point(m + n * s_ * (th / 2 + d)))), None) for s_ in (-1, 1)]; K = [r and self.s["kinds"][r.key] for r in out]; entry = flats and .85 < L < 1.25 and z1 - z0 > 1.8 and "stairs" in K and any(k in FLAT for k in K); k = self.S.get("doorset", self.S.get("handle", self.S["metal"])) if mine else self.S.get("handle", self.S["metal"])
            for s_, d, d_ in ((-1, -face[0], -mid[0]), (1, face[1], mid[1])):
                f = n * s_; a = m + u * at; own = bool(grip) and s_ in grip[0]
                if own and not bar or not own and self.ray((*(a + f * (d + .003)), zc), (*f, 0), .065): continue          # a round knob of its own; a wall stands right before this face
                g_ = Group("lever"); v = np.array([-f[1], f[0]]); x = float((ro - at) * (u @ v)); [turn(g_.lathe([(c_, 0), (c_, .006), (c_ - .003, .008)], k, at=(x, 0, z), n=32)) for c_, z in ((rose, 0), (.9 * rose, -.075))]
                if mine and not own:          # the grip of the other side, seen in a mirror
                    X = np.asarray(mine[0].exterior.coords); g_.plate(Polygon(np.c_[X[:, 0] * way * (u @ v), X[:, 1]]), -mine[1] / 2, mine[1] / 2, k, .0012)
                elif not own: x = way * round(u @ v); g_.tube([(0, 0, 0), (0, -.048, 0), (x * .012, -.052, 0), (x * .125, -.052, 0)], .0085, k, n=16, soft=1)
                if entry: e = float((m - a) @ v); turn(g_.lathe([(.0125, 0), (.0125, .002), (.0095, .0035), (.0075, .0035)], k, at=(e, d - d_, z0 + 1.50 - zc), n=32, caps=False)); turn(g_.lathe([(.0078, .0005), (.0055, .0026), (.0004, .0034)], dict(kind="lacquer", colour="#0c0d0f", gloss=.96), at=(e, d - d_, z0 + 1.50 - zc), n=32))
                self.put(g_, *(a + f * (d - .0005)), zc, math.degrees(math.atan2(f[0], -f[1])))

    def switch(self, n=1):
        g = Group("switch"); m = self.S.get("switch", T.WHITE); g.block((-.0405, -.009, -.0405), (.0405, 0, .0405), m, .002); g.block((-.030, -.0125, -.030), (.030, -.008, .030), m, .0015); return g

    def socket(self, r, e, t, z=.30, n=2, far=.5):
        """a socket near t metres along a wall, where the whole plate lies on it"""
        s = self.spot(r, e, t, r.z0 + z, .071 * n, .072, far)
        if not s: return
        g = Group("socket"); self.plug(g, (0, 0, 0), n); self.stick(g, s, r.z0 + z)

    def plug(self, g, at, n=2):
        """n sockets side by side: square plates, a round well, two holes"""
        m = self.S.get("switch", T.WHITE); x0, y, z = at; quarter = lambda o: o.__setattr__("rotation_euler", (math.pi / 2, 0, 0))
        for i in range(n): x = x0 + (i - (n - 1) / 2) * .071; g.block((x - .0352, y - .008, z - .036), (x + .0352, y, z + .036), m, .002); quarter(g.lathe([(.0205, 0), (.0205, .0085)], m, at=(x, y, z), n=32)); quarter(g.lathe([(.0185, 0), (.0185, .0088)], dict(kind="lacquer", colour="#d5d3cd", gloss=.4), at=(x, y, z), n=32)); [quarter(g.lathe([(.0024, 0), (.0024, .0091)], T.BLACK, at=(x + k * .0095, y, z), n=14)) for k in (-1, 1)]

    def hangs(self, r, q):
        """does a straight cloth suit this window? Not a pane in the slope of a roof, a gable or a slanting head: a cloth cut for the rectangle comes out through the roof. Over an arch the wall goes on on both sides: there it can hang"""
        if q.full > .97 or q.full < .75: return q.full > .97
        u = (q.b - q.a) / q.w; return all(bool(s) and s[2] in ("wall", "column", "beam") and s[1][:2] @ q.n > .5 for t in (.08, q.w - .08) for s in [self.ray((*(q.a + u * t + q.n * .06), q.z1 - .06), (*-q.n, 0), .5)])

    def proud(self, r, q, x0, x1, top, step=.06):
        """how far the building stands out before the wall face of a window between x0 and x1 along it: casing, sill, beam, column, the handle of its leaf -> (anywhere, where the rail is fixed)"""
        u = (q.b - q.a) / q.w; inside = r.area.buffer(-.01); far, high = [0.0], [0.0]; Z = np.r_[np.linspace(r.z0 + .15, q.z1, 7), q.z0 + np.arange(-.09, .12, .022), q.z1 - np.arange(.0, .14, .03), np.arange(q.z1 + .04, top + .06, .03)]
        for x in np.arange(x0, x1 + .01, step):
            if not inside.contains(Point(q.a + u * x + q.n * .6)) and not inside.contains(Point(q.a + u * x + q.n * .3)): continue          # past the corner of the room: the look would start in the next wall and push the whole rail into the room
            for z in Z[Z > r.z0 + .1]:
                s = self.ray((*(q.a + u * x + q.n * .6), z), (*-q.n, 0), .64)
                if s and s[2] in ("wall", "column", "beam", "slab", "frame", "door", "timber") and (s[1][:2] @ q.n > .5 or abs(s[1][2]) > .5): far.append(.6 - s[0]); high.append(.6 - s[0] if z > top - .01 else 0.0)
        for g in self.gap[r.key]:
            if g.glass and g.n @ q.n > .99 and abs((g.mid - q.a) @ q.n) < .3 and x0 < (g.mid - q.a) @ u < x1:
                low = g.z0 < r.z0 + .3; b = self.stile(g, r.z0 + 1.05 if low else g.z0 + (g.z1 - g.z0) * .42)
                if b: far.append((.034 if low else .05) - b[1] + float((g.a - q.a) @ q.n))
        return max(far), max(high)

    def dress_window(self, r, q, seed=0, sheer=True):
        """long curtains where the wall below is free, else a blind. The rail hangs before whatever stands out of the wall there (beam, column): the deepest fold stays 25 mm clear of it"""
        c = self.D.get("curtains", {}); kind = self.s["kinds"][r.key]
        if c.get("none"): return
        if not self.hangs(r, q): return
        if r.area.buffer(-.15).contains(Point(q.mid)): return          # a dormer: its pane stands in the slope of the roof, there is no wall for a rod
        if q.z1 - q.z0 < .75: return self.blind(q, .30)          # a low window high up in a wall (a basement): no cloth down to the floor
        below = LineString([q.a, q.b]).buffer(.25) if q.z0 > r.z0 + .5 else None
        if below and any(_foot(i).intersection(below).area > .03 for i in self.items if i.room == r.key and i.kind in ("bed1", "bed2", "desk", "dresser", "worktop", "tub")): return self.blind(q, .30)          # a bed or a desk right under the window: no cloth to the floor
        q, first = C.together(self, r, q)
        if not first: return                                    # it hangs with the opening beside it
        u = (q.b - q.a) / q.w; top = q.z1 + c.get("over", .14); top = min(max(top, min(C.reveal(self, q)[2] + .07, top + .15)), min(self.top(r, *(q.a + u * t + q.n * .12)) for t in (.06, q.w / 2, q.w - .06)) - .06)
        if top < q.z1 - .05: return                              # the slope of the roof cuts across its head: no place for a rod
        ra, rb = C.beside(self, r, q); wa, wb = C.beside(self, r, q, .14, seats=False); low = C.is_door(self, r, q); thin = c.get("sheer", True) and sheer and not low; want = float(np.clip((q.w + .6) * c.get("stack", .30) / 2, .30, .50)); L, R = (min(want, k) if k >= .20 else 0.0 for k in (ra, rb))          # a gathered curtain stands beside the glass
        if q.w < 1.3 and L and R: L, R = (L, 0.0) if (ra, seed % 2) > (rb, 1 - seed % 2) else (0.0, R)          # one is enough at a narrow opening
        if not L and not R:
            if q.w > 2.4 and not low or q.w > 3.2: L = R = .26          # glass from wall to wall: they stand at its outer ends
            elif not thin: return
        lo = -(L if L and L <= ra + .01 else min(.12, max(ra, wa))); hi = q.w + (R if R and R <= rb + .01 else min(.12, max(rb, wb)))
        inside = r.area.buffer(-.01); proud = lambda x: max([.6 - s[0] for z in (r.z0 + .3, r.z0 + 1.2, q.z1 - .1) for s in [self.ray((*(q.a + u * x + q.n * .6), z), (*-q.n, 0), .64)] if s and s[2] in ("wall", "column", "beam") and s[1][:2] @ q.n > .5] or [0.0]) if inside.contains(Point(q.a + u * x + q.n * .6)) else 0.0
        while lo < -1e-6 and proud(lo) > .25: lo = min(0.0, lo + .04); L = L if L > ra + .01 else min(L, -lo) if -lo >= .20 else 0.0          # a column beside the window: the rail ends before it, it does not hang half a metre in the room
        while hi > q.w + 1e-6 and proud(hi) > .25: hi = max(q.w, hi - .04); R = R if R > rb + .01 else min(R, hi - q.w) if hi - q.w >= .20 else 0.0
        if not L and not R and not thin: return
        lo, hi, joint = C.corners(self, r, q, lo, hi)
        self.hung[r.key] += [LineString([p, p + v * k]).buffer(.18, cap_style=2) for p, v, k in ((q.a + u * lo, u, max(L, .05)), (q.b + u * (hi - q.w), -u, max(R, .05)))]
        g = Group("curtains"); C.drapes(self, g, hi - lo, top - r.z0, seed, thin, c.get("rail", "metal"), L, R, (-(hi + lo) / 2, q.w - (hi + lo) / 2), c.get("part", 0.0), joint); far, high = self.proud(r, q, lo, hi, top)
        fold, arm = -.1, []
        for o in g.obs:                                         # not yet put anywhere: their own matrix is their place, no update of the whole scene for each window
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_basis); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; k = v[:, 1] > -.008
            if '"metal"' in (o.data.materials[0].get("spec") or "") or np.ptp(v[:, 2]) < .2: arm += [v[k]] if k.any() and np.ptp(v[:, 2]) < .1 else []          # the arms of the rail end at the wall
            else: fold = max(fold, float(v[:, 1].max()))
        off = far + max(0.0, fold + .025); gap = off - high
        for v in arm if gap > .004 else (): x, z = (v[:, k].min() / 2 + v[:, k].max() / 2 for k in (0, 2)); rad = np.ptp(v[:, 2]) / 2; m = self.S.get("trim", T.WHITE) if rad < .005 else self.S[c.get("rail", "metal")]; g.tube([(x, -.012, z), (x, gap - .001, z)], rad, m); g.lathe([(rad * 2.4, 0), (rad * 2.4, .003), (rad * 1.5, .005)], m, at=(x, gap - .0002, z), n=28).rotation_euler = (math.pi / 2, 0, 0)          # longer arms with their plate on the wall
        self.stick(g, (q.a + u * (lo + hi) / 2 + q.n * off, q.n), r.z0)

    def lamp_over(self, x, y, r, name="pendant", drop=None, seed=0):
        """a lamp at the ceiling; where nothing but a table stands below it may hang low, everywhere else 2.10 m stay free under it"""
        if self.top(r, x, y) - r.z0 < 2.3: return          # under a low roof one would run into it
        p = self.P[name]; g = Group(name); drop = drop or p.get("drop", .7); free = name != "pendant_table"; x0, y0, x1, y1 = r.area.bounds; k = dict(globe=1.0, paper=.80, drum=.42, basket=.62).get(p.get("shade"), 0); most = min(.16 * min(x1 - x0, y1 - y0), max(.30, .62 * (r.z1 - r.z0 - 2.10) / k if k else 9))          # it suits the room and hangs on a cord, not under the ceiling
        if "id" in p: T.hung(g, dict(p, free=free), r.z1 - r.z0, self.S, on=self.lamps, kelvin=p.get("kelvin", 2900))
        else: T.pendant(g, drop, self.S, p.get("shade", "dome"), min(p.get("size", .45), most) if free and p.get("shade") not in ("ring", "bar") else p.get("size", .45), on=self.lamps, mat=p.get("mat", "shade"), kelvin=p.get("kelvin", 2900), most=r.z1 - r.z0 - 2.10 if free else None)
        return self.put(g, x, y, self.top(r, x, y), 0)

    def top(self, r, x, y):
        """where the ceiling is over a spot: under a roof it is the slope"""
        s = self.ray((x, y, r.z0 + .5), (0, 0, 1), 6); return r.z0 + .5 + s[0] if s and s[2] == "roof" else r.z1

    def roofed(self, r):
        """does a room lie under the slope of a roof"""
        k = self.__dict__.setdefault("_roofed", {})
        if r.key not in k: x0, y0, x1, y1 = r.area.bounds; k[r.key] = any(s and s[2] == "roof" for x in np.linspace(x0, x1, 6)[1:-1] for y in np.linspace(y0, y1, 6)[1:-1] if r.area.contains(Point(x, y)) for s in [self.ray((x, y, r.z0 + .5), (0, 0, 1), 6)])
        return k[r.key]

    def spots(self, r, P, kelvin=2900, watt=6):
        """flush spots; only where the ceiling really is: not in the opening of a stair, not on its steps"""
        flat = lambda x, y: all(h and abs(h[0] - .5) < .05 for h in (self.ray((x + a, y + b, r.z1 - .5), (0, 0, 1), 1.2) for a, b in ((0, 0), (.12, 0), (-.12, 0), (0, .12), (0, -.12))))
        Q = [p for p in P if flat(*p)]; slope = [] if Q or not self.roofed(r) else [(p, h) for p in P for h in [self.ray((*p, r.z0 + .5), (0, 0, 1), 6)] if h and h[0] > 1.4 and h[2] in ("roof", "slab") and all(k and k[1] @ h[1] > .999 for a, b in ((.12, 0), (-.12, 0), (0, .12), (0, -.12)) for k in [self.ray((p[0] + a, p[1] + b, r.z0 + .5), (0, 0, 1), 6)])]
        for (x, y), h in slope:                                 # under a roof they sit in the slope and look away from it
            import mathutils
            g = Group("spot"); T.downlight(g, self.S, on=self.lamps, watt=watt, kelvin=kelvin); n = h[1] if h[1][2] < 0 else -h[1]; self.put(g, x, y, r.z0 + .5 + h[0], 0); p, q = self.f.out([(x, y), (x + n[0], y + n[1])]); g.root.rotation_mode = "QUATERNION"; g.root.rotation_quaternion = mathutils.Vector((*map(float, q - p), float(n[2]))).to_track_quat("-Z", "Y")
        if slope: return
        len(Q) < len(P) and print(f"  {r.key}: {len(P) - len(Q)} of {len(P)} ceiling spots left out, no ceiling there"); P = Q or [p for p in P if self.top(r, *p) == r.z1]
        for x, y in P: g = Group("spot"); T.downlight(g, self.S, on=self.lamps, watt=watt, kelvin=kelvin); self.put(g, x, y, r.z1, 0)

    def pot(self, r, x, y, name="plant", seed=0):
        """a plant from the library. planter: a pot of the style instead of its own (then `part` names the green of the model): r, high, mat, form taper | cylinder | belly | basket"""
        p = self.P[name]; p = p[self.count % len(p)] if isinstance(p, list) else p; g = Group(name); q = p.get("planter"); keep = T.model(g, p["id"], h=p.get("high"), dyes=p.get("dye"), part=p.get("part"), **({"most": 9} if q else {}))
        if q:
            R, H = q.get("r", .18), q.get("high", .34); P = [np.c_[_co(o), np.ones(len(o.data.vertices))] @ np.array(o.matrix_basis).T for o in keep]; A_ = np.vstack(P)[:, :3]; foot = A_[A_[:, 2] < A_[:, 2].min() + .03].mean(0)          # the foot of the stem goes into the middle of the pot
            for o in keep: o.location = (o.location.x - foot[0], o.location.y - foot[1], o.location.z + H - .05)
            f = dict(taper=((.72, 0), (1, 1)), cylinder=((.96, 0), (1, .03), (1, 1)), belly=((.62, 0), (.95, .28), (1.02, .55), (.90, .86), (.86, 1)), basket=((.86, 0), (1, .3), (1.02, .62), (.94, 1)))[q.get("form", "cylinder")]; o_ = [(R * a, H * b) for a, b in (f if len(f) < 4 else T.smooth_profile([(a, b) for a, b in f]))]; e = R * f[-1][0]
            g.lathe(o_ + [(e - .004, H + .003), (e - .012, H + .003), (e - .016, H - .004), (e - .018, H - .06), (.0005, H - .06)], self.S["cane"] if q.get("form") == "basket" and "cane" in self.S else dict(kind="cane", colour="#b58f60") if q.get("form") == "basket" else self.S[q.get("mat", "pot")], n=72); g.lathe([(.0005, H - .044), (e - .017, H - .046)], dict(kind="photo", tex="wood_chips", val=.45, relief=1.5, scale=.5), n=48)
        return self.put(g, x, y, r.z0, seed * 77 % 360)

    # ---- rooms
    def room_living(self, r, its):
        one = lambda k: next((i for i in its if i.kind == k), None); sofas = sorted((i for i in its if i.kind in ("sofa3", "sofa2", "sofa_corner")), key=lambda i: -i.w); chairs = [i for i in its if i.kind == "armchair"]; ct = one("coffee")
        seat = sofas + chairs + ([ct] if ct else [])
        if seat:
            R = self.D["rug"]; q, a = C.rug_seats(self, r, sofas, seat, ct); self.busy_rug = getattr(self, "busy_rug", {})
            if q: b = _foot(Item("rug", r.key, *self.off(a, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2), q[2] - q[0], q[3] - q[1], a.face)); self.busy_rug[r.key] = b.bounds; g = Group("rug"); T.rug(g, q[2] - q[0], q[3] - q[1], self.S, R.get("how", "loop"), seed=self.seed, mark=MARKS.get(R.get("mark")), art=R.get("art")); self.put(g, *b.centroid.coords[0], r.z0, a.face)
        for k, i in enumerate(sofas): g = self.piece(i.kind if i.kind in self.P else "sofa3", i, w=i.w if i.kind in self.P else min(i.w, 2.3)); self.cushions(i, g, k); k == 0 and self.D.get("throw", True) and self.throw(i, g)
        for k, i in enumerate(chairs): self.piece("armchair", i, face=i.face + i.opt.get("turn", (-1) ** k * self.D.get("loose", 4)), seed=k)
        if ct: g = self.piece("coffee", ct); self.style_top(ct, g, "coffee")
        tv = one("tv")
        if tv: self.media(r, tv)
        if sofas and "side" in self.P:                          # beside the long sofa, where the two sofas meet: small table and reading lamp
            a = sofas[0]; k = 1; aw = max(a.w, C.foot(self, a)[1] + .02)
            if len(sofas) > 1: p, q = (self.off(a, e * (a.w / 2 + .33), .05) for e in (1, -1)); k = 1 if math.dist(p, (sofas[1].x, sofas[1].y)) < math.dist(q, (sofas[1].x, sofas[1].y)) else -1
            two = next(((i, i.opt["pair"]) for i in chairs if "pair" in i.opt), None); P_ = C.side_places(self, r, a, k, aw)
            if two: P_ = [q for q in P_ if q[0] == k]            # the other end only where no small table stands between two armchairs
            if P_: k, x, y = P_[0]
            else: x, y = self.off(a, k * (aw / 2 + .31), .08)
            for n_, (x_, y_, f_) in enumerate(([(x, y, a.face)] if P_ else []) + ([(two[0].x / 2 + two[1].x / 2, two[0].y / 2 + two[1].y / 2, two[0].face)] if two else [])): g = self.piece("side", a, x=x_, y=y_, face=f_); self.hold(r, x_, y_, .3); h = Group("cup"); z = g.size[2]; T.books(h, (.0, .02, 0), 1, seed=5 + n_, tones=self.D.get("books", ("#d8cfc0",)), big=.8); n_ and P_ or cup(h, (.015, .02, .024), self.S["pot"]); self.put(h, x_, y_, r.z0 + z, f_ + 20 + 60 * n_)
            side = Point(x, y) if P_ else Point(1e3, 1e3); shut = C.door_zones(self, r, .90, .30, wide=True); back = self.ray((*self.off(a, 0, a.d / 2), r.z0 + .7), (*(np.array(self.off(a, 0, 1)) - self.off(a, 0, 0)), 0), .9); x, y = next((p for p in (self.off(a, e * (a.w / 2 + dx), dy) for e in (k, -k) for dx, dy in ((.42, a.d / 2 - .02), (.42, .30), (.78, .10), *(((.30, a.d / 2 + .20),) if back else ()))) if r.area.buffer(-.22).contains(Point(p)) and side.distance(Point(p)) > .50 and _foot(a).distance(Point(p)) > .14 and not any(q.distance(Point(p)) < .15 for q in shut) and not any(_foot(i).distance(Point(p)) < (.85 if i.kind == "dining" else .20) for i in its if i.kind not in ("coffee", "free")) and C.air(self, r, *p, .16, 1.6)), (None, None))
            if "floorlamp" in self.P and x is not None: self.piece("floorlamp", a, x=x, y=y, face=a.face + k * 40); self.hold(r, x, y, .50); self.cable(r, x, y)
        if "pendant" in self.P: o = ct or (sofas + chairs + [None])[0]; self.lamp_over(*((o.x, o.y) if o else shapely.maximum_inscribed_circle(r.area).coords[0]), r)
        for k, (x, y) in enumerate(self.corners(r, .38, self.D.get("plants", 2))): self.pot(r, x, y, "plant2" if k == 0 and "plant2" in self.P else "plant", seed=k + 1); self.hold(r, x, y, .35)
        self.eat(r, its); [self.closet(r, i) for i in its if i.kind == "closet"]; [self.shelf(r, i, k) for k, i in enumerate(its) if i.kind == "shelf"]; any(i.kind == "run" for i in its) and self.room_kitchen(r, [i for i in its if i.kind in ("run", "tall", "breakfast")]); F_ = self.free_walls(r, 1.0); own = [k for k in F_ if sofas and LineString(k[0][:2]).distance(Point(self.off(sofas[0], 0, sofas[0].d / 2))) < .35 and k[1] < (np.array([sofas[0].x, sofas[0].y]) - k[0][0]) @ (k[0][1] - k[0][0]) / np.linalg.norm(k[0][1] - k[0][0]) < k[2]][:1]          # over the sofa the picture hangs in its middle
        if own: self.hang(r, own, 1, seed=self.seed, near=(sofas[0].x, sofas[0].y)); self.hang(r, [k for k in F_ if k[0] is not own[0][0]], 1, seed=self.seed + 1)
        else: self.hang(r, F_, 2, seed=self.seed)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass: self.dress_window(r, q, k)

    def cushions(self, it, g, k=0):
        """a few cushions against the back, never in a row like soldiers"""
        K = self.D.get("cushions", [dict(mat="linen", size=[.50, .50]), dict(mat="accent", size=[.50, .34])]); w, d, _ = g.size; rng = np.random.default_rng(self.seed + k); h = Group("cushion")
        with self.home(g) as on: S = cloth.Solid(on)
        z, x1, y1 = self.seat(S, w, d)
        side = 1 - 2 * (k % 2); size = lambda c: K[c % len(K)].get("size", [.48, .48]); pair = sorted((0, 1) if k % 2 == 0 else (3, 2), key=lambda c: -np.prod(size(c)))          # a pair at one end, the smaller one before the larger; on the next sofa another pair at the other end
        for c, inn in ((pair[0], 0), (pair[1], .05 if size(pair[1])[1] < .8 * size(pair[0])[1] else .27))[int(x1 < w / 2 - .42):]:          # a sofa that brings cushions of its own gets one more, not two
            q = K[c % len(K)]; s = size(c); full = q.get("full", min(.16, .39 * s[1])); turn = -side * (.08 + rng.uniform(0, .12)); o = T.cushion(h, s[0], s[1], full, self.S[q["mat"]], at=(side * (x1 - s[0] / 2 * math.cos(turn) - full / 2 * abs(math.sin(turn)) - .02 - inn), y1 - full - .16 - inn * .4, z + .05), tilt=.34 + inn * .5 + rng.uniform(-.04, .05), turn=turn, seed=c + 2 * k, chop=.05 if inn else .22, sag=.40, on=S); S = cloth.Solids(*getattr(S, "s", [S]), cloth.Solid([o]))
        self.put(h, it.x, it.y, it.z, it.face)

    def seat(self, S, w, d):
        """measured on the model itself: height of the seat, half the room between the arms, y of the back's front"""
        first = lambda P, other: next((p for p, q in zip(P, S.at(np.array(P, np.float32))) if q < 0), other); z = float(np.median([first([(u, -.06, v) for v in np.arange(1.0, .2, -.01)], (0, 0, .44))[2] for u in (-.22, .04, .22)])); x = min(abs(first([(e * v, y, z + u) for v in np.arange(.2, w / 2, .01)], (w / 2 - .03, 0, 0))[0]) for e in (-1, 1) for u in (.09, .18, .27) for y in (-.10, .04)); return z, x, first([(0, v, z + .22) for v in np.arange(-.05, d / 2, .01)], (0, d / 2 - .1, 0))[1]

    def throw(self, it, g):
        """a wool throw in loose folds over back, seat and front near one end of the sofa"""
        w, d, h = g.size; q = Group("throw")
        with self.home(g) as on: S = cloth.Solid(on)
        z, x1, y1 = self.seat(S, w, d); T.drape(q, S, .98, 1.60, (-x1 + .34, y1 - .30, h + .06), self.S[self.D.get("throw_mat", "knit")], turn=.10, seed=self.seed, gather=2.0)
        self.put(q, it.x, it.y, it.z, it.face)

    def still(self, g, it, name="still life"):
        """a group for things on a thing: at(x, y) gives the height of its top there"""
        h = Group(name); h.at = lambda x, y, r=.05: T.top_at(g, x, y, r) or g.size[2]; return h

    def style_top(self, it, g, what):
        """books with a bowl and one tall thing: two groups, the rest of the top stays free"""
        w, d = g.size[0], g.size[1]; s = self.seed
        with self.home(g):
            h = self.still(g, it); vase = self.D.get("vase", "round"); prof = T.VASES[vase]; belly = max(a for a, _ in prof) * .80; top = C.Top(g); v = top.near(w * .24, d * .10, max(prof[0][0] * .80 + .08, belly + .03)); b = top.near(-w * .24, -d * .10, .15, [(*v[:2], belly + .17)] if v else [])
            if b: x, y, z = b; q = T.books(h, (x, y, z + .001), 2, seed=s, turn=.35, tones=self.D.get("books", ("#d8cfc0", "#7d8b83", "#efe9dd")), big=.82); T.bowl(h, (x + .01, y, z + q + .001), .065, .05, self.S["pot2"])
            if v: C.bunch(self, h, v, vase, self.S["pot"], .80, .36, 9, seed=s)
        self.put(h, it.x, it.y, it.z, it.face)

    def media(self, r, it):
        """the low cabinet with the television on it, drawn at the wall"""
        g = Group("media"); w, d = it.w, min(it.d, .46); s = self.S; h = .46; leg = .12; g.block((-w / 2, -d / 2, leg), (w / 2, d / 2, h), s["wood"], .002); W.fronts(g, -w / 2 + .02, w / 2 - .02, leg + .02, h - .02, -d / 2 + .002, s, n=max(3, round(w / .6)), how=self.D.get("fronts", "slab"), mat="wood", pull="none"); [g.tube([(x, y, 0), (x, y, leg)], .009, s["metal"], n=12) for x in (-w / 2 + .12, w / 2 - .12) for y in (-d / 2 + .06, d / 2 - .06)]
        tw = min(1.45, w * .62); th = tw * .565; g.block((-tw / 2, .04, h + .07), (tw / 2, .075, h + .07 + th), dict(kind="lacquer", colour="#0b0c0d", gloss=.35), .003); g.add([(-tw / 2 + .006, .0395, h + .077), (tw / 2 - .006, .0395, h + .077), (tw / 2 - .006, .0395, h + .064 + th), (-tw / 2 + .006, .0395, h + .064 + th)], [(0, 1, 2, 3)], dict(kind="lacquer", colour="#050606", gloss=.93), smooth=0); [g.block((x - .012, -.06, h), (x + .012, .10, h + .008), T.BLACK, .003) for x in (-tw * .36, tw * .36)]; [g.block((x - .008, .045, h), (x + .008, .060, h + .08), T.BLACK, .001) for x in (-tw * .36, tw * .36)]
        T.books(g, (w * .40, 0, h), 3, seed=self.seed + 3, tones=self.D.get("books", ("#d8cfc0", "#7d8b83"))); T.vase(g, (-w * .42, 0, h), T.VASES["bottle"], s["pot2"], .9); self.put(g, it.x, it.y, it.z, it.face)

    def make_nest(self, g, w, d, p, seed): C.make_nest(g, w, d, p, self.S)

    def _at(self, f, g, at, *a):
        """a maker of a wall thing used as a part of another one"""
        q = Group(g.name, g.col); f(q, self.S, *a)
        for o in q.obs: o.location = (o.location.x + at[0], o.location.y + at[1], o.location.z + at[2])
        g.obs += q.obs

    def niche(self, i, top):
        """a cabinet between two walls: less than 12 cm free beside it, and it is built from wall to wall -> (width, how far its middle moves to its right, does it touch a wall)"""
        u = np.array([math.cos(math.radians(i.face)), math.sin(math.radians(i.face))]); side = []
        for e in (-1, 1):
            d = [self.ray((*self.off(i, 0, y), i.z + z), (*(u * e), 0), 3) for y in (-i.d / 2 + .02, 0, i.d / 2 - .04) for z in (top - .30, top - .02, top + .08)]; d = [k[0] for k in d if k and k[2] in ("wall", "column", "beam")]; free = min(d) - i.w / 2 if d else 9; side.append(free - .0008 if -.05 < free < .12 else 0.0)
        return i.w + sum(side), (side[1] - side[0]) / 2, any(side)

    def over_bowls(self, g, r, i, bowls, wide=None):
        """a mirror over each bowl and its light: one lamp on either side of a single mirror where both have room, else one over each mirror. All of it only where it lies whole on the wall; a smaller mirror where wall or neighbour leave less"""
        b = self.D["bath"]; m = dict(dict(shape="round", frame="wood", size=[.8, .8]), **b.get("mirror", {})); w, h = m["size"]; lamp = lambda q, z: self._at(W.sconce, g, (q, 0, z), b.get("lamp", "globe"), b.get("kelvin", 3400), True, .7, 4.0);          # they light a face: the glass glows, the tiles behind it stay tiles; the room has its spots
        a = math.radians(i.face); n = np.array([math.sin(a), -math.cos(a)]); u = np.array([math.cos(a), math.sin(a)]); glass = [(*sorted(((p - (i.x, i.y)) @ u for p in (q.a, q.b))), q.z0 - i.z, q.z1 - i.z) for q in self.gap[r.key] if q.glass and q.n @ n > .95 and abs((q.mid - self.off(i, 0, i.d / 2)) @ n) < .35]
        def at_back(p, s): return s if s and abs((s[0] - p) @ n) < .03 else None          # beside a recess the wall stands further out: a lamp there would sit inside it
        def fits(x, w, h, z, air=.07): return at_back(np.array(self.off(i, x, i.d / 2)), self.flat(np.array(self.off(i, x, i.d / 2)), n, i.z + z, w, h)) if not any(x - w / 2 < q1 + air and x + w / 2 > q0 - air and z - h / 2 < z1 + air and z + h / 2 > z0 - air for q0, q1, z0, z1 in glass) else None          # and clear of the trim of a window
        X = sorted(bowls); most = min([(q - p - .08) / w for p, q in zip(X, X[1:])] + [(wide or 9) / w, 1.0]); foot = (1.22 if b.get("tap", "deck") in ("wall",) else 1.10) if wide is None or i.d > .27 else 1.14          # the lower edge stands clear of a tap on the wall
        for x in X:
            hit = next(((w * p, h * q, max(1.52, foot + h * q / 2)) for p, q in ((most, most), (.85 * most, most), (.85 * most, .85 * most), (.7 * most, .85 * most), (.7 * most, .7 * most), (.55 * most, .7 * most), *((e / w, f / h) for e, f in ((.46, .58), (.42, .58), (.38, .58), (.50, .50), (.46, .46), (.42, .42), (.38, .38)) if e <= .55 * most * w or m["shape"] != "round")) if (m["shape"] != "round" or p == q or abs(w - h) > .05) and i.z + max(1.52, foot + h * q / 2) + h * q / 2 < r.z1 - .06 and fits(x, w * p, h * q, max(1.52, foot + h * q / 2))), None)
            if hit: W.mirror(g, hit[0], hit[1], self.S, m["shape"], m.get("frame"), at=(x, 0, hit[2]))
            w_, h_, z_ = hit or (.3, .5, 1.55); side = [x + e * (w_ / 2 + .13) for e in (-1, 1)]; up = z_ + h_ / 2 + .12
            wet = [_foot(j).buffer(.07) for j in self.items if j.room == r.key and j.kind in ("shower", "tub", "tub_corner")]; side = [q for q in side if not any(k.contains(Point(self.off(i, q, i.d / 2 - .10))) for k in wet)]          # no lamp over a shower
            if len(X) == 1 and len(side) == 2 and all(abs(q) < i.w / 2 + .20 and fits(q, .12, .26, 1.62, .10) for q in side): [lamp(q, 1.58) for q in side]
            elif i.z + up + .25 < r.z1 and fits(x, .10, .10, up): lamp(x, up)
            elif len(X) == 1: [lamp(q, 1.62) for q in [q for q in side if fits(q, .12, .26, 1.66, .10)][:1]]          # one at the free side

    def mixer(self, r, i, z=.76):
        """the mixer of a corner bath: on one of its two walls near the open end of that side, where one reaches it from the room, on the wall one sees from the door (not in the corner behind a pier), whole on the wall"""
        a = math.radians(i.face); u, n = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)]); eyes = [p + q.n * .06 for q in self.gap[r.key] if not q.glass for p in (q.mid, q.a * .85 + q.b * .15, q.a * .15 + q.b * .85)]; best = None
        def seen(e, p): v = p - e; L = float(np.linalg.norm(v)); k = self.ray((*e, i.z + 1.5), (*(v / L), (z - 1.5) / L), L); return k is None or k[2] in ("door", "glass")
        for m, half, side, o in ((n, i.w / 2, u, i.d / 2), (u, i.d / 2, n, i.w / 2)):          # its back wall, then the one at its left
            for k in np.arange(half - .18, -.5 * half, -.05):
                p = np.array([i.x, i.y]) - m * o + side * k; s = self.flat(p, m, i.z + z, .46, .16)
                if s: v = sum(seen(e, s[0] + s[1] * .10 + side * q) for e in eyes for q in (-.12, .12)), -abs(round(float(k - half + .18), 2)); best = (v, s) if best is None or v > best[0] else best
        if best: g = Group("bath mixer"); W.filler(g, -.035, 0, 0, self.S); self.stick(g, best[1], i.z + z)

    def joints(self, r):
        """silicone where tiles meet in a corner and at the floor, a slim metal edge where they turn outwards"""
        m = self.S.get("joint", dict(kind="lacquer", colour="#d6d1c6", gloss=.35)); e = _edges(r.area.simplify(.004)); q = np.asarray(r.area.simplify(.004).exterior.coords)[:-1]; ccw = r.area.exterior.is_ccw
        for a, b, n in e: L = float(np.linalg.norm(b - a)); g = Group("joint"); g.add([(0, 0, 0), (L, 0, 0), (L, -.005, 0), (0, -.005, 0), (0, 0, .005), (L, 0, .005)], [(3, 2, 5, 4), (0, 3, 4), (1, 5, 2)], m, smooth=0); self.wall(g, (a, b, n), 0, r.z0 + .0005)
        for i, c in enumerate(q):
            a, b = q[i - 1] - c, q[(i + 1) % len(q)] - c
            if min(np.linalg.norm(a), np.linalg.norm(b)) < .03: continue
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); inner = (a[0] * b[1] - a[1] * b[0] < 0) == ccw; g = Group("joint"); H = min(r.z1, self.top(r, *(c + (a + b) * (.04 if inner else -.04)))) - r.z0 - .01          # under a slope it ends there, not over the roof
            if inner: P = [(0, 0), tuple(a * .005), tuple(b * .005)]; g.add([(x, y, z) for z in (0, H) for x, y in P], [(1, 2, 5, 4)], m, smooth=0)          # one skin only: two in the same place turn black
            else: k = .009; P = [tuple(a * k - b * .0012), tuple(-a * .0012 - b * .0012), tuple(b * k - a * .0012)]; g.add([(x, y, z) for z in (0, H) for x, y in P], [(0, 1, 4, 3), (1, 2, 5, 4)], self.S.get("trim_edge", dict(kind="lacquer", colour="#dedad0", gloss=.6)), smooth=0)
            for o in g.obs: v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3) + (*c, 0); o.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
            self.lay(g, r.z0)

    def bath_extras(self, r, its):
        """what makes a bathroom lived in: warm towels, a mat, a stool by the bath, something green"""
        s = self.S; W_ = _at_wall(self, r, .56, .16, .12, 1.45); lamp = unary_union([_foot(i).buffer(.44) for i in its if i.kind == "basin"]); W_ = [q for q in W_ if lamp.distance(Point(q[0][0] + (q[0][1] - q[0][0]) / np.linalg.norm(q[0][1] - q[0][0]) * q[1] + q[0][2] * .08)) > 0] or W_          # clear of the lamp beside the mirror where the walls allow it
        near = next((i for i in its if i.kind == "shower"), None) or next((i for i in its if i.kind.startswith("tub")), None)          # one steps out of the shower and takes the towel
        if W_: e, t = min(W_, key=lambda q: math.dist(q[0][0] + (q[0][1] - q[0][0]) / np.linalg.norm(q[0][1] - q[0][0]) * q[1], (near.x, near.y))) if near else W_[len(W_) // 2]; g = Group("towel rail"); W.ladder(g, .5, 1.45, s); W.towel(g, (0, -.055, 1.20), s=s, w=.37, drop=.56, seed=2); W.towel(g, (0, -.055, .66), s=s, w=.33, drop=.40, back=.3, mat="towel2" if "towel2" in s else "towel", seed=5); self.wall(g, e, t, r.z0); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); self.hold(r, *(e[0] + u * t + e[2] * .1), .3)
        else: C.hand_towel(self, r, lambda w, d, low, high: _at_wall(self, r, w, d, low, high))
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
        if v and W_: C.hand_towel(self, r, lambda w, d, low, high: _at_wall(self, r, w, d, low, high), (v.x, v.y))
        if v and v.w > 1.0: g = Group("plant"); T.model(g, "potted_plant_04", h=.24); x, y = self.off(v, -v.w / 2 + .13, v.d / 2 - .14); self.put(g, x, y, r.z0 + self.D["bath"].get("top", .80), 0)

    # ---- eating
    def table_set(self, r, it, table, chair, seats, far=.10):
        """a table with chairs at their drawn places: `far` = how far they stand off the edge"""
        g = C.table(self, it, table); P = C.seat_places(self, r, it, g, seats, far, chair) if seats else []; rng = np.random.default_rng(self.seed + 7)
        for k, (dx, dy, a) in enumerate(P): x, y = self.off(it, dx, dy); self.piece(chair, x=x, y=y, z=it.z, face=it.face + a + 180 + rng.uniform(-6, 6), w=None, seed=k)
        return g

    def eat(self, r, its):
        """every dining table of a room: rug, chairs, lamps over it, something in its middle"""
        for i in its:
            if i.kind != "dining": continue
            seats = i.opt.get("seats", 6); R = self.D.get("rug_dining")
            f = C.rug_under(self, r, _foot(i).bounds) if R else None
            if f: g = Group("rug"); T.rug(g, f[2] - f[0], f[3] - f[1], self.S, R.get("how", "tuft"), seed=4, mark=MARKS.get(R.get("mark")), high=.007, art=R.get("art")); self.put(g, (f[0] + f[2]) / 2, (f[1] + f[3]) / 2, r.z0, 0)
            t = self.table_set(r, i, "table", "chair", seats); X = C.lamp(self, i, r, t.size[2], self.P.get("pendant_table", self.P.get("pendant", {})).get("count", 2)); C.table_top(self, i, t, r.z0 + t.size[2], X)

    def room_dining(self, r, its):
        self.eat(r, its)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass: self.dress_window(r, q, 20 + k)
        if "sideboard" in self.P:                               # the longest free wall takes a sideboard with a picture over it
            for e, t0, t1 in self.free_walls(r, 1.7)[:1]:
                g = Group("sideboard"); p = self.P["sideboard"]; T.model(g, p["id"], w=min(t1 - t0 - .3, p.get("w", 1.6)), dyes=p.get("dye")); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); w_ = g.size[0]; busy = C.behind_chairs(self); t = next((t for t in sorted(np.r_[(t0 + t1) / 2, np.arange(t0 + w_ / 2 + .05, t1 - w_ / 2, .05)], key=lambda t: abs(t - (t0 + t1) / 2)) if not any(q.intersects(Polygon([e[0] + u * (t + a) + e[2] * b for a, b in ((-w_ / 2, 0), (w_ / 2, 0), (w_ / 2, g.size[1]), (-w_ / 2, g.size[1]))])) for q in busy)), (t0 + t1) / 2); c = e[0] + u * t + e[2] * (g.size[1] / 2 + .02)          # not where a chair is pulled out
                if self.taken(r).distance(Point(c)) > g.size[1] / 2 + .55 or True: a = math.degrees(math.atan2(e[2][0], -e[2][1])); self.put(g, *c, r.z0, a); h = Group("still life"); C.bunch(self, h, (-g.size[0] * .34, 0, 0), "tall", self.S["pot2"], 1.0, .42, 7, seed=12, kind="grass"); T.books(h, (g.size[0] * .30, 0, 0), 3, seed=14, tones=self.D.get("books", ("#d8cfc0",))); self.put(h, *c, r.z0 + g.size[2], a); self.hold(r, *c, .5); self.hang(r, [(e, t0, t1)], 1, seed=6, up=max(0, g.size[2] - .62), near=c)
        for k, (x, y) in enumerate(self.corners(r, .38, 1)): self.pot(r, x, y, "plant", seed=9)

    # ---- sleeping
    def room_bed(self, r, its):
        beds = [i for i in its if i.kind.startswith("bed")]; c = self.own(r, self.D.get("bed", {})); one = len(beds) < 2
        for k, i in enumerate(beds):
            g = Group("bed"); bed(g, i.w - .06, i.d - .02, self.S, c, seed=k, sleepers=2 if i.w > 1.3 else 1); self.put(g, i.x, i.y, i.z, i.face)
            if i.w > 1.3 and self.D.get("rug_bed", True):
                q = C.rug_bed(self, r, i)
                if q: h = Group("rug"); T.rug(h, q[2] - q[0], q[3] - q[1], self.S, self.D.get("rug_bed_how", "tuft"), seed=8 + k, art=self.D.get("rug_bed_art")); self.put(h, *self.off(i, (q[0] + q[2]) / 2, (q[1] + q[3]) / 2), r.z0, i.face)
            elif len(beds) > 1 and k == 0:
                x, y = self.off(i, i.w / 2 + .42, -.2)
                if C.bare(self, r).contains(_foot(Item("rug", r.key, x, y, .7, 1.3, i.face))): h = Group("rug"); T.rug(h, .7, 1.3, self.S, "tuft", seed=8); self.put(h, x, y, r.z0, i.face)
        for k, i in enumerate(q for q in its if q.kind == "night"):
            C.bedside(self, r, i, k)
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

    def desk(self, r, i, office=False, home=False):
        """home: the one desk of a study in a flat, somebody works at it: laptop, lamp, books"""
        name = "worktop" if office and "worktop" in self.P else "desk"
        if office and C.size(self, name, max(i.w, .9))[1] < .62 * i.d or not C.knees(self, name, max(i.w, .9)): g = Group("desk"); C.top_table(g, i.w - .01, i.d - .01, self.S, self.D); self.put(g, i.x, i.y, i.z, i.face)          # a writing table is no desk for an office, a console with a board where the feet go is none at all
        else: g = self.piece("desk", i, w=max(i.w, .9), **({"key": "worktop"} if office and "worktop" in self.P else {}))
        z = i.z + C.desk_height(g); rng = np.random.default_rng(int(abs(i.x) * 40) * 7 + int(abs(i.y) * 40) * 13 + 5); dx, dy, a = (rng.uniform(-.14, .14), rng.uniform(0, .10), rng.uniform(-30, 30)) if office else (.05, 0, 12); x, y = self.off(i, dx, -i.d / 2 - (.12 if office else .02) - dy); self.piece("officechair" if office and "officechair" in self.P else "deskchair" if "deskchair" in self.P else "chair", x=x, y=y, z=i.z, face=i.face + 180 + a, w=None); h = Group("work")
        if home: C.home_desk(self, h, i.w, i.d, [k for k in self.rooms if self.s["kinds"][k] == self.s["kinds"][r.key]].index(r.key), rng)
        elif office: self.desks = getattr(self, "desks", 0) + 1; C.desk_top(self, h, i.w, i.d, self.desks, rng)
        else: C.home_desk(self, h, i.w, i.d, 2 + [k for k in self.rooms if self.s["kinds"][k] == self.s["kinds"][r.key]].index(r.key), rng)
        if h.obs: self.put(h, i.x, i.y, z, i.face)

    def closet(self, r, i):
        """a wardrobe from the floor to over head height; doors in the style's front. Under a slope a low one (high); where it stands off the low wall (eaves: so far) its two sides go on to the slope and close the dead corner"""
        c = self.D.get("closet", {}); g = Group("wardrobe"); h = min(c.get("high", 2.36), r.z1 - r.z0 - .06, i.opt.get("high", 9)); w, d = i.w, max(i.d, .52) if i.d > .4 else i.d; m = self.S[c.get("mat", "closet" if "closet" in self.S else "front")]; g.block((-w / 2, -d / 2 + .022, .0), (w / 2, d / 2, h), m, .002); g.block((-w / 2 + .01, -d / 2 + .06, 0), (w / 2 - .01, -d / 2 + .062, .07), T.BLACK, 0); W.fronts(g, -w / 2, w / 2, .07, h - .012, -d / 2 + .022, dict(self.S, closet=m), n=max(1, round(w / .5)), how=c.get("how", self.D.get("fronts", "slab")), mat="closet", pull=c.get("pull", "bar")); self.eaves(g, i, w, d, h, m); self.put(g, i.x, i.y, i.z, i.face)

    def eaves(self, g, i, w, d, h, m):
        """panels from a low cabinet back to the outer wall, cut along the slope"""
        far = i.opt.get("eaves", 0)
        for e in (-1, 1) if far > .15 else ():
            x = e * (w / 2 - .010); T_ = np.linspace(.004, far, 12); P = [(self.ray((*self.off(i, x, d / 2 + t), i.z + .02), (0, 0, 1), 3) or (h,))[0] + .02 - .003 for t in T_]
            V = [(x + s, d / 2 + t, z) for s in (-.009, .009) for t, p in zip(T_, P) for z in (0.0, min(p, h))]; n = len(T_); F_ = [f for k in range(n - 1) for a in (2 * k,) for b in (2 * n,) for f in ((a, a + 1, a + 3, a + 2), (b + a, b + a + 2, b + a + 3, b + a + 1), (a + 1, b + a + 1, b + a + 3, a + 3))] + [(0, 2 * n, 2 * n + 1, 1), (2 * n - 2, 2 * n - 1, 4 * n - 1, 4 * n - 2)]
            g.add(np.array(V), F_, m)

    # ---- rooms of a whole building (dress/whole.py)
    def room_stairs(self, r, its): from . import whole; whole.room_stairs(self, r, its)
    def room_store(self, r, its): from . import whole; whole.room_store(self, r, its)
    def room_garage(self, r, its): from . import whole; whole.room_garage(self, r, its)
    def room_play(self, r, its): from . import whole; whole.room_play(self, r, its)
    def room_technical(self, r, its): from . import whole; whole.room_technical(self, r, its)
    room_studio = room_meeting = lambda self, r, its: self.room_office(r, its)
    room_dressing = lambda self, r, its: [self.closet(r, i) for i in its if i.kind == "closet"]

    # ---- cooking
    def room_kitchen(self, r, its):
        K = self.D.get("kitchen", {})
        for i in its:
            if i.kind == "run": self.run_(r, i, K)
            elif i.kind == "tall": self.tall(r, i, K)
            elif i.kind == "breakfast": g = self.table_set(r, i, "table_small", "chair", i.opt.get("seats", 4), .08); h = Group("centre"); T.bowl(h, (0, 0, 0), .16, .08, self.S["pot"]); fruit(h, (0, 0, .02), self.D.get("fruit", "#c9a24a")); self.put(h, i.x, i.y, r.z0 + g.size[2], i.face); C.lamp(self, i, r, g.size[2], 1)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass and q.z0 > r.z0 + .3: self.blind(q, .26)
        self.pockets(r, its, K); x0, y0, x1, y1 = r.area.bounds; self.spots(r, [(x, y) for x in np.linspace(x0, x1, 7)[1::2] for y in np.linspace(y0, y1, 7)[1::2] if r.area.buffer(-.2).contains(Point(x, y))])

    def blind(self, q, drop):
        """folded blinds at the head of a window, one for each metre and a half; in a deep recess they hang inside it, before the pane"""
        if q.full < .97: return                                 # no rectangle: a folded blind has no such shape
        t0, t1, top = C.reveal(self, q); L = t1 - t0 - .02; n = max(1, round(L / 1.6)); w = L / n; back = q.deep - .048 if q.deep > .10 else 0.0; u = (q.b - q.a) / q.w
        for k in range(n):
            g = Group("blind"); roman(g, w - .004, top - q.z0 - (.002 if back else 0), self.S, min(drop, .35 * (q.z1 - q.z0))); t = t0 + .01 + (k + .5) * w
            if back: self.put(g, *(q.a + u * t - q.n * back), q.z0, math.degrees(math.atan2(q.n[0], -q.n[1])))
            else: k_ = next((k for k, v in self.gap.items() if any(o is q for o in v)), None); self.stick(g, (q.a + u * t + q.n * max(0.0, self.proud(self.rooms[k_], q, t - w / 2, t + w / 2, top, .12)[0] if k_ else 0.0), q.n), q.z0)          # clear of a casing that stands out of the wall

    def pockets(self, r, its, K):
        """where counters leave a hole between them and the walls (a pier in the corner), the worktop runs on"""
        from .tags import cut_at
        U = [_foot(i).buffer(.004, join_style=2) for i in its if i.kind in ("run", "tall")]; R = [_foot(i) for i in its if i.kind == "run"]; top, t = .90, K.get("top", .03)
        if len(U) < 2 or not R: return
        P = sorted(polys(r.area - unary_union(U) - cut_at([p for p in self.parts if p.kind in ("wall", "column", "beam")], r.z0 + top - .012).buffer(.0006, join_style=2)), key=lambda q: -q.area)
        for q in P[1:]:
            if .003 < q.area < .5 and any(q.distance(k) < .01 for k in R): g = Group("worktop"); g.plate(q.buffer(.003, join_style=2), top - t, top, self.S.get("worktop", self.S["stone"]), .0012); self.lay(g, r.z0)

    def run_(self, r, i, K):
        """a counter with its cabinets. opt: sink, hob, dish = place along it from its left end; upper: list of (from, to) with wall cabinets; joint: length at an end that runs into another counter: (left, right).
        Where two counters meet in a corner the joiner closes it: a filler of 45 mm on each side of the corner, flush with both fronts, the plinth runs through, no end panel. Worktop, tiles and upstand reach the real wall behind the drawn line, round every column. grip: the shadow gap under the worktop, a finger wide with a slim metal rail behind it where the fronts have no pulls"""
        g = Group("counter"); s = self.S; o = i.opt; w, d = i.w, i.d; X = w / 2; top = .90; t = K.get("top", .03); y0 = d / 2; how = K.get("fronts", self.D.get("fronts", "slab")); pull = K.get("pull", "bar"); (jl, jr), (el, er) = self.meets(r, i); fill = .045; f = -d / 2 + .045; air = K.get("grip", .024 if pull == "none" else .012); mat = K.get("mat", "kitchen" if "kitchen" in s else "front"); s = dict(s, kitchen=s[mat])
        k_ = s["kitchen"]; g.block((-X, f, top - .26), (X, f + .018, top - t), s[K.get("rail", "metal")] if pull == "none" else k_, 0); [g.block((x, f - .021, 0), (x + .018, y0, top - t), k_, .001, grain=2) for x, j in ((-X - .001, jl or el), (X - .017, jr or er)) if not j]; g.block((-X - (.095 if el else 0), f + .05, 0), (X + (.095 if er else 0), f + .055, .10), k_, 0, grain=0)          # the box is open under the worktop, there hangs the sink
        [g.block((min(p, q), f - .020, .10), (max(p, q), f, top - t - air), k_, .0008, grain=2) for p, q, j in ((-X + jl - .0255, -X + jl + fill - .0015, jl or el), (X - jr + .0255, X - jr - fill + .0015, jr or er)) if j]
        m = s["stone"] if "worktop" not in s else s["worktop"]; wall = self.behind(i, r.z0 + top - .012); xl, xr = -X - (.0042 if el else 0), X + (.0042 if er else 0)          # stone against stone in the corner: a hairline joint
        plate = box(xl, -d / 2 + .005, xr, y0 + .16) - wall.buffer(.0006, join_style=2); plate = max(polys(plate.buffer(-.01, join_style=2).buffer(.01, join_style=2) if plate.area else plate), key=lambda q: q.area) if not wall.is_empty else box(xl, -d / 2 + .005, xr, y0); hole = None; back = lambda x, y=y0: next((k for k in np.arange(0, .16, .002) if not plate.contains(Point(x, y0 - .001 + k))), 0.0) + y0 - .001 if not wall.is_empty else y0          # back(x): where the wall really is
        g.plate(plate & box(-X, f, X, y0), .10, top - .26, k_, 0); soap = 1
        if "sink" in o:
            c = -X + o["sink"]; hole = (c - .27, c + .27, -d / 2 + .10, d / 2 - .13); x0, x1, b0, b1 = hole; mx, my = (x0 + x1) / 2, (b0 + b1) / 2; q = outline(x1 - x0, b1 - b0, .022, 6); plate = plate - Polygon(q + (mx, my)); q = q * (1 + .006 / np.ptp(q, axis=0)); steel = dict(kind="metal", colour="#c4c6c6", gloss=.62) if not K.get("dark_sink") else dict(kind="lacquer", colour="#3a3b3a", gloss=.3)
            g.loft([ring(q, z, k, mx, my) for z, k in ((top - t, 1.0), (top - .195, .997), (top - .207, .988), (top - .213, .965), (top - .2145, .93), (top - .217, .16))], steel, caps=(False, True), smooth=50); g.lathe([(.0005, .0), (.030, .0), (.0385, .0022), (.040, .0016), (.040, -.002)], steel, at=(mx, my, top - .2165), n=48); W.tap(g, (mx, b1 + .055, top), s, K.get("tap", "arc"), K.get("tap_high", .32), b1 + .055 - my); soap = 1 if x1 + .13 < X - jr else -1; W.bottles(g, (x1 + .08 if soap > 0 else x0 - .08, b1 + .03, top), s, 5, ("pump",))
        g.plate(plate, top - t, top, m, .0018)
        cuts = sorted({-X + jl + (fill if jl or el else 0), X - jr - (fill if jr or er else 0)} | {-X + o[k] + e * .30 for k in ("hob", "dish", "fridge") if k in o for e in (-1, 1)}); hard = [-X + o[k] + e * .30 for k in ("hob", "dish", "fridge") if k in o and (k != "hob" or K.get("oven_under", True)) for e in (-1, 1)]; cuts = [c for c in cuts if c in (cuts[0], cuts[-1]) or c in hard or min(c - cuts[0], cuts[-1] - c) > .12]          # only an oven, a dishwasher and a fridge have a fixed width: other fronts take a narrow rest
        for p, q in zip(cuts, cuts[1:]):
            if q - p < .12:
                if q - p > .004: g.block((p + .0015, f - .020, .10), (q - .0015, f, top - t - air), k_, .0008, grain=2)          # a rest beside them gets a blind strip, no open slot
                continue
            mid = (p + q) / 2 + X; hob = "hob" in o and abs(mid - o["hob"]) < .29; dish = "dish" in o and abs(mid - o["dish"]) < .29
            if hob and K.get("oven_under", True): z_ = top - t - .02 - .595; W.fronts(g, p, q, .10, z_ - .003, f, s, n=1, how="slab" if how == "slab" else how, mat="kitchen", pull="none"); oven(g, p, q, z_, top - t - .02, f, s)
            elif "fridge" in o and abs(mid - o["fridge"]) < .29: fridge(g, p, q, top - t - .006, f, s)
            elif dish: W.fronts(g, p, q, .10, top - t - air, f, s, n=1, how=how, mat="kitchen", pull=pull)
            else: n = max(1, round((q - p) / .60)); W.fronts(g, p, q, .10, top - t - air, f, s, n=n, how=how, mat="kitchen", pull=pull, row=1 if (hole and p < (hole[0] + hole[1]) / 2 < q) else 3 if n == 1 else 1)
        if "hob" in o: c = -X + o["hob"]; g.block((c - .295, -d / 2 + .06, top), (c + .295, d / 2 - .06, top + .005), dict(kind="lacquer", colour="#08090a", gloss=.95), .002); [g.lathe([(u, 0), (u + .0012, .0003), (u + .0024, 0)], dict(kind="lacquer", colour="#8d8f90", gloss=.3), at=(c + x, y, top + .0051), n=64, caps=False) for x, y, u in ((-.145, .10, .09), (.145, .10, .075), (-.145, -.12, .075), (.145, -.12, .105))]; pan(g, (c - .145, .10, top + .006), s)
        bs = K.get("splash", "splash" if "splash" in s else "stone"); up = o.get("upper", []); bh = K.get("splash_high", .55)
        for p, q in up or ([(0, w)] if o.get("back") else []):   # whole tiles from the worktop up, equal pieces at both ends
            z_ = s[bs].get("size", [.1, .1]); E = [back(-X + x) for x in np.arange(p + .01, q, .02)]; at = 0
            for k in range(1, len(E) + 1):
                if k == len(E) or abs(E[k] - E[at]) > .004: a, b = p + at * .02, min(q, p + k * .02) if k < len(E) else q; L = b - a; e = g.block((0, E[at] - .011, .0005), (L, E[at] - .0005, bh - .0005), s[bs], 0, at=(-X + a, 0, top)); e.data.uv_layers["m"].data.foreach_set("uv", _shift(e, even(L, z_[0], s[bs].get("shift", 0)))); at = k
        uh = K.get("upstand", .06); shut = [(p - .001, q + .001) for p, q in up] + self.panes(r, i, r.z0 + top + uh + .02)           # where no tiles stand: a low strip of the worktop's stone round the wall, not before a window
        if uh and not o.get("back") and not wall.is_empty:
            for q in polys(plate & wall.buffer(.0125, join_style=2) & box(xl, -d / 2 + .02, xr, 9) - unary_union([box(-X + a, y0 - .05, -X + b, 9) for a, b in shut])):
                if q.area > 4e-4: g.plate(q, top - .0004, top + uh, m, .0012)
        um = K.get("upper_mat"); s = dict(s, kitchen=s[um]) if um else s
        for p, q in up:
            z0 = top + bh; h = K.get("upper_high", .78); ud = .35; g.block((-X + p, y0 - ud + .02, z0), (-X + q, min(back(-X + x) for x in np.linspace(p + .02, q - .02, 9)), z0 + h), s["kitchen"], 0); W.fronts(g, -X + p, -X + q, z0, z0 + h, y0 - ud + .02, s, n=max(1, round((q - p) / .5)), how=how, mat="kitchen", pull=pull if pull != "bar" else "none"); self.strip(g, s, -X + p + .03, -X + q - .03, y0 - ud + .055, z0, (-X + o["hob"] - .31, -X + o["hob"] + .31) if "hob" in o and K.get("hood", True) else None)
        if "hob" in o and up and K.get("hood", True): c = -X + o["hob"]; z = top + bh; g.block((c - .299, y0 - .36, z - .034), (c + .299, y0 - .01, z - .001), s.get("hood", dict(kind="metal", colour="#b9bbbb", gloss=.6)), .003); g.block((c - .299, y0 - .385, z - .028), (c + .299, y0 - .355, z - .004), dict(kind="lacquer", colour="#17181a", gloss=.7), .002); [g.lathe([(.0005, -.0345), (.022, -.0345)], dict(kind="glow", kelvin=3000, strength=2.5), at=(c + e * .2, y0 - .10, z)) for e in (-1, 1)]
        g.deep = d; put = []; shut_ = up or ([(0, w)] if o.get("back") else [])
        for x, what in self.apart(o.get("still", []), w, [(o[k] - a, o[k] + b) for k, a, b in (("hob", .30, .30), ("sink", .30 if soap > 0 else .38, .38 if soap > 0 else .30)) if k in o] + [(x - .05, x + .05) for x in np.arange(.05, w, .10) if self.ray((*self.off(i, -X + x, y0 - .10), r.z0 + top + .05), (0, 0, 1), .38)] + ([(0, jl + .02)] if jl else []) + ([(w - jr - .02, w)] if jr else [])): still(self, g, (-X + x, y0 - .20, top), what); put.append((x, what))
        free = [(o[k] - .42, o[k] + .42) for k in ("hob", "sink") if k in o] + self.panes(r, i, r.z0 + top + .40) + [(x - .14, x + .26) for x, what in put if what in ("boards", "vase", "herbs")]; near = next((x for x, what in put if what in ("kettle", "coffee")), w * .6)          # sockets over the worktop: beside the kettle, on a flat piece of wall or on the tiles, never over hob or sink
        for x in sorted(np.arange(jl + .14, w - jr - .14, .02), key=lambda x: abs(abs(x - near) - .21)) if K.get("sockets", True) and not wall.is_empty else ():
            y = [back(-X + x + k) for k in (-.10, 0, .10)]; on = [p + .09 < x < q - .09 for p, q in shut_]; off = [p - .09 < x < q + .09 for p, q in shut_]
            if max(y) - min(y) < .0015 and y[1] < y0 + .16 - .004 and not any(a - .08 < x < b + .08 for a, b in free) and (any(on) or not any(off)) and not self.ray((*self.off(i, -X + x, y[1] - .03), r.z0 + top + .03), (0, 0, 1), .36) and self.ray((*self.off(i, -X + x, y[1] - .30), r.z0 + top + .27), (*(np.array(self.off(i, 0, 1)) - self.off(i, 0, 0)), 0), .33): self.plug(g, (-X + x, y[1] - (.0112 if any(on) else .0004), top + .27)); break
        self.put(g, i.x, i.y, r.z0, i.face)

    def behind(self, i, z):
        """the walls and columns at a drawn piece, at one height, seen in the frame of the piece (x to its right, y to its back)"""
        from shapely import affinity
        from .tags import cut_at
        q = cut_at([p for p in self.parts if p.kind in ("wall", "column", "beam")], z) & Point(i.x, i.y).buffer(i.w / 2 + i.d + .5); return affinity.rotate(affinity.translate(q, -i.x, -i.y), -i.face, origin=(0, 0))

    def settle(self, i):
        """what is fixed to a wall touches it: the drawn symbols stand 2 to 5 cm off (the plaster, a hand's breadth). Ware moves back to the wall and into its corner; wardrobes and tall units keep their front and get deeper"""
        if i.opt.get("settled") or i.kind not in ("vanity", "basin", "wc", "shower", "tub_corner", "closet", "tall"): return
        i.opt = dict(i.opt, settled=True); a = math.radians(i.face); u = np.array([math.cos(a), math.sin(a)]); n = np.array([math.sin(a), -math.cos(a)])
        def far(v, half, across, wide):
            D = [self.ray((*(np.array([i.x, i.y]) + across * k), i.z + z), (*v, 0), half + .2) for k in np.linspace(-wide, wide, 5) for z in (.3, .85, 1.4)]; D = [q[0] - half for q in D if q and q[2] in ("wall", "column", "beam")]; k = min(D) if D else 9; return k - .0006 if .001 < k < .13 or -.13 < k < -.001 and i.kind not in ("closet", "tall") else 0.0
        b = far(-n, i.d / 2, u, i.w * .42)
        if i.kind in ("closet", "tall"): i.d += b; i.x, i.y = self.off(i, 0, b / 2)
        else: i.x, i.y = self.off(i, 0, b)
        if i.kind in ("shower", "tub_corner"): l, r = (far(e * u, i.w / 2, n, i.d * .3) for e in (-1, 1)); i.x, i.y = self.off(i, r if r and (r <= l or not l) else -l, 0)
        if i.kind == "closet": l, r = (min(far(e * u, i.w / 2, n, i.d * .3), .08) for e in (-1, 1)); i.w += l + r; i.x, i.y = self.off(i, (r - l) / 2, 0)          # and from wall to wall when a hand's breadth is left beside it

    def strip(self, g, s, a, b, y, z, hood=None):
        """a line of light let into the underside of the wall cabinets, near their front, ending at the hood: it lights worktop and tiles"""
        import bpy
        for p, q in _rest((a, b), [hood] if hood else []):
            if q - p < .15: continue
            g.block((p, y - .009, z - .0022), (q, y + .009, z - .0002), dict(kind="metal", colour="#c9cac9", gloss=.6), .0004); g.block((p + .003, y - .006, z - .0028), (q - .003, y + .006, z - .0018), dict(kind="glow", kelvin=3000, strength=.5), 0); W_ = 7.0 * (q - p); l = bpy.data.lights.new(g.name + " light", "AREA"); l.shape = "RECTANGLE"; l.size, l.size_y = q - p - .01, .012; l.energy = W_ * T.LUX if self.lamps else 0; l.use_temperature = True; l.temperature = 3000; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = ((p + q) / 2, y, z - .0035); o["lamp"] = W_; g.obs.append(o)

    def panes(self, r, i, z):
        """where windows stand over a counter, along it from its left end, as high as z"""
        n = np.array([math.sin(math.radians(i.face)), -math.cos(math.radians(i.face))]); o = np.array(self.off(i, -i.w / 2, i.d / 2)); u = np.array([math.cos(math.radians(i.face)), math.sin(math.radians(i.face))]); return [tuple(sorted(((q.a - o) @ u - .02, (q.b - o) @ u + .02))) for q in self.gap[r.key] if q.glass and q.n @ n > .9 and abs((q.mid - o) @ n) < .3 and q.z0 < z]

    def meets(self, r, i):
        """how a counter meets others at right angles -> (length at its left and right end that disappears behind the front of another one), (does its left, its right end stand against the front of another one)"""
        j, e = list(i.opt.get("joint", (0, 0))), [False, False]; into = lambda k, x, y: ((x - k.x) * math.cos(math.radians(k.face)) + (y - k.y) * math.sin(math.radians(k.face)), -(x - k.x) * math.sin(math.radians(k.face)) + (y - k.y) * math.cos(math.radians(k.face)))
        for o in self.items:
            if o is i or o.room != r.key or o.kind != "run" or round(o.face - i.face) % 180 != 90: continue
            for q in (-1, 1):
                x, y = into(o, *self.off(i, q * i.w / 2, 0))   # an end of this one before the front of the other
                if abs(y + o.d / 2) < .08 and abs(x) < o.w / 2 + .06: e[q > 0] = True
                x, y = into(i, *self.off(o, q * o.w / 2, 0))   # an end of the other before this front: what lies behind its body cannot be opened
                if abs(y + i.d / 2) < .08 and abs(x) < i.w / 2 + .06: a = into(i, *self.off(o, q * o.w / 2, -o.d / 2))[0]; j[x > 0] = j[x > 0] or (a + i.w / 2 if x < 0 else i.w / 2 - a)
        return tuple(j), tuple(e)

    def apart(self, things, w, shut, air=.07):
        """what stands on a worktop, moved along until each thing has its own room beside hob and sink; what finds none is left out"""
        wide = dict(kettle=.27, herbs=.15, boards=.34, plates=.44, vase=.22, jars=.30, coffee=.22, bowl=.28, cloth=.32); out = []; full = [(-9, .02), (w - .02, 9)] + [(a - air + .02, b + air - .02) for a, b in shut]
        for x, what in sorted(things, key=lambda q: -wide.get(q[1], .25)):
            if what == "cloth" and not self.D.get("kitchen", {}).get("towel"): continue
            h = wide.get(what, .25) / 2; off = dict(plates=.15, jars=.105, boards=.05).get(what, 0)          # these grow to the right of their place
            for t in sorted(np.arange(h, w - h, .02), key=lambda t: abs(t - x - off)):
                if what == "cloth" or not any(t + h > a and t - h < b for a, b in full): out.append((float(t - off) if what != "cloth" else x, what)); full.append((t - h - air, t + h + air) if what != "cloth" else (0, 0)); break
        return out

    def tall(self, r, i, K):
        """fridge and oven behind tall fronts, a column of their own beside the counter"""
        g = Group("tall units"); s = dict(self.S); how = K.get("fronts", self.D.get("fronts", "slab")); mat = K.get("tall_mat", K.get("mat", "kitchen" if "kitchen" in s else "front")); s["kitchen"] = s[mat]; w, d = i.w, i.d; X = w / 2; h = K.get("high", 2.25); f = -d / 2 + .02; g.block((-X, f, .10), (X, d / 2, h), s["kitchen"], .001); g.block((-X, f + .05, 0), (X, f + .055, .10), s["kitchen"], 0); c = X - .60 if w > 1.1 else X; pull = K.get("pull", "bar"); W.fronts(g, -X, c, .10, h - .003, f, s, n=max(1, round((c + X) / .7)), how=how, mat="kitchen", pull=pull)
        if w > 1.1: W.fronts(g, c, X, .10, .68, f, s, n=1, how=how, mat="kitchen", pull=pull, row=2); oven(g, c, X, .69, 1.28, f, s); oven(g, c, X, 1.29, 1.68, f, s, small=True); W.fronts(g, c, X, 1.69, h - .003, f, s, n=1, how=how, mat="kitchen", pull="none")
        self.put(g, i.x, i.y, r.z0, i.face)

    # ---- hall and the rest
    def room_hall(self, r, its):
        """a hall: a runner behind the front door or along its longest stretch, on a wall of full height a console with a mirror (a slim one of 22 cm where 80 cm of way remain), on another one a bench under hooks, or only the hooks; one print of a size that suits its width; a lamp under any ceiling"""
        for i in its:
            if i.kind == "closet": self.closet(r, i)
        c = shapely.maximum_inscribed_circle(r.area).coords[0]; W_ = self.free_walls(r, .9); used = []; R = self.D.get("runner", {})
        out = [q for q in self.gap[r.key] if not q.glass and .7 < q.w < 2.4 and not any(k.area.buffer(.02).contains(Point(q.mid - q.n * .5)) for k in self.rooms.values() if k.z0 == r.z0)]
        def carpet(x, y, wide, L, a): g = Group("rug"); s = self.S; T.rug(g, wide, L, dict(s, rug=dict(s["rug"], colour=R.get("colour", s["rug"]["colour"]), mark=R.get("ink", s["rug"].get("mark", "#8a8378")))), R.get("how", "flat"), seed=6, mark=MARKS.get(R.get("mark", "ends")), art=R.get("art")); return self.put(g, x, y, r.z0, a)
        want = R is not None and not (isinstance(R, dict) and R.get("none")); laid = None
        for q in out[:1] if want else ():                       # the runner: straight in from the front door
            wide = R.get("wide", .80); a = q.mid + q.n * (.55 if q.w > 1.3 else q.w * .5 + .1)
            for L in np.arange(R.get("long", 2.6), 1.3, -.1):
                f = LineString([a, a + q.n * L]).buffer(wide / 2 + .10, cap_style=2)
                if r.area.contains(f) and self.level(r, f): laid = carpet(*(a + q.n * L / 2), wide, L, math.degrees(math.atan2(q.n[0], -q.n[1]))); break
        if want and not laid and (p := C.runner(self, r, R.get("wide", .80), R.get("long", 2.6))): carpet(*p)          # a hall inside a flat: along it
        for what in ("console", "slim", "bench") if "console" in self.P else ("slim", "bench"):
            if what == "slim" and used: continue
            for e, t0, t1 in W_:
                if any(e is k for k in used): continue
                g = Group(what); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); a = math.degrees(math.atan2(e[2][0], -e[2][1])); wide = min(t1 - t0 - .2, self.P["console"].get("w", 1.2) if what == "console" else .95 if what == "slim" else self.D.get("bench", 1.1))
                if wide < .75: continue
                if what == "console": p = self.P["console"]; T.model(g, p["id"], w=wide, dyes=p.get("dye")) if "id" in p else self.console(g, wide)
                if what == "console" and g.size[1] > .56: [_drop(o) for o in g.obs]; g = Group(what); self.console(g, wide)          # that model is a table, not a console: one of our own
                if what == "slim": self.console(g, wide, .22, .80)
                elif what == "console": pass
                elif "bench" in self.P: p = self.P["bench"]; T.model(g, p["id"], w=wide, dyes=p.get("dye"))
                else: self.bench(g, wide)
                w, d, h = g.size; high = dict(console=2.15, slim=1.0).get(what, 1.95); ok = None
                for t in sorted(np.arange(t0 + w / 2 + .05, t1 - w / 2, .1), key=lambda t: abs(t - (t0 + t1) / 2)):
                    s = self.flat(e[0] + u * t, e[2], r.z0 + high / 2 + .06, w + .04, high - (.10 if what == "slim" else 0))
                    if s and self.over(s[0], s[1], r.z0 + 1.0) > 1.3 and self.stands(r, s[0] + s[1] * (d / 2 + .012), s[1], w, d, .80 if what == "slim" else .90): ok = s; break
                if not ok: [_drop(o) for o in g.obs]; continue
                p = ok[0] + ok[1] * (d / 2 + .012 + (self.D.get("skirting", {}).get("thick", .014) if what == "bench" else 0)); used.append(e); self.put(g, *p, r.z0, a); self.hold(r, *p, .4)
                if what == "console": h_ = Group("still life"); C.bunch(self, h_, (-w * .30, 0, 0), "round", self.S["pot"], 1.0, .46, 9, seed=3); T.bowl(h_, (w * .25, 0, 0), .10, .05, self.S["wood"]); self.put(h_, *p, r.z0 + h, a); m = Group("mirror"); q = self.D["bath"].get("mirror", {}); W.mirror(m, .8, .8, self.S, q.get("shape", "round"), q.get("frame", "wood"), at=(0, 0, 0)); self.stick(m, ok, r.z0 + 1.54)
                elif what == "slim":
                    h_ = Group("still life"); C.bunch(self, h_, (-w * .30, 0, 0), "bottle", self.S["pot"], .8, .36, 5, seed=3); T.bowl(h_, (w * .22, 0, 0), .075, .04, self.S["wood"]); self.put(h_, *p, r.z0 + h, a); q = self.D["bath"].get("mirror", {}); z = next((z for z in (1.52, 1.42) if self.flat(ok[0], ok[1], r.z0 + z, .62, .62)), None)
                    if z: m = Group("mirror"); W.mirror(m, .55, .55, self.S, q.get("shape", "round"), q.get("frame", "wood"), at=(0, 0, 0)); self.stick(m, ok, r.z0 + z)
                else: k = Group("hooks"); self.hooks(k, w); self.stick(k, ok, r.z0 + 1.62)
                break
        if not used:                                            # too narrow for anything that stands: a rail with hooks
            for e, t0, t1 in W_:
                w = min(t1 - t0 - .3, .9); s = next((s for z in (1.62, 1.50) for t in sorted(np.arange(t0 + w / 2 + .1, t1 - w / 2 - .1, .1), key=lambda t: abs(t - (t0 + t1) / 2)) if (s := self.flat(e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * t, e[2], r.z0 + z - .20, w, .60))), None) if w > .5 else None
                if s: k = Group("hooks"); self.hooks(k, w); self.stick(k, s, r.z0 + 1.62); used.append(e); break
        self.hang(r, [k for k in self.free_walls(r, .9) if not any(np.allclose(k[0][0], e[0]) and np.allclose(k[0][1], e[1]) for e in used)], 1, seed=self.seed + 3, near=c, pair=False)
        doors = unary_union([Point(q.mid + q.n * .3).buffer(.75) for q in self.gap[r.key] if not q.glass]); a_ = r.area - doors; c = shapely.maximum_inscribed_circle(max(getattr(a_, "geoms", [a_]), key=lambda k: k.area)).coords[0] if a_.area > .4 else c          # not in the swing of a door
        if not (r.z1 - r.z0 > 2.6 and self.lamp_over(*c, r, "pendant_hall" if "pendant_hall" in self.P else "pendant")): C.low_lamps(self, r, c)

    def level(self, r, f, least=.9):
        """is there floor under all of this (no stair opening, no step, no wall)"""
        x0, y0, x1, y1 = f.bounds; P = [(x, y) for x in np.linspace(x0, x1, max(3, int((x1 - x0) / .15))) for y in np.linspace(y0, y1, max(3, int((y1 - y0) / .15))) if f.buffer(.01).contains(Point(x, y))]; H = [self.ray((x, y, r.z0 + .6), (0, 0, -1), 1.2) for x, y in P]; return bool(H) and all(h and abs(h[0] - .6) < .03 for h in H)

    def stands(self, r, c, n, w, d, least=.90):
        """can a thing of w x d stand here against its wall: floor under it, nothing of the building or the furniture in it, and `least` metres of way in front"""
        u = np.array([-n[1], n[0]]); foot = lambda far: Polygon([c + u * a + n * b for a, b in ((-w / 2, -d / 2 + .02), (w / 2, -d / 2 + .02), (w / 2, d / 2 + far), (-w / 2, d / 2 + far))]); f, g = foot(0), foot(least); solid = [_foot(i) for i in self.items if i.room == r.key and i.kind != "coffee"] + self.busy.get(r.key, []) + [LineString([q.mid - q.n * .05, q.mid + q.n * .78]).buffer(max(.38, q.w / 2 - .06), cap_style=2) for q in self.gap[r.key] if not q.glass]          # the way through a door stays free
        return r.area.buffer(.02).contains(g) and self.level(r, g) and not any(k.intersects(f) for k in solid) and not any(self.ray((*(c + n * (d / 2 + .05) + u * k), r.z0 + z), (*n, 0), least - .05) for k in (-w / 2, 0, w / 2) for z in (.3, 1.0, 1.7))

    def console(self, g, w, d=.34, h=.82):
        """a slim console: a board with a shallow drawer under it, on two frames of flat bar"""
        m, k = self.S["wood"], self.S["metal"]; X = w / 2; g.block((-X, -d / 2, h - .024), (X, d / 2, h), m, .003); g.block((-X + .06, -d / 2 + .022, h - .125), (X - .06, d / 2 - .01, h - .0245), m, .001); [g.block((a + .0015, -d / 2 + .004, h - .125), (b - .0015, -d / 2 + .0215, h - .030), m, .0012, grain=0) for a, b in ((-X + .06, 0), (0, X - .06))]
        for x in (-X + .045, X - .057): [g.block((x, y, 0), (x + .012, y + .025, h - .024), k, .0015) for y in (-d / 2 + .012, d / 2 - .037)]; g.block((x, -d / 2 + .037, .0), (x + .012, d / 2 - .037, .012), k, .001)
        g.size = (w, d, h)

    def bench(self, g, w, d=.32, h=.45):
        """a slim bench: a plank on two board legs, a rail between them, two folded blankets at one end"""
        m = self.S["wood"]; X = w / 2; g.block((-X, -d / 2, h - .032), (X, d / 2, h), m, .004); [g.block((x - .014, -d / 2 + .02, 0), (x + .014, d / 2 - .02, h - .032), m, .003, grain=2) for x in (-X + .09, X - .09)]; g.block((-X + .104, -.012, h - .115), (X - .104, .012, h - .032), m, .003); [T.pad(g, (X - .10 - a, -b, h + k * .044), (X - .10, b, h + .046 + k * .044), self.S[c], .020, .006) for k, (a, b, c) in enumerate(((.36, .125, "wool"), (.34, .118, "knit"))) if c in self.S]; g.size = (w, d, h)

    def hooks(self, g, w):
        """a rail with turned pegs at the wall"""
        m = self.S["wood"]; X = w * .42; g.block((-X, -.016, -.035), (X, 0, .035), m, .003); k = max(3, round(2 * X / .17)); [g.lathe([(.0075, 0), (.0070, .035), (.0080, .050), (.0125, .058), (.0135, .063), (.0115, .068), (.0005, .070)], m, at=(x, -.014, 0), n=28).__setattr__("rotation_euler", (math.pi / 2 - .12, 0, 0)) for x in np.linspace(-X + .07, X - .07, k)]

    def room_laundry(self, r, its):
        for i in its:
            if i.kind == "laundry": i.opt.setdefault("sink", i.w * .30); self.run_(r, i, self.D.get("kitchen", {}))
        self.room_store(r, its)

    def room_balcony(self, r, its): pass

    # ---- outside
    def _out(self):
        """frame, cushions and habits of the outdoor furniture of this style"""
        s = self.S; return s, s["outframe"] if "outframe" in s else s["metal"], s["outpad"] if "outpad" in s else s["linen"], self.D.get("outdoor", {})

    def seat_out(self, x, y, z, face, w=.80, name="outdoor chair", pillow=None):
        """a chair or sofa for outside: slim frame, thick cushions. pillow: a small coloured one in this corner (-1, 1)"""
        s, fr, pads, O = self._out(); W_ = w; g = Group(name); X = W_ / 2; r = O.get("bar", .018); [g.block((a - r, b - r, 0), (a + r, b + r, .60 if b > 0 else .60), fr, .003) for a in (-X + r, X - r) for b in (-.40, .38)]; e = .0015; [g.block((-X + e, b - r + e, .22), (X - e, b + r - e, .26), fr, .003) for b in (-.40, .38)]; [g.block((a - r - e, -.40 - r - e, .56), (a + r + e, .40, .60 + e), fr, .003) for a in (-X + r, X - r)]; [g.block((a - r + e, -.40, .22 + e), (a + r - e, .38, .26 - e), fr, .003) for a in (-X + r, X - r)]; [g.block((-X + .008, .37, z_), (X - .008, .385, z_ + .035), fr, .002) for z_ in (.34, .44, .54, .64)] if O.get("back", "rails") == "rails" else [g.block((x_, .365, .26), (x_ + .012, .385, .72), fr, .002) for x_ in np.linspace(-X, X - .012, max(2, round(W_ / .09)))] + [g.block((-X, .36, .72), (X, .39, .745), fr, .003)] if O["back"] == "bars" else [g.block((-X, .36, .24), (X, .388, .70), s.get("cane", fr) if O["back"] == "cane" else fr, .006)] + [g.block((q_ - .012, -.40, .24), (q_ + .012, .36, .56), s.get("cane", fr), .006) for q_ in ((-X + .012, X - .012) if O["back"] == "cane" else ())]; n = max(1, round(W_ / .8)); L = (W_ - .09) / n
        for k in range(n): T.pad(g, (-X + .045 + k * L, -.40, .265), (-X + .045 + (k + 1) * L, .30, .42), pads, .045, .016); T.cushion(g, L - .02, .46, .15, pads, at=(-X + .045 + (k + .5) * L, .22, .42), tilt=.20, seed=k)
        if pillow: T.cushion(g, .42, .42, .13, s.get("accent", pads), at=(pillow * (X - .30), .06, .42), tilt=.32, turn=-.12 * pillow, seed=5)
        return self.put(g, x, y, z, face)

    def table_out(self, x, y, z, r=.31, h=.36, set_=("bowl", "book")):
        """a low round table for outside"""
        s, fr, _, O = self._out(); g = Group("outdoor table"); k = r / .31; top = s["outtop"] if "outtop" in s else s["stone"]; g.lathe([(r - .02, h - .03), (r, h - .025), (r, h - .005), (r - .02, h)], top); g.lathe([(.15 * k, 0), (.15 * k, .012), (.03, .02), (.03, h - .025)], fr)
        if "bowl" in set_: T.bowl(g, (.05 * k, .06 * k, h), .10, .05, s["pot2"])
        if "book" in set_: T.books(g, (-.13 * k, -.05 * k, h), 1, seed=2, big=.7)
        if "lantern" in set_: self._lantern(g, (0, .02, h), .72)
        if "glass" in set_: [g.lathe([(.024, 0), (.030, .004), (.034, .10), (.0325, .10), (.028, .008), (.0005, .008)], dict(kind="clear"), at=(a, b_, h), n=36) for a, b_ in ((-.09, -.05), (.07, -.09))]; g.lathe([(.05, 0), (.058, .01), (.058, .15), (.032, .20), (.034, .235), (.031, .235), (.029, .20), (.054, .148), (.054, .014), (.0005, .012)], dict(kind="clear"), at=(.03, .08, h), n=48)
        return self.put(g, x, y, z, 0)

    def lounge(self, x, y, z, face, w=2.0, chairs=((-1.15, -1.35, 142), (1.15, -1.35, 218)), table=(0, -1.15)):
        """a sofa, chairs and a low table for a terrace. chairs: (to the right of the sofa's middle, to its back, turn)"""
        it = Item("lounge", "out", x, y, w, .85, face, z); self.seat_out(x, y, z, face, w, "outdoor sofa", pillow=1)
        for dx, dy, a in chairs: p, q = self.off(it, dx, dy); self.seat_out(p, q, z, face + a)
        p, q = self.off(it, *table); self.table_out(p, q, z)

    def _lantern(self, g, at, k=1.0):
        """a movable lantern: thin frame, clear panes, a candle"""
        m = self.S["metal"]; x, y, z = at; a, h, t = .085 * k, .34 * k, .005; g.block((x - a, y - a, z), (x + a, y + a, z + .012), m, .002); g.block((x - a - .006, y - a - .006, z + h), (x + a + .006, y + a + .006, z + h + .010), m, .002); [g.block((x + i * a - t, y + j * a - t, z + .01), (x + i * a + t, y + j * a + t, z + h), m, .001) for i in (-1, 1) for j in (-1, 1)]; g.tube([(x - .05 * k, y, z + h + .008), (x - .05 * k, y, z + h + .06 * k), (x + .05 * k, y, z + h + .06 * k), (x + .05 * k, y, z + h + .008)], .0035, m, n=8, soft=2)
        for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)): p = [(x + i * a - j * a, y + j * a + i * a), (x + i * a + j * a, y + j * a - i * a)]; g.add([(*p[0], z + .012), (*p[1], z + .012), (*p[1], z + h), (*p[0], z + h)], [(0, 1, 2, 3)], dict(kind="glass", still=True), smooth=0)
        c = .16 * k; g.lathe([(.034 * k, .012), (.034 * k, c), (.028 * k, c + .003), (.0005, c - .004)], dict(kind="lacquer", colour="#efe6d2", gloss=.35), at=(x, y, z), n=32); g.lathe([(.0005, c + .006), (.006, c + .016), (.0045, c + .030), (.0005, c + .046)], dict(kind="glow", kelvin=2100, strength=9.0), at=(x, y, z), n=14); self._small_light(g, (x, y, z + c + .03), .9, 2150, .012)

    def _small_light(self, g, at, watt, kelvin, r=.02, spot=None):
        import bpy
        l = bpy.data.lights.new(g.name + " light", "SPOT" if spot else "POINT"); l.energy = watt * T.LUX * (3 if spot else 1); l.shadow_soft_size = r; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = at; o["lamp"] = watt; g.obs.append(o)
        if spot: l.spot_size = math.radians(spot); l.spot_blend = .9

    def outside_lamp(self, g):
        """marks a lamp of the garden: dark by day, whatever the rooms do (dress/shot.py)"""
        import bpy
        for o in g.obs:
            if o.type == "LIGHT": o["out"] = 1; continue
            for k, m in enumerate(o.data.materials):
                if m and '"glow"' in (m.get("spec") or "") and not m.get("out"): n = bpy.data.materials.get(m.name + " out") or m.copy(); n.name = m.name + " out"; n["out"] = 1; n["spec"] = m["spec"] if m["spec"].endswith(" out") else m["spec"] + " out"; o.data.materials[k] = n
        return g

    def lantern(self, x, y, z, k=1.0): g = Group("lantern"); self._lantern(g, (0, 0, 0), k); g = self.outside_lamp(self.put(g, x, y, z, 17 * k)); [o.__setitem__("evening", 1) for o in g.obs]; return g          # put out in the evening, not by day (dress/render.py)

    def evening(self, watt):
        """dark styles with lamps of black metal light only the floor: for the evening pictures each room gets one more soft lamp at the height of a standing lamp, so that its walls show. watt: for 10 m2"""
        for r in self.rooms.values():
            if not any(q.glass for q in self.gap[r.key]): continue
            c = shapely.maximum_inscribed_circle(r.area).coords[0]; g = Group("evening lamp"); self._small_light(g, (0, 0, 0), watt * min(r.area.area, 30) / 10, 2900, .20); self.put(g, *c, r.z0 + 1.75, 0)
            for o in g.obs: o["evening"] = 1; o.visible_camera = o.visible_glossy = False

    def pool_light(self, x, y, z, face, watt=45):
        """a flat lamp that hangs on the wall of a pool under water and lights it in the evening"""
        g = Group("pool light"); g.lathe([(.0005, .012), (.055, .012), (.062, .004), (.062, 0)], dict(kind="metal", colour="#c9cccb", gloss=.6), n=48).rotation_euler = (math.pi / 2, 0, 0); q = g.lathe([(.0005, .0135), (.046, .0135), (.046, .012)], dict(kind="glow", kelvin=4200, strength=2.2), n=40); q.rotation_euler = (math.pi / 2, 0, 0)
        self._small_light(g, (0, -.03, 0), watt, 4300, .04); return self.outside_lamp(self.put(g, x, y, z, face))

    def path_light(self, x, y, z, h=.42):
        """a low garden light on a spike: it can be moved, throws a small round pool of light down"""
        g = Group("path light"); m = self.S["metal"]; g.lathe([(.011, -.05), (.011, h - .01)], m, n=16); g.lathe([(.012, h - .025), (.066, h - .006), (.070, h), (.068, h + .008), (.012, h + .018), (.0005, h + .018)], m, n=40); g.lathe([(.0005, h - .024), (.022, h - .022), (.022, h - .018)], dict(kind="glow", kelvin=2800, strength=3.0), n=20); self._small_light(g, (0, 0, h - .035), 1.6, 2850, .02, spot=150); return self.outside_lamp(self.put(g, x, y, z))

    def lamp_wall(self, x, y, z, face, how=None):
        g = Group("wall lamp"); W.sconce(g, self.S, how or self.D.get("sconce", "tube")); return self.outside_lamp(self.put(g, x, y, z, face))

    def doormat(self, x, y, z, face): g = Group("doormat"); g.block((-.40, -.25, 0), (.40, .25, .014), dict(kind="photo", tex="hessian_230", dye="#8a7350", relief=3.0, scale=1.6), .004); self.put(g, x, y, z, face)

    def free_spot(self, x, y, z, r, h):
        """where a crown of radius r (m) stands free: from the wanted place it moves away from parapets, panes and walls that are nearer -> x, y and the radius it may have there. h: heights at which it looks round"""
        D = [(math.cos(a), math.sin(a)) for a in np.arange(12) * math.pi / 6]; look = lambda x, y: [min([q[0] for e in h if (q := self.ray((x, y, z + e), (a, b, 0), r))] + [r]) for a, b in D]; best = (0, x, y)
        for _ in range(9):
            L = look(x, y); best = max(best, (min(L), x, y))
            if min(L) > r - .015: break
            i = int(np.argmin(L)); j = (i + 6) % 12; s = min((r - L[i]) * .6 + .01, max((L[j] - L[i]) / 2, .0)); x -= D[i][0] * s; y -= D[i][1] * s
        return best[1], best[2], best[0]

    def pot_out(self, x, y, z, k=0, high=1.5, size=1.0, grass=False):
        """a tall outdoor pot with an olive, or a lower one with grasses. The crown stays inside the balcony: the pot moves away from the parapet, and where there is no room the plant grows slimmer"""
        from . import garden as K
        if grass: x, y, _ = self.free_spot(x, y, z, .34 * max(size, .8), (.45, .80))
        else:
            id, part = self.D.get("outplant", ["island_tree_01", None]); s = K.plant(id, "1k", part, most=500000)[1]; wide = max(s[0], s[1]) / 2 * high / s[2]; x, y, free = self.free_spot(x, y, z, min(wide, 1.2), (.60, .92, .52 * size + high * .6))
            slim = float(np.clip(free / min(wide, 1.2), .42, 1.0))
        g = Group("outdoor pot"); m = self.S["outpot"] if "outpot" in self.S else self.S["pot2"]; h = .52 * size; q = size; g.lathe([(.17 * q, 0), (.18 * q, .005), (.235 * q, h - .02), (.24 * q, h), (.222 * q, h), (.215 * q, h - .06), (.0005, h - .06)], m); g.lathe([(.0005, h - .055), (.214 * q, h - .055)], dict(kind="photo", tex="wood_chips", val=.6)); self.put(g, x, y, z, 0)
        if grass: p = self.f.out([(x, y)])[0]; o = K.tall_grass([(float(p[0]) + .05 * math.cos(2.1 * i) * q, float(p[1]) + .05 * math.sin(2.1 * i) * q, .1, .55) for i in range(4)], f"pot grass {k}", seed=11 + k); o.location.z = z + self.f.dz + h - .06; g.obs.append(o); return          # its plant belongs to the pot: on the floors from above it is shown and left out with it
        id, part = self.D.get("outplant", ["island_tree_01", None]); c, s = K.plant(id, "1k", part, most=500000); p = self.f.out([(x, y)])[0]; g.obs += K.copies(c, [(float(p[0]), float(p[1]), z + self.f.dz + h - .06, 2.1 * k, (high / s[2] * slim, high / s[2] * slim, high / s[2]))], g.col, "pot plant")

    def lounger(self, x, y, z, face, seed=0):
        s = self.S; fr = s["outframe"] if "outframe" in s else s["metal"]; pads = s["outpad"] if "outpad" in s else s["linen"]; g = Group("lounger"); X, Y = .34, .98; [g.block((a - .02, -Y, .24), (a + .02, Y, .30), fr, .004) for a in (-X, X)]; [g.block((a - .02, b - .02, 0), (a + .02, b + .02, .24), fr, .004) for a in (-X, X) for b in (-Y + .12, Y - .25)]; [g.block((-X, b, .27), (X, b + .05, .285), fr, .002) for b in np.linspace(-Y, .20, 12)]; T.pad(g, (-X + .01, -Y + .02, .295), (X - .01, .28, .375), pads, .03, .008); o = T.pad(g, (-X + .01, 0, 0), (X - .01, .74, .08), pads, .03, .008); import mathutils; o.data.transform(mathutils.Matrix.Translation((0, .27, .30)) @ mathutils.Matrix.Rotation(math.radians(38), 4, "X")); up = mathutils.Matrix.Translation((0, .27, .30)) @ mathutils.Matrix.Rotation(math.radians(38), 4, "X")
        for lo, hi in [((x_ - .02, 0, -.028), (x_ + .02, .76, -.006)) for x_ in (-X + .02, X - .02)] + [((-X + .02, y_, -.022), (X - .02, y_ + .055, -.006)) for y_ in np.linspace(.02, .70, 8)]: g.block(lo, hi, fr, .002).data.transform(up)
        a = math.radians(38); [g.tube([(x, .27 + .50 * math.cos(a), .28 + .50 * math.sin(a)), (x, .27 + .50 * math.cos(a) + .20, .27)], .011, s["metal"], n=10) for x in (-X + .03, X - .03)]          # the stays of the back
        o = T.pad(g, (-.23, .46, .076), (.23, .68, .145), pads, .034, .010); o.data.transform(up)          # the head cushion lies on the upper third and hangs on a strap over the back
        [g.block((x_ - .012, .66, .070), (x_ + .012, .762, .0745), pads, 0).data.transform(up) for x_ in (-.15, .15)]
        if seed % 2 == 0 and "towel" in s: W.rolls(g, (.10, -Y + .16, .374), .3, s, n=1, r=.062, l=.44)          # a rolled towel at the foot of every second one
        self.put(g, x, y, z, face)

    def free_beside(self, r, i, k, w=.40):
        """is there wall and air for a paper roll or a brush beside the pan (k = 1: its right side)"""
        f = Point(self.off(i, k * w, i.d / 2 - .10)).buffer(.07); return r.area.buffer(-.02).contains(f) and not any(q is not i and _foot(q).intersects(f) for q in self.items if q.room == r.key)

    def room_bath(self, r, its):
        for i in its:
            g = Group(i.kind); b = self.D["bath"]; s = self.S; how = b.get("tap", "deck"); y0 = i.d / 2
            if i.kind == "vanity":
                wide, dx, niche = self.niche(i, b.get("top", .80)); i = Item(i.kind, i.room, *self.off(i, dx, 0), wide, i.d, i.face, i.z, dict(i.opt, bowls=[x - dx for x in i.opt.get("bowls", (0.0,))])); y0 = i.d / 2
                W.vanity(g, i.w, i.d, s, niche=niche, bowls=i.opt.get("bowls", (0.0,)), top=b.get("top", .80), front=b.get("front", "front"), tap_=how, fluted=b.get("fluted", False), style=b.get("fronts", "slab"), pull=b.get("pull", "none"), open_=i.opt.get("open", 0), up=b.get("up", .12)); self.over_bowls(g, r, i, i.opt.get("bowls", (0.0,)))
                free = max(i.opt.get("bowls", (0.0,))) + .22 + .06, i.w / 2 - .055; kinds = next((k for k in (("pump", "jar", "low"), ("pump", "low"), ("pump",)) if .033 + .105 * (len(k) - 1) + (.064 if k[-1] == "low" else .033) < free[1] - free[0]), ())          # between bowl and edge, 5 cm clear of the edge
                if kinds: W.bottles(g, (min(max(i.opt.get("still", i.w * .30), free[0] + .033), free[1] - .105 * (len(kinds) - 1) - (.064 if kinds[-1] == "low" else .033)), -i.d * .42, b.get("top", .80)), s, seed=self.seed, kinds=kinds)
            elif i.kind == "basin" and i.d < .27:                # a guest WC: a slim basin on a slim cabinet, its tap on the wall
                g.tapmat = s["tap"]; h = i.w / 2; W.basin(g, (0, -.125, .74), i.w - .05, .20, .10); g.block((-h, -.235, .70), (h, 0, .74), s["stone"], .003); W.fronts(g, -h + .005, h - .005, .40, .70, -.215, s, n=1, how=self.D.get("fronts", "slab"), pull="none"); g.block((-h + .005, -.215, .40), (h - .005, 0, .70), s["wood"], 0); W.tap(g, (-.05, 0, .955), s, "wall", reach=.115); self.over_bowls(g, r, i, (0.0,), .42)
            elif i.kind == "basin":
                deck = how != "wall"; g.tapmat = s["tap"]; W.basin(g, (0, -.255 if deck else -.22, .74), .46, .31 if deck else .37, .125); g.block((-.26, -.42, .70), (.26, 0, .74), s["stone"], .003); W.fronts(g, -.25, .25, .36, .70, -.40, s, n=1, how=self.D.get("fronts", "slab"), pull="none"); g.block((-.25, -.40, .36), (.25, 0, .70), s["wood"], 0); W.tap(g, (0, -.048, .74), s, how, .27, .15) if deck else W.tap(g, (-.055, 0, .985), s, "wall", reach=.17); self.over_bowls(g, r, i, (0.0,), .55)
            elif i.kind == "wc": k = [k for k in (1, -1) if self.free_beside(r, i, k)]; W.wc(g, s, b.get("plate", "tap"), sides=k); C.paper(self, r, i)
            elif i.kind == "shower": W.shower(g, i.w, i.d, s, glass=i.opt.get("glass", ("front",)), door=i.opt.get("door", 0), head=b.get("head", "round")); C.shower_side(self, r, i, g)
            elif i.kind == "tub_corner": W.tub(g, corner_tub(i.w, i.d), s, h=.55); self.put(g, i.x, i.y, i.z, i.face); self.mixer(r, i); continue
            elif i.kind == "tub": W.tub(g, outline(i.w, i.d, .5 * min(i.w, i.d) * b.get("round", .75), 14), s, h=.56); a = math.radians(i.face); k = self.ray((i.x, i.y, i.z + .78), (-math.sin(a), math.cos(a), 0), i.d / 2 + .12); W.filler(g, 0, k[0], .76, s) if k and k[2] in ("wall", "column", "beam") else W.tap(g, (0, i.d / 2 + .075, 0), s, "ell", .92, .24); self.put(g, i.x, i.y, i.z, i.face); continue          # a wall behind it carries the mixer; a bath that stands free gets one from the floor
            elif i.kind == "rail": W.ladder(g, .5, 1.45, s); W.towel(g, (0, -.055, 1.02), s=s, w=.40, seed=2)
            x, y = self.off(i, 0, y0); self.put(g, x, y, i.z, i.face)
        self.bath_extras(r, its); self.joints(r)
        for k, q in enumerate(self.gap[r.key]):
            if q.glass and q.w > .6 and self.D["bath"].get("blind", True): self.blind(q, .30)
        x0, y0, x1, y1 = r.area.bounds; n = max(1, round((x1 - x0) / 1.4)); m = max(1, round((y1 - y0) / 1.4)); self.spots(r, [(x, y) for x in np.linspace(x0, x1, 2 * n + 1)[1::2] for y in np.linspace(y0, y1, 2 * m + 1)[1::2] if r.area.buffer(-.2).contains(Point(x, y))], 3600, 11)


def _ccw(c): return c if (c[1] - c[0])[0] * (c[2] - c[0])[1] > (c[1] - c[0])[1] * (c[2] - c[0])[0] else c[::-1]


def _rest(whole, shut):
    """what is left of a stretch (a, b) without some parts of it"""
    out = []; t = whole[0]
    for a, b in sorted(shut) + [(whole[1], whole[1])]:
        if min(a, whole[1]) - t > .04: out.append((t, min(a, whole[1])))
        t = max(t, b)
    return out


def _shift(o, du):
    """the map of a thing moved along x"""
    v = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers["m"].data.foreach_get("uv", v); v[::2] += du; return v


def _at_wall(F, r, w, d, low=0.0, high=None):
    """places for a thing of w x d against a free wall of a room -> [(edge, t)], where it touches nothing and keeps the way free"""
    from shapely import affinity
    T_ = unary_union([_foot(i).buffer(.04) for i in F.items if i.room == r.key] + F.busy.get(r.key, []) + [Point(q.mid + q.n * .3).buffer(max(.4, q.w / 2 + .05)) for q in F.gap[r.key] if not q.glass]); out = []
    for e in _edges(r.area.simplify(.04)):
        a, b, n = e; L = np.linalg.norm(b - a); u = (b - a) / L
        for t in np.arange(w / 2 + .04, L - w / 2 - .03, .08):
            p = a + u * t; f = Polygon([p - u * w / 2 + n * .01, p + u * w / 2 + n * .01, p + u * w / 2 + n * d, p - u * w / 2 + n * d])
            if f.intersects(T_) or not r.area.buffer(.005).contains(f) or any(q.glass and abs(q.n @ n) > .9 and abs((q.mid - a) @ n) < .3 and abs((q.mid - a) @ u - t) < (q.w + w) / 2 for q in F.gap[r.key]): continue
            if high and not F.flat(p, n, (low + high) / 2 + F.rooms[r.key].z0, w, high - low): continue          # a thing that hangs needs one flat wall behind it
            out.append((e, t))
    return out


def _grips(c, m, u, n, z0):
    """the grips that a door leaf of the clay has (m: its middle, u: along it, n: across) -> ({side: (outline from above, place of its neck along the leaf)}, height of their middle, how high they are), or None. Found as what stands out of the leaf at one height and not a little over it"""
    from types import SimpleNamespace as part
    from clay.world import mesh
    from .build import fittings, pieces
    from .tags import cut_at
    V, F = mesh(c); T = V[F]; i = np.nonzero(fittings(T, np.zeros(len(F), int)))[0]; Z = []; one = [part(solid=c)]; out = {}
    if len(i): _, v = np.unique(np.round(T[i].reshape(-1, 3), 4), axis=0, return_inverse=True); k = pieces(np.zeros((v.max() + 1, 3)), v.reshape(-1, 3)); Z = [(T[i[k == j], :, 2].min(), T[i[k == j], :, 2].max()) for j in np.unique(k)]; Z = [z for z in Z if .6 < sum(z) / 2 - z0 < 1.5]
    if not Z:                                                   # a long pull, as on the entrance door of a house: it stands out at the height of a hand, neither far below nor far above
        if V[:, 2].max() - z0 < 1.9: return None
        leaf = cut_at(one, z0 + .42) | cut_at(one, z0 + 1.80); far = lambda q, v: float(np.ptp(np.asarray(q.exterior.coords) @ v))
        for q in polys(cut_at(one, z0 + 1.05) - leaf.buffer(.0004, join_style=2)):
            if .012 < far(q, u) < .12 and .02 < far(q, n) < .12: p = np.asarray(q.centroid.coords[0]) - m; out.setdefault(1 if p @ n > 0 else -1, (Polygon(q.exterior), float(p @ u)))
        return (out, z0 + 1.05, .03) if out else None
    a, b = max(Z, key=lambda z: z[1] - z[0]); leaf = cut_at(one, b + .03)
    for q in polys(cut_at(one, (a + b) / 2) - leaf.buffer(.0004, join_style=2)):
        if q.area < 5e-5: continue
        s = 1 if (np.asarray(q.centroid.coords[0]) - m) @ n > 0 else -1; neck = q & leaf.buffer(.003); at = float((np.asarray((neck if neck.area > 1e-6 else q).centroid.coords[0]) - m) @ u)
        if s not in out or q.area > out[s][0].area: out[s] = Polygon(q.exterior), at
    return (out, (a + b) / 2, b - a) if out else None


def _drop(o):
    import bpy
    bpy.data.objects.remove(o)


def glow_shade(F, h, i, z):
    """light in a library lamp: a bulb in the middle of its shade"""
    g = Group("lamp light"); T.bulb(g, (0, 0, h.size[2] * .74), 6, r=.022, up=bool(F.P["tablelamp"].get("shade"))); F.put(g, i.x, i.y, z, i.face)
    k = F.P["tablelamp"].get("shade")                        # from which part of its height on the lamp is a fabric shade
    if k: T.shade(h.obs, h.size[2] * k, 6, 3.14 * min(h.size[:2]) * h.size[2] * (1 - k))


def cup(g, at, m): x, y, z = at; g.lathe([(.024, 0), (.036, .008), (.041, .045), (.040, .085), (.037, .085), (.037, .05), (.0005, .012)], m, at=at); g.tube([(x + .038, y, z + .07), (x + .066, y, z + .066), (x + .066, y, z + .032), (x + .038, y, z + .024)], .0045, m, soft=2)


def fruit(g, at, colour, n=5):
    """fruit in a bowl, each lying its own way: a scanned model by its name (lemon, food_apple_01 ..), or lemons of a colour"""
    r = np.random.default_rng(5)
    if not colour.startswith("#"):
        import bpy, mathutils
        X = []; k = 0; m = 4                                    # four in a ring and one on top; of big ones only three
        while k < (m + 1 if m == 4 else m):
            q = Group(g.name, g.col); new = T.model(q, colour, at=at, turn=.6); bpy.context.view_layer.update()
            if len(new) > 1: X = new; break                    # a group that was scanned as it lay
            o = new[0]; B = np.array([o.matrix_world @ mathutils.Vector(c) for c in o.bound_box]); lo, hi = B.min(0), B.max(0); w = max(q.size[:2]) / 2 * .97; m = 3 if w > .043 else 4; top = k == 4; d = 0 if top else w * 1.03 / math.sin(math.pi / m); a = k * 2 * math.pi / m + r.uniform(-.1, .1)
            o.matrix_world = mathutils.Matrix.Translation((at[0] + d * math.cos(a), at[1] + d * math.sin(a), at[2] + w * (1.0 if not top else 1.95) + (.10 * d if d > .05 else 0))) @ mathutils.Euler((r.uniform(-.8, .8), r.uniform(-.8, .8), r.uniform(0, 6.28))).to_matrix().to_4x4() @ mathutils.Matrix.Translation(tuple(-(lo + hi) / 2)) @ o.matrix_world; X.append(o); k += 1
        g.obs.extend(X); return
    for k in range(n):
        a = k * 2.51; R = r.uniform(.026, .029); L = R * r.uniform(1.38, 1.5); t = np.linspace(0, math.pi, 26); prof = [(max(R * math.sin(q) ** .92 * (1 - .0 * q), .0004), -math.cos(q) * L + (.006 if q > 2.7 else -.005 if q < .35 else 0) * (1 if q > 2.7 or q < .35 else 0)) for q in t]; o = g.lathe(prof, dict(kind="fruit", colour=colour), n=32, smooth=70); q = .0 if k == 4 else .052; o.location = (at[0] + q * math.cos(a), at[1] + q * math.sin(a), at[2] + (.062 if k == 4 else .030)); o.rotation_euler = (math.pi / 2 + r.uniform(-.25, .25), r.uniform(-.2, .2), a + r.uniform(.6, 2.2)); g.tube([(0, 0, L + .003), (.001, 0, L + .008)], .0022, dict(kind="lacquer", colour="#6b6a3a", gloss=.1), n=7); q_ = g.obs[-1]; q_.location, q_.rotation_euler = o.location, o.rotation_euler


def pan(g, at, s): g.lathe([(.075, 0), (.098, .004), (.10, .01), (.10, .10), (.103, .103), (.097, .10), (.097, .012), (.0005, .008)], s.get("pan", dict(kind="lacquer", colour="#3b4643", gloss=.6)), at=at); g.lathe([(.104, .104), (.09, .115), (.04, .124), (.012, .126), (.012, .138), (.018, .142), (.0005, .147)], s.get("pan", dict(kind="lacquer", colour="#3b4643", gloss=.6)), at=at); [g.tube([(at[0] + e * .10, at[1] - .03, at[2] + .075), (at[0] + e * .13, at[1] - .02, at[2] + .078), (at[0] + e * .13, at[1] + .02, at[2] + .078), (at[0] + e * .10, at[1] + .03, at[2] + .075)], .006, T.BLACK, soft=1) for e in (-1, 1)]


def fridge(g, x0, x1, z1, y, s):
    """a fridge under the counter: a door of brushed steel with its bar, air slots at its foot"""
    a, b = x0 + .003, x1 - .003; m = s.get("hood", dict(kind="metal", colour="#b9bbbb", gloss=.6)); g.block((a, y - .030, .105), (b, y, z1), m, .004); g.tube([(b - .045, y - .070, z1 - .46), (b - .045, y - .070, z1 - .06)], .0075, s["tap"]); [g.tube([(b - .045, y - .070, z), (b - .045, y - .028, z)], .0055, s["tap"]) for z in (z1 - .42, z1 - .10)]
    g.block((a, y + .012, .012), (b, y + .05, .098), T.BLACK, 0); [g.block((a + .02, y + .006, z), (b - .02, y + .014, z + .006), m, 0) for z in (.026, .042, .058, .074)]


def oven(g, x0, x1, z0, z1, y, s, small=False):
    """a built-in oven: a door of black glass with a window that shows a little of the inside, bar handle, over it the panel with two knobs and a small clock"""
    a, b = x0 + .003, x1 - .003; bl = dict(kind="lacquer", colour="#0e0f10", gloss=.90); pan_ = .09 if not small else .07; zp = z1 - pan_; m = s["tap"]; w = b - a
    g.block((a, y - .020, z0), (b, y, z1), dict(kind="lacquer", colour="#1a1b1c", gloss=.55), .002); g.block((a + .002, y - .0245, z0 + .002), (b - .002, y - .019, zp - .003), bl, .0015); g.block((a + .002, y - .0245, zp), (b - .002, y - .019, z1 - .002), bl, .0015)
    if not small: g.block((a + .075, y - .0249, z0 + .075), (b - .075, y - .0240, zp - .115), dict(kind="lacquer", colour="#2b2622", gloss=.94), .0006); g.block((a + .072, y - .0247, z0 + .072), (b - .072, y - .0239, zp - .112), dict(kind="lacquer", colour="#050505", gloss=.7), .0006)
    z = zp - .050; g.tube([(a + .045, y - .062, z), (b - .045, y - .062, z)], .0075, m); [g.tube([(x, y - .062, z), (x, y - .02, z)], .0055, m) for x in (a + .08, b - .08)]
    for e in (-1, 1) if not small else (): k = g.lathe([(.0205, 0), (.0205, .004), (.0175, .006), (.0170, .022), (.0150, .024), (.0005, .024)], m, n=48); k.rotation_euler = (math.pi / 2, 0, 0); k.location = ((a + b) / 2 + e * w * .30, y - .0245, zp + pan_ / 2)
    c = (a + b) / 2; [g.block((c + q - .004, y - .0250, zp + pan_ / 2 - .008), (c + q + .004, y - .0246, zp + pan_ / 2 + .008), dict(kind="glow", kelvin=6500, strength=.012, body="#0c0d0e"), 0) for q in (-.022, -.010, .010, .022)]


def still(F, g, at, what):
    """what stands on a worktop"""
    x, y, z = at; s = F.S; al = s["tap"]
    if what == "boards": [_board(g, (x + .11 * k, y + .20 - (.38, .29)[k] * math.sin(.15 + .03 * k) - .012 - .026 * k, z), (.24, .19)[k], (.38, .29)[k], s.get("board" + "2" * k, dict(kind="wood", wood=("walnut_veneer", "white_oak_veneer")[k], gloss=.3, relief=.4)), .15 + .03 * k) for k in range(2)]
    elif what == "jars": [(g.lathe([(.045, 0), (.047, .004), (.047, h), (.043, h + .006), (.0445, h), (.0445, .006), (.0005, .005)], dict(kind="glass", still=True), at=(x + .105 * k, y, z)), g.lathe([(.0438, .008), (.0438, h * .72), (.0005, h * .72)], dict(kind="photo", tex=t, scale=.3), at=(x + .105 * k, y, z)), g.lathe([(.047, h + .002), (.047, h + .022), (.0005, h + .024)], s["wood"], at=(x + .105 * k, y, z))) for k, (h, t) in enumerate(((.18, "gravel_floor"), (.14, "sand_03"), (.10, "gravel_floor_04")))]
    elif what == "kettle": kettle(g, at, s)
    elif what == "coffee": b = T.BLACK; g.block((x - .10, y - .12, z), (x + .10, y + .14, z + .03), b, .006); g.block((x - .10, y + .02, z + .03), (x + .10, y + .14, z + .30), b, .01); g.block((x - .10, y - .12, z + .22), (x + .10, y + .03, z + .32), al, .01); g.lathe([(.018, 0), (.018, .03), (.03, .03), (.03, .045)], al, at=(x, y - .06, z + .175)); cup(g, (x, y - .06, z + .032), s["pot"])
    elif what == "herbs": T.model(g, "potted_plant_04", at=(x, y, z)); 
    elif what == "bowl": T.bowl(g, at, .13, .08, s["pot"]); fruit(g, (x, y, z + .018), F.D.get("fruit", "#e0b93a"))
    elif what == "vase": C.bunch(F, g, at, "jug", s["pot"], .85, .38, 9, seed=17)
    elif what == "plates": [g.lathe([(.05, 0), (.052, .003), (.125 - .003 * k, .016), (.127 - .003 * k, .019), (.12, .018), (.05, .006), (.0005, .006)], s["pot"], at=(x, y, z + .0075 * k), n=48) for k in range(5)]; [T.bowl(g, (x + .30, y, z + .022 * k), .075, .05, s["pot"], t=.004) for k in range(3)]
    elif what == "cloth": b = -g.deep / 2 + .025; g.tube([(x - .20, b, z - .10), (x - .20, b - .038, z - .10), (x + .20, b - .038, z - .10), (x + .20, b, z - .10)], .0055, s["metal"], soft=1); W.towel(g, (x, b - .038, z - .10), .30, .42, s, back=.30, mat="linen", seed=4, thick=.004)          # only with a rail to hang on


def _board(g, at, w, h, m, tilt, t=.017):
    """a cutting board that leans on the wall: round corners, a neck with a hole to hang it by"""
    import mathutils
    neck = min(.085, h * .28); q = (box(-w / 2, 0, w / 2, h - neck).buffer(-.022).buffer(.022) | box(-.030, h - neck - .03, .030, h - .001).buffer(-.024).buffer(.024)).buffer(.014).buffer(-.014) - Point(0, h - .030).buffer(.0095)
    o = g.plate(q, -t / 2, t / 2, m, .0025, grain=2, up="y", smooth=55); o.data.transform(mathutils.Matrix.Translation(at) @ mathutils.Matrix.Rotation(-tilt, 4, "X")); return o


def kettle(g, at, s):
    """a kettle for the hob: low round body with a soft shoulder, lid with a wooden knob, bow handle, a short spout that lies close to the body and ends with an oblique lip"""
    x, y, z = at; m = s.get("kettle", dict(kind="lacquer", colour="#23272a", gloss=.62, coat=.4)); st = dict(kind="metal", colour="#b9bab8", gloss=.72); body = T.smooth_profile([(.082, .004), (.094, .022), (.098, .055), (.090, .092), (.066, .122), (.046, .131)], 8); g.lathe([(.0005, 0), (.078, 0), (.082, .004)] + body + [(.044, .133), (.0445, .130)], m, at=at, n=96, smooth=60); g.lathe([(.0005, .1435), (.018, .1425), (.036, .1375), (.0445, .1335), (.0445, .1315), (.0005, .1315)][::-1], m, at=at, n=72, smooth=60); g.lathe([(.006, .143), (.006, .149)], st, at=at, n=24); g.lathe(T.smooth_profile([(.0065, .149), (.0135, .154), (.0150, .162), (.0110, .170), (.001, .172)], 5), s["wood"], at=at, n=36, smooth=60)
    P = np.array([(.080, 0, .048), (.108, 0, .070), (.124, 0, .100), (.142, 0, .126)]); t = np.linspace(0, 1, 26); P = np.array([[np.interp(k, np.linspace(0, 1, 4), P[:, j]) for j in range(3)] for k in t]); P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4; P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4; R = np.interp(t, (0, .35, 1), (.0215, .0150, .0105)); g.tube(P + np.array(at), R, m, n=28); g.tube([P[-1] + at, P[-1] + at + np.array([.0010, 0, .0012])], .0086, dict(kind="lacquer", colour="#0a0a0a", gloss=.1), n=24)          # the spout and its dark mouth
    a = np.linspace(-.02, math.pi + .02, 40); H = np.c_[x - .083 * np.cos(a), np.full(40, y), z + .108 + .118 * np.maximum(np.sin(a), 0) ** .8]; g.tube(H, .0042, st, n=16); i = slice(12, 28); g.tube(H[i], np.r_[.0075, .0095, np.full(12, .0100), .0095, .0075], s["wood"], n=24); [g.lathe([(.0085, -.004), (.0085, .004)], st, at=(x + e * .083, y, z + .107), n=24).__setattr__("rotation_euler", (0, math.pi / 2, 0)) for e in (-1, 1)]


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


MARKS = {None: None, "stripe": lambda u, v: (np.abs((v * 9) % 1 - .5) < .035) & (np.abs(u) < .47), "ends": lambda u, v: np.any([np.abs(np.abs(v) - a) < b for a, b in ((.462, .0016), (.448, .0050), (.434, .0016))], axis=0), "rails": lambda u, v: np.any([np.abs(np.abs(u) - a) < b for a, b in ((.430, .012), (.385, .004))] + [np.abs(np.abs(v) - a) < b for a, b in ((.470, .0045), (.455, .0015))], axis=0), "kelim": lambda u, v: np.any([np.abs((np.abs(v) * 7.5) % 1 - a) < b for a, b in ((.38, .012), (.50, .055), (.62, .012))], axis=0), "grid": lambda u, v: (np.abs((v * 8) % 1 - .5) < .03) | (np.abs((u * 6) % 1 - .5) < .03), "border": lambda u, v: (np.abs(np.abs(u) - .455) < .008) | (np.abs(np.abs(v) - .44) < .011), "diamond": lambda u, v: (np.abs(((u * 5 + v * 7) % 1) - .5) < .035) | (np.abs(((u * 5 - v * 7) % 1) - .5) < .035)}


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
        if how == "rattan": g.block((-X - .03, Y - t, .17), (-X + .03, Y, hb), m, .008); g.block((X - .03, Y - t, .17), (X + .03, Y, hb), m, .008); g.block((-X + .029, Y - t + .003, hb - .065), (X - .029, Y - .003, hb - .005), m, .006); g.block((-X + .02, Y - .02, .4), (X - .02, Y - .012, hb - .05), dict(kind="photo", tex="hessian_230", dye="#d9b98a", relief=2.5, scale=2.2), 0)
        else: n = conf.get("boards", 3); h = (hb - .17) / n; [g.block((-X - .025, Y - t, .17 + i * h), (X + .025, Y, .17 + (i + 1) * h - .004), m, .004) for i in range(n)]
    T.pad(g, (-X + .004, -Y + (.05 if how == "iron" else .004), .325 if how == "soft" else .30), (X - .004, Y - t - .004, top), S["sheet"], .045, .006); hard = Group("hard", g.col); hard.block((-X - .05, Y - t, .1), (X + .05, Y + .03, max(hb, 1.1)), S["sheet"], 0); base = cloth.Solids(cloth.Solid(g.obs + hard.obs)); _drop(hard.obs[0])          # the mattress fills its frame
    dice = np.random.default_rng(seed + 17); P = conf.get("pillows", [["sheet", .70, .50], ["linen", .66, .48]]); k = sleepers; back = Y - t; front = back - .4; throw = S[conf.get("throw_mat", "wool")]
    for row, (mat, pw, ph) in enumerate(P[:2]):                 # they lean on the headboard, the second row on the first
        lay = [T.cushion(g, min(pw, (w - .04) / k - .02), ph, .17 - .015 * row, S[mat], at=((i - (k - 1) / 2) * (w / k) * (.97 - .04 * row), back - .36 - .17 * row, top + .06), tilt=(.50, .66)[row] + dice.uniform(-.05, .05), turn=(-1) ** i * (.03 + .05 * row) + dice.uniform(-.05, .05), seed=seed * 3 + row * 2 + i, chop=(.05 + .15 * row) * dice.uniform(.5, 1.3), sag=.42, on=base, seam=.0065 if row == 0 else conf.get("flange", .025), full=.72) for i in range(k)]; front = min(v.co.y for o in lay for v in o.data.vertices); base = cloth.Solids(*base.s, cloth.Solid(lay))
    fold = min(front - .06, Y - .5); one = sleepers == 1; d = T.duvet(g, base, w + 2 * conf.get("side", .30) * (.72 if one else 1), -Y + .075 if how == "iron" else -Y - (.13 if one else .26), fold, conf.get("turned", .34), top, S[conf.get("duvet", "linen")], .05 * conf.get("puff", 1.0), seed); d["tag"] = "duvet"; base = cloth.Solids(*base.s, cloth.Solid([d]))
    if conf.get("bolster", True): T.cushion(g, .55 if k == 2 else .45, .32, .14, S[conf.get("accent", "accent")], at=(.05, front - .17, top + .16), tilt=.42, turn=.06, seed=seed + 4, on=base, sink=.018)          # the duvet gives way under it
    if conf.get("throw", True): T.drape(g, base, 1.25, w + .42, (.03, max(-Y + .42, min(-Y + (.68 if how == "iron" else .50), fold - conf.get("turned", .34) - .44)), top + .13), throw, turn=math.pi / 2 + .05, seed=seed + 1, gather=1.8)
    g.top = top; return g


def _co(o):
    v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); return v.reshape(-1, 3)


def bpy_view():
    import bpy
    bpy.context.view_layer.update()
