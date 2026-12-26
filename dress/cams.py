"""All cameras of a building by itself, and for every picture the plan with the place and the direction it was taken from.
    python3 -m dress.cams <project> [again | outside | rooms [name,name]]     finds the cameras (kept in <work>/cams.json, the same for every style): all of them anew, or a part
    python3 -m dress.cams <project> where <folder>     draws the direction plans
A photographer walks round a room, holds the camera into every corner and keeps the best place. That is what happens here: many places and directions, each looked at with rays against the building and the real furniture (one style is set up for
that), each with a mark: the main pieces whole in the picture, much of the room, a window, nothing big before the lens, no door leaf or bare wall that fills it."""
from __future__ import annotations
import importlib, json, math, os, sys, time
import numpy as np
from builtins import all as every          # `all` is a function of this file
from dataclasses import dataclass, replace
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union
from shapely.prepared import prep
from clay.solid import polys
from clay.world import mesh

COMPASS = ("north", "north_east", "east", "south_east", "south", "south_west", "west", "north_west")
# what a picture of a room is about: (part of the name of a thing, weight). What is not named here counts by its size
WORTH = [("stairs", 2.6), ("guard", 1.2), ("sofa", 3), ("bed", 3), ("counter", 3), ("tall units", 1.6), ("vanity", 2.8), ("basin", 2.4), ("tub", 2.6), ("shower", 1.2), ("wc", .9), ("table_small", 1.8), ("table", 2.2), ("coffee", 1.3), ("armchair", 1.4), ("media", 1.5), ("night", .8), ("tablelamp", .4), ("deskchair", .6), ("officechair", .6),
         ("desk", 1.9), ("worktop", 1.9), ("meeting", 2.6), ("reception", 2.4), ("bookcase", 1.3), ("display", 1.4), ("console", 1.8), ("bench", 1.4), ("wardrobe", 1.3), ("sideboard", 1.5), ("mirror", .5), ("picture", .5), ("plant", .4), ("chair", .5), ("towel rail", .4), ("laundry", 2.5), ("car", 3)]
SKIP = ("joint", "skirting", "switch", "lift button", "socket", "cable", "spot", "lever", "handle", "door trim", "wall panel", "mat", "rug", "doormat", "cup", "still life", "work", "cushion", "throw", "hooks", "centre")          # flat or small: neither subject nor obstacle


def compass(v, north=0.0):
    """the name of a direction of the world (its y axis points `north` degrees from north)"""
    return COMPASS[int(round((math.degrees(math.atan2(v[0], v[1])) + north) % 360 / 45)) % 8]


# ------------------------------------------------------------------ rays
class Scene:
    """what a camera can see, as triangles: each belongs to a number of `what` = (name, kind)"""
    def __init__(self): self.V, self.F, self.own, self.what, self.n = [], [], [], [], 0

    def add(self, name, kind, V, F):
        if len(F): self.V.append(V); self.F.append(F + self.n); self.own.append(np.full(len(F), len(self.what))); self.what.append((name, kind)); self.n += len(V)
        return len(self.what) - 1

    def ready(self):
        from clay.rays import Rays
        class Quick(Rays):
            def _keep_thin_parts_of_real_faces(self): pass      # only for drawings
        self.rays = Quick(np.vstack(self.V), np.vstack(self.F)); self.own = np.append(np.concatenate(self.own), -1); return self

    def hit(self, o, d):
        """number of what is seen (-1: nothing) and how far, in lengths of d"""
        o = np.broadcast_to(np.asarray(o, float), d.shape); f, z = self.rays.hit(o, np.asarray(d, float)); return self.own[f], np.where(f < 0, np.inf, z)


CLEAR = ("glass", "clear", "frosted", "veil", "unseen", "water")


def coarse(v, f, cell=.012, most=3000):
    if len(f) < most: return v, f
    _, i, k = np.unique(np.round(v / cell).astype(np.int64), axis=0, return_index=True, return_inverse=True); v, f = v[i], k.ravel()[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; return v, f[np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]] if len(f) else f


def triangles(obs, frame, dz=0.0, cell=.012):
    """the furniture of one group in the frame of the building; panes and light curtains let the look through. Fine models are made coarse: corners in the same little cube of 12 mm become one"""
    V, F, n = [], [], 0
    for o in obs:
        if o.type != "MESH" or not o.data.polygons or any(m.type == "NODES" for m in o.modifiers): continue
        me = o.data; me.calc_loop_triangles(); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); f = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get("vertices", f); m = np.empty(len(me.loop_triangles), int); me.loop_triangles.foreach_get("material_index", m)
        clear = [i for i, q in enumerate(me.materials) if q and any(f'"kind": "{k}"' in (q.get("spec") or "") for k in CLEAR)]; f = f.reshape(-1, 3)[~np.isin(m, clear)]; M = np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; v[:, :2] = frame.into(v[:, :2]); v[:, 2] -= dz
        v, f = coarse(v, f, cell)
        V.append(v); F.append(f + n); n += len(v)
    return (np.vstack(V), np.vstack(F)) if V else (np.zeros((0, 3)), np.zeros((0, 3), int))


@dataclass
class Thing:
    name: str
    room: str
    foot: object            # outline on the floor, frame of the building
    z0: float
    z1: float
    V: np.ndarray
    F: np.ndarray


def furnished(S, site, items, keys, style="scandinavian"):
    """the rooms with the furniture of one style, set up only to be looked at -> the things in them. In other styles other models stand at the same places. It clears the open Blender scene"""
    import bpy
    from . import check, furnish, render
    out = []; by = {}; [by.setdefault(k.split("/")[0], []).append(k) for k in keys]
    for L in by.values():                                       # floor by floor: a whole building at once takes 6 GB
        room_free(4.5); bpy.ops.wm.read_factory_settings(use_empty=True); F = furnish.Furnish(site, S.MAIN, items, render.style(style)); F.run(L); bpy.context.view_layer.update()
        for g in F.made:
            s = check.standing(g, F.f)
            if not s or s[0].geom_type != "Polygon": continue
            c = s[0].centroid; r = next((r for r in F.rooms.values() if r.z0 - .2 <= (s[1] + s[2]) / 2 <= r.z1 + .1 and r.reach.buffer(.05).contains(c)), None)
            if r: V, T = triangles(g.obs, F.f, F.f.dz); out.append(Thing(g.name, r.key, s[0], s[1], s[2], V, T))
        F.made = []
    bpy.ops.wm.read_factory_settings(use_empty=True); return F, out


# ------------------------------------------------------------------ rooms
LENS = (20, 22, 24, 26); SHIFT = (-.46, -.40, -.34, -.27, -.21, -.15, -.10, -.06, -.02); BACK = (0.0, .35, .7, 1.05, 1.4); RATIO = 9 / 16; WIDE = 36; COLS, ROWS = 40, 38          # grid of the widest lens; ROWS cover all shifts. The strongest ones only in rooms where one could not see the floor otherwise


def split(t, z):
    """a thing in two: what lies under this level and what over it"""
    up = t.V[t.F][:, :, 2].min(1) > z
    return (replace(t, z1=z, F=t.F[~up]), Thing("mirror", t.room, t.foot, z, t.z1, t.V, t.F[up])) if up.sum() > 1 and (~up).sum() > 1 else (t,)


class Room:
    """one room and everything a camera in it can see"""
    def __init__(self, F, r, kind, things):
        self.F, self.r, self.kind = F, r, kind; self.beds = [(np.array([i.x, i.y]), np.array([math.sin(math.radians(i.face)), -math.cos(math.radians(i.face))])) for i in getattr(F, "items", ()) if i.room == r.key and i.kind.startswith("bed")]; near = r.area.buffer(4.5); self.id = {}; x0, y0, x1, y1 = near.bounds; S = self.S = Scene(); self.t = [t for t in things if t.room == r.key]
        for p in F.parts:
            b = p.solid.bounding_box()
            if p.kind in ("water", "ground", "paint", "garden", "plant") or b[0] > x1 or b[3] < x0 or b[1] > y1 or b[4] < y0 or b[2] > r.z1 + 4 or b[5] < r.z0 - .5: continue
            i = S.add(p.name, p.kind, *(M := mesh(p.solid)))
            if p.kind == "stair" and kind in ("stairs", "hall", "living") or p.kind == "guard" and kind == "stairs":          # the stair is what a staircase is about
                V, T = M; t = V[T]; c = t.mean(1); a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); import shapely; k = (c[:, 2] > r.z0 - .1) & (c[:, 2] < r.z1 + .3) & shapely.contains_xy(r.area.buffer(.05), c[:, 0], c[:, 1]) & (a > 1e-6)
                if k.sum() > 8: self.id[i] = Thing("stairs" if p.kind == "stair" else "guard", r.key, MultiPoint(t[k].reshape(-1, 3)[:, :2]).convex_hull, r.z0, r.z1, V, T[k])
        for k, t in enumerate(q for t in things for q in (split(t, r.z0 + 1.12) if kind == "bath" and t.room == r.key and t.name.startswith(("basin", "vanity")) else (t,))):          # the mirror hangs in one group with its basin, but it is a thing of its own in a picture
            if t.room != r.key and not (t.foot.intersects(near) and r.z0 - .1 < t.z1 < r.z1 + .3) or t.name.startswith(SKIP) and t.name not in ("rug",): continue
            i = S.add(t.name, "thing", t.V, t.F)
            if t.room == r.key and not t.name.startswith(SKIP): self.id[i] = t
        S.ready(); self.kinds = np.array([k for _, k in S.what] + ["none"]); self.windows = [q for q in F.gap[r.key] if q.glass]; self.doors = [q for q in F.gap[r.key] if not q.glass]
        self.dry = not any(t.name.startswith(("basin", "vanity", "tub")) for t in self.id.values()); self.main = [i for i in self.id if self.worth(self.id[i]) >= .3]; self.W = np.array([self.worth(self.id[i]) for i in self.main]); self.P = [self.corners(self.id[i]) for i in self.main]
        self.big = r.area.area; self.high = r.z1 - r.z0; self.shifts = SHIFT if self.big < 3.5 else SHIFT[1:] if self.big < 6 else SHIFT[3:]; e = max(self.edges(), key=lambda e: np.linalg.norm(e[1] - e[0])); d = e[1] - e[0]; self.turn = math.atan2(d[1], d[0]); self.stand = unary_union([t.foot.buffer(.12) for t in self.t if t.z0 < r.z0 + 1.7 and t.z1 > r.z0 + .25 and not t.name.startswith(SKIP)]); self.high_ = unary_union([t.foot.buffer(.05) for t in self.t if t.z0 < r.z0 + 1.7 and t.z1 > r.z0 + 1.0 and not t.name.startswith(SKIP)])          # over a desk or a bed one cannot stand, but a camera behind the wall looks over it
        if kind == "bath": self.high_ = self.stand

    def edges(self):
        from .furnish import _edges
        return _edges(self.r.area.simplify(.03))

    def worth(self, t):
        if self.kind == "bath" and t.name.startswith("mirror"): return 1.5          # the wall over a basin belongs to a bath
        if self.kind == "bath" and t.name.startswith("wc") and not any(q.name.startswith(("tub", "shower")) for q in self.id.values()): return 2.0          # a room with a WC and a basin is about both
        if self.kind in ("hall", "stairs") and t.name.startswith("picture"): return .30          # a hall is about the hall, not about a print
        w = next((w for k, w in WORTH if t.name.startswith(k)), None)
        if t.name.startswith(("curtains", "blind", "pendant", "wall lamp")): return .0
        if self.kind == "bath" and self.dry and t.name.startswith(("shower", "towel")): return 3.0 if t.name.startswith("shower") else .3          # a room with a shower alone is about the shower
        w = w if w is not None else min(2.0, 1.6 * t.foot.area ** .5 * min(1.5, t.z1 - t.z0)); return w * (1.6 if self.kind == "hall" and t.name.startswith(("console", "bench", "mirror")) else .5 if self.kind == "bed" and t.name.startswith("desk") else 1.0)

    def corners(self, t):
        """points all over a thing, the more the bigger a face is, and its outline on the floor: how many of them are in the picture says how much of it is cut off"""
        q = np.asarray(t.foot.simplify(.05).exterior.coords)[:-1]; z0 = max(t.z0, self.r.z0); q = np.vstack([q, (q + np.roll(q, -1, 0)) / 2]); T = t.V[t.F]; a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1); g = np.random.default_rng(3)
        if t.name.startswith("shower"): return np.vstack([np.c_[q, np.full(len(q), z)] for z in (z0, z0, z0 + 1.0, z0 + 1.9)])          # mostly glass
        i = g.choice(len(T), 90, p=a / a.sum()); r = g.random((90, 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]; return np.vstack([T[i, 0] + r[:, :1] * (T[i, 1] - T[i, 0]) + r[:, 1:] * (T[i, 2] - T[i, 0]), np.c_[q, np.full(len(q), z0)][:12]])

    def open(self):
        """no ceiling over it: a terrace, a gutter or a light well that the walls close like a room"""
        x0, y0, x1, y1 = self.r.area.bounds; P = np.array([(x, y, self.r.z0 + 1.2) for x in np.linspace(x0, x1, 9) for y in np.linspace(y0, y1, 9) if self.r.area.buffer(-.05).contains(Point(x, y))]).reshape(-1, 3); return len(P) > 0 and (self.S.hit(P, np.tile((0, 0, 1.0), (len(P), 1)))[0] < 0).mean() > .6

    # ---- where one can stand
    def places(self):
        """along the walls 28 and 42 cm off them, in the corners, in the openings of the doors (their closed leaf is then behind the camera), and some in the depth of a big room"""
        r = self.r; step = .16 if self.big < 6 else .32; ok = prep(r.area.buffer(-.13 if self.big < 6 else -.20, join_style=2)); out = []
        for off in (.28, .42) + ((.9, 1.5) if self.kind == "stairs" else (.9,) if self.big > 14 else (.14,) if self.big < 6 else ()):          # in a bath the camera stands with its back to the wall
            for g in polys(r.area.buffer(-off, join_style=2)):
                for l in [g.exterior, *g.interiors]: out += [np.asarray(l.interpolate(s).coords[0]) for s in np.linspace(0, l.length, max(4, int(l.length / step)), endpoint=False)] + [np.asarray(c) for c in l.simplify(.05).coords[:-1]]
        out = [p for p in out if ok.contains(Point(p))]
        for q in self.doors:                                    # in the opening: as deep as the recess before the leaf
            if q.w > 1.6: continue
            u = (q.b - q.a) / q.w; s = self.S.hit((*(q.mid + q.n * .05), r.z0 + 1.5), np.array([[*-q.n, 0.0]])); deep = min(.30, float(s[1][0]) - .05)
            for k in {round(max(deep - .07, -.12), 3), -.12}: out += [q.mid - q.n * k + u * t for t in (0, -.22 * q.w, .22 * q.w)]
        G = {}
        for p in out: G.setdefault((round(p[0] / .11), round(p[1] / .11)), p)
        out = [(p, z) for p in G.values() if not self.high_.contains(Point(p)) and (z := next((z for z in (1.5, 1.2, .95) if self.free(p, z)), None))]; low = np.mean([z < 1.5 for _, z in out]) if out else 0; return [(p, z) for p, z in out if z == 1.5 or low > .3]          # under a roof the camera goes down with the ceiling

    def free(self, p, z=1.5, near=.055):
        """is there air round the lens, and a ceiling over it"""
        if self.S.hit((*p, self.r.z0 + z), np.array([[0, 0, 1.0]]))[0][0] < 0: return False
        a = np.linspace(0, 2 * math.pi, 24, endpoint=False); d = np.c_[np.cos(a), np.sin(a), 0 * a]; w, s = self.S.hit((*p, self.r.z0 + z), np.vstack([d, d + (0, 0, .5), d - (0, 0, .5)])); return s.min() > near and not (w < 0).all()

    # ---- how good is a picture
    def grid(self, yaws, cols=COLS, rows=ROWS):
        """directions through the widest picture, all shifts, for each yaw: [yaw, row, column, xyz]; forward part 1, so a distance along it is the depth"""
        t = WIDE / 2 / LENS[0]; u = (np.arange(cols) + .5) / cols * 2 * t - t; h = WIDE * RATIO / LENS[0]; v = h * (.5 + max(SHIFT)) - (np.arange(rows) + .5) / rows * h * (1 + max(SHIFT) - min(SHIFT)); f = np.stack([np.cos(yaws), np.sin(yaws)], -1); s = np.stack([f[:, 1], -f[:, 0]], -1)
        D = np.zeros((len(yaws), rows, cols, 3)); D[..., :2] = f[:, None, None] + s[:, None, None] * u[None, None, :, None]; D[..., 2] = v[None, :, None]; return D, u, v

    def gate(self, p, z, yaws, tall=48):
        """how wide the air is to both sides of a place, at each height, square to the look: what a camera that has stepped back must see through -> heights, [yaw, height]"""
        r = self.r; e = (*p, r.z0 + z); up, down = (float(self.S.hit(e, np.array([[0, 0, k]]))[1][0]) for k in (1.0, -1.0)); h = np.linspace(r.z0 + .01, r.z1 - .01, tall); O = np.c_[np.tile(p, (tall, 1)), h]; s = np.stack([np.sin(yaws), -np.cos(yaws), 0 * yaws], -1); o = np.tile(O, (2 * len(yaws), 1)); d = np.repeat(np.vstack([s, -s]), tall, 0); return h, np.where((h > e[2] - down) & (h < e[2] + up), self.S.hit(o, d)[1].reshape(2, len(yaws), tall).min(0), 0)

    def look(self, p, z, yaws, lenses=LENS, shifts=SHIFT, cols=COLS, rows=ROWS, back=0.0):
        """the marks of all pictures from one place -> [(mark, yaw, lens, shift, notes)]. back: the camera has stepped back through the wall behind it, so many metres; it sees from the place on, and the frame there must lie in free air"""
        r = self.r; o = np.array([*p, r.z0 + z]); D, u, v = self.grid(yaws, cols, rows); F_ = np.c_[np.cos(yaws), np.sin(yaws), 0 * yaws]; E = o - F_ * back; w, s = self.S.hit((E[:, None, None] + D * back).reshape(-1, 3), D.reshape(-1, 3)); s = s + back; e = o; w = w.reshape(D.shape[:3]); s = s.reshape(D.shape[:3]); Z = e[2] + np.where(np.isfinite(s), s, 0) * D[..., 2]; far = np.minimum(s * np.sqrt(1 + u[None, None, :] ** 2), 9)
        kind = self.kinds[w]; on = kind == "thing"; floor = (Z < r.z0 + .04) & np.isfinite(s); ceil = (Z > r.z1 - .05) & ~on; thing = on & ~floor; glass = np.isin(kind, ("glass", "none")); door = (kind == "door") & ~floor; near = (far < .85) & ~ceil; wall = ~(floor | ceil | thing | glass | door)
        rail = (far < 1.9) & (kind == "guard") & (self.kind != "stairs"); side_ = ((far < 1.7) & np.isin(w, [i for i, t in self.id.items() if t.name.startswith(("wardrobe", "tall units", "bookcase", "rack", "shelf"))]) | (far < 1.5) & (kind == "guard")) + 15.0 * rail + .4 * ((far < 1.5) & door)          # the end of a tall cupboard, a stair rail or a door leaf right beside the camera
        I = np.stack([near & ~thing, near & thing, floor, ceil, glass, door, wall, far, side_, *((w == i) for i in self.main)]).astype(np.float32).cumsum(2).cumsum(3); I = np.pad(I, ((0, 0), (0, 0), (1, 0), (1, 0)))          # sums up to each row and column: the share of anything in any part of the grid at once
        f = np.stack([np.cos(yaws), np.sin(yaws)], -1); side = np.stack([f[:, 1], -f[:, 0]], -1); out = []; names = [self.S.what[i][0] for i in self.main]; W = self.W; top = max(W.sum(), .5) if len(W) else 1.0; size = math.sqrt(self.big)
        if back: H_, air = self.gate(p, z, yaws)
        def seen(q): d = q[:, :2] - e[:2]; a = d @ f.T + back; return (d @ side.T) / np.maximum(a, 1e-3), (q[:, 2:] - e[2]) / np.maximum(a, 1e-3), a > .05
        proj = [seen(q) for q in self.P]; win = [seen(np.array([[*q.a, q.z0], [*q.b, q.z0], [*q.a, q.z1], [*q.b, q.z1]])) for q in self.windows]; long = np.array([n.startswith(("counter", "tall units", "wardrobe", "bookcase")) for n in names]); need = np.array([.16 if self.S.what[i][1] == "stair" else .035 if w > 1.5 else .02 for i, w in zip(self.main, W)])[:, None]; blank = np.array([n.startswith(("wardrobe", "tall units")) for n in names]); stub = np.array(["chair" in n or n.startswith(("stool", "bench")) for n in names], bool); sq = np.abs(((yaws - self.turn) + math.pi / 4) % (math.pi / 2) - math.pi / 4)          # how far from square to a wall
        for lens in lenses:
            tan, h = WIDE / 2 / lens, WIDE * RATIO / lens; c = np.nonzero(np.abs(u) <= tan)[0]; c0, c1 = c[0], c[-1] + 1
            for shift in shifts:
                hi, lo = h * (.5 + shift), h * (-.5 + shift); q = np.nonzero((v <= hi) & (v >= lo))[0]; r0, r1 = q[0], q[-1] + 1; A = (I[:, :, r1, c1] - I[:, :, r0, c1] - I[:, :, r1, c0] + I[:, :, r0, c0]) / ((r1 - r0) * (c1 - c0)); near_, before, fl, ce, gl, dr, wa, deep, tall = A[:9]; cm = (c0 + c1) // 2; half = [(I[6, :, r1, b_] - I[6, :, r0, b_] - I[6, :, r1, a_] + I[6, :, r0, a_]) / ((r1 - r0) * (b_ - a_)) for a_, b_ in ((c0, cm), (cm, c1))]; bare = np.maximum(*half); mark = np.zeros(len(yaws))
                G = np.array([(ok & (np.abs(a) < tan * .985) & (b < hi - .01 * h) & (b > lo + .01 * h)).mean(0) for a, b, ok in proj]).reshape(len(proj), len(yaws)); C = A[9:].copy()
                for j, n in enumerate(names):
                    if n.startswith("shower"): C[j] = np.maximum(C[j], .03 * G[j])          # its panes let the look through
                if len(W): G = np.minimum(1, G * np.where(long, 1.25, 1.03)[:, None]); there = C > .0015; mark = (W[:, None] * there * (np.clip((G - .25) / .75, 0, 1) ** 2 if self.big >= 3.5 else G ** 1.5) * np.minimum(1, (C + .3 * need) / need)).sum(0) / top; mark -= (1.1 * C * (1 - G)).sum(0); wa = wa + .6 * (C * blank[:, None]).sum(0)          # seen whole; what the edge cuts takes marks away, the bigger it is the more
                whole = np.array([(ok & (np.abs(a) < tan) & (b < hi)).all(0) for a, b, ok in win]).reshape(len(win), len(yaws)).any(0) if win else np.zeros(len(yaws))
                bath = self.kind == "bath"; way = .7 * (self.kind in ("hall", "stairs")); steps = self.kind == "stairs"; low = .10 if self.big < 6 else .14; M = (4.2 if self.big < 3.5 else 2.6) * min(1, .3 + top / 3) * mark + (.8 + way) * np.minimum(1, deep / max(1.2, .75 * size)) + .45 * np.minimum(1, gl / .05) + .30 * whole - 5.0 * np.maximum(0, near_ - .02) * (.6 if self.big < 6 else 1) - 4.0 * np.maximum(0, before - .015) - 2.2 * np.maximum(0, tall - .04) - 1.3 * np.maximum(0, dr - .06) - (.4 if bath else 3.0 if steps else 1.2) * np.maximum(0, wa - .42) - (3.6 if self.big < 6 else 2.2) * np.maximum(0, low - fl) - 2.0 * np.maximum(0, fl - .34) - (.8 if self.big < 6 else 2.6) * np.maximum(0, .06 - ce) - 1.8 * np.maximum(0, ce - .24)
                M += (.35 if self.big < 6 else .10) * (sq < .018) * np.clip(mark / .4, 0, 1) - (0 if bath else 1.1) * np.maximum(0, bare - .60) - .18 * ((sq >= .018) & (sq < .14)) + .08 * (lens - 20) / 4 - .4 * abs(shift + .08) - 1.4 * max(0, -shift - (.27 if self.big < 5 else .17))
                if len(W): M = M - .35 * np.minimum(2, np.where((C > .0004) & stub[:, None], np.clip(1.4 * (1 - G) - .05, 0, 1), 0).sum(0))          # the back of a chair that sticks up into the picture, or one cut by its lower edge
                if len(W) and not bath: M = M - .20 * np.minimum(2, ((C > .0015) & (G < .30) & (W > 1.2)[:, None] & ~(stub | long)[:, None]).sum(0))          # nor the end of a television or an armchair at the edge
                if way: M = M - 3.0 * (C * (1 - G)).sum(0)          # a print cut by the edge of a small picture
                if bath and len(W):                             # what the room is named after must be in its picture: the tub, or the WC where there is neither tub nor shower
                    for j, n in enumerate(names):
                        if k := .9 if n.startswith("tub") or n.startswith("wc") and W[j] > 1.5 else .35 if n.startswith(("basin", "vanity")) else 0: M = M - k * (1 - np.minimum(1, G[j] * there[j] / .45))
                if not bath and not way: M = M - 2.5 * np.maximum(0, (C * blank[:, None]).sum(0) + dr - .20)          # the end of a wardrobe and a door leaf are no room
                for at, to in self.beds: M = M - .9 * np.clip((f @ to - .35) / .4, 0, 1) * ((at - e[:2]) @ f.T > 0)          # over the pillows from behind nobody takes a picture of a bed
                if back: q = (H_ > e[2] + back * lo - .06) & (H_ < e[2] + back * hi + .06); M = np.where((air[:, q].min(1) > back * tan + .01) & (e[2] + back * lo > r.z0 + .02) & (e[2] + back * hi < r.z1 - .02), M - .10 - .12 * back, -9.0)
                out += [(float(M[k]), float(yaws[k]), lens, shift, dict(back=back, pieces=round(float(mark[k]), 2), deep=round(float(deep[k]), 1), glass=round(float(gl[k]), 3), near=round(float(near_[k]), 3), before=round(float(before[k]), 3), door=round(float(dr[k]), 2), wall=round(float(wa[k]), 2), floor=round(float(fl[k]), 2), ceil=round(float(ce[k]), 2)), G[:, k], C[:, k]) for k in range(len(yaws))]
        return out

    def about(self, G, C):
        """which main pieces are in the picture and how much of each"""
        return {f"{self.S.what[i][0]}": round(float(g), 2) for i, g, c in sorted(zip(self.main, G, C), key=lambda q: -self.worth(self.id[q[0]])) if c > .0015}

    def others(self, p, z, yaw, lens, shift, back=0.0):
        """rooms one looks into through an opening"""
        D, u, v = self.grid(np.array([yaw])); h = WIDE * RATIO / lens; D = D[0][(v <= h * (.5 + shift)) & (v >= h * (shift - .5))][:, np.abs(u) <= WIDE / 2 / lens].reshape(-1, 3); e = np.array([*p, self.r.z0 + z]) - np.array([math.cos(yaw), math.sin(yaw), 0]) * back; w, s = self.S.hit(e + D * back, D); s = s + back; ok = np.isfinite(s) & (s < 40); q = e[:2] + D[ok, :2] * (s[ok, None] - .03); inside = ~np.isin(self.kinds[w[ok]], ("glass",))
        import shapely
        return [k for k, r in self.F.rooms.items() if k != self.r.key and abs(r.z0 - self.r.z0) < 1.0 and (shapely.contains_xy(r.area, *q.T) & inside).sum() > .02 * len(D)]

    def best(self, keep=6):
        """the best pictures of the room, from different places"""
        z = 1.30 if self.big < 3.5 else 1.40 if self.big < 5 else 1.52; up = z; yaws = self.turn + np.arange(0, 360, 6 if self.big < 6 else 7.5) * math.pi / 180; L = []; P = self.places()
        if len(P) > 70: g = np.random.default_rng(1); P = [P[i] for i in np.sort(g.permutation(len(P))[:70])]
        for p, z in P:
            z = min(z - .02, up) if z < 1.5 else up
            K = BACK if self.big < 11 or self.kind == "stairs" else BACK[:1]
            for k in K[1:] if self.stand.contains(Point(p)) else K: L += [(m[0], p, z, *m[1:]) for m in sorted(self.look(p, z, yaws, (20, 24), self.shifts, back=k), key=lambda q: -q[0])[:3]]
        L.sort(key=lambda q: -q[0]); top = []
        for q in L:
            if every(np.linalg.norm(q[1] - t[1]) > .5 or abs((q[3] - t[3] + math.pi) % (2 * math.pi) - math.pi) > .5 for t in top): top.append(q)
            if len(top) == keep: break
        return sorted((self.closer(q) for q in top), key=lambda q: -q[0])

    def closer(self, q):
        """small steps to all sides as long as the picture gets better"""
        ok = prep(self.r.area.buffer(-.13 if self.big < 6 else -.2, join_style=2)); at_door = not ok.contains(Point(q[1]))
        for step, turn in ((.12, 5.0), (.06, 2.5), (.04, 1.5)):
            for _ in range(4):
                T = []
                for dx, dy in ((0, 0), (step, 0), (-step, 0), (0, step), (0, -step)):
                    p = q[1] + np.array([dx, dy])
                    if (dx or dy) and (at_door or not ok.contains(Point(p)) or (self.high_ if q[6]["back"] else self.stand).contains(Point(p)) or not self.free(p, q[2], .15 if q[2] >= 1.2 else .08)): continue
                    k = q[6]["back"]
                    if k and not (dx or dy): T += [(m[0], p, q[2], *m[1:]) for j in (k - step, k + step) if j > .1 for m in self.look(p, q[2], np.array([q[3]]), (q[4],), (q[5],), 56, 42, j)]
                    for z in ((q[2],) if dx or dy else (1.22, 1.30, 1.40) if self.big < 3.5 else (1.30, 1.40, 1.50) if self.big < 5 else (1.46, 1.52, 1.60)):
                        if q[2] < 1.2: z = q[2]          # under a low roof
                        T += [(m[0], p, z, *m[1:]) for m in self.look(p, z, np.array([q[3] + t * math.pi / 180 for t in (0, turn, -turn)]), LENS, tuple(j for j in self.shifts if abs(j - q[5]) < .08), 56, 42, k)]
                b = max(T, key=lambda m: m[0])
                if b[0] <= q[0] + .004 and _: break
                q = b
        near = round((q[3] - self.turn) / (math.pi / 2)) * math.pi / 2 + self.turn          # almost square to a wall: square
        if abs(q[3] - near) < .03: q = max(((m[0], q[1], q[2], *m[1:]) for m in self.look(q[1], q[2], np.array([near]), (q[4],), (q[5],), 56, 42, q[6]["back"])), key=lambda m: m[0])
        return q


def sun_in(S, F, r, yaw, lens):
    """the hour of the longest day at which the sun comes in from the side, not into the lens and not past a balcony or a wall of the house itself"""
    from . import light
    W = [q for q in F.gap[r.key] if q.glass]; best = (-1.0, 11.0); f = np.array([math.cos(yaw), math.sin(yaw)]); half = math.atan(WIDE / 2 / lens)
    for h in np.arange(6.5, 18.6, .5):
        az, el = light.sun_at(S.LAT, 172, h); a = math.radians(az - S.NORTH); o = F.f.into([(0, 0), (math.sin(a), math.cos(a))]); d = (o[1] - o[0]) / np.linalg.norm(o[1] - o[0]); e = math.radians(el); s = np.array([*(d * math.cos(e)), math.sin(e)]); m = 0.0
        if el < 9: continue
        for q in W:
            c = -float(s[:2] @ q.n)
            if c < .12: continue
            P = [(*(q.a + (q.b - q.a) * t - q.n * (q.deep + .15)), z) for t in (.25, .5, .75) for z in np.linspace(q.z0 + .2, q.z1 - .1, 3)]; free = np.mean([F.ray(p, s, 30) is None for p in P]); m += q.w * (q.z1 - q.z0) * free * min(1, c / .45) * (1.0 if c < .82 else .8)
        m *= 1 - .55 * (float(d @ f) > math.cos(half * .8)) * (el < 28); m += .02 * (9 < h < 16)
        if m > best[0] + 1e-6: best = m, float(h)
    return best[1]


field = lambda u, k: u[k] if isinstance(u, dict) else getattr(u, k)


def rooms(S, site, items, uniq, made=None, tell=print, sheet=None, feet=None):
    """one camera per different room -> {name: view}, keys as in projects/real07/views.py. uniq: records with name and key (dress.whole.unique); made: what `furnished` gave, if it is there already; feet: a dict that gets what stands in each room, for the plans; sheet: a list that gets a quick picture of each"""
    F, things = made or furnished(S, site, items, [field(u, "key") for u in uniq]); R = F.rooms; out = {}; f = site["frames"][S.MAIN]
    for u in uniq:
        t = time.time(); r = R[field(u, "key")]; q = Room(F, r, site["kinds"][r.key], things)
        if feet is not None: feet[r.key] = [(t.name, t.foot.simplify(.02).wkt) for t in q.t if not t.name.startswith(SKIP + ("rug", "pendant", "wall lamp", "picture", "mirror", "curtains", "blind", "towel", "tablelamp")) and t.z0 < r.z0 + .6 and t.z1 > r.z0 + .2 and t.foot.area > .04]
        if q.open(): tell(f"  ! {field(u, 'name')} ({r.key}) has no ceiling: outside, no picture"); continue
        L = q.best()
        if not L: tell(f"  ! {field(u, 'name')}: no place for a camera"); continue
        m, p, z, yaw, lens, shift, note, G, C = L[0]; d = np.array([math.cos(yaw), math.sin(yaw)]); e = f.out([p - d * note["back"], p - d * note["back"] + d]); out[field(u, "name")] = room_view(S, F, q, L[0], tuple(e[0]), tuple(e[1]), r.z0 + z + f.dz); sheet is None or sheet.append((field(u, "name"), glance(q.S, out[field(u, "name")], f, f.dz)))
        tell(f"  {field(u, 'name'):22s} {m:5.2f}  at ({p[0]:.2f}, {p[1]:.2f}) {math.degrees(yaw) % 360:5.0f} deg, {lens} mm, {shift:+.2f}, {note} {q.about(G, C)}  {time.time() - t:.0f} s")
    return out


def room_view(S, F, q, b, e, to, z):
    m, p, up, yaw, lens, shift, note, *_ = b; back = round(note["back"], 3); r = q.r; light = sum(g.w * (g.z1 - g.z0) for g in q.windows); d = to[0] - e[0], to[1] - e[1]; more = q.others(p, up, yaw, lens, shift, back)
    v = dict(eye=(round(float(e[0]), 3), round(float(e[1]), 3), round(float(z), 3)), to=(round(float(e[0] + 3 * d[0]), 3), round(float(e[1] + 3 * d[1]), 3), round(float(z), 3)), lens=lens, shift=shift, hour=sun_in(S, F, r, yaw, lens) if light else 12.0, ev=4.4 if light > 1 else 6.0, white=4900 if light > 1 else 4500, lamps=True, room=",".join([r.key, *more]), looks=compass(d, S.NORTH), mark=round(float(m), 2))
    if light > .06 * q.big: v["dim"] = 1.3 if q.kind == "shop" else .45          # daylight leads, the lamps only warm it; a shop is deep, its lamps burn by day
    elif light > .02 * q.big: v["dim"] = .8
    if light < .06 * q.big: v["more"] = 2
    if back: v["clip"] = back          # a small room: the camera stands behind the wall and sees only what lies beyond this distance
    return v


def glance(scene, view, frame, dz=0.0, px=480):
    """a quick picture of what a camera sees, without Blender: light grey building, blue panes, brown doors, coloured furniture"""
    from PIL import Image
    n, m = px, round(px * view.get("ratio", RATIO)); e, to = (np.asarray(view[k], float) for k in ("eye", "to")); (p, q) = frame.into([e[:2], to[:2]]); E = np.array([*p, e[2] - dz]); d = np.array([*(q - p), 0.0 if view.get("level", True) else to[2] - e[2]]); d /= np.linalg.norm(d); s = np.cross(d, (0, 0, 1)); s /= np.linalg.norm(s); up = np.cross(s, d); t = WIDE / 2 / view.get("lens", 24)
    u = np.linspace(-t, t, n); v = np.linspace(t * m / n, -t * m / n, m) + view.get("shift", 0) * 2 * t * m / n; D = (d + s * u[None, :, None] + up * v[:, None, None]).reshape(-1, 3); E = E + D * view.get("clip", 0); w, z = scene.hit(E, D); f, _ = scene.rays.hit(E, D); N = scene.rays.normals[f]; shade = .45 + .55 * np.abs(N @ np.array([.45, .35, .82])); names = [k for _, k in scene.what] + ["none"]; g = np.random.default_rng(4); pal = np.array([dict(glass=(150, 190, 225), none=(205, 222, 240), door=(170, 130, 90), ground=(120, 150, 90), frame=(150, 120, 90)).get(k, tuple(g.integers(90, 235, 3)) if k == "thing" else (232, 230, 226)) for k in names]); return Image.fromarray(np.clip(pal[w] * shade[:, None], 0, 255).astype(np.uint8).reshape(m, n, 3))


# ------------------------------------------------------------------ outside
class Site:
    """the whole place as an outside camera sees it: the building of the picture, everything else of the clay, and what the garden adds (cars, drawn trees, houses beside)"""
    def __init__(self, S, site, garden):
        self.S, self.g = S, garden; w = site["world"]; body = {g: unary_union([site["frames"][g].geom(h) for h in site["hull"][g].values()]) for g in site["frames"]}; box_ = lambda p: (lambda b: box(b[0] - .01, b[1] - .01, b[3] + .01, b[4] + .01))(p.solid.bounding_box())
        house = {i for i, p in enumerate(w.parts) if p.group in body and p.kind not in ("water", "ground", "paving", "plant", "garden") and (b := box_(p)).intersection(body[p.group].buffer(1.6)).area > .5 * b.area}          # the pool, the pavilion and the garden walls of a villa are not the house
        B = {g: MultiPoint(np.vstack([mesh(p.solid)[0][:, :2] for i, p in enumerate(w.parts) if i in house and p.group == g])).convex_hull for g in site["frames"]}; e = np.asarray(unary_union(list(B.values())).minimum_rotated_rectangle.exterior.coords); long = max(np.hypot(*(e[1] - e[0])), np.hypot(*(e[2] - e[1]))); high = np.ptp([v for p in w.parts if p.group == S.MAIN for v in p.solid.bounding_box()[2::3]])
        near = {S.MAIN}                                         # houses far from one another, or in a long low row, make no picture together: then the one that is shown, with those that touch it
        if long < 46 and long < 2.5 * high: near = set(B)
        else:
            while (more := {g for g in B if g not in near and any(B[g].distance(B[k]) < 3 for k in near)}): near |= more
        self.own = near; self.hull = unary_union([B[g] for g in near]).convex_hull; self.c = np.asarray(self.hull.centroid.coords[0]); q = np.asarray(self.hull.minimum_rotated_rectangle.exterior.coords); d = max((q[1] - q[0], q[2] - q[1]), key=lambda v: np.hypot(*v)); self.turn = math.atan2(d[1], d[0]); N = self.scene = Scene(); G = Scene(); T = []
        for i, p in enumerate(w.parts):
            if p.kind == "plant": continue
            k = "own" if i in house and p.group in near else p.kind; V, F = mesh(p.solid); N.add(p.name, k, V, F)
            if i not in house and p.kind in ("ground", "paving", "stair", "water", "wall", "slab"): G.add(p.name, p.kind, V, F)
            if k == "own": T.append((V[F], p.kind))
        lump = lambda x, y, r, z0, z1: self._prism(Point(x, y).buffer(r, quad_segs=3), z0, z1); self.ground = G.ready(); self.levels = garden.get("levels") or getattr(S, "level", None); self.limit = getattr(getattr(S, "G", None), "LIMIT", None)
        for q in garden.get("trees", []): z = self.level(*q[:2]); N.add("tree", "plant", *lump(*q[:2], q[2], z + 1.4, z + 1.4 + 2.2 * q[2]))
        for q in garden.get("palms", []): z = self.level(*q[:2]); N.add("palm", "plant", *lump(*q[:2], 1.5, z + 3.2, z + 4.8)); N.add("palm", "plant", *lump(*q[:2], .2, z, z + 3.2))
        for q in garden.get("shrubs", []): z = self.level(*q[:2]); N.add("shrub", "plant", *lump(*q[:2], q[2], z, z + 1.2))
        for q in garden.get("cars", []): z = self.level(*q[:2]); a = math.radians(q[2]); u, v = np.array([math.cos(a), math.sin(a)]) * 2.4, np.array([-math.sin(a), math.cos(a)]) * .95; o = np.array(q[:2]); N.add("car", "car", *self._prism(Polygon([o + v - u, o + v + u, o - v + u, o - v - u]), z, z + 1.45))
        for q in garden.get("houses", []): N.add("house", "house", *self._prism(box(q[0] - q[2] / 2, q[1] - q[3] / 2, q[0] + q[2] / 2, q[1] + q[3] / 2), -9, self.level(*q[:2]) + 3 * q[4]))
        N.ready(); self.kinds = np.array([k for _, k in N.what] + ["none"]); X = np.vstack([t for t, _ in T]); K = np.concatenate([[k] * len(t) for t, k in T]); from scipy.spatial import ConvexHull
        P = X.reshape(-1, 3); self.shape = P[ConvexHull(P).vertices]; n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); a = np.linalg.norm(n, axis=1); up = (np.abs(n[:, 2]) < .5 * a) & (a > 1e-9); X, n, a, K = X[up], n[up] / a[up][:, None], a[up], K[up]; g = np.random.default_rng(2); i = g.choice(len(X), 5000, p=a / a.sum()); r = g.random((5000, 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]; P = X[i, 0] + r[:, :1] * (X[i, 1] - X[i, 0]) + r[:, 1:] * (X[i, 2] - X[i, 0]); n = n[i]
        low = np.array([self.level(*p) for p in P[:, :2] + n[:, :2] * .4]); P, n, K = (q[P[:, 2] > low + .05] for q in (P, n, K[i])); w_, s = self.scene.hit(P + n * .02, n); f = (s > 9) | (w_ < 0); self.P, self.N, self.K = P[f], n[f], K[f]          # points on the outer walls: over the ground, with air before them
        self.zero = np.median([self.level(*q) for q in np.asarray(self.hull.buffer(1.5).exterior.coords)]); self.top = self.shape[:, 2].max(); self.side = (np.round((np.arctan2(self.N[:, 1], self.N[:, 0]) - self.turn) / (math.pi / 2)).astype(int)) % 4
        street = garden.get("streets") if garden.get("streets") is not None else garden.get("road"); self.street = street if street is not None else unary_union([Polygon()]); worth = []
        for k in range(4):                                      # the front: the side with the most glass and doors, more so at a street
            a = self.turn + k * math.pi / 2; m = self.side == k; d = np.array([math.cos(a), math.sin(a)]); o = np.asarray(LineString([self.c, self.c + d * 200]).intersection(self.hull.exterior).centroid.coords[0]); far = LineString([o, o + d * 18]).intersects(self.street); worth.append((.2 + np.isin(self.K[m], ("glass", "door", "guard", "frame")).sum() / max(1, len(self.K) / 4)) * (2.0 if far else 1.0) * m.sum() ** .5)
        self.front = int(np.argmax(worth)); self.worth = np.array(worth) / max(worth)

    @staticmethod
    def _prism(g, z0, z1):
        from clay.solid import prism
        return mesh(prism(g, z0, z1))

    def level(self, x, y):
        """height of the ground"""
        if self.levels: return float(self.levels(float(x), float(y)))
        w, s = self.ground.hit((x, y, 90.0), np.array([[0, 0, -1.0]])); return 90 - float(s[0]) if w[0] >= 0 else float(self.g.get("z", 0.0))

    def stands(self, p):
        """can someone stand here: open ground, no wall within a metre, nothing over the head"""
        z = self.level(*p)
        w, s = self.ground.hit((*p, 90.0), np.array([[0, 0, -1.0]]))
        if w[0] >= 0 and (self.ground.what[w[0]][1] in ("water", "wall") or abs(90 - s[0] - z) > .4): return None
        if max(abs(self.level(p[0] + a, p[1] + b) - z) for a, b in ((.5, 0), (-.5, 0), (0, .5), (0, -.5))) > .45: return None
        a = np.linspace(0, 2 * math.pi, 16, endpoint=False); o = (*p, z + 1.65); w, s = self.scene.hit(o, np.c_[np.cos(a), np.sin(a), 0 * a]); u, _ = self.scene.hit(o, np.array([[0, 0, 1.0]])); return None if s.min() < 1.0 or u[0] >= 0 else z

    def frame(self, e, lens=None, shift=None, aim=None):
        """turn, lens and shift with which the whole building stands well in the picture from e, or None"""
        d = self.shape[:, :2] - e[:2]; a = np.arctan2(d[:, 1], d[:, 0]); m = math.atan2(*(self.c - e[:2])[::-1]); a = (a - m + math.pi) % (2 * math.pi) - math.pi; yaw = m + (a.min() + a.max()) / 2 if aim is None else aim
        for _ in range(4 if aim is None else 1):
            f = np.array([math.cos(yaw), math.sin(yaw)]); s = np.array([f[1], -f[0]]); far = d @ f
            if far.min() < 2: return None
            u, v = d @ s / far, (self.shape[:, 2] - e[2]) / far
            if aim is None: yaw -= math.atan((u.max() + u.min()) / 2) * .9          # the middle of the building in the middle of the picture
        if lens is None:
            lens = next((k for k in (28, 26, 24, 23, 22, 21, 20) if max(u.max(), -u.min()) < .86 * WIDE / 2 / k and v.max() < .92 * WIDE * RATIO / k * (.5 + .33)), None)
            if lens is None: return None
        h = WIDE * RATIO / lens; shift = float(np.clip(v.max() / (.90 * h) - .5, 0, .33)) if shift is None else shift; return yaw, lens, round(shift, 3), (u.max() - u.min()) / (WIDE / lens), (v.max() - (self.zero - e[2]) / np.hypot(*d.T).min()) / h, f, s

    def shows(self, side):
        """how much the sides one sees are worth: a front and a side with windows more than a front and a blank wall"""
        return float((self.worth * np.minimum(1, side / .25)).sum())

    def rate(self, e, fit):
        """the marks of one picture from outside"""
        yaw, lens, shift, wide, tall, f, s = fit; h = WIDE * RATIO / lens; t = WIDE / 2 / lens; u = np.linspace(-t, t, 48); v = np.linspace(h * (.5 + shift), h * (-.5 + shift), 27); D = np.zeros((27, 48, 3)); D[..., :2] = f + s * u[None, :, None]; D[..., 2] = v[:, None]; w, z = self.scene.hit(e, D.reshape(-1, 3)); k = self.kinds[w]; near = float(((z < 6) & ~np.isin(k, ("ground", "paving", "none", "own"))).mean()); cars = float((k == "car").mean() + 4 * (k.reshape(27, 48)[:, [0, 47]] == "car").mean()); own = z[k == "own"]; front_ = float(((z < (np.percentile(own, 5) if len(own) else 9)) & ~np.isin(k, ("ground", "paving", "none", "own", "car", "stair", "guard"))).mean())          # another house or a tree before this one
        d = self.P - e; far = np.linalg.norm(d, axis=1); face = -(self.N * d).sum(1) / far; m = face > .05; q, z = self.scene.hit(e, d[m]); ok = z > .985; seen = np.nonzero(m)[0][ok]; area = face / far ** 2; vis = area[seen].sum() / max(area[m].sum(), 1e-9); side = np.array([area[seen][self.side[seen] == k].sum() for k in range(4)]); side = side / max(side.sum(), 1e-9); two = np.sort(side)[::-1]; front = side[self.front]
        P = Point(e[:2]); stand = (.18 if self.street.boundary.distance(P) < 2.6 else .08) if not self.street.is_empty and self.street.distance(P) < 2.6 else .05 if self.g["plot"].contains(P) else -.05
        M = 1.6 * vis + .6 * min(1, two[1] / .25) - 1.3 * abs(1 - max(wide / .72, tall / .76)) - 2.0 * max(0, shift - .29) - 4 * near - 2 * cars - 1.5 * front_ + stand + .4 * self.shows(side) - .03 * (24 - min(lens, 24)); return M, dict(seen=round(float(vis), 2), two=round(float(two[1]), 2), front=round(float(front), 2), wide=round(float(wide), 2), tall=round(float(tall), 2), near=round(near, 3), side=int(np.argmax(side))), seen, side

    def sun(self, e, f, seen, side, day=172):
        """the hour at which the sun lies on the sides one sees, most on the better one, from beside or behind the camera -> (mark, hour)"""
        from . import light
        i = seen[::max(1, len(seen) // 260)]; k = np.argsort(-(side * (.5 + self.worth)))[:2]; best = (-9.0, 12.0)
        for h in np.arange(7.0, 18.6, .5):
            az, el = light.sun_at(self.S.LAT, day, h); a = math.radians(az - self.S.NORTH); b = math.radians(el); s = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)])
            if el < 13: continue
            q, z = self.scene.hit(self.P[i] + self.N[i] * .03, np.broadcast_to(s, (len(i), 3))); lit = np.maximum(0, self.N[i] @ s) * (q < 0); l = [lit[self.side[i] == j].mean() if (self.side[i] == j).any() else 0 for j in k]
            m = min(1, l[0] / .42) + .45 * min(1, l[1] / .22) * min(1, side[k[1]] / .2) - .8 * max(0, float(f @ s[:2]) / math.cos(b) - .25) - .60 * max(0, (35 - el) / 14) - .15 * (abs(l[0] - l[1]) < .06)          # a low sun draws the shadows of the neighbours into the picture; both sides equally bright: the corner disappears
            if m > best[0]: best = m, float(h)
        return best


def outside(S, site, garden=None, hand=None, tell=print, sheet=None):
    """five cameras round the house -> {name: view}: four at eye level that go round it, the best of the street front first, and one from above. hand: views of the project (without room) that compete with the found ones"""
    import bpy
    if garden is None: bpy.ops.wm.read_factory_settings(use_empty=True); garden = S.garden()
    H = Site(S, site, garden); L = []
    for a in np.arange(0, 2 * math.pi, math.pi / 36):
        d = np.array([math.cos(a), math.sin(a)]); r0 = LineString([H.c, H.c + d * 300]).intersection(H.hull).length
        for r in np.arange(8, 66, 2.0):
            p = H.c + d * (r0 + r); z = H.stands(p) if (fit := H.frame(np.array([*p, H.zero + 1.65]))) else None
            if z is None or fit[3] < .34: continue
            e = np.array([*p, z + 1.65]); fit = H.frame(e)
            if fit: L.append([*H.rate(e, fit), e, fit, None])
    for n, v in (hand or {}).items():
        if v.get("room") or v["hour"] > 19 or v["hour"] < 6 or not v.get("level", True): continue
        e = np.array(v["eye"], float); fit = H.frame(e, v["lens"], v["shift"], math.atan2(v["to"][1] - e[1], v["to"][0] - e[0]))
        if fit: q = [*H.rate(e, fit), e, fit, n]; tell(f"  by hand {n}: {q[0]:.2f} {q[1]}"); q[0] += .25; L.append(q)
    if not L: raise SystemExit("no place outside from which the whole building is seen")
    quarter = lambda e: int(((math.atan2(*(e[:2] - H.c)[::-1]) - H.turn) % (2 * math.pi)) // (math.pi / 2)); C = {}
    for q in sorted(L, key=lambda q: -q[0]): C.setdefault(quarter(q[4]), []).append(q)
    for k in C:                                                # the best places of each corner, now with their sun
        for q in C[k][:14]: m, h = H.sun(q[4], q[5][5], q[2], q[3]); q[0] += .5 * m; q += [m, h]
        C[k] = sorted((q for q in C[k] if len(q) > 7), key=lambda q: -q[0])
    top = max(q[0][0] for q in C.values()); take = [q[0] for q in C.values() if q[0][0] > top - 1.7 and q[0][1]["seen"] > .5]; rest = sorted((q for v in C.values() for q in v if every(q is not t for t in take)), key=lambda q: -q[0]); turn = lambda q: math.atan2(*(q[4][:2] - H.c)[::-1])
    for gap in (60, 45, 30, 15):                               # a corner nobody can stand before: another place as far as possible from the others
        for q in rest:
            if len(take) < 4 and every(abs((turn(q) - turn(t) + math.pi) % (2 * math.pi) - math.pi) > math.radians(gap) for t in take): take.append(q)
    first = max(take, key=lambda q: q[0] + .4 * q[1]["front"] + .8 * H.shows(q[3])); take = sorted(take, key=lambda q: (turn(first) - turn(q)) % (2 * math.pi)); out = {}
    for k, q in enumerate(take):
        e, fit = q[4], q[5]; to = e[:2] + fit[5] * 30; h = hand[q[6]]["hour"] if q[6] else q[8]; n = f"{k + 1}_{compass(e[:2] - H.c, S.NORTH)}"; out[n] = dict(eye=tuple(round(float(v), 2) for v in e), to=(round(float(to[0]), 2), round(float(to[1]), 2), round(float(e[2]), 2)), lens=fit[1], shift=fit[2], hour=h, ev=.35, bright=-.25, lamps=True, looks=compass(fit[5], S.NORTH), **({"day": hand[q[6]]["day"]} if q[6] and "day" in hand[q[6]] else {}), mark=round(float(q[0]), 2)); tell(f"  {n:16s} {q[0]:5.2f} ({', '.join(f'{v:.1f}' for v in e)}) {fit[1]} mm, shift {fit[2]:.2f}, {h} h, {q[1]}{' by hand: ' + q[6] if q[6] else ''}")
    out.update(above(S, H, len(take) + 1, tell))
    if sheet is not None: from clay.solid import Frame; sheet += [(n, glance(H.scene, v, Frame())) for n, v in out.items()]
    return out


def above(S, H, k=5, tell=print, down=38.0, lens=28):
    """from the air: the whole plot with its streets and the roof, over the front, the sun on it"""
    ring = [c[:2] for c in H.g["plot"].exterior.coords]; far = H.g["plot"].hausdorff_distance(H.hull); P = [np.array([*c, H.level(*c)]) for c in ring] if far < 45 else [np.array([*c, H.zero]) for c in H.hull.buffer(16).exterior.coords]; P = np.vstack([np.array(P), H.shape]); mid = np.array([*((P[:, :2].min(0) + P[:, :2].max(0)) / 2 * .5 + H.c * .5), H.zero + .30 * (H.top - H.zero)]); best = None
    for a in np.arange(0, 2 * math.pi, math.pi / 18):
        b = math.radians(down); f = -np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]); s = np.cross(f, (0, 0, 1)); s /= np.linalg.norm(s); up = np.cross(s, f); t = WIDE / 2 / lens
        for r in np.arange(20, 220, 2.0):
            d = P - (mid - f * r); z = d @ f
            if z.min() > 3 and np.abs(d @ s / z).max() < .88 * t and np.abs(d @ up / z).max() < .86 * t * RATIO: break
        e = mid - f * r; d = H.P - e; far = np.linalg.norm(d, axis=1); face = -(H.N * d).sum(1) / far; m = face > .05; q, z = H.scene.hit(e, d[m]); seen = np.nonzero(m)[0][z > .985]
        if not len(seen): continue
        area = face / far ** 2; side = np.array([area[seen][H.side[seen] == j].sum() for j in range(4)]); side /= side.sum(); vis = area[seen].sum() / area[m].sum(); g = f[:2] / np.linalg.norm(f[:2]); l, h = H.sun(e, g, seen, side); M = vis + .6 * H.shows(side) + .4 * min(1, np.sort(side)[-2] / .25) + .5 * l - .004 * r
        if best is None or M > best[0]: best = M, e, mid, h, r, g
    M, e, mid, h, r, g = best; n = f"{k}_above_{compass(e[:2] - H.c, S.NORTH)}"; tell(f"  {n:16s} {M:5.2f} ({', '.join(f'{v:.1f}' for v in e)}) {lens} mm, {down:.0f} deg down, {r:.0f} m away, {h} h")
    return {n: dict(eye=tuple(round(float(v), 2) for v in e), to=tuple(round(float(v), 2) for v in mid), level=False, lens=lens, shift=0, hour=h, ev=.35, bright=-.25, lamps=True, looks=compass(g, S.NORTH), mark=round(float(M), 2))}


def contact(L, path, cols=4):
    """the quick pictures of all cameras on one sheet, to look at before anything is rendered"""
    from PIL import Image, ImageDraw
    from clay.look import font
    w, h = L[0][1].size; im = Image.new("RGB", (cols * (w + 6), -(-len(L) // cols) * (h + 26)), "white"); d = ImageDraw.Draw(im)
    for i, (n, q) in enumerate(L): x, y = i % cols * (w + 6), i // cols * (h + 26); im.paste(q, (x, y)); d.text((x + 4, y + h + 4), n, fill=(40, 40, 40), font=font(14))
    im.save(path, quality=88); print("  all cameras, quick pictures:", path)


# ------------------------------------------------------------------ all of them, once
def file(p): return importlib.import_module(f"projects.{p}.model").OUT + "/cams.json"


def room_free(need=5.0):
    while int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6 < need: time.sleep(5)


class Views(dict):
    """the views of a project; a garden that asks for a view of its own (views.py) by name still finds it"""
    def __init__(self, d, hand): super().__init__(d); self.hand = hand
    def __missing__(self, k): return self.hand[k]


def layout(f):
    """the mark of the furniture plan (whole.pkl beside cams.json): are the cameras made for what stands there now"""
    import hashlib, pickle
    g = os.path.dirname(f) + "/whole.pkl"; return hashlib.md5(repr(sorted((i.kind, i.room, round(i.x, 2), round(i.y, 2), round(i.w, 2), round(i.d, 2), round(i.face)) for i in pickle.load(open(g, "rb"))[1])).encode()).hexdigest() if os.path.exists(g) else ""


def all(p, again=False, tell=print):
    """{name: view} of a whole project in the order of its pictures: five outside, every different floor from above (floor_<name>, made by dress/floors.py), every different room. Found once and kept in <work>/cams.json (quick pictures of them: cams_outside.jpg, cams_rooms.jpg), so every style has the same cameras;
    an entry of the same name in projects/<p>/views.py wins. again: True, or only "outside" or "rooms", or a list of rooms by name"""
    hand = importlib.import_module(f"projects.{p}.views").VIEWS; hand = hand.hand if isinstance(hand, Views) else hand; f = file(p); old = json.load(open(f)) if os.path.exists(f) else None; V = old["views"] if old else {}; S = None
    if again or not old:
        from . import floors, whole
        room_free(); S = importlib.import_module(f"projects.{p}.scene"); site = S.site(); U = whole.unique(site, S); part = again if old and again in ("outside", "rooms") else "rooms" if old and isinstance(again, (list, tuple)) else None; U = [u for u in U if field(u, "name") in again] if isinstance(again, (list, tuple)) else U; quick = []; land = old["land"] if old else {}; feet = old.get("feet", {}) if old and part else {}; O = {n: v for n, v in V.items() if not v.get("room") and "eye" in v}; R = {n: v for n, v in V.items() if v.get("room")}
        if part != "rooms":
            import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); g = S.garden(); O = outside(S, site, g, hand, tell, quick); contact(quick, f[:-5] + "_outside.jpg", 3); wkt = lambda k: g[k].wkt if g.get(k) is not None and hasattr(g[k], "wkt") else ""; land = dict(plot=wkt("plot"), streets=wkt("streets") or wkt("road"), houses=[list(map(float, q)) for q in g.get("houses", [])])
        if part != "outside": quick = []; Q = rooms(S, site, whole.items(S, site), U, tell=tell, sheet=quick, feet=feet); contact(quick, f[:-5] + ("_some" if isinstance(again, (list, tuple)) else "_rooms") + ".jpg"); R = {n: Q.get(n, R.get(n)) for n in [field(u, "name") for u in whole.unique(site, S)] if n in Q or n in R} if isinstance(again, (list, tuple)) else Q
        V = {**O, **{q.view: dict(floor=q.name, same=list(q.same), looks="down") for q in floors.unique(site, S)}, **R}; tmp = f"{f}.{os.getpid()}"; json.dump(dict(views=V, land=land, feet=feet, layout=layout(f) if part != "outside" else old.get("layout", "")), open(tmp, "w"), indent=1); os.replace(tmp, f)
    elif old.get("layout", "") != layout(f): tell("  ! the furniture was laid out anew after the cameras were found: python3 -m dress.cams", p, "rooms")
    for n, v in V.items():
        if n in hand: v = dict(v, **hand[n]); v["looks"] = compass(np.subtract(v["to"][:2], v["eye"][:2]), importlib.import_module(f"projects.{p}.scene").NORTH)
        V[n] = dict(v, eye=tuple(v["eye"]), to=tuple(v["to"])) if "eye" in v else v
    return V


def knows(p, names):
    """are these views of ours (cams, or names in cams.json) and not those a project wrote by hand"""
    hand = importlib.import_module(f"projects.{p}.views").VIEWS; f = file(p); have = json.load(open(f))["views"] if os.path.exists(f) else {}
    return names == ["cams"] or set(names) <= set(have) or not set(names) <= set(hand)


def keep_free(F, V):
    """no plant and no lamp of any style stands where a camera stands"""
    for v in V.values():
        if v.get("room") and (r := F.rooms.get(v["room"].split(",")[0])):
            if v.get("clip"): g = frame_at(F, v); [F.hold(r, *map(float, g.interpolate(t, True).coords[0]), .2) for t in np.linspace(0, 1, max(2, int(g.length / .2)))]
            else: F.hold(r, *map(float, F.f.into([v["eye"][:2]])[0]), .35)


def frame_at(F, v):
    """a camera that has stepped back: the line on the floor from which on it sees"""
    e, to = F.f.into([v["eye"][:2], v["to"][:2]]); d = (to - e) / np.linalg.norm(to - e); s = np.array([d[1], -d[0]]) * WIDE / 2 / v.get("lens", 24) * v["clip"]; m = e + d * v["clip"]; return LineString([m - s, m + s])


def before(F, V, names, say=print):
    """other styles have other models: does one of them stand right before a lens"""
    from . import check
    L = [(g.name, *s) for g in F.made if not g.name.startswith(SKIP + ("pendant", "picture", "mirror", "shower")) and (s := check.standing(g, F.f))]; n_ = 0
    for n in names:
        v = V[n]
        if not v.get("room"): continue
        e, to = F.f.into([v["eye"][:2], v["to"][:2]]); z = v["eye"][2] - F.f.dz; a = math.atan2(*(to - e)[::-1]); h = math.atan(WIDE / 2 / v.get("lens", 24)); near = Polygon([e] + [e + .75 * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(a - h, a + h, 9)])
        if v.get("clip"):                                       # nothing may be cut by the frame it looks through
            g = frame_at(F, v); h = v["clip"] * WIDE * RATIO / v.get("lens", 24); lo, hi = z + h * (v.get("shift", 0) - .5), z + h * (v.get("shift", 0) + .5)
            for name, foot, z0, z1 in L:
                if z0 < hi - .01 and z1 > lo + .01 and foot.intersection(g).length > .02: n_ += 1; say(f"  ! camera {n}: {name} is cut by the frame")
            continue
        for name, foot, z0, z1 in L:
            part = foot.intersection(near).area
            if z0 - .1 < z < z1 + .1 and (foot.distance(Point(e)) < .12 or part > .05): n_ += 1; say(f"  ! camera {n}: {name} {foot.distance(Point(e)) * 100:.0f} cm before the lens")
    say(f"cameras: {n_} with something right before the lens"); return n_


def cameras(p):
    """what dress/render.py asks for: every view that has a camera; the gardens find the eyes of these views too"""
    m = importlib.import_module(f"projects.{p}.views"); hand = m.VIEWS.hand if isinstance(m.VIEWS, Views) else m.VIEWS; m.VIEWS = Views({n: v for n, v in all(p).items() if "eye" in v}, hand); return m.VIEWS


# ------------------------------------------------------------------ where a picture was taken from
RED, DARK, SOFT = (206, 38, 38), (58, 58, 60), (120, 120, 124); K = 2          # drawn at twice the size


class Sheet:
    """a small clean plan: title and a line under it, the drawing, scale and north arrow at the foot"""
    def __init__(self, bounds, turn, north, title, line, px=900):
        from clay.look import Canvas
        from clay.solid import Frame
        self.f = Frame(angle=turn); self.north = north; self.title, self.line_ = title, line; x0, y0, x1, y1 = bounds; w, h = x1 - x0, y1 - y0; m = .03 * max(w, h) + .3; x0, x1 = x0 - m, x1 + m; y0, y1 = y0 - m, y1 + m; w, h = x1 - x0, y1 - y0
        if h < .5 * w: y0 -= (.5 * w - h) / 2; h = .5 * w; y1 = y0 + h
        if w < .8 * h: x0 -= (.8 * h - w) / 2; w = .8 * h; x1 = x0 + w
        s = (px - 40) * K / w; s = min(s, 860 * K / h); self.c = Canvas((x0, y0, x1, y1), round(max(w, h) * s)); self.px = px; self.full, self.cones = [], []

    def g(self, geom):
        """world -> the paper, turned so that the building stands straight"""
        from shapely import transform
        return transform(geom, self.f.into)
    def p(self, q): return self.f.into([q[:2]])[0]
    def poly(self, geom, col, edge=None, w=1, alpha=1.0): self.c.poly(self.g(geom), col, edge, w * K, alpha)

    def word(self, area, text, avoid=(), size=15, col=SOFT):
        """the name of a room at its freest place, smaller where the room is small; left out where it does not fit"""
        from clay.look import font
        import shapely
        a = self.g(area); x0, y0, x1, y1 = a.bounds; s = self.c.s; X, Y = (q.ravel() for q in np.meshgrid(np.linspace(x0, x1, 25)[1:-1], np.linspace(y0, y1, 25)[1:-1])); top = None; shut = unary_union(self.full) if self.full else None; things = unary_union(list(avoid)) if avoid else None; shapely.prepare(a); edge = a.exterior
        for k in (size, size - 2, size - 4, 10):
            for t in dict.fromkeys((text, text.replace(" ", "\n"))):
                L = t.split("\n"); w = max(font(k * K).getlength(l) for l in L) / s + .10; h = len(L) * k * K * 1.25 / s + .04; B = shapely.box(X - w / 2, Y - h / 2, X + w / 2, Y + h / 2); ok = shapely.contains(a, B)
                if shut is not None: ok &= ~shapely.intersects(B, shut)
                if not ok.any(): continue
                i = np.nonzero(ok)[0]; over = shapely.area(shapely.intersection(B[i], things)) / (w * h) if things is not None else np.zeros(len(i)); v = np.minimum(shapely.distance(edge, B[i]), .5) - 5 * over + .06 * k; j = v.argmax()
                if top is None or v[j] > top[0]: top = v[j], X[i[j]], Y[i[j]], B[i[j]], L, k, over[j]
            if top and top[6] < .01: break                      # free of furniture: big enough
        if not top: return False
        _, x, y, q, L, k, _ = top; self.full.append(q); [self.c.text((x, y + ((len(L) - 1) / 2 - i) * k * K * 1.25 / s), l, col, k * K, anchor="mm") for i, l in enumerate(L)]; return True

    def camera(self, v, n, reach=None, far=2.0, at=None, cone=True):
        """a red dot with its number, the real opening angle in light red and an arrow. reach: what the look can cover; at: another place for the dot, with a thin line to the real one"""
        e = self.p(v["eye"]); d = self.p(v["to"]) - e; d = d / np.linalg.norm(d); half = math.atan(WIDE / 2 / v.get("lens", 24)); s = self.c.s; r = 13 * K / s; a = math.atan2(d[1], d[0]); q = e if at is None else np.asarray(at)
        if cone:
            P = [e]
            for t in np.linspace(a - half, a + half, 61):
                g = v.get("clip", 0) / math.cos(t - a); l = LineString([e + np.array([math.cos(t), math.sin(t)]) * g, e + np.array([math.cos(t), math.sin(t)]) * max(far, g + .3)]); k = l.intersection(reach) if reach is not None else None; hit = Point(e).distance(k) if k is not None and not k.is_empty else far; P.append(e + np.array([math.cos(t), math.sin(t)]) * min(far, hit))
            C = Polygon(P).buffer(0); self.cones.append(C); self.c.poly(C, RED, None, 1, .20); [(self.c.line([P[0], P[i]], RED, 1 * K), self.full.append(LineString([P[0], P[i]]).buffer(3 * K / s))) for i in (1, -1)]
        if at is not None: self.c.line([e, q], RED, K)
        o = q + d * r; t = q + d * (r + 30 * K / s); self.c.line([o, t], RED, 3 * K); u = np.array([-d[1], d[0]]); self.c.fill([[t + d * 13 * K / s, t + u * 8 * K / s, t - u * 8 * K / s]], RED); self.c.dot(q, RED, 13 * K); self.c.text(tuple(q), str(n), (255, 255, 255), (15 if n < 10 else 13) * K, anchor="mm"); self.full.append(Point(q).buffer(r + 3 * K / s)); self.full.append(LineString([o, t + d * 13 * K / s]).buffer(8 * K / s))

    def save(self, path):
        from PIL import Image, ImageDraw
        from clay.look import font
        im = self.c.image(); W, top, foot = self.px * K, (70 if self.line_ else 44) * K, 64 * K; out = Image.new("RGB", (W, top + im.height + foot), "white"); out.paste(im, ((W - im.width) // 2, top)); d = ImageDraw.Draw(out); size = 23
        while font(size * K).getlength(self.title) > W - 40 * K: size -= 1
        d.text((20 * K, 14 * K), self.title, fill=DARK, font=font(size * K)); d.text((20 * K, 45 * K), self.line_, fill=SOFT, font=font(16 * K)); y = out.height - 26 * K; m = next(k for k in (50, 20, 10, 5, 2, 1) if k * self.c.s < .30 * W or k == 1); x = 20 * K
        for k in range(2): d.rectangle((x + k * m / 2 * self.c.s, y, x + (k + 1) * m / 2 * self.c.s, y + 5 * K), fill=DARK if k == 0 else "white", outline=DARK, width=K)
        for k in (0, m): d.text((x + k * self.c.s, y - 6 * K), f"{k} m" if k else "0", fill=DARK, font=font(13 * K), anchor="ms" if k else "ls")
        n = self.f.into([(0, 0), (math.sin(math.radians(-self.north)), math.cos(math.radians(-self.north)))]); n = (n[1] - n[0]) * (1, -1); c = np.array([W - 44 * K, out.height - 32 * K]); u = np.array([-n[1], n[0]]); d.polygon([tuple(c + n * 20 * K), tuple(c - n * 14 * K + u * 9 * K), tuple(c - n * 8 * K), tuple(c - n * 14 * K - u * 9 * K)], fill=DARK); t = c - n * 0 + np.array([-34 * K, 0]); d.text(tuple(t), "N", fill=DARK, font=font(17 * K), anchor="mm")
        out.resize((out.width // K, out.height // K), Image.LANCZOS).save(path); return path


def treads(parts, z0, z1):
    """the steps of the stairs as areas"""
    out = []
    for p in parts:
        b = p.solid.bounding_box()
        if p.kind != "stair" or b[2] > z1 - .3 or b[5] < z0 - .5: continue
        V, F = mesh(p.solid); T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); up = (n[:, 2] > .99 * a) & (a > 1e-6); z = T[:, 0, 2].round(2); out += [unary_union([Polygon(t[:, :2]).buffer(.001) for t in T[up & (z == k)]]) for k in np.unique(z[up]) if z0 - .05 < k < min(z1, z0 + 1.6)]
    return out


def title(n):
    """second_living2 -> Second floor, living 2"""
    import re
    f, _, t = n.partition("_"); word = lambda q: re.sub(r"(\D)(\d+)$", r"\1 \2", q).replace("_", " ").replace("wc", "WC"); floor = lambda q: word(q).capitalize() + ("" if q.startswith(("base", "attic", "roof", "garden", "mezz", "floor")) else " floor")
    if n.startswith("floor_"): return floor(t) + " from above"
    if n.split("_")[0] in ("above", "north", "south", "east", "west"): return ("From the air, from the " + t if f == "above" else "Outside, from the " + n).replace("_", "-").replace("From-the", "From the")
    return f"{floor(f)}, {word(t)}"


def where(p, names, folder, tell=print):
    """the direction plans. names: {view: name of its file, which begins with its number}; one plan for each of them, and all_cameras_<floor>.png, all_cameras_outside.png with all together. Files of the drawing are not needed: the plans come from the finished building"""
    from shapely import wkt
    from . import floors, tags, whole
    os.makedirs(folder, exist_ok=True); V = all(p); kept = json.load(open(file(p))); land = kept["land"]; feet = kept.get("feet", {}); S = importlib.import_module(f"projects.{p}.scene"); site = S.site(); H = whole.house(site, S); items = whole.items(S, site); f = site["frames"][S.MAIN]; parts = site["world"].home(f, S.MAIN); nr = {n: int(k.split("_")[0]) for n, k in names.items()}; T = {n: title(k.split("_", 1)[1].split("_looking")[0]) for n, k in names.items()}; far = lambda v: "looking " + v["looks"].replace("_", "-"); done = []
    try: turn = math.radians(floors.turned(site, S.MAIN, floors.unique(site, S)))
    except Exception: turn = 0.0
    out = f.geom; low = lambda v, r: v["eye"][2] - f.dz - r.z0
    for q in whole.floors(site, S):
        L = [r for r in H.rooms.values() if r.storey == q.storey]; mine = [n for n in names if V[n].get("room") and H.rooms[V[n]["room"].split(",")[0]].storey in q.storeys]; view = next((n for n in names if V[n].get("floor") in q.storeys), None); z = q.z0 + 1.15; cut = lambda *k: tags.cut_at([w for w in parts if w.kind in k], z); wall, glass, frame, door = cut("wall", "column", "beam"), cut("glass"), cut("frame"), cut("door"); wall |= unary_union([wall, tags.cut_at([w for w in parts if w.kind in ("wall", "column")], q.z0 + .35) - unary_union([r.area for r in L]).buffer(-.03)]) if q.z1 - q.z0 < 2.3 or sum(1 for r in L if r.area.exterior.difference(wall.buffer(.2)).difference(glass.buffer(.2)).difference(door.buffer(.2)).length > 1.5) else wall;          # under a roof the outer walls are low
        step = treads(parts, q.z0, q.z1); body = unary_union([wall, glass, frame, door, *(r.area for r in L), *(Point(f.into([V[n]["eye"][:2]])[0]).buffer(.45) for n in mine)]); I = [i for i in items if i.room in {r.key for r in L}]
        pit = unary_union([h for r in L if H.K[r.key] not in ("shaft", "lift") for h in [H.solid(r)[1]] if h.area > .3]); down = [k for a in treads(parts, q.z0 - 1.55, q.z0 - .01) if (k := a & pit).area > .02] if not pit.is_empty else []; rail = tags.cut_at([w for w in parts if w.kind == "guard"], q.z0 + .55) & unary_union([r.area for r in L]).buffer(.3)
        high = [unary_union([LineString([g.a - g.n * max(g.deep, .06), g.b - g.n * max(g.deep, .06)]).buffer(.035, cap_style=2) for r in L for g in H.gap[r.key] if g.glass == k and g.z0 > z and g.z0 < q.z0 + 2.4]) for k in (False, True)]          # what begins over the cut of the plan: small high windows, a door over some steps
        put = unary_union([whole.turned(i.x, i.y, i.w, i.d, i.face) for i in I if i.kind != "free"]); more = [a for r in L for _, w in feet.get(r.key, ()) for a in [wkt.loads(w)] if a.intersection(put).area < .2 * a.area]          # what the kit adds to the plan: the tables of a shop, a console, a plant
        def paper(title, line, light=None):
            b = np.array(MultiPoint(Sheet((0, 0, 1, 1), turn, 0, "", "").f.into(np.vstack([np.asarray(out(g).exterior.coords) for g in polys(body)]))).bounds); s = Sheet(b, turn, S.NORTH, title, line)
            for r in L: s.poly(out(r.area), (255, 246, 240) if light and r.key in light else (250, 250, 249), (205, 205, 205), 1)
            s.poly(out(pit), (222, 222, 221), (150, 150, 150), 1)
            for a in down: s.poly(out(a), (232, 232, 231), (190, 190, 190), .5)
            for a in step: s.poly(out(a), (243, 243, 242), (205, 205, 205), .5)
            for i in I:
                if i.kind == "free": continue
                g = whole.turned(i.x, i.y, i.w, i.d, i.face); s.poly(out(g), (232, 229, 223), (186, 180, 170), 1)
                if i.kind.startswith(("sofa", "bed", "armchair")): k = .24 if i.kind.startswith("bed") else .30; s.poly(out(whole.turned(i.x, i.y, i.w, k * i.d, i.face, 0, i.d * (1 - k) / 2)), (221, 217, 209), (186, 180, 170), 1)
            for a in more: s.poly(out(a), (238, 236, 231), (200, 194, 184), 1)
            s.poly(out(rail), (96, 96, 100))
            s.poly(out(door), (196, 170, 138)); s.poly(out(frame), (150, 150, 152)); s.poly(out(glass), (128, 178, 214)); s.poly(out(wall), DARK); s.poly(out(high[1]), (128, 178, 214)); s.poly(out(high[0]), (196, 170, 138)); return s
        def labels(s):
            F = [s.g(out(whole.turned(i.x, i.y, i.w, i.d, i.face))) for i in I if i.kind != "free"] + (s.cones if len(s.cones) > 1 else [])
            for r in sorted(L, key=lambda r: -r.area.area):
                if H.K[r.key] not in ("shaft",): s.word(out(r.area), whole.word(H, r).replace("_", " ").capitalize().replace("Wc", "WC"), F, 15)
        solid = lambda s: s.g(out(unary_union([wall, door, glass, frame]).buffer(.07, join_style=2).buffer(-.06, join_style=2)))
        for n in mine:
            v = V[n]; r = H.rooms[v["room"].split(",")[0]]; s = paper(f"{nr[n]}  {T[n]}", f"{far(v)}   ·   eye height {low(v, r):.2f} m   ·   lens {v['lens']:g} mm" + ("   ·   from behind the wall" if v.get("clip") else ""), v["room"].split(",")); s.camera(v, nr[n], solid(s), 30); labels(s); done.append(s.save(f"{folder}/{names[n]}.png"))
        s = paper("All cameras: " + ", ".join(title("floor_" + k)[:-11] for k in sorted(q.storeys, key=H.storeys.index)).replace(" floor,", ","), "the numbers are those of the pictures"); crowd(s, [(V[n], nr[n]) for n in mine], solid(s)); labels(s); done.append(s.save(f"{folder}/all_cameras_{q.name}.png"))
        if view: s = paper(f"{nr[view]}  {T[view]}", "seen from straight above, as the plan lies here"); crowd(s, [(V[n], nr[n]) for n in mine], solid(s)); labels(s); done.append(s.save(f"{folder}/{names[view]}.png"))
    done += ground(p, S, site, V, names, nr, T, land, folder, far)
    for q in os.listdir(folder):                                # a camera that looks another way now has another file name: its old plan goes
        if q.endswith(".png") and (q[:2].isdigit() or q.startswith("all_cameras_")) and f"{folder}/{q}" not in done: os.remove(f"{folder}/{q}")
    tell(f"  {len(done)} plans in {folder}"); return done


def crowd(s, L, solid=None, far=1.5):
    """many cameras on one plan: where two dots would touch they are moved apart, a thin line leads to the real place"""
    P = [s.p(v["eye"]) for v, _ in L]; Q = [p.copy() for p in P]; near = 30 * K / s.c.s
    for _ in range(60):
        for i in range(len(Q)):
            for j in range(i):
                d = Q[i] - Q[j]; l = np.linalg.norm(d)
                if l < near: d = d / l if l > 1e-6 else np.array([1.0, 0]); Q[i] += d * (near - l) * .51; Q[j] -= d * (near - l) * .51
    for (v, n), p, q in zip(L, P, Q): s.camera(v, n, solid, far, None if np.hypot(*(q - p)) < .02 else q)


def ground(p, S, site, V, names, nr, T, land, folder, far):
    """the site plan with the outside cameras: streets, plot, building"""
    from shapely import wkt
    L = [n for n in names if "eye" in V[n] and not V[n].get("room")]; plot, street = (wkt.loads(land[k]) if land[k] else Polygon() for k in ("plot", "streets")); B = {g: unary_union([site["frames"][g].geom(h) for h in site["hull"][g].values()]).buffer(.05).buffer(-.05) for g in site["frames"]}; w = site["world"]; water = [polys(MultiPoint(c.solid.bounding_box() and mesh(c.solid)[0][:, :2]).convex_hull)[0] for c in w.parts if c.group == "site" and c.kind == "water"]; down = lambda n: not V[n].get("level", True); out = []
    def paper(title, line, who):
        P = [Point(V[n]["eye"][:2]).buffer(3) for n in who]; x0, y0, x1, y1 = unary_union([*P, plot.buffer(2), *B.values()]).bounds; s = Sheet((x0, y0, x1, y1), 0.0, S.NORTH, title, line); field_ = box(x0 - 200, y0 - 200, x1 + 200, y1 + 200); s.poly(field_, (246, 248, 243)); street.is_empty or s.poly(street & field_, (226, 226, 228), (200, 200, 203), 1); s.poly(plot, (232, 240, 222), (120, 140, 100), 2)
        for a in treads([c for c in w.parts if c.group == "site"], -99, 99) if len(w.parts) < 1500 else (): s.poly(a, (240, 240, 238), (190, 190, 190), .5)
        for q in water: s.poly(q, (196, 224, 240), (140, 180, 205), 1)
        for q in land["houses"]: s.poly(box(q[0] - q[2] / 2, q[1] - q[3] / 2, q[0] + q[2] / 2, q[1] + q[3] / 2), (214, 212, 208), (180, 178, 174), 1)
        for g, h in B.items(): s.poly(h, (112, 112, 116) if g == S.MAIN else (150, 150, 154), DARK, 1)
        return s
    def words(s):
        [s.word(max(polys(b), key=lambda k: k.area), "Building" if len(B) == 1 else g.capitalize(), (), 15, (250, 250, 250)) for g, b in B.items()]; q = polys((street & box(*s.c.box)).buffer(-1.0)); [s.word(k, "Street", (), 14) for k in sorted(q, key=lambda k: -k.area)[:2] if k.area > 30]; r = polys((plot - unary_union(list(B.values()))).buffer(-.5)); r and s.word(max(r, key=lambda k: k.area), "Plot", (), 14)
    walls = unary_union(list(B.values()))
    for n in L:
        v = V[n]; e = v["eye"]; z = e[2] - site_level(S, site, e); flat = [k for k in L if not down(k)]; s = paper(f"{nr[n]}  {T[n]}", f"{far(v)}   ·   " + (f"{z:.0f} m over the ground, looking down" if down(n) else f"eye height {z:.2f} m") + f"   ·   lens {v['lens']:g} mm", [n] if down(n) else flat); s.camera(v, nr[n], None if down(n) else s.g(walls), np.hypot(*np.subtract(v["to"][:2], e[:2])) * 1.35 if down(n) else 45); words(s); out.append(s.save(f"{folder}/{names[n]}.png"))
    if L: s = paper("All cameras outside", "the numbers are those of the pictures", L); crowd(s, [(V[n], nr[n]) for n in L], s.g(walls), 9); words(s); out.append(s.save(f"{folder}/all_cameras_outside.png"))
    return out


def site_level(S, site, e):
    if hasattr(S, "level"): return float(S.level(*map(float, e[:2])))
    G = Scene(); [G.add(p.name, p.kind, *mesh(p.solid)) for p in site["world"].parts if p.group == "site" and p.kind in ("ground", "paving")]; w, s = G.ready().hit((*e[:2], 90.0), np.array([[0, 0, -1.0]])); return 90 - float(s[0]) if w[0] >= 0 else 0.0


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) > 1 and a[1] == "where": from .package import number; where(a[0], number(a[0]), a[2])
    else:
        V = all(a[0], again=a[2].split(",") if len(a) > 2 and a[1] == "rooms" else next((k for k in ("outside", "rooms") if k in a), "again" in a))
        for n, v in V.items(): print(f"  {n:24s} looks {v['looks']:11s} " + (f"{v['lens']} mm  shift {v['shift']:+.2f}  {v['hour']} h  mark {v.get('mark', 0)}" if "eye" in v else ", ".join(v["same"])))
