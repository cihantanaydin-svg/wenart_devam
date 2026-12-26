"""The locked building as Blender objects: every face with its tag, a map in real metres and the finish that the style gives to the tag. The shape comes from model.pkl and is never touched."""
from __future__ import annotations
import colorsys, fnmatch, hashlib, re
import numpy as np
import bpy
from clay.world import mesh
from . import stuff, tags

# what a part is on the outside, by its kind; a project names exceptions in scene.py (ROLES)
OUT = dict(wall="wall", slab="eaves", stair="steps", roof="roof", frame="frame", door="door", glass="glass", guard="rail", paving="paving", ground="ground", water="water", timber="timber", garden="garden", equipment="metal", pipe="pipe", paint="paint", furniture="metal")
FLAT = {"hall", "living", "office", "kitchen", "dining", "room"}          # what lies behind the entrance door of a flat
FITTINGS = ("frame", "door", "guard", "timber", "equipment", "pipe", "furniture")       # made of bars and leaves: grain along each piece


def role(part, space, side, rules, kinds, cover={}, zone=None):
    """the finish a face asks for: "out/wall", "bath/floor" .."""
    for pat, at, r in rules:
        if fnmatch.fnmatch(part.full, pat) and at in (None, side, zone, space.split("/")[0], f"{'out' if space == 'out' else 'in'}/{side}"): return r
    if side in ("cheek", "tiled"): return "out/fascia" if side == "cheek" else "out/roof"          # a piece of wall flush with the cheek or the tiles of a dormer (Lock.aloft)
    if part.kind == "roof": return "out/fascia" if side == "wall" else "out/eaves" if side == "ceiling" else "out/roof"       # tiles lie on the roof, never round its edge
    if part.kind == "door" and any(q in part.full.lower() for q in ("balcony", "terrace", "sliding", "glass door")): return "out/frame"          # a glazed door is of one family with the windows beside it
    if part.kind == "door" and re.search(r"\blift\b|elevator", part.full.lower()): return "in/lift"
    if part.kind == "door" and space.startswith("in"): return "in/entrance" if space == "in/entrance" else "in/door"
    if part.kind == "glass" and any(q in part.full.lower() for q in ("railing", "guard", "screen")): return "out/guard glass"
    if part.kind in FITTINGS + ("glass", "water", "paving", "ground", "roof", "paint", "garden"): return "out/" + OUT[part.kind]
    if space == "out" and part.kind == "slab": return {"ceiling": "out/eaves", "floor": "out/terrace"}.get(side, "out/wall")          # the edge of a slab lies in the face of the wall
    if space == "out": return "out/" + ("roof" if part.kind == "roof" and side == "slope" else OUT.get(part.kind, "wall"))
    t = kinds.get(space, "room"); side = cover.get(space, "parquet") if side == "floor" else side; return f"{t}/" + {"slope": "ceiling"}.get(side, side) if part.kind != "stair" else "stair/" + {"ledge": "floor", "sill": "floor", "slope": "ceiling", "parquet": "floor", "ceramic": "floor", "concrete": "floor"}.get(side, side)


def finish(style, r, texts=()):
    """the style's entry for a tag: the room's own, else the one for all rooms"""
    if r == "out/unseen": return dict(kind="unseen")            # sides and underside of water lie on the pool shell: only its top is a surface
    F = style["finishes"]; a, b = r.split("/", 1); S = style.get("stuff", {})
    if r == "in/entrance" and r not in F: r = "in/door"         # the door of a flat may have a colour of its own
    if r == "in/lift" and r not in F: return S.get("lift", dict(kind="metal", colour="#8d8f90", gloss=.52, metal=.9))          # brushed steel, whatever the doors of the rooms look like
    if r == "out/guard glass": return dict(finish(style, "out/glass"), still=True)          # the view through a window is held down once, not again by the railing behind it
    if r == "out/pipe" and r not in F:                          # rain pipes are painted like the wall they run on
        w = finish(style, "out/wall"); return dict(kind="lacquer", colour=w.get("colour") or w.get("to") or w.get("dye") or "#d8d4cb", gloss=.35)
    if r == "out/fitting" and r not in F: return S.get("doorset", S.get("handle", S.get("metal", dict(kind="metal", colour="#4a4d4f", gloss=.6))))
    for k in (r, f"{a}/{b.split('/')[0]}", "*/" + b, "out/" + b):         # in/door falls back to the door of the house
        if k in F:
            v = F[k]; return finish(style, v) if isinstance(v, str) else v
    raise KeyError(f"style {style['name']} has no finish for {r}")


def maps(T, space, side, rooms, back, along, tile=None):
    """place of each corner on its surface in metres: from the left corner of the room and its floor, boards along `along` (x or y of the building).
    tile: the finish of a tiled surface: the tiler shifts his grid on each wall and floor so that no narrow strip is left at an end"""
    n = np.cross(T[1] - T[0], T[2] - T[0]); n = n / max(np.linalg.norm(n), 1e-12); r = rooms.get(space); L = T if back is None else np.c_[back.into(T[:, :2]), T[:, 2] - back.dz]
    if abs(n[2]) > .9999:
        o = r.area.bounds[:2] if r else (0, 0); q = L[:, :2] - o; b = r.area.bounds if r else (0, 0, 0, 0); X, Y = b[2] - b[0], b[3] - b[1]; e = tile and r and tile["kind"] == "tiles" and not tile.get("lay"); w, h = tile["size"] if e else (1, 1)
        if along == "x": return q + (stuff.even(X, w, tile.get("shift", 0)), stuff.even(Y, h)) if e else q
        return np.c_[q[:, 1], -q[:, 0]] + ((stuff.even(Y, w, tile.get("shift", 0)), X + stuff.even(X, h)) if e else (0, 0))
    if abs(n[2]) < 1e-3:
        m = np.cross(L[1] - L[0], L[2] - L[0]); m = m[:2] / max(np.linalg.norm(m[:2]), 1e-12); m = m * np.sign(m @ (back.into([n[:2] + back.o])[0] if back is not None else n[:2])); u = np.array([-m[1], m[0]]); s = L[:, :2] @ u
        if r and tile and tile["kind"] != "tiles":              # brick: the courses run round the corners, measured along the walls of the room
            from shapely.geometry import LineString, Point
            c = L[:, :2].mean(0); p = Point(c); x = np.asarray(r.area.exterior.coords); x = x if r.area.exterior.is_ccw else x[::-1]; D = np.r_[0, np.cumsum(np.hypot(*np.diff(x, axis=0).T))]
            E = [(LineString([a, b]).distance(p), i) for i, (a, b) in enumerate(zip(x, x[1:])) if np.linalg.norm(b - a) > 1e-6 and (b - a) @ -u > .99 * np.linalg.norm(b - a)]; d, i = min(E, default=(9, 0))
            if d < .16: return np.c_[s - x[i] @ u - D[i], L[:, 2] - r.z0]
        elif r and tile and not tile.get("lay"):
            w, h = tile["size"]; c, H = L[:, :2].mean(0), r.z1 - r.z0; E = [(abs((c - a) @ m), (min(a @ u, b @ u), max(a @ u, b @ u))) for a, b, k in wall_lines(r) if k @ m > .99 and min(a @ u, b @ u) - .02 < c @ u < max(a @ u, b @ u) + .02]; d, (t0, t1) = min(E, default=(9, (0, 0)))
            if d < .16: rest = H % h; return np.c_[s - t0 + stuff.even(t1 - t0, w, tile.get("shift", 0)), L[:, 2] - r.z0 + (stuff.even(H, h) if .003 < rest < .3 * h else 0)]
        o = (np.asarray(r.area.exterior.coords) @ u).min() if r else 0; return np.c_[s - o, L[:, 2] - (r.z0 if r else 0)]
    u = np.cross([0, 0, 1.0], n); u /= max(np.linalg.norm(u), 1e-12); return np.c_[T @ u, T @ np.cross(n, u)]


def wall_lines(r, had={}):
    """the straight walls of a room: ends and direction into the room. What lies left and right of a window or a door is one wall: under and over the opening its tiles run through; a pier that stands out parts it"""
    k = (r.key, r.area.wkb)
    if k not in had:
        from shapely.geometry import LineString
        from .furnish import _edges
        E = []; inside = r.area.buffer(.002)
        for a, b, n in sorted(((*((a, b) if a @ (-n[1], n[0]) < b @ (-n[1], n[0]) else (b, a)), n) for a, b, n in _edges(r.area.simplify(.004))), key=lambda e: e[0] @ (-e[2][1], e[2][0])):
            q = next((q for q in E if q[2] @ n > .9999 and abs((a - q[0]) @ n) < .004 and inside.contains(LineString([q[1] + n * .01, a + n * .01])) and not LineString([q[1] - n * .5, a - n * .5]).intersects(r.area)), None)
            if q: q[1] = b
            else: E.append([a, b, n])
        had[k] = E
    return had[k]


def fittings(T, own):
    """the knob, the pull, the letter slot of a door that is one solid with its leaf: small things that stand out beyond its outermost large face"""
    out = np.zeros(len(T), bool); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); n = n / np.maximum(a, 1e-15)[:, None]
    for k in np.unique(own):
        i = np.nonzero(own == k)[0]; f = i[np.abs(n[i, 2]) < .1]
        if not len(f): continue
        q = n[f[a[f].argmax()]]; o = T[i] @ q; flat = np.abs(n[i] @ q) > .99; lv, inv = np.unique(np.round(o.mean(1)[flat], 3), return_inverse=True); s = np.bincount(inv, a[i][flat]); big = lv[s > .10 * s.sum()]
        if not len(big): continue
        for e in (-1, 1):
            t = (e * big).max(); j = i[(e * o).max(1) > t + .004]
            if not len(j): continue
            _, v = np.unique(np.round(T[j].reshape(-1, 3), 4), axis=0, return_inverse=True); c = pieces(np.zeros((v.max() + 1, 3)), v.reshape(-1, 3))
            for g in np.unique(c) if len(np.unique(c)) < 4 else ():          # more than three are the raised fields of a panelled door
                if np.ptp(T[j[c == g]].reshape(-1, 3), axis=0).max() < .45: out[j[c == g]] = True
    return out


def pieces(V, F):
    """which loose piece a triangle belongs to"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k = np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]]; return connected_components(coo_matrix((np.ones(len(k[0])), k), (len(V), len(V))), directed=False)[1][F[:, 0]]


def bars(T, own):
    """a map for bars and leaves: x along the longest side of each piece"""
    uv = np.zeros((len(T), 3, 2)); rnd = np.zeros((len(T), 2))
    for c in np.unique(own):
        i = np.nonzero(own == c)[0]; P = T[i].reshape(-1, 3); o = P.mean(0); w, E = np.linalg.eigh(np.cov((P - o).T) + np.eye(3) * 1e-12); A = E.T[::-1]; n = np.cross(T[i][:, 1] - T[i][:, 0], T[i][:, 2] - T[i][:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        if np.abs(A[0][2]) < .9 and np.ptp(P[:, 2]) > .75 * np.ptp(P @ A[0]): A = np.array([[0, 0, 1.0], *[a - a[2] * np.array([0, 0, 1.0]) for a in A[:2]]])          # a door leaf: grain upright
        K = np.abs(n @ A.T).argmax(1); L = (T[i] - o) @ A.T
        for k, (a, b) in enumerate(((1, 2), (0, 2), (0, 1))): uv[i[K == k]] = L[K == k][:, :, [a, b]]
        h = hashlib.md5(np.round(o, 2).tobytes()).digest(); rnd[i] = h[0] / 255, h[1] / 255
    return uv, rnd


def soft_normals(T, most=26):
    """curved surfaces (arches, gutters, round columns) look round: corners share their direction where faces turn by less than `most` degrees. Only the light changes, not the surface"""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); f = n / np.maximum(a, 1e-15)[:, None]; key = np.round(T.reshape(-1, 3), 4); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); o = np.argsort(inv); s = np.split(o, np.nonzero(np.diff(inv[o]))[0] + 1); out = np.repeat(f, 3, axis=0); c = np.cos(np.radians(most))
    for g in s:
        t = g // 3; q = f[t]; d = q @ q.T
        if d.min() > .99999: continue
        w = np.where(d > c, 1.0, 0.0) * np.minimum(a[t], .02)[None]; m = w @ q; l = np.linalg.norm(m, axis=1); ok = l > 1e-12; out[g[ok]] = m[ok] / l[ok, None]
    return out


def mesh_object(name, T, uv, slot, mats, piece=None, normals=None, col=None):
    me = bpy.data.meshes.new(name); N = len(T); me.vertices.add(N * 3); me.vertices.foreach_set("co", np.asarray(T, np.float32).ravel()); me.loops.add(N * 3); me.loops.foreach_set("vertex_index", np.arange(N * 3)); me.polygons.add(N); me.polygons.foreach_set("loop_start", np.arange(0, N * 3, 3))
    for m in mats: me.materials.append(m)
    me.polygons.foreach_set("material_index", np.asarray(slot, np.int32)); me.uv_layers.new(name="m").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if piece is not None: me.uv_layers.new(name="piece").data.foreach_set("uv", np.repeat(np.asarray(piece, np.float32), 3, axis=0).ravel())
    me.update()
    if normals is not None: me.polygons.foreach_set("use_smooth", np.ones(N, bool)); me.normals_split_custom_set(normals.tolist())
    ob = bpy.data.objects.new(name, me); (col or bpy.context.scene.collection).objects.link(ob); return ob


def collection(name):
    c = bpy.data.collections.get(name)
    if c is None: c = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(c)
    return c


class Lock:
    """all parts of the clay in the scene. site: dict(world, frames {group: frame}, rooms {group: [Room]}, kinds {room key: living, bath ..}, rules, along {room key: x or y})"""
    def __init__(self, site, style, flat=False):
        self.s, self.style, self.flat = site, style, flat

    def colour(self, sp, side):
        h = int(hashlib.md5(sp.encode()).hexdigest()[:6], 16) / 16 ** 6; v = dict(wall=.75, floor=.45, ceiling=.98, reveal=.6, ledge=.35, sill=.35, slope=.25)[side]
        return dict(kind="flat", colour="#%02x%02x%02x" % tuple(int(255 * c) for c in colorsys.hsv_to_rgb(h, .15 if sp == "out" else .75, v)))

    def add(self, skip=("plant",)):
        w = self.s["world"]; made = []; done = tags.whole(self.s, self.s.get("cache"))
        for i, p in enumerate(w.parts):
            if p.kind in skip: continue
            f = self.s["frames"].get(p.group); R = self.s["rooms"].get(p.group, []); key = {r.key: r for r in R}; fit = p.kind in FITTINGS
            if fit or p.kind in ("glass", "water", "ground"):
                V, F = mesh(p.solid); T = V[F]; own = pieces(V, F); uv, rnd = bars(T, own) if p.kind != "ground" else (T[:, :, :2] * 1.0, None); sp, sd = self.sides(T, own, R, f) if fit else (["out"] * len(T), ["wall"] * len(T))
            else:
                q = done[i]; T, sp, sd = q.V, q.space, q.side; rnd = None
                if p.kind == "roof" and not self.flat: sp = self.under(T, sp, sd, R, f)
                if not self.flat: T, sp, sd = self.aloft(p, T, sp, sd)
                along = self.s.get("along", {}); tile = {k: self.tiled(p, *k) for k in set(zip(sp, sd))}; uv = np.array([maps(t, a, b, key, f, along.get(a, "x"), tile[a, b]) for t, a, b in zip(T, sp, sd)])
            fix = fittings(T, own) if p.kind == "door" and not self.flat else None; slots, mats, idx = {}, [], []; zone = self.s.get("zone")          # a project may part the ground round a house: street side, garden side
            top = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2] > 0 if p.kind == "water" else None
            under = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2] < 0
            for j, (a, b) in enumerate(zip(sp, sd)):
                if b == "slope" and a == "out" and under[j] or p.kind == "stair" and b in ("sill", "ledge", "floor", "parquet", "ceramic", "concrete") and under[j]: b = "ceiling"          # the underside of a sloping roof has no tiles, the underside of a flight no treads: also where it steps
                k = (a, b) if self.flat else f"{self.s['kinds'].get(a, 'room')}/ceiling" if p.kind == "roof" and a != "out" else "out/unseen" if top is not None and not top[j] else "out/fitting" if fix is not None and fix[j] else role(p, a, b, self.s.get("rules", ()), self.s["kinds"], self.s.get("cover", {}), None if zone is None else zone(T[j].mean(0), p.group))
                if k not in slots: slots[k] = len(mats); mats.append(stuff.make(self.colour(a, b) if self.flat else finish(self.style, k))); mats[-1]["light"] = max(mats[-1].get("light", 0), int(k in ("out/wall", "out/trim") or not k.startswith("out/") and k.rsplit("/", 1)[1] in ("wall", "ceiling", "reveal")))          # surfaces the light meter reads
                idx.append(slots[k])
            nrm = soft_normals(T) if p.kind in ("roof", "wall", "guard", "garden", "door", "pipe") and not self.flat else None
            o = mesh_object(p.full, T, uv, idx, mats, rnd, nrm, collection("building")); o["part"] = i; o["full"] = p.full; o["kind"] = p.kind; made.append(o)
        if not self.flat: self.lined(made)
        return made

    def under(self, T, sp, sd, R, f):
        """a room under the roof has a plastered ceiling: the underside of the roof and the inner cheeks of a dormer. What lies over the roof is outside, whatever room stands below: over it is the sky.
        An upright face that looks into a room over a low wall lies a little behind the outline of the room: it belongs to it too"""
        from shapely.geometry import Point
        from shapely.ops import nearest_points
        if not hasattr(self, "_roof"):
            from mathutils.bvhtree import BVHTree
            V, F, k = [], [], 0
            for p in self.s["world"].parts:
                if p.kind == "roof": v, t = mesh(p.solid); V.append(v); F.append(t + k); k += len(v)
            self._roof = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]; P = T.mean(1) + n * .02
        hit = lambda q, z: any(self._roof.ray_cast((q[0] + dx, q[1] + dy, q[2]), (0, 0, z), 9)[0] is not None for dx, dy in ((0, 0), (.017, .009), (-.011, .019)))          # one ray may slip through the seam of a ridge
        out = []; L = P if f is None else np.c_[f.into(P[:, :2]), P[:, 2] - f.dz]; m = n if f is None else np.c_[f.into(P[:, :2] + n[:, :2]) - L[:, :2], n[:, 2]]
        for a, b, q, l, k in zip(sp, sd, P, L, m):
            if a == "out" and b == "wall" and abs(k[2]) < .1 and hit(q, 1) and not hit(q, -1):
                c = Point(l[:2]); r = next((r for r in R if r.z0 < l[2] < r.z1 and r.area.distance(c) < .26 and (np.array(nearest_points(r.area, c)[0].coords[0]) - l[:2]) @ k[:2] > 0), None); a = r.key if r else a
            elif a != "out" and not hit(q, 1): a = "out"
            out.append(a)
        return out

    def aloft(self, p, T, sp, sd):
        """over the eaves a wall is as often outside as inside, whatever room lies below it: a face that sees the open sky is outside (sides of a box over a terrace door, a lift tower, a chimney that comes through the roof).
        A face that begins in a room and ends over the roof is cut in two, within the thickness of the roof. And a small piece of wall that lies flush in the cheek or in the tiles of a dormer takes their finish: the white of the facade would be a sliver there"""
        low = [q.solid.bounding_box()[2] for q in self.s["world"].parts if q.kind == "roof" and q.group == p.group]
        if p.kind not in ("roof", "wall", "slab", "column", "beam") or not low or p.solid.bounding_box()[5] < min(low): return T, sp, sd
        from mathutils.bvhtree import BVHTree
        from shapely.geometry import Point, Polygon
        from shapely.ops import unary_union
        from clay.solid import polys
        def tree(test):
            V, F, k = [], [], 0
            for q in self.s["world"].parts:
                if test(q): v, t = mesh(q.solid); V.append(v); F.append(t + k); k += len(v)
            return BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
        if not hasattr(self, "_all"): self._all, self._tiles = tree(lambda q: q.kind not in ("ground", "water", "plant", "paint", "garden")), tree(lambda q: q.kind == "roof"); self._sky = [np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]) for e, m in ((.25, 7), (.7, 6), (1.2, 4)) for a in np.arange(m) * 2 * np.pi / m + e]
        sp, sd = np.array(sp, object), np.array(sd, object); todo = np.nonzero((T[:, :, 2].max(1) > min(low)) & (sp != "out"))[0]; new = []; stay = np.ones(len(T), bool); stay[todo] = False; todo = [(T[j], sp[j], sd[j]) for j in todo]
        while todo:
            t, a, b = todo.pop(); m = np.cross(t[1] - t[0], t[2] - t[0]); l = np.linalg.norm(m); D = [d for d in self._sky if d @ m > .15 * l] if l > 1e-12 else []
            if not D: new.append((t, a, b)); continue
            m = m / l; c = t.mean(0); S = [c, *(.9 * t + .1 * c), *(.45 * (t + t[[1, 2, 0]]) + .1 * c)]; free = [np.mean([self._all.ray_cast((q + m * .01).tolist(), d.tolist(), 80)[0] is None for d in D]) > .3 for q in S]          # what lies buried in another part does not count
            if any(free) and not all(k or (h := self._all.ray_cast((q + m * .0005).tolist(), m.tolist(), .5))[0] is not None and np.array(h[1]) @ m > 0 for k, q in zip(free, S)):
                e = [np.linalg.norm(t[k] - t[(k + 1) % 3]) for k in range(3)]; k = int(np.argmax(e))
                if e[k] > .12: x, y, z = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; h = (x + y) / 2; todo += [(np.array([x, h, z]), a, b), (np.array([h, y, z]), a, b)]; continue
                free = free[:1]
            new.append((t, "out", "wall" if abs(m[2]) < .1 else "slope" if p.kind == "roof" else b) if any(free) else (t, a, b))
        if new: T = np.concatenate([T[stay], np.array([k[0] for k in new])]); sp, sd = (np.concatenate([v[stay], np.array([k[i] for k in new], object)]) for v, i in ((sp, 1), (sd, 2)))
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]; C = T.mean(1); up = C[:, 2] > min(low)
        J = [j for j in np.nonzero(up & (sp == "out"))[0] if np.linalg.norm(n[j]) > .5 and abs(n[j][2]) < .97 and n[j][2] > -.1 and self._tiles.find_nearest(C[j].tolist(), .6)[0] is not None] if p.kind != "roof" else []; G = {}
        for j in J: G.setdefault((*np.round(n[j], 2), round(float(n[j] @ C[j]), 3)), []).append(j)
        for I in G.values():
            m = n[I[0]]; a = np.cross(m, [0, 0, 1.0]); a /= np.linalg.norm(a); b = np.cross(m, a); o = m * float(np.mean(C[I] @ m)); at = [Polygon(np.c_[T[j] @ a, T[j] @ b]) for j in I]
            for q in polys(unary_union([t.buffer(2e-4) for t in at])):
                if q.area > 3 or q.buffer(-.004).is_empty: continue
                on = lambda r: np.mean([h[0] is not None and np.array(h[1]) @ m > .99 for k in np.arange(0, r.length, .04) for x in [r.interpolate(k)] for h in [self._tiles.ray_cast((o + a * x.x + b * x.y + m * .01).tolist(), (-m).tolist(), .0125)]]); r = max(polys(q.buffer(-.003)), key=lambda k: k.area)
                if on(q.buffer(.012).exterior) >= (.25 if q.area < .15 else .4) or on(r.exterior) >= .3:          # all round it, or in the same plane as it
                    for j, t in zip(I, at):
                        if q.contains(Point(t.centroid)): sd[j] = "cheek" if abs(m[2]) < .1 else "tiled"
        return T, sp.tolist(), sd.tolist()

    def lined(self, made, off=.0003):
        """a lining for every basin with water. The sides and the underside of the water lie exactly on its walls and its floor, and of two faces in one plane a ray finds the one or the other: black bands in the pool, on one machine and not on the next.
        So the surface one sees is a separate skin, .3 mm inside, with the finish and the map of what lies behind it. The clay stays as it is"""
        from mathutils.bvhtree import BVHTree
        def read(o): m = o.data; V = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", V); u = np.empty(len(m.loops) * 2); m.uv_layers["m"].data.foreach_get("uv", u); k = np.empty(len(m.polygons), int); m.polygons.foreach_get("material_index", k); return V.reshape(-1, 3, 3), u.reshape(-1, 3, 2), k
        wet = [o for o in made if self.s["world"].parts[o["part"]].kind == "water"]; out = []
        for o in wet:
            T, _, k = read(o); lo, hi = T.min((0, 1)) - .05, T.max((0, 1)) + .05; B, new, uv, slot, mats = [], [], [], [], []
            for q in made:
                b = np.array(q.bound_box)
                if q in wet or (b.min(0) > hi).any() or (b.max(0) < lo).any(): continue
                V, u, m = read(q); B.append((q, V, u, m, BVHTree.FromPolygons(V.reshape(-1, 3).tolist(), np.arange(len(V) * 3).reshape(-1, 3).tolist(), all_triangles=True)))
            for t in T[[(o.data.materials[i].get("spec") or "").startswith('{"kind": "unseen"') for i in k]]:
                away = np.cross(t[1] - t[0], t[2] - t[0]); l = np.linalg.norm(away); hits = [(h[3], n_, h[2]) for w in ((1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4)) for n_, b in enumerate(B) for h in (b[4].find_nearest((np.array(w) @ t / sum(w)).tolist(), .002),) if h[2] is not None]
                if not hits or l < 1e-9: continue
                q, V, u, m, _ = B[min(hits)[1]]; i = min(hits)[2]; n = np.cross(V[i][1] - V[i][0], V[i][2] - V[i][0]); n /= max(np.linalg.norm(n), 1e-12); g = (np.abs((V - V[i][0]) @ n).max(1) < 1e-4) & (m == m[i]); P = V[g].reshape(-1, 3); c = P.mean(0); X = np.linalg.lstsq(np.c_[P - c, np.ones(len(P))], u[g].reshape(-1, 2), rcond=1e-6)[0]          # the map of the whole surface, not of one needle
                mat = q.data.materials[m[i]]; mat in mats or mats.append(mat); new.append((t - away / l * off)[::-1]); uv.append((np.c_[t - c, np.ones(3)] @ X)[::-1]); slot.append(mats.index(mat))
            if new:                                             # where the wall of a house stands in the water, the tiles of the basin run on over it and end a hand above the water
                size = np.bincount(slot, [np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) for t in new], len(mats)); main = int(size.argmax()); top = T[:, :, 2].max()
                slot = [main if mats[k_].get("spec") != mats[main].get("spec") and np.ptp(t[:, 2]) > .02 else k_ for k_, t in zip(slot, new)]
                for i in range(len(new)):
                    t, w_ = new[i], uv[i]; n = np.cross(t[1] - t[0], t[2] - t[0]); n = n / max(np.linalg.norm(n), 1e-12); a = [j for j in range(3) if t[j][2] > top - .002]
                    if abs(n[2]) > .1 or len(a) != 2 or np.linalg.norm(t[a[0]] - t[a[1]]) < .02: continue
                    at = (t[a[0]] + t[a[1]]) / 2 + n * .05 + [0, 0, .06]; over = min(((h[3], b[0].data.materials[b[3][h[2]]].get("spec")) for b in B for h in (b[4].ray_cast(at.tolist(), (-n).tolist(), .08),) if h[2] is not None), key=lambda h: h[0], default=None)
                    if over is None or over[1] == mats[main].get("spec"): continue
                    p, q_ = t[a[0]] + n * .004, t[a[1]] + n * .004; up = np.array([0, 0, .12]); u_ = np.linalg.norm(p - q_); inn = -n * .004
                    for F_, M_ in (((p, q_, q_ + up), ((0, 0), (u_, 0), (u_, .12))), ((p, q_ + up, p + up), ((0, 0), (u_, .12), (0, .12))), ((p + up, q_ + up, q_ + up + inn), ((0, 0), (u_, 0), (u_, .004))), ((p + up, q_ + up + inn, p + up + inn), ((0, 0), (u_, .004), (0, .004)))):
                        f = np.array(F_); f, m_ = (f, np.array(M_)) if np.cross(f[1] - f[0], f[2] - f[0]) @ (n + [0, 0, .5]) > 0 else (f[::-1], np.array(M_)[::-1]); new.append(f); uv.append(m_ + w_[a[0]]); slot.append(main)
                s_ = mesh_object(f"{o.name} lining", np.array(new), np.array(uv), slot, mats, col=collection("lining")); s_["lining"] = o.name; out.append(s_)
        return out

    def tiled(self, p, space, side):
        """the finish of a face in a room if it is laid with tiles"""
        if self.flat or space == "out": return None
        k = finish(self.style, role(p, space, side, self.s.get("rules", ()), self.s["kinds"], self.s.get("cover", {}))); return k if k["kind"] == "tiles" or "brick" in k.get("tex", "") else None

    def sides(self, T, own, R, f):
        """doors and frames: a whole piece is either outside (its outer face sees the garden) or inside"""
        from shapely.geometry import Point, MultiPolygon
        from shapely.ops import unary_union
        c = T.mean(1); c = c if f is None else np.c_[f.into(c[:, :2]), c[:, 2] - f.dz]; sp = np.full(len(T), "out", object); sd = np.full(len(T), "wall", object); core = {}
        flats = sum(self.s["kinds"].get(r.key) == "kitchen" for r in R) > 1          # several flats at one stair: their entrance doors are no room doors
        for r in R: core.setdefault((r.z0, r.z1), []).append(r.area)
        core = {k: unary_union([g.buffer(.16) for g in v]).buffer(-.30) for k, v in core.items()}          # everything farther than this from the outer face lies inside the house
        for k in np.unique(own):
            i = own == k; m = c[i].mean(0)
            if any(z0 - .1 < m[2] < z1 + .1 and g.contains(Point(m[:2])) for (z0, z1), g in core.items()):
                by = {self.s["kinds"].get(r.key) for r in R if r.z0 - .1 < m[2] < r.z1 + .1 and r.area.distance(Point(m[:2])) < .30}; sp[i] = "in/entrance" if flats and np.ptp(T[i][:, :, 2]) > 1.8 and "stairs" in by and by & FLAT else "in/"
        return sp.tolist(), sd.tolist()
