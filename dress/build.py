"""The locked building as Blender objects: every face with its tag, a map in real metres and the finish that the style gives to the tag. The shape comes from model.pkl and is never touched."""
from __future__ import annotations
import colorsys, fnmatch, hashlib
import numpy as np
import bpy
from clay.world import mesh
from . import stuff, tags

# what a part is on the outside, by its kind; a project names exceptions in scene.py (ROLES)
OUT = dict(wall="wall", slab="eaves", stair="steps", roof="roof", frame="frame", door="door", glass="glass", guard="rail", paving="paving", ground="ground", water="water", timber="timber", garden="garden", equipment="metal", pipe="metal", paint="paint", furniture="metal")
FITTINGS = ("frame", "door", "guard", "timber", "equipment", "pipe", "furniture")       # made of bars and leaves: grain along each piece


def role(part, space, side, rules, kinds, cover={}, zone=None):
    """the finish a face asks for: "out/wall", "bath/floor" .."""
    for pat, at, r in rules:
        if fnmatch.fnmatch(part.full, pat) and at in (None, side, zone, space.split("/")[0], f"{'out' if space == 'out' else 'in'}/{side}"): return r
    if part.kind == "roof": return "out/fascia" if side == "wall" else "out/eaves" if side == "ceiling" else "out/roof"       # tiles lie on the roof, never round its edge
    if part.kind == "door" and space.startswith("in"): return "in/door"
    if part.kind in FITTINGS + ("glass", "water", "paving", "ground", "roof", "paint", "garden"): return "out/" + OUT[part.kind]
    if space == "out": return "out/" + ("roof" if part.kind == "roof" and side == "slope" else OUT.get(part.kind, "wall"))
    t = kinds.get(space, "room"); side = cover.get(space, "parquet") if side == "floor" else side; return f"{t}/" + {"slope": "ceiling"}.get(side, side) if part.kind != "stair" else "stair/" + {"ledge": "floor", "sill": "floor", "slope": "ceiling", "parquet": "floor", "ceramic": "floor", "concrete": "floor"}.get(side, side)


def finish(style, r, texts=()):
    """the style's entry for a tag: the room's own, else the one for all rooms"""
    if r == "out/unseen": return dict(kind="unseen")            # sides and underside of water lie on the pool shell: only its top is a surface
    F = style["finishes"]; a, b = r.split("/", 1)
    for k in (r, f"{a}/{b.split('/')[0]}", "*/" + b, "out/" + b):         # in/door falls back to the door of the house
        if k in F:
            v = F[k]; return finish(style, v) if isinstance(v, str) else v
    raise KeyError(f"style {style['name']} has no finish for {r}")


def maps(T, space, side, rooms, back, along):
    """place of each corner on its surface in metres: from the left corner of the room and its floor, boards along `along` (x or y of the building)"""
    n = np.cross(T[1] - T[0], T[2] - T[0]); n = n / max(np.linalg.norm(n), 1e-12); r = rooms.get(space); L = T if back is None else np.c_[back.into(T[:, :2]), T[:, 2] - back.dz]
    if abs(n[2]) > .9999:
        o = r.area.bounds[:2] if r else (0, 0); q = L[:, :2] - o; return q if along == "x" else np.c_[q[:, 1], -q[:, 0]]
    if abs(n[2]) < 1e-3:
        m = np.cross(L[1] - L[0], L[2] - L[0]); m = m[:2] / max(np.linalg.norm(m[:2]), 1e-12); m = m * np.sign(m @ (back.into([n[:2] + back.o])[0] if back is not None else n[:2])); u = np.array([-m[1], m[0]]); s = L[:, :2] @ u
        o = (np.asarray(r.area.exterior.coords) @ u).min() if r else 0; return np.c_[s - o, L[:, 2] - (r.z0 if r else 0)]
    u = np.cross([0, 0, 1.0], n); u /= max(np.linalg.norm(u), 1e-12); return np.c_[T @ u, T @ np.cross(n, u)]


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
                q = done[i]; T, sp, sd = q.V, q.space, q.side; rnd = None; along = self.s.get("along", {}); uv = np.array([maps(t, a, b, key, f, along.get(a, "x")) for t, a, b in zip(T, sp, sd)])
            slots, mats, idx = {}, [], []; zone = self.s.get("zone")          # a project may part the ground round a house: street side, garden side
            top = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2] > 0 if p.kind == "water" else None
            for j, (a, b) in enumerate(zip(sp, sd)):
                k = (a, b) if self.flat else "out/unseen" if top is not None and not top[j] else role(p, a, b, self.s.get("rules", ()), self.s["kinds"], self.s.get("cover", {}), None if zone is None else zone(T[j].mean(0), p.group))
                if k not in slots: slots[k] = len(mats); mats.append(stuff.make(self.colour(a, b) if self.flat else finish(self.style, k)))
                idx.append(slots[k])
            nrm = soft_normals(T) if p.kind in ("roof", "wall", "guard", "garden", "door", "pipe") and not self.flat else None
            o = mesh_object(p.full, T, uv, idx, mats, rnd, nrm, collection("building")); o["part"] = i; o["full"] = p.full; made.append(o)
        return made

    def sides(self, T, own, R, f):
        """doors and frames: a whole piece is either outside (its outer face sees the garden) or inside"""
        from shapely.geometry import Point, MultiPolygon
        from shapely.ops import unary_union
        c = T.mean(1); c = c if f is None else np.c_[f.into(c[:, :2]), c[:, 2] - f.dz]; sp = np.full(len(T), "out", object); sd = np.full(len(T), "wall", object); core = {}
        for r in R: core.setdefault((r.z0, r.z1), []).append(r.area)
        core = {k: unary_union([g.buffer(.16) for g in v]).buffer(-.30) for k, v in core.items()}          # everything farther than this from the outer face lies inside the house
        for k in np.unique(own):
            i = own == k; m = c[i].mean(0)
            if any(z0 - .1 < m[2] < z1 + .1 and g.contains(Point(m[:2])) for (z0, z1), g in core.items()): sp[i] = "in/"
        return sp.tolist(), sd.tolist()
