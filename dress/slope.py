"""ground that is not level: the plot of the clay carried on over its edge, surfaces and plants that follow it. A project says g = Slope(M.OUT, G.LIMIT, far) and then g.level(x, y), g.carpet(area, ..), g.drape(plants)"""
import numpy as np
from shapely.geometry import LinearRing, Point, Polygon
from clay.solid import polys, tin
from clay.world import mesh
from dress import build as B, site as D, stuff


KERB = dict(kind="tiles", size=[1.0, .5], stone="concrete_floor_01", to="#a5a198", much=.45, gloss=.15, joint=.008, grout="#6f6a60", differ=.12)


def track(n, k):
    """a wheel track: the asphalt under it a little darker and smoother, soft at both sides, stronger and weaker along the street. Map: metres along, 0..1 across"""
    u, v = n.uv(); w = n.sub(1.0, n.math("POWER", n.math("ABSOLUTE", n.sub(n.mul(v, 2.0), 1.0)), 2.0)); a = n.noise(n.xy(n.mul(u, .09), n.mul(v, .8)), 1.0, 4.0, .6); b = n.noise(n.xy(u, n.mul(v, 3.0)), 2.2, 4.0, .65); d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", stuff.rgb("#3d3c3a")); n.put(d, "Roughness", .62); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, n.mul(n.mul(w, n.add(.04, n.mul(a, .42))), n.add(.55, n.mul(b, .6)))); n.put(m, 1, n.node("ShaderNodeBsdfTransparent")); n.put(m, 2, d.outputs[0]); n.close(m.outputs[0])


stuff.KINDS["track"] = track


class Slope:
    """out: work folder of the project; limit: outline of the ground in the clay; far: level of the land behind it; reach: metres until the ground beyond the clay has come to that level; carry: metres over which the slope at the edge of the clay runs out (0 = level at once: a street on a hill then shows a fold there)"""
    def __init__(self, out, limit, far, reach=16, kinds=("ground", "paving"), carry=0.0): self.carry = carry; self.out, self.limit, self.far, self.reach, self.kinds, self.tree = out, limit, far, reach, kinds, None

    def level(self, x, y):
        """height of the ground: the top of the clay, beyond its edge carried on and let down to the level of the land"""
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        if self.tree is None:
            V, F, n = [], [], 0
            for p in D.kept(self.out + "/model.pkl").parts:
                if p.group == "site" and p.kind in self.kinds: v, f = mesh(p.solid); V.append(v); F.append(f + n); n += len(v)
            self.tree = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
        a, b, c, d = self.limit.bounds; p = np.clip([x, y], [a + .02, b + .02], [c - .02, d - .02]); h = self.tree.ray_cast(Vector((*map(float, p), 60)), Vector((0, 0, -1)))[0]
        t = np.clip((np.hypot(*(p - [x, y])) - 7) / self.reach, 0, 1)
        z = h.z if h else self.far
        if self.carry and h and (far := float(np.hypot(*(p - [x, y])))) > .05: z += self.fall(p) * self.carry * (1 - np.exp(-far / self.carry))
        return float(z + (self.far - z) * t * t * (3 - 2 * t))

    def fall(self, p):
        """how steeply the ground goes up or down where the clay ends, evened out over 12 m of its edge: a wall or a kerb that meets the edge is no slope"""
        if not hasattr(self, "_fall"):
            from mathutils import Vector
            from scipy.ndimage import median_filter, uniform_filter1d
            a, b, c, d = self.limit.bounds; self.ring = LinearRing([(a + .02, b + .02), (c - .02, b + .02), (c - .02, d - .02), (a + .02, d - .02)]); S = np.arange(0, self.ring.length, .5); top = lambda q: (lambda h: h.z if h else self.far)(self.tree.ray_cast(Vector((float(q[0]), float(q[1]), 60)), Vector((0, 0, -1)))[0]); G = []
            for s in S:
                q, e = (np.asarray(self.ring.interpolate(v % self.ring.length).coords[0]) for v in (s, s + .01)); t = (e - q) / np.hypot(*(e - q)); n = np.array([-t[1], t[0]]); z = [top(q + n * k) for k in (.1, 1.2, 2.4, 3.6, 5.0)]; G.append(np.median(-np.diff(z) / np.diff((.1, 1.2, 2.4, 3.6, 5.0))))
            self._fall = S, uniform_filter1d(median_filter(np.clip(G, -.16, .16), 13, mode="wrap"), 25, mode="wrap")
        return float(np.interp(self.ring.project(Point(p)), *self._fall))

    def on(self, x, y, up=1.65): return x, y, self.level(x, y) + up          # a place on the ground, by eye height

    def carpet(self, area, up, spec, name, step=1.0, at=None):
        """a surface that follows the ground, `up` metres over it, with its edges. at: another height for each point (a street that is level across)"""
        at = at or self.level; out = [mesh(tin(g, lambda x, y: at(x, y) + up, self.far - 4, step=step)) for g in polys(area)]; X = np.vstack([v[f] for v, f in out]); n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); flat = np.abs(n[:, 2]) > .3 * np.linalg.norm(n, axis=1)
        return B.mesh_object(name, X, np.where(flat[:, None, None], X[:, :, :2], np.stack([X[:, :, 0] + X[:, :, 1], X[:, :, 2]], 2)), np.zeros(len(X)), [stuff.make(spec)], col=B.collection("land"))

    def along(self, line, reach=.3, at=None):
        """the level of an edge: along a line the higher side of the ground, smoothed -> f(x, y) for the points beside it. Two surfaces that meet there may differ by some cm from triangle to triangle: a kerb with this height covers the saw teeth"""
        from scipy.ndimage import maximum_filter1d, uniform_filter1d
        at = at or self.level; n = max(3, int(line.length / .5)); s = np.linspace(0, line.length, n); P = np.array([line.interpolate(v).coords[0][:2] for v in s]); d = np.gradient(P, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; N = np.c_[-d[:, 1], d[:, 0]]; h = np.max([[at(*q) for q in P + N * o] for o in (-reach, 0, reach)], axis=0); h = uniform_filter1d(maximum_filter1d(h, 5, mode="nearest"), 7, mode="nearest"); return lambda x, y: float(np.interp(line.project(Point(x, y)), s, h))

    def kerb(self, line, up=.03, wide=.15, name="kerb", within=None, spec=None, at=None):
        """a row of kerb stones along the edge of a street or a lawn, `up` over the higher side"""
        from shapely.ops import linemerge
        L = [l for l in getattr(line, "geoms", [line]) if l.geom_type == "LineString"]; L = linemerge(L) if len(L) > 1 else L[0] if L else line
        for l in getattr(L, "geoms", [L]):
            if l.geom_type != "LineString" or l.length < .4: continue
            a = l.buffer(wide / 2, cap_style=2, join_style=2); a = a if within is None else a & within; a.is_empty or self.carpet(a, up, spec or KERB, name, .8, self.along(l, at=at))

    def wear(self, axis, lanes=(-1.7, 1.7), within=None, seed=2, every=13.0, at=None):
        """what years of use leave on a street: two darker, smoother tracks in each lane, mended places, manholes. axis: its middle line; lanes: metres to its left; within: the asphalt"""
        at = at or self.level; r = np.random.default_rng(seed); T, uv = [], []; n = max(2, int(axis.length)); s = np.linspace(0, axis.length, n); P = np.array([axis.interpolate(v).coords[0][:2] for v in s]); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; N = np.c_[-d[:, 1], d[:, 0]]; ok = (lambda p: True) if within is None else (lambda p, w=within.buffer(-.2): w.contains(Point(p)))
        for l in lanes:
            for o in (l - .76, l + .76):
                A, C = P + N * (o - .33), P + N * (o + .33); za, zc = ([at(*q) + .005 for q in Q] for Q in (A, C))
                for i in range(n - 1):
                    if ok(A[i]) and ok(C[i + 1]): a, b, c, e = (*A[i], za[i]), (*A[i + 1], za[i + 1]), (*C[i + 1], zc[i + 1]), (*C[i], zc[i]); T += [(a, b, c), (a, c, e)]; uv += [((s[i] + 9 * o, 0), (s[i + 1] + 9 * o, 0), (s[i + 1] + 9 * o, 1)), ((s[i] + 9 * o, 0), (s[i + 1] + 9 * o, 1), (s[i] + 9 * o, 1))]
        if T: B.mesh_object("wheel tracks", np.array(T), np.array(uv), np.zeros(len(T)), [stuff.make(dict(kind="track"))], col=B.collection("land"))
        k = r.uniform(2, 6)
        while k < axis.length - 3:
            i = min(int(k / axis.length * (n - 1)), n - 1); l = lanes[int(r.integers(len(lanes)))]; p = P[i] + N[i] * (l + r.uniform(-.5, .5)); turn = np.array([d[i], N[i]]); rect = lambda a, b: Polygon([p + np.array(q) @ turn for q in ((-a, -b), (a, -b), (a, b), (-a, b))])
            if ok(p):
                if r.random() < .5: g = rect(r.uniform(.6, 2.2), r.uniform(.45, .9)); g = g if within is None else g & within; self.carpet(g, .003, dict(kind="photo", tex="asphalt_02", val=.62), "mended place", .8, at)
                else:
                    q = Point(p); self.carpet(q.buffer(.38) - q.buffer(.30), .004, dict(kind="render", colour="#77746d", weather=1.5), "frame of a manhole", .8, at); self.carpet(q.buffer(.30), .002, dict(kind="tiles", size=[.075, .075], stone="concrete_floor_01", to="#57534d", much=.8, gloss=.35, joint=.014, grout="#2c2a27", differ=.05), "manhole", .8, at)
            k += every * r.uniform(.6, 1.5)

    def lift(self, low, lo=.03, hi=.11, run=1.1):
        """heights for a footpath that comes down where cars cross it: `hi` over the ground, `lo` inside the outline `low`, a ramp of `run` metres between them -> f(x, y) for carpet(at=)"""
        def f(x, y): t = min(1.0, low.distance(Point(x, y)) / run); return self.level(x, y) + lo + (hi - lo) * t * t * (3 - 2 * t)
        return f

    def drape(self, o):
        """plants scattered on a level field come down on the slope"""
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, 2] += [self.level(x, y) for x, y in v[:, :2]]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); return o
