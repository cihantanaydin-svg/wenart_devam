"""ground that is not level: the plot of the clay carried on over its edge, surfaces and plants that follow it. A project says g = Slope(M.OUT, G.LIMIT, far) and then g.level(x, y), g.carpet(area, ..), g.drape(plants)"""
import numpy as np
from shapely.geometry import LinearRing, LineString, Point
from shapely.ops import nearest_points, substring
from clay.solid import polys, tin
from clay.world import mesh
from dress import build as B, site as D, stuff


KERB = dict(kind="tiles", size=[1.0, .5], stone="concrete_floor_01", to="#a5a198", much=.45, gloss=.15, joint=.008, grout="#6f6a60", differ=.12)


def track(n, k):
    """a wheel track: the asphalt under it a little darker and smoother, soft at both sides, stronger and weaker along the street, running out at its ends. Map: metres along, 0..1 across; "piece": how strong it is there"""
    u, v = n.uv(); w = n.mul(n.math("POWER", n.sub(1.0, n.math("POWER", n.math("ABSOLUTE", n.sub(n.mul(v, 2.0), 1.0)), 2.0)), 2.0), n.uv("piece")[0]); a = n.noise(n.xy(n.mul(u, .09), n.mul(v, .8)), 1.0, 4.0, .6); b = n.noise(n.xy(u, n.mul(v, 3.0)), 2.2, 4.0, .65); d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", stuff.rgb("#3d3c3a")); n.put(d, "Roughness", .62); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, n.mul(n.mul(w, n.mul(a, .34)), n.add(.55, n.mul(b, .6)))); n.put(m, 1, n.node("ShaderNodeBsdfTransparent")); n.put(m, 2, d.outputs[0]); n.close(m.outputs[0])


stuff.KINDS["track"] = track


def straight(line, turn=.35):
    """a line cut at its corners"""
    c = np.asarray(line.coords)[:, :2]; c = c[np.r_[True, np.hypot(*np.diff(c, axis=0).T) > 1e-6]]; out, a = [], 0
    for i in range(1, len(c) - 1):
        u, v = c[i] - c[i - 1], c[i + 1] - c[i]
        if abs(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)) > turn: out.append(LineString(c[a:i + 1])); a = i
    return out + [LineString(c[a:])] if len(c) - a > 1 else out


class Slope:
    last = None                                                 # the work folder of the project whose ground this is
    """out: work folder of the project; limit: outline of the ground in the clay; far: level of the land behind it; reach: metres until the ground beyond the clay has come to that level; carry: metres over which the slope at the edge of the clay runs out (0 = level at once: a street on a hill then shows a fold there); even: streets leave the clay at a slant: a step or a street at its edge is evened out with the distance, or it would run on square to the edge as a ridge"""
    def __init__(self, out, limit, far, reach=16, kinds=("ground", "paving"), carry=0.0, even=False): Slope.last = out; self.carry, self.even = carry, even; self.out, self.limit, self.far, self.reach, self.kinds, self.tree = out, limit, far, reach, kinds, None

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
        if self.even and (away := float(np.hypot(*(p - [x, y])))) > .01: k = min(1.0, away / .6); z = z * (1 - k) + self.rim(p, away) * k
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

    def rim(self, p, away):
        """the top of the clay at its edge, seen from `away` metres outside: the farther, the longer the stretch of the edge it is the mean of"""
        if not hasattr(self, "_rim"):
            from mathutils import Vector
            from scipy.ndimage import gaussian_filter1d
            self.fall(p); H = np.array([(lambda h: h.z if h else self.far)(self.tree.ray_cast(Vector((*map(float, self.ring.interpolate(s).coords[0][:2]), 60)), Vector((0, 0, -1)))[0]) for s in self._fall[0]]); self._rim = [H] + [gaussian_filter1d(H, k / .5, mode="wrap") for k in (1, 2, 4, 8, 14)]
        k = min(4.999, float(np.log2(1 + away))); i = int(k); s = self.ring.project(Point(p)); a, b = (float(np.interp(s, self._fall[0], self._rim[j])) for j in (i, i + 1)); return a + (b - a) * (k - i)

    def on(self, x, y, up=1.65): return x, y, self.level(x, y) + up          # a place on the ground, by eye height

    def carpet(self, area, up, spec, name, step=1.0, at=None):
        """a surface that follows the ground, `up` metres over it, with its edges. at: another height for each point (a street that is level across)"""
        at = at or self.level; out = []
        for g in polys(area):
            core = next((c for e in (.04, .02, .006) if not (c := g.buffer(-e, join_style=2)).is_empty), g)          # where the clay has a step at the edge of the surface, its own side counts, not the higher one beside it
            def z(x, y, core=core): q = Point(x, y); x, y = (x, y) if core.distance(q) < 1e-9 else nearest_points(core, q)[0].coords[0]; return at(x, y) + up
            out.append(mesh(tin(g, z, self.far - 4, step=step)))
        X = np.vstack([v[f] for v, f in out]); n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); flat = np.abs(n[:, 2]) > .3 * np.linalg.norm(n, axis=1)
        return B.mesh_object(name, X, np.where(flat[:, None, None], X[:, :, :2], np.stack([X[:, :, 0] + X[:, :, 1], X[:, :, 2]], 2)), np.zeros(len(X)), [stuff.make(spec)], col=B.collection("land"))

    def along(self, line, at=None):
        """the level beside an edge -> which side is the higher one (1 = left, -1 = right, 0 = no step there), and f(x, y): the level of that side for the points at the edge"""
        from scipy.ndimage import median_filter
        at = at or self.level; n = max(3, int(line.length / .5)); s = np.linspace(0, line.length, n); P = np.array([line.interpolate(v).coords[0][:2] for v in s]); d = np.gradient(P, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; N = np.c_[-d[:, 1], d[:, 0]]; l, r = (np.array([at(*q) for q in P + N * o]) for o in (.12, -.12)); k = float(np.median(l - r)); side = 0 if abs(k) < .015 else 1 if k > 0 else -1
        h = median_filter(l if side > 0 else r if side < 0 else (l + r) / 2, 3, mode="nearest"); return side, lambda x, y: float(np.interp(line.project(Point(x, y)), s, h))

    def kerb(self, line, up=.008, wide=.15, name="kerb", within=None, spec=None, at=None):
        """a row of kerb stones along the edge of a street or a lawn, let into the ground: the clay says how high the ground is, a kerb never stands higher than it (up: at most 1 cm). Where the clay has a step the stones lie on its higher side, and the step stays as it is"""
        from shapely.ops import linemerge
        L = [l for l in getattr(line, "geoms", [line]) if l.geom_type == "LineString"]; L = linemerge(L) if len(L) > 1 else L[0] if L else line
        for l in [substring(l, a * l.length / k, (a + 1) * l.length / k) for q in getattr(L, "geoms", [L]) if q.geom_type == "LineString" for l in straight(q) if l.length > .4 for k in [max(1, round(l.length / 4))] for a in range(k)]:          # in pieces: which side is the higher one changes along a street
            side, f = self.along(l, at); a = l.buffer(wide / 2, cap_style=2, join_style=2) if not side else l.buffer(side * wide, single_sided=True, join_style=2) | l.buffer(.004, cap_style=2)          # 4 mm over the edge: the face of the step is stone too, not in patches
            a = a if within is None else a & within; a.is_empty or self.carpet(a, min(up, .01), spec or KERB, name, .8, f if side else at)

    def wear(self, axis, lanes=(-1.7, 1.7), within=None, seed=2, every=13.0, at=None):
        """what years of use leave on a street: two darker, smoother tracks in each lane, soft on all sides, and a manhole here and there. axis: its middle line; lanes: metres to its left; within: the asphalt"""
        at = at or self.level; r = np.random.default_rng(seed); T, uv, pc = [], [], []; n = max(2, int(axis.length)); s = np.linspace(0, axis.length, n); P = np.array([axis.interpolate(v).coords[0][:2] for v in s]); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; N = np.c_[-d[:, 1], d[:, 0]]; ok = (lambda p: True) if within is None else (lambda p, w=within.buffer(-.2): w.contains(Point(p)))
        for l in lanes:
            for o in (l - .76, l + .76):
                A, C = P + N * (o - .46), P + N * (o + .46); za, zc = ([at(*q) + .005 for q in Q] for Q in (A, C)); free = np.array([ok(a) and ok(c) for a, c in zip(A, C)]); shut = np.nonzero(~free)[0]; k_ = np.arange(n); end = np.minimum(np.abs(k_[:, None] - shut).min(1) if len(shut) else 99, np.minimum(k_, n - 1 - k_)) * (s[1] - s[0]); w = np.clip((end - 1) / 9, 0, 1); w = w * w * (3 - 2 * w)          # it runs out over nine metres
                for i in range(n - 1):
                    if free[i] and free[i + 1]: a, b, c, e = (*A[i], za[i]), (*A[i + 1], za[i + 1]), (*C[i + 1], zc[i + 1]), (*C[i], zc[i]); T += [(a, b, c), (a, c, e)]; uv += [((s[i] + 9 * o, 0), (s[i + 1] + 9 * o, 0), (s[i + 1] + 9 * o, 1)), ((s[i] + 9 * o, 0), (s[i + 1] + 9 * o, 1), (s[i] + 9 * o, 1))]; pc += [(w[i], 0), (w[i + 1], 0), (w[i + 1], 0), (w[i], 0), (w[i + 1], 0), (w[i], 0)]
        if T: o = B.mesh_object("wheel tracks", np.array(T), np.array(uv), np.zeros(len(T)), [stuff.make(dict(kind="track"))], col=B.collection("land")); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); o.visible_shadow = False
        k = r.uniform(2, 6)
        while k < axis.length - 3:
            i = min(int(k / axis.length * (n - 1)), n - 1); l = lanes[int(r.integers(len(lanes)))]; p = P[i] + N[i] * (l + r.uniform(-.5, .5))
            if ok(p) and r.random() < .5:
                    q = Point(p); self.carpet(q.buffer(.38) - q.buffer(.30), .004, dict(kind="render", colour="#77746d", weather=1.5), "frame of a manhole", .8, at); self.carpet(q.buffer(.30), .002, dict(kind="tiles", size=[.075, .075], stone="concrete_floor_01", to="#57534d", much=.8, gloss=.35, joint=.014, grout="#2c2a27", differ=.05), "manhole", .8, at)
            k += every * r.uniform(.6, 1.5)

    def drape(self, o):
        """plants scattered on a level field come down on the slope"""
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, 2] += [self.level(x, y) for x, y in v[:, :2]]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); return o


LAID = ("streets", "street", "land beside", "land behind", "pavement", "kerb", "lines on", "wheel", "manhole", "frame of a", "soil", "gravel", "ways", "lines of the ways", "scrap", "border")          # what the kit lays on the ground: a name begins with one of these


def covered(world, most=.012, step=.22, say=print):
    """the ground of the clay is the truth: does anything laid on it hide a face of the plot that looks up or sideways (a step, a kerb, the foot of a wall, the mouth of a ramp)? Points on all those faces, and what lies over each -> [(part, what, points, deepest in m, where)]"""
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    def soup(L): V = np.vstack(L); return BVHTree.FromPolygons(V.reshape(-1, 3).tolist(), np.arange(len(V) * 3).reshape(-1, 3).tolist(), all_triangles=True)
    own, X = [], []
    for c in ("land", "garden"):
        for o in (bpy.data.collections[c].objects if c in bpy.data.collections else ()):
            if o.type == "MESH" and o.name.startswith(LAID) and not o.modifiers and len(o.data.polygons) and "lavender" not in o.name and "balls" not in o.name and "shrubs" not in o.name:
                o.data.calc_loop_triangles(); v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); f = np.empty(len(o.data.loop_triangles) * 3, int); o.data.loop_triangles.foreach_get("vertices", f); X.append(v.reshape(-1, 3)[f].reshape(-1, 3, 3)); own += [o.name.split(".")[0]] * len(X[-1])
    P = [p for p in world.parts if p.group == "site" and p.kind not in ("plant", "water")]; M = [(lambda v, f: v[f])(*mesh(p.solid)) for p in P]
    if not X: return []
    over, earth, up, bad = soup(X), soup([m for m, p in zip(M, P) if p.kind in ("ground", "paving", "stair", "wall")]), Vector((0, 0, 1)), {}; E = np.vstack(M).reshape(-1, 3); (a0, b0), (a1, b1) = E[:, :2].min(0) + .02, E[:, :2].max(0) - .02; g = np.random.default_rng(1); x0, y0 = np.vstack(X)[:, :, :2].min((0, 1)); x1, y1 = np.vstack(X)[:, :, :2].max((0, 1))
    for p, t in zip(P, M):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1) / 2; ok = (a > 1e-7) & (n[:, 2] > -.02 * a); t, n, a = t[ok], n[ok] / (2 * a[ok])[:, None], a[ok]
        if not len(t): continue
        i = g.choice(len(t), min(160000, max(300, int(a.sum() / step ** 2))), p=a / a.sum()); r = g.random((len(i), 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]; q = t[i, 0] + r[:, :1] * (t[i, 1] - t[i, 0]) + r[:, 1:] * (t[i, 2] - t[i, 0]) + n[i] * np.where(n[i][:, 2:] < .5, .010, .004)          # a skin of less than a centimetre on an upright face hides nothing
        for s in q[(q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1) & (q[:, 0] > a0) & (q[:, 0] < a1) & (q[:, 1] > b0) & (q[:, 1] < b1)]:          # not the cut edge of the block of earth
            h = over.ray_cast(Vector(s), up, .8)
            if h[0] is None or h[3] < most or (e := earth.ray_cast(Vector(s), up, 30))[0] is not None and e[3] < 25: continue          # nothing over it, or it lies in the earth of the clay itself
            if any(over.ray_cast(Vector((s[0] + u, s[1] + v, s[2])), up, .8)[0] is None for u, v in ((.011, 0), (-.011, 0), (0, .011), (0, -.011))): continue          # a skin of some millimetres on the face of a step
            k = (p.name, own[h[2]]); b = bad.setdefault(k, [0, 0.0, None]); b[0] += 1
            if h[3] > b[1]: b[1], b[2] = h[3], tuple(np.round(s, 2).tolist())
    out = sorted(((*k, *b) for k, b in bad.items()), key=lambda b: -b[2]); say(f"ground: {'nothing laid on it hides the clay' if not out else ''}"); [say(f"  !! {what} lies over {part}: {n} points, up to {d * 100:.1f} cm, at {w}") for part, what, n, d, w in out]; return out
