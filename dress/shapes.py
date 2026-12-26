"""Shapes for things we make ourselves. Every maker works in the frame of the thing: x to the right, front towards -y, z up from the floor, metres. Each mesh gets the map "m" in metres, wood grain along x of the map."""
from __future__ import annotations
import contextlib, math
import numpy as np
import bpy, bmesh, mathutils
from shapely.geometry import Polygon
from . import stuff


class Group:
    """the pieces of one thing. put(): placed in the room; everything is parented to one empty"""
    def __init__(self, name, col=None):
        from .build import collection
        self.name, self.col, self.obs, self.heap = name, col or collection("furniture"), [], None; self.rng = np.random.default_rng(abs(hash(name)) % 2 ** 32 if False else sum(map(ord, name)) * 7919)

    def add(self, V, F, mat, grain=None, smooth=35, uv=None, round_=0.0, at=(0, 0, 0), turn=0.0, tag=None, seg=2):
        """one piece. grain: axis 0/1/2 the grain runs along (longest side if None); round_: radius of its edges"""
        if self.heap is not None and not round_ and not turn and tag is None: self.heap.setdefault((str(mat), smooth, uv is None), []).append((np.asarray(V, float) + np.asarray(at, float), F, mat, uv)); return None
        me = bpy.data.meshes.new(self.name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.update()
        if round_ > 0:
            bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); e = [q for q in bm.edges if q.is_manifold and q.calc_face_angle(0) > .5]; bmesh.ops.bevel(bm, geom=e, offset=round_, segments=seg, profile=.5, affect="EDGES", clamp_overlap=True); bm.to_mesh(me); bm.free()
        self._map(me, grain, uv if round_ == 0 else None); m = stuff.make(mat) if isinstance(mat, dict) else mat; me.materials.append(m)
        if smooth: me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(smooth))
        o = bpy.data.objects.new(self.name, me); self.col.objects.link(o); o.location = at; o.rotation_euler = (0, 0, turn); self.obs.append(o)
        if tag: o["tag"] = tag
        return o

    @contextlib.contextmanager
    def one(self):
        """what is made in here becomes one object for each material: sixty windows have ten thousand curtain rings and hooks"""
        self.heap = {}
        try: yield self
        finally: h, self.heap = self.heap, None
        for (_, smooth, plain), P in h.items():
            n = np.cumsum([0] + [len(p[0]) for p in P]); self.add(np.vstack([p[0] for p in P]), [tuple(i + k for i in f) for p, k in zip(P, n) for f in p[1]], P[0][2], smooth=smooth, uv=None if plain else np.vstack([np.asarray(p[3], float) for p in P]))

    def _map(self, me, grain, uv):
        n = len(me.loops); lay = me.uv_layers.new(name="m")
        if uv is not None: lay.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
        else:
            co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); li = np.empty(n, int); me.loops.foreach_get("vertex_index", li); nn = np.empty(len(me.polygons) * 3); me.polygons.foreach_get("normal", nn); nn = np.abs(nn.reshape(-1, 3)); tot = np.empty(len(me.polygons), int); me.polygons.foreach_get("loop_total", tot); k = np.repeat(nn.argmax(1), tot); P = co[li]; g = int(np.ptp(co, axis=0).argmax()) if grain is None else grain; out = np.zeros((n, 2))
            for a in range(3):
                q = [b for b in range(3) if b != a]; q = [g] + [b for b in q if b != g] if g in q else q; i = k == a; out[i] = P[i][:, q[:2]]
            lay.data.foreach_set("uv", out.astype(np.float32).ravel())
        r = self.rng.random(2); me.uv_layers.new(name="piece").data.foreach_set("uv", np.tile(r.astype(np.float32), n))

    def block(self, lo, hi, mat, r=.002, grain=None, **k):
        """a board or box between two corners"""
        (x0, y0, z0), (x1, y1, z1) = lo, hi; V = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]; return self.add(V, [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)], mat, grain, round_=min(r, .45 * min(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))), **k)

    def plate(self, poly, z0, z1, mat, r=.0015, grain=0, up="z", **k):
        """any flat outline with its holes (shapely) as a board of even thickness with a small round at its edges: worktops, cutting boards. up="y": it stands, the outline is seen from the front, z0 and z1 are its front and back"""
        from .tags import _tri
        V, F = [], []; put = (lambda p, z: (float(p[0]), float(p[1]), z)) if up == "z" else (lambda p, z: (float(p[0]), z, float(p[1]))); ccw = lambda c: c if (c[1] - c[0])[0] * (c[2] - c[0])[1] > (c[1] - c[0])[1] * (c[2] - c[0])[0] else c[::-1]; e = 1 if up == "z" else -1
        steps = [(r, z0), (r * .3, z0 + r * .3), (0, z0 + r), (0, z1 - r), (r * .3, z1 - r * .3), (r, z1)] if r else [(0, z0), (0, z1)]; caps = []
        for q in getattr(poly, "geoms", [poly]):
            R = []
            for c, hole in [(q.exterior, False)] + [(c, True) for c in q.interiors]:
                P = np.asarray(c.coords)[:-1]; P = P if c.is_ccw != hole else P[::-1]; n = len(P); a = P - np.roll(P, 1, 0); a /= np.maximum(np.linalg.norm(a, axis=1), 1e-12)[:, None]; b = np.roll(a, -1, 0); m, l = np.c_[a[:, 1], -a[:, 0]], np.c_[b[:, 1], -b[:, 0]]; m = (m + l) / np.maximum(1 + (m * l).sum(1), .3)[:, None]; K = len(V)          # m: outwards, longer at corners
                for d, z in steps: V += [put(p, z) for p in P - m * d]
                F += [tuple((K + j * n + i, K + j * n + (i + 1) % n, K + (j + 1) * n + (i + 1) % n, K + (j + 1) * n + i)[::e]) for j in range(len(steps) - 1) for i in range(n)]; R.append(P - m * r)
            for c in _tri(Polygon(R[0], R[1:])):
                for z, s in ((z0, -1), (z1, 1)): K = len(V); V += [put(p, z) for p in ccw(c)[::s * e]]; F.append((K, K + 1, K + 2))
        o = self.add(V, F, mat, grain, smooth=k.pop("smooth", 40), **k); return o

    def lathe(self, prof, mat, at=(0, 0, 0), n=64, smooth=40, caps=True, along=False, **k):
        """a turned shape: prof = [(radius, height)] from below. caps=False: open at both ends (a paper lantern). along: the grain of the wood runs up the rod, not round it"""
        V, F, uv = [], [], []; L = np.r_[0, np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(prof, prof[1:])])]
        for r, z in prof: V += [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
        for j in range(len(prof) - 1):
            ra = max(prof[j][0], prof[j + 1][0])
            for i in range(n): b = (i + 1) % n; F.append((j * n + i, j * n + b, j * n + n + b, j * n + n + i)); u0, u1 = 2 * math.pi * ra * i / n, 2 * math.pi * ra * (i + 1) / n; uv += [(u0, L[j]), (u1, L[j]), (u1, L[j + 1]), (u0, L[j + 1])]
        for j, up in ((0, False), (len(prof) - 1, True)):
            if caps and tuple(prof[0]) != tuple(prof[-1]) and prof[j][0] > 1e-4: c = [j * n + i for i in range(n)]; F.append(c if up else c[::-1]); uv += [(V[i][0], V[i][1]) for i in F[-1]]
        if along: uv = [(b, a) for a, b in uv]
        return self.add(V, F, mat, smooth=smooth, uv=uv, at=at, **k)

    def tube(self, path, r, mat, n=16, closed=False, smooth=50, soft=0, **k):
        """a round bar along points; soft: how many times its corners are rounded"""
        P = np.asarray(path, float)
        for _ in range(soft): Q = [P[0]]; [Q.extend((.75 * a + .25 * b, .25 * a + .75 * b)) for a, b in zip(P, P[1:])]; Q.append(P[-1]); P = np.array(Q)
        T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]; u = np.cross(T[0], [0, 0, 1.0]); u = u if np.linalg.norm(u) > .1 else np.cross(T[0], [1.0, 0, 0]); u /= np.linalg.norm(u); V, F, uv = [], [], []; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; R = np.broadcast_to(r, len(P))
        for p, t, q in zip(P, T, R): u = u - (u @ t) * t; u /= np.linalg.norm(u); v = np.cross(t, u); V += [p + q * (math.cos(2 * math.pi * i / n) * u + math.sin(2 * math.pi * i / n) * v) for i in range(n)]
        m = len(P)
        for j in range(m - 1):
            for i in range(n): b = (i + 1) % n; F.append((j * n + i, j * n + b, j * n + n + b, j * n + n + i)); c = 2 * math.pi * R[j] / n; uv += [(L[j], i * c), (L[j], i * c + c), (L[j + 1], i * c + c), (L[j + 1], i * c)]
        F += [list(range(n))[::-1], [(m - 1) * n + i for i in range(n)]]; uv += [(0, 0)] * (2 * n); return self.add(V, F, mat, smooth=smooth, uv=uv, **k)

    def loft(self, rings, mat, caps=(True, True), smooth=45, **k):
        """outlines with the same number of points, one over the other"""
        n = len(rings[0]); V = [tuple(p) for r in rings for p in r]; F = [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in range(len(rings) - 1) for i in range(n)]
        if caps[0]: F.append(list(range(n))[::-1])
        if caps[1]: F.append([(len(rings) - 1) * n + i for i in range(n)])
        return self.add(V, F, mat, smooth=smooth, **k)

    def sheet(self, X, uv, mat, smooth=80, **k):
        """a cloth or panel given as a grid of points"""
        a, b = X.shape[:2]; F = [(i * b + j, i * b + j + 1, i * b + b + j + 1, i * b + b + j) for i in range(a - 1) for j in range(b - 1)]; U = uv.reshape(-1, 2); return self.add(X.reshape(-1, 3), F, mat, smooth=smooth, uv=[U[i] for f in F for i in f], **k)

    def take(self, obs):
        """pieces from the library"""
        self.obs += obs; return obs

    def put(self, x, y, z, turn=0.0, flip=False):
        """stands the thing in the world: turn in radians"""
        e = bpy.data.objects.new(self.name + " .", None); e.empty_display_size = .1; self.col.objects.link(e); e.location = (x, y, z); e.rotation_euler = (0, 0, turn); e.scale = (-1, 1, 1) if flip else (1, 1, 1); self.root = e
        for o in self.obs:
            if o.parent is None: o.parent = e
        return self


def outline(w, d, r=.1, n=8, p=None):
    """a rectangle with round corners (or, with p, a superellipse) as points, against the clock"""
    if p: t = np.linspace(0, 2 * math.pi, 8 * n, endpoint=False); c, s = np.cos(t), np.sin(t); return np.c_[w / 2 * np.sign(c) * np.abs(c) ** (2 / p), d / 2 * np.sign(s) * np.abs(s) ** (2 / p)]
    r = min(r, w / 2 - 1e-4, d / 2 - 1e-4); out = []
    for cx, cy, a in ((w / 2 - r, d / 2 - r, 0), (-w / 2 + r, d / 2 - r, 90), (-w / 2 + r, -d / 2 + r, 180), (w / 2 - r, -d / 2 + r, 270)): out += [(cx + r * math.cos(math.radians(a + 90 * k / n)), cy + r * math.sin(math.radians(a + 90 * k / n))) for k in range(n + 1)]
    return np.array(out)


def ring(o, z, s=1.0, dx=0.0, dy=0.0):
    o = np.asarray(o) * (np.array(s) if np.ndim(s) else s); return np.c_[o[:, 0] + dx, o[:, 1] + dy, np.full(len(o), z)]


def pebble(o, z0, z1, r):
    """rings for a slab with round edges"""
    w = np.ptp(o, axis=0); f = lambda k: 1 - 2 * r * (1 - math.sin(k)) / w; g = lambda k: r * (1 - math.cos(k)); K = np.linspace(0, math.pi / 2, 5)
    return [ring(o, z0 + r - r * math.sin(math.pi / 2 - k), f(k)) for k in K[:-1]] + [ring(o, z0 + r), ring(o, z1 - r)] + [ring(o, z1 - r + r * math.sin(k), f(math.pi / 2 - k)) for k in K[1:]]


def _skin(t):
    """the Principled shader one sees: the one that leads to the output; some library models keep others beside it"""
    o = next((q for q in t.nodes if q.type == "OUTPUT_MATERIAL" and q.is_active_output and q.inputs[0].is_linked), None); todo = [o.inputs[0].links[0].from_node] if o else []; seen = []
    while todo:
        q = todo.pop(0); seen.append(q)
        if q.type == "BSDF_PRINCIPLED": return q
        todo += [l.from_node for i in q.inputs if i.type == "SHADER" for l in i.links if l.from_node not in seen]
    return next((q for q in t.nodes if q.type == "BSDF_PRINCIPLED"), None)


def dye(obs, rules, height=None):
    """gives a library model new colours without losing its weave, seams and shadows. rules: [{colour, over, under (heights in m), sat (only parts with at least this much colour), grey (only parts with less), wood/cloth, relief (strength of its normal map) ..}] first match wins"""
    mats = {m for o in obs if o.type == "MESH" for m in o.data.materials if m}
    for m in mats:
        if m.get("dyed"): continue
        m["dyed"] = 1; n = stuff.Net.__new__(stuff.Net); n.t = m.node_tree; b = _skin(m.node_tree)
        if b is None: continue
        s = b.inputs["Base Color"]; src = s.links[0].from_socket if s.is_linked else None
        if src is None: src = n.node("ShaderNodeRGB"); src.default_value = s.default_value
        grey = n.t.nodes.new("ShaderNodeRGBToBW"); n.t.links.new(src, grey.inputs[0]); z = n.node("ShaderNodeAttribute", 2, at=dict(attribute_name="up")); hsv = n.t.nodes.new("ShaderNodeSeparateColor"); hsv.mode = "HSV"; n.t.links.new(src, hsv.inputs[0]); c = src; q = b.inputs["Metallic"]; met0 = met = q.links[0].from_socket if q.is_linked else q.default_value
        for r in reversed(rules):
            f = 1.0
            if "over" in r: f = n.mul(f, n.math("GREATER_THAN", z, r["over"]))
            if "under" in r: f = n.mul(f, n.math("LESS_THAN", z, r["under"]))
            if "sat" in r: f = n.mul(f, n.step(hsv.outputs[1], r["sat"] - .06, r["sat"] + .06))
            if "hue" in r: f = n.mul(f, n.mul(n.math("GREATER_THAN", hsv.outputs[0], r["hue"][0]), n.math("LESS_THAN", hsv.outputs[0], r["hue"][1])))
            if "grey" in r: f = n.mul(f, n.step(hsv.outputs[1], r["grey"] - .06, r["grey"] + .06, 1.0, 0.0))
            rel = n.div(grey.outputs[0], max(stuff.mean(src, r.get("sat"), r.get("grey")), .01)); k = n.math("POWER", n.math("MAXIMUM", rel, .02), r.get("depth", .8)); q = n.t.nodes.new("ShaderNodeCombineColor"); [n.put(q, i, n.mul(k, stuff.rgb(r["colour"])[i])) for i in range(3)]; c = n.mix(f, c, q.outputs[0]); met = n.add(n.mul(met, n.sub(1.0, f)), n.mul(f, 0.0 if r.get("cloth", True) else met0))          # some velvets of the library are stored as metal: a dyed cloth is none
        n.t.links.new(c, s); n.put(b, "Metallic", met)
        for q in n.t.nodes:
            if q.type == "NORMAL_MAP" and any("relief" in r for r in rules): q.inputs["Strength"].default_value = min(r["relief"] for r in rules if "relief" in r)          # the brushed nap of a dark velvet looks like stains on a light cloth
        if any(r.get("cloth", True) for r in rules): b.inputs["Sheen Weight"].default_value = .15; b.inputs["Sheen Roughness"].default_value = .4
