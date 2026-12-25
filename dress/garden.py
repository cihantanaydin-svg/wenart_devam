"""What stands around the building, the same in every style: lawn, trees where the site plan draws them, hedges, beds, road, neighbours, the far edge of the land. Nothing here is part of the building."""
from __future__ import annotations
import math
import numpy as np
import bpy, mathutils
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely import contains_xy, points
from . import assets as A, stuff
from .build import collection, mesh_object


def _raw(name, V, F, mats, slot=None, uv=None, smooth=False, col=None):
    """a mesh with shared corners"""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in F]); [me.materials.append(m) for m in mats]
    if slot is not None: me.polygons.foreach_set("material_index", np.asarray(slot, np.int32))
    if uv is not None: me.uv_layers.new(name="m").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if smooth: me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update(); o = bpy.data.objects.new(name, me); (col or bpy.context.scene.collection).objects.link(o); return o


def store(name):
    """a collection that is not rendered itself, only its copies are"""
    c = bpy.data.collections.get(name)
    if c is None: c = bpy.data.collections.new(name)
    return c


def copies(src, P, col, name):
    """light copies of a mesh or a collection. P: rows of x, y, z, turn, size"""
    out = []
    for k, (x, y, z, a, s) in enumerate(P):
        o = bpy.data.objects.new(f"{name} {k}", src if isinstance(src, bpy.types.Mesh) else None)
        if isinstance(src, bpy.types.Collection): o.instance_type = "COLLECTION"; o.instance_collection = src
        o.location = (x, y, z); o.rotation_euler = (0, 0, a); o.scale = (s, s, s) if np.isscalar(s) else s; col.objects.link(o); out.append(o)
    return out


def scatter(name, src, P, col=None):
    """many thousand copies on one point cloud (geometry nodes): light in memory. src: list of meshes; P: rows of x, y, z, turn, size, tilt, which"""
    P = np.asarray(P, float); me = bpy.data.meshes.new(name); me.vertices.add(len(P)); me.vertices.foreach_set("co", P[:, :3].astype(np.float32).ravel()); me.update()
    for a, k in (("turn", 3), ("size", 4), ("tilt", 5)): me.attributes.new(a, "FLOAT", "POINT").data.foreach_set("value", P[:, k].astype(np.float32))
    me.attributes.new("which", "INT", "POINT").data.foreach_set("value", P[:, 6].astype(np.int32)); ob = bpy.data.objects.new(name, me); (col or collection("garden")).objects.link(ob); c = store(name + " kinds")
    for i, m in enumerate(src): o = bpy.data.objects.new(f"{name} kind {i:02d}", m); c.objects.link(o)
    t = bpy.data.node_groups.new(name, "GeometryNodeTree"); t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = t.nodes.new; i, o, inst, info = N("NodeGroupInput"), N("NodeGroupOutput"), N("GeometryNodeInstanceOnPoints"), N("GeometryNodeCollectionInfo"); info.inputs["Collection"].default_value = c; info.inputs["Separate Children"].default_value = True; info.inputs["Reset Children"].default_value = True
    at = {}
    for a, ty in (("turn", "FLOAT"), ("size", "FLOAT"), ("tilt", "FLOAT"), ("which", "INT")): q = N("GeometryNodeInputNamedAttribute"); q.data_type = ty; q.inputs[0].default_value = a; at[a] = next(s for s in q.outputs if s.enabled and s.name == "Attribute")
    xyz = N("ShaderNodeCombineXYZ"); L = t.links.new; L(at["tilt"], xyz.inputs[0]); L(at["turn"], xyz.inputs[2]); L(i.outputs[0], inst.inputs["Points"]); L(info.outputs[0], inst.inputs["Instance"]); inst.inputs["Pick Instance"].default_value = True; L(at["which"], inst.inputs["Instance Index"]); L(xyz.outputs[0], inst.inputs["Rotation"]); L(at["size"], inst.inputs["Scale"]); L(inst.outputs[0], o.inputs[0])
    m = ob.modifiers.new("scatter", "NODES"); m.node_group = t; return ob


# ------------------------------------------------------------------ lawn
def leaf(n, k):
    """a living leaf or blade: light shines through it"""
    r = n.node("ShaderNodeObjectInfo", "Random"); u, v = n.uv(); c = n.mix(n.step(v, 0.0, 1.0), k["foot"], k["tip"]); w = n.uv("piece"); c = n.mix(n.mul(n.step(w[0], .86, .95), k.get("dry", .7)), c, k.get("straw", "#a59a5a")); q = n.split(n.node("ShaderNodeNewGeometry", 0)); q = n.xy(q[0], q[1]); a = n.noise(q, .32, 3.0, .6); b = n.noise(q, 1.7, 2.0)
    c = n.tone(c, n.add(1.12, n.mul(a, -.35 * k.get("patch", 1.0))), n.mul(n.add(.72, n.mul(w[1], .5)), n.add(1 - .28 * k.get("patch", 1.0), n.mul(n.add(n.mul(a, .7), n.mul(b, .3)), .56 * k.get("patch", 1.0)))), n.add(.488, n.mul(n.add(r, a), .012)))
    d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", c); n.put(d, "Roughness", .42); n.put(d, "Specular IOR Level", .35); t = n.node("ShaderNodeBsdfTranslucent", Color=n.tone(c, 1.15, 1.25)); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, .38); n.put(m, 1, d.outputs[0]); n.put(m, 2, t); n.close(m.outputs[0])


stuff.KINDS["leaf"] = leaf
GRASS = dict(kind="leaf", foot="#5a6a34", tip="#8ea455", dry=.6)


def tuft(seed, n=420, size=.30, high=.045, mat=None):
    """a hand of mown lawn"""
    g = np.random.default_rng(seed); V, F, uv, pc = [], [], [], []
    for _ in range(n):
        x, y = g.uniform(-size / 2, size / 2, 2); a = g.uniform(0, 2 * np.pi); h = high * g.uniform(.55, 1.15); lean = h * g.uniform(.15, .95); b = a + g.normal(0, .8); w = g.uniform(.0011, .0021); d = np.array([math.cos(a), math.sin(a), 0]) * w; l = np.array([math.cos(b), math.sin(b), 0]) * lean; k = len(V); q = g.random(2)
        for t, z in ((0, 1.0), (.5, .85), (1, 0)):
            c = np.array([x, y, 0]) + l * t ** 2 + np.array([0, 0, h * (t - .12 * t * t)]); V += [c - d * z, c + d * z] if z else [c]
        F += [(k, k + 1, k + 3, k + 2), (k + 2, k + 3, k + 4)]; uv += [(0, 0), (1, 0), (1, .5), (0, .5), (0, .5), (1, .5), (.5, 1)]; pc += [q] * 7
    o = _raw(f"tuft {seed}", V, F, [mat or stuff.make(GRASS)], uv=uv, smooth=True); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def lawn(area, z=0.0, eyes=None, near=34.0, step=.17, seed=1, high=.045, mat=None):
    """real blades up to `near` metres from the camera, thinner behind; farther away the ground texture does it"""
    g = np.random.default_rng(seed); x0, y0, x1, y1 = area.bounds; X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)); P = np.c_[X.ravel(), Y.ravel()] + g.uniform(-step * .6, step * .6, (X.size, 2)); P = P[contains_xy(area.buffer(-.13), P[:, 0], P[:, 1])]
    if eyes is not None: d = np.min([np.hypot(*(P - np.asarray(e)[:2]).T) for e in eyes], axis=0); P = P[(d < near) & (g.random(len(P)) < np.clip(1.6 - d / near * 1.2, .25, 1))]
    n = len(P); wave = .5 + .5 * np.sin(P[:, 0] * .9 + 1.7 * np.sin(P[:, 1] * .55)) * np.cos(P[:, 1] * .7)
    return scatter("lawn", [tuft(s, high=high, mat=mat) for s in range(6)], np.c_[P, np.full(n, z), g.uniform(0, 6.28, n), g.uniform(.85, 1.15, n) * (.9 + .25 * wave), np.zeros(n), g.integers(0, 6, n)])


# ------------------------------------------------------------------ trees and shrubs
def plant(id, res="2k", part=None):
    """a plant of the library as a collection standing on the origin -> (collection, size). part: only the pieces whose name holds this word (a file may hold several plants side by side)"""
    name = f"plant {id} {part or ''}"; c = bpy.data.collections.get(name)
    if c: return c, list(c["size"])
    path = A.haven(id, res); old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in old]; bpy.context.view_layer.update(); keep = [o for o in new if o.type == "MESH" and (part is None or part in o.name)]
    P = np.array([o.matrix_world @ mathutils.Vector(q) for o in keep for q in o.bound_box]); lo, hi = P.min(0), P.max(0); M = mathutils.Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])); c = bpy.data.collections.new(name)
    for o in keep: w = M @ o.matrix_world; o.parent = None; o.matrix_world = w; [q.objects.unlink(o) for q in list(o.users_collection)]; c.objects.link(o)
    for o in new:
        if o not in keep: bpy.data.objects.remove(o)
    for o in keep:
        for m in o.data.materials: _green(m)
    c["size"] = [float(v) for v in hi - lo]; return c, list(c["size"])


def _green(m):
    """leaves let light through; bark is no metal"""
    if m is None or m.get("green"): return
    m["green"] = 1; t = m.node_tree; b = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None: return
    for l in list(b.inputs["Metallic"].links): t.links.remove(l)
    b.inputs["Metallic"].default_value = 0; b.inputs["Specular IOR Level"].default_value = .3; name = m.name.lower()
    if b.inputs["Alpha"].is_linked and not any(w in name for w in ("bark", "trunk", "branch", "pot")):
        src = stuff.photo_of(b.inputs["Base Color"].links[0].from_socket) if b.inputs["Base Color"].is_linked else None; src and t.links.new(src, b.inputs["Base Color"]); out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); tr = t.nodes.new("ShaderNodeBsdfTranslucent"); mx = t.nodes.new("ShaderNodeMixShader"); tp = t.nodes.new("ShaderNodeBsdfTransparent"); a = t.nodes.new("ShaderNodeMixShader"); al = b.inputs["Alpha"].links[0].from_socket
        t.links.remove(b.inputs["Alpha"].links[0]); b.inputs["Alpha"].default_value = 1
        if src and stuff.mean(src) < .17: q_ = t.nodes.new("ShaderNodeHueSaturation"); q_.inputs["Value"].default_value = min(4.0, .17 / max(stuff.mean(src), .01)); q_.inputs["Saturation"].default_value = .95; t.links.new(src, q_.inputs["Color"]); src = q_.outputs[0]; t.links.new(src, b.inputs["Base Color"])          # some library leaves are darker than any leaf in the sun
        if src: h = t.nodes.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = 1.1; h.inputs["Value"].default_value = 1.35; t.links.new(src, h.inputs["Color"]); t.links.new(h.outputs[0], tr.inputs[0])
        mx.inputs[0].default_value = .45; t.links.new(b.outputs[0], mx.inputs[1]); t.links.new(tr.outputs[0], mx.inputs[2]); t.links.new(al, a.inputs[0]); t.links.new(tp.outputs[0], a.inputs[1]); t.links.new(mx.outputs[0], a.inputs[2]); t.links.new(a.outputs[0], out.inputs[0])


def frond(seed, long=1.9, n=46):
    """a palm leaf: arched rib, leaflets on both sides that hang a little"""
    g = np.random.default_rng(seed); V, F, uv, pc = [], [], [], []; t = np.linspace(0, 1, 13); rib = np.c_[long * (t - .12 * t ** 3), np.zeros(13), long * (.42 * t - .78 * t ** 2.2)]; at = lambda s: np.array([np.interp(s, t, rib[:, k]) for k in range(3)])
    for i in range(12):
        r0, r1 = .016 * (1 - t[i] * .85), .016 * (1 - t[i + 1] * .85); k = len(V); V += [rib[i] + (0, r0, 0), rib[i] + (0, -r0, 0), rib[i] + (0, 0, r0), rib[i + 1] + (0, r1, 0), rib[i + 1] + (0, -r1, 0), rib[i + 1] + (0, 0, r1)]; F += [(k, k + 2, k + 5, k + 3), (k + 2, k + 1, k + 4, k + 5), (k + 1, k, k + 3, k + 4)]; uv += [(0, .9)] * 12; pc += [(.3, .7)] * 12
    for j in range(n):
        s = .14 + .85 * (j / (n - 1)); p = at(s); d = at(min(s + .02, 1)) - at(s - .02); d /= np.linalg.norm(d); l = long * .27 * math.sin(math.pi * (.10 + .86 * s)) ** .8 * g.uniform(.88, 1.08); q = g.random(2)
        for side in (-1, 1):
            u = d * .62 + np.array([0, side * .80, .16 + g.normal(0, .06)]); u /= np.linalg.norm(u); w = np.cross(u, [0, 0, 1.0]); w = w / np.linalg.norm(w) * .013 * (1.1 - .3 * s); k = len(V)
            for f, z in ((0, .55), (.35, 1), (.72, .75), (1, 0)): c = p + u * l * f + np.array([0, 0, -.30 * l * f * f]); V += [c - w * z, c + w * z] if z else [c]
            F += [(k, k + 1, k + 3, k + 2), (k + 2, k + 3, k + 5, k + 4), (k + 4, k + 5, k + 6)]; uv += [(0, 0), (1, 0), (1, .35), (0, .35), (0, .35), (1, .35), (1, .72), (0, .72), (0, .72), (1, .72), (.5, 1)]; pc += [q] * 11
    o = _raw(f"frond {seed}", V, F, [stuff.make(dict(kind="leaf", foot="#4d5a2a", tip="#76883f", dry=.35))], uv=uv, smooth=False); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def palm(seed=0, high=4.45, crown=1.75):
    """a young date palm: ringed trunk with leaf stubs, forty leaves from upright to hanging"""
    name = f"palm {seed} {high:.1f}"; c = bpy.data.collections.get(name)
    if c: return c
    c = bpy.data.collections.new(name); g = np.random.default_rng(seed); n, m = 40, 90; V, F, uv = [], [], []
    for j in range(m + 1):
        z = high * j / m; r = (.17 + .05 * math.exp(-z * 3) + .035 * math.exp(-(high - z) * 2.5)) * (1 + .045 * ((j % 3) / 2 - .5))
        for i in range(n): a = 2 * math.pi * i / n; q = r * (1 + .03 * math.sin(7 * a + j * 1.3)); V.append((q * math.cos(a), q * math.sin(a), z))
    for j in range(m):
        for i in range(n): a, b = j * n + i, j * n + (i + 1) % n; F.append((a, b, b + n, a + n)); uv += [(i * .03, j * .05), (i * .03 + .03, j * .05), (i * .03 + .03, j * .05 + .05), (i * .03, j * .05 + .05)]
    o = _raw(name + " trunk", V, F, [stuff.make(dict(kind="photo", tex="palm_tree_bark", relief=1.6, val=.62, sat=.8))], uv=uv, smooth=True, col=c); L = [frond(s, crown * k) for s, k in ((1, 1.0), (2, 1.08), (3, .94), (4, 1.0))]
    for k in range(46):
        f = k / 45; up = math.radians(66 - 104 * f ** 1.15 + g.normal(0, 4)); a = k * 2.39996 + g.normal(0, .08); o = bpy.data.objects.new(f"{name} leaf {k}", L[k % 4]); o.rotation_euler = (g.normal(0, .15), -up, a); o.location = (.09 * math.cos(a), .09 * math.sin(a), high - .02 - .22 * f); s = 1.0 - .25 * abs(f - .55); o.scale = (s, s, s); c.objects.link(o)
    return c


def hedge(line, z, wide=.8, high=1.4, seed=0, mat=None):
    """a clipped hedge along a line: small leaves on a soft body"""
    g = np.random.default_rng(seed); n = int(line.length * (2 * high + wide) * 620); s = g.uniform(0, line.length, n); side = g.random(n); per = 2 * high + wide; q = side * per; P = []
    for a, b in zip(s, q):
        p = np.asarray(line.interpolate(a).coords[0]); d = np.asarray(line.interpolate(min(a + .1, line.length)).coords[0]) - np.asarray(line.interpolate(max(a - .1, 0)).coords[0]); d /= np.linalg.norm(d); m = np.array([-d[1], d[0]]); u, h = (-wide / 2, b) if b < high else (wide / 2, b - high) if b < 2 * high else (b - 2 * high - wide / 2, high); r = g.uniform(-.09, .03) + .03 * math.sin(a * 3.1 + h * 4); k = np.sign(u) if b < 2 * high else 0
        P.append((*(p + m * (u + k * r)), z + h + (r if b >= 2 * high else 0), g.uniform(0, 6.28), g.uniform(.7, 1.2), g.uniform(-.9, .9), g.integers(0, 4)))
    return scatter(f"hedge {seed}", [sprig(k, mat) for k in range(4)], P)


def sprig(seed, mat=None, n=9):
    g = np.random.default_rng(seed + 50); V, F, uv, pc = [], [], [], []
    for _ in range(n):
        c = g.normal(0, .022, 3); u = g.normal(0, 1, 3); u /= np.linalg.norm(u); w = np.cross(u, g.normal(0, 1, 3)); w /= np.linalg.norm(w); l, b = g.uniform(.022, .034), g.uniform(.008, .012); q_ = np.cross(u, w) * b * .35; k = len(V); V += [c, c + u * l * .32 + w * b * .85 + q_, c + u * l * .68 + w * b * .7 + q_, c + u * l, c + u * l * .68 - w * b * .7 + q_, c + u * l * .32 - w * b * .85 + q_]; F += [(k, k + 1, k + 2, k + 3), (k, k + 3, k + 4, k + 5)]; uv += [(.5, 0), (1, .3), (1, .7), (.5, 1), (.5, 0), (.5, 1), (0, .7), (0, .3)]; pc += [g.random(2)] * 8
    o = _raw(f"sprig {seed}", V, F, [mat or stuff.make(dict(kind="leaf", foot="#2f3f1b", tip="#54702e", dry=.1))], uv=uv); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


# ------------------------------------------------------------------ the land around
def ground_plane(z=-.02, r=900, hole=None, spec=None):
    from clay.solid import polys; from .tags import _tri
    g = box(-r, -r, r, r); g = g - hole if hole is not None else g; T = np.array([np.c_[t if np.cross(np.r_[t[1] - t[0], 0], np.r_[t[2] - t[0], 0])[2] > 0 else t[::-1], np.full(3, z)] for t in _tri(g)]); return mesh_object("far land", T, T[:, :, :2], np.zeros(len(T)), [stuff.make(spec or dict(kind="photo", tex="leafy_grass", dye="#7d8a4c", depth=.7))], col=collection("land"))


def house(at, size, floors=2, turn=0.0, seed=0, wall="#ddd6c9", roof="#8d5a45", lit=.3):
    """a finished, quiet neighbour: hip roof with eaves and gutter, windows with frames, sills and shutters, a plinth, a balcony, a chimney; some windows are lit in the evening"""
    g = np.random.default_rng(seed); w, d = size; h = 3.0 * floors + .35; c, s = math.cos(turn), math.sin(turn); z0 = at[2] if len(at) > 2 else 0; T, slot = [], []
    put = lambda p: (at[0] + p[0] * c - p[1] * s, at[1] + p[0] * s + p[1] * c, p[2] + z0)
    def quad(a, b, cc, dd, k): T.extend([(put(a), put(b), put(cc)), (put(a), put(cc), put(dd))]); slot.extend([k, k])
    def box_(lo, hi, k):
        (a, b, e), (a1, b1, e1) = lo, hi; P = [(a, b, e), (a1, b, e), (a1, b1, e), (a, b1, e), (a, b, e1), (a1, b, e1), (a1, b1, e1), (a, b1, e1)]; [quad(*(P[i] for i in f), k) for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
    shut = g.random() < .6
    def side(o, u, n, long, main):
        o, u, n = map(np.array, (o, u, n)); P = lambda a, z, t=0.0: tuple(np.r_[o + u * a - n * t, z]); m = max(1, int(long / 3.3)); gap = long / m
        def slab(a0, a1, e0, e1, t0, t1, k): A = [P(a0, e0, t0), P(a1, e0, t0), P(a1, e1, t0), P(a0, e1, t0), P(a0, e0, t1), P(a1, e0, t1), P(a1, e1, t1), P(a0, e1, t1)]; [quad(*(A[i] for i in f), k) for f in ((0, 1, 2, 3), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2))]
        for i in range(m):
            a0, a1 = gap * i, gap * (i + 1); q = min(float(g.choice([1.1, 1.4, 1.7])), gap * .5); b0, b1 = (a0 + a1 - q) / 2, (a0 + a1 + q) / 2; z = 0.0; quad(P(a0, 0), P(b0, 0), P(b0, h), P(a0, h), 0); quad(P(b1, 0), P(a1, 0), P(a1, h), P(b1, h), 0)
            for f in range(floors):
                door = main and (f > 0) and (i % 2 == 0); e0, e1 = 3.0 * f + (.1 if door else .95), 3.0 * f + 2.45; quad(P(b0, z), P(b1, z), P(b1, e0), P(b0, e0), 0); quad(P(b0, e0, .16), P(b1, e0, .16), P(b1, e1, .16), P(b0, e1, .16), 4 if g.random() < lit else 1); [quad(*x, 0) for x in ((P(b0, e0), P(b1, e0), P(b1, e0, .16), P(b0, e0, .16)), (P(b0, e1, .16), P(b1, e1, .16), P(b1, e1), P(b0, e1)), (P(b0, e0), P(b0, e0, .16), P(b0, e1, .16), P(b0, e1)), (P(b1, e0, .16), P(b1, e0), P(b1, e1), P(b1, e1, .16)))]
                [slab(x0, x1, y0, y1, .10, .155, 3) for x0, x1, y0, y1 in ((b0, b0 + .06, e0, e1), (b1 - .06, b1, e0, e1), (b0, b1, e0, e0 + .06), (b0, b1, e1 - .06, e1), ((b0 + b1) / 2 - .035, (b0 + b1) / 2 + .035, e0, e1))]; slab(b0 - .06, b1 + .06, e0 - .05, e0, -.05, .02, 3); z = e1
                if shut and not door: [slab(x, x + q / 2, e0, e1, -.045, -.005, 5) for x in (b0 - q / 2 - .02, b1 + .02)]
                if door: slab(b0 - .5, b1 + .5, 3.0 * f - .06, 3.0 * f + .10, -1.15, .0, 0); [slab(x, x + .02, 3.0 * f + .1, 3.0 * f + 1.05, -1.12, -1.10, 6) for x in np.arange(b0 - .48, b1 + .49, .12)]; slab(b0 - .5, b1 + .5, 3.0 * f + 1.03, 3.0 * f + 1.07, -1.13, -1.09, 6)
            quad(P(b0, z), P(b1, z), P(b1, h), P(b0, h), 0)
        slab(0, long, 0, .45, -.02, .0, 7)
    X, Y = w / 2, d / 2; side((-X, -Y), (1, 0), (0, -1), w, True); side((X, -Y), (0, 1), (1, 0), d, False); side((X, Y), (-1, 0), (0, 1), w, False); side((-X, Y), (0, -1), (-1, 0), d, False); o = .6; A_, B_ = X + o, Y + o; r = min(A_, B_) * .46; k = abs(A_ - B_) + .01; R = [(-k, 0, h + .12 + r), (k, 0, h + .12 + r)] if X > Y else [(0, -k, h + .12 + r), (0, k, h + .12 + r)]; e_ = h + .12; E = [(-A_, -B_, e_), (A_, -B_, e_), (A_, B_, e_), (-A_, B_, e_)]
    if X > Y: quad(E[0], E[1], R[1], R[0], 2); quad(E[2], E[3], R[0], R[1], 2); T += [(put(E[1]), put(E[2]), put(R[1])), (put(E[3]), put(E[0]), put(R[0]))]
    else: quad(E[1], E[2], R[1], R[0], 2); quad(E[3], E[0], R[0], R[1], 2); T += [(put(E[0]), put(E[1]), put(R[0])), (put(E[2]), put(E[3]), put(R[1]))]
    slot.extend([2, 2]); quad((-A_, -B_, h), (-A_, B_, h), (A_, B_, h), (A_, -B_, h), 3); [quad((a[0], a[1], h), (b[0], b[1], h), b, a, 6) for a, b in zip(E, E[1:] + E[:1])]; box_((X * .3, -.3, h + r * .5), (X * .3 + .6, .3, h + r + .7), 0)
    T = np.array(T, float); n_ = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n_ /= np.maximum(np.linalg.norm(n_, axis=1), 1e-9)[:, None]; uv = np.zeros((len(T), 3, 2)); up = np.abs(n_[:, 2]) > .35; a = np.stack([-n_[:, 1], n_[:, 0]], 1); a /= np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]; uv[..., 0] = np.einsum("ijk,ik->ij", T[:, :, :2], a); uv[..., 1] = np.where(up[:, None], np.einsum("ijk,ik->ij", T, np.cross(n_, np.c_[a, np.zeros(len(a))])), T[:, :, 2])
    return mesh_object(f"neighbour {seed}", T, uv, slot, [stuff.make(m) for m in (dict(kind="render", colour=wall), dict(kind="lacquer", colour="#1d2426", gloss=.93), dict(kind="photo", tex="roof_tiles", to=roof, much=.55), dict(kind="lacquer", colour="#e8e6e0"), dict(kind="glow", kelvin=2800, strength=.035), dict(kind="lacquer", colour=str(g.choice(["#5b6b5c", "#6b5a48", "#50606b"])), gloss=.3), dict(kind="lacquer", colour="#3a3c3d", gloss=.4), dict(kind="render", colour="#a59c8e"))], col=collection("land"))


def bushes(items, name="bushes", mat=None, seed=3, leaf_size=1.0, dense=1.0):
    """round shrubs. items: (x, y, radius, height [, z]); leaves on and just under a soft uneven dome"""
    g = np.random.default_rng(seed); P = []
    for q in items:
        x, y, r, h = q[:4]; z = q[4] if len(q) > 4 else 0; n = int(2 * math.pi * r * (r + h) / 2 * 1500 * dense); u = g.random(n); a = g.uniform(0, 6.28, n); s = np.sqrt(1 - u ** 2); ph = g.uniform(0, 6.28, 3); bump = 1 + .10 * np.sin(3 * a + ph[0]) * s + .08 * np.sin(5 * a + 6 * u + ph[1]) + g.uniform(-.22, .04, n)
        P += list(np.c_[x + r * s * np.cos(a) * bump, y + r * s * np.sin(a) * bump, z + .05 + (h - .05) * u * bump, g.uniform(0, 6.28, n), g.uniform(.8, 1.35, n) * leaf_size, g.uniform(-1.2, 1.2, n), g.integers(0, 4, n)])
    return scatter(name, [sprig(k + 10 * seed, mat) for k in range(4)], P)


def lavender(items, name="lavender", seed=8):
    """grey-green cushions with flower spikes on thin stems"""
    g = np.random.default_rng(seed); src = []
    for k in range(3):
        a = tuft(seed * 10 + k, n=260, size=.20, high=.34, mat=stuff.make(dict(kind="leaf", foot="#6d785c", tip="#98a386", dry=.05, patch=.3))); src.append(a)
    for k in range(3):
        V, F, uv, pc = [], [], [], []; r = np.random.default_rng(seed + 90 + k)
        for _ in range(34):
            x, y = r.normal(0, .07, 2); a = math.atan2(y, x) + r.normal(0, .3); l = r.uniform(.42, .60); t = r.uniform(.15, .40); top = np.array([x + math.cos(a) * l * t, y + math.sin(a) * l * t, l * math.cos(t)]); low = np.array([x * .5, y * .5, .12]); d = (top - low) / np.linalg.norm(top - low); w = np.cross(d, r.normal(0, 1, 3)); w /= np.linalg.norm(w); q = r.random(2); c = len(V); V += [low - w * .001, low + w * .001, top + w * .001, top - w * .001]; F.append((c, c + 1, c + 2, c + 3)); uv += [(0, 0), (1, 0), (1, .3), (0, .3)]; pc += [q] * 4; s_ = r.uniform(.045, .075)
            for h in np.linspace(0, 1, 9): b = top - d * s_ * (1 - h); m = np.cross(d, r.normal(0, 1, 3)); m /= np.linalg.norm(m); e = b + m * .0075 * (1.1 - .6 * h) + d * .009; c = len(V); n_ = np.cross(d, m) * .004; V += [b, e + n_, e + d * .004, e - n_]; F.append((c, c + 1, c + 2, c + 3)); uv += [(.5, .8), (1, .95), (.5, 1), (0, .95)]; pc += [q] * 4
        o = _raw(f"spikes {k}", V, F, [stuff.make(dict(kind="leaf", foot="#7f8a68", tip="#7a5fa8", dry=.0, patch=.2))], uv=uv); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); src.append(o.data); bpy.data.objects.remove(o)
    P = []
    for q in items:
        x, y, r_ = q[:3]
        for _ in range(max(3, int(9 * r_ / .3))): a, d = g.uniform(0, 6.28), r_ * .8 * math.sqrt(g.random()); P += [(x + d * math.cos(a), y + d * math.sin(a), 0, g.uniform(0, 6.28), g.uniform(.8, 1.1), 0, k) for k in (int(g.integers(0, 3)), int(g.integers(3, 6)))]
    return scatter(name, src, P)


def tall_grass(items, name="grasses", seed=5, mat=None):
    """ornamental grass: arching blades with pale tips"""
    mat = mat or stuff.make(dict(kind="leaf", foot="#5b6a33", tip="#a9a566", dry=.8)); src = [tuft(seed * 10 + k, n=170, size=.16, high=.62, mat=mat) for k in range(3)]; g = np.random.default_rng(seed); return scatter(name, src, [(q[0], q[1], 0, g.uniform(0, 6.28), q[3] / .62 * g.uniform(.9, 1.15), g.normal(0, .05), g.integers(0, 3)) for q in items])


def soil(area, z=.012, spec=None, name="soil"):
    """earth, bark or gravel over the ground of a bed"""
    from .tags import _tri
    T = np.array([np.c_[t if (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] > 0 else t[::-1], np.full(3, z)] for t in _tri(area)]); return mesh_object(name, T, T[:, :, :2], np.zeros(len(T)), [stuff.make(spec or dict(kind="photo", tex="wood_chips", val=.8))], col=collection("garden"))


def holes(part):
    """the planted fields inside the edges of beds, as drawn"""
    from .tags import cut_at
    b = part.solid.bounding_box(); g = cut_at([part], (b[2] + b[5]) / 2); from clay.solid import polys
    return [Polygon(r) for q in polys(g) for r in q.interiors]


def quarter(plot, taken, seed=1, eye=None, first=24.0, z=0.0):
    """the neighbourhood: two rows of quiet houses round the plot with trees between them, then tree belts out to the horizon. taken: ground that stays free (roads, the plot)"""
    g = np.random.default_rng(seed); L = collection("land"); used = []; trees = []; front = []; W = ("#c9bda8", "#d6cbb8", "#b9a890", "#cdc3b4", "#bfae9a"); R = ("#8d5a45", "#9a6a52", "#7a5a4a", "#6b6460"); n = 0
    for ring, gap in ((first + 10, 38.0), (first + 44, 46.0)):
        line = plot.buffer(ring, join_style=1).exterior; s = g.uniform(0, 8)
        while s < line.length - 12:
            p, q = (np.asarray(line.interpolate(v).coords[0]) for v in (s, s + .5)); a = math.atan2(*(q - p)[::-1]) + g.normal(0, .04); w, d = g.uniform(10, 14), g.uniform(8.5, 11); foot = shapely_box(p, w + 3, d + 3, a)
            if not foot.intersects(taken) and all(not foot.intersects(u) for u in used): house((*p, z), (w, d), int(g.choice([1, 2, 2, 3] if ring < 50 else [2, 3])), a + math.pi, seed=n, wall=W[n % 5], roof=R[n % 4]); used.append(foot); n += 1; m_ = p + 0 * p; v_ = np.asarray(plot.centroid.coords[0]) - p; v_ /= np.linalg.norm(v_); [front.append((int(g.choice([0, 1, 2, 2])), p + v_ * (d / 2 + g.uniform(3.2, 5.5)) + np.array([-v_[1], v_[0]]) * g.uniform(-w * .62, w * .62), g.uniform(5.5, 9.5))) for _ in range(5)]
            s += gap * g.uniform(.85, 1.35)
    free = unary_union(used + [taken]); trees += [t for t in front if free.distance(Point(t[1])) > 1.2]; kinds = [("island_tree_01", 5.03), ("tree_small_02", 4.65), ("jacaranda_tree", 19.8), ("island_tree_02", 3.41)]
    for r0, r1, m in ((first, first + 34, 90), (first + 34, first + 80, 150), (first + 80, first + 200, 320)):
        for _ in range(m):
            for _t in range(12):
                p = np.asarray(plot.buffer(g.uniform(r0, r1), join_style=1).exterior.interpolate(g.random(), normalized=True).coords[0])
                if free.distance(Point(p)) > 2.2: break
            else: continue
            k = int(g.choice(4, p=(.28, .27, .3, .15))); high = g.uniform(5, 8) if k != 2 else g.uniform(8, 13); trees.append((k, p, high))
    B = []                                                      # hedges and bushes at the foot of it all: no bare line where land begins
    for _ in range(330):
        p = np.asarray(plot.buffer(g.uniform(first - 1, first + 26), join_style=1).exterior.interpolate(g.random(), normalized=True).coords[0]); r_ = g.uniform(.7, 1.7)
        if free.distance(Point(p)) > r_ + .3: B.append((*p, r_, g.uniform(1.0, 2.4), z))
    bushes(B, "far bushes", seed=9, leaf_size=2.6, dense=.28)
    for k, (id, h0) in enumerate(kinds):
        c, _ = plant(id, "1k"); copies(c, [(*p, z - .05, g.uniform(0, 6.28), h / h0) for q, p, h in trees if q == k], L, f"far {id}")
    return used


def pavement(plot, road, drives, wide=1.5, high=.11, spec=None):
    """a paved footpath along the plot where a road runs, with a kerb of stone, lowered where cars cross. drives: outlines of the ways over it"""
    from .tags import _tri
    from clay.solid import polys
    ring = plot.buffer(wide, join_style=2, mitre_limit=2) - plot; walk = ring & road.buffer(.05); kerb = (plot.buffer(wide + .14, join_style=2, mitre_limit=2) - plot.buffer(wide, join_style=2, mitre_limit=2)) & road.buffer(.05); low = unary_union([d.buffer(.4) for d in drives]) if drives else Polygon(); m = [stuff.make(spec or dict(kind="tiles", size=[.3, .3], stone="concrete_floor_01", to="#a8a297", much=.45, gloss=.12, joint=.006, grout="#6f6a60", differ=.16, tilt=.006)), stuff.make(dict(kind="tiles", size=[1.0, .5], stone="concrete_floor_01", to="#b9b5ac", much=.4, gloss=.15, joint=.008, grout="#7d786f", differ=.1))]; out = []
    for area, z, k in ((walk - low, high, 0), (walk & low, .025, 0), (kerb - low, high + .01, 1), (kerb & low, .03, 1)):
        T, uv = [], []
        for t in _tri(area): t = t if (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] > 0 else t[::-1]; T.append(np.c_[t, np.full(3, z)]); uv.append(t)
        for q in polys(area):
            for r in [q.exterior, *q.interiors]:
                c = np.asarray(r.coords); L = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
                for i, (a, b) in enumerate(zip(c, c[1:])): T += [np.array([(*a, 0), (*b, 0), (*b, z)]), np.array([(*a, 0), (*b, z), (*a, z)])]; uv += [np.array([(L[i], 0), (L[i + 1], 0), (L[i + 1], z)]), np.array([(L[i], 0), (L[i + 1], z), (L[i], z)])]
        if T: out.append(mesh_object("pavement", np.array(T), np.array(uv), np.zeros(len(T)), [m[k]], col=collection("land")))
    return out


def hills(r=1500, high=130, seed=3):
    """low hills far away, pale with distance"""
    g = np.random.default_rng(seed); n = 260; a = np.linspace(0, 2 * math.pi, n, endpoint=False); ph = g.uniform(0, 6.28, 8); V, F = [], []
    for j, (q, k) in enumerate(((1.0, 0), (1.16, .55), (1.4, 1.0), (1.9, 1.25))):
        h = high * k * (.45 + .22 * np.sin(3 * a + ph[0]) + .16 * np.sin(7 * a + ph[1]) + .10 * np.sin(13 * a + ph[2] + j) + .05 * np.sin(29 * a + ph[3])); V += list(np.c_[r * q * np.cos(a), r * q * np.sin(a), np.maximum(h, 0) - 1.5])
    F = [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in range(3) for i in range(n)]; F = [f[::-1] for f in F]; return _raw("hills", V, F, [stuff.make(dict(kind="lacquer", colour="#8c9a96", gloss=.0))], smooth=True, col=collection("land"))


def shapely_box(p, w, d, a):
    from shapely import affinity
    return affinity.translate(affinity.rotate(box(-w / 2, -d / 2, w / 2, d / 2), a, use_radians=True, origin=(0, 0)), *p)


# ------------------------------------------------------------------ all of it
def around(g, views):
    """everything outside the walls, the same in every style. g (projects/<p>/scene.py: garden()): plot, road (outlines), z (level of the street), lawn, beds (outlines, or pairs (outline, level)), trees, palms, shrubs (x, y, radius [, level]), bed (x, y, radius, height) of the plants in
    the beds, drives, first (distance of the first neighbours), levels: f(x, y) -> height of the ground where it is not flat"""
    r = np.random.default_rng(7); col = collection("garden"); out = [v for v in views if v.get("room") is None]; at = g.get("levels") or (lambda x, y: g.get("z", 0.0)); z = lambda q, k: q[k] if len(q) > k else at(q[0], q[1]); lawns = g.get("lawn"); lawns = lawns if isinstance(lawns, list) else [(lawns, g.get("z", 0.0))] if lawns is not None else []
    for k, (a, h) in enumerate(lawns): lawn(a, h, eyes=[v["eye"] for v in out] or [views[0]["eye"]], near=38 if out else 30, step=.17 if out else .22, seed=k + 1)
    for k, b in enumerate(g.get("beds", [])): b, h = b if isinstance(b, tuple) else (b, g.get("z", 0.0)); soil(b, h + .012, name=f"soil {k}")
    B = g.get("bed", [])
    if B: lavender(B[::2]); tall_grass(B[1::4]); bushes([(*q[:3], q[3]) for q in B[3::4]], "box balls", seed=6)
    if g.get("shrubs"): bushes([(q[0], q[1], q[2] * 1.05, 1.25, z(q, 3)) for q in g["shrubs"]], "shrubs", seed=3, leaf_size=.95, dense=1.7)
    for i, q in enumerate(g.get("trees", [])):
        c, s = plant(("island_tree_01", "island_tree_02", "tree_small_02")[i % 3]); k = 2 * q[2] / max(s[0], s[1]) * 1.12; copies(c, [(q[0], q[1], z(q, 3), r.uniform(0, 6.28), k)], col, f"tree {i}")
    for i, q in enumerate(g.get("palms", [])): copies(palm(i % 3), [(q[0], q[1], z(q, 3), r.uniform(0, 6.28), r.uniform(.94, 1.08))], col, f"palm {i}")
    plot, road = g["plot"], g.get("road"); h = g.get("z", 0.0)
    if road is not None and g.get("pavement", True): pavement(plot, road, g.get("drives", []))
    ground_plane(h - .02, hole=g.get("hole") or plot.buffer(13.9, join_style=2, mitre_limit=2)); quarter(plot, unary_union([plot.buffer(3)] + ([road] if road is not None else [])), first=g.get("first", 14), z=h)
