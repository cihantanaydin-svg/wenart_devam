"""What stands around the building, the same in every style: lawn, trees where the site plan draws them, hedges, beds, road, neighbours, street lamps, the far edge of the land. Nothing here is part of the building."""
from __future__ import annotations
import math, os
import numpy as np
import bpy, mathutils
from shapely.geometry import LineString, Point, Polygon, box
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


SLABS = dict(kind="tiles", size=[.4, .4], stone="concrete_floor_01", to="#b4ada1", much=.50, gloss=.12, joint=.006, grout="#79746a", differ=.14, tilt=.006)          # the public footpath: the same plain slabs in every style
KERBS = dict(kind="tiles", size=[1.0, .5], stone="concrete_floor_01", to="#c3bfb6", much=.45, gloss=.15, joint=.008, grout="#7d786f", differ=.10)          # and the stones at its edge


def public(*names, spec=SLABS):
    """what the town has laid is no matter of the style: parts of the clay (patterns of their names) that carry the slabs of the public footpath"""
    import fnmatch
    m = stuff.make(spec); O = [o for o in collection("building").objects if o.type == "MESH" and any(fnmatch.fnmatch(o.get("full", ""), n) for n in names)]
    for o in O:
        for k in range(len(o.data.materials)): o.data.materials[k] = m
    return O


PAINT = dict(white="#d9d9d4", silver="#8f9496", graphite="#2b2e31", navy="#141f2e", sand="#8d8272")


def sedan(id="bk:d3d94329-838b-46c3-9cc1-1e07c4c7b705", long=4.75):
    """a modern car without a real brand, its front to -y, as one mesh on z = 0 (kept light: no brakes, no bolts, a blank number plate)"""
    if (m := bpy.data.meshes.get("sedan")): return m
    f = f"{A.STORE}/light/sedan.blend"; path = A.path(id)          # noted on the list of what is used, also when the light one is there
    if not os.path.exists(f):
        new = A.bring(path); names = lambda o: {m.name.split(".")[0] for m in o.data.materials if m}; Q = [o for o in new if not names(o) & {"1 car paint", "Calipers", "Nickel", "Bronze"}]; view = bpy.context.view_layer
        for o in Q:
            t = 40000 if "Car Paint" in names(o) else 5000         # the painted skin mirrors the sky: it stays fine
            if len(o.data.polygons) > t: m = o.modifiers.new("less", "DECIMATE"); m.ratio = t / len(o.data.polygons); view.objects.active = o; bpy.ops.object.modifier_apply(modifier="less")
        [o.select_set(o in Q) for o in view.objects]; view.objects.active = Q[0]; bpy.ops.object.join(); me = Q[0].data; me.name = "sedan"; me.transform(Q[0].matrix_world); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v -= [*(v[:, :2].min(0) + v[:, :2].max(0)) / 2, v[:, 2].min()]; v *= long / np.ptp(v[:, 1]); me.vertices.foreach_set("co", v.astype(np.float32).ravel()); me.update()
        for k, m in enumerate(me.materials):
            if m and m.name.startswith("License plate"): me.materials[k] = stuff.make(dict(kind="lacquer", colour="#dcdcd8", gloss=.4))
            if m and m.name.startswith("Car Paint.001"): m.name = "sedan paint"
        os.makedirs(os.path.dirname(f), exist_ok=True); bpy.data.libraries.write(f, {me}, fake_user=False, compress=True); bpy.data.objects.remove(Q[0]); [bpy.data.objects.remove(o) for o in new if o not in Q and o.name in bpy.data.objects]; bpy.data.meshes.remove(me)
    with bpy.data.libraries.load(f) as (a, b): b.meshes = ["sedan"]
    me = b.meshes[0]
    for k, m in enumerate(me.materials):
        if m and '"#dcdcd8"' in m.get("spec", ""): me.materials[k] = stuff.make(dict(kind="lacquer", colour="#b4b3aa", gloss=.35))          # a blank plate in pure white looks like a hole
    return me


def compact():
    """a second car out of the first: half a metre shorter, higher, with a steep tail. The wheels stay round"""
    if (m := bpy.data.meshes.get("compact")): return m
    me = sedan().copy(); me.name = "compact"; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); y, z = v[:, 1].copy(), v[:, 2].copy(); wheel = np.zeros(len(v), bool)
    for y0 in (-1.48, 1.38): wheel |= (np.hypot(y - y0, z - .335) < .365) & (np.abs(v[:, 0]) > .55)
    f = lambda q: np.interp(q, (-3, -.75, .70, 1.80, 2.375), (-3, -.75, .50, 1.60, 1.88)); v[:, 1] = np.where(wheel, y + (f(1.38) - 1.38) * (y > 0), f(y)); up = np.clip(z - .84, 0, None); v[:, 2] = np.where(wheel, z, np.minimum(z, .84) + up * np.interp(y, (-1.6, -.6, .9, 2.2), (1.0, 1.24, 1.30, 2.3))); v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2; me.vertices.foreach_set("co", v.astype(np.float32).ravel()); me.update(); return me


def cars(P, col, level=None):
    """parked cars. P: rows of x, y, z, direction of the front in degrees (0 = -y), paint: a name of PAINT, "compact" before it for the shorter and higher one, or "cover"; level: f(x, y), the ground they stand on: on a hill a car leans with the street"""
    for k, (x, y, z, a, how) in enumerate(P):
        short, how = how.startswith("compact "), how.split()[-1]; o = copies(car() if how == "cover" else compact() if short else sedan(), [(x, y, z, math.radians(a), 1)], col, f"car {k}")[0]
        if level:
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); b, f, l, r = (level(x + u * q, y + v * q) for u, v, q in ((s, -c, 1.35), (-s, c, 1.35), (-c, -s, .8), (c, s, .8))); long, wide = (f - b) / 2.7, (r - l) / 1.6
            if max(abs(long), abs(wide)) > .22: long = wide = 0.0; b = f = l = r = z          # no street is so steep: a wall or a step lies under one end, the car stands level
            o.location.z = (b + f + l + r) / 4; o.rotation_euler = (mathutils.Vector((0, 0, 1)).rotation_difference(mathutils.Vector((-c * wide + s * long, -s * wide - c * long, 1)).normalized()).to_matrix() @ mathutils.Matrix.Rotation(math.radians(a), 3, "Z")).to_euler()
        if how == "cover": continue
        for q in o.material_slots:
            if q.material and q.material.name.startswith("sedan paint"): q.link = "OBJECT"; q.material = stuff.make(dict(kind="lacquer", colour=PAINT[how], gloss=.62, coat=1.0))


def car(id="covered_car"):
    """a parked car under a clean grey cover, its front to -y, as a mesh on z = 0. The model is rusty and its cover stained: the folds stay, the colour is new"""
    if (m := bpy.data.meshes.get("covered car")): return m
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=A.haven(id)); new = [o for o in bpy.data.objects if o not in old]; bpy.context.view_layer.update(); Q = sorted((o for o in new if o.type == "MESH"), key=lambda o: -np.prod(o.dimensions)); low = Q[0].data.materials[0]; mats = [low, low.copy()]; mats[1].name = "car cover"
    for k, o in enumerate(Q): o.data = o.data.copy(); o.data.materials.clear(); o.data.materials.append(mats[k == 0])          # the largest piece is the cover, the others are wheels and what one sees under it
    [o.select_set(o in Q) for o in bpy.context.view_layer.objects]; bpy.context.view_layer.objects.active = Q[0]; bpy.ops.object.join(); me = Q[0].data; me.name = "covered car"; me.transform(Q[0].matrix_world); new = [o for o in bpy.data.objects if o not in old]
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v -= [*(v[:, :2].min(0) + v[:, :2].max(0)) / 2, v[:, 2].min()]; me.vertices.foreach_set("co", v.astype(np.float32).ravel()); [bpy.data.objects.remove(q) for q in new]
    for m, lo, hi in ((mats[0], 0.0, .22), (mats[1], .22, .40)):
        t = m.node_tree; b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED"); bw = t.nodes.new("ShaderNodeRGBToBW"); r = t.nodes.new("ShaderNodeMapRange"); t.links.new(b.inputs["Base Color"].links[0].from_socket, bw.inputs[0]); t.links.new(bw.outputs[0], r.inputs["Value"]); t.links.new(r.outputs[0], b.inputs["Base Color"])
        for k, x in (("From Min", 0), ("From Max", .12 if lo else .5), ("To Min", lo), ("To Max", hi)): r.inputs[k].default_value = x
    me.update(); return me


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
GRASS = dict(kind="leaf", foot="#5a6a34", tip="#8ea455", dry=.6, patch=1.25)


def tuft(seed, n=420, size=.30, high=.045, mat=None):
    """a hand of mown lawn"""
    g = np.random.default_rng(seed); V, F, uv, pc = [], [], [], []
    for _ in range(n):
        x, y = g.uniform(-size / 2, size / 2, 2); a = g.uniform(0, 2 * np.pi); h = high * g.uniform(.55, 1.15); lean = h * g.uniform(.15, .95); b = a + g.normal(0, .8); w = g.uniform(.0011, .0021); d = np.array([math.cos(a), math.sin(a), 0]) * w; l = np.array([math.cos(b), math.sin(b), 0]) * lean; k = len(V); q = g.random(2)
        for t, z in ((0, 1.0), (.5, .85), (1, 0)):
            c = np.array([x, y, 0]) + l * t ** 2 + np.array([0, 0, h * (t - .12 * t * t)]); V += [c - d * z, c + d * z] if z else [c]
        F += [(k, k + 1, k + 3, k + 2), (k + 2, k + 3, k + 4)]; uv += [(0, 0), (1, 0), (1, .5), (0, .5), (0, .5), (1, .5), (.5, 1)]; pc += [q] * 7
    o = _raw(f"tuft {seed}", V, F, [mat or stuff.make(GRASS)], uv=uv, smooth=True); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def clover(seed, mat=None, flowers=0):
    """a hand of clover and plantain between the grass; flowers: so many daisies in it, a white ring of petals round a yellow button on a short stalk"""
    g = np.random.default_rng(seed); n = 130 if not flowers else 40; r = .13 * np.sqrt(g.random(n)); a = g.uniform(0, 6.28, n); C = np.c_[r * np.cos(a), r * np.sin(a), g.uniform(.018, .045, n)]; N = np.c_[g.normal(0, .35, (n, 2)), np.ones(n)]; N /= np.linalg.norm(N, axis=1)[:, None]; P, F, uv, pc = _leaves(g, C, N, .017, np.full(n, .05), up=0.0); V, F, uv, pc, m = P.tolist(), F.tolist(), uv.tolist(), pc.tolist(), [0] * len(F)
    for _ in range(flowers):
        x, y = g.normal(0, .07, 2); z = g.uniform(.045, .075); R = g.uniform(.009, .013); t = g.normal(0, .25, 2); b = len(V); V.append((x, y, z + .001)); w = np.linspace(0, 2 * math.pi, 13)[:-1]; V += [(x + q * math.cos(v), y + q * math.sin(v), z + e + q * (t[0] * math.cos(v) + t[1] * math.sin(v))) for q, e in ((R * .38, .0015), (R, .003)) for v in w]; V += [(x - .0007, y, 0), (x + .0007, y, 0), (x + .0007, y, z), (x - .0007, y, z)]
        F += [(b, b + 1 + i, b + 1 + (i + 1) % 12) for i in range(12)] + [(b + 1 + i, b + 13 + i, b + 13 + (i + 1) % 12, b + 1 + (i + 1) % 12) for i in range(12)] + [(b + 25, b + 26, b + 27, b + 28)]; m += [2] * 12 + [1] * 12 + [0]; uv += [(0, 0)] * (36 + 48 + 4); pc += [(0, .5)] * (36 + 48 + 4)
    o = _raw(f"clover {seed}", V, F, [mat or stuff.make(dict(kind="leaf", foot="#4f6a32", tip="#7c9a4d", dry=0.0))] + ([stuff.make(dict(kind="lacquer", colour=c, gloss=.05)) for c in ("#efede4", "#d9a92e")] if flowers else []), slot=m, uv=uv); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def lawn(area, z=0.0, eyes=None, near=34.0, step=.17, seed=1, high=.045, mat=None):
    """real blades up to `near` metres from the camera, thinner behind; farther away the ground texture does it. Mown, but not a carpet: higher and lower spots, some clover, longer blades that hang over the edge"""
    from clay.solid import polys
    g = np.random.default_rng(seed); x0, y0, x1, y1 = area.bounds; X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)); P = np.c_[X.ravel(), Y.ravel()] + g.uniform(-step * .6, step * .6, (X.size, 2)); P = P[contains_xy(area.buffer(-.13), P[:, 0], P[:, 1])]
    if eyes is not None: d = np.min([np.hypot(*(P - np.asarray(e)[:2]).T) for e in eyes], axis=0); P = P[(d < near) & (g.random(len(P)) < np.clip(1.6 - d / near * 1.2, .25, 1))]
    W = [(q * math.cos(a), q * math.sin(a), g.uniform(0, 6.28)) for q in (.35, .8, 1.9, 4.3) for a in g.uniform(0, 6.28, 3)]; wave = lambda P: np.clip(.5 + .42 * sum(np.sin(P[:, 0] * a + P[:, 1] * b + c) for a, b, c in W) / 2.4, 0, 1)          # waves in all directions: no pattern one can see
    n = len(P); w = wave(P); kind = np.where(g.random(n) < .05 + .14 * (w > .72), 6, g.integers(0, 6, n)); R = [np.c_[P, np.full(n, z), g.uniform(0, 6.28, n), g.uniform(.86, 1.12, n) * (.88 + .36 * w), g.normal(0, .06, n), kind]]; c = P[(w < .36) & (g.random(n) < .30)]; m = len(c); R.append(np.c_[c + g.normal(0, .06, (m, 2)), np.full(m, z), g.uniform(0, 6.28, m), g.uniform(.8, 1.2, m), np.zeros(m), np.where((wave(c + 31) > .6) & (g.random(m) < .30), 11, 7)])          # daisies only here and there
    for q in polys(area.buffer(-.045)):                         # the edge, where the mower does not reach
        for r in (q.exterior, *q.interiors):
            E = np.array([r.interpolate(v).coords[0] for v in np.arange(0, r.length, .075)]) + g.normal(0, .018, (len(np.arange(0, r.length, .075)), 2)); E = E if eyes is None else E[np.min([np.hypot(*(E - np.asarray(e)[:2]).T) for e in eyes], axis=0) < min(near, 24)]; m = len(E)
            if m: R.append(np.c_[E, np.full(m, z), g.uniform(0, 6.28, m), g.uniform(.55, 1.25, m) * (.8 + .5 * wave(E)) * np.where((wave(E * 2.3) > .5) & (g.random(m) < .5), g.uniform(1.2, 1.9, m), 1), g.normal(0, .12, m), g.integers(8, 11, m)])
    return scatter("lawn", [tuft(s, high=high, mat=mat) for s in range(6)] + [tuft(6, n=260, high=high * 1.7, mat=mat), clover(7), *(tuft(s, n=60, size=.09, high=high * 1.7, mat=mat) for s in (8, 9, 10)), clover(11, flowers=5)], np.vstack(R))


def off_walls(o, gap=.045):
    """grass grows on earth only: a tuft whose blades (it is up to 30 cm wide) would come nearer than `gap` to something built that rises beside them or drops away under them (a wall, a frame, the edge of a retaining wall), and all that stand on or under paving, floors and kerbs are taken away"""
    from mathutils.bvhtree import BVHTree
    n = len(o.data.vertices); P = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", P); P = P.reshape(-1, 3).astype(float)
    if not n: return o
    lo, hi = P.min(0) - (.3, .3, .5), P.max(0) + (.3, .3, .5); T = []; bpy.context.view_layer.update(); tree = lambda t: BVHTree.FromPolygons(t.reshape(-1, 3).tolist(), np.arange(len(t) * 3).reshape(-1, 3).tolist(), all_triangles=True) if len(t) else None
    for q in collection("building").objects:
        if q.type != "MESH" or q.get("kind") in ("ground", None): continue          # earth is where it may stand
        v = np.empty(len(q.data.vertices) * 3, np.float32); q.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
        if not len(v) or (v.max(0) < lo).any() or (v.min(0) > hi).any(): continue
        f = np.empty(len(q.data.loops), np.int32); q.data.loops.foreach_get("vertex_index", f); t = v[f].reshape(-1, 3, 3); T.append(t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)])
    if not T: return o
    own = np.repeat(np.arange(len(T)), [len(t) for t in T]); T = np.vstack(T).astype(float); A_ = tree(T); few = P[np.random.default_rng(0).permutation(n)[:600]]; under = [h[2] for p in few if (h := A_.ray_cast(mathutils.Vector((p[0], p[1], p[2] + .30)), mathutils.Vector((0, 0, -1)), .6))[0] is not None and h[0].z < p[2] + .012] if len(T) else []; under = np.bincount(own[under], minlength=own.max(initial=0) + 1); T = T[~np.isin(own, np.nonzero(under > .08 * len(few))[0])]          # what lies under much of the lawn is its earth, whatever it is called; what lies over the foot of the grass is paving
    if not len(T): return o
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); l = np.linalg.norm(N, axis=1); T, N, l = T[l > 1e-9], N[l > 1e-9], l[l > 1e-9]; up = np.abs(N[:, 2]) < .5 * l
    S, A_ = T[up], tree(T); W = tree(S); top, low = (S[:, :, 2].max(1), S[:, :, 2].min(1)) if len(S) else (None, None); keep = np.ones(n, bool); V, down = mathutils.Vector, mathutils.Vector((0, 0, -1)); size, kind = np.empty(n, np.float32), np.empty(n, np.int32); o.data.attributes["size"].data.foreach_get("value", size); o.data.attributes["which"].data.foreach_get("value", kind); wide = np.where(kind < 7, .165 * size, np.where((kind == 7) | (kind == 11), .14, .10 * size))          # how far its blades reach
    for i, p in enumerate(P):
        q = V(p)
        if A_.find_nearest(q, .45)[0] is None: continue
        for dz in (.03, -.10):
            h = W.find_nearest(V((p[0], p[1], p[2] + dz)), gap + wide[i]) if W else (None,)
            if h[0] is not None and (top[h[2]] > p[2] + .05 or low[h[2]] < p[2] - .16): keep[i] = False; break
        if keep[i]:
            e = max(.035, wide[i] * .62)
            for x, y in ((0, 0), (e, 0), (-e, 0), (0, e), (0, -e)):
                h = A_.ray_cast(V((p[0] + x, p[1] + y, p[2] + .35)), down, .40)
                if h[0] is not None: keep[i] = False; break
    if keep.all(): return o
    m = o.data; k = np.nonzero(keep)[0]; new = bpy.data.meshes.new(m.name); new.vertices.add(len(k)); new.vertices.foreach_set("co", P[k].astype(np.float32).ravel())
    for a in m.attributes:
        if a.name in ("turn", "size", "tilt", "which"): v = np.empty(n, np.float32 if a.data_type == "FLOAT" else np.int32); a.data.foreach_get("value", v); new.attributes.new(a.name, a.data_type, "POINT").data.foreach_set("value", v[k])
    new.update(); o.data = new; bpy.data.meshes.remove(m); print(f"  grass: {n - len(k)} of {n} tufts too near to a wall or on paving", flush=True); return o


def lay(o, seed=0):
    """grass that was let down onto sloping ground: each hand of it is flat and 30 cm wide, so it has to lean with the ground, or a slope looks like a roof of shingles. The slope comes from the places of its neighbours"""
    from scipy.spatial import cKDTree
    n = len(o.data.vertices); P = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", P); P = P.reshape(-1, 3).astype(float)
    if n < 12 or np.ptp(P[:, 2]) < .03 or "up" in o.data.attributes: return o
    _, k = cKDTree(P[:, :2]).query(P[:, :2], 12, workers=-1); d = P[k] - P[:, None]; w = (np.abs(d[..., 2]) < .8 * np.hypot(d[..., 0], d[..., 1]) + .01).astype(float); xx, xy, yy, xz, yz = (np.sum(w * d[..., i] * d[..., j], 1) for i, j in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2))); xx += 1e-4; yy += 1e-4; q = xx * yy - xy * xy          # what lies behind a wall or a step is no neighbour
    up = np.c_[np.clip(-(yy * xz - xy * yz) / q, -1.2, 1.2), np.clip(-(xx * yz - xy * xz) / q, -1.2, 1.2), np.ones(n)] + np.c_[np.random.default_rng(seed).normal(0, .06, (n, 2)), np.zeros(n)]; up /= np.linalg.norm(up, axis=1)[:, None]; o.data.attributes.new("up", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", up.astype(np.float32).ravel())
    t = o.modifiers["scatter"].node_group; inst = next(q for q in t.nodes if q.type == "INSTANCE_ON_POINTS"); a = t.nodes.new("GeometryNodeInputNamedAttribute"); a.data_type = "FLOAT_VECTOR"; a.inputs[0].default_value = "up"; r = t.nodes.new("FunctionNodeAlignRotationToVector"); r.axis = "Z"; t.links.new(inst.inputs["Rotation"].links[0].from_socket, r.inputs["Rotation"]); t.links.new(next(q for q in a.outputs if q.enabled and q.name == "Attribute"), r.inputs["Vector"]); t.links.new(r.outputs[0], inst.inputs["Rotation"]); return o


# ------------------------------------------------------------------ trees and shrubs
def _open(id, res):
    """the objects of a plant from its library, those of BlenderKit with their pictures at 1k, standing on the foot of their trunk"""
    if not id.startswith("bk:"): old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=A.haven(id, res)); bpy.context.view_layer.update(); return [o for o in bpy.data.objects if o not in old]
    new = A.bring(A.path(id)); Q = [o for o in new if o.type == "MESH"]
    for im in {n.image for o in Q for m in o.data.materials if m and m.node_tree for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}:
        if max(im.size) > 1024: im.scale(1024, max(1, round(1024 * im.size[1] / im.size[0]))); im.pack()
    for o in Q: o.data.transform(o.matrix_world); o.parent = None; o.matrix_world = mathutils.Matrix()
    P = np.vstack([np.array([v.co for v in o.data.vertices]) for o in Q]); low = P[:, 2].min(); foot = P[P[:, 2] < low + .02 * np.ptp(P[:, 2])].mean(0); [o.data.transform(mathutils.Matrix.Translation((-foot[0], -foot[1], -low))) for o in Q]; bpy.context.view_layer.update(); return new


def _light(id, res, part, most):
    """the same plant with at most so many triangles (stored once): from some metres away nobody sees a difference, and a scene needs half the memory"""
    f = f"{A.STORE}/light/{id.replace(':', '_')}_{part or 'all'}_{res}_{most // 1000}k.blend"; A.path(id, res)
    if not os.path.exists(f):
        new = _open(id, res); keep = [o for o in new if o.type == "MESH" and (part is None or part in o.name)]; total = sum(len(o.data.polygons) for o in keep)
        for o in keep:
            w = o.matrix_world.copy(); o.parent = None; o.matrix_world = w
            if total > most: m = o.modifiers.new("less", "DECIMATE"); m.ratio = most / total; bpy.context.view_layer.objects.active = o; [q.select_set(q is o) for q in bpy.context.view_layer.objects]; bpy.ops.object.modifier_apply(modifier="less")
        os.makedirs(os.path.dirname(f), exist_ok=True); bpy.data.libraries.write(f + ".part", set(keep), path_remap="ABSOLUTE", compress=True); os.replace(f + ".part", f)
        for o in new:
            if o not in keep: bpy.data.objects.remove(o)
        return keep
    with bpy.data.libraries.load(f) as (a, b): b.objects = list(a.objects)
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update(); return [o for o in b.objects if o.type == "MESH"]


def plant(id, res="2k", part=None, most=None):
    """a plant of the library as a collection standing on the origin -> (collection, size). part: only the pieces whose name holds this word (a file may hold several plants side by side)"""
    name = f"plant {id} {part or ''}" + (f" {most}" if most else ""); c = bpy.data.collections.get(name)
    if c: return c, list(c["size"])
    if most: new = keep = _light(id, res, part, most)
    else: new = _open(id, res); keep = [o for o in new if o.type == "MESH" and (part is None or part in o.name)]
    P = np.array([o.matrix_world @ mathutils.Vector(q) for o in keep for q in o.bound_box]); lo, hi = P.min(0), P.max(0); M = mathutils.Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])) if not id.startswith("bk:") else mathutils.Matrix(); c = bpy.data.collections.new(name)
    for o in keep: w = M @ o.matrix_world; o.parent = None; o.matrix_world = w; [q.objects.unlink(o) for q in list(o.users_collection)]; c.objects.link(o)
    for o in new:
        if o not in keep: bpy.data.objects.remove(o)
    for o in keep:
        for m in o.data.materials: _green(m, {"tree_small_02": .452}.get(id, .5)) if not id.startswith("bk:") else None; _vary(m)
    c["size"] = [float(v) for v in hi - lo]; return c, list(c["size"])


def foot(c):
    """where the trunk of a plant stands, seen from the origin of its collection"""
    if "foot" not in c:
        P = []
        for o in c.objects: n = len(o.data.vertices); v = np.empty(n * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_world); P.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
        P = np.vstack(P); lo = P[:, 2].min(); q = P[P[:, 2] < lo + .035 * np.ptp(P[:, 2])]; c["foot"] = [float(x) for x in np.median(q[:, :2], 0)]
    return np.array(list(c["foot"]))


def _green(m, hue=.5):
    """leaves let light through; bark is no metal. hue: some library leaves are bluer than any in a garden (.5 = as they are)"""
    if m is None or m.get("green"): return
    m["green"] = 1; t = m.node_tree; b = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b is None: return
    for l in list(b.inputs["Metallic"].links): t.links.remove(l)
    b.inputs["Metallic"].default_value = 0; b.inputs["Specular IOR Level"].default_value = .3; name = m.name.lower()
    if b.inputs["Alpha"].is_linked and not any(w in name for w in ("bark", "trunk", "branch", "pot")):
        src = stuff.photo_of(b.inputs["Base Color"].links[0].from_socket) if b.inputs["Base Color"].is_linked else None; src and t.links.new(src, b.inputs["Base Color"]); out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); tr = t.nodes.new("ShaderNodeBsdfTranslucent"); mx = t.nodes.new("ShaderNodeMixShader"); tp = t.nodes.new("ShaderNodeBsdfTransparent"); a = t.nodes.new("ShaderNodeMixShader"); al = b.inputs["Alpha"].links[0].from_socket
        t.links.remove(b.inputs["Alpha"].links[0]); b.inputs["Alpha"].default_value = 1
        if src and stuff.mean(src) < .17: q_ = t.nodes.new("ShaderNodeHueSaturation"); q_.inputs["Value"].default_value = min(4.0, .17 / max(stuff.mean(src), .01)); q_.inputs["Saturation"].default_value = .95; t.links.new(src, q_.inputs["Color"]); src = q_.outputs[0]; t.links.new(src, b.inputs["Base Color"])          # some library leaves are darker than any leaf in the sun
        if src and hue != .5: q_ = t.nodes.new("ShaderNodeHueSaturation"); q_.inputs["Hue"].default_value = hue; q_.inputs["Saturation"].default_value = .85; t.links.new(src, q_.inputs["Color"]); src = q_.outputs[0]; t.links.new(src, b.inputs["Base Color"])
        if src: h = t.nodes.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = 1.1; h.inputs["Value"].default_value = 1.35; t.links.new(src, h.inputs["Color"]); t.links.new(h.outputs[0], tr.inputs[0])
        mx.inputs[0].default_value = .45; t.links.new(b.outputs[0], mx.inputs[1]); t.links.new(tr.outputs[0], mx.inputs[2]); t.links.new(al, a.inputs[0]); t.links.new(tp.outputs[0], a.inputs[1]); t.links.new(mx.outputs[0], a.inputs[2]); t.links.new(a.outputs[0], out.inputs[0])


def _vary(m):
    """every copy of a plant has a green of its own: a little lighter or darker, a little more yellow or blue"""
    if m is None or m.get("vary") or not m.node_tree: return
    m["vary"] = 1; t = m.node_tree; B = [n for n in t.nodes if n.type == "BSDF_PRINCIPLED"]
    if not any(n.type in ("BSDF_TRANSPARENT", "BSDF_TRANSLUCENT") for n in t.nodes) and not any(b.inputs["Alpha"].is_linked for b in B): return
    N = t.nodes.new; i = N("ShaderNodeObjectInfo"); v = N("ShaderNodeMapRange"); h = N("ShaderNodeMapRange"); w = N("ShaderNodeMath"); w.operation = "FRACT"; k = N("ShaderNodeMath"); k.operation = "MULTIPLY"; k.inputs[1].default_value = 7.31; t.links.new(i.outputs["Random"], v.inputs["Value"]); t.links.new(i.outputs["Random"], k.inputs[0]); t.links.new(k.outputs[0], w.inputs[0]); t.links.new(w.outputs[0], h.inputs["Value"]); v.inputs["To Min"].default_value = .72; v.inputs["To Max"].default_value = 1.12; h.inputs["To Min"].default_value = .484; h.inputs["To Max"].default_value = .508
    for n in list(t.nodes):
        s = n.inputs.get("Base Color") if n.type == "BSDF_PRINCIPLED" else n.inputs.get("Color") if n.type == "BSDF_TRANSLUCENT" else None
        if s is not None and s.is_linked: q = N("ShaderNodeHueSaturation"); q.inputs["Saturation"].default_value = .88; t.links.new(s.links[0].from_socket, q.inputs["Color"]); t.links.new(v.outputs[0], q.inputs["Value"]); t.links.new(h.outputs[0], q.inputs["Hue"]); t.links.new(q.outputs[0], s)


def husk(n, k):
    """dead fibre: old leaf bases and bark, grey where the sun bleached them, brown in the gaps"""
    u, v = n.uv(); w = n.uv("piece"); p = n.node("ShaderNodeTexCoord", 3); f = n.noise(n.xy(n.mul(u, 420.0), n.mul(v, 16.0), n.mul(w[0], 9.0)), 1.0, 3.0, .6); a = n.noise(p, 11.0, 3.0, .6); b = n.noise(p, 55.0, 4.0, .65); c = n.mix(n.step(n.add(n.mul(w[0], .30), n.mul(a, .75)), .25, .80), k.get("old", "#77634b"), k.get("grey", "#a2927c")); c = n.mix(n.step(n.add(v, n.mul(b, .05)), .0, .085), k.get("deep", "#2f261d"), c); c = n.mix(n.step(b, .56, .74, 0.0, .55), c, k.get("deep", "#2f261d"))
    n.end(Base_Color=n.tone(c, k.get("sat", 1.0), n.add(.50, n.mul(f, .95))), Roughness=.92, Specular_IOR_Level=.2, Normal=n.bump(n.add(n.add(n.mul(f, .004), n.mul(a, .006)), n.mul(b, .005)), 1.0, 1.0))


stuff.KINDS["husk"] = husk


def frond(seed, long=1.9, n=74, age=.5):
    """a leaf of a date palm: stem with a broad foot, stiff folded leaflets in two rows that stand up like a V. age: 0 = young and straight, 1 = old and hanging"""
    g = np.random.default_rng(seed); V, F, uv, pc = [], [], [], []; m = 24; t = np.linspace(0, 1, m + 1); th = -(.45 + 1.05 * age) * t ** 1.7; d_ = np.c_[np.cos(th), np.zeros(m + 1), np.sin(th)]; rib = np.vstack([[0, 0, 0], np.cumsum((d_[1:] + d_[:-1]) / 2, axis=0) * long / m]); at = lambda s: np.array([np.interp(s, t, rib[:, k]) for k in range(3)])
    for i in range(m):                                          # the stem: flat on top, thick at its foot
        k = len(V)
        for j in (i, i + 1): wide = .004 + .013 * (1 - t[j]) ** 1.3 + .034 * math.exp(-t[j] * 26); deep = wide * .75; up = np.array([-d_[j][2], 0, d_[j][0]]); V += [rib[j] + (0, wide, 0) + up * deep * .3, rib[j] + (0, -wide, 0) + up * deep * .3, rib[j] - up * deep]
        F += [(k, k + 3, k + 4, k + 1), (k + 1, k + 4, k + 5, k + 2), (k + 2, k + 5, k + 3, k)]; uv += [(0, .95)] * 12; pc += [(.3, .85)] * 12
    for j in range(n):
        s0 = .15 + .85 * (j + .5) / n; tip = max(0.0, (s0 - .80) / .20)
        for side in (-1, 1):
            s = min(.998, s0 + g.uniform(-.004, .004)); p = at(s); d = at(min(s + .02, 1)) - at(s - .02); d /= np.linalg.norm(d); up = np.array([-d[2], 0, d[0]]); l = long * .205 * min(1.0, .45 + 2.6 * (s - .13)) * (1 - .62 * tip ** 1.4) * g.uniform(.9, 1.08); a = math.radians(62 - 30 * s - 18 * tip + g.normal(0, 3)); lift = .52 - .5 * age * .6 + g.normal(0, .10)
            u = d * math.cos(a) + (np.array([0, side, 0]) * math.cos(lift) + up * math.sin(lift)) * math.sin(a); w = np.cross(u, up); w /= np.linalg.norm(w); nrm = np.cross(w, u); b = .0135 * (1.08 - .35 * s); fall = (.10 + .30 * age) * l * g.uniform(.6, 1.4); k = len(V); q = g.random(2); turn = g.normal(0, .25); w, nrm = w * math.cos(turn) + nrm * math.sin(turn), nrm * math.cos(turn) - w * math.sin(turn)
            for f, z in ((0, .5), (.30, 1.0), (.68, .78), (1, 0)): c = p + u * l * f - np.array([0, 0, 1.0]) * fall * f * f; V += [c, c + w * b * z + nrm * b * z * .55, c - w * b * z + nrm * b * z * .55] if z else [c]
            for r in (0, 3): F += [(k + r, k + r + 1, k + r + 4, k + r + 3), (k + r, k + r + 3, k + r + 5, k + r + 2)]; v0, v1 = (0, .3) if r == 0 else (.3, .68); uv += [(.5, v0), (1, v0), (1, v1), (.5, v1), (.5, v0), (.5, v1), (0, v1), (0, v0)]
            F += [(k + 6, k + 7, k + 9), (k + 6, k + 9, k + 8)]; uv += [(.5, .68), (1, .68), (.5, 1), (.5, .68), (.5, 1), (0, .68)]; pc += [q] * 22
    o = _raw(f"frond {seed}", V, F, [stuff.make(dict(kind="leaf", foot="#55613a", tip="#8a985c", dry=.35))], uv=uv, smooth=False); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def boots(name, high, r_of, seed=0, step=.0105, wide=.068, tall=.15):
    """the trunk of a date palm: the cut feet of its old leaves in close spirals round it"""
    g = np.random.default_rng(seed); V, F, uv, pc, slot = [], [], [], [], []; n = 28; Z = np.linspace(0, high, 30)
    for z in Z: V += [(r_of(z) * .96 * math.cos(2 * math.pi * i / n), r_of(z) * .96 * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    for j in range(len(Z) - 1): F += [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for i in range(n)]
    F.append([(len(Z) - 1) * n + i for i in range(n)]); c = 4 * n * (len(Z) - 1) + n; uv += [(0, -.02)] * c; pc += [(.1, .1)] * c; slot += [0] * len(F); N = int((high - .02) / step)
    for q in range(N):
        z = .01 + q * step + g.normal(0, .006); top = max(0.0, 1 - (high - z) / .55); a0 = q * 2.39996 + g.normal(0, .05); r = r_of(z); hw = wide * g.uniform(.9, 1.1) * (1 + .15 * top); h = tall * g.uniform(.8, 1.15) * (1 + .55 * top); out = g.uniform(.030, .050) * (1 + 1.1 * top); k = len(V); rnd = (g.random() * (1 - .75 * top), g.random())
        skew, w = g.normal(0, .012) * (1 - .6 * top), g.uniform(.52, .76)
        for dz, dr, s in ((-.015, -.012, 1.0), (.45 * h, .45 * out, .97), (.90 * h, out, w + .06), (h, .86 * out, w), (h * .97, -.006, w + .04)):          # five points across: the outer two go into the trunk, so nobody sees behind it
            for e, q_ in ((-1.06, -.6), (-.92, .72), (0, 1.12), (.92, .72), (1.06, -.6)): a = a0 + (e * s + g.normal(0, .03)) * hw / r; rr = r + (dr * q_ if q_ > 0 else -.02) + g.normal(0, .0016); V.append((rr * math.cos(a), rr * math.sin(a), max(0, z + dz + skew * e * (dz > .5 * h) + g.normal(0, .003))))
        for j in range(4):
            for e in range(4): b = k + 5 * j + e; F.append((b, b + 1, b + 6, b + 5)); u0, u1 = (e / 2 - 1) * hw, (e / 2 - .5) * hw; v0, v1 = ((0, .42 * h), (.42 * h, .93 * h), (.93 * h, h), (h, h + .03))[j]; uv += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]; pc += [rnd] * 4; slot.append(1 if j == 3 else 0)
    o = _raw(name, V, F, [stuff.make(dict(kind="husk")), stuff.make(dict(kind="husk", old="#8a6f4d", grey="#b39a76", deep="#5d4a34"))], slot=slot, uv=uv, smooth=True); o.data.set_sharp_from_angle(angle=.6); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def palm(seed=0, high=4.45, crown=1.75):
    """a date palm: a trunk of old leaf feet, thicker under the crown; sixty leaves in one spiral from hanging to upright, the youngest still closed like a spear"""
    name = f"palm {seed} {high:.1f}"; c = bpy.data.collections.get(name)
    if c: return c
    c = bpy.data.collections.new(name); g = np.random.default_rng(seed); r_of = lambda z: .150 + .055 * math.exp(-z * 3.2) + .060 * math.exp(-max(0.0, high - .12 - z) * 4.0); o = bpy.data.objects.new(name + " trunk", boots(name + " trunk", high, r_of, seed)); c.objects.link(o); L = [frond(10 + k, crown * s, age=a) for k, (a, s) in enumerate(((.95, 1.0), (.70, 1.06), (.50, 1.06), (.32, 1.0), (.12, .86)))]; n = 64
    for k in range(n):
        f = k / (n - 1); up = math.radians(-42 + 122 * f ** .92 + g.normal(0, 3.5)); a = k * 2.39996 + g.normal(0, .07); r = .19 * (1 - f) + .015; o = bpy.data.objects.new(f"{name} leaf {k}", L[min(4, int(f * 5 + g.uniform(-.3, .3)) if f > .05 else 0)]); o.rotation_euler = (g.normal(0, .22), -up, a); o.location = (r * math.cos(a), r * math.sin(a), high - .16 + .30 * f); s = g.uniform(.93, 1.05); o.scale = (s, s, s); c.objects.link(o)
    return c


def hedge(line, z, wide=.8, high=1.4, seed=0, mat=None, leaf_=.040, many=2400, spec=None):
    """a clipped hedge along a line: three pieces of about a metre, set one after the other and turned round by chance"""
    g = np.random.default_rng(seed); k = max(1, round(line.length / 1.1)); L = line.length / k; kinds = []; out = []
    for q in range(min(3, k)):
        n = int((2 * high + wide) * (L + .06) * many); x = g.uniform(-L / 2 - .03, L / 2 + .03, n); t = g.random(n) * (2 * high + wide); side = np.where(t < high, -1, np.where(t < 2 * high, 1, 0)); deep = g.random(n) ** 1.7 * .16; wave = .022 * np.sin(x * 2 * np.pi / L + 1) * np.sin(t * 5 + q) + .018 * np.sin(x * 4 * np.pi / L + 2 * q) * np.cos(t * 9) + np.where(g.random(n) < .05, g.uniform(0, .07, n), 0)
        r = wide / 2 - deep + wave; C = np.where((side == 0)[:, None], np.c_[x, t - 2 * high - wide / 2, high - deep + wave], np.c_[x, side * r, np.where(t < high, t, t - high)]); e = np.clip((C[:, 2] - high + .10) / .10, 0, 1); C[:, 1] -= side * .05 * e ** 2; N = np.where((side == 0)[:, None], (0.0, 0.0, 1.0), np.c_[np.zeros(n), side, .25 * np.ones(n)]) + g.normal(0, .42, (n, 3)); N /= np.linalg.norm(N, axis=1)[:, None]; C[:, 2] = np.maximum(C[:, 2], .01); a, b, c = L / 2 + .02, wide / 2 - .13, high - .13
        kinds.append(_shrub(f"hedge {seed} {q}", _leaves(g, C, N, leaf_, deep), ([(-a, -b, 0), (a, -b, 0), (a, -b, c), (-a, -b, c), (-a, b, 0), (a, b, 0), (a, b, c), (-a, b, c)], [(0, 1, 2, 3), (5, 4, 7, 6), (3, 2, 6, 7), (4, 0, 3, 7), (1, 5, 6, 2)]), mat or stuff.make(spec or dict(kind="leaf", **BOX))))
    for j in range(k):
        p, d = (np.asarray(line.interpolate(min(max(v, 0), line.length)).coords[0]) for v in ((j + .5) * L, (j + .5) * L + .1)); d = d - p; out += copies(kinds[int(g.integers(len(kinds)))], [(*p, z, math.atan2(d[1], d[0]) + math.pi * int(g.integers(2)), 1.0)], collection("garden"), f"hedge {seed} {j}")
    return out


# ------------------------------------------------------------------ the land around
def field(n, k):
    """open land: grass, dry grass and darker spots that run into each other, no even green"""
    q = n.node("ShaderNodeNewGeometry", 0); a, b, c_ = n.noise(q, .035, 4.0, .6), n.noise(q, .22, 4.0, .62), n.noise(q, 3.0, 4.0, .65); c = n.mix(n.step(n.add(n.mul(a, .6), n.mul(b, .4)), .42, .60), k.get("green", "#56662f"), k.get("dry", "#878050"))
    if k.get("map"):                                            # the fields of country(): the picture lies on the world, 0..1 over its width
        p = n.split(q); w = n.t.nodes.new("ShaderNodeTexImage"); w.image = bpy.data.images[k["map"]]; w.extension = "EXTEND"; n.put(w, "Vector", n.xy(n.add(n.div(n.sub(p[0], k["at"][0]), k["wide"]), .5), n.add(n.div(n.sub(p[1], k["at"][1]), k["wide"]), .5))); c = n.mix(n.mul(n.step(n.add(n.mul(a, .6), n.mul(b, .4)), .42, .62), .62), w.outputs[0], "#938c5e"); n.end(Base_Color=n.tone(c, .80, n.mul(n.add(.66, n.mul(a, .62)), n.add(.70, n.mul(c_, .55)))), Roughness=.95, Specular_IOR_Level=.1, Normal=n.bump(c_, 1.0, .05)); return
    c = n.mix(n.step(b, .54, .70, 0.0, .7), c, k.get("dark", "#3a4824")); n.end(Base_Color=n.tone(c, 1.0, n.add(.60, n.mul(c_, .7))), Roughness=.95, Specular_IOR_Level=.1, Normal=n.bump(c_, 1.0, .05))


stuff.KINDS["field"] = field


def ground_plane(z=-.02, r=1520, hole=None, spec=None):
    from clay.solid import polys; from .tags import _tri
    g = box(-r, -r, r, r); g = g - hole if hole is not None else g; T = np.array([np.c_[t if np.cross(np.r_[t[1] - t[0], 0], np.r_[t[2] - t[0], 0])[2] > 0 else t[::-1], np.full(3, z)] for t in _tri(g)]); return mesh_object("far land", T, T[:, :, :2], np.zeros(len(T)), [stuff.make(spec or LAND)], col=collection("land"))


def pane(n, k):
    """a window of a house one does not look into: curtains at its sides, a dim room between them, the sky in the glass; a few have a lamp on, far weaker than the house of the picture. Map: 0..1 over the window"""
    u, v = n.uv(); w = n.uv("piece"); fold = n.mul(n.add(n.math("SINE", n.mul(n.add(u, n.mul(n.noise(n.xy(u, w[0]), 3.0), .16)), 95.0)), 1.0), .5); open_ = n.add(-.10, n.mul(w[0], .52)); side = n.math("ABSOLUTE", n.sub(u, n.add(.44, n.mul(w[1], .12)))); cloth_ = n.step(side, n.sub(open_, .012), n.add(open_, .012)); blind = n.math("GREATER_THAN", w[1], .72); down = n.step(v, n.add(.30, n.mul(w[0], .5)), n.add(.31, n.mul(w[0], .5))); cloth_ = n.math("MAXIMUM", n.mul(cloth_, n.sub(1.0, blind)), n.mul(blind, down))
    room = n.mix(n.step(v, .05, .95), "#1b1917", "#4a443c"); linen = n.tone(n.mix(blind, "#a9a397", "#8f8b82"), 1.0, n.add(.62, n.mul(fold, .38))); c = n.mix(cloth_, room, linen); on = n.math("LESS_THAN", n.frac(n.mul(n.add(w[0], w[1]), 7.31)), k.get("lit", .12))
    light_ = n.mul(on, n.mul(k.get("strength", .0045), n.add(n.mul(n.sub(1.0, cloth_), n.add(.35, n.mul(n.step(v, .2, 1.0), .75))), n.mul(cloth_, n.mul(n.add(.30, n.mul(fold, .22)), n.add(.45, n.mul(v, .7)))))))
    n.end(Base_Color=c, Roughness=.03, Specular_IOR_Level=.9, IOR=1.55, Emission_Color=n.node("ShaderNodeBlackbody", Temperature=k.get("kelvin", 3000)), Emission_Strength=light_, Normal=n.bump(n.noise(n.xy(u, v, n.mul(w[0], 9.0)), 1.6, 1.0), 1.0, .006))


def louvre(n, k):
    """the slats of a shutter, painted"""
    v = n.uv()[1]; f = n.frac(n.div(v, .052)); p = n.node("ShaderNodeTexCoord", 3); q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"]); n.end(Base_Color=n.tone(q, 1.0, n.mul(n.add(.45, n.mul(n.step(f, .0, .30), .55)), n.add(.88, n.mul(n.noise(p, 6.0, 3.0), .24)))), Roughness=.55, Specular_IOR_Level=.4, Normal=n.bump(n.mul(f, .024), 1.0, 1.0))


def pantiles(E, wall=1.0, wide=.23, long=.36):
    """clay tiles on one side of a roof, each a real piece: E: its corners, the eaves first (left, right), then the ridge -> triangles, for each one the two numbers of its tile"""
    E = np.asarray(E, float); u = E[1] - E[0]; L = np.linalg.norm(u); u /= L; n = np.cross(u, E[-1] - E[0]); n /= np.linalg.norm(n); s = np.cross(n, u); P = np.c_[(E - E[0]) @ u, (E - E[0]) @ s]; top = P[:, 1].max(); a, b = P[-1], P[2]; rng = np.random.default_rng(int(L * 100)); X, Y = [], []
    for y in np.arange(-.05, top - .10, long):
        f = np.clip((y + long * .5) / top, 0, 1); x0, x1 = P[0, 0] + (a[0] - P[0, 0]) * f, P[1, 0] + (b[0] - P[1, 0]) * f; x = np.arange(P[0, 0] + wide / 2, P[1, 0], wide); x = x[(x > x0 + .02) & (x < x1 - .02)]; X.append(x); Y.append(np.full(len(x), y))
    X, Y = np.concatenate(X), np.concatenate(Y); m = len(X)
    if not m: return np.zeros((0, 3, 3)), np.zeros((0, 2))
    t = np.linspace(-.5, .5, 6); arch = .062 * np.sqrt(np.clip(1 - (t / .40) ** 2, 0, 1)); g = rng.random((m, 2)); slip = rng.normal(0, .006, m); end = np.minimum(long + .04, top - Y); at = lambda k, y, z: E[0] + (X + t[k] * wide)[:, None] * u + (Y + y + slip)[:, None] * s + z * n; T = []
    for k in range(5):
        z0, z1 = arch[k], arch[k + 1]; a, b, c, d, e, f = at(k, 0, z0 + .040), at(k + 1, 0, z1 + .040), at(k + 1, end, z1 + .008), at(k, end, z0 + .008), at(k, .004, .0), at(k + 1, .004, .0); T += [np.stack(q, 1) for q in ((a, b, c), (a, c, d), (e, f, b), (e, b, a))]
    return np.concatenate(T), np.tile(g, (len(T), 1))


def pantile(n, k):
    """burnt clay: every tile a little lighter, darker, redder; grey where rain and lichen have been"""
    w = n.uv("piece"); p = n.node("ShaderNodeNewGeometry", 0); a, b = n.noise(p, .9, 4.0, .6), n.noise(p, 14.0, 3.0, .6); q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"]); c = n.tone(q, n.add(.80, n.mul(w[1], .35)), n.add(.66, n.mul(w[0], .62)), n.add(.488, n.mul(w[1], .018))); c = n.mix(n.mul(n.step(n.add(n.mul(a, .7), n.mul(b, .3)), .48, .68), .55), c, "#6f6a60"); n.end(Base_Color=c, Roughness=.88, Specular_IOR_Level=.25, Normal=n.bump(b, 1.0, .004))


def woods(n, k):
    """the crowns of far woods: every one with a green of its own, paler and bluer the farther they stand"""
    r = n.node("ShaderNodeObjectInfo", "Random"); g = n.node("ShaderNodeNewGeometry", 0); q = n.node("ShaderNodeVectorMath", None); q.operation = "LENGTH"; n.put(q, 0, g); d = q.outputs["Value"]; a = n.noise(g, .006, 3.0, .6); c = n.mix(n.add(n.mul(r, .5), n.mul(n.step(a, .35, .65), .5)), k.get("dark", "#43523a"), k.get("light", "#6d7a4e")); c = n.tone(c, .9, n.add(.72, n.mul(n.frac(n.mul(r, 7.31)), .5))); n.end(Base_Color=n.mix(n.step(d, 1350.0, 2400.0, .16, .58), c, "#728591"), Roughness=1.0, Specular_IOR_Level=0.0)


def housewall(n, k):
    """the render of a neighbour: an uneven coat, thin runs of rain; no wet foot, for that one is measured from the level 0 of the picture and these houses stand higher or lower"""
    p = n.node("ShaderNodeTexCoord", 3); a, b, c_ = n.noise(p, .35, 3.0), n.noise(p, 2.2, 4.0), n.noise(p, 160.0, 4.0, .65); u, v = n.uv(); r = n.noise(n.xy(n.mul(u, 9.0), n.mul(v, .35)), 1.0, 3.0, .6); q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"])
    n.end(Base_Color=n.tone(q, 1.0, n.sub(n.sub(1.0, n.mul(n.add(n.mul(a, .55), n.mul(b, .45)), .26)), n.mul(n.step(r, .60, .82), .08))), Roughness=.92, Specular_IOR_Level=.25, Normal=n.bump(n.add(n.mul(c_, .0022), n.mul(b, .0008)), 1.0, 1.0))


stuff.KINDS.update(pane=pane, louvre=louvre, pantile=pantile, woods=woods, housewall=housewall)
ROOFS = (("clay_roof_tiles_03", 1.0), ("roof_09", .64), ("clay_roof_tiles_02", 1.5), ("roof_07", 1.55))          # with a factor that makes a tile about 21 cm wide, as on any house


def house(at, size, floors=2, turn=0.0, seed=0, wall="#ddd6c9", roof="#8d5a45", lit=.12, near=True):
    """a finished, quiet neighbour: hip roof of clay tiles (near: every tile a piece of its own) with ridges, eaves, gutter and downpipes, windows with frames, curtains and sills, a door with a canopy and balconies on its front (local -y) and on some also at one side, a plinth, a chimney; louvred shutters only on some, a few of them closed; a few windows are lit in the evening"""
    g = np.random.default_rng(seed); w, d = size; h = 3.0 * floors + .35; c, s = math.cos(turn), math.sin(turn); z0 = at[2] if len(at) > 2 else 0; T, slot, own, rnd = [], [], {}, {}
    put = lambda p: (at[0] + p[0] * c - p[1] * s, at[1] + p[0] * s + p[1] * c, p[2] + z0)
    def quad(a, b, cc, dd, k): T.extend([(put(a), put(b), put(cc)), (put(a), put(cc), put(dd))]); slot.extend([k, k])
    def box_(lo, hi, k):
        (a, b, e), (a1, b1, e1) = lo, hi; P = [(a, b, e), (a1, b, e), (a1, b1, e), (a, b1, e), (a, b, e1), (a1, b, e1), (a1, b1, e1), (a, b1, e1)]; [quad(*(P[i] for i in f), k) for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
    def tube(a, b, r_, k, m=6):                                 # a round bar between two points: ridge tiles, pipes
        a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a); u = np.cross(d, (0, 0, 1.0) if abs(d[2]) < .9 else (1.0, 0, 0)); u /= np.linalg.norm(u); w_ = np.cross(d, u); R_ = [r_ * (math.cos(2 * math.pi * i / m) * u + math.sin(2 * math.pi * i / m) * w_) for i in range(m)]; [quad(tuple(a + R_[i]), tuple(a + R_[(i + 1) % m]), tuple(b + R_[(i + 1) % m]), tuple(b + R_[i]), k) for i in range(m)]
    def window(a, b, cc, dd): own[len(T)] = [(0, 0), (1, 0), (1, 1)]; own[len(T) + 1] = [(0, 0), (1, 1), (0, 1)]; rnd[len(T)] = rnd[len(T) + 1] = g.random(2); quad(a, b, cc, dd, 1)
    shut = g.random() < .38; solid = g.random() < .45          # shutters; balconies with a closed parapet, not with bars
    def side(o, u, n, long, main, front=False):
        o, u, n = map(np.array, (o, u, n)); P = lambda a, z, t=0.0: tuple(np.r_[o + u * a - n * t, z]); m = max(1, int(long / 3.3)); gap = long / m
        def slab(a0, a1, e0, e1, t0, t1, k): A = [P(a0, e0, t0), P(a1, e0, t0), P(a1, e1, t0), P(a0, e1, t0), P(a0, e0, t1), P(a1, e0, t1), P(a1, e1, t1), P(a0, e1, t1)]; [quad(*(A[i] for i in f), k) for f in ((0, 1, 2, 3), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2))]
        for i in range(m):
            a0, a1 = gap * i, gap * (i + 1); q = min(float(g.choice([1.1, 1.4, 1.7])), gap * .5); b0, b1 = (a0 + a1 - q) / 2, (a0 + a1 + q) / 2; z = 0.0; quad(P(a0, 0), P(b0, 0), P(b0, h), P(a0, h), 0); quad(P(b1, 0), P(a1, 0), P(a1, h), P(b1, h), 0)
            for f in range(floors):
                door = main and (f > 0) and (i % 2 == 0); entry = front and f == 0 and i == m // 2; e0, e1 = 3.0 * f + (.1 if door or entry else .95), 3.0 * f + 2.45; quad(P(b0, z), P(b1, z), P(b1, e0), P(b0, e0), 0); window(P(b0, e0, .16), P(b1, e0, .16), P(b1, e1, .16), P(b0, e1, .16)); [quad(*x, 0) for x in ((P(b0, e0), P(b1, e0), P(b1, e0, .16), P(b0, e0, .16)), (P(b0, e1, .16), P(b1, e1, .16), P(b1, e1), P(b0, e1)), (P(b0, e0), P(b0, e0, .16), P(b0, e1, .16), P(b0, e1)), (P(b1, e0, .16), P(b1, e0), P(b1, e1), P(b1, e1, .16)))]
                [slab(x0, x1, y0, y1, .10, .155, 3) for x0, x1, y0, y1 in ((b0, b0 + .06, e0, e1), (b1 - .06, b1, e0, e1), (b0 + .06, b1 - .06, e0, e0 + .06), (b0 + .06, b1 - .06, e1 - .06, e1), ((b0 + b1) / 2 - .035, (b0 + b1) / 2 + .035, e0 + .06, e1 - .06))]; slab(b0 - .06, b1 + .06, e0 - .05, e0, -.05, .02, 3); z = e1
                if entry: slab(b0 + .06, b1 - .06, e0 + .06, e1 - .06, .08, .15, 5); slab(b0 - .45, b1 + .45, 2.62, 2.74, -1.05, .0, 3); slab(b0 - .25, b1 + .25, -.3, .10, -.75, .0, 7)
                if shut and not door and not entry and g.random() < .93:
                    if g.random() < .13: slab(b0 + .02, b1 - .02, e0 + .02, e1 - .02, .03, .07, 4); continue          # closed
                    for x in (b0 - q / 2 - .02, b1 + .02): slab(x + .05, x + q / 2 - .05, e0 + .06, e1 - .06, -.036, -.005, 4); [slab(x0, x1, y0, y1, -.050, -.005, 5) for x0, x1, y0, y1 in ((x, x + .055, e0, e1), (x + q / 2 - .055, x + q / 2, e0, e1), (x + .055, x + q / 2 - .055, e0, e0 + .07), (x + .055, x + q / 2 - .055, e1 - .07, e1), (x + .055, x + q / 2 - .055, (e0 + e1) / 2 - .03, (e0 + e1) / 2 + .03))]
                if door: slab(b0 - .5, b1 + .5, 3.0 * f - .06, 3.0 * f + .10, -1.25, .0, 0)
                if door and solid: slab(b0 - .5, b1 + .5, 3.0 * f + .10, 3.0 * f + 1.0, -1.25, -1.13, 0); [slab(x, x + .12, 3.0 * f + .10, 3.0 * f + 1.0, -1.13, .0, 0) for x in (b0 - .5, b1 + .38)]
                elif door: [slab(x, x + .02, 3.0 * f + .1, 3.0 * f + 1.05, -1.22, -1.20, 6) for x in np.arange(b0 - .48, b1 + .49, .12)]; [slab(x, x + .02, 3.0 * f + .1, 3.0 * f + 1.05, t - .02, t, 6) for x in (b0 - .49, b1 + .47) for t in np.arange(-1.08, 0, .12)]; slab(b0 - .5, b1 + .5, 3.0 * f + 1.03, 3.0 * f + 1.07, -1.23, -1.19, 6); [slab(x, x + .04, 3.0 * f + 1.03, 3.0 * f + 1.07, -1.23, .0, 6) for x in (b0 - .5, b1 + .46)]
            quad(P(b0, z), P(b1, z), P(b1, h), P(b0, h), 0)
        slab(0, long, -2.6, .45, -.02, .0, 7)
    X, Y = w / 2, d / 2; more = int(g.integers(4)); side((-X, -Y), (1, 0), (0, -1), w, True, True); side((X, -Y), (0, 1), (1, 0), d, more == 1); side((X, Y), (-1, 0), (0, 1), w, more == 0); side((-X, Y), (0, -1), (-1, 0), d, more == 2); o = .6; A_, B_ = X + o, Y + o; r = min(A_, B_) * .46; k = abs(A_ - B_) + .01; R = [(-k, 0, h + .12 + r), (k, 0, h + .12 + r)] if X > Y else [(0, -k, h + .12 + r), (0, k, h + .12 + r)]; e_ = h + .12; E = [(-A_, -B_, e_), (A_, -B_, e_), (A_, B_, e_), (-A_, B_, e_)]
    if X > Y: quad(E[0], E[1], R[1], R[0], 2); quad(E[2], E[3], R[0], R[1], 2); T += [(put(E[1]), put(E[2]), put(R[1])), (put(E[3]), put(E[0]), put(R[0]))]
    else: quad(E[1], E[2], R[1], R[0], 2); quad(E[3], E[0], R[0], R[1], 2); T += [(put(E[0]), put(E[1]), put(R[0])), (put(E[2]), put(E[3]), put(R[1]))]
    slot.extend([2, 2]); quad((-A_, -B_, h), (-A_, B_, h), (A_, B_, h), (A_, -B_, h), 3); [quad((a[0], a[1], h), (b[0], b[1], h), b, a, 6) for a, b in zip(E, E[1:] + E[:1])]; cx = X * .3; box_((cx, -.3, h + r * .5), (cx + .6, .3, h + r + .62), 0); box_((cx - .07, -.37, h + r + .62), (cx + .67, .37, h + r + .72), 7); [tube((cx + .16 + .28 * i, 0, h + r + .7), (cx + .16 + .28 * i, 0, h + r + .98), .09, 8) for i in (0, 1)]
    up_ = lambda p: (p[0], p[1], p[2] + .05); [tube(up_(a), up_(b), .115, 8) for a, b in ((R[0], R[1]), *(((E[0], R[0]), (E[3], R[0]), (E[1], R[1]), (E[2], R[1])) if X > Y else ((E[0], R[0]), (E[1], R[0]), (E[2], R[1]), (E[3], R[1]))))]; [tube((a[0] * 1.008, a[1] * 1.008, e_ - .06), (b[0] * 1.008, b[1] * 1.008, e_ - .06), .065, 6) for a, b in zip(E, E[1:] + E[:1])]
    for x_, y_ in ((-X - .06, -Y + .25), (X + .06, Y - .25)): tube((x_, y_, .1), (x_, y_, h - .45), .045, 6); tube((x_, y_, h - .45), (x_ + math.copysign(o - .08, x_), y_, h + .04), .045, 6)
    paint_ = str(g.choice(["#6d6a5c", "#7a6d5c", "#5d6259", "#857c6c", "#54493f", "#736a62"])); S_ = [pantiles([put(p) for p in q]) for q in (((E[0], E[1], R[1], R[0]), (E[2], E[3], R[0], R[1]), (E[1], E[2], R[1], R[1]), (E[3], E[0], R[0], R[0])) if X > Y else ((E[1], E[2], R[1], R[0]), (E[3], E[0], R[0], R[1]), (E[0], E[1], R[0], R[0]), (E[2], E[3], R[1], R[1])))] if near else []; T = np.array(T, float); few = len(T); T = np.vstack([T, *(q[0] for q in S_)]); slot.extend([9] * (len(T) - few)); n_ = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n_ /= np.maximum(np.linalg.norm(n_, axis=1), 1e-9)[:, None]; uv = np.zeros((len(T), 3, 2)); up = np.abs(n_[:, 2]) > .35; a = np.stack([-n_[:, 1], n_[:, 0]], 1); a /= np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]; uv[..., 0] = np.einsum("ijk,ik->ij", T[:, :, :2], a); uv[..., 1] = np.where(up[:, None], np.einsum("ijk,ik->ij", T, np.cross(n_, np.c_[a, np.zeros(len(a))])), T[:, :, 2]); pc = np.zeros((len(T), 2))
    for i, q in own.items(): uv[i] = q; pc[i] = rnd[i]
    if near: pc[few:] = np.vstack([q[1] for q in S_])
    return mesh_object(f"neighbour {seed}", T, uv, slot, [stuff.make(m) for m in (dict(kind="housewall", colour=wall), dict(kind="pane", lit=lit), dict(kind="photo", tex=ROOFS[seed % len(ROOFS)][0], scale=ROOFS[seed % len(ROOFS)][1], res="1k", to=roof, much=.30, val=.80, relief=1.0, deep=.03), dict(kind="lacquer", colour="#e8e6e0"), dict(kind="louvre", colour=paint_), dict(kind="lacquer", colour=paint_, gloss=.3), dict(kind="lacquer", colour="#3a3c3d", gloss=.4), dict(kind="housewall", colour="#a59c8e"), dict(kind="lacquer", colour=roof, gloss=.1), dict(kind="pantile", colour=roof))], piece=pc, col=collection("land"))


def _leaves(g, C, N, leaf_, deep, up=.35):
    """a leaf of six corners at every point C, its face turned to N -> corners, faces, map, "piece" (new shoots light, leaves inside the shrub darker). deep: how far each one sits under the outside (m)"""
    n = len(C); U = np.cross(N, g.normal(0, 1, (n, 3))) + (0, 0, up); U -= N * (U * N).sum(1)[:, None]; U /= np.linalg.norm(U, axis=1)[:, None]; W = np.cross(N, U); l = (leaf_ * g.uniform(.7, 1.15, n))[:, None]; b = l * .27
    P = np.stack([C, C + U * l * .34 + W * b + N * b * .28, C + U * l * .70 + W * b * .74 + N * b * .20, C + U * l - N * l * .10, C + U * l * .70 - W * b * .74 + N * b * .20, C + U * l * .34 - W * b + N * b * .28], 1).reshape(-1, 3); k = np.arange(n)[:, None] * 6; F = np.concatenate([k + [0, 1, 2, 3], k + [0, 3, 4, 5]], 1).reshape(-1, 4)
    uv = np.tile(np.array([(.5, 0), (1, .34), (1, .7), (.5, 1), (.5, 0), (.5, 1), (0, .7), (0, .34)], np.float32), (n, 1)); young = np.clip(1 - deep * 5, 0, 1) * g.random(n) ** .5; return P, F, uv, np.repeat(np.c_[young * .97, np.clip(1.05 - deep * 4.2 + g.normal(0, .15, n), 0, 1.15)], 8, axis=0)


def _shrub(name, parts, core, mat):
    """leaves and the dark inside behind them (nobody looks through a shrub) as one mesh"""
    P, F, uv, pc = parts; Q, G_ = core; F = np.vstack([F, np.asarray(G_) + len(P)]); m = len(G_); P = np.vstack([P, Q]); o = _raw(name, P, F, [mat, stuff.make(dict(kind="field", green="#1a230f", dry="#222a13", dark="#10160a"))], slot=np.r_[np.zeros(len(F) - m, int), np.ones(m, int)], uv=np.vstack([uv, np.zeros((4 * m, 2))])); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.vstack([pc, np.zeros((4 * m, 2))]).astype(np.float32).ravel()); me = o.data; bpy.data.objects.remove(o); return me


def bush(name, r=1.0, h=1.2, leaf_=.042, many=2600, seed=0, loose=.5, mat=None, spec=None):
    """one shrub: leaves all over an uneven body. r, h: metres; leaf_: length of a leaf; many: leaves per m2; loose: 0 = clipped, 1 = as it grows"""
    g = np.random.default_rng(seed); lob = [(g.normal(0, 1, 3), g.uniform(.5, 1)) for _ in range(9)]; lob = [(d / np.linalg.norm(d), k) for d, k in lob]; body = lambda D: 1 - .16 * loose + loose * sum(.20 * k * np.exp(-((1 - D @ d) / .16)) for d, k in lob)
    n = int(2 * math.pi * r * (r + h) / 2 * many * 1.12); u = g.random(n) ** .9 * 1.12 - .12; a = g.uniform(0, 2 * np.pi, n); s = np.sqrt(np.maximum(1 - u * u, 0)); D = np.c_[s * np.cos(a), s * np.sin(a), u]; fine = 1 + (.035 + .05 * loose) * np.sin(9 * D[:, 0] + 3 + seed) * np.sin(8 * D[:, 1] + 1) * np.sin(7 * D[:, 2] + 2)
    t = min(.14, .22 * r); S = D * (body(D) * fine)[:, None] * (r, r, h); deep = g.random(n) ** 1.25 * t; C = S * (1 - deep / np.linalg.norm(S, axis=1))[:, None] + (0, 0, .04 * h); C[:, 2] = np.maximum(C[:, 2], .01)          # the leaves stand in a coat of the same depth all over, or the top of a high shrub is a loose cloud
    N = D / (r, r, h); N /= np.linalg.norm(N, axis=1)[:, None]; N = N + g.normal(0, .42 + .15 * loose, (n, 3)); N /= np.linalg.norm(N, axis=1)[:, None]
    m, q = 14, 10; E = np.linspace(-.12, math.pi / 2, q + 1); A = 2 * np.pi * np.arange(m) / m; Q = np.vstack([(lambda d: (lambda q: q * (1 - 1.12 * t / np.linalg.norm(q, axis=1))[:, None] + (0, 0, .04 * h))(d * body(d)[:, None] * (r, r, h)))(np.c_[math.cos(e) * np.cos(A), math.cos(e) * np.sin(A), np.full(m, math.sin(e))]) for e in E]); Q[:, 2] = np.maximum(Q[:, 2], -.02)
    parts = _leaves(g, C, N, leaf_, deep); k = int(2 * math.pi * r * (r + h) / 2 * 26 * loose)
    if k:                                                      # new shoots that stand out of it: each one a twig with leaves on both sides
        i = g.choice(n, k); d = S[i] / (r * r, r * r, h * h) + (0, 0, .7 / h) + g.normal(0, .35 / r, (k, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; l = np.minimum(g.uniform(1.5, 5.0, k)[:, None] * leaf_ * (.5 + .5 * loose), .19); a = S[i] * .97 + (0, 0, .04 * h); a[:, 2] = np.maximum(a[:, 2], .02); m_ = 7; u = np.linspace(.15, 1, m_)[None, :, None]; c_ = (a[:, None] + d[:, None] * l[:, None] * u).reshape(-1, 3); w = np.cross(d, g.normal(0, 1, (k, 3))); w /= np.linalg.norm(w, axis=1)[:, None]; side = np.where(np.arange(m_) % 2, 1.0, -1.0)[None, :, None]; more = _leaves(g, c_, (d[:, None] * .5 + np.cross(d, w)[:, None] * side + w[:, None] * .3).reshape(-1, 3) + g.normal(0, .25, (k * m_, 3)), leaf_ * .8, np.zeros(k * m_)); q_ = w * .0011 * leaf_ / .042; T_ = np.stack([a - q_, a + q_, a + d * l + q_ * .5, a + d * l - q_ * .5], 1).reshape(-1, 3); b = len(parts[0]); c = b + len(more[0])
        parts = np.vstack([parts[0], more[0], T_]), np.vstack([parts[1], more[1] + b, np.arange(k)[:, None] * 4 + [0, 1, 2, 3] + c]), np.vstack([parts[2], more[2], np.zeros((4 * k, 2), np.float32)]), np.vstack([parts[3], more[3], np.tile([.2, .35], (4 * k, 1))])
    return _shrub(name, parts, (Q, [(j * m + i, j * m + (i + 1) % m, j * m + m + (i + 1) % m, j * m + m + i) for j in range(q) for i in range(m)]), mat or stuff.make(spec or dict(kind="leaf", **BOX)))


def thicket(name, r=1.0, h=1.6, leaf_=.06, many=800, seed=0, spec=None):
    """a shrub as it grows by itself: five to eight crowns side by side, different in height, with shoots that stand out. No ball and no cone"""
    g = np.random.default_rng(seed); n = int(g.integers(5, 9)); L = []; P, F, uv, pc = [], [], [], []; Q, G_ = [], []; b = 0
    for i in range(n): a = 2.4 * i + g.normal(0, .4); d = r * .70 * math.sqrt((i + .25) / n); k = r * g.uniform(.36, .58); H = h * g.uniform(.50, 1.0) * (1 - .22 * d / r); L.append((np.array([d * math.cos(a), d * math.sin(a), H * .50]), np.array([k, k * g.uniform(.8, 1.2), H * .52])))
    for i, (c, e) in enumerate(L):
        m = int(4 * math.pi * ((e[0] * e[1]) ** 1.6 / 3 + 2 * (e[0] * e[2]) ** 1.6 / 3) ** (1 / 1.6) * many); D = g.normal(0, 1, (m, 3)); D /= np.linalg.norm(D, axis=1)[:, None]; lump = 1 + .11 * np.sin(5 * D[:, 0] + i) * np.sin(4 * D[:, 1] + 2 * i) + .09 * np.sin(9 * D[:, 2] + 3 * D[:, 0] + i); deep = g.random(m) ** 1.4 * .16; out = np.where(g.random(m) < .10, g.uniform(0, .20, m), 0) * np.clip(D[:, 2] + .6, 0, 1)
        S = c + D * e * lump[:, None]; C = S - D * (deep - out)[:, None]; ok = C[:, 2] > .02
        for j, (c2, e2) in enumerate(L): ok &= (j == i) | (np.linalg.norm((C - c2) / e2, axis=1) > .86)
        C, D, deep = C[ok], D[ok], deep[ok]; N = D / e; N /= np.linalg.norm(N, axis=1)[:, None]; N = N + g.normal(0, .55, N.shape); N /= np.linalg.norm(N, axis=1)[:, None]; q = _leaves(g, C, N, leaf_, deep); P.append(q[0]); F.append(q[1] + b); uv.append(q[2]); pc.append(q[3]); b += len(q[0])
        w, z = 9, 6; E = [(math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)) for t in np.linspace(.02, math.pi - .02, z) for a in 2 * np.pi * np.arange(w) / w]; o = len(Q) * w * z; V = c + np.array(E) * np.maximum(e - .15, e * .55); V[:, 2] = np.maximum(V[:, 2], -.02); Q.append(V); G_ += [(o + s * w + a, o + s * w + w + a, o + s * w + w + (a + 1) % w, o + s * w + (a + 1) % w) for s in range(z - 1) for a in range(w)]
    return _shrub(name, (np.vstack(P), np.vstack(F), np.vstack(uv), np.vstack(pc)), (np.vstack(Q), G_), stuff.make(spec or dict(kind="leaf", **WILD)))


def mixed(items, name="mixed shrubs", seed=4):
    """loose shrubs of three kinds at given places. items: (x, y, radius, height, z)"""
    g = np.random.default_rng(seed); S = [thicket(f"{name} {k}", .5, h, .040, 1700, seed * 10 + k, dict(kind="leaf", **MIXED[k % 3])) for k, h in enumerate((.70, .85, .60, .95, .75))]; H = (.70, .85, .60, .95, .75); col = collection("garden"); out = []
    for x, y, r, h, z in items: k = int(g.integers(5)); f = r / .5 * g.uniform(.94, 1.10); out += copies(S[k], [(x, y, z - .02, g.uniform(0, 6.28), (f, f, h / H[k] * g.uniform(.80, 1.15)))], col, name)
    return out


def onward(line, k=400.0):
    """the axis of a street carried straight on at both ends"""
    a, b = (np.asarray(line.coords[i][:2]) for i in (0, -1)); d = (b - a) / np.hypot(*(b - a)); return LineString([a - d * k, b + d * k])


def facing(d):
    """the direction (degrees) of a car whose front looks along the vector d"""
    return math.degrees(math.atan2(d[0], -d[1]))


BOX = dict(foot="#3d4f26", tip="#6f8a3f", dry=.75, straw="#9db258", patch=.35)         # box, privet: dark leaves, light green new shoots
WILD = dict(foot="#46552f", tip="#7f9150", dry=.7, straw="#a9b06a", patch=.5)          # what grows by itself farther away
MIXED = [WILD, dict(foot="#37472c", tip="#62794a", dry=.5, straw="#8a9a5c", patch=.4), dict(foot="#525c3a", tip="#93a06a", dry=.8, straw="#b8b67c", patch=.5)]          # three kinds of shrub side by side: olive, dark, grey-green


def bushes(items, name="bushes", mat=None, seed=3, leaf_size=1.0, dense=1.0, loose=.5, spec=None):
    """round shrubs. items: (x, y, radius, height [, z]); spec: a leaf or a list of leaves, one for each kind. Three shrubs are made for each size and stand there many times, turned: light in memory"""
    g = np.random.default_rng(seed); items = [q for q in items if q[2] > .05]; made = {}; out = []; col = collection("garden")
    for k, q in enumerate(items):
        x, y, r, h = q[:4]; z = q[4] if len(q) > 4 else 0; w = min((.18, .30, .50, .85, 1.3), key=lambda v: abs(math.log(v / r))); j = int(g.integers(0, 3 if len(items) > 5 else 2)); f = min((.7, 1.1, 1.6, 2.4), key=lambda v: abs(math.log(v * r / h)))
        if (w, f, j) not in made: made[w, f, j] = bush(f"{name} {w} {f} {j}", w, w * f, .042 * leaf_size, min(2600 * dense / leaf_size ** 2, 26000 / (w * w * 3.14 * (1 + f))), seed * 100 + j, loose, mat, spec[j % len(spec)] if isinstance(spec, list) else spec)
        out += copies(made[w, f, j], [(x, y, z, g.uniform(0, 6.28), (r / w, r / w, h / (w * f)))], col, f"{name} {k}")
    return out


def lavender(items, name="lavender", seed=8):
    """grey-green cushions with flower spikes on thin stems"""
    g = np.random.default_rng(seed); src = []
    for k in range(3):
        a = tuft(seed * 10 + k, n=260, size=.20, high=.34, mat=stuff.make(dict(kind="leaf", foot="#66704f", tip="#93a07c", dry=.05, patch=.3))); src.append(a)
    for k in range(3):
        V, F, uv, pc = [], [], [], []; r = np.random.default_rng(seed + 90 + k)
        for _ in range(34):
            x, y = r.normal(0, .07, 2); a = math.atan2(y, x) + r.normal(0, .3); l = r.uniform(.42, .60); t = r.uniform(.15, .40); top = np.array([x + math.cos(a) * l * t, y + math.sin(a) * l * t, l * math.cos(t)]); low = np.array([x * .5, y * .5, .12]); d = (top - low) / np.linalg.norm(top - low); w = np.cross(d, r.normal(0, 1, 3)); w /= np.linalg.norm(w); q = r.random(2); c = len(V); V += [low - w * .001, low + w * .001, top + w * .001, top - w * .001]; F.append((c, c + 1, c + 2, c + 3)); uv += [(0, 0), (1, 0), (1, .3), (0, .3)]; pc += [q] * 4; s_ = r.uniform(.045, .075)
            for h in np.linspace(0, 1, 9): b = top - d * s_ * (1 - h); m = np.cross(d, r.normal(0, 1, 3)); m /= np.linalg.norm(m); e = b + m * .0075 * (1.1 - .6 * h) + d * .009; c = len(V); n_ = np.cross(d, m) * .004; V += [b, e + n_, e + d * .004, e - n_]; F.append((c, c + 1, c + 2, c + 3)); uv += [(.5, .8), (1, .95), (.5, 1), (0, .95)]; pc += [q] * 4
        o = _raw(f"spikes {k}", V, F, [stuff.make(dict(kind="leaf", foot="#7f8a68", tip="#7c7199", dry=.9, straw="#958fa2", patch=.2))], uv=uv); o.data.uv_layers.new(name="piece").data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); src.append(o.data); bpy.data.objects.remove(o)
    P = []
    for q in items:
        x, y, r_ = q[:3]
        for _ in range(max(3, int(9 * r_ / .3))): a, d = g.uniform(0, 6.28), r_ * .8 * math.sqrt(g.random()); P += [(x + d * math.cos(a), y + d * math.sin(a), q[4] if len(q) > 4 else 0, g.uniform(0, 6.28), size, 0, k) for size in (g.uniform(.72, 1.12),) for k in (int(g.integers(0, 3)), int(g.integers(3, 6)))]
    return scatter(name, src, P)


def tall_grass(items, name="grasses", seed=5, mat=None):
    """ornamental grass: arching blades with pale tips"""
    mat = mat or stuff.make(dict(kind="leaf", foot="#5b6a33", tip="#a9a566", dry=.8)); src = [tuft(seed * 10 + k, n=170, size=.16, high=.62, mat=mat) for k in range(3)]; g = np.random.default_rng(seed); return scatter(name, src, [(q[0], q[1], q[4] if len(q) > 4 else 0, g.uniform(0, 6.28), q[3] / .62 * g.uniform(.9, 1.15), g.normal(0, .05), g.integers(0, 3)) for q in items])


def soil(area, z=.012, spec=None, name="soil"):
    """earth, bark or gravel over the ground of a bed"""
    from .tags import _tri
    T = np.array([np.c_[t if (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] > 0 else t[::-1], np.full(3, z)] for t in _tri(area)]); return mesh_object(name, T, T[:, :, :2], np.zeros(len(T)), [stuff.make(spec or dict(kind="photo", tex="wood_chips", val=.8))], col=collection("garden"))


def kept_in(q, beds):
    """a plant that would grow over the edge of its bed moves in"""
    b = min(beds, key=lambda b: b.distance(Point(q[:2])), default=None); f = None if b is None else b.buffer(-min(q[2] * .85, .3)); return q if f is None or f.is_empty or f.contains(Point(q[:2])) else (*f.exterior.interpolate(f.exterior.project(Point(q[:2]))).coords[0], *q[2:])


def holes(part):
    """the planted fields inside the edges of beds, as drawn"""
    from .tags import cut_at
    b = part.solid.bounding_box(); g = cut_at([part], (b[2] + b[5]) / 2); from clay.solid import polys
    return [Polygon(r) for q in polys(g) for r in q.interiors]


# ------------------------------------------------------------------ to the horizon
WOOD = (("bk:4c89fc98-7e5a-4362-9523-dadf6717a9bd", 15.17, 8.0, 13.0, .24), ("bk:e7032d9a-31fe-4a70-b305-3fefab646877", 15.23, 7.5, 12.0, .22), ("bk:e1c396d9-e0d3-456f-a2f6-4702b3e2c228", 10.53, 7.0, 11.0, .20), ("bk:16d6a762-2641-4455-b724-b09351827478", 13.09, 6.5, 10.5, .18), ("tree_small_02", 4.65, 3.8, 5.6, .10), ("island_tree_02", 3.41, 3.2, 4.4, .06))          # the trees around: model, its own height, from and to which height it stands there, how often. Two maples, two silver maples, two small ones
LAND = dict(kind="field")          # the ground out to the horizon; country() puts the picture of the fields into it


def country(plot, near=70.0, seed=5, r=1560.0, step=(135.0, 180.0)):
    """the plan of the land around: irregular fields up to the horizon. It makes their picture for the ground (LAND) and gives the hedgerows between them [(a, b)] and the small woods (outlines). near: metres round the plot that stay plain grass"""
    from PIL import Image, ImageDraw
    g = np.random.default_rng(seed); c = np.asarray(plot.centroid.coords[0]); t = g.uniform(.2, .5); u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)]); n, m = (int(r / k) + 2 for k in step); N = 2048; free = plot.buffer(near); rows, woods = [], []
    X = {(i, j): c + u * ((i + .5 + g.normal(0, .13)) * step[0]) + v * ((j + .5 + g.normal(0, .13)) * step[1]) for i in range(-n, n + 1) for j in range(-m, m + 1)}; im = Image.new("RGB", (N, N), "#66743f"); d = ImageDraw.Draw(im); px = lambda p: tuple(float(q) for q in ((p[0] - c[0]) / (2 * r) * N + N / 2, N / 2 - (p[1] - c[1]) / (2 * r) * N))
    for (i, j), p in X.items():
        if (i + 1, j + 1) not in X: continue
        q = [p, X[i + 1, j], X[i + 1, j + 1], X[i, j + 1]]; F = Polygon(q)
        if F.intersects(free): continue
        far = free.distance(F); wood = g.random() < .10 and 170 < far < 1250; col = "#46522b" if wood else str(g.choice(["#5d7034", "#6f7f3c", "#50652f", "#7b8848", "#a3955b", "#b0a067", "#8d8a4e", "#82704f"], p=(.18, .17, .13, .13, .13, .10, .10, .06))); d.polygon([px(k) for k in q], fill=col); wood and woods.append(F.buffer(-6))
    for (i, j), p in X.items():
        for q in ((i + 1, j), (i, j + 1)):
            if q in X and g.random() < .62: rows.append((p, X[q]))
    old = bpy.data.images.get("country"); old and bpy.data.images.remove(old); a = np.ones((N // 2, N // 2, 4), np.float32); a[..., :3] = np.asarray(im.resize((N // 2, N // 2), Image.LANCZOS), np.float32)[::-1] / 255; o = bpy.data.images.new("country", N // 2, N // 2); o.pixels.foreach_set(a.ravel()); o.update(); o.pack(); LAND.clear(); LAND.update(kind="field", map="country", at=[round(float(q), 1) for q in c], wide=2 * r); return rows, woods


def tree(k):
    """one of WOOD as a collection standing on the origin, and its own height"""
    return plant(WOOD[k][0], "1k", most=260000 if not WOOD[k][0].startswith("bk:") else 1000000)[0], WOOD[k][1]


def countryside(plot, near, rows, woods, free, zed, seed=6):
    """what grows on the land between the last neighbours and the hills: hedgerows of shrubs with trees in them, lines of trees, small woods; light copies of the trees that stand near"""
    g = np.random.default_rng(seed); src = [tree(k)[0].objects[0].data for k in range(4)]; high = [w[1] for w in WOOD[:4]]; T, S = [], []; edge = plot.buffer(near); c = np.asarray(plot.centroid.coords[0])
    def put(p, lo, hi, out=T, many=4, own=None):
        d = float(np.hypot(*(p - c)))
        if d > 1440 or edge.contains(Point(p)) or (free is not None and free.distance(Point(p)) < 5): return
        w = int(g.integers(0, many)); out.append((*p, zed(p) - .1, g.uniform(0, 6.28), g.uniform(lo, hi) / (high[w] if own is None else own), g.normal(0, .02), w))
    for a, b in rows:
        far = float(np.hypot(*((a + b) / 2 - c))); L = float(np.hypot(*(b - a))); dense = g.choice([.25, .6, 1.0]); u = (b - a) / L
        if far > 1440: continue
        for s in np.arange(4, L - 4, 6.5):
            if g.random() < dense: put(a + u * (s + g.uniform(-2, 2)) + g.normal(0, .9, 2), 7, 13)
        if far < 620:
            for s in np.arange(1, L - 1, 2.1): g.random() < .9 and put(a + u * s + g.normal(0, .5, 2), 1.8, 3.4, S, 4, 2.2)
    for w in woods:
        x0, y0, x1, y1 = w.bounds; P = np.array([(x, y) for x in np.arange(x0, x1, 8.5) for y in np.arange(y0, y1, 8.5)]); P = P + g.uniform(-3, 3, P.shape); [put(p, 9, 15) for p in P[contains_xy(w, P[:, 0], P[:, 1])]]
    L_ = collection("land"); scatter("country trees", src, T, L_); scatter("country shrubs", [thicket(f"country shrub {k}", 1.5, 2.2, .10, 260, 60 + k, dict(kind="leaf", **MIXED[k % 3])) for k in range(4)], S, L_)


def air(c, z=0.0):
    """the air between the eye and the far land: four thin veils round the plot, each a little of the light of the day, so that what is far is paler. Only looks and mirrors see them; they throw no shadow"""
    for k, (r, a) in enumerate(((300, .045), (520, .07), (850, .09), (1300, .12))):
        n = 96; w = 2 * np.pi * np.arange(n) / n; V = [(c[0] + r * math.cos(q), c[1] + r * math.sin(q), h) for h in (z - 60, z + 15, z + 190) for q in w]; F = [(j * n + i, j * n + (i + 1) % n, j * n + n + (i + 1) % n, j * n + n + i) for j in range(2) for i in range(n)]; uv = [(0, q) for f in F for q in ((0, 0, 0, 0) if f[0] < n else (0, 0, 1, 1))]
        o = _raw(f"air {k}", V, F, [stuff.make(dict(kind="air", much=a))], uv=uv, col=collection("land")); o.visible_shadow = o.visible_diffuse = False


def air_(n, k):
    """a veil of haze: almost nothing, lit by sun and sky, fading upwards"""
    v = n.uv()[1]; d = n.node("ShaderNodeBsdfDiffuse", Color=stuff.rgb("#b9c4d2")); t = n.node("ShaderNodeBsdfTranslucent", Color=stuff.rgb("#b9c4d2")); b = n.node("ShaderNodeMixShader", None); n.put(b, 0, .5); n.put(b, 1, d); n.put(b, 2, t); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, n.mul(n.math("POWER", n.sub(1.0, v), 2.0), k["much"])); n.put(m, 1, n.node("ShaderNodeBsdfTransparent")); n.put(m, 2, b.outputs[0]); n.close(m.outputs[0])


stuff.KINDS["air"] = air_


def ways(W, hole, z):
    """the streets go on beyond the modelled ground until trees hide them: asphalt, a kerb on both sides, the line in the middle. W: [(axis, width)]"""
    from .tags import _tri
    def flat(area, h, spec, name): T = [np.c_[t if (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] > 0 else t[::-1], np.full(3, h)] for t in _tri(area)]; T and mesh_object(name, np.array(T), np.array(T)[:, :, :2], np.zeros(len(T)), [stuff.make(spec)], col=collection("land"))
    A_ = unary_union([a.buffer(w / 2, cap_style=2, join_style=2) for a, w in W]); out = A_ - hole
    if out.is_empty: return A_
    flat(out, z, ASPHALT, "ways"); flat((A_.buffer(.15, join_style=2) - A_) - hole, z + .10, dict(kind="render", colour="#8f8c84", weather=1.5), "kerbs of the ways"); [flat(unary_union([LineString([a.interpolate(s), a.interpolate(s + 3)]).buffer(.06, cap_style=2) for s in np.arange(0, a.length - 3, 6)]) - hole, z + .006, dict(kind="lacquer", colour="#d5d3ca", gloss=.2), "lines of the ways") for a, w in W if w > 7]; return A_


ASPHALT = dict(kind="photo", tex="asphalt_04", val=.75)


def quarter(plot, taken, seed=1, eye=None, first=24.0, z=0.0, ground=None, floors=(1, 2, 2, 3), streets=None, houses=()):
    """the neighbourhood: hedges and groups of shrubs where the next plots begin, quiet houses with trees between them, then fields with hedgerows and small woods up to the hills. taken: ground that stays free (roads, the plot); eye: ground that must stay free for cameras (an outline);
    ground: f(x, y) -> level of the land where it is not z; floors: how high the neighbours are; streets: outline of the roads, no shrub stands at their kerb; houses: (x, y, wide, deep, floors, direction in degrees of the front, 0 = -y) of some that have to stand at a place"""
    zed = (lambda p: z) if ground is None else lambda p: float(ground(p[0], p[1])); tall = max(floors) > 3
    taken = taken if eye is None else taken | eye; g = np.random.default_rng(seed); L = collection("land"); used = []; trees = []; front = []; yards = []; W = ("#cfc6b6", "#dcd6c9", "#bfb09a", "#d3cfc6", "#c4a98c", "#b9bab2", "#d8c3a4"); R = ("#85604f", "#8d6a58", "#745547", "#6a5f57"); n = 0; wayside = Polygon() if streets is None else streets.buffer(3.2, join_style=2)          # between a house and the road lies a pavement and a strip of garden
    for x, y, w, d, f, t in houses: b = shapely_box((x, y), w + 3, d + 3, math.radians(t)); house((x, y, max(zed(q) for q in b.exterior.coords)), (w, d), f, math.radians(t), seed=n + 50, wall=W[n * 3 % 7], roof=R[n % 4]); used.append(b); n += 1; [front.append((int(g.choice(4)), np.array([x, y]) + np.array([math.cos(q), math.sin(q)]) * (max(w, d) / 2 + g.uniform(3, 6)))) for q in g.uniform(0, 6.28, 5)]
    for ring, gap in ((first + 10, 38.0), (first + 44, 46.0)) if not tall else ((first + 19, 44.0), (first + 56, 48.0), (first + 96, 54.0)):
        line = plot.buffer(ring, join_style=1).exterior; s = g.uniform(0, 8)
        while s < line.length - 12:
            p, q = (np.asarray(line.interpolate(v).coords[0]) for v in (s, s + .5)); a = math.atan2(*(q - p)[::-1]) + g.normal(0, .04); w, d = (g.uniform(10, 14), g.uniform(8.5, 11)) if not tall else (g.uniform(13, 19), g.uniform(11, 13.5)); foot = shapely_box(p, w + 3, d + 3, a)
            if not foot.intersects(taken) and not foot.intersects(wayside) and all(not foot.intersects(u) for u in used):
                h = max(zed(q) for q in [p, *foot.exterior.coords]); v_ = np.asarray(plot.centroid.coords[0]) - p; house((*p, h), (w, d), int(g.choice(floors if ring < first + 40 or tall else [2, 3])), a if v_ @ (math.sin(a), -math.cos(a)) > 0 else a + math.pi, seed=n, wall=W[n * 3 % 7], roof=R[n % 4], near=ring < first + 60); used.append(foot); yards.append(shapely_box(p, w + g.uniform(11, 15), d + g.uniform(12, 16), a)); n += 1; v_ = np.asarray(plot.centroid.coords[0]) - p; v_ /= np.linalg.norm(v_)
                [front.append((int(g.choice(6, p=[w_[4] for w_ in WOOD])), p + v_ * (d / 2 + g.uniform(3.2, 5.5)) + np.array([-v_[1], v_[0]]) * g.uniform(-w * .62, w * .62))) for _ in range(4)]
            s += gap * g.uniform(.85, 1.35)
    free = unary_union(used + [taken]); road = streets if streets is not None else Polygon(); trees += [t for t in front if free.distance(Point(t[1])) > 1.8]
    for r0, r1, m in ((first, first + 34, 62), (first + 34, first + 80, 110), (first + 80, first + 170, 190)):
        for _ in range(m):
            for _t in range(12):
                p = np.asarray(plot.buffer(g.uniform(r0, r1), join_style=1).exterior.interpolate(g.random(), normalized=True).coords[0])
                if free.distance(Point(p)) > 2.6 and road.distance(Point(p)) > 3: break
            else: continue
            trees.append((int(g.choice(6, p=[w[4] for w in WOOD])), p))
    kinds = [hedge(LineString([(0, 0), (3.3, 0)]), 0, .75, 1.55, seed=70 + k, leaf_=.055, many=1300, spec=dict(kind="leaf", **q)) for k, q in enumerate((MIXED[1], WILD))]; kinds = [[o.data for o in k] for k in kinds]; [bpy.data.objects.remove(o) for o in list(collection("garden").objects) if o.name.startswith(("hedge 70 ", "hedge 71 "))]
    for k, y in enumerate(yards):                               # a clipped hedge round the garden of each neighbour, with gaps: the lines a plot has
        c = np.asarray(y.exterior.coords)
        for a, b in zip(c, c[1:]):
            if g.random() < .22: continue
            q = LineString([a, b]) - free.buffer(1.2) - road.buffer(2.2)
            for l in getattr(q, "geoms", [q]):
                if l.is_empty or l.length < 3: continue
                m = max(1, round(l.length / 1.1)); d = (b - a) / np.hypot(*(b - a)); u = float(g.uniform(.85, 1.15)); copies_ = [(np.asarray(l.interpolate((i + .5) * l.length / m).coords[0]), i) for i in range(m)]
                for p, i in copies_: copies(kinds[k % 2][int(g.integers(3))], [(*p, zed(p) - .03, math.atan2(d[1], d[0]) + math.pi * int(g.integers(2)), (l.length / m / 1.1 * 1.03, 1, u))], L, f"far hedge {k}")
    S = [thicket(f"wild shrub {k}", r_, h_, (.055, .07, .05)[k % 3], 700, 80 + k, dict(kind="leaf", **MIXED[k % 3])) for k, (r_, h_) in enumerate(((.9, 1.3), (1.1, 1.9), (.7, 1.0), (1.2, 2.2), (.9, 1.6), (.8, 1.2)))]; B = []; big = (.9, 1.1, .7, 1.2, .9, .8)          # loose shrubs: groups that follow the lines of the plots, and a mixed screen on the next plot, so that whoever looks over the garden wall sees leaves and no empty field
    def shrub(p, lo=.8, hi=1.2, off=.5): k = int(g.integers(6)); f = g.uniform(lo, hi); free.distance(Point(p)) > big[k] * f + off and road.distance(Point(p)) > big[k] * f + 1.9 and B.append((k, p, f))
    for _ in range(44):
        line = plot.buffer(g.uniform(first - 1, first + 32), join_style=1).exterior; s = g.uniform(0, line.length)
        for i in range(int(g.integers(4, 11))): shrub(np.asarray(line.interpolate(s % line.length).coords[0]) + g.normal(0, .6, 2)); s += g.uniform(.9, 1.9)
    ring = plot.buffer(4.8, join_style=1).exterior; t = 0.0
    while t < ring.length:
        shrub(np.asarray(ring.interpolate(t).coords[0]) + g.normal(0, .45, 2), .75, 1.1); t += g.uniform(1.0, 2.1) if g.random() < .9 else g.uniform(3, 6)
        if g.random() < .13: q = np.asarray(plot.buffer(g.uniform(7.5, 11), join_style=1).exterior.interpolate(g.random(), normalized=True).coords[0]); free.distance(Point(q)) > 2.5 and road.distance(Point(q)) > 3 and trees.append((int(g.choice([3, 4, 5])), q))
    for k, p, f in B: copies(S[k], [(*p, zed(p) - .04, g.uniform(0, 6.28), (f, f, f * g.uniform(.85, 1.15)))], L, "far bush")
    hills()
    for k, w in enumerate(WOOD): c, h0 = tree(k); copies(c, [(*p, zed(p) - .05, g.uniform(0, 6.28), min(g.uniform(w[2], w[3]) / h0, 1.3)) for q, p in trees if q == k], L, f"far {k}")          # a small tree blown up twice has leaves like hands
    return used


def pavement(plot, road, drives=(), wide=1.5, high=.007, spec=None):
    """a paved footpath along the plot where a road runs, with a kerb of stone, all let into the street: the ground of the clay is the truth, nothing stands higher than a centimetre over it, no step, no ramp, no gap where a gate or a drive comes in"""
    from .tags import _tri
    from clay.solid import polys
    P_ = lambda d: plot.buffer(d, join_style=2, mitre_limit=2); near = road.buffer(.05); E_ = [np.asarray(plot.simplify(.05).exterior.coords)[k:k + 2] for k in range(len(plot.simplify(.05).exterior.coords) - 1)]
    def turn(p): a, b = min(E_, key=lambda e: LineString(e).distance(Point(p))); d = (b - a) / np.hypot(*(b - a)); return np.array([[d[0], -d[1]], [d[1], d[0]]])          # the joints run with the side of the plot, not with north
    lift = lambda q: high; m = [stuff.make(q) for q in (spec or SLABS, KERBS, dict(kind="tiles", size=[.20, .10], stone="brushed_concrete_2", to="#76726a", much=.6, gloss=.15, joint=.010, grout="#57534b", differ=.30, tilt=.02))]; out = []          # slabs, kerb, and a row of dark setts that parts the footpath from the drives
    for area, up, k in (((P_(wide) - P_(.20)) & near, 0.0, 0), ((P_(wide + .14) - P_(wide)) & near, .002, 1), ((P_(.20) - plot) & near, .001, 2)):
        T, uv = [], []
        for t in _tri(area): t = t if (t[1] - t[0])[0] * (t[2] - t[0])[1] - (t[1] - t[0])[1] * (t[2] - t[0])[0] > 0 else t[::-1]; T.append(np.c_[t, [lift(q) + up for q in t]]); uv.append(t @ turn(t.mean(0)))
        for q in polys(area):
            for r in [q.exterior, *q.interiors]:
                c = np.asarray(r.coords); L = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]; z = [lift(v) + up for v in c]
                for i, (a, b) in enumerate(zip(c, c[1:])): T += [np.array([(*a, -.02), (*b, -.02), (*b, z[i + 1])]), np.array([(*a, -.02), (*b, z[i + 1]), (*a, z[i])])]; uv += [np.array([(L[i], 0), (L[i + 1], 0), (L[i + 1], z[i + 1])]), np.array([(L[i], 0), (L[i + 1], z[i + 1]), (L[i], z[i])])]
        if T: out.append(mesh_object("pavement", np.array(T), np.array(uv), np.zeros(len(T)), [m[k]], col=collection("land")))
    return out


def border(area, line, z=0.0, seed=4, wide=.95, spec=None):
    """a planted strip along the garden wall: earth, low balls, lavender and grasses in loose groups, taller shrubs behind them. area: the lawn it is cut from; line: the wall's line -> the ground it takes"""
    from clay.solid import polys
    g = np.random.default_rng(seed); strip = unary_union([q for q in polys((area & line.buffer(wide)).buffer(-.12, join_style=2).buffer(-.18).buffer(.30)) if q.area > 1.2])          # round ends: a bed that runs out in a point is a bare wedge of earth
    if strip.is_empty: return strip
    soil(strip, z + .015, name=f"border {seed}"); low, tall, lav, grass = [], [], [], []; L = line.length; s = 0.0
    while s < L:
        what = g.choice(["lav", "grass", "low", "tall"], p=[.30, .22, .20, .28]); n = int(g.integers(3, 7)) if what in ("lav", "grass") else int(g.integers(1, 4))
        for _ in range(n):
            r = dict(lav=.26, grass=.24, low=g.uniform(.24, .34), tall=g.uniform(.38, .50))[what]; p = np.asarray(line.interpolate(min(s, L)).coords[0]); q = np.asarray(line.interpolate(min(s + .05, L)).coords[0]) - np.asarray(line.interpolate(max(s - .05, 0)).coords[0]); q = q / max(np.linalg.norm(q), 1e-9); side = np.array([-q[1], q[0]]); d = g.uniform(r + .06, max(wide - r - .04, r + .07)) if what != "tall" else r + .10
            for e in (1, -1):                                   # the strip lies on one side of the line
                c = p + side * e * d
                if strip.buffer(-r * .7).contains(Point(c)): dict(lav=lav, grass=grass, low=low, tall=tall)[what].append((*c, r, dict(lav=.5, grass=g.uniform(.5, .8), low=r * g.uniform(1.3, 1.7), tall=g.uniform(1.05, 1.45))[what], z))
            s += r * g.uniform(1.3, 1.9)
        s += g.uniform(.1, .5)
    if lav: lavender(lav, f"border lavender {seed}", seed=seed + 20)
    if grass: tall_grass(grass, f"border grasses {seed}", seed=seed + 5)
    bushes(low, f"border balls {seed}", seed=seed + 30, leaf_size=.55, dense=1.1, loose=.15); bushes(tall, f"border shrubs {seed}", seed=seed + 31, leaf_size=.8, loose=.9, spec=[dict(kind="leaf", **q) for q in MIXED]); return strip


def crown(seed):
    """the top of a tree as one sees it from a kilometre away: a lumpy dome of 1 m radius"""
    import bmesh
    b = bmesh.new(); bmesh.ops.create_icosphere(b, subdivisions=3, radius=1.0); g = np.random.default_rng(seed); D = g.normal(0, 1, (14, 3)); D /= np.linalg.norm(D, axis=1)[:, None]; bmesh.ops.delete(b, geom=[v for v in b.verts if v.co.z < -.45], context="VERTS")
    for v in b.verts: d = np.array(v.co); v.co = d * (.80 + .34 * float(np.max(np.exp(-(1 - D @ d) / .10)))) * (1, 1, 1.15)
    me = bpy.data.meshes.new(f"crown {seed}"); b.to_mesh(me); b.free(); me.materials.append(stuff.make(dict(kind="woods"))); me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); return me


def hills(r=1500, high=150, seed=3):
    """low hills far away under woods: every treetop stands there by itself, with clearings between them, paler and bluer with the distance"""
    g = np.random.default_rng(seed); n = 900; a = np.linspace(0, 2 * math.pi, n, endpoint=False); ph = g.uniform(0, 6.28, 9); Q = np.linspace(1.0, 1.9, 16)
    up = lambda a, q: high * np.interp(q, (1.0, 1.10, 1.22, 1.40, 1.9), (0, .28, .68, 1.0, 1.2)) * (.45 + .22 * np.sin(3 * a + ph[0]) + .16 * np.sin(7 * a + ph[1]) + .10 * np.sin(13 * a + ph[2] + 5 * q) + .05 * np.sin(29 * a + ph[3] + 9 * q)) - 1.5
    V = [p for q in Q for p in np.c_[r * q * np.cos(a), r * q * np.sin(a), np.maximum(up(a, q), -1.5)]]; F = [(j * n + n + i, j * n + n + (i + 1) % n, j * n + (i + 1) % n, j * n + i)[::-1] for j in range(len(Q) - 1) for i in range(n)]; o = _raw("hills", V, F, [stuff.make(dict(kind="woods", dark="#66704a", light="#8d8c5e"))], smooth=True, col=collection("land"))
    m = 120000; b = g.uniform(0, 2 * math.pi, m); q = np.sqrt(g.uniform(1.0, 1.56 ** 2, m)); x, y = r * q * np.cos(b), r * q * np.sin(b); bare = sum(np.sin(x * k * math.cos(t) + y * k * math.sin(t) + ph[j]) for j, (k, t) in enumerate(((.012, .4), (.017, 1.7), (.023, 2.9), (.031, 4.1)))); ok = (bare < 1.15) & (up(b, q) > -1); x, y, b, q = x[ok], y[ok], b[ok], q[ok]; m = len(x)
    scatter("country crowns", [crown(k) for k in range(5)], np.c_[x, y, np.maximum(up(b, q), -1.5) + 1.5, g.uniform(0, 6.28, m), g.uniform(3.4, 6.6, m), g.normal(0, .06, m), g.integers(0, 5, m)], collection("land")); return o


# ------------------------------------------------------------------ life in the streets
def lamp_post(high=7.0, arm=1.15):
    """a plain modern street lamp, its arm to +x"""
    if (m := bpy.data.meshes.get("lamp post")): return m
    V, F, slot = [], [], []; n = 14
    def tube(P):
        """P: rows of point, radius"""
        k = len(V)
        for j, (p, r_) in enumerate(P):
            d = np.subtract(P[min(j + 1, len(P) - 1)][0], P[max(j - 1, 0)][0]).astype(float); d /= np.linalg.norm(d); u = np.cross(d, (0, 1.0, 0)); u /= np.linalg.norm(u); w = np.cross(d, u); V.extend(tuple(np.asarray(p) + r_ * (math.cos(t) * u + math.sin(t) * w)) for t in 2 * np.pi * np.arange(n) / n)
        for j in range(len(P) - 1): F.extend((k + j * n + i, k + j * n + (i + 1) % n, k + j * n + n + (i + 1) % n, k + j * n + n + i) for i in range(n))
        slot.extend([0] * (len(P) - 1) * n)
    def block(lo, hi, s):
        k = len(V); (a, b, c), (d, e, f) = lo, hi; V.extend([(a, b, c), (d, b, c), (d, e, c), (a, e, c), (a, b, f), (d, b, f), (d, e, f), (a, e, f)]); F.extend(tuple(k + i for i in q) for q in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))); slot.extend([s] * 6)
    tube([((0, 0, -.3), .085), ((0, 0, .95), .085), ((0, 0, .97), .072), ((0, 0, high), .042)]); tube([((-.02, 0, high - .06), .030), ((arm, 0, high + .04), .028)]); block((arm - .05, -.13, high + .0), (arm + .55, .13, high + .07), 0); block((arm + .02, -.10, high - .006), (arm + .50, .10, high + .001), 1); block((.066, -.045, .45), (.086, .045, .80), 0)
    o = _raw("lamp post", V, F, [stuff.make(dict(kind="lacquer", colour="#5d6163", gloss=.4)), stuff.make(dict(kind="lacquer", colour="#dedfda", gloss=.5))], slot=slot, smooth=True); o.data.set_sharp_from_angle(angle=.7); me = o.data; me.name = "lamp post"; bpy.data.objects.remove(o); return me


def mass():
    """the outline of the buildings of the picture on the ground"""
    from shapely.geometry import MultiPoint
    bpy.context.view_layer.update(); P = [tuple((o.matrix_world @ mathutils.Vector(q))[:2]) for o in collection("building").objects if o.type == "MESH" and o.get("full") and not o["full"].startswith("site/") for q in o.bound_box]; return MultiPoint(P).convex_hull if P else None


def seen_from(v, p):
    """a place in a view: distance from the camera (m), and how far it lies beside the edge of the picture (radians, below 0 = in the picture)"""
    e, t = (np.asarray(v[k][:2], float) for k in ("eye", "to")); d = np.asarray(p, float)[:2] - e; a = math.atan2(d[1], d[0]) - math.atan2(*(t - e)[::-1]); return float(np.hypot(*d)), abs((a + math.pi) % (2 * math.pi) - math.pi) - math.atan(18 / v.get("lens", 24))


def life(axes, eyes, at, plot, keep=None, seed=11, every=27.0, parked=()):
    """the same in every style: street lamps along the kerbs, 27 m apart, none before a building of the picture, none close before a camera and none in the mouth of another street; and two cars farther off on the streets. axes: [(axis, width)]; keep: ground that stays free (gates, drives, crossings); parked: the cars that stand there already"""
    g = np.random.default_rng(seed); col = collection("land"); B = mass() or plot; c = np.asarray(plot.centroid.coords[0]); roads = unary_union([a.buffer(w / 2 + .15, cap_style=2, join_style=2) for a, w in axes]); P, C = [], []
    def before(v, p):
        """where a place lies across the buildings, seen from a camera: 0 and 1 are their two ends, .5 the middle; and is it in front of them?"""
        e = np.asarray(v["eye"][:2], float); m = np.asarray(B.centroid.coords[0]) - e; w = [(math.atan2(*(np.asarray(q[:2]) - e)[::-1]) - math.atan2(m[1], m[0]) + math.pi) % (2 * math.pi) - math.pi for q in B.exterior.coords]; d = np.asarray(p, float)[:2] - e; a = (math.atan2(d[1], d[0]) - math.atan2(m[1], m[0]) + math.pi) % (2 * math.pi) - math.pi; return (a - min(w)) / (max(w) - min(w)), np.hypot(*d) < np.hypot(*m) + 4
    for a, w in axes:
        s0 = a.project(Point(c)); n = lambda s: (lambda p, q: (p, (q - p) / np.hypot(*(q - p))))(*(np.asarray(a.interpolate(v).coords[0][:2]) for v in ((s, s + .5) if s < a.length - .5 else (s - .5, s)))); p, d = n(s0); left = 1 if (c - p) @ (-d[1], d[0]) > 0 else -1
        for side in (left, -left) if w > 11 else (left,):
            for s in np.arange(s0 + every * (.5 if side == left else 0) - 6 * every, s0 + 6.4 * every, every):
                if not 0 < s < a.length: continue
                p, d = n(s); q = p + side * np.array([-d[1], d[0]]) * (w / 2 + .50); f = [seen_from(v, q) for v in eyes]
                if roads.contains(Point(q)) or (keep is not None and keep.distance(Point(q)) < .6) or any(e < 9 or e < 20 and o < .05 for e, o in f) or any(b is not a and b.distance(Point(q)) < k / 2 + 5 for b, k in axes) or any((lambda t, f: f and -.04 < t < 1.04 and not (e > 25 and not .09 < t < .91))(*before(v, q)) for v, (e, _) in zip(eyes, f)) or any(np.hypot(*(q - k[:2])) < 9 for k in P): continue
                i = -side * np.array([-d[1], d[0]]); P.append((*q, at(*q), math.atan2(i[1], i[0]), 1.0))
        if w < 5: continue
        for s in np.arange(max(6, s0 - 120), min(a.length - 6, s0 + 120), 6.5):
            for way in (1, -1):
                p, d = n(s); d = d * way; q = p + np.array([d[1], -d[0]]) * min(w / 4, 3.4 if w < 14 else w * .33); f = [seen_from(v, q) for v in eyes]
                if any(e < 24 for e, o in f) or not any(o < -.04 and 27 < e < 95 and (t < -.02 or t > 1.02 or h and not .28 < t < .72) for v, (e, o) in zip(eyes, f) for t, h in [before(v, q)]) or any(h and .28 <= t <= .72 and e < 60 for v, (e, _) in zip(eyes, f) for t, h in [before(v, q)]) or roads.distance(Point(q)) > .1: continue
                C.append((*q, at(*q), facing(d)))
    copies(lamp_post(), P, col, "far lamp"); out = []; C = [C[i] for i in g.permutation(len(C))]
    for q in C:
        if len(out) < 2 and all(np.hypot(q[0] - k[0], q[1] - k[1]) > 24 for k in [*out, *parked]): out.append((*q, ("compact white", "graphite")[len(out)]))
    n0 = set(bpy.data.objects); out and cars(out, col, at); [setattr(o, "name", "far " + o.name) for o in bpy.data.objects if o not in n0]; print(f"  street: {len(P)} lamps, {len(out)} cars farther off {[tuple(np.round(q[:2], 1).tolist()) for q in out]}", flush=True)


def sight(views):
    """the ground between each outside camera and what it looks at, and the place where it stands: no shrub grows there"""
    out = []
    for v in views: e, t = (np.asarray(v[k][:2], float) for k in ("eye", "to")); d = (t - e) * min(1.0, 14 / np.linalg.norm(t - e)); n = np.array([-d[1], d[0]]) * 18 / v.get("lens", 24); out.append(unary_union([Point(e).buffer(3), Polygon([e, e + d + n, e + d - n]).buffer(.5)]))
    return unary_union(out) if out else None


def shapely_box(p, w, d, a):
    from shapely import affinity
    return affinity.translate(affinity.rotate(box(-w / 2, -d / 2, w / 2, d / 2), a, use_radians=True, origin=(0, 0)), *p)


# ------------------------------------------------------------------ pools
def pool_sun():
    """the sun inside a pool. Water bends it: it comes down steeper than outside, so the walls throw short shadows; a second sun with the bent direction lights the shells of the pools only, the first one everything else. Plants throw no shadow into the water
    (a bent ray would need it at another place than the first sun shows it on the deck)"""
    sc = bpy.context.scene; suns = [o for o in bpy.data.objects if o.type == "LIGHT" and o.data.type == "SUN"]; b = collection("building"); wet = [o for o in b.objects if any(m and '"water"' in m.get("spec", "") for m in o.data.materials)]; size = lambda o: (np.array(o.bound_box).min(0), np.array(o.bound_box).max(0)); shells = []; bpy.context.view_layer.update()
    for w in wet:
        lo, hi = size(w)
        for o in b.objects:
            p, q = size(o)
            if o not in wet and o not in shells and p[2] < lo[2] + .05 and (p[:2] > lo[:2] - 1.2).all() and (q[:2] < hi[:2] + 1.2).all() and (p[:2] < lo[:2] + .05).all() and (q[:2] > hi[:2] - .05).all(): shells.append(o)
    skin = [o for o in bpy.data.objects if o.get("lining")]
    if not shells or not suns: return shells
    def group(name, obs, how):
        c = bpy.data.collections.get(name)
        if c is None: c = bpy.data.collections.new(name); [c.objects.link(o) for o in obs]; [setattr(q.light_linking, "link_state", how) for q in c.collection_objects]
        return c
    dry, inside = group("not the pools", shells + wet + skin, "EXCLUDE"), group("only the pools", shells + wet + skin, "INCLUDE"); walls = bpy.data.collections.get("throws shadow in pools") or bpy.data.collections.new("throws shadow in pools")
    if b.name not in walls.children: walls.children.link(b)
    for o in suns:
        d = o.matrix_world.to_quaternion() @ mathutils.Vector((0, 0, 1)); i = math.acos(max(-1, min(1, d.z))); r = math.asin(math.sin(i) / 1.33); h = mathutils.Vector((d.x, d.y, 0)); h = h.normalized() * math.sin(r) if h.length > 1e-6 else h; l = o.data.copy(); l.angle = math.radians(1.1); l.energy = o.data.energy * .95 * math.cos(i) / math.cos(r); q = bpy.data.objects.new("sun in the water", l); sc.collection.objects.link(q); q.rotation_euler = mathutils.Vector((h.x, h.y, math.cos(r))).to_track_quat("Z", "Y").to_euler()
        for k in ("only",): q[k] = o.get(k, "")
        q["full"] = l.energy; o.light_linking.receiver_collection = dry; q.light_linking.receiver_collection = inside; q.light_linking.blocker_collection = walls
    return shells


# ------------------------------------------------------------------ all of it
def around(g, views, every=None):
    """everything outside the walls, the same in every style and for every choice of views (every: all cameras of the project, so that a shrub does not move when fewer pictures are made). g (projects/<p>/scene.py: garden()): plot, road (outlines), z (level of the street), lawn, beds (outlines, or pairs (outline, level)), trees, palms, shrubs (x, y, radius [, level]), bed (x, y, radius, height) of the plants in
    the beds, drives, first (distance of the first neighbours), levels: f(x, y) -> height of the ground where it is not flat, gates: ground where no street lamp stands (drives, ramps, steps), lamps: [(axis, width)] of the streets with lamps if they are not the `ways`, houses: neighbours at a given place, border: a planted strip of this width (m) along the inside of the plot line, cut out of the lawn; border_free: ground where it stops;
    ways: [(axis, width)] of the streets, carried on to the horizon; streets: their outline near the plot; floors: how high the neighbours are (more than 3 = blocks of flats, farther apart); cars: x, y, direction, paint; loose: the shrubs are not drawn as clipped ones, they grow as they like"""
    r = np.random.default_rng(7); col = collection("garden"); out = [v for v in views if v.get("room") is None]; eyes = [v for v in (every or views) if v.get("room") is None]; at = g.get("levels") or (lambda x, y: g.get("z", 0.0)); z = lambda q, k: q[k] if len(q) > k else at(q[0], q[1]); lawns = g.get("lawn"); lawns = list(lawns) if isinstance(lawns, list) else [(lawns, g.get("z", 0.0))] if lawns is not None else []
    if g.get("border"):
        free = unary_union([q for q in (g.get("border_free"),) if q is not None] + [Point(v["eye"][:2]).buffer(2.5) for v in eyes] + [Point(q[:2]).buffer(.55) for q in [*g.get("trees", []), *g.get("palms", [])]]); line = g["plot"].buffer(-g.get("wall", .2), join_style=2).exterior
        for k, (a, h) in enumerate(lawns): b = border((a - free) & g["plot"], line, h, seed=4 + k, wide=g["border"]); lawns[k] = (a - b.buffer(.02), h)
    for k, (a, h) in enumerate(lawns):                          # scraps between steps and walls are no lawn: earth and a few low plants
        from clay.solid import polys
        q = [p for p in polys(a) if p.area < 2.4 and g["plot"].contains(p.representative_point())]; lawns[k] = (a - unary_union(q), h)
        for j, p in enumerate(q):
            if p.area > .05: soil(p, h + .012, name=f"scrap {k} {j}"); c = np.asarray(p.representative_point().coords[0]); w = min(.32, max(.12, p.buffer(-.12).area ** .5 * .4)); p.area > .25 and bushes([(*c, w, w * 1.3, h)], f"scrap {k} {j}", seed=40, loose=.2)
    for k, (a, h) in enumerate(lawns): lawn(a, h, eyes=[v["eye"] for v in out] or [views[0]["eye"]], near=38 if out else 30, step=.17 if out else .22, seed=k + 1)
    for k, b in enumerate(g.get("beds", [])): b, h = b if isinstance(b, tuple) else (b, g.get("z", 0.0)); soil(b, h + .012, name=f"soil {k}")
    B = g.get("bed", [])
    if B:
        B = [kept_in(q, [b[0] if isinstance(b, tuple) else b for b in g.get("beds", [])]) for q in B]
        lavender(B[::2]); tall_grass(B[1::4]); bushes([(*q[:3], q[3]) for q in B[3::4]], "box balls", seed=6, leaf_size=.55, dense=1.1, loose=.12)
    if g.get("shrubs") and g.get("loose"): mixed([(q[0], q[1], q[2] * 1.05, min(1.25, q[2] * 1.9), z(q, 3)) for q in g["shrubs"]], "garden shrubs")          # nothing drawn there: as they grow
    elif g.get("shrubs"): bushes([(q[0], q[1], q[2] * 1.02, 1.2, z(q, 3)) for q in g["shrubs"]], "shrubs", seed=3, leaf_size=.95, dense=1.7, loose=.45)
    for i, q in enumerate(g.get("trees", [])):
        c, s = plant(("island_tree_01", "island_tree_02", "tree_small_02")[i % 3], most=700000); k = 2 * q[2] / max(s[0], s[1]) * 1.12; a = r.uniform(0, 6.28); f = foot(c) * k; copies(c, [(q[0] - f[0] * math.cos(a) + f[1] * math.sin(a), q[1] - f[0] * math.sin(a) - f[1] * math.cos(a), z(q, 3), a, k)], col, f"tree {i}")          # the foot of the trunk stands on the drawn place, not the middle of a leaning crown
    cars([(q[0], q[1], at(q[0], q[1]), q[2], q[3] if len(q) > 3 else "cover") for q in g.get("cars", [])], col, at if g.get("levels") else None)          # x, y, direction, paint
    for i, q in enumerate(g.get("palms", [])): copies(palm(i % 3), [(q[0], q[1], z(q, 3), r.uniform(0, 6.28), r.uniform(.94, 1.08))], col, f"palm {i}")
    plot, road = g["plot"], g.get("road"); h = g.get("z", 0.0)
    if road is not None and g.get("pavement", True): pavement(plot, road, g.get("drives", []))
    first = g.get("first", 14); near = first + 58 + (52 if max(g.get("floors", (3,))) > 3 else 0); rows, woods = country(plot, near); hole = g.get("hole") or plot.buffer(13.9, join_style=2, mitre_limit=2); W = ways(g["ways"], hole, h) if g.get("ways") else None; road = road if W is None else W if road is None else road | W; ground = None if not g.get("levels") else lambda x, y: at(x, y) if g.get("hole") is not None and g["hole"].contains(Point(x, y)) else h
    ground_plane(h - .02, hole=hole); quarter(plot, unary_union([plot.buffer(2.2)] + ([road] if road is not None else [])), eye=sight(eyes), first=first, z=h, ground=ground, floors=g.get("floors", (1, 2, 2, 3)), streets=g.get("streets") if W is None else W if g.get("streets") is None else W | g["streets"], houses=g.get("houses", ())); countryside(plot, near, rows, woods, W, lambda p: h); air(plot.centroid.coords[0], h)
    for o in list(col.objects):
        if o.name.startswith("lawn") and "scatter" in o.modifiers: off_walls(o); lay(o)
    axes = g.get("lamps", g.get("ways")); axes and life(axes, eyes, at, plot, g.get("gates"), parked=g.get("cars", ()))
    for o in collection("land").objects:                        # a house behind the camera is not in the picture: its shadow would lie there as a dark field with sharp corners that nobody can explain
        if o.name.startswith("neighbour") and eyes and not any(seen_from(v, (o.matrix_world @ mathutils.Vector(q))[:2])[1] < .05 for v in eyes for q in o.bound_box): o.visible_shadow = False
        elif o.name.startswith("neighbour") and len(out) > 1:   # cameras all round the house: a neighbour one of them sees stands behind another one, and is left out there
            who = [v["name"] for v in out if any(seen_from(v, (o.matrix_world @ mathutils.Vector(q))[:2])[1] < .05 for q in o.bound_box)]
            if len(who) < len(out): o["only"] = ",".join(who + [v["name"] for v in views if v.get("room") is not None]) or "none"
    from . import slope
    if slope.Slope.last: slope.covered(slope.D.kept(slope.Slope.last + "/model.pkl"))
    pool_sun()
