"""Things we make ourselves, in real sizes: textiles, lamps, pictures, books, cabinets, bathroom ware. Each maker gets a Group (frame of the thing: x right, front to -y, z up), its size and the style's stuff `s`
(names of materials: wood, metal, linen, wool, ceramic, stone, front ..). A new kind of thing is a new function here, never a special case in a room."""
from __future__ import annotations
import math, os
import numpy as np
import bpy
from . import assets as A, stuff
from .shapes import Group, dye, outline, pebble, ring
from . import garden          # its leaves are used in vases

WHITE = dict(kind="lacquer", colour="#f3f2ee", gloss=.5)
BLACK = dict(kind="lacquer", colour="#1c1c1c", gloss=.5)


def model(g, id, w=None, d=None, h=None, turn=0.0, dyes=None, at=(0, 0, 0), res="2k", part=None, most=.12):
    """a library model, standing at `at`, brought to the wanted width (never bent: one scale for all sides, at most 12 % off the real product)"""
    import mathutils
    path = A.abo(id) if id[0] == "B" and id[1:3].isalnum() and id.isupper() else A.haven(id, res); old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in old]; bpy.context.view_layer.update(); keep = [o for o in new if o.type == "MESH" and (part is None or part in o.name)]
    P = np.array([o.matrix_world @ mathutils.Vector(q) for o in keep for q in o.bound_box]); lo, hi = P.min(0), P.max(0); s = hi - lo; k = 1.0; want = [(w, s[0]), (d, s[1]), (h, s[2])]
    for a, b in want:
        if a: k = float(np.clip(a / b, 1 / (1 + most), 1 + most)); break
    c, q = math.cos(turn), math.sin(turn); M = mathutils.Matrix.Translation(at) @ mathutils.Matrix.Rotation(turn, 4, "Z") @ mathutils.Matrix.Scale(k, 4) @ mathutils.Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    for o in keep: m = M @ o.matrix_world; o.parent = None; o.matrix_world = m; [z.objects.unlink(o) for z in list(o.users_collection)]; g.col.objects.link(o); o.name = f"{g.name} {id}"
    for o in new:
        if o not in keep: bpy.data.objects.remove(o)
    if dyes:
        for o in keep: v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", v); m = np.array(o.matrix_world); z = (v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])[:, 2] - at[2]; a = o.data.attributes.get("up") or o.data.attributes.new("up", "FLOAT", "POINT"); a.data.foreach_set("value", z.astype(np.float32))
        dye(keep, dyes)
    for o in keep:
        for m in o.data.materials:
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m else None
            if b and not b.inputs["Normal"].is_linked: e = m.node_tree.nodes.new("ShaderNodeBevel"); e.inputs[0].default_value = .0015; e.samples = 4; m.node_tree.links.new(e.outputs[0], b.inputs["Normal"])
    g.take(keep); g.size = tuple(float(v) * k for v in s); return keep


# ------------------------------------------------------------------ textiles
def curtain(g, w, h, s, cloth="curtain", seed=0, full=2.1, floor=.012, side=1):
    """one hanging panel of width w (gathered), from h down to the floor: uneven folds that open towards the hem and break a little on the floor"""
    r = np.random.default_rng(seed); n = max(4, int(w * full / .16)); u = np.linspace(0, 1, n * 26); t = np.linspace(0, 1, 60); f = np.cumsum(np.interp(u, np.linspace(0, 1, n + 1), r.uniform(.45, 1.75, n + 1))); f = (f - f[0]) / (f[-1] - f[0]) * n * 2 * math.pi; amp = np.interp(u, np.linspace(0, 1, n + 1), r.uniform(.55, 1.3, n + 1)); ph = r.uniform(0, 6.28, 4); X = np.zeros((len(t), len(u), 3)); U = np.zeros((len(t), len(u), 2))
    for i, v in enumerate(t):
        a = .032 + .020 * v ** .7; sway = .10 * v ** 2 * np.sin(f * .5 + ph[0]) + .16 * v * np.sin(u * 5 + ph[1]) * .25; x = (u - .5) * w * (1 - .06 * math.sin(math.pi * min(v * 1.1, 1)) * side) + .018 * np.sin(2 * f + ph[2]) * (.35 + .65 * v); y = a * amp * np.sin(f + sway + .55 * v * np.sin(f * .37 + ph[3])) + .016 * v * np.sin(3 * u * 6.28 + ph[3]) + .006 * np.sin(9 * v + f * .21 + ph[0]) * v; z = h - (h - floor) * v + (.006 * np.sin(f * .5 + ph[2]) if v > .97 else 0); X[i] = np.c_[x, y, np.broadcast_to(z, x.shape)]; U[i] = np.c_[u * w * full, np.full(len(u), z)]
    g.sheet(X, U, s[cloth]); g.block((-w / 2, -.004, h - .002), (w / 2, .004, h + .012), s[cloth], .001)
    for x in np.linspace(-w / 2 + .03, w / 2 - .03, max(3, int(w / .085))): t = np.linspace(0, 2 * math.pi, 17); g.tube([(x + .002 * math.sin(3 * a), .019 * math.cos(a), h + .034 + .019 * math.sin(a)) for a in t], .0019, s.get("metal", BLACK), n=6)


def curtains(g, w, h, s, seed=0, sheer=True, rail="metal", stack=.26, cloth="curtain"):
    """a window with a rail, two drapes pushed to the sides and, behind them, a fine sheer that covers the glass"""
    W = w; g.tube([(-W / 2 - .04, -.08, h + .035), (W / 2 + .04, -.08, h + .035)], .011, s[rail]); [g.lathe([(.0, -.005), (.018, 0), (.022, .014), (.018, .03), (0, .034)], s[rail], at=(x, -.08, h + .02), n=24) for x in (-W / 2 - .045, W / 2 + .045)]; [g.tube([(x, -.08, h + .035), (x, -.004, h + .035)], .007, s[rail]) for x in (-W / 2 + .05, 0, W / 2 - .05)]
    c = max(.34, W * stack / 2)
    for k, x in ((0, -W / 2 + c / 2), (1, W / 2 - c / 2)): q = Group(g.name, g.col); curtain(q, c, h, s, cloth, seed * 7 + k, 2.4, side=1); [setattr(o, "location", (o.location.x + x, o.location.y - .08, o.location.z)) for o in q.obs]; g.obs += q.obs
    if sheer: q = Group(g.name, g.col); curtain(q, W - .06, h, s, "sheer", seed * 7 + 5, 1.7); [setattr(o, "location", (o.location.x, o.location.y - .035, o.location.z)) for o in q.obs]; [setattr(o, "scale", (1, .45, 1)) for o in q.obs]; g.obs += q.obs


def rug(g, w, d, s, how="loop", seed=0, colour=None, mark=None, high=.011):
    """a wool rug with a real pile: a body, on it some hundred thousand small loops or tufts"""
    from .garden import scatter, _raw
    r = np.random.default_rng(seed); q = s["rug"] if colour is None else dict(s["rug"], colour=colour); o = outline(w, d, .012, 3); g.loft(pebble(o, 0, .007, .003), dict(kind="lacquer", colour=q["colour"], gloss=.05)); step = .0085 if how == "loop" else .0075; X, Y = np.meshgrid(np.arange(-w / 2 + .004, w / 2, step), np.arange(-d / 2 + .004, d / 2, step)); P = np.c_[X.ravel(), Y.ravel()]; P[:, 0] += (np.round((P[:, 1] + d / 2) / step).astype(int) % 2) * step / 2; P += r.uniform(-.0018, .0018, P.shape); n = len(P); which = r.integers(0, 3, n)
    if mark: which += 3 * mark(P[:, 0] / w, P[:, 1] / d).astype(int)
    kinds = []
    for c in [q["colour"]] + ([q.get("mark", "#8a8378")] if mark else []):
        m = stuff.make(dict(kind="yarn", colour=c))
        for k in range(3):
            V, F = [], []
            if how == "loop":
                for i in range(5):
                    for j in range(6): a, b = math.pi * i / 4, 2 * math.pi * j / 6; V.append((.0058 * math.sin(a) * math.cos(b) * (1 + .15 * k), .0046 * math.sin(a) * math.sin(b), high * (.5 - .5 * math.cos(a)) + .001))
                F = [(i * 6 + j, i * 6 + (j + 1) % 6, i * 6 + 6 + (j + 1) % 6, i * 6 + 6 + j) for i in range(4) for j in range(6)]
            else:
                for i in range(9): a = r.uniform(0, 6.28); c0 = r.normal(0, .0028, 2); l = r.uniform(.2, .8) * high; e = (c0[0] + l * math.cos(a), c0[1] + l * math.sin(a)); w0 = .0009; b = len(V); V += [(c0[0] - w0, c0[1], 0), (c0[0] + w0, c0[1], 0), (e[0], e[1], high * r.uniform(.8, 1.1))]; F.append((b, b + 1, b + 2))
            z = _raw(f"yarn {k}", V, F, [m], smooth=True); kinds.append(z.data); bpy.data.objects.remove(z)
    q_ = np.sin(P[:, 0] * 3.1 + 1.3 * np.sin(P[:, 1] * 2.3 + seed)) * np.cos(P[:, 1] * 3.7 + .8 * np.sin(P[:, 0] * 4.1)); lie = .5 + .5 * q_; z = scatter(f"{g.name} pile", kinds, np.c_[P, np.full(n, .006), r.uniform(0, 6.28, n) if how == "loop" else 1.2 + 1.6 * q_ + r.normal(0, .5, n), r.uniform(.85, 1.2, n) * (.90 + .16 * lie), (.10 if how == "loop" else .42) * q_ + r.normal(0, .06, n), which], g.col); g.take([z])


def pillow_mesh(w, h, t, seed=0, n=56, chop=0.0):
    """a filled cushion: full in the middle, corners pulled in, soft wrinkles from the seams; chop: the dent of a hand in its top edge"""
    r = np.random.default_rng(seed); a = np.linspace(-1, 1, n); U, V = np.meshgrid(a, a); f = np.clip((1 - np.abs(U) ** 2.6) * (1 - np.abs(V) ** 2.6), 0, 1) ** .52; pull = 1 - .075 * (U ** 2 * V ** 2) - .035 * (1 - np.abs(U)) ** 0 * (np.abs(U) ** 6 * (1 - V ** 2) + np.abs(V) ** 6 * (1 - U ** 2)); ph = r.uniform(0, 6.28, 6); edge = np.maximum(np.abs(U), np.abs(V)); wr = .05 * np.sin(17 * U + 3 * V + ph[0]) * np.abs(V) ** 5 + .05 * np.sin(17 * V - 3 * U + ph[1]) * np.abs(U) ** 5 + .035 * np.sin(6 * U * V * 3 + ph[2]) * edge ** 2 + .03 * np.sin(3.1 * U + 2 * V + ph[3])
    x, z = U * w / 2 * pull, V * h / 2 * pull; c = np.exp(-(U / .34) ** 2) * np.clip((V + .1) / 1.1, 0, 1) ** 1.6 * chop; z = z - c * .34 * h * .5; f = f * (1 - .45 * np.exp(-(U / .16) ** 2) * np.clip(V, 0, 1) * min(chop, 1)); return x, z, (f * (1 + wr)) * t / 2, U * w / 2, V * h / 2


def filled(w, h, seed=0, thick=.17, cell=.016):
    """a pillow case that is really filled: two sheets sewn at the edge, blown up and laid down. x = width, y = height, z = thickness"""
    nx, ny = int(w / cell), int(h / cell); x, y = np.linspace(-w / 2, w / 2, nx), np.linspace(-h / 2, h / 2, ny); X, Y = np.meshgrid(x, y); r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 4); c = .035; k = np.maximum(np.abs(X) - w / 2 + c, 0) ** 2 + np.maximum(np.abs(Y) - h / 2 + c, 0) ** 2; X = X * (1 - .10 * (k > c * c) * .35); Z = .006 * np.sin(X * 19 + p[0]) * np.sin(Y * 23 + p[1]); n = nx * ny; V = np.vstack([np.c_[X.ravel(), Y.ravel(), Z.ravel() + .008], np.c_[X.ravel(), Y.ravel(), Z.ravel() - .008]]); V[:, 2] += .10; idx = lambda i, j: i * nx + j; F = [(idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)) for i in range(ny - 1) for j in range(nx - 1)]; F += [tuple(n + q for q in f[::-1]) for f in F]; rim = [idx(0, j) for j in range(nx)] + [idx(i, nx - 1) for i in range(1, ny)] + [idx(ny - 1, j) for j in range(nx - 2, -1, -1)] + [idx(i, 0) for i in range(ny - 2, 0, -1)]; F += [(a, a + n, b + n, b) for a, b in zip(rim, rim[1:] + rim[:1])]
    me = bpy.data.meshes.new("table"); me.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)]); o = bpy.data.objects.new("table", me); bpy.context.scene.collection.objects.link(o); Q = fall([], V, F, 40, .10, .008, blow=5.0, mass=.30, key="pillow"); bpy.data.objects.remove(o); Q = Q - Q.mean(0); Q[:, 2] *= thick / np.ptp(Q[:, 2]); k_ = w / np.ptp(Q[:, 0]) * .985; Q[:, 0] *= k_; Q[:, 1] *= h / np.ptp(Q[:, 1]) * .985; Q = Q - [(Q[:, 0].min() + Q[:, 0].max()) / 2, Q[:, 1].min(), Q[:, 2].min()]; U = np.vstack([np.c_[X.ravel(), Y.ravel()], np.c_[X.ravel() + 2 * w, Y.ravel()]]); return Q, F, U, rim


def cushion(g, w, h, t, mat, at=(0, 0, 0), tilt=0.0, turn=0.0, seed=0, chop=0.0, piped=None, on=None):
    """stands on its lower edge, face to -y; tilt: leaning back (radians). t: thickness in its middle. on: things it leans on and lies on: it falls against them and takes their dents"""
    Q, F, U, rim = filled(round(w, 2), round(h, 2), seed % 3, t); T_ = np.ptp(Q[:, 2]); P = np.c_[Q[:, 0], T_ / 2 - Q[:, 2], Q[:, 1]]
    if chop: c = np.exp(-(P[:, 0] / (w * .20)) ** 2) * np.clip((P[:, 2] / h - .45) / .55, 0, 1) ** 1.7 * chop; P[:, 2] -= c * h * .22; P[:, 1] *= 1 - .3 * c
    if seed % 2: P[:, 0] *= -1; F = [f[::-1] for f in F]
    c, s_ = math.cos(tilt), math.sin(tilt); P = np.c_[P[:, 0], P[:, 1] * c + P[:, 2] * s_, -P[:, 1] * s_ + P[:, 2] * c]; c, s_ = math.cos(turn), math.sin(turn); P = np.c_[P[:, 0] * c - P[:, 1] * s_, P[:, 0] * s_ + P[:, 1] * c, P[:, 2]] + np.asarray(at)
    if on: P = fall(on, P, F, 44, .10, .008, keep=170.0, mass=.30, key="pillow")
    o = g.add(P, F, mat, smooth=80, uv=[U[i] for f in F for i in f]); m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1
    if piped: g.tube([P[i] for i in rim + rim[:1]], .0035, piped, n=8)
    return o


def fall(over, V, F, frames=70, stiff=.6, thick=.004, blow=0.0, keep=0.0, mass=.35, pins=None, key=""):
    """cloth that really falls: simulated over the things in `over`, then kept as corners of a mesh. Results are stored, the same cloth is not simulated twice.
    blow: air pressed in, without weight (to fill a case); keep: how strongly a filled thing keeps its volume while it settles"""
    import hashlib
    V = np.asarray(V, float); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); H = hashlib.sha256(V.astype(np.float32).tobytes() + (repr(F[:4]).encode() if over and key == "pillow" and len(over) > 1 else b"") + repr((frames, stiff, thick, blow, keep, mass, key)).encode()); solids = []
    for o in over: m = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); m.transform(o.matrix_world); solids.append(m); q = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get("co", q); H.update(np.round(q, 3).tobytes())
    path = f"{A.STORE}/cloth/{H.hexdigest()[:24]}.npy"
    if os.path.exists(path): return np.load(path)
    old = bpy.context.scene; sc = bpy.data.scenes.new("cloth"); obs = []
    for m in solids: o = bpy.data.objects.new("solid", m); sc.collection.objects.link(o); obs.append(o); o.modifiers.new("c", "COLLISION"); o.collision.thickness_outer = .008; o.collision.cloth_friction = 30; o.collision.use_culling = False
    me = bpy.data.meshes.new("cloth"); me.from_pydata(V.tolist(), [], [tuple(map(int, f)) for f in F]); o = bpy.data.objects.new("cloth", me); sc.collection.objects.link(o); obs.append(o); k = o.modifiers.new("Cloth", "CLOTH"); q = k.settings; q.quality = 5 if key == "pillow" else 7; q.mass = mass; q.tension_stiffness = q.compression_stiffness = 15; q.shear_stiffness = 5; q.bending_stiffness = stiff; q.tension_damping = q.compression_damping = 6; q.air_damping = 2.0; c = k.collision_settings; c.collision_quality = 3; c.distance_min = .006; c.use_self_collision = key != "pillow"; c.self_distance_min = thick; c.self_friction = 8
    if blow or keep: q.use_pressure = True; q.uniform_pressure_force = blow; q.pressure_factor = keep or 1.0; q.effector_weights.gravity = 0 if blow else 1
    if pins is not None: v = o.vertex_groups.new(name="pin"); v.add([int(i) for i in pins], 1.0, "REPLACE"); q.vertex_group_mass = "pin"
    k.point_cache.frame_end = frames; sc.frame_start, sc.frame_end = 1, frames; bpy.context.window.scene = sc
    for f in range(1, frames + 1): sc.frame_set(f)
    m = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); Q = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", Q); Q = Q.reshape(-1, 3); os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, Q); bpy.context.window.scene = old; [bpy.data.objects.remove(b) for b in obs]; bpy.data.scenes.remove(sc); return Q


def drape(g, over, w, l, at, mat, turn=0.0, seed=0, frames=70, cell=.02, stiff=.6, thick=.005, fringe=0.0):
    """a throw or cloth of w x l let fall from `at`"""
    nx, ny = max(8, int(w / cell)), max(8, int(l / cell)); X, Y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-l / 2, l / 2, ny)); r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 4); Z = .012 * np.sin(X * 11 + p[0]) * np.sin(Y * 9 + p[1]) + .01 * np.sin(X * 5 + Y * 4 + p[2]); c, s_ = math.cos(turn), math.sin(turn); P = np.dstack([at[0] + X * c - Y * s_, at[1] + X * s_ + Y * c, at[2] + Z]); F = [(i * nx + j, i * nx + j + 1, i * nx + nx + j + 1, i * nx + nx + j) for i in range(ny - 1) for j in range(nx - 1)]
    Q = fall(over, P.reshape(-1, 3), F, frames, stiff, thick).reshape(ny, nx, 3); o = g.sheet(Q, np.dstack([X, Y]), mat, smooth=85); m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1; m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = thick; m.offset = 1
    if fringe:
        for e, d in ((0, Q[0] - Q[2]), (-1, Q[-1] - Q[-3])):
            for j in range(0, nx, 1): u = d[j] / max(np.linalg.norm(d[j]), 1e-6); a = Q[e, j] + np.array([0, 0, .004]); b = a + u * fringe * .5 + [0, 0, -.004]; g.tube([a, b, b + u * fringe * .4 + [r.normal(0, .004), r.normal(0, .004), -fringe * .25]], .0016, mat, n=5)
    return o


def duvet(g, over, w, l, at, mat, turned=.32, puff=1.0, seed=0, cell=.036):
    """a filled duvet on a bed: a closed bag with air in it, its head end turned back, let fall and settle"""
    nx, ny = int(w / cell), int(l / cell); x = np.linspace(-w / 2, w / 2, nx); s = np.linspace(0, l, ny); r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 5); L = l - turned; rad = .036; P = np.zeros((ny, nx, 3)); N = np.zeros((ny, nx, 3))
    for i, v in enumerate(s):
        if v < L - rad: y, z, a = v, 0.0, 0.0
        elif v < L + rad * (math.pi - 1): a = (v - L + rad) / rad; y, z = L - rad + rad * math.sin(a), rad * (1 - math.cos(a))
        else: a = math.pi; y, z = L - rad - (v - L - rad * (math.pi - 1)), 2 * rad
        P[i] = np.c_[x, np.full(nx, y), z + .008 * np.sin(9 * x + p[0]) * np.sin(6 * v + p[1])]; N[i] = (0, -math.sin(a), math.cos(a))
    h = .019 * puff; T_, B = P + N * h, P - N * h; V = np.vstack([T_.reshape(-1, 3), B.reshape(-1, 3)]) + np.asarray(at); n = nx * ny; idx = lambda i, j: i * nx + j; F = [(idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)) for i in range(ny - 1) for j in range(nx - 1)]; F += [tuple(n + q for q in f[::-1]) for f in F]; rim = [idx(0, j) for j in range(nx)] + [idx(i, nx - 1) for i in range(1, ny)] + [idx(ny - 1, j) for j in range(nx - 2, -1, -1)] + [idx(i, 0) for i in range(ny - 2, 0, -1)]; F += [(a, a + n, b + n, b) for a, b in zip(rim, rim[1:] + rim[:1])]
    Q = fall(over, V, F, 90, .10, .010, keep=60.0, mass=.40, key="duvet"); U = np.vstack([np.c_[np.tile(x, ny), np.repeat(s, nx)]] * 2); o = g.add(Q, F, mat, smooth=85, uv=[U[i] for f in F for i in f]); m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1; return o


def pad(g, lo, hi, mat, r=.035, crown=.012, piping=None):
    """an upholstered cushion: soft edges, slightly full"""
    (x0, y0, z0), (x1, y1, z1) = lo, hi; w, d, h = x1 - x0, y1 - y0, z1 - z0; q_ = lambda L: np.unique(np.r_[-1, -1 + 2 * r / L * (1 - np.cos(np.linspace(0, math.pi / 2, 7))), np.linspace(-1 + 2 * r / L, 1 - 2 * r / L, 18), 1 - 2 * r / L * (1 - np.cos(np.linspace(0, math.pi / 2, 7))), 1].round(6)); a, a_ = q_(w), q_(d); n = len(a); n = min(n, len(a_)); a, a_ = a if len(a) == n else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a), a_ if len(a_) == n else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a_)), a_); U, V = np.meshgrid(a, a_); c = np.clip((1 - U ** 2) * (1 - V ** 2), 0, 1) ** .6; X = (x0 + x1) / 2 + U * w / 2; Y = (y0 + y1) / 2 + V * d / 2; k = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y)); f = np.sqrt(np.clip(1 - (1 - np.clip(k / r, 0, 1)) ** 2, 0, 1)); top = z1 - r + r * f + crown * c; bot = z0 + r - r * f; P = np.vstack([np.dstack([X, Y, top]).reshape(-1, 3), np.dstack([X, Y, bot]).reshape(-1, 3)]); m = n * n; F = [(i * n + j, i * n + j + 1, i * n + n + j + 1, i * n + n + j) for i in range(n - 1) for j in range(n - 1)]; F += [tuple(m + q for q in f_[::-1]) for f_ in F]; rim = [j for j in range(n)] + [i * n + n - 1 for i in range(1, n)] + [(n - 1) * n + j for j in range(n - 2, -1, -1)] + [i * n for i in range(n - 2, 0, -1)]; F += [(b, b + m, c_ + m, c_)[::-1] for b, c_ in zip(rim, rim[1:] + rim[:1])]; return g.add(P, F, mat, smooth=80)


def top_at(g, x, y, r=.03):
    """height of the surface of a thing at a place of its own frame (tables have more than one level)"""
    import mathutils
    bpy.context.view_layer.update(); z = -1.0; dg = bpy.context.evaluated_depsgraph_get()
    for o in g.obs:
        if o.type != "MESH" or o.modifiers: continue
        M = o.matrix_world.inverted()
        for dx, dy in ((0, 0), (r, 0), (-r, 0), (0, r), (0, -r)):
            a, b = M @ mathutils.Vector((x + dx, y + dy, 3)), M @ mathutils.Vector((x + dx, y + dy, -1)); hit, p, _, _ = o.ray_cast(a, (b - a).normalized(), distance=(b - a).length)
            if hit: z = max(z, (o.matrix_world @ p).z)
    return z if z >= 0 else None


# ------------------------------------------------------------------ small things
def books(g, at, n=3, lying=True, seed=0, tones=("#d8cfc0", "#7d8b83", "#b9a58c", "#efe9dd", "#4c4f50"), turn=0.0, big=1.0):
    """real books: cloth cover with a hollow back, pages set back from the boards"""
    r = np.random.default_rng(seed); z = 0.0; x = 0.0; page = dict(kind="pages"); c0, s0 = math.cos(turn), math.sin(turn)
    for k in range(n):
        w, d, t = (r.uniform(.17, .24) * big, r.uniform(.23, .31) * big, r.uniform(.016, .036)) if lying else (r.uniform(.12, .19), r.uniform(.19, .27), r.uniform(.014, .038)); col = dict(kind="cloth", tex="rough_linen", dye=str(r.choice(tones)), sheen=.1); q = Group(g.name, g.col)
        q.block((-w / 2 + .004, -d / 2 + .004, .0025), (w / 2 - .002, d / 2 - .004, t - .0025), page, .0); q.block((-w / 2, -d / 2, 0), (w / 2 + .002, d / 2, .0025), col, .0009); q.block((-w / 2, -d / 2, t - .0025), (w / 2 + .002, d / 2, t), col, .0009); a = np.linspace(-1, 1, 9); R = [[(-w / 2 - .004 * (1 - v * v) + o, y, t / 2 + v * t / 2) for v in a] for y in (-d / 2, d / 2) for o in (0,)]; X = np.array(R); q.sheet(X, np.dstack([X[..., 1], X[..., 2]]), col)
        a = r.uniform(-.14, .14) if lying else 0
        for o in q.obs:
            if lying: o.rotation_euler = (0, 0, turn + a); o.location = (at[0] + r.uniform(-.006, .006), at[1], at[2] + z)
            else: o.rotation_euler = (0, math.pi / 2, turn); o.location = (at[0] + (x + t / 2) * c0 + 0, at[1] + (x + t / 2) * s0, at[2] + w / 2); o.rotation_euler = (math.pi / 2 * 0, -math.pi / 2, turn)
        if not lying:
            for o in q.obs: o.location.x -= t / 2 * c0; o.location.x += t * c0; o.location.y += t / 2 * s0
        g.obs += q.obs; z += t + .0004; x += t + .001
    return z if lying else x


def picture(g, w, h, s, art="shapes", seed=0, frame="wood", mat_=.07, depth=.028):
    """a framed print on the wall: frame, passe-partout, paper, glass. Back at y = 0"""
    f = .018; fr = s[frame]
    for a, b in (((-w / 2, -depth, 0), (-w / 2 + f, 0, h)), ((w / 2 - f, -depth, 0), (w / 2, 0, h)), ((-w / 2 + f, -depth, 0), (w / 2 - f, 0, f)), ((-w / 2 + f, -depth, h - f), (w / 2 - f, 0, h))): g.block(a, b, fr, .0015)
    m = max(w, h) * mat_; W, H = w - 2 * f, h - 2 * f; g.block((-W / 2, -.012, f), (W / 2, -.010, h - f), dict(kind="lacquer", colour="#f7f5ef", gloss=.08), 0); p = _art(art, W - 2 * m, H - 2 * m, seed, s.get("art", ["#c9b79c", "#8a9489", "#3b3d3c", "#d9cfbf"])); a, b = (W - 2 * m) / 2, (H - 2 * m) / 2; c = h / 2
    g.add([(-a, -.0126, c - b), (a, -.0126, c - b), (a, -.0126, c + b), (-a, -.0126, c + b)], [(0, 1, 2, 3)], dict(kind="print", file=p), smooth=0, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); g.add([(-W / 2, -.02, f), (W / 2, -.02, f), (W / 2, -.02, h - f), (-W / 2, -.02, h - f)], [(0, 1, 2, 3)], dict(kind="glass", still=True), smooth=0)


def _art(kind, w, h, seed, tones):
    """prints of our own: quiet shapes, brush lines, a horizon, a study of leaves. Drawn here, so nobody else holds rights"""
    from PIL import Image, ImageDraw, ImageFilter
    path = f"{A.STORE}/art/{kind}_{seed}_{round(w * 100)}x{round(h * 100)}_{abs(sum(ord(c) * (i + 1) for i, c in enumerate(''.join(tones)))) % 99991}.png"
    if os.path.exists(path): return path
    r = np.random.default_rng(seed + 11); W = 900; H = int(W * h / w); k = 2; im = Image.new("RGB", (W * k, H * k), "#f3efe6"); d = ImageDraw.Draw(im); w_, h_ = W * k, H * k; blob = lambda cx, cy, rx, ry, p=3: [(cx + rx * math.copysign(abs(math.cos(t)) ** (2 / p), math.cos(t)) * (1 + .05 * math.sin(3 * t + seed)), cy + ry * math.copysign(abs(math.sin(t)) ** (2 / p), math.sin(t)) * (1 + .05 * math.cos(2 * t + seed))) for t in np.linspace(0, 6.283, 240)]
    if kind == "shapes":
        for i in range(4): d.polygon(blob(w_ * r.uniform(.3, .7), h_ * (.2 + .2 * i + r.uniform(-.04, .04)), w_ * r.uniform(.14, .30), h_ * r.uniform(.07, .16), r.uniform(1.8, 3.2)), fill=tones[i % len(tones)])
    elif kind == "line":
        for i in range(3):
            t = np.linspace(0, 1, 400); a = r.uniform(0, 6.28, 4); x = w_ * (.5 + .30 * np.sin(2.2 * math.pi * t + a[0]) * np.cos(math.pi * t * r.uniform(.6, 1.6) + a[1])); y = h_ * (.12 + .76 * t) + h_ * .05 * np.sin(7 * t + a[2]); d.line(list(zip(x, y)), fill=tones[-1] if i else tones[0], width=int(w_ * (.006 if i else .05)), joint="curve")
    elif kind == "horizon":
        a = np.linspace(0, 1, h_)[:, None]; n = np.cumsum(r.normal(0, 1, (6, w_)), axis=1); c = np.zeros((h_, w_, 3)); base = [np.array(stuff_rgb(t)) for t in tones]; c[:] = base[-1] * .15 + np.array([240, 235, 225]) * .85
        for i, y in enumerate((.42, .55, .66, .80)): e = y + .05 * n[i] / max(np.abs(n[i]).max(), 1); m = np.clip((a - e[None]) * h_ / 60, 0, 1)[..., None]; c = c * (1 - m * .8) + base[i % len(base)] * m * .8
        im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    elif kind == "leaf":
        for sgn in (-1, 1):
            for i in range(9): t = i / 8; cx, cy = w_ * .5, h_ * (.88 - .7 * t); L = w_ * .30 * math.sin(math.pi * (.15 + .8 * (1 - t))); e = (cx + sgn * L, cy - L * .55); m = ((cx + e[0]) / 2, (cy + e[1]) / 2 + L * .02); n_ = np.array([-(e[1] - cy), e[0] - cx]); n_ = n_ / np.linalg.norm(n_) * L * .13; d.polygon([(cx, cy), (m[0] + n_[0], m[1] + n_[1]), e, (m[0] - n_[0], m[1] - n_[1])], fill=tones[(i + (sgn > 0)) % 2])
        d.line([(w_ * .5, h_ * .95), (w_ * .5, h_ * .14)], fill=tones[-1], width=int(w_ * .006))
    im = im.resize((W, H), Image.LANCZOS); g_ = r.normal(0, 3.2, (H, W, 1)); im = Image.fromarray(np.clip(np.asarray(im).astype(float) + g_, 0, 255).astype(np.uint8)); os.makedirs(os.path.dirname(path), exist_ok=True); im.save(path); return path


stuff_rgb = lambda c: [int(c.lstrip("#")[k:k + 2], 16) for k in (0, 2, 4)]


def leaves(g, P, mat, seed=0):
    """curved, rounded leaves. P: rows of foot (3), direction (3), length, width"""
    r = np.random.default_rng(seed); V, F, uv, pc = [], [], [], []; U = np.linspace(0, 1, 6); W_ = (-1, -.5, 0, .5, 1)
    for q in P:
        c, u, l, b = np.array(q[:3], float), np.array(q[3:6], float), q[6], q[7]; u /= np.linalg.norm(u); w = np.cross(u, [r.normal(0, .4), r.normal(0, .4), 1.0]); w /= np.linalg.norm(w); n = np.cross(w, u); bend, cup_ = r.uniform(.05, .32), r.uniform(.10, .35); k = len(V); rr = r.random(2)
        for t in U:
            e = b * math.sin(math.pi * min(t * .92 + .06, 1)) ** .62
            for a in W_: V.append(c + u * l * t + w * a * e - n * (bend * l * t * t) + n * abs(a) * e * cup_)
        for i in range(5):
            for j in range(4): F.append((k + i * 5 + j, k + i * 5 + j + 1, k + i * 5 + j + 6, k + i * 5 + j + 5)); uv += [(j / 4, U[i]), (j / 4 + .25, U[i]), (j / 4 + .25, U[i + 1]), (j / 4, U[i + 1])]; pc += [rr] * 4
    o = g.add(V, F, mat, smooth=70, uv=uv); o.data.uv_layers["piece"].data.foreach_set("uv", np.asarray(pc, np.float32).ravel()); return o


def stems(g, at, h=.55, n=9, seed=0, kind="branch", tone="#7d6b52"):
    """twigs in a vase. leaf: eucalyptus, round leaves in pairs; olive: narrow leaves; grass: dry plumes; branch: bare twigs with buds"""
    r = np.random.default_rng(seed); m = dict(kind="lacquer", colour=tone, gloss=.2); L_ = []; n = max(3, int(n * (.6 if kind in ("leaf", "olive") else 1)))
    for i in range(n):
        a = i * 2.4 + r.uniform(-.4, .4); b = r.uniform(.10, .46); t = np.linspace(0, 1, 14); L = h * r.uniform(.72, 1.12); wob = r.uniform(-.02, .02, (2, 1)) * np.sin(t * r.uniform(4, 8))[None]; p = np.c_[np.cos(a) * b * L * t ** 1.7 + .012 * np.cos(a) + wob[0], np.sin(a) * b * L * t ** 1.7 + .012 * np.sin(a) + wob[1], L * t * (1 - .10 * t)] + np.asarray(at); g.tube(p, np.linspace(.0026, .0009, 14), m, n=7); pos = lambda q: np.array([np.interp(q, t, p[:, k]) for k in range(3)])
        if kind in ("leaf", "olive"):
            for j, q in enumerate(np.linspace(.26, .985, int(15 * h / .5) if kind == "leaf" else int(24 * h / .5))):
                d = pos(min(q + .03, 1)) - pos(q - .03); d /= np.linalg.norm(d); e = np.cross(d, [math.cos(j * 1.57 + i), math.sin(j * 1.57 + i), .2]); e /= np.linalg.norm(e); size = (.030 if kind == "leaf" else .042) * (1.15 - .55 * q) * r.uniform(.8, 1.15)
                for side in (-1, 1): L_.append((*pos(q), *(e * side + d * r.uniform(.25, .7)), size, size * (.42 if kind == "leaf" else .13)))
            L_.append((*pos(1), *(pos(1) - pos(.95)), .018, .005))
        elif kind == "grass":
            for _ in range(130): q = r.uniform(.62, 1.0); c = pos(q); d = r.normal(0, .55, 3) + (pos(1) - pos(.7)) / max(np.linalg.norm(pos(1) - pos(.7)), 1e-6) * 1.6; L_.append((*c, *d, r.uniform(.020, .042) * (1.25 - q * .6), .0011))
        else:
            for _ in range(9): q = r.uniform(.3, .98); L_.append((*pos(q), *r.normal(0, 1, 3), r.uniform(.006, .012), .0032))
    col = dict(leaf=("#66786a", "#97a89a"), olive=("#4f6142", "#8b9a77"), grass=("#b9a27a", "#e2d4b8"), branch=("#8a7a5c", "#b7a88a"))[kind]; leaves(g, L_, stuff.make(dict(kind="leaf", foot=col[0], tip=col[1], dry=.1, patch=.25)), seed)


def bowl(g, at, r=.14, h=.07, mat=None, t=.006): p = [(r * math.sqrt(1 - (1 - q) ** 2) * .97 + .012, h * q) for q in np.linspace(.0, 1, 16)]; g.lathe([(.03, 0)] + p + [(a - t, b) for a, b in p[::-1]] + [(.0005, t * 1.3)], mat, at=at)


def smooth_profile(p, n=9):
    """a soft line through the points of a profile"""
    p = np.asarray(p, float); q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False): out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return [tuple(v) for v in out] + [tuple(p[-1])]


def vase(g, at, prof, mat, scale=1.0): P = [(max(r, .004) * scale, max(z, 0) * scale) for r, z in smooth_profile(prof)]; g.lathe(P + [(max(r - .004, .001), z) for r, z in P[::-1][:-1]] + [(.0005, .006)], mat, at=at)


VASES = dict(bottle=[(.055, 0), (.075, .02), (.085, .07), (.078, .12), (.045, .17), (.024, .21), (.021, .27), (.027, .29)], round=[(.05, 0), (.095, .04), (.115, .10), (.10, .16), (.055, .20), (.042, .215), (.05, .23)], tall=[(.05, 0), (.058, .01), (.062, .15), (.055, .30), (.050, .36), (.055, .38)], jug=[(.07, 0), (.10, .05), (.105, .14), (.085, .22), (.06, .27), (.065, .30)])


def candle(g, at, h=.18, r=.011, mat=None, holder=None):
    z = at[2]; g.lathe([(.032, 0), (.034, .004), (.012, .012), (.010, .05), (.016, .055), (.016, .07)], holder, at=at); g.lathe([(r, .06), (r, .06 + h), (r * .8, .06 + h + .002)], mat or dict(kind="wax"), at=at); g.tube([(at[0], at[1], z + .06 + h), (at[0] + .001, at[1], z + .07 + h)], .0008, BLACK, n=6)


def pad_up(g, x0, x1, z0, z1, y0, y1, mat, r=.03):
    """an upholstered field standing upright (headboards): front to -y"""
    o = pad(g, (x0 + .002, z0, 0), (x1 - .002, z1, y1 - y0), mat, r, .010); o.rotation_euler = (math.pi / 2, 0, 0); o.location = (0, y1, 0)
    import mathutils
    o.data.transform(mathutils.Matrix.LocRotScale(o.location, o.rotation_euler, None)); o.location = (0, 0, 0); o.rotation_euler = (0, 0, 0); return o


def laptop(g, at, turn=0.0, open_=1.85):
    """an open laptop: metal body with real keys, a lit screen"""
    al = dict(kind="metal", colour="#b9bbbd", gloss=.6); q = Group(g.name, g.col); q.loft(pebble(outline(.312, .221, .012, 5), 0, .0075, .003), al); k = dict(kind="lacquer", colour="#1b1c1d", gloss=.35)
    for r_ in range(5):
        for c in range(14): x = -.1365 + c * .0195 + (.0 if r_ else 0); y = .068 - r_ * .0195; q.block((x, y - .008, .0072), (x + .0165, y + .008, .0086), k, .001)
    q.block((-.055, .068 - 5 * .0195 - .008, .0072), (.055, .068 - 5 * .0195 + .008, .0086), k, .001); q.block((-.052, -.098, .0074), (.052, -.040, .0079), al, .0005); a = open_; u = np.array([0, -math.cos(a), math.sin(a)]); n = np.array([0, -math.sin(a), -math.cos(a)]); o = np.array([0, .1085, .008]); R = outline(.312, .215, .012, 5); f = lambda d, k_=1.0: np.array([o + np.array([x * k_, 0, 0]) + u * ((y * k_) + .1075) + n * d for x, y in R]); q.loft([f(-.005), f(0)], al); w, h = .148, .092; S = np.array([o + np.array([x, 0, 0]) + u * (y + .109) + n * .0004 for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]); q.add([o + np.array([x, 0, 0]) + u * (y + .1075) + n * .0002 for x, y in ((-.154, -.105), (.154, -.105), (.154, .105), (-.154, .105))], [(0, 1, 2, 3)], T_BLACK, smooth=0); q.add(S, [(0, 1, 2, 3)], dict(kind="screen", file=_art("horizon", w, h, 5, ["#6f8f9a", "#a9b8a8", "#d9cfbf", "#3b4a4c"])), smooth=0, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    for b in q.obs: b.location = at; b.rotation_euler = (0, 0, turn)
    g.obs += q.obs


T_BLACK = dict(kind="lacquer", colour="#0a0a0a", gloss=.8)


# ------------------------------------------------------------------ lamps
def bulb(g, at, watt=9, kelvin=2700, r=.03, on=True):
    """a frosted bulb and its real light: 9 W LED = 800 lm"""
    g.lathe([(.012, -.055), (.014, -.045), (r, -.012), (r, .006), (r * .7, r * .8), (0.0005, r * 1.05)], dict(kind="glow", kelvin=kelvin, strength=1.2), at=at, tag="bulb").visible_shadow = False
    l = bpy.data.lights.new(g.name + " light", "POINT"); l.energy = watt * LUX; l.shadow_soft_size = r; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = at; o["lamp"] = watt; g.obs.append(o)


LUX = .0047      # W of an LED (89 lm each) in the scale of the sky, where direct sun is 4.7 = 90,000 lux. So lamps and daylight stand in their real proportion


def pendant(g, drop, s, shade="dome", size=.42, on=True, mat="shade", kelvin=2700):
    """hangs from the ceiling at z = 0 (the thing is put at ceiling height): canopy, cord, shade, bulb"""
    g.lathe([(.05, -.022), (.052, -.02), (.052, -.002), (.05, 0)], s["metal"]); g.tube([(0, 0, -.02), (0, 0, -drop)], .0028, dict(kind="cloth", tex="rough_linen", dye="#2a2927"), n=8); z = -drop; r = size / 2
    prof = dict(dome=[(.028, 0), (.06, -.012), (r * .62, -.075), (r * .90, -.16), (r, -.235)], cone=[(.03, 0), (.045, -.02), (r * .98, -.21), (r, -.225)], bell=[(.03, 0), (.075, -.02), (.085, -.10), (r * .6, -.17), (r, -.21)], cylinder=[(.02, 0), (r, -.004), (r, -.24)], disc=[(.03, 0), (r * .5, -.03), (r, -.07), (r, -.075)])[shade] if shade in ("dome", "cone", "bell", "cylinder", "disc") else None
    if prof: g.lathe([(a, b + z) for a, b in prof] + [(max(a - .0025, .001), b + z) for a, b in prof[::-1]], s[mat], smooth=60); bulb(g, (0, 0, z - (.10 if shade != "disc" else .05)), 9, kelvin, on=on); g.lathe([(.018, z - .06), (.018, z + .005), (.010, z + .02)], s["metal"])
    elif shade == "globe": g.lathe([(.03, z - .0), (.035, z - .03)], s["metal"]); g.lathe([(max(r * math.sin(a), .001), z - .03 - r + r * math.cos(a)) for a in np.linspace(math.pi, .14, 40)], dict(kind="glow", kelvin=kelvin, strength=.25));
    elif shade == "paper":
        P = [(max(r * math.sin(a) * (1 + .012 * (k % 2)), .02), z - .05 - r * .8 + r * .8 * math.cos(a)) for k, a in enumerate(np.linspace(math.pi - .22, .22, 46))]; q_ = g.lathe(P, s["paper"], smooth=20); q_.visible_shadow = False; bulb(g, (0, 0, z - r * .85), 12, kelvin, r=.045, on=on)


def downlight(g, s, on=True, watt=6, kelvin=2900):
    """a flush spot in the ceiling: thin ring, dark cone, lens"""
    g.lathe([(.034, -.0005), (.043, -.003), (.044, -.001), (.044, 0)], s.get("spot", WHITE)); g.lathe([(.034, -.001), (.026, .0)], dict(kind="lacquer", colour="#d8d6d0", gloss=.6)); g.lathe([(.0005, -.0012), (.026, -.0012)], dict(kind="glow", kelvin=kelvin, strength=4.0))
    l = bpy.data.lights.new(g.name + " light", "SPOT"); l.energy = watt * LUX * 3; l.spot_size = math.radians(75); l.spot_blend = .7; l.shadow_soft_size = .03; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = (0, 0, -.006); o["lamp"] = watt; g.obs.append(o)


# ------------------------------------------------------------------ more stuff
def yarn(n, k):
    r = n.node("ShaderNodeObjectInfo", "Random"); c = n.tone(n.node("ShaderNodeRGB"), 1, 1); s = c.node; q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"]); n.put(s, "Color", q); n.put(s, "Value", n.add(.88, n.mul(r, .24))); n.end(Base_Color=c, Roughness=.95, Specular_IOR_Level=.15, Sheen_Weight=.4, Sheen_Roughness=.5)


def pages(n, k): u, v = n.uv(); n.end(Base_Color=n.mix(n.noise(n.xy(n.mul(u, 3), n.mul(v, 1400)), 1.0, 2.0), "#e9e1cf", "#f6f1e4"), Roughness=.85)


def fruit(n, k): p = n.node("ShaderNodeTexCoord", 3); n.end(Base_Color=n.mix(n.noise(p, 7.0, 3.0), k["colour"], k.get("blush", "#a8542e")), Roughness=.38, Specular_IOR_Level=.45, Normal=n.bump(n.noise(p, 160.0, 2.0), .3, .0006))


def wax(n, k): n.end(Base_Color=k.get("colour", "#f1ead9"), Roughness=.45, Subsurface_Weight=.5, Subsurface_Scale=.01)


def print_(n, k): u = n.node("ShaderNodeUVMap", at=dict(uv_map="m")); n.end(Base_Color=n.image(k["file"], u), Roughness=.8, Specular_IOR_Level=.2)


def veil(n, k):
    """curtain cloth: part of the light goes through; a sheer lets one see through"""
    u, v = n.uv(); m = A.haven(k.get("tex", "rough_linen")); su, sv = m["size"]; q = n.xy(n.div(u, su), n.div(v, sv)); g = n.t.nodes.new("ShaderNodeRGBToBW"); n.t.links.new(n.image(m["color"], q), g.inputs[0]); w = n.add(.88, n.mul(g.outputs[0], .25)); c = n.tone(n.node("ShaderNodeRGB"), 1, 1); s = c.node; r = n.node("ShaderNodeRGB"); r.default_value = stuff.rgb(k["colour"]); n.put(s, "Color", r); n.put(s, "Value", w); nm = n.node("ShaderNodeNormalMap", at=dict(uv_map="m"), Strength=k.get("relief", .7), Color=n.image(m["normal"], q, True)); nm = n.bump(n.noise(n.xy(n.mul(u, 5.0), n.mul(v, 1.6)), 1.0, 3.0, .55), .5, .010, nm)
    d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", c); n.put(d, "Roughness", .9); n.put(d, "Specular IOR Level", .2); n.put(d, "Sheen Weight", .2); n.put(d, "Normal", nm); t = n.node("ShaderNodeBsdfTranslucent", Color=c, Normal=nm); a = n.node("ShaderNodeMixShader", None); n.put(a, 0, k.get("glow", .4)); n.put(a, 1, d.outputs[0]); n.put(a, 2, t)
    if k.get("open"): p = n.node("ShaderNodeBsdfTransparent", Color=(1, 1, 1, 1)); b = n.node("ShaderNodeMixShader", None); n.put(b, 0, k["open"]); n.put(b, 1, a.outputs[0]); n.put(b, 2, p); n.close(b.outputs[0])
    else: n.close(a.outputs[0])


def tinted(n, k): n.end(Base_Color=k["colour"], Roughness=.04, Transmission_Weight=.75, IOR=1.45)


def screen(n, k): u = n.node("ShaderNodeUVMap", at=dict(uv_map="m")); n.end(Base_Color="#050505", Roughness=.08, Emission_Color=n.image(k["file"], u), Emission_Strength=.035)


stuff.KINDS.update(fruit=fruit, screen=screen, tinted=tinted, yarn=yarn, pages=pages, wax=wax, print=print_, veil=veil)
