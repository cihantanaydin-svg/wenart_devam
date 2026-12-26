"""Things we make ourselves, in real sizes: textiles, lamps, pictures, books, cabinets, bathroom ware. Each maker gets a Group (frame of the thing: x right, front to -y, z up), its size and the style's stuff `s`
(names of materials: wood, metal, linen, wool, ceramic, stone, front ..). A new kind of thing is a new function here, never a special case in a room."""
from __future__ import annotations
import math, os
import numpy as np
import bpy
from . import assets as A, cloth as C, stuff
from .shapes import Group, dye, outline, pebble, ring
from . import garden          # its leaves are used in vases

WHITE = dict(kind="lacquer", colour="#f3f2ee", gloss=.5)
BLACK = dict(kind="lacquer", colour="#1c1c1c", gloss=.5)
CLOTH = f"{A.STORE}/cloth"        # settled cloth is stored here


def model(g, id, w=None, d=None, h=None, turn=0.0, dyes=None, at=(0, 0, 0), res="2k", part=None, most=.12, flip=False):
    """a library model, standing at `at`, brought to the wanted width (never bent: one scale for all sides, at most 12 % off the real product)"""
    import json, mathutils
    key = json.dumps([id, w and round(float(w), 3), d and round(float(d), 3), h and round(float(h), 3), dyes, res, part, most, bool(flip)], sort_keys=True); put = mathutils.Matrix.Translation(at) @ mathutils.Matrix.Rotation(turn, 4, "Z"); twin = [m for m in bpy.data.meshes if m.get("twin") == key]
    if twin:                                                   # eight equal chairs are one model and eight places
        keep = [bpy.data.objects.new(f"{g.name} {id}", m) for m in twin]
        for o, m in zip(keep, twin): g.col.objects.link(o); o.matrix_world = put @ mathutils.Matrix(np.array(m["at"]).reshape(4, 4).tolist())
        g.take(keep); g.size = tuple(twin[0]["size"]); return keep
    new = A.bring(A.path(id, res)); keep = [o for o in new if o.type == "MESH" and (part is None or any(q in o.name for q in ([part] if isinstance(part, str) else part)))]
    if flip:                                                   # BlenderKit stores what hangs with its ceiling plate on the ground
        for o in keep: m = mathutils.Matrix.Rotation(math.pi, 4, "X") @ o.matrix_world; o.parent = None; o.matrix_world = m
        bpy.context.view_layer.update()
    P = np.array([o.matrix_world @ mathutils.Vector(q) for o in keep for q in o.bound_box]); lo, hi = P.min(0), P.max(0); s = hi - lo; k = 1.0; want = [(w, s[0]), (d, s[1]), (h, s[2])]
    for a, b in want:
        if a: k = float(np.clip(a / b, 1 / (1 + most), 1 + most)); break
    c, q = math.cos(turn), math.sin(turn); M = mathutils.Matrix.Translation(at) @ mathutils.Matrix.Rotation(turn, 4, "Z") @ mathutils.Matrix.Scale(k, 4) @ mathutils.Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
    for o in keep: m = M @ o.matrix_world; o.parent = None; o.matrix_world = m; [z.objects.unlink(o) for z in list(o.users_collection)]; g.col.objects.link(o); o.name = f"{g.name} {id}"
    for o in new:
        if o not in keep: bpy.data.objects.remove(o)
    if keep:                                                     # how high each point lies: dyes and lamp shades ask for it
        for o in keep: v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", v); m = np.array(o.matrix_world); z = (v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])[:, 2] - at[2]; a = o.data.attributes.get("up") or o.data.attributes.new("up", "FLOAT", "POINT"); a.data.foreach_set("value", z.astype(np.float32))
        if dyes: dye(keep, dyes)
    for o in keep:
        for m in o.data.materials:
            b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
            if b and not b.inputs["Normal"].is_linked: e = m.node_tree.nodes.new("ShaderNodeBevel"); e.inputs[0].default_value = .0015; e.samples = 4; m.node_tree.links.new(e.outputs[0], b.inputs["Normal"])
    g.take(keep); g.size = tuple(float(v) * k for v in s); bpy.context.view_layer.update(); back = put.inverted()
    for o in keep:
        if o.data.users > 1: o.data = o.data.copy()
        o.data["twin"] = key; o.data["at"] = [v for row in (back @ o.matrix_world) for v in row]; o.data["size"] = list(g.size)
    return keep


# ------------------------------------------------------------------ textiles
def curtain(g, w, h, s, cloth="curtain", seed=0, full=2.1, floor=.012, side=1, wall=.10, track=False):
    """one hanging panel of width w (gathered) below a rail: at every ring a fold goes to the wall or into the room, each of another width, further down other widths again; then the cloth hangs down for a moment by its own weight. wall: how far behind it the wall is; track: small gliders instead of rings"""
    r = np.random.default_rng(seed); n = max(5, round(w / (.078 if track else .056))) + 1; R = np.linspace(-w / 2 + .012, w / 2 - .012, n) + np.r_[0, r.normal(0, .006, n - 2), 0]; W = w * full; nu, nv = max(24, round(W / .019)) + 1, 56; u, v = np.linspace(0, 1, nu), np.linspace(0, 1, nv); p = r.uniform(0, 6.28, 6)
    c = np.r_[0, np.cumsum(r.uniform(.65, 1.4, n - 1))]; c /= c[-1]; low = np.r_[0, np.cumsum(np.diff(c) * r.uniform(.65, 1.45, n - 1))]; low /= low[-1]; D = np.stack(np.meshgrid(u * W, -v * (h - floor)), -1); X = np.zeros((1, nv, nu, 3), np.float32); mid = np.arange(n - 1) + .5
    for i, t in enumerate(v): m = .5 - .5 * math.cos(math.pi * min(1, t * 1.15)); q = c * (1 - m) + low * m; f = np.interp(u, q, np.arange(n)); x = np.interp(f, np.arange(n), R * (1 - .08 * m * side) + m * .02 * np.sin(np.arange(n) * 1.9 + p[0])); a = np.sqrt(np.maximum(np.interp(f, mid, np.diff(q) * W) ** 2 - np.interp(f, mid, np.diff(R)) ** 2, 1e-4)) * .42; X[0, i] = np.c_[x + .010 * m * np.sin(2 * math.pi * f + p[1]), np.minimum(a * np.sin(math.pi * f) * (.94 + .12 * m) + .010 * m * np.sin(f * .9 + p[2]), wall - .012), np.full(nu, floor + (h - floor) * (1 - t))]
    pin = np.zeros((nv, nu), bool); pin[0] = True; X = C.settle(X, D, C.Room(wall - .006, floor), secs=.4, sub=900, bend=.02, bend2=.01, shear=.02, own=.010, drag=8, stop=.5, pin=pin, tie=X, tied=.0006, store=CLOTH)[0]; N = C.areas(X[None])[0]; N /= np.maximum(np.linalg.norm(N, axis=-1), 1e-9)[..., None]
    for Y, k in ((X, D), ((X + N * .0016)[-3 if track else -4:], D[-3 if track else -4:]), ((X + N * .0016)[:2], D[:2])): o = g.sheet(Y, k + (0 if Y is X else .31), s[cloth]); m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1          # the hem below and the band at the top are double
    ring_ = s.get("metal", BLACK); a = np.linspace(0, 2 * math.pi, 21)
    with g.one():
        for x in R:
            if track: g.block((x - .0035, -.003, h - .004), (x + .0035, .003, h + .014), WHITE, 0)
            else: e = r.uniform(-.25, .25); g.tube([(x + .0175 * math.cos(q) * math.sin(e), .0175 * math.cos(q) * math.cos(e), h + .0355 + .0175 * math.sin(q)) for q in a], .0016, ring_, n=8); g.tube([(x, .0015, h + .019), (x, -.0025, h + .014), (x, .001, h + .009), (x, .003, h - .006), (x, .0005, h - .012), (x, -.003, h - .006)], .0011, ring_, n=6, soft=2)          # a ring on the rod, a small hook from it through the band


def curtains(g, w, h, s, seed=0, sheer=True, rail="metal", stack=.26, cloth="curtain", part=0.0):
    """a window with a rod, two drapes pushed to the sides and, close to the wall on its own thin track, a fine sheer that covers the glass. rail "trim": a slim white track with gliders instead of rod and rings; part: how much of the glass the sheer leaves free, drawn to one side, so that one sees the garden"""
    W = w; m = s[rail]; y = -.148 if sheer else -.095; slim = rail == "trim"; z = h + (.011 if slim else .042); g.block((-W / 2 - .01, y - .011, h + .003), (W / 2 + .01, y + .011, h + .019), m, .002) if slim else g.tube([(-W / 2 - .04, y, z), (W / 2 + .04, y, z)], .011, m); [g.lathe([(.0, -.005), (.018, 0), (.022, .014), (.018, .03), (0, .034)], m, at=(x, y, z - .015), n=24) for x in (() if slim else (-W / 2 - .045, W / 2 + .045))]; [g.tube([(x, y, z), (x, -.004, z)], .007, m) for x in np.linspace(-W / 2 + .05, W / 2 - .05, max(2, math.ceil(W / 1.6) + (W > 1.6)))]
    one = W < .95; c = max(.24, W * .36) if one else max(.34, W * stack / 2); put = lambda q, x, y: ([setattr(o, "location", (o.location.x + x, o.location.y + y, o.location.z)) for o in q.obs], g.obs.extend(q.obs))
    for k, x in ((0, -W / 2 + c / 2), (1, W / 2 - c / 2))[slice(seed % 2, seed % 2 + 1) if one else slice(2)]: q = Group(g.name, g.col); curtain(q, round(c + .03 * (k - .5), 2), h, s, cloth, seed * 7 + k, 2.0 + .15 * (seed + k & 1), wall=-y - .085 * sheer, track=slim); put(q, x, y)          # its folds stay before the sheer; a narrow window has one drape
    if sheer: ws = (W - .06) * (1 - (part if W > 1.5 else 0)); q = Group(g.name, g.col); curtain(q, round(ws, 2), h - .01, s if "sheer" in s else dict(s, sheer=s[cloth]), "sheer", seed * 7 + 5, 1.45 + .5 * part, wall=.046, track=slim); put(q, (W - .06 - ws) / 2 * (1 if seed % 2 else -1), -.046)
    if sheer and not slim: g.tube([(-W / 2 + .01, -.046, h + .024), (W / 2 - .01, -.046, h + .024)], .0065, m, n=12); [g.lathe([(.0, 0), (.010, .002), (.010, .012), (0, .014)], m, at=(x, -.046, h + .017), n=18) for x in (-W / 2, W / 2)]; [g.tube([(x, -.046, h + .024), (x, -.004, h + .024)], .0055, m, n=10) for x in np.linspace(-W / 2 + .12, W / 2 - .12, max(2, round(W / 1.2)))]          # its own thin rod with small rings
    if sheer and slim: t = s.get("trim", WHITE); g.block((-W / 2 + .01, -.054, h + .003), (W / 2 - .01, -.038, h + .015), t, .002); [g.tube([(x, -.046, h + .009), (x, -.004, h + .009)], .004, t, n=10) for x in np.linspace(-W / 2 + .12, W / 2 - .12, max(2, round(W / .8)))]


def rug_art(id, wide=900):
    """the pattern of a real rug, seen straight from above, long side across (from its library model)"""
    import mathutils
    path = f"{A.STORE}/art/rug_{id}.png"; f = A.abo(id)
    if os.path.exists(path): return path
    from PIL import Image
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f); new = [o for o in bpy.data.objects if o not in old]; bpy.context.view_layer.update(); V, T, U, M, mats = [], [], [], [], []; n = 0
    for o in new:
        if o.type != "MESH": continue
        me = o.data; me.calc_loop_triangles(); m = np.array(o.matrix_world); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); V.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]); q = np.empty(len(me.loops) * 2); me.uv_layers[0].data.foreach_get("uv", q); q = q.reshape(-1, 2); T += [tuple(i + n for i in t.vertices) for t in me.loop_triangles]; U += [q[list(t.loops)] for t in me.loop_triangles]; M += [len(mats) + t.material_index for t in me.loop_triangles]; mats += list(me.materials); n += len(me.vertices)
    V = np.vstack(V); lo, hi = V.min(0), V.max(0); L = hi - lo; tree = mathutils.bvhtree.BVHTree.FromPolygons([tuple(v) for v in V], T); im = [stuff.photo_of(next(b for b in m.node_tree.nodes if b.type == "BSDF_PRINCIPLED").inputs["Base Color"].links[0].from_socket).node.image for m in mats]; px = [np.array(i.pixels[:]).reshape(i.size[1], i.size[0], -1)[..., :3] for i in im]; k = L[0] >= L[1]; a, b = (0, 1) if k else (1, 0); h = round(wide * L[b] / L[a]); out = np.zeros((h, wide, 3)); in_ = .004
    for r_ in range(h):
        for c in range(wide):
            p = [0, 0, float(hi[2]) + 1]; p[a] = float(lo[a] + L[a] * (in_ + (1 - 2 * in_) * (c + .5) / wide)); p[b] = float(hi[b] - L[b] * (in_ + (1 - 2 * in_) * (r_ + .5) / h)); q, _, i, _ = tree.ray_cast(p, (0, 0, -1))
            if i is None: out[r_, c] = out[r_, c - 1] if c else 0; continue
            A3 = V[list(T[i])]; e0, e1, e2 = A3[1] - A3[0], A3[2] - A3[0], np.array(q) - A3[0]; d00, d01, d11, d20, d21 = e0 @ e0, e0 @ e1, e1 @ e1, e2 @ e0, e2 @ e1; D_ = d00 * d11 - d01 * d01 or 1e-12; y, z = (d11 * d20 - d01 * d21) / D_, (d00 * d21 - d01 * d20) / D_; uv = U[i][0] * (1 - y - z) + U[i][1] * y + U[i][2] * z; P = px[M[i]]; out[r_, c] = P[int(uv[1] % 1 * P.shape[0]) % P.shape[0], int(uv[0] % 1 * P.shape[1]) % P.shape[1]]
    for o in new: bpy.data.objects.remove(o)
    os.makedirs(os.path.dirname(path), exist_ok=True); Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(path); return path


TASSELS = {"B0719STF79": .052, "B072PW7DW9": .036}          # what the photo of a rug shows of its tassels, as a part of its length: pulled over a pile they become black blocks


def trimmed(f, part):
    """a picture of a rug without its two short ends"""
    from PIL import Image
    g = f"{f[:-4]}_{round(part * 1000)}.png"
    if part and not os.path.exists(g): p = Image.open(f); k = round(p.width * part); p.crop((k, 0, p.width - k, p.height)).save(g)
    return g if part else f


def drawn(mark, w, d, ground, ink, wide=1400):
    """the pattern of a flat weave as a picture, long side across: mark(u, v) tells where the second yarn runs. Nothing woven by hand is ruled: the bands wander by a few mm and their edges are as rough as the threads"""
    import hashlib
    from PIL import Image
    h = round(wide * min(w, d) / max(w, d)); U, V = np.meshgrid((np.arange(wide) + .5) / wide - .5, .5 - (np.arange(h) + .5) / h); r = np.random.default_rng(3); n = wide if w >= d else h; q = (np.interp(np.arange(n), np.linspace(0, n, 9), r.normal(0, .003, 9)) + np.repeat(r.normal(0, .0012, n // 4 + 1), 4)[:n]) / d; m = mark(U, V + q) if w >= d else mark(-V, U + q[:, None]); im = np.where(m[..., None], *([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (ink, ground))).astype(np.uint8)
    f = f"{A.STORE}/art/weave_{hashlib.md5(im.tobytes()).hexdigest()[:10]}.png"; os.makedirs(os.path.dirname(f), exist_ok=True); os.path.exists(f) or Image.fromarray(im).save(f); return f


def rug(g, w, d, s, how="loop", seed=0, colour=None, mark=None, high=.011, art=None):
    """a wool rug with a real pile: a body, on it some hundred thousand small loops or tufts. art: a library rug whose pattern the pile takes; how "flat": woven, without pile"""
    from .garden import scatter, _raw
    if how == "flat" or art:
        q = s["rug"]; o = outline(w, d, .008, 3); f = trimmed(rug_art(art), TASSELS.get(art, 0)) if art else drawn(mark, w, d, q["colour"], q.get("mark", "#8a8378")) if mark else None; look = dict(size=[round(float(w), 4), round(float(d), 4)], turn=bool(d > w), file=f, val=q.get("val", 1.0), sat=q.get("sat", 1.0)); b = g.loft(pebble(o, 0, .006 if how == "flat" else .007, .0025), dict(kind="lacquer", colour=q["colour"], gloss=.05)); b.name = f"{g.name} {len(bpy.data.objects)}"; b.data.materials[0] = stuff.make(dict(look, kind="weave", colour=q["colour"], of=b.name))
        if how == "flat":
            for y in np.arange(-(w if d > w else d) / 2 + .01, (w if d > w else d) / 2, .016):          # its fringe at the short ends
                for e in (-1, 1): a = e * (max(w, d) / 2); r_ = np.random.default_rng(int((y + 9) * 1e4) + e); z = [(a - e * .004, y, .004), (a + e * .02, y + r_.normal(0, .002), .003), (a + e * r_.uniform(.038, .055), y + r_.normal(0, .006), .002)]; g.tube([(p[1], p[0], p[2]) for p in z] if d > w else z, .0016, dict(kind="lacquer", colour="#d9cfba", gloss=.05), n=5)
            return
        s = dict(s, rug=dict(q, art=dict(look, of=b.name))); mark = None
    r = np.random.default_rng(seed); q = s["rug"] if colour is None else dict(s["rug"], colour=colour); o = outline(w, d, .012, 3); q.get("art") or g.loft(pebble(o, 0, .007, .003), dict(kind="lacquer", colour=q["colour"], gloss=.05)); step = .0085 if how == "loop" else .0075; X, Y = np.meshgrid(np.arange(-w / 2 + .004, w / 2, step), np.arange(-d / 2 + .004, d / 2, step)); P = np.c_[X.ravel(), Y.ravel()]; P[:, 0] += (np.round((P[:, 1] + d / 2) / step).astype(int) % 2) * step / 2; P += r.uniform(-.0018, .0018, P.shape); n = len(P); which = r.integers(0, 3, n)
    if mark: which += 3 * mark(P[:, 0] / w, P[:, 1] / d).astype(int)
    kinds = []
    for c in [q["colour"]] + ([q.get("mark", "#8a8378")] if mark else []):
        m = stuff.make(dict(q["art"], kind="yarn", colour=c) if q.get("art") else dict(kind="yarn", colour=c))
        for k in range(3):
            V, F = [], []
            if how == "loop":
                for i in range(5):
                    for j in range(6): a, b = math.pi * i / 4, 2 * math.pi * j / 6; V.append((.0058 * math.sin(a) * math.cos(b) * (1 + .15 * k), .0046 * math.sin(a) * math.sin(b), high * (.5 - .5 * math.cos(a)) + .001))
                F = [(i * 6 + j, i * 6 + (j + 1) % 6, i * 6 + 6 + (j + 1) % 6, i * 6 + 6 + j) for i in range(4) for j in range(6)]
            else:
                for i in range(9): a = r.uniform(0, 6.28); c0 = r.normal(0, .0028, 2); l = r.uniform(.2, .8) * high; e = (c0[0] + l * math.cos(a), c0[1] + l * math.sin(a)); w0 = .0009; b = len(V); V += [(c0[0] - w0, c0[1], 0), (c0[0] + w0, c0[1], 0), (e[0], e[1], high * r.uniform(.8, 1.1))]; F.append((b, b + 1, b + 2))
            z = _raw(f"yarn {k}", V, F, [m], smooth=True); kinds.append(z.data); bpy.data.objects.remove(z)
    q_ = np.sin(P[:, 0] * 3.1 + 1.3 * np.sin(P[:, 1] * 2.3 + seed)) * np.cos(P[:, 1] * 3.7 + .8 * np.sin(P[:, 0] * 4.1)); lie = .5 + .5 * q_; z = scatter(f"{g.name} pile {len(bpy.data.objects)}", kinds, np.c_[P, np.full(n, .006), r.uniform(0, 6.28, n) if how == "loop" else 1.2 + 1.6 * q_ + r.normal(0, .5, n), r.uniform(.85, 1.2, n) * (.90 + .16 * lie), (.10 if how == "loop" else .42) * q_ + r.normal(0, .06, n), which], g.col); g.take([z])


def bag(g, X, D, sewn, mat, smooth=80, fine=1):
    """two sheets sewn together become one mesh. Beyond the seam only one of them is left, a thin edge, so that no two faces lie in one another"""
    n = sewn.size; i = np.arange(n).reshape(sewn.shape); q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); w = sewn.ravel(); low = np.where(w, np.arange(n), n + np.arange(n)); f = low[q[~w[q].all(1)]][:, ::-1]; used = np.unique(np.r_[q.ravel(), f.ravel()]); new = np.full(2 * n, -1); new[used] = np.arange(len(used)); U = np.vstack([D.reshape(-1, 2), D.reshape(-1, 2) + [3 * np.ptp(D[..., 0]), 0]]); L = np.vstack([q, np.where(f < n, f + n, f)]); o = g.add(X.reshape(-1, 3)[used], new[np.vstack([q, f])].tolist(), mat, smooth=smooth, uv=U[L.ravel()])
    if fine: m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = fine
    return o


def filled(w, h, t=.16, seed=0, cell=.0068, seam=.0065, full=.88, by=.035):
    """a cushion as it comes from the shop: two sheets sewn at the edge over a soft filling; the seam is a little shorter than its cloth, so fine folds run from it. seam: how wide the flat edge beyond the stitches is
    -> two sheets of points (x width, y thickness, z height from 0), their pattern, where they are sewn, how thick the filling is"""
    from scipy.ndimage import gaussian_filter1d
    D = C.flat(w, h, cell); ny, nx = D.shape[:2]; r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 6); u, v = D[..., 0] / (w / 2), D[..., 1] / (h / 2); cut = lambda q, l: 1 - 2 * 1.45 * (t / 2 / l) ** 2 * (1 - (1 - np.abs(q) ** 2.2) ** (2 * full)); D = np.dstack([D[..., 0] * cut(v, w), D[..., 1] * cut(u, h)]) * (1 - .055 * np.abs(u * v) ** 14)[..., None]          # the filling pulls the middle of every side in: the corners are cut back by as much and rounded, as a tailor does it, else they stand out like horns
    e = np.minimum(np.minimum(np.arange(nx), nx - 1 - np.arange(nx))[None], np.minimum(np.arange(ny), ny - 1 - np.arange(ny))[:, None]); k = max(1, round(seam / cell)); sewn = e <= k; q = lambda a, l: np.clip(np.abs(a) / (1 - 2 * k * cell / l), 0, 1); fill = t * ((1 - q(u, w) ** 2.2) * (1 - q(v, h) ** 2.2)) ** full * (1 + .10 * np.sin(5 * u + p[2]) * np.sin(4 * v + p[3]) * (1 - np.abs(u * v))); z = .003 * np.sin(D[..., 0] * 31 + p[0]) * np.sin(D[..., 1] * 27 + p[1])
    for again in (True, False):
        X = C.settle(np.stack([np.dstack([D, z + .004]), np.dstack([D, z - .004])]), D, secs=.7, g=0, stuff=fill, weld=sewn, ease=-by * np.clip((k + 1 - e) / k, 0, 1) * (np.abs(u * v) < .8), bend=.03, drag=20, store=CLOTH)
        if again:                                               # try it on: where a side still curves in between its corners the cloth is cut that much longer there and sewn once more
            long = [1 + .7 * np.clip(np.interp(.8, np.linspace(-1, 1, len(q)), q) / 2 + np.interp(-.8, np.linspace(-1, 1, len(q)), q) / 2 - q, 0, None) / q for q in (gaussian_filter1d(X[0, :, -1, 0] - X[0, :, 0, 0], .05 / cell), gaussian_filter1d(X[0, -1, :, 1] - X[0, 0, :, 1], .05 / cell))]
            if max(q.max() for q in long) < 1.015: break
            D = np.dstack([D[..., 0] * long[0][:, None], D[..., 1] * long[1]])
    X = np.stack([X[..., 0], -X[..., 2], X[..., 1]], -1); X[..., 2] -= X[..., 2].min(); return X, D, sewn, fill


def cushion(g, w, h, t, mat, at=(0, 0, 0), tilt=0.0, turn=0.0, seed=0, chop=0.0, piped=None, on=None, seam=.0065, sink=.010, full=.88, sag=.22):
    """stands on its lower edge, face to -y; tilt: leaning back (radians). t: thickness in its middle; sag: how much of the filling has sunk to the lower half; chop: a dent in the upper edge, for each cushion somewhere else. on: things it stands on and leans against (a list, or a cloth.Solid of them): it goes down and back until it touches them, sinks in a little and settles"""
    X, D, sewn, fill = filled(round(w, 2), round(h, 2), round(t, 3), seed % 5, seam=seam, full=full)
    if seed % 2: X = X[:, :, ::-1] * np.array([-1, 1, 1], np.float32); D = D[:, ::-1] * [-1, 1]; sewn, fill = sewn[:, ::-1], fill[:, ::-1]
    q = 1 + sag * (1 - 2 * np.clip(X[0, ..., 2] / h, 0, 1)) * 1.1; X = X * np.stack([np.ones_like(q), q, np.ones_like(q)], -1); fill = fill * q; r = np.random.default_rng(seed * 11 + 5)
    if chop: X = X.copy(); X[..., 2] -= np.exp(-((X[..., 0] - r.uniform(-.24, .24) * w) / (w * r.uniform(.15, .27))) ** 2) * np.clip((X[..., 2] / h - .5) / .5, 0, 1) ** 1.6 * chop * h * .18
    c, s = math.cos(tilt), math.sin(tilt); X = np.stack([X[..., 0], X[..., 1] * c + X[..., 2] * s, -X[..., 1] * s + X[..., 2] * c], -1); c, s = math.cos(turn), math.sin(turn); X = np.stack([X[..., 0] * c - X[..., 1] * s, X[..., 0] * s + X[..., 1] * c, X[..., 2] - X[..., 2].min()], -1) + np.asarray(at, np.float32)
    if on is not None and (hasattr(on, "at") or len(on)): S = on if hasattr(on, "at") else C.Solid(on); X = C.lean(X, S, (-s, c), sink); X = C.settle(X, D, S, secs=.6, stuff=fill, weld=sewn, bend=.03, gap=-sink, mu=2.0, keep=X, hold=.018, tie=X, tied=.0002, drag=8, store=CLOTH)          # its own weight presses the lower side in until the seam too lies on the seat
    o = bag(g, X, D, sewn, mat)
    if piped: R = X[0]; R = np.vstack([R[0], R[1:, -1], R[-1, -2::-1], R[-2:0:-1, 0]]); g.tube(np.vstack([R, R[:1]]), .0032, piped, n=8)
    return o


def drape(g, over, w, l, at, mat, turn=0.0, seed=0, cell=.0135, thick=.004, fringe=.068, gather=1.0, secs=1.6):
    """a throw let fall from `at`, l long (along y before the turn) and w wide; gather: how many times its width is pushed together into loose folds (1 = spread flat); fringe: length of the twisted ends at both short sides"""
    S = over if hasattr(over, "at") else C.Solid(over); r = np.random.default_rng(seed); nf = round(fringe / cell) if fringe else 0; D = C.flat(w, l + 2 * nf * cell, cell); ny, nx = D.shape[:2]; p = r.uniform(0, 6.28, 9); u, v = D[..., 0], D[..., 1]
    if gather > 1:                                              # the cloth goes up and down across its folds, every fold another width; they wander a little along its length
        k = np.cumsum(r.uniform(.6, 1.5, 9)); k = k / k[-1] * w; q = u + w / 2 + .03 * np.sin(2.1 * v + p[0]) + .02 * np.sin(4.7 * v + p[1]); a = 1.5 * math.acos(1 / gather) * np.sin(np.interp(q, np.r_[-.2, 0, k, w + .2], np.r_[-1:11]) * math.pi + .5 * np.sin(1.7 * v + p[2])) * (.85 + .25 * np.sin(2.3 * v + p[3])); X, Z = np.cumsum(np.cos(a), 1) * w / (nx - 1), np.cumsum(np.sin(a), 1) * w / (nx - 1); X -= X.mean(1, keepdims=True); Z -= Z.mean(1, keepdims=True); Z -= Z.min()
    else: X, Z = u, .010 * np.sin(u * 11 + p[0]) * np.sin(v * 9 + p[1]) + .008 * np.sin(u * 5 + v * 4 + p[2])
    c, s = math.cos(turn), math.sin(turn); Q = C.settle(np.dstack([at[0] + X * c - v * s, at[1] + X * s + v * c, at[2] + Z])[None], D, S, secs=secs, bend=.004, bend2=.002, shear=.03, gap=thick / 2 + .0015, own=max(.0095, thick * 1.8), mu=1.6, drag=4.0, store=CLOTH); Q = C.touch(C.smooth(Q), S, thick / 2 + .0012)[0]
    o = g.sheet(Q[nf:ny - nf], D[nf:ny - nf], mat, smooth=85); m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = 1; m = o.modifiers.new("t", "SOLIDIFY"); m.thickness = thick; m.offset = 0
    if nf: strands(g, [q[nf::-1] if e else q[ny - nf - 1:] for e in (0, 1) for q in np.swapaxes(Q, 0, 1)], .0028, mat, seed)
    return o


def strands(g, paths, r, mat, seed=0, n=8):
    """the twisted ends of a throw in one mesh: cords of two yarns that start at the hem, a small knot before the end and a loose tuft after it"""
    z = np.random.default_rng(seed + 5); V, F, U = [], [], []; a = np.linspace(0, 2 * math.pi, n, endpoint=False); m = 30; f = np.linspace(0, 1, m); shape = np.interp(f, [0, .06, .12, .66, .73, .79, .84, .93, 1], [.9, 1.15, .95, .92, 1.55, 1.5, .85, 1.25, .75])
    for p in paths:
        p = np.asarray(p, float); k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; l = k[-1] * z.uniform(.86, 1.0); p = np.stack([np.interp(f * l, k, p[:, c]) for c in range(3)], 1)
        for _ in range(3): p[1:-1] = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]
        d = np.gradient(p, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]; p[0] -= d[0] * .003; u = np.cross(d, [.31, .2, .93]); u /= np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]; w = np.cross(d, u); p = p + (u * z.normal(0, .0022) + w * z.normal(0, .0012) + u * .0016 * np.sin(5 * f + z.uniform(0, 6))[:, None]) * f[:, None]; t = f * l / (r * 5.5) * 2 * math.pi + z.uniform(0, 6); R = (r * z.uniform(.88, 1.12) * shape)[:, None] * (1 + .24 * np.cos(2 * (a - t[:, None])) * (f < .83)[:, None]); b = len(V); V += (p[:, None] + R[..., None] * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None])).reshape(-1, 3).tolist()
        for i in range(m - 1):
            for j in range(n): F.append((b + i * n + j, b + i * n + (j + 1) % n, b + i * n + n + (j + 1) % n, b + i * n + n + j)); v = f[i] * l; U += [(j * r, v), (j * r + r, v), (j * r + r, v + l / m), (j * r, v + l / m)]
        F.append([b + (m - 1) * n + j for j in range(n)]); U += [(0, 0)] * n
    return g.add(V, F, mat, smooth=80, uv=U)


def creases(U, V, seed=0, n=110, high=.011, wide=.013, way=.35):
    """soft creases of a cover that is a little too large, as heights on its pattern: single long ridges with a shallow valley beside them, most of them along the bed, in bundles that run together, quiet places between; short puckers run in from the seam"""
    r = np.random.default_rng(seed + 900); Z = np.zeros_like(U); lo, hi = np.array([U.min(), V.min()]), np.array([U.max(), V.max()])
    for i in range(n):
        if i % 4 == 0: c = r.uniform(lo, hi); a0 = math.pi / 2 + r.normal(0, way) if r.random() < .7 else r.uniform(0, math.pi); bow = r.normal(0, .5)
        q = c + r.normal(0, .07, 2); a = a0 + r.normal(0, .22); l = r.uniform(.12, .42); h = high * r.uniform(.25, 1.0) * min(1.2, math.sqrt(l / .3)); x = (U - q[0]) * math.cos(a) + (V - q[1]) * math.sin(a); y = -(U - q[0]) * math.sin(a) + (V - q[1]) * math.cos(a) - bow * x * x; f = np.clip(1 - (x / l) ** 2, 0, 1) ** 1.3; w = wide * r.uniform(.7, 1.6) * (1.5 - .6 * f); Z += h * f * (np.exp(-(y / w) ** 2) - .45 * np.exp(-((y - 1.9 * w) / (1.5 * w)) ** 2))
    for t, d in ((V, U - lo[0]), (V, hi[0] - U), (U, V - lo[1]), (U, hi[1] - V)): k = np.cumsum(r.uniform(.009, .028, 400)) + t.min() - .02; a = np.interp(t + .10 * d * np.sin(7 * t + 6 * r.random()), k, r.uniform(-1, 1, 400) * r.choice([.2, .6, 1], 400)); Z += .0032 * a * np.exp(-d / np.interp(t, k[::9], r.uniform(.02, .06, len(k[::9])))) * np.minimum(d / .012, 1)
    return Z


def duvet(g, over, w, foot, fold, turned, top, mat, thick=.05, seed=0, cell=.025, fine=3):
    """a filled duvet on a bed whose mattress ends at height top. foot: y of its lower end before it falls, fold: y of the line where it is turned back, turned: how far. Its middle layer falls first, over bed and pillows and on itself; then filling and cover are laid round it"""
    from scipy.ndimage import gaussian_filter, maximum_filter, zoom
    r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 9); L = fold - foot; l = L + turned; D = C.flat(w, l, cell); ny, nx = D.shape[:2]; s = np.linspace(0, l, ny); rad = thick * .76; X = np.zeros((1, ny, nx, 3), np.float32); x = D[0, :, 0]
    for i, v in enumerate(s):
        a = min(max(v - L, 0) / rad, math.pi); y = min(v, L) + rad * math.sin(a) - max(v - L - rad * math.pi, 0); X[0, i] = np.c_[x, foot + y + (.012 * np.sin(2.6 * x + p[0]) + .007 * np.sin(7 * x + p[7]) + (.022 if p[8] > 3 else -.022) * x / w) * min(1, v / L), top + thick * .6 + rad * (1 - math.cos(a)) + .006 * np.sin(9 * x + p[1]) * math.sin(6 * v + p[2])]
    X = C.settle(X, D, over if hasattr(over, "at") else C.Solid(over), secs=2.2, bend=.003, bend2=.001, shear=.008, limp=np.repeat(np.exp(-((s - L - rad * 1.57) / .07) ** 4)[:, None], nx, 1), gap=thick * .5, own=thick * 1.15, mu=.35, drag=1.5, store=CLOTH); X = C.smooth(X, 3)[0]; D0 = D          # no fold of a thick thing is sharp
    Ny, Nx = (ny - 1) * fine + 1, (nx - 1) * fine + 1; M = np.stack([zoom(X[..., c], (Ny / ny, Nx / nx), order=3, mode="nearest") for c in range(3)], -1).astype(np.float32); D = np.stack(np.meshgrid(np.linspace(-w / 2, w / 2, Nx), np.linspace(-l / 2, l / 2, Ny)), -1); N = C.areas(M[None])[0]; N /= np.maximum(np.linalg.norm(N, axis=-1), 1e-9)[..., None]; U, V = D[..., 0], D[..., 1]
    e = np.minimum(np.minimum(np.arange(Nx), Nx - 1 - np.arange(Nx))[None], np.minimum(np.arange(Ny), Ny - 1 - np.arange(Ny))[:, None]); sewn = e < 1; a = np.clip(e * cell / fine / (thick * 1.3), 0, 1); h = thick * np.sqrt(1 - (1 - a) ** 2) ** .9 * (1 + .10 * np.sin(5.1 * U + p[3] + 1.2 * np.sin(3 * V)) * np.sin(4.3 * V + p[4]) + .05 * np.sin(13 * U + p[5]) * np.sin(11 * V + p[6])); near = np.clip(e * cell / fine / .035, 0, 1)
    space = [gaussian_filter(zoom(np.minimum(q, .2), (Ny / ny, Nx / nx), order=1, mode="nearest"), 1.5) - .0015 for q in C.room(X, D0, thick * 2)]          # where two folds lie on each other neither goes through the other
    K_ = lambda a, b: np.pad(((M[1 + a:Ny - 1 + a, 1 + b:Nx - 1 + b] - 2 * M[1:-1, 1:-1] + M[1 - a:Ny - 1 - a, 1 - b:Nx - 1 - b]) * N[1:-1, 1:-1]).sum(-1) / (a * a + b * b) * (fine / cell) ** 2, 1, mode="edge"); K = np.stack([K_(0, 1), K_(1, 0), K_(1, 1), K_(1, -1)]); half = lambda s: ((h / 2 + 1e-5) ** -4.0 + (np.maximum(gaussian_filter(maximum_filter((s * K).max(0), 5), 1.5), 0) / .7) ** 4) ** -.25; up, dn = half(1), half(-1)          # inside a sharp fold the filling is squeezed away, else the cover would run through itself
    close = space[0] < thick * .95; lies = np.clip((V + l / 2 - L - rad * math.pi) / .05, 0, 1) * close; M = M + N * gaussian_filter(lies * np.clip(2 * space[0] - up - thick * .53, 0, thick), 3)[..., None]; space[0] = gaussian_filter(np.where(lies > 0, up + .001, np.where(close, np.minimum(space[0], thick * .53), space[0])), 2)          # the part turned back comes down until its thin edge too lies on the layer below
    hi, lo = (C.raised(M, n, np.minimum(q + near * more * creases(U, V, k), f)) for n, q, k, f, more in ((N, up, seed, space[0], 1.0), (-N, dn, seed + 50, space[1], 1 + .8 * gaussian_filter(lies, 3)))); up, dn = np.minimum(up, hi), np.minimum(dn, lo); B = C.calm(np.stack([M + N * hi[..., None], M - N * lo[..., None]]), D, e <= 2); X = C.settle(B, D, secs=.12, g=0, stuff=up + dn, fill=.3, weld=sewn, ease=np.where(sewn, -.008, 0), squeeze=.05, bend=.03, shear=.05, tie=B, tied=.02, drag=30, store=CLOTH); return bag(g, C.calm(X, D, e <= 2, 12), D, sewn, mat, fine=0)


def pad(g, lo, hi, mat, r=.035, crown=.012, piping=None):
    """an upholstered cushion: soft edges, slightly full; one that is full to sit on has a sewn cord along its edges (piping: its cloth, or False)"""
    (x0, y0, z0), (x1, y1, z1) = lo, hi; w, d, h = x1 - x0, y1 - y0, z1 - z0; q_ = lambda L: np.unique(np.r_[-1, -1 + 2 * r / L * (1 - np.cos(np.linspace(0, math.pi / 2, 7))), np.linspace(-1 + 2 * r / L, 1 - 2 * r / L, 18), 1 - 2 * r / L * (1 - np.cos(np.linspace(0, math.pi / 2, 7))), 1].round(6)); a, a_ = q_(w), q_(d); n = len(a); n = min(n, len(a_)); a, a_ = a if len(a) == n else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a), a_ if len(a_) == n else np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a_)), a_); U, V = np.meshgrid(a, a_); c = np.clip((1 - U ** 2) * (1 - V ** 2), 0, 1) ** .6; X = (x0 + x1) / 2 + U * w / 2; Y = (y0 + y1) / 2 + V * d / 2; k = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Y - y0, y1 - Y)); f = np.sqrt(np.clip(1 - (1 - np.clip(k / r, 0, 1)) ** 2, 0, 1)); top = z1 - r + r * f + crown * c; bot = z0 + r - r * f; P = np.vstack([np.dstack([X, Y, top]).reshape(-1, 3), np.dstack([X, Y, bot]).reshape(-1, 3)]); m = n * n; F = [(i * n + j, i * n + j + 1, i * n + n + j + 1, i * n + n + j) for i in range(n - 1) for j in range(n - 1)]; F += [tuple(m + q for q in f_[::-1]) for f_ in F]; rim = [j for j in range(n)] + [i * n + n - 1 for i in range(1, n)] + [(n - 1) * n + j for j in range(n - 2, -1, -1)] + [i * n for i in range(n - 2, 0, -1)]; F += [(b, b + m, c_ + m, c_)[::-1] for b, c_ in zip(rim, rim[1:] + rim[:1])]; o = g.add(P, F, mat, smooth=80)
    if piping or piping is None and crown > .012: c = outline(w - .58 * r, d - .58 * r, r * .72, 6) + ((x0 + x1) / 2, (y0 + y1) / 2); c = np.vstack([c, c[:1]]); [g.tube(np.c_[c, np.full(len(c), z)], .0026, piping or mat, n=8) for z in (z0 + .30 * r, z1 - .30 * r)]
    return o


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
    """real books: boards in cloth that stand 3 mm over the pages, a round spine between two grooves, a small title pressed into cover and spine; no two of one size. Lying: a stack, the big one below. Standing: spines in a row to the front, the last one leans"""
    import mathutils
    r = np.random.default_rng(seed); z = x = 0.0; size = [(r.uniform(.17, .22) * big, r.uniform(.23, .30) * big, r.uniform(.015, .034)) if lying else (r.uniform(.125, .175), r.uniform(.19, .265), r.uniform(.013, .036)) for _ in range(n)]; size = sorted(size, key=lambda q: -q[0] * q[1]) if lying else size; tone = [t for _ in range(n // len(tones) + 1) for t in r.permutation(list(tones))]; b = .0027
    for k, (w, d, t) in enumerate(size):
        c = str(tone[k]); cloth_ = dict(kind="cloth", tex="rough_linen", dye=c, sheen=.12, scale=.55, relief=.9, shine=.3); foil = dict(kind="lacquer", colour="#4a4238" if sum(stuff.rgb(c)[:3]) > .75 else "#e6dcc6", gloss=.35); q = Group(g.name, g.col); X = w / 2; bow = min(.007, .26 * t); a = np.linspace(-1, 1, 13); s_ = lambda o: [(-X - (bow - o) * math.sqrt(max(1 - v * v * .96, 0)) + o * .3, t / 2 - v * (t / 2 - o)) for v in a]
        out = [(X, t), (-X + .012, t), (-X + .0085, t - .0016), (-X + .005, t - .0003)] + s_(0) + [(-X + .005, .0003), (-X + .0085, .0016), (-X + .012, 0), (X, 0)]; inn = [(X, b), (-X + .004, b)] + s_(b)[::-1] + [(-X + .004, t - b), (X, t - b)]; sec = out + inn; q.loft([[(px, y, pz) for px, pz in sec] for y in (-d / 2, d / 2)], cloth_, smooth=50, round_=.0006)
        q.block((-X + .001, -d / 2 + .0035, b), (X - .0038, d / 2 - .0035, t - b), dict(kind="pages"), 0); word = str(r.choice(TITLES)); V, F = _word(word); wide = np.ptp(V[:, 0]); hs = min(.34 * t, .0095, .62 * d / wide)
        v = V * hs; y = t / 2 + v[:, 1]; q.add(np.c_[-X - bow * np.sqrt(np.maximum(1 - ((y - t / 2) / (t / 2)) ** 2 * .96, 0)) - .0003, d * .06 - v[:, 0], y], F, foil, smooth=0)          # on the spine it runs from head to foot
        if lying: h = min(.011 * big + r.uniform(0, .006), .62 * w / wide); v = V * h; q.add(np.c_[v[:, 0] + .004, v[:, 1] + d * r.uniform(.12, .30), np.full(len(v), t + .0002)], F, foil, smooth=0)
        if lying: M = mathutils.Matrix.Translation((at[0] + r.uniform(-.006, .006), at[1] + r.uniform(-.005, .005), at[2] + z)) @ mathutils.Matrix.Rotation(turn + r.uniform(-.13, .13), 4, "Z"); z += t + .0004
        else:                                                  # on its foot, the spine forward
            lean = .13 if k == n - 1 and n > 4 else 0.0; M = mathutils.Matrix.Translation(at) @ mathutils.Matrix.Rotation(turn, 4, "Z") @ mathutils.Matrix.Translation((x, X - .085 + r.uniform(0, .006), 0)) @ mathutils.Matrix.Rotation(-lean, 4, "Y") @ mathutils.Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, d / 2), (0, 0, 0, 1))); x += t + .0008 + (d * math.sin(lean) if lean else 0)
        for o in q.obs: o.matrix_world = M
        g.obs += q.obs
    return z if lying else x


TITLES = ("Slow Light", "Houses by the Water", "Clay", "Linen & Wool", "North", "The Long Table", "Salt", "Garden Rooms", "On Wood", "Plain Things", "Islands", "A Year Outside", "Stone", "Winter Bread", "Small Harbours")          # ours: no real book, no rights


def _word(t, had={}):
    """a word as flat outlines, one unit high, its middle at the origin -> corners, faces"""
    if t not in had:
        c = bpy.data.curves.new("word", "FONT"); c.body = t.upper(); c.size = 1.4; c.space_character = 1.18; c.resolution_u = 3; c.align_x = "CENTER"; c.align_y = "CENTER"; o = bpy.data.objects.new("word", c); me = bpy.data.meshes.new_from_object(o); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); had[t] = v[:, :2] - (v[:, :2].min(0) + v[:, :2].max(0)) / 2, [tuple(p.vertices) for p in me.polygons]
        bpy.data.objects.remove(o); bpy.data.curves.remove(c); bpy.data.meshes.remove(me)
    return had[t]


def picture(g, w, h, s, art="shapes", seed=0, frame="wood", mat_=.07, depth=.028):
    """a framed print on the wall: frame, passe-partout, paper, glass. Back at y = 0"""
    if art.startswith("met:"): return painting(g, w, h, s, art, seed, frame)
    f = .018; fr = s[frame]
    for a, b in (((-w / 2, -depth, 0), (-w / 2 + f, 0, h)), ((w / 2 - f, -depth, 0), (w / 2, 0, h)), ((-w / 2 + f, -depth, 0), (w / 2 - f, 0, f)), ((-w / 2 + f, -depth, h - f), (w / 2 - f, 0, h))): g.block(a, b, fr, .0015)
    m = max(w, h) * mat_; W, H = w - 2 * f, h - 2 * f; g.block((-W / 2, -.012, f), (W / 2, -.010, h - f), dict(kind="lacquer", colour="#f7f5ef", gloss=.08), 0); p = _art(art, W - 2 * m, H - 2 * m, seed, s.get("art", ["#c9b79c", "#8a9489", "#3b3d3c", "#d9cfbf"])); a, b = (W - 2 * m) / 2, (H - 2 * m) / 2; c = h / 2
    g.add([(-a, -.0126, c - b), (a, -.0126, c - b), (a, -.0126, c + b), (-a, -.0126, c + b)], [(0, 1, 2, 3)], dict(kind="print", file=p), smooth=0, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); g.add([(-W / 2, -.02, f), (W / 2, -.02, f), (W / 2, -.02, h - f), (-W / 2, -.02, h - f)], [(0, 1, 2, 3)], dict(kind="glass", still=True, mirror=.035), smooth=0)


def painting(g, w, h, s, art, seed=0, frame="metal"):
    """an oil painting: a wide frame with a hollow and a raised rim, mitred corners, no glass, no passe-partout"""
    f = min(.072, .11 * min(w, h)); m = s.get("gilt", s[frame]); P = [(0, .0), (0, .030), (.10, .036), (.24, .036), (.34, .029), (.62, .017), (.80, .020), (.90, .024), (1.0, .018), (1.0, .004)]; V, F = [], []
    for t, d in P: x, z0, z1 = w / 2 - t * f, t * f, h - t * f; V += [(-x, -d, z0), (x, -d, z0), (x, -d, z1), (-x, -d, z1)]
    for k in range(len(P) - 1): F += [(4 * k + i, 4 * k + (i + 1) % 4, 4 * k + 4 + (i + 1) % 4, 4 * k + 4 + i) for i in range(4)]
    g.add(V, F, m, smooth=28); a, z0, z1 = w / 2 - f, f, h - f; p = _art(art, 2 * a, z1 - z0, seed, ["#ffffff"]); g.add([(-a, -.010, z0), (a, -.010, z0), (a, -.010, z1), (-a, -.010, z1)], [(0, 1, 2, 3)], dict(kind="print", file=p, gloss=.42), smooth=0, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])


def _art(kind, w, h, seed, tones):
    """prints of our own: quiet shapes, brush lines, a horizon, a study of leaves. Drawn here, so nobody else holds rights. The seed changes the composition, the number and form of its parts and the order of the colours, not only their places: two prints of one kind in a building are two prints"""
    from PIL import Image, ImageDraw, ImageFilter
    path = f"{A.STORE}/art/{kind.replace(':', '_')}{'' if ':' in kind else '_v5'}_{0 if ':' in kind else seed}_{round(w * 100)}x{round(h * 100)}_{abs(sum(ord(c) * (i + 1) for i, c in enumerate(''.join(tones)))) % 99991}.png"
    if os.path.exists(path): return path
    r = np.random.default_rng([seed, sum(map(ord, kind))]); W = 900; H = int(W * h / w); k = 2; im = Image.new("RGB", (W * k, H * k), "#f3efe6"); d = ImageDraw.Draw(im); w_, h_ = W * k, H * k; m_ = min(w_, h_); ink = tones[-1]; T_ = [str(t) for t in r.permutation(tones[:-1] if len(tones) > 3 else tones)]; T_ += T_; how = seed // 2 if kind in ("shapes", "horizon") else seed
    def blob(cx, cy, rx, ry, p=3): a, b = r.uniform(0, 6.28, 2); return [(cx + rx * math.copysign(abs(math.cos(t)) ** (2 / p), math.cos(t)) * (1 + .05 * math.sin(3 * t + a)), cy + ry * math.copysign(abs(math.sin(t)) ** (2 / p), math.sin(t)) * (1 + .05 * math.cos(2 * t + b))) for t in np.linspace(0, 6.283, 240)]
    def pen(P, e, fill):          # drawn with a round pen: a wide line of short pieces gets cracks in its curves
        P = np.asarray(P, float); E = np.broadcast_to(np.asarray(e, float), (len(P),)); L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; q = np.linspace(0, L[-1], max(2, int(L[-1] / max(E.min() * .5, 1.2)))); [d.ellipse((a - c, b - c, a + c, b + c), fill=fill) for a, b, c in zip(*(np.interp(q, L, k_) for k_ in (P[:, 0], P[:, 1], E)))]
    def leaf(c, a, L, wide, fill, vein=None):          # one leaf: foot, direction, length, half width / length
        u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]); t = np.linspace(0, 1, 40); b = wide * L * np.sin(math.pi * t ** .8) ** .9; P = np.array(c) + np.outer(t * L, u) + np.outer(.10 * L * np.sin(math.pi * t), n); d.polygon([tuple(q) for q in np.vstack([P + b[:, None] * n, (P - b[:, None] * n)[::-1]])], fill=fill); vein and pen(P[2:-3], m_ * .0012, vein)
    if kind == "shapes":
        if how % 5 == 0:                                        # a pile
            n = int(r.integers(3, 6)); y = np.linspace(.20, .80, n); [d.polygon(blob(w_ * (.5 + r.uniform(-.13, .13)), h_ * y[i], m_ * r.uniform(.13, .27), h_ * .36 / n * r.uniform(.8, 1.3), r.uniform(1.8, 3.4)), fill=T_[i]) for i in range(n)]
        elif how % 5 == 1: a = r.choice([-1, 1]); d.polygon(blob(w_ * (.5 + .12 * a), h_ * .64, m_ * .30, h_ * .22, 2.4), fill=T_[0]); d.polygon(blob(w_ * (.5 - .14 * a), h_ * .52, m_ * .20, h_ * .26, 2.8), fill=T_[1]); q = m_ * r.uniform(.08, .12); x, y = w_ * (.5 + .17 * a), h_ * .24; d.ellipse((x - q, y - q, x + q, y + q), fill=T_[2])          # two large ones and a sun
        elif how % 5 == 2:                                      # rows of small ones, each cut another way
            nx, ny = (3, 4) if h_ > w_ else (4, 3); [d.polygon(blob(w_ * (.17 + .66 * (i + .5) / nx), h_ * (.14 + .72 * (j + .5) / ny), w_ * .27 / nx * r.uniform(.8, 1.1), h_ * .29 / ny * r.uniform(.8, 1.1), r.choice([1.9, 2.4, 4.0])), fill=T_[int(r.integers(4))]) for i in range(nx) for j in range(ny) if r.random() < .88]
        elif how % 5 == 3:                                      # one large form with a line through it
            d.polygon(blob(w_ * .5, h_ * .50, m_ * .32, h_ * .30, 2.2), fill=T_[0]); d.polygon(blob(w_ * r.uniform(.36, .64), h_ * .66, m_ * .17, h_ * .10, 2.6), fill=T_[1]); t = np.linspace(0, 1, 90); pen(np.c_[w_ * (.16 + .68 * t), h_ * (.5 + .16 * np.sin(5.2 * t + r.uniform(0, 6)))], m_ * .004, ink)
        else:                                                   # half circles that turn
            q = m_ * .20; [d.pieslice((x - q, y - q, x + q, y + q), a, a + 180, fill=T_[i]) for i, (x, y, a) in enumerate((w_ * .5 + e * q * .5, h_ * .5 + (i - 1.5) * q, float(r.choice([0, 90, 180, 270]))) for i, e in enumerate(r.choice([-1, 1], 4)))]
    elif kind == "line":
        t = np.linspace(0, 1, 400); a = r.uniform(0, 6.28, 6)
        if seed % 3 == 0: [pen(np.c_[w_ * (.5 + .30 * np.sin(2.2 * math.pi * t + a[i]) * np.cos(math.pi * t * r.uniform(.6, 1.6) + a[i + 1])), h_ * (.12 + .76 * t) + h_ * .05 * np.sin(7 * t + a[i + 2])], m_ * (.003 if i else .025), ink if i else T_[0]) for i in range(3)]
        elif seed % 3 == 1: n = int(r.integers(2, 5)); q = 2 * math.pi * t; [pen(np.c_[w_ * .5 + m_ * .33 * (1 - .22 * i) * np.sin(q * n + a[0] + .25 * i), h_ * .5 + h_ * .34 * (1 - .10 * i) * np.sin(q * (n - 1) + .3 * i)], m_ * (.012 if i == 0 else .003), T_[0] if i == 0 else ink) for i in range(2)]          # one endless loop
        else: x = w_ * r.uniform(.42, .58); [pen([(x + m_ * (.05 + .046 * i) * math.cos(v) * (1 + .10 * math.sin(2 * v + a[0])), h_ * .56 + h_ * (.06 + .055 * i) * math.sin(v)) for v in np.linspace(math.pi * .9 + a[1] * .1, math.pi * 2.1 + a[2] * .1, 120)], m_ * (.0035 if i % 3 else .013), T_[i % 3] if i % 3 == 0 else ink) for i in range(7)]          # rings of a tree, open below
    elif kind == "horizon":
        a = np.linspace(0, 1, h_)[:, None]; N_ = int(r.integers(3, 6)); n = np.cumsum(r.normal(0, 1, (N_, w_)), axis=1); n -= np.linspace(0, 1, w_) * n[:, -1:]; base = [np.array(stuff_rgb(t)) for t in T_]; c = np.zeros((h_, w_, 3)); c[:] = base[3] * .22 + np.array([240, 235, 225]) * .78; x, y, q = w_ * r.uniform(.25, .75), h_ * r.uniform(.20, .34), m_ * r.uniform(.05, .10); first = r.uniform(.34, .58)
        if how % 2 == 0: X, Y = np.meshgrid(np.arange(w_) - x, np.arange(h_) - y); e = np.clip((q - np.hypot(X, Y)) / 3, 0, 1)[..., None]; c = c * (1 - e * .75) + base[int(r.integers(2))] * e * .75
        for i in range(N_): e = first + (.92 - first) * i / N_ + r.uniform(.03, .13) * n[i] / max(np.abs(n[i]).max(), 1); m = np.clip((a - e[None]) * h_ / (8 if how % 3 else 60), 0, 1)[..., None]; c = c * (1 - m * .8) + base[i % 4] * (1 - .10 * i) * m * .8
        im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    elif kind == "leaf":                                       # a pressed twig: leaves in pairs, on one side in turn, or three large ones
        bow, n, wide = r.uniform(-.13, .13), int(r.integers(5, 11)), r.uniform(.10, .26); t = np.linspace(0, 1, 60); S_ = np.c_[w_ * (.5 + bow * np.sin(math.pi * t) + .25 * bow * t), h_ * (.92 - .76 * t)]; at = lambda q: np.array([np.interp(q, t, S_[:, 0]), np.interp(q, t, S_[:, 1])])
        if seed % 3 == 2: [leaf(at(q), -math.pi / 2 + e, min(h_, 1.1 * w_) * L, r.uniform(.17, .24), T_[i], ink) for i, (q, e, L) in enumerate(((.12, -.75 * r.uniform(.7, 1.3), .30 + .2 * r.random()), (.22, .70 * r.uniform(.6, 1.3), .30 + .22 * r.random()), (.38, r.uniform(-.3, .3), .34 + .2 * r.random())))]
        else: [leaf(at(.14 + .80 * i / n), -math.pi / 2 + e * r.uniform(.75, 1.15), m_ * .36 * math.sin(math.pi * (.16 + .78 * (1 - i / n))), wide, T_[(i + (e > 0)) % 2]) for i in range(n) for e in ((-1, 1) if seed % 3 == 0 else ((-1) ** i,))]; leaf(at(.93), -math.pi / 2 + bow, m_ * .13, wide, T_[0])
        pen(S_[: 60 if seed % 3 != 2 else 26], m_ * .0032, ink)
    elif kind == "branch":                                     # ink: one bough that comes in from the side, small round leaves or berries
        e = r.choice([-1, 1]); t = np.linspace(0, 1, 90); X = w_ * (.5 + e * (.40 - .72 * t)); Y = h_ * (.80 - .52 * t ** 1.4 + .035 * np.sin(6 * t + r.uniform(0, 6))); pen(np.c_[X, Y], np.linspace(m_ * .008, m_ * .0018, 90), ink)
        for i in range(int(r.integers(7, 12))):
            q = r.uniform(.12, .97); j = int(q * 89); a = -math.pi / 2 - e * .7 + r.uniform(-.9, .9); L = m_ * r.uniform(.14, .32) * (1.1 - .5 * q); P = np.c_[X[j] + L * t * math.cos(a), Y[j] + L * t * math.sin(a) + .18 * L * t ** 2]; pen(P[::4], m_ * .0016, ink); [leaf(P[int(z * 89)], a + s * r.uniform(.5, 1.0), m_ * r.uniform(.075, .115), .30, T_[int(r.integers(3))]) if seed % 2 else d.ellipse([*(P[int(z * 89)] - m_ * .017), *(P[int(z * 89)] + m_ * .017)], fill=T_[int(r.integers(2))]) for z, s in ((.45, -1), (.62, 1), (.80, -1), (.99, 1))]
    elif kind == "arches":                                     # bows within bows; one door, two side by side, or one upside down over the other
        def bow(x, y, q, n, up=1):
            for i in range(n):
                a = q * (1 - i / n); c = T_[i % 4] if i % 2 == 0 else "#f3efe6"; d.pieslice((x - a, y - a, x + a, y + a), *((180, 360) if up > 0 else (0, 180)), fill=c); d.rectangle((x - a, min(y, y + up * q * .9), x + a, max(y, y + up * q * .9)), fill=c)
        n = int(r.integers(3, 5)) * 2 - 1
        if seed % 3 == 0: bow(w_ * .5, h_ * .50, m_ * .33, n)
        elif seed % 3 == 1: bow(w_ * .33, h_ * .58, m_ * .19, n); bow(w_ * .69, h_ * r.uniform(.36, .46), m_ * .15, n - 2)
        else: bow(w_ * .5, h_ * .34, m_ * .21, n); bow(w_ * .5, h_ * .74, m_ * .21, n - 2, -1)
    elif kind == "stones":                                     # flat stones in balance, or a few on a beach
        if seed % 2 == 0:
            y = h_ * .86; n = int(r.integers(4, 7)); X = m_ * np.sort(r.uniform(.07, .27, n))[::-1]
            for i, a in enumerate(X): b = a * r.uniform(.30, .52); d.polygon(blob(w_ * .5 + a * r.uniform(-.25, .25), y - b, a, b, 2.3), fill=T_[i % 4] if i else ink); y -= 1.95 * b
        else: [d.polygon(blob(w_ * x, h_ * y, m_ * a, m_ * a * r.uniform(.6, .9), 2.3), fill=T_[i % 4]) for i, (x, y, a) in enumerate(((.34, .68, .17), (.63, .74, .11), (.55, .50, .13), (.72, .55, .06), (.40, .42, .07), (.60, .30, .05)))]
    elif kind == "stripes":                                    # woven bands, each of another width, with rough edges
        y = h_ * .10
        while y < h_ * .88:
            b = h_ * r.uniform(.015, .13); c = T_[int(r.integers(4))] if r.random() < .75 else ink; e = np.cumsum(r.normal(0, 1.2, (2, 60)), axis=1); x = np.linspace(w_ * .12, w_ * .88, 60); b = min(b, h_ * .90 - y); d.polygon([*zip(x, y + e[0]), *zip(x[::-1], y + b + e[1])], fill=c); y += b + h_ * r.uniform(.008, .05)
    elif kind == "brush":                                      # one or two strokes of ink, dry at their ends; an open ring; three short ones side by side
        a = np.asarray(im).astype(float); t = np.linspace(0, 1, 900); S_ = []; q = r.uniform(-1, 1, 6)
        if seed % 3 == 0: S_ = [(w_ * (.5 + (.26 - .10 * i) * np.sin(math.pi * (t * (1.3 + .4 * i) + .5 * q[0])) + .05 * q[1]), h_ * (.24 + .30 * i + (.42 - .20 * i) * t + .06 * np.sin(4 * t + q[2])), w_ * (.085 - .035 * i)) for i in range(2)]
        elif seed % 3 == 1: v = q[0] * 3 + t * 5.7; S_ = [(w_ * .5 + m_ * (.29 + .02 * np.sin(2 * v)) * np.cos(v), h_ * .5 + m_ * .29 * np.sin(v), m_ * .055)]
        else: S_ = [(w_ * (.30 + .20 * i) + w_ * .03 * np.sin(3 * t + q[i]), h_ * (.5 + (t - .5) * r.uniform(.30, .62)) + h_ * .05 * q[i + 3], w_ * r.uniform(.03, .055)) for i in range(3)]
        for x, y, wide in S_:
            wide = wide * (.55 + .45 * np.sin(math.pi * t ** .8)); G_ = np.gradient(np.c_[x, y], axis=0); G_ /= np.maximum(np.linalg.norm(G_, axis=1), 1e-9)[:, None]; hair = np.convolve(r.uniform(0, 1, 260), np.ones(3) / 3, "same")
            for j in range(260): o = (j / 259 - .5) * 2; on = (hair[j] * 1.5 > np.clip((t - .35) * 1.5, 0, 1)); px, py = x - G_[:, 1] * wide * o + G_[:, 0] * hair[j] * w_ * .02, y + G_[:, 0] * wide * o; f = on & (px > 2) & (px < w_ - 3) & (py > 2) & (py < h_ - 3); X_, Y_ = px[f].astype(int), py[f].astype(int); [a.__setitem__((Y_ + e, X_ + c), a[Y_ + e, X_ + c] * .25 + np.array(stuff_rgb(ink)) * .75) for e in (0, 1, 2) for c in (0, 1, 2)]
        im = Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)); d = ImageDraw.Draw(im); x = w_ * (.78 if seed % 2 else .18); d.rectangle((x, h_ * .86, x + w_ * .04, h_ * .86 + w_ * .04), fill="#a5442f")
    elif kind == "block":                                      # large quiet fields that touch each other
        x, y = w_ * r.uniform(.30, .68), h_ * r.uniform(.32, .66); q = m_ * r.uniform(.14, .24); d.rectangle((0, 0, w_, h_), fill=T_[0]); d.rectangle((x, 0, w_, y), fill=T_[1])
        if seed % 3 == 0: d.rectangle((0, y, x * .72, h_), fill=T_[2]); d.ellipse((x - q, y - q, x + q, y + q), fill=T_[3])
        elif seed % 3 == 1: d.rectangle((0, y, w_, h_), fill=T_[2]); d.pieslice((x - q * 1.3, y - q * 1.3, x + q * 1.3, y + q * 1.3), 180, 360, fill=ink)
        else: d.rectangle((0, h_ * .78, x, h_), fill=ink); d.rectangle((x - q, y - q * .4, x + q * .5, y + q * 1.5), fill=T_[3]); d.line((0, y, w_, y), fill=ink, width=int(m_ * .006))
        im = im.filter(ImageFilter.GaussianBlur(1.5))
    elif kind == "botany":                                     # a plate of an old book of plants: stem, leaves and flowers with fine hatching, sepia on aged paper
        d.rectangle((0, 0, w_, h_), fill="#ece1c6"); sep = "#4b3a25"; fine = m_ * .0011; t = np.linspace(0, 1, 50); d.rectangle((w_ * .045, h_ * .045, w_ * .955, h_ * .955), outline=sep, width=max(2, int(fine * 1.6))); G_ = ("#7c8a5d", "#8f9a6c", "#6f7d56"); F_ = (("#b0604a", "#c98a72"), ("#8a6f96", "#a995b0"), ("#c09a45", "#d6ba74"), ("#7189a0", "#a3b4c2"))[int(r.integers(4))]; n = int(r.integers(3, 6)); nl = int(r.integers(2, 5)); wide = r.uniform(.12, .30); foot = np.array([w_ * .5, h_ * .84])
        for s_ in range(n):
            a = -math.pi / 2 + (s_ - (n - 1) / 2) * r.uniform(.20, .34) * (1.6 if w_ > h_ else 1); L = h_ * r.uniform(.48, .64); P = foot + np.c_[np.cos(a) * L * t, np.sin(a) * L * t] + np.outer(np.sin(math.pi * t) * L * .06 * (-1) ** s_, [1, 0]); pen(P, m_ * .0024, "#5d6a42")
            for i in range(nl):
                for e in (-1, 1):
                    q = P[int((.18 + .55 * i / nl) * 49)]; b = a + e * r.uniform(.6, 1.0); l = m_ * r.uniform(.10, .15) * (1.15 - .12 * i); leaf(q, b, l, wide, G_[(i + s_) % 3], sep); u, v = np.array([math.cos(b), math.sin(b)]), np.array([-math.sin(b), math.cos(b)]); [pen([q + u * l * z, q + u * l * (z + .13) + v * k_ * l * wide * .75 * math.sin(math.pi * z ** .8)], fine * .8, sep) for z in np.linspace(.15, .8, 7) for k_ in (-1, 1)]
            c = P[-1]; q = m_ * r.uniform(.045, .065); m = int(r.integers(5, 9)); [leaf(c, a + 2 * math.pi * i / m, q * 1.35, .30, F_[i % 2], sep) for i in range(m)]; d.ellipse([*(c - q * .30), *(c + q * .30)], fill="#c8a24e", outline=sep)
        pen(np.c_[w_ * (.38 + .24 * t), np.full(50, h_ * .905)], fine, sep); pen(np.c_[w_ * (.43 + .14 * t), np.full(50, h_ * .920)], fine * .8, sep)
    elif kind == "plan":                                       # a sheet of a drawing office: a wheel, a shaft or a truss with its axes and dimension lines
        dark = seed % 2 == 1; d.rectangle((0, 0, w_, h_), fill="#2b3238" if dark else "#e4ddcf"); c = "#cfd3d2" if dark else "#2c2a28"; thin, fat = m_ * .0011, m_ * .0028; ring_ = lambda x, y, q, e: d.ellipse((x - q, y - q, x + q, y + q), outline=c, width=max(2, int(2 * e))); seg = lambda *P, e=thin: pen(P, e, c); x, y = w_ * .5, h_ * r.uniform(.38, .46); q = m_ * r.uniform(.24, .32)
        if seed % 3 != 2:
            n = int(r.integers(5, 13)); [ring_(x, y, q * k_, fat if i % 2 == 0 else thin) for i, k_ in enumerate((1, .90, .34, .26, .12))]
            for i in range(n): a = 2 * math.pi * i / n; u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]]); o = np.array([x, y]); [seg(o + u * q * .34 + v * e * q * .05, o + u * q * .90 + v * e * q * .03, e=fat * .7) for e in (-1, 1)]
            if seed % 3 == 0: n = 48; [seg((x + q * 1.0 * math.cos(a), y + q * math.sin(a)), (x + q * 1.07 * math.cos(a + .02), y + q * 1.07 * math.sin(a + .02)), (x + q * 1.07 * math.cos(a + .055), y + q * 1.07 * math.sin(a + .055)), (x + q * math.cos(a + .075), y + q * math.sin(a + .075)), e=fat * .7) for a in np.arange(n) * 2 * math.pi / n]
            [seg((x + q * 1.25 * (e * s), y + q * 1.25 * (1 - e) * s), (x + q * 1.25 * (e * (s + .04)), y + q * 1.25 * (1 - e) * (s + .04))) for e in (0, 1) for s in np.arange(-1, 1, .07)]
        else:
            n = int(r.integers(5, 9)); X = np.linspace(w_ * .14, w_ * .86, n + 1); hi = lambda z: y - q * .9 * math.sin(math.pi * (z - X[0]) / (X[-1] - X[0])); [seg((a, hi(a)), (b, hi(b)), e=fat) for a, b in zip(X, X[1:])]; seg((X[0], y), (X[-1], y), e=fat); [seg((a, y), (a, hi(a)), e=fat * .6) for a in X[1:-1]]; [seg((a, y), (b, hi(b)), e=thin * 1.4) for a, b in zip(X, X[1:])]
        yy = h_ * .76; seg((x - q, yy), (x + q, yy)); [seg((x + e * q, yy - m_ * .02), (x + e * q, yy + m_ * .02)) for e in (-1, 1)]; d.rectangle((w_ * .60, h_ * .86, w_ * .94, h_ * .945), outline=c, width=2); [seg((w_ * .60, h_ * z), (w_ * .94, h_ * z)) for z in (.885, .915)]; d.rectangle((w_ * .04, h_ * .03, w_ * .96, h_ * .97), outline=c, width=2)
    elif kind.startswith("met:"):                              # a painting of the open museum collection, cut to the frame round its middle
        Image.MAX_IMAGE_PIXELS = None; q = Image.open(A.met(kind[4:])).convert("RGB"); a, b = q.size; q = q.crop((round(a * .03), round(b * .03), round(a * .97), round(b * .97))); a, b = q.size; c = min(a / w, b / h); W = 1400; H = round(W * h / w); im = q.crop((round((a - c * w) / 2), round((b - c * h) / 2), round((a + c * w) / 2), round((b + c * h) / 2)))
    elif ":" in kind:                                          # photo:<sky of the library>:<degrees>:<bw | colour | oil>: a real view, as a photograph or painted
        import cv2
        _, id, yaw, how = kind.split(":"); q = cv2.imread(A.haven(id, "4k"), cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32); hh, ww = q.shape[:2]; f = .5 * W / math.tan(math.radians(29)); X_, Y_ = np.meshgrid(np.arange(W) - W / 2 + .5, np.arange(H) - H * .46); lon = np.arctan2(X_, f) + math.radians(float(yaw)); lat = np.arctan2(-Y_, np.hypot(X_, f)); q = cv2.remap(q, ((lon / (2 * math.pi) + .5) % 1 * ww).astype(np.float32), ((.5 - lat / math.pi) * hh).astype(np.float32), cv2.INTER_CUBIC); q = np.maximum(q, 0); l = q @ np.array([.0722, .7152, .2126], np.float32); q = q * (.30 / max(float(np.median(l)), 1e-4)); q = np.clip(q * (1 + q / 9) / (1 + q), 0, 1) ** (1 / 2.2) * 255; q = q.astype(np.uint8)
        if how == "oil": q = cv2.stylization(cv2.edgePreservingFilter(q, flags=1, sigma_s=30, sigma_r=.45), sigma_s=22, sigma_r=.35); q = np.clip((q.astype(float) - 20) * np.array([.72, .90, .98]) + np.array([14, 18, 22]), 0, 255).astype(np.uint8)
        if how == "bw": q = cv2.createCLAHE(1.6, (6, 6)).apply(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)); q = cv2.cvtColor(q, cv2.COLOR_GRAY2BGR)
        im = Image.fromarray(q[..., ::-1])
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
    col = dict(leaf=("#56644a", "#8a9877"), olive=("#4f6142", "#8b9a77"), grass=("#b9a27a", "#e2d4b8"), branch=("#8a7a5c", "#b7a88a"))[kind]; leaves(g, L_, stuff.make(dict(kind="leaf", foot=col[0], tip=col[1], dry=.1, patch=.25)), seed)


def bowl(g, at, r=.14, h=.07, mat=None, t=.006): p = [(r * math.sqrt(1 - (1 - q) ** 2) * .97 + .012, h * q) for q in np.linspace(.0, 1, 16)]; g.lathe([(.03, 0)] + p + [(max(a - t, .001), b + t * (1 - b / h)) for a, b in p[::-1]], mat, at=at)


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
def bulb(g, at, watt=9, kelvin=2900, r=.03, on=True, up=False):
    """a frosted bulb and its real light: 9 W LED = 800 lm. It hangs from its socket; up: it stands on it (a table lamp)"""
    P = [(.012, -.055), (.014, -.045), (r, -.012), (r, .006), (r * .7, r * .8), (0.0005, r * 1.05)]; g.lathe(P if up else [(a, -b) for a, b in P[::-1]], dict(kind="glow", kelvin=kelvin, strength=1.2), at=at, tag="bulb").visible_shadow = False
    l = bpy.data.lights.new(g.name + " light", "POINT"); l.energy = watt * LUX; l.shadow_soft_size = r; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = at; o["lamp"] = watt; g.obs.append(o)


def shade(obs, low, watt, area, kelvin=2900):
    """the fabric shade of a library lamp glows with the light inside it: everything above `low` metres"""
    for m in {m for o in obs if o.type == "MESH" for m in o.data.materials if m and m.node_tree and "glow" not in m}:
        t = m.node_tree; out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); b = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is None: continue
        N = lambda k: t.nodes.new(k); a = N("ShaderNodeAttribute"); a.attribute_name = "up"; r = N("ShaderNodeMapRange"); r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = low, low + .004; k = N("ShaderNodeBlackbody"); k.inputs[0].default_value = kelvin + 500; x = N("ShaderNodeMix"); x.data_type = "RGBA"; e = N("ShaderNodeEmission"); q = N("ShaderNodeAddShader")
        t.links.new(a.outputs["Fac"], r.inputs["Value"]); t.links.new(r.outputs[0], x.inputs[0]); x.inputs[6].default_value = (0, 0, 0, 1); t.links.new(k.outputs[0], x.inputs[7]); t.links.new(x.outputs[2], e.inputs[0]); m["glow"] = e.inputs[1].default_value = opal(watt * 1.6, area)["strength"]; t.links.new(out.inputs[0].links[0].from_socket, q.inputs[0]); t.links.new(e.outputs[0], q.inputs[1]); t.links.new(q.outputs[0], out.inputs[0])


def opal(watt, area, kelvin=2900):
    """the glass of a lamp as bright as its light makes it (all light of the lamp through its surface), dimmed to a fifth: nobody runs a bare globe at full power before a camera, and only then its rim stays darker than its middle"""
    return dict(kind="glow", kelvin=kelvin, strength=round(.22 * watt * LUX / (math.pi * area), 4), soft=.8)


LUX = .0047      # W of an LED (89 lm each) in the scale of the sky, where direct sun is 4.7 = 90,000 lux. So lamps and daylight stand in their real proportion


def pendant(g, drop, s, shade="dome", size=.42, on=True, mat="shade", kelvin=2900, most=None):
    """hangs from the ceiling at z = 0 (the thing is put at ceiling height): canopy, cord, cap, shade, bulb. most: how far down its underside may come (a lamp one walks under); first the cord gets shorter, then the shade smaller"""
    k = dict(globe=1.0, paper=.80, drum=.42, basket=.62).get(shade, 0); low = dict(dome=.24, cone=.225, bell=.21, cylinder=.24, disc=.075, globe=.03, paper=.02).get(shade, .01)
    if most: size = min(size, (most - .10 - low) / k) if k else size; drop = max(.08, min(drop, most - low - k * size))
    z = -drop; r = size / 2; m = s["metal"]; cord = dict(kind="cloth", tex="rough_linen", dye="#2a2927"); g.lathe([(.05, -.022), (.052, -.02), (.052, -.002), (.05, 0)], m); shade in ("ring", "bar") or g.tube([(0, 0, -.02), (0, 0, z)], .0028, cord, n=8)          # a ring and a bar hang on their thin wires
    cap = lambda a, b=.05: g.lathe([(.0165, z - b), (.0185, z - b + .003), (.0185, z - .001), (a, z - .001), (a, z + .004), (a * .62, z + .012), (.010, z + .040), (.0045, z + .046)], m, n=40)          # the holder of the bulb: it closes the hole of the shade and takes the cord
    prof = dict(dome=[(.028, 0), (.06, -.012), (r * .62, -.075), (r * .90, -.16), (r, -.235)], cone=[(.03, 0), (.045, -.02), (r * .98, -.21), (r, -.225)], bell=[(.03, 0), (.075, -.02), (.085, -.10), (r * .6, -.17), (r, -.21)], cylinder=[(.02, 0), (r, -.004), (r, -.24)], disc=[(.03, 0), (r * .5, -.03), (r, -.07), (r, -.075)]).get(shade)
    if prof:
        if shade in ("dome", "bell"): prof = smooth_profile(prof, 8)
        g.lathe([(a, b + z) for a, b in prof] + [(max(prof[-1][0] - .0025, .001), prof[-1][1] + z)], s[mat], n=96, smooth=60, caps=False); g.lathe([(max(a - .0025, .001), b + z) for a, b in prof[::-1]], s.get("shade_in", dict(kind="lacquer", colour="#ece7dc", gloss=.55)), n=96, smooth=60, caps=False);          # enamelled light inside, or a lamp that is on looks like a black hole
        bulb(g, (0, 0, z - (.10 if shade != "disc" else .05)), 9, kelvin, on=on); cap(prof[0][0] + .006)
    elif shade == "globe": cap(.036, .03); g.lathe([(max(r * math.sin(a), .001), z - r * math.cos(.14) + r * math.cos(a)) for a in np.linspace(math.pi, .14, 60)], opal(9, 4 * math.pi * r * r, kelvin), n=96)
    elif shade == "paper":                                     # paper over rings of wire, a cross of wire at its top that hangs on the holder of the bulb
        q = r * .8; A = np.linspace(.24, math.pi - .24, 1500); L = np.r_[0, np.cumsum(np.hypot(np.diff(r * np.sin(A)), np.diff(q * np.cos(A))))]; N = max(8, round(L[-1] / .026)); rib = L[-1] / N; T_ = np.interp(np.linspace(0, L[-1], 5 * N + 1), L, A); c = z - .006 - q * math.cos(.24)
        P = [(r * math.sin(a) - .0035 * abs(math.sin(math.pi * i / 5)) ** .8, c + q * math.cos(a)) for i, a in enumerate(T_)][::-1]; w = s["paper"]; o = g.lathe(P, dict(kind="paper", colour=w.get("colour", "#fbf6ea"), glow=w.get("glow", .6), rib=rib * 1.0), n=120, smooth=12, caps=False); o.visible_shadow = False
        [g.lathe([(P[j][0] - .0022, P[j][1] - .0022), (P[j][0] + .0012, P[j][1] - .0022), (P[j][0] + .0012, P[j][1] + .0022), (P[j][0] - .0022, P[j][1] + .0022), (P[j][0] - .0022, P[j][1] - .0022)], w, n=96, caps=False) for j in (0, -1)]; ro, zo = P[-1]; [g.tube([(.014 * math.cos(a), .014 * math.sin(a), z - .012), (ro * math.cos(a), ro * math.sin(a), zo)], .0016, m, n=8) for a in (.4, .4 + math.pi / 2, .4 + math.pi, .4 + 1.5 * math.pi)]; cap(.0215); bulb(g, (0, 0, z - .11), 8, kelvin, r=.04, on=on)
    elif shade in ("drum", "basket"):                          # drum: a fabric cylinder with a disc below; basket: woven cane, light falls through it
        h = size * (.42 if shade == "drum" else .62); P = [(r, z - h), (r, z)] if shade == "drum" else smooth_profile([(r * a, z - h * b) for a, b in ((.62, 1), (.80, .90), (.96, .66), (1, .45), (.90, .20), (.62, .04), (.30, 0))], 5); w = s.get("lampshade", s["paper"]) if shade == "drum" else s.get("cane", dict(kind="cane", colour="#b98f5c")); q_ = g.lathe(P, w, n=96, smooth=30, caps=False); q_.visible_shadow = shade != "drum"; [g.lathe([(a - .003, b - .003), (a + .002, b - .003), (a + .002, b + .003), (a - .003, b + .003)], m if shade == "drum" else w, n=96) for a, b in (P[0], P[-1])]; bulb(g, (0, 0, z - .115), 9, kelvin, r=.04, on=on); cap(.0215); ro = P[-1][0]; [g.tube([(.012 * math.cos(a), .012 * math.sin(a), z - .002), (ro * math.cos(a), ro * math.sin(a), z)], .002, m, n=8) for a in (0, 2.09, 4.19)]
        if shade == "drum": o = g.lathe([(.0005, z - h + .012), (r - .006, z - h + .012)], w); o.visible_shadow = False
    elif shade in ("ring", "bar"):                             # thin light lines of a modern room
        glow_ = dict(kind="glow", kelvin=kelvin, strength=2.6)
        if shade == "ring": [g.lathe([(r - .012, z + a), (r + .012, z + a), (r + .012, z + b), (r - .012, z + b), (r - .012, z + a)], q_, n=128) for a, b, q_ in ((0, .030, m), (-.004, 0, glow_))]; [g.tube([(0, 0, -.02), (r * math.cos(a), r * math.sin(a), z + .03)], .0012, m, n=6) for a in (.5, 2.6, 4.7)]
        else: g.block((-r, -.018, z), (r, .018, z + .045), m, .002); g.block((-r + .01, -.013, z - .002), (r - .01, .013, z), glow_, 0); [g.tube([(0, 0, -.02), (x, 0, z + .045)], .0012, m, n=6) for x in (-r * .7, r * .7)]
        for x, y in ([(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, 6.283, 6, endpoint=False)] if shade == "ring" else [(q, 0) for q in np.linspace(-r * .8, r * .8, 5)]): l = bpy.data.lights.new(g.name + " light", "SPOT"); l.energy = (22 / 6 if shade == "ring" else 18 / 5) * LUX * 2; l.shadow_soft_size = .02; l.spot_size = 2.6; l.spot_blend = 1; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = (x, y, z - .006); o["lamp"] = 4; g.obs.append(o)


def loose(o, z, size=.05):
    """takes the drops off a chandelier: every small part whose middle lies below z. Their glass cannot be seen, only the pins stay and hang in the air"""
    import bmesh
    b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); at = {}; W_ = {}
    for v in b.verts: k = tuple(round(c, 5) for c in v.co); at.setdefault(k, []).append(v)
    done, gone = set(), []
    for v in b.verts:
        if v.index in done: continue
        part, S = [], [v]; done.add(v.index)
        while S:
            q = S.pop(); part.append(q)
            for w in [e.other_vert(q) for e in q.link_edges] + at[tuple(round(c, 5) for c in q.co)]:
                if w.index not in done: done.add(w.index); S.append(w)
        P = np.array([q.co for q in part])
        if np.ptp(P, axis=0).max() < size and P[:, 2].mean() < z: gone += part
    bmesh.ops.delete(b, geom=gone, context="VERTS"); b.to_mesh(o.data); b.free()


def hung(g, p, room, s, on=True, kelvin=2700):
    """a library lamp hung from the ceiling (z = 0): its rod or chain is made shorter or longer, never its shade. p: id, drop (ceiling to the underside), stem (where the rod starts, from below), wide (its own width, to which the bulbs belong), bare (drops below this height are taken off), bulbs [[x, y, z from below]], watt, own turn and dyes"""
    keep = model(g, p["id"], w=p.get("w"), dyes=p.get("dye"), turn=math.radians(p.get("turn", 0)), most=p.get("most", .12), flip=p.get("flip", p["id"].startswith("bk:")))
    for o in keep: o.data = o.data.copy(); o.data["twin"] = ""          # its rod is cut below: a shape of its own
    H = g.size[2]; drop = min(p.get("drop", H), room - 2.10 if p.get("free", True) else 9); a = p.get("stem", H * .5); top = H - p.get("cup", .05); d = drop - H; f = (top + d - a) / (top - a)
    import mathutils
    for o in keep:
        m = np.array(o.matrix_world); v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); q = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]; z = q[:, 2]; z[:] = np.where(z > top, z + d, np.where(z > a, a + (z - a) * f, z)) - drop; o.data.vertices.foreach_set("co", q.ravel().astype(np.float32)); o.matrix_world = mathutils.Matrix.Identity(4); o.data.update()
    k = g.size[0] / p["wide"] if p.get("wide") else 1.0          # the bulbs are measured on the lamp as it comes; over a table it may be smaller
    if p.get("bare"): [loose(o, p["bare"] * k - drop, .05 * k) for o in keep]
    for x, y, z in p.get("bulbs", [[0, 0, .10]]): bulb(g, (x * k, y * k, z * k - drop), p.get("watt", 8), kelvin, r=p.get("bulb", .024), on=on)


def downlight(g, s, on=True, watt=6, kelvin=2900):
    """a flush spot in the ceiling: thin ring, dark cone, lens"""
    g.lathe([(.034, -.0005), (.043, -.003), (.044, -.001), (.044, 0)], s.get("spot", WHITE)); g.lathe([(.034, -.001), (.026, .0)], dict(kind="lacquer", colour="#d8d6d0", gloss=.6)); g.lathe([(.0005, -.0012), (.026, -.0012)], dict(kind="glow", kelvin=kelvin, strength=4.0))
    l = bpy.data.lights.new(g.name + " light", "SPOT"); l.energy = watt * LUX * 3; l.spot_size = math.radians(75); l.spot_blend = .7; l.shadow_soft_size = .03; l.use_temperature = True; l.temperature = kelvin; o = bpy.data.objects.new(l.name, l); g.col.objects.link(o); o.location = (0, 0, -.006); o["lamp"] = watt; g.obs.append(o)


# ------------------------------------------------------------------ more stuff
def _rug_look(n, k):
    """the colour of a rug at this spot, read from its pattern (in the frame of the rug)"""
    t = n.t.nodes.new("ShaderNodeTexCoord"); t.object = bpy.data.objects[k["of"]]; x, y, _ = n.split(t.outputs["Object"]); (x, y) = (y, n.mul(x, -1.0)) if k.get("turn") else (x, y); a, b = sorted(k["size"], reverse=True); return n.tone(n.image(k["file"], n.xy(n.add(n.div(x, a), .5), n.add(n.div(y, b), .5))), k.get("sat", 1.0), k.get("val", 1.0))


def weave(n, k):
    """flat woven wool or jute: thick weft threads over thin warp"""
    p = n.split(n.node("ShaderNodeTexCoord", 3)); w = .0045; q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"]); c = _rug_look(n, k) if k.get("file") else q; i, j = n.floor(n.div(p[0], w)), n.div(p[1], w * .6); r = n.rand(i, n.floor(j))[0]; a = n.math("ABSOLUTE", n.math("SINE", n.mul(n.div(p[0], w), math.pi))); b = n.math("ABSOLUTE", n.math("SINE", n.mul(n.add(j, n.mul(i, .5)), math.pi)))
    n.end(Base_Color=n.tone(c, 1.0, n.add(.80, n.mul(n.add(r, n.mul(a, b)), .17))), Roughness=.95, Specular_IOR_Level=.12, Sheen_Weight=.25, Normal=n.bump(n.mul(a, b), .8, .0016))


def yarn(n, k):
    r = n.node("ShaderNodeObjectInfo", "Random"); c = n.tone(n.node("ShaderNodeRGB"), 1, 1); s = c.node; q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"]); n.put(s, "Color", _rug_look(n, k) if k.get("file") else q); n.put(s, "Value", n.add(.88, n.mul(r, .24))); n.end(Base_Color=c, Roughness=.95, Specular_IOR_Level=.15, Sheen_Weight=.4, Sheen_Roughness=.5)


def pages(n, k): u, v = n.uv(); f = n.noise(n.xy(n.mul(u, 3), n.mul(v, 1400)), 1.0, 2.0); n.end(Base_Color=n.mix(n.step(f, .3, .7), "#cfc4ad", "#f4eee0"), Roughness=.85, Normal=n.bump(f, .5, .0004))


def paper(n, k):
    """rice paper over thin wire (rib = distance of the wires along the map): light comes through it, less towards the rim; the wires are fine darker lines, the fibres small clouds"""
    u, v = n.uv(); p = n.node("ShaderNodeTexCoord", 3); f = n.noise(p, 70.0, 5.0, .65); q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"]); b = k.get("rib", .026); e = n.mul(n.math("ABSOLUTE", n.sub(n.frac(n.add(n.div(v, b), .5)), .5)), b); wire = n.step(e, .0004, .0020); c = n.tone(q, 1.0, n.mul(n.add(.90, n.mul(f, .14)), n.add(.80, n.mul(wire, .20))))
    d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", c); n.put(d, "Roughness", .75); n.put(d, "Specular IOR Level", .3); n.put(d, "Normal", n.bump(f, .25, .0008)); a = n.node("ShaderNodeLayerWeight", "Facing", Blend=.5); t = n.node("ShaderNodeBsdfTranslucent", Color=n.tone(c, n.add(1.0, n.mul(a, .25)), n.mul(n.step(a, .05, 1.0, 1.0, .42), n.add(.62, n.mul(wire, .38))))); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, k.get("glow", .6)); n.put(m, 1, d.outputs[0]); n.put(m, 2, t); n.close(m.outputs[0])


def fruit(n, k): p = n.node("ShaderNodeTexCoord", 3); n.end(Base_Color=n.mix(n.noise(p, 7.0, 3.0), k["colour"], k.get("blush", "#a8542e")), Roughness=.38, Specular_IOR_Level=.45, Normal=n.bump(n.noise(p, 160.0, 2.0), .3, .0006))


def wax(n, k): n.end(Base_Color=k.get("colour", "#f1ead9"), Roughness=.45, Subsurface_Weight=.5, Subsurface_Scale=.005, Subsurface_Radius=(1.0, .75, .5))          # red must not run much further than green, or a thin bar of soap turns green


def print_(n, k): u = n.node("ShaderNodeUVMap", at=dict(uv_map="m")); n.end(Base_Color=n.image(k["file"], u), Roughness=1 - k.get("gloss", .2), Specular_IOR_Level=.2 + .3 * (k.get("gloss", .2) > .3))


def cane(n, k):
    """woven cane: strips over and under, small holes between them"""
    u, v = n.uv(); w = k.get("wide", .011); x, y = n.div(u, w), n.div(v, w); a, b = n.math("ABSOLUTE", n.sub(n.frac(x), .5)), n.math("ABSOLUTE", n.sub(n.frac(y), .5)); over = n.math("GREATER_THAN", n.frac(n.div(n.add(n.floor(x), n.floor(y)), 2.0)), .25); hole = n.mul(n.math("GREATER_THAN", a, .36), n.math("GREATER_THAN", b, .36)); r = n.rand(n.floor(x), n.floor(y))[0]; h = n.add(n.mul(over, n.math("COSINE", n.mul(a, 3.0))), n.mul(n.sub(1.0, over), n.math("COSINE", n.mul(b, 3.0)))); q = n.node("ShaderNodeRGB"); q.default_value = stuff.rgb(k["colour"])
    d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", n.tone(q, 1.0, n.add(.78, n.mul(r, .34)))); n.put(d, "Roughness", .55); n.put(d, "Normal", n.bump(h, .8, .002)); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, hole); n.put(m, 1, d.outputs[0]); n.put(m, 2, n.node("ShaderNodeBsdfTransparent", Color=(1, 1, 1, 1))); n.close(m.outputs[0])


def veil(n, k):
    """curtain cloth: part of the light goes through; a sheer lets one see through"""
    u, v = n.uv(); m = A.haven(k.get("tex", "rough_linen")); su, sv = m["size"]; q = n.xy(n.div(u, su), n.div(v, sv)); g = n.t.nodes.new("ShaderNodeRGBToBW"); n.t.links.new(n.image(m["color"], q), g.inputs[0]); w = n.add(.80, n.mul(g.outputs[0], .45)); c = n.tone(n.node("ShaderNodeRGB"), 1, 1); s = c.node; r = n.node("ShaderNodeRGB"); r.default_value = stuff.rgb(k["colour"]); n.put(s, "Color", r); n.put(s, "Value", w); nm = n.node("ShaderNodeNormalMap", at=dict(uv_map="m"), Strength=k.get("relief", .7), Color=n.image(m["normal"], q, True)); nm = n.bump(n.noise(n.xy(n.mul(u, 5.0), n.mul(v, 1.6)), 1.0, 3.0, .55), .5, .010, nm)
    d = n.node("ShaderNodeBsdfPrincipled", None); n.put(d, "Base Color", c); n.put(d, "Roughness", .9); n.put(d, "Specular IOR Level", .2); n.put(d, "Sheen Weight", .2); n.put(d, "Normal", nm); t = n.node("ShaderNodeBsdfTranslucent", Color=c, Normal=nm); a = n.node("ShaderNodeMixShader", None); n.put(a, 0, k.get("glow", .4)); n.put(a, 1, d.outputs[0]); n.put(a, 2, t)
    if k.get("open"): p = n.node("ShaderNodeBsdfTransparent", Color=(1, 1, 1, 1)); b = n.node("ShaderNodeMixShader", None); n.put(b, 0, k["open"]); n.put(b, 1, a.outputs[0]); n.put(b, 2, p); n.close(b.outputs[0])
    else: n.close(a.outputs[0])


def tinted(n, k): n.end(Base_Color=k["colour"], Roughness=.04, Transmission_Weight=.75, IOR=1.45)


def screen(n, k): u = n.node("ShaderNodeUVMap", at=dict(uv_map="m")); n.end(Base_Color="#050505", Roughness=.08, Emission_Color=n.image(k["file"], u), Emission_Strength=.035)


stuff.KINDS.update(paper=paper, cane=cane, weave=weave, fruit=fruit, screen=screen, tinted=tinted, yarn=yarn, pages=pages, wax=wax, print=print_, veil=veil)
