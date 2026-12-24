"""Clay pictures, .blend and .glb with Blender as a Python module (CPU only)."""
from __future__ import annotations
import math, os
import numpy as np


def _bpy():
    import bpy
    return bpy


def scene(world, shift=None):
    """a fresh Blender scene with every part as its own object, collections: building > storey"""
    bpy = _bpy()
    from .world import mesh
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mat = bpy.data.materials.new("clay")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.62, 0.60, 0.57, 1)
    b.inputs["Roughness"].default_value = 0.9
    cols = {}
    if shift is None:
        x0, y0, _, x1, y1, _ = world.bounds()
        shift = (0, 0, 0)
    for p in world.parts:
        k = (p.group, p.storey)
        if p.group not in cols:
            c = bpy.data.collections.new(p.group); sc.collection.children.link(c); cols[p.group] = c
        if k not in cols:
            c = bpy.data.collections.new(f"{p.group} {p.storey}"); cols[p.group].children.link(c); cols[k] = c
        V, F = mesh(p.solid)
        me = bpy.data.meshes.new(p.full)
        me.from_pydata((V - np.asarray(shift)).tolist(), [], F.tolist())
        me.materials.append(mat)
        me.validate(); me.update()
        ob = bpy.data.objects.new(f"{p.group} {p.storey} {p.name}", me)
        ob["group"], ob["storey"], ob["kind"], ob["inferred"] = p.group, p.storey, p.kind, p.inferred
        cols[k].objects.link(ob)
    return sc


def save(world, blend, glb):
    bpy = _bpy()
    scene(world)
    # join coplanar triangles so that the .blend shows clean faces
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            import bmesh
            bm = bmesh.new(); bm.from_mesh(ob.data)
            bmesh.ops.dissolve_limit(bm, angle_limit=0.002, verts=bm.verts, edges=bm.edges)
            bm.to_mesh(ob.data); bm.free()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(blend), compress=True)
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(glb), export_format="GLB", export_extras=True)


def lights(sc, sun=(-0.55, -0.65, 0.75), strength=2.2, sky=0.85, fill=None):
    """soft sun and sky. fill: (direction towards the light, strength) of a second, wide light, e.g. from the camera into a cut"""
    bpy = _bpy()
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.96, 1.0, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = sky
    l = bpy.data.lights.new("sun", "SUN"); l.energy = strength; l.angle = math.radians(6)
    o = bpy.data.objects.new("sun", l); sc.collection.objects.link(o)
    import mathutils
    o.rotation_euler = mathutils.Vector(sun).to_track_quat("Z", "Y").to_euler()
    if fill:
        for part, wide in ((0.7, 50), (0.45, 8)):                 # the narrow one reaches the back wall of deep, low rooms
            l = bpy.data.lights.new("fill", "SUN"); l.energy = fill[1] * part; l.angle = math.radians(wide)
            o = bpy.data.objects.new("fill", l); sc.collection.objects.link(o)
            o.rotation_euler = mathutils.Vector(fill[0]).to_track_quat("Z", "Y").to_euler()


def camera(sc, eye, target, fov=45, ortho=None, up=None):
    bpy = _bpy()
    import mathutils
    c = bpy.data.cameras.new("cam"); o = bpy.data.objects.new("cam", c); sc.collection.objects.link(o)
    e, t = mathutils.Vector(eye), mathutils.Vector(target)
    d = (t - e).normalized()
    if up is None:
        up = (0, 1, 0) if abs(d.z) > 0.999 else (0, 0, 1)
    z = -d; x = mathutils.Vector(up).cross(z).normalized(); y = z.cross(x)
    m = mathutils.Matrix((x, y, z)).transposed().to_4x4(); m.translation = e
    o.matrix_world = m
    c.clip_start, c.clip_end = 0.05, 2000
    if ortho:
        c.type = "ORTHO"; c.ortho_scale = ortho
    else:
        c.angle = math.radians(fov)
    sc.camera = o
    return o


def shoot(sc, out, size=(2000, 1300), samples=48, lines=True, shade=0.5):
    """render; lines=True draws thin edges where depth or face direction jumps, so that shapes stay readable.
    Soft light has no fine detail: it is rendered at `shade` of the size and spread to the full size face by face"""
    if not lines:
        shade = 1.0
    bpy = _bpy()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 3
    sc.render.resolution_x, sc.render.resolution_y = [int(round(v * shade)) for v in size]; sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.view_settings.exposure = -0.25
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = os.path.abspath(out)
    sc.render.use_persistent_data = True
    bpy.ops.render.render(write_still=True)
    if lines:
        _lines(sc, out, size)
    return out


def _lines(sc, out, size):
    """edge lines from a ray-traced depth/normal picture of the same camera (embree), blended over the render"""
    import cv2
    from PIL import Image
    from .rays import Rays
    bpy = _bpy()
    V, F, I, n, kinds = [], [], [], 0, []
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
            o.data.calc_loop_triangles()
            f = np.empty(len(o.data.loop_triangles) * 3, int); o.data.loop_triangles.foreach_get("vertices", f)
            V.append(v); F.append(f.reshape(-1, 3) + n); n += len(v); I.append(np.full(len(f) // 3, len(I))); kinds.append(o.get("kind", ""))
    me = Rays(np.vstack(V), np.vstack(F))
    cam = sc.camera; c = cam.data; W, H = size
    R = np.array(cam.matrix_world)[:3, :3]; e = np.array(cam.matrix_world)[:3, 3]
    k = 2                                                      # rays per pixel side: thin rails stay whole lines
    xs = (np.arange(W * k) + .5) / (W * k) - .5; ys = .5 - (np.arange(H * k) + .5) / (H * k)
    asp = H / W
    sx, sy = (1, asp) if W >= H else (W / H, 1)
    t = c.ortho_scale if c.type == "ORTHO" else 2 * math.tan(c.angle / 2)
    I = np.concatenate(I); h_, w_ = H * k, W * k
    soft = np.array([q == "plant" for q in kinds] + [False]); flat = np.array([q in ("ground", "paving", "water") for q in kinds] + [False])
    land = np.array([q == "ground" for q in kinds] + [False]); paint = np.array([q == "paint" for q in kinds] + [False])
    fill = np.array([{"glass": 1, "frame": 2, "door": 2}.get(q, 0) for q in kinds] + [0])
    kindof = (soft, flat, land, fill, paint); E = np.zeros((h_, w_), np.float32); small = []
    for a in range(0, h_, 400):                               # in strips, each with a few rows of its neighbours, so that a big picture needs little memory
        r0, r1 = max(a - 4, 0), min(a + 404, h_); q = np.arange(r0 * w_, r1 * w_)
        x = xs[q % w_][:, None] * R[:, 0] * sx * t + ys[q // w_][:, None] * R[:, 1] * sy * t
        o, d = (e + x, np.repeat(-R[:, 2][None], len(q), 0)) if c.type == "ORTHO" else (np.repeat(e[None], len(q), 0), x - R[:, 2])
        tri, z = me.hit(o, d); z = np.minimum(z, 1e4); s = (r1 - r0, w_)
        K = np.where(tri >= 0, I[np.maximum(tri, 0)], -1).reshape(s); N = np.where(tri[:, None] >= 0, me.normals[np.maximum(tri, 0)], 0).reshape(*s, 3)
        thin = ((tri >= 0) & me.sliver[np.maximum(tri, 0)]).reshape(s); D, P = z.reshape(s), (o + d * z[:, None]).reshape(*s, 3)
        n = min(a + 400, h_) - a; E[a:a + n] = _jumps(K, D, P, N, thin, *kindof)[a - r0:a - r0 + n]
        small.append([v[a - r0:a - r0 + n][-a % k::k, ::k].astype(np.float32) for v in (D, P, N)])
    D, P, N = (np.concatenate([v[i] for v in small]) for i in range(3))
    n, lab, st, _ = cv2.connectedComponentsWithStats((E > 0).astype(np.uint8), connectivity=8)         # specks: a line that the picture can only show in bits is left out
    bit = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) < 10 * k; bit[0] = False; E[bit[lab]] = 0
    crowd = cv2.blur((E > 0).astype(np.float32), (13 * k, 13 * k)); E *= np.clip(1.55 - 2.2 * crowd, 0.3, 1.0)      # many lines on a small spot (a far door or ornament) would read as dirt
    E = cv2.GaussianBlur(E, (0, 0), 0.45 * k)
    im = np.asarray(Image.open(out).convert("RGB")).astype(np.float32)
    if im.shape[:2] != (H, W):
        im = _spread(im, D, P, N)
    m = np.minimum(cv2.resize(E, (W, H), interpolation=cv2.INTER_AREA) * 1.15, 0.75)[..., None]
    Image.fromarray(np.clip(im * (1 - m) + np.array([45, 42, 40]) * m, 0, 255).astype(np.uint8)).save(out)


def _jumps(K, D, P, N, thin, soft, flat, land, fill, paint):
    """which pixels lie on an edge: the neighbour does not lie on the same plane. K part, D depth, P point, N face direction"""
    E = np.zeros(D.shape, np.float32)
    # where two parts touch, a ray may pass between them or meet a hidden face edge-on: both neighbours share a plane and the pixel is not in front of it
    q = lambda a, b: np.s_[a, b]; mid, lo, hi, al = slice(1, -1), slice(0, -2), slice(2, None), slice(None)
    for m, l, r in ((q(mid, al), q(lo, al), q(hi, al)), (q(al, mid), q(al, lo), q(al, hi))):
        near = 0.02 + 0.001 * np.minimum(D[l], 200); dot = lambda u, v: np.einsum("ijk,ijk->ij", u, v)
        same = (np.abs(dot(P[r] - P[l], N[l])) < near) & (dot(N[l], N[r]) > 0.999) & (D[l] < 9e3)
        crack = same & (dot(P[m] - P[l], N[l]) < 0.004) & ((dot(P[m] - P[l], N[l]) < -near) | (dot(N[m], N[l]) < 0.985))
        back = -dot(P[m] - P[l], N[l]); crack &= ~((back > 0.015) & (back < 0.08) & ((K[m] == K[l]) | (K[m] == K[r])))          # a joint one ray wide in the wall itself is a real one
        for A in (K, D, P, N):
            B = A[m]; B[crack] = A[l][crack]
    for s1, s2 in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))), ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
        off = np.abs(np.einsum("ijk,ijk->ij", P[s2] - P[s1], N[s1]))
        turn = np.einsum("ijk,ijk->ij", N[s1], N[s2]); far = np.minimum(D[s1], 200)
        bend = np.linalg.norm(P[s2] - P[s1], axis=2) * np.sqrt(np.maximum(2 - 2 * turn, 0))                      # what the curve of a round surface alone makes between two pixels
        j = (off > 0.012 + 0.0012 * far) | (turn < 0.985) | ((turn > np.where(K[s1] == K[s2], 0.9995, 0.98)) & (off > 0.010 + 0.0003 * far)) | ((turn > 0.98) & (off - bend > 0.010 + 0.0003 * far))    # near parallel faces: 1 to 3 cm apart is a line
        j |= (turn > 1 - 1e-7) & (off > 0.018)                 # exactly parallel faces: a step of 2 cm stays a line however far away (else a joint or a flat band breaks up into dashes)
        j |= fill[K[s1]] != fill[K[s2]]                       # glass, frames and doors against the wall
        j &= ~((D[s1] > 9e3) & (D[s2] > 9e3)) & ~thin[s1] & ~thin[s2]
        j &= ~((K[s1] == K[s2]) & soft[K[s1]])                # no facet lines on plants
        j &= ~((K[s1] == K[s2]) & land[K[s1]] & (turn > 0.85) & (off < 0.05 + 0.02 * far))      # nor on a bank of earth: only real edges
        joint = (K[s1] != K[s2]) & (flat[K[s1]] & flat[K[s2]] | paint[K[s1]] ^ paint[K[s2]]) & (N[s1][..., 2] > 0.5)      # joints between drawn ground surfaces and painted lines, seen from above
        earth = (land[K[s1]] != land[K[s2]]) & (K[s1] >= 0) & (K[s2] >= 0) & ~thin[s1] & ~thin[s2]                       # where earth meets concrete in one plane: walls, raft and slabs stay readable in a cut
        E[s1] = np.maximum(E[s1], np.maximum(j * 0.75, (joint | earth) * 0.5))
    return E


def _spread(im, D, P, N):
    """a small shaded picture brought to full size: every pixel mixes the small pixels around it that lie on its own face"""
    H, W = D.shape; h, w = im.shape[:2]
    y = (np.arange(H) + .5) * h / H - .5; x = (np.arange(W) + .5) * w / W - .5
    out = np.zeros((H, W, 3), np.float32); tot = np.zeros((H, W), np.float32)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    for dy in (-1, 0, 1, 2):
        for dx in (-1, 0, 1, 2):
            i, j = np.clip(y0 + dy, 0, h - 1), np.clip(x0 + dx, 0, w - 1)
            a = np.exp(-((y - i) ** 2)[:, None] * 1.2 - ((x - j) ** 2)[None] * 1.2).astype(np.float32)
            I = np.clip(((i + .5) * H / h).astype(int), 0, H - 1)[:, None]; J = np.clip(((j + .5) * W / w).astype(int), 0, W - 1)[None]
            sky = D > 9e3; off = np.abs(np.einsum("ijk,ijk->ij", P[I, J] - P, N)); turn = np.einsum("ijk,ijk->ij", N[I, J], N)
            same = np.where(sky, sky[I, J], (off < 0.01 + 0.001 * np.minimum(D, 200)) & (turn > 0.97))
            a = a * np.where(same, 1.0, 1e-4).astype(np.float32); tot += a; out += im[i][:, j] * a[..., None]
    return out / tot[..., None]
