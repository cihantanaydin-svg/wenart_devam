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


def lights(sc, sun=(-0.55, -0.65, 0.75), strength=2.2, sky=0.85):
    bpy = _bpy()
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.96, 1.0, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = sky
    l = bpy.data.lights.new("sun", "SUN"); l.energy = strength; l.angle = math.radians(6)
    o = bpy.data.objects.new("sun", l); sc.collection.objects.link(o)
    import mathutils
    o.rotation_euler = mathutils.Vector(sun).to_track_quat("Z", "Y").to_euler()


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


def shoot(sc, out, size=(2000, 1300), samples=48, lines=True):
    """render; lines=True draws thin edges where depth or face direction jumps, so that shapes stay readable"""
    bpy = _bpy()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 4; sc.cycles.diffuse_bounces = 3
    sc.render.resolution_x, sc.render.resolution_y = size; sc.render.resolution_percentage = 100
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
    import trimesh
    from PIL import Image
    bpy = _bpy()
    V, F, n = [], [], 0
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.hide_render:
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
            o.data.calc_loop_triangles()
            f = np.empty(len(o.data.loop_triangles) * 3, int); o.data.loop_triangles.foreach_get("vertices", f)
            V.append(v); F.append(f.reshape(-1, 3) + n); n += len(v)
    me = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)
    cam = sc.camera; c = cam.data; W, H = size
    R = np.array(cam.matrix_world)[:3, :3]; e = np.array(cam.matrix_world)[:3, 3]
    k = 1
    xs = (np.arange(W * k) + .5) / (W * k) - .5; ys = .5 - (np.arange(H * k) + .5) / (H * k)
    X, Y = np.meshgrid(xs, ys)
    asp = H / W
    sx, sy = (1, asp) if W >= H else (W / H, 1)
    if c.type == "ORTHO":
        o = e + (X.ravel()[:, None] * R[:, 0] * sx + Y.ravel()[:, None] * R[:, 1] * sy) * c.ortho_scale
        d = np.repeat(-R[:, 2][None], len(o), 0)
    else:
        t = 2 * math.tan(c.angle / 2)
        d = X.ravel()[:, None] * R[:, 0] * sx * t + Y.ravel()[:, None] * R[:, 1] * sy * t - R[:, 2]
        o = np.repeat(e[None], len(d), 0)
    tri = me.ray.intersects_first(o, d)
    N = np.zeros((len(o), 3)); D = np.full(len(o), 1e4)
    h = tri >= 0
    N[h] = me.face_normals[tri[h]]
    p0 = me.triangles[tri[h]][:, 0]
    den = np.einsum("ij,ij->i", N[h], d[h])
    D[h] = np.einsum("ij,ij->i", p0 - o[h], N[h]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
    N = N.reshape(H, W, 3); D = D.reshape(H, W)
    # a pixel is on an edge if its neighbour does not lie on the same plane
    E = np.zeros((H, W), bool)
    P = (o + d * np.where(D.ravel()[:, None] > 9e3, 1e4, D.ravel()[:, None])).reshape(H, W, 3)
    for ax in (0, 1):
        a, b = (slice(None, -1), slice(1, None))
        s1 = (a, slice(None)) if ax == 0 else (slice(None), a)
        s2 = (b, slice(None)) if ax == 0 else (slice(None), b)
        off = np.abs(np.einsum("ijk,ijk->ij", P[s2] - P[s1], N[s1]))
        tol = 0.012 + 0.0012 * np.minimum(D[s1], 200)
        j = (off > tol) | (np.einsum("ijk,ijk->ij", N[s1], N[s2]) < 0.985)
        j &= ~((D[s1] > 9e3) & (D[s2] > 9e3))
        E[s1] |= j
    im = np.asarray(Image.open(out).convert("RGB")).astype(float)
    import cv2
    m = cv2.GaussianBlur(E.astype(np.float32), (0, 0), 0.6)[..., None] * 0.62
    Image.fromarray(np.clip(im * (1 - m) + np.array([45, 42, 40]) * m, 0, 255).astype(np.uint8)).save(out)
