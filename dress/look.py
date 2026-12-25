"""Look at models before using them: each one rendered from the front corner, put together on sheets by kind with id and size.
    python3 -m dress.look <list.json> <out folder> [kind ..]      list.json: [{id, type, path, [front]}]"""
from __future__ import annotations
import json, math, os, sys


def load(path):
    """a .glb / .gltf as Blender objects standing on z = 0 with the middle of its foot at the origin -> (parent, size)"""
    import bpy, mathutils
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in old]; bpy.context.view_layer.update()
    P = [o.matrix_world @ mathutils.Vector(c) for o in new if o.type == "MESH" for c in o.bound_box]
    lo = [min(p[k] for p in P) for k in range(3)]; hi = [max(p[k] for p in P) for k in range(3)]
    e = bpy.data.objects.new("model", None); bpy.context.scene.collection.objects.link(e)
    for o in new:
        if o.parent is None: o.parent = e
    e.location = (-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]); bpy.context.view_layer.update()
    return e, [b - a for a, b in zip(lo, hi)], new


def studio(px=360, samples=24):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.engine = "CYCLES"; c = sc.cycles; c.samples = samples; c.use_denoising = True; c.max_bounces = 5
    sc.render.resolution_x = sc.render.resolution_y = px; sc.render.image_settings.file_format = "JPEG"; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("w"); w.use_nodes = True; sc.world = w; w.node_tree.nodes["Background"].inputs[0].default_value = (.9, .93, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .7
    l = bpy.data.lights.new("key", "SUN"); l.energy = 3.2; l.angle = .3; o = bpy.data.objects.new("key", l); o.rotation_euler = (.75, .25, -.6); sc.collection.objects.link(o)
    me = bpy.data.meshes.new("floor"); me.from_pydata([(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)], [], [(0, 1, 2, 3)]); f = bpy.data.objects.new("floor", me); sc.collection.objects.link(f)
    m = bpy.data.materials.new("floor"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.55, .54, .52, 1); me.materials.append(m)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 60
    return sc, cam


def aim(cam, size, az=-60, el=18):
    import mathutils
    r = .5 * math.sqrt(sum(s * s for s in size)); d = r / math.sin(cam.data.angle / 2) * 1.02; a, e = math.radians(az), math.radians(el); t = mathutils.Vector((0, 0, size[2] / 2))
    cam.location = t + d * mathutils.Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))); cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler(); cam.data.clip_end = 500


def tiles(items, out, px=360):
    import bpy
    sc, cam = studio(px)
    for it in items:
        p = f"{out}/{it['type']}/{it['id']}.jpg"
        if os.path.exists(p): continue
        try:
            e, size, new = load(it["path"]); aim(cam, size); sc.render.filepath = p; bpy.ops.render.render(write_still=True); json.dump([round(s, 2) for s in size], open(p[:-4] + ".json", "w"))
        except Exception as x: print("!!", it["id"], x, flush=True); new, e = [], None
        for o in new + ([e] if e else []): bpy.data.objects.remove(o)
        for b in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
            for q in [q for q in b if not q.users]: b.remove(q)


def sheet(items, out, kind, cols=8, px=230):
    from PIL import Image, ImageDraw
    its = [i for i in items if i["type"] == kind and os.path.exists(f"{out}/{kind}/{i['id']}.jpg")]; made = []
    for k in range(0, len(its), cols * 6):
        q = its[k:k + cols * 6]; im = Image.new("RGB", (cols * px, math.ceil(len(q) / cols) * (px + 14)), "white"); d = ImageDraw.Draw(im)
        for n, i in enumerate(q):
            x, y = n % cols * px, n // cols * (px + 14); im.paste(Image.open(f"{out}/{kind}/{i['id']}.jpg").resize((px, px)), (x, y)); s = json.load(open(f"{out}/{kind}/{i['id']}.json")); d.text((x + 2, y + px + 1), f"{i['id']} {'x'.join(map(str, s))}", fill=0)
        p = f"{out}/{kind}_{k // (cols * 6)}.jpg"; im.save(p, quality=85); made.append(p)
    return made


if __name__ == "__main__":
    items = json.load(open(sys.argv[1])); kinds = sys.argv[3:]; items = [i for i in items if not kinds or i["type"] in kinds]
    tiles(items, sys.argv[2])
    for k in sorted({i["type"] for i in items}): print(*sheet(items, sys.argv[2], k))
