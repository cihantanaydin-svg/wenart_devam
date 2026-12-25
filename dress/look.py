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


def shoot(out, samples=100, lamps=True):
    """the open scene on the pod: camera, size, exposure as they are here -> True, or False when no pod runs"""
    import bpy, json, secrets, subprocess
    if not os.path.exists(os.environ.get("DRESS_POD", "/home/user/work/pod.json")): return False
    sc = bpy.context.scene; r = sc.render; vs = sc.view_settings; k = "v" + secrets.token_hex(3); cam = sc.camera; old = cam.name; cam.name = "cam " + k; w = sc.world or bpy.data.worlds.new("w"); sc.world = w; w.use_fake_user = True; t = bpy.data.texts.get("views"); keep = t.as_string() if t else None; t = t or bpy.data.texts.new("views"); t.clear()
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "lamp" in o: o["watt"] = o.data.energy
    t.write(json.dumps({k: dict(world=w.name, ev=vs.exposure, white=vs.white_balance_temperature if vs.use_white_balance else None, look=vs.look, lamps=lamps, ratio=r.resolution_y / r.resolution_x, meter=False)})); d = f"/tmp/{k}"; os.makedirs(d, exist_ok=True); bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=d + ".blend", copy=True); cam.name = old; t.clear(); keep and t.write(keep)
    p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shot.py"), d + ".blend", d, str(round(r.resolution_x * r.resolution_percentage / 100)), str(samples), k], capture_output=True, text=True); os.remove(d + ".blend"); f = f"{d}/{k}.png"
    if not os.path.exists(f): print(p.stdout[-600:], p.stderr[-600:]); return False
    from PIL import Image
    if not os.path.splitext(out)[1]: out += {"JPEG": ".jpg"}.get(r.image_settings.file_format, ".png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); Image.open(f).convert("RGB").save(out, **({"quality": 93} if out.lower().endswith(("jpg", "jpeg")) else {})); print("done on the pod:", out, flush=True); return True


def lend():
    """while a pod runs, a test picture started on this machine is made there: four cores for many builders are slow"""
    import bpy
    if not os.path.exists(os.environ.get("DRESS_POD", "/")): os.environ.pop("DRESS_POD")
    here = bpy.ops.render
    if type(here).__name__ == "Lent" or not os.path.exists(os.environ.get("DRESS_POD", "/home/user/work/pod.json")): return
    class Lent:
        def __getattr__(self, k): return getattr(here, k)
        def render(self, *a, **k): sc = bpy.context.scene; return {"FINISHED"} if k.get("write_still") and not k.get("animation") and shoot(bpy.path.abspath(sc.render.filepath), max(sc.cycles.samples, 60)) else here.render(*a, **k)
    bpy.ops.render = Lent()


def studio(px=360, samples=24):
    import bpy
    lend()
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
