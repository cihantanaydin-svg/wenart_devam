"""Runs where the GPU is: opens a packed scene and renders the wanted views. Needs nothing but Blender.   blender -b --python shot.py -- scene.blend outdir width samples view .."""
import bpy, json, os, sys, time

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]; f, out, width, samples, views = a[0], a[1], int(a[2]), int(a[3]), a[4:]
if not os.path.exists(os.environ.get("DRESS_POD", "/")): os.environ.pop("DRESS_POD")          # small pictures may always use a pod that runs anyway
if os.path.exists(os.environ.get("DRESS_POD", "/home/user/work/pod.json")):          # here, not on the pod: a running pod takes the work
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from dress import pod
    if pod.lend(f, out, width, samples, views): print("@ done on the pod", flush=True); os._exit(0)
t = time.time(); bpy.ops.wm.open_mainfile(filepath=f); print(f"@ opened in {time.time() - t:.0f} s", flush=True); p = bpy.context.preferences.addons["cycles"].preferences
for k in ("OPTIX", "CUDA"):
    try: p.compute_device_type = k; p.get_devices()
    except TypeError: continue
    if any(d.type == k for d in p.devices): break
gpu = [d for d in p.devices if d.type != "CPU"]
for d in p.devices: d.use = d.type != "CPU"
print("@ on", [d.name for d in gpu] or "CPU", flush=True); V = json.loads(bpy.data.texts["views"].as_string())
def clay(on, inside=False):
    """the same camera on the bare building: everything that is not a part of the clay is hidden, one grey on all"""
    vl = bpy.context.view_layer; m = bpy.data.materials.get("clay") or bpy.data.materials.new("clay")
    if on: m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.62, .60, .57, 1); b.inputs["Roughness"].default_value = .9
    vl.material_override = m if on else None
    for o in bpy.data.objects:
        if on and o.type in ("MESH", "EMPTY") and (o.get("part") is None or inside and "glass" in o.get("full", "")): o["was"] = int(o.hide_render); o.hide_render = True
        elif not on and "was" in o: o.hide_render = bool(o["was"]); del o["was"]


def meter(sc, q, out):
    """the light meter of the photographer: a small picture first, in which every pixel tells its material; on a painted or rendered wall of known colour the light is known. Exposure so that a white wall in the common light of the room comes out
    nearly white; white balance so that most of the colour of the light goes and a little warmth stays; the view through the windows is held down as with two exposures. Outside the sunlit walls count"""
    import glob, math, numpy as np
    try: import OpenImageIO as oiio
    except ImportError: sys.path += glob.glob(bpy.utils.resource_path("LOCAL") + "/python/lib/python3*/site-packages"); import OpenImageIO as oiio          # Blender as a Python module keeps it beside itself
    r = sc.render; vl = bpy.context.view_layer; im = r.image_settings; keep = r.resolution_x, r.resolution_y, sc.cycles.samples, r.filepath; r.resolution_x, r.resolution_y, sc.cycles.samples = 480, round(480 * q["ratio"]), 40; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"; r.filepath = f"{out}/meter.exr"; vl.use_pass_material_index = vl.use_pass_z = True; spec = set(); vl.cycles.denoising_store_passes = True; green = {m for c in bpy.data.collections if c.name.startswith("garden") for o in c.all_objects for m in getattr(o.data, "materials", ()) or ()}
    for k, m in enumerate(bpy.data.materials):
        if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = 1.0
        m.pass_index = 30000 if m in green else k + 1 if m.get("spec") else 0
        if m.get("light") and m not in green: spec.add(k + 1)
    bpy.ops.render.render(write_still=True); f = oiio.ImageInput.open(r.filepath); C, i = {}, 0
    while f.seek_subimage(i, 0): e = f.spec(); b = f.read_image(i, 0, 0, e.nchannels, oiio.FLOAT); C.update({f"{e.get_string_attribute('name')}.{n}": b[..., k] for k, n in enumerate(e.channelnames)}); i += 1          # every pass may be a part of its own
    f.close(); os.remove(r.filepath); vl.use_pass_material_index = vl.use_pass_z = vl.cycles.denoising_store_passes = False; im.media_type = "IMAGE"; im.file_format = "PNG"; im.color_depth = "8"; r.resolution_x, r.resolution_y, sc.cycles.samples, r.filepath = keep
    at = lambda w, end=(): next(v for n, v in C.items() if any(x in n for x in w) and (not end or n.endswith(end))); px = np.stack([at(("Combined",), "." + c) for c in "RGB"], -1); idx, z = at(("IndexMA", "Material Index", "MaterialIndex")), at(("Depth",))
    alb = np.stack([at(("Denoising Albedo",), "." + c) for c in "RGB"], -1); f = np.isin(np.round(idx), list(spec)) & (np.abs(idx - np.round(idx)) < .01) & (alb.min(-1) > .03); E = [np.c_[px[f] / alb[f], alb[f].mean(-1)]]          # light = what the wall shows / the colour of the wall
    if sum(map(len, E)) < 400: print("@ meter: no wall to measure", flush=True); return None
    E = np.vstack(E); l = E[:, :3] @ [.2126, .7152, .0722]; inside = q.get("inside"); cut = np.percentile(l, (15, 85) if inside else (55, 95)); f = (l >= cut[0]) & (l <= cut[1]); c = np.median(E[f, :3], 0); lum = float(np.median(l[f])); dark = float(np.median(E[:, 3])); want = (.74 if inside else 1.75) / .8 * min(1, dark / .8) ** (.62 if inside else .55); ev = math.log2(want / lum); ev = min(ev, 1.6 + .3 * (ev - 1.6)) if not inside else ev; ev += q.get("bright", 0)          # a court in the shade stays a little darker than one in the sun
    white = (c / c.max()) ** (.62 if inside else .45) * (np.array([.975, 1, 1.045]) if inside else 1); nd = q.get("nd", 1.0); seen = px[(np.abs(idx - 30000) < .01) | (z > 1e5)]
    if inside and len(seen) > 400 and not q.get("held"): nd = float(np.sqrt(np.clip(.55 / (np.median(seen @ [.2126, .7152, .0722]) * 2 ** ev), .01, .8)))          # a pane has two faces, each holds it down once
    print(f"@ meter {q['world']}: light {lum:.3f}, colour {np.round(c / c.max(), 2).tolist()}, exposure {ev:.2f} (written {q['ev']}), window {nd:.2f}, {len(E)} wall pixels, {len(seen)} outside", flush=True); return ev, white.tolist(), nd


for name in views:
    v, _, how = name.partition("+"); clay(False); q = V[v]; sc = bpy.context.scene; sc.camera = bpy.data.objects[f"cam {v}"]; sc.world = bpy.data.worlds[q["world"]]
    for o in bpy.data.objects:                                   # what belongs to one light or one view only
        w = o.get("only")
        if w: o.hide_render = v not in w.split(",")
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "lamp" in o: o.data.energy = o["watt"] * q.get("dim", 1.0) if q["lamps"] else 0
        elif o.type == "LIGHT" and "full" in o: o.data.energy = o["full"] * q.get("sun", 1.0)
    for m in bpy.data.materials:
        if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = q.get("nd", 1.0)
        if m.get("glow") is not None:
            for n in m.node_tree.nodes:
                if n.type == "EMISSION": n.inputs["Strength"].default_value = m["glow"] * q.get("dim", 1.0) if q["lamps"] else 0.0
    sc.render.image_settings.file_format = "PNG"; sc.render.resolution_x = width; sc.render.resolution_y = round(width * q["ratio"]); sc.render.resolution_percentage = 100; sc.cycles.samples = int(samples * q.get("more", 1)); sc.cycles.device = "GPU" if gpu else "CPU"; sc.cycles.denoising_use_gpu = bool(gpu); sc.cycles.use_denoising = True; vs = sc.view_settings; vs.exposure = q["ev"]; vs.look = q["look"]; vs.use_white_balance = bool(q["white"])
    if q["white"]: vs.white_balance_temperature = q["white"]
    if how != "clay" and q.get("meter", True):
        vs.use_white_balance = False; g = meter(sc, q, out)
        if g:
            vs.exposure = g[0]; vs.use_white_balance = True; vs.white_balance_whitepoint = g[1]
            for m in bpy.data.materials:
                if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = g[2]
    if how == "clay":
        clay(True, q.get("inside", False)); W = bpy.data.worlds.get("clay sky") or bpy.data.worlds.new("clay sky"); W.use_nodes = True; W.node_tree.nodes["Background"].inputs[0].default_value = (.9, .94, 1, 1); W.node_tree.nodes["Background"].inputs[1].default_value = 1.1; sc.world = W; vs.exposure = 1.6 if q.get("inside") else 0; vs.use_white_balance = False; sc.cycles.samples = min(samples, 160)
        for o in bpy.data.objects:
            if o.type == "LIGHT": o.hide_render = True
    sc.render.filepath = f"{out}/{name}.png"; t = time.time(); bpy.ops.render.render(write_still=True); print(f"@ {name}: {time.time() - t:.0f} s, {width} px, {samples} samples", flush=True)
