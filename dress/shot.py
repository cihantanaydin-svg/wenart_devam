"""Runs where the GPU is: opens a packed scene and renders the wanted views. Needs nothing but Blender.   blender -b --python shot.py -- scene.blend outdir width samples view .."""
import bpy, json, os, sys, time

a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]; f, out, width, samples, views = a[0], a[1], int(a[2]), int(a[3]), a[4:]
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


for name in views:
    v, _, how = name.partition("+"); clay(False); q = V[v]; sc = bpy.context.scene; sc.camera = bpy.data.objects[f"cam {v}"]; sc.world = bpy.data.worlds[q["world"]]
    for o in bpy.data.objects:                                   # what belongs to one light or one view only
        w = o.get("only")
        if w: o.hide_render = v not in w.split(",")
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "lamp" in o: o.data.energy = o["watt"] if q["lamps"] else 0
    for m in bpy.data.materials:
        if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = q.get("nd", 1.0)
        if m.get("glow") is not None:
            for n in m.node_tree.nodes:
                if n.type == "EMISSION": n.inputs["Strength"].default_value = m["glow"] if q["lamps"] else m["glow"] * .02
    sc.render.resolution_x = width; sc.render.resolution_y = round(width * q["ratio"]); sc.render.resolution_percentage = 100; sc.cycles.samples = int(samples * q.get("more", 1)); sc.cycles.device = "GPU" if gpu else "CPU"; sc.cycles.denoising_use_gpu = bool(gpu); sc.cycles.use_denoising = True; vs = sc.view_settings; vs.exposure = q["ev"]; vs.look = q["look"]; vs.use_white_balance = bool(q["white"])
    if q["white"]: vs.white_balance_temperature = q["white"]
    if how == "clay":
        clay(True, q.get("inside", False)); W = bpy.data.worlds.get("clay sky") or bpy.data.worlds.new("clay sky"); W.use_nodes = True; W.node_tree.nodes["Background"].inputs[0].default_value = (.9, .94, 1, 1); W.node_tree.nodes["Background"].inputs[1].default_value = 1.1; sc.world = W; vs.exposure = 1.6 if q.get("inside") else 0; vs.use_white_balance = False; sc.cycles.samples = min(samples, 160)
        for o in bpy.data.objects:
            if o.type == "LIGHT": o.hide_render = True
    sc.render.filepath = f"{out}/{name}.png"; t = time.time(); bpy.ops.render.render(write_still=True); print(f"@ {name}: {time.time() - t:.0f} s, {width} px, {samples} samples", flush=True)
