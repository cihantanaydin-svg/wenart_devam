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
for v in views:
    q = V[v]; sc = bpy.context.scene; sc.camera = bpy.data.objects[f"cam {v}"]; sc.world = bpy.data.worlds[q["world"]]
    for o in bpy.data.objects:                                   # what belongs to one light or one view only
        w = o.get("only")
        if w: o.hide_render = v not in w.split(",")
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "lamp" in o: o.data.energy = o["watt"] if q["lamps"] else 0
    for m in bpy.data.materials:
        if m.get("glow") is not None:
            for n in m.node_tree.nodes:
                if n.type == "EMISSION": n.inputs["Strength"].default_value = m["glow"] if q["lamps"] else m["glow"] * .02
    sc.render.resolution_x = width; sc.render.resolution_y = round(width * q["ratio"]); sc.render.resolution_percentage = 100; sc.cycles.samples = samples; sc.cycles.device = "GPU" if gpu else "CPU"; sc.cycles.denoising_use_gpu = bool(gpu); sc.cycles.use_denoising = True; vs = sc.view_settings; vs.exposure = q["ev"]; vs.look = q["look"]; vs.use_white_balance = bool(q["white"])
    if q["white"]: vs.white_balance_temperature = q["white"]
    sc.render.filepath = f"{out}/{v}.png"; t = time.time(); bpy.ops.render.render(write_still=True); print(f"@ {v}: {time.time() - t:.0f} s, {width} px, {samples} samples", flush=True)
