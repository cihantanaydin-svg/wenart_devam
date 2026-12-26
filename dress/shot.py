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
SUN_IN = float(os.environ.get("SUN_IN", .40))          # in a room the sun comes through thin haze: a floor in full sun is fifty times as bright as the wall beside it, no exposure holds both


def shoot():
    """one picture; when the card has no room left for its denoiser (two jobs on it) the processor takes the noise out"""
    c = bpy.context.scene.cycles
    for last in (False, True):
        try: bpy.ops.render.render(write_still=True); return
        except RuntimeError as e:
            if last: raise
            if "denoiser" not in str(e).lower() and "argument" not in str(e).lower(): raise          # a card that broke off gives black pictures afterwards
            print("@ once more, the noise is taken out by the processor:", str(e).strip()[:80], flush=True); c.denoising_use_gpu = False


FAR = "streets", "street", "land beside", "land behind", "far land"


def clay(on, inside=False):
    """the same camera on the bare building: everything that is not a part of the clay is hidden, all in plaster: the building light, the land a shade darker so that it stands out, panes dark enough to read the windows"""
    vl = bpy.context.view_layer; m = bpy.data.materials.get("clay") or bpy.data.materials.new("clay")
    if on: m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; i = m.node_tree.nodes.get("shade") or m.node_tree.nodes.new("ShaderNodeObjectInfo"); i.name = "shade"; m.node_tree.links.new(i.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = .9
    vl.material_override = m if on else None
    for o in bpy.data.objects:
        if on and o.type == "MESH": w = o.name if o.get("part") is None else o.get("kind", ""); o.color = (.62, .60, .57, 1) if inside else (.17, .20, .23, 1) if w == "glass" else (.40, .385, .36, 1) if w in ("frame", "door", "guard") else (.27, .265, .255, 1) if w in ("ground", "water") or w.startswith(FAR) else (.36, .35, .335, 1) if w == "paving" else (.66, .64, .605, 1)
        if on and not inside and o.type == "MESH" and o.name.startswith(FAR): continue          # the ground goes on where the clay ends, grey as everything
        if on and o.type in ("MESH", "EMPTY") and (o.get("part") is None or inside and "glass" in o.get("full", "")): o["was"] = int(o.hide_render); o.hide_render = True
        elif not on and "was" in o: o.hide_render = bool(o["was"]); del o["was"]


def meter(sc, q, out, seen=None):
    """the light meter of the photographer: a small picture first, in which every pixel tells its material; on a painted or rendered wall of known colour the light is known. Exposure so that a white wall in the common light of the room comes out
    nearly white; white balance so that most of the colour of the light goes and a little warmth stays; the view through the windows is held down as with two exposures. Outside the sunlit walls count"""
    import glob, math, numpy as np
    try: import OpenImageIO as oiio
    except ImportError: sys.path += glob.glob(bpy.utils.resource_path("LOCAL") + "/python/lib/python3*/site-packages"); import OpenImageIO as oiio          # Blender as a Python module keeps it beside itself
    r = sc.render; vl = bpy.context.view_layer; im = r.image_settings; keep = r.resolution_x, r.resolution_y, sc.cycles.samples, r.filepath, sc.cycles.adaptive_threshold; spec, none = set(), set(); green = {m for c in bpy.data.collections if c.name.startswith("garden") for o in c.all_objects for m in getattr(o.data, "materials", ()) or ()}
    for k, m in enumerate(bpy.data.materials):
        m.pass_index = k + 1
        if m.get("light") and m not in green: spec.add(k + 1)
        if any(f'"kind": "{w}"' in (m.get("spec") or "") for w in ("glass", "glow", "mirror", "metal", "clear", "frosted", "water", "paper", "veil", "unseen")): none.add(k + 1)
    def snap(held, samples):
        """a small linear picture with its passes; held: how far the windows are held down"""
        r.resolution_x, r.resolution_y, sc.cycles.samples, sc.cycles.adaptive_threshold = 480, round(480 * q["ratio"]), samples, .002; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "32"; r.filepath = f"{out}/meter.exr"
        for m in bpy.data.materials:
            if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = held
        shoot(); f = oiio.ImageInput.open(r.filepath); C, i = {}, 0
        while f.seek_subimage(i, 0): e = f.spec(); b = f.read_image(i, 0, 0, e.nchannels, oiio.FLOAT); C.update({f"{e.get_string_attribute('name')}.{n}": b[..., k] for k, n in enumerate(e.channelnames)}); i += 1          # every pass may be a part of its own
        f.close(); os.remove(r.filepath); im.media_type = "IMAGE"; im.file_format = "PNG"; im.color_depth = "8"; r.resolution_x, r.resolution_y, sc.cycles.samples, r.filepath, sc.cycles.adaptive_threshold = keep; return C
    C = snap(1.0, 48)
    at = lambda w, end=(): next(v for n, v in C.items() if any(x in n for x in w) and (not end or n.endswith(end))); px = np.stack([at(("Combined",), "." + c) for c in "RGB"], -1); idx = at(("IndexMA", "Material Index", "MaterialIndex"))
    C0 = px; alb = np.stack([at(("Denoising Albedo",), "." + c) for c in "RGB"], -1); f = np.isin(np.round(idx), list(spec)) & (np.abs(idx - np.round(idx)) < .01) & (alb.min(-1) > .03); E = [np.c_[px[f] / alb[f], alb[f].mean(-1)]]          # light = what the wall shows / the colour of the wall
    if q.get("above"):                                          # a floor from straight above: the ground beside it has the same colour and the same sky in every style, so it tells the light, and it comes out the same everywhere; a dark floor is lifted a little, as a photographer would
        lay = np.isin(np.round(idx), [k + 1 for k, m in enumerate(bpy.data.materials) if m.get("paper")]); L_ = px @ [.2126, .7152, .0722]; lay &= L_ > .8 * np.median(L_[lay]); c = np.median(px[lay] / alb[lay], 0); room = ~lay & (np.round(idx) > 0); ev = math.log2(q["above"] / np.median(L_[lay])); lift = float(np.clip(.40 * math.log2(.30 / (np.median(L_[room]) * 2 ** ev)), 0, .45)); white = ((c / c.max()) ** .9).tolist()
        print(f"@ meter {q['world']}: from above, ground {np.median(L_[lay]):.3f}, floor {np.median(L_[room]):.3f}, exposure {ev:.2f} + {lift:.2f}", flush=True); return ev + lift + q.get("bright", 0), white, 1.0, 0, 1.0, None
    if sum(map(len, E)) < 400: print("@ meter: no wall to measure", flush=True); return None
    E = np.vstack(E); l = E[:, :3] @ [.2126, .7152, .0722]; inside = q.get("inside"); cut = np.percentile(l, (15, 85) if inside else (55, 95)); f = (l >= cut[0]) & (l <= cut[1]); c = np.median(E[f, :3], 0); lum = float(np.median(l[f])); dark = float(np.median(E[:, 3])); want = (.66 if inside else 1.53) / .8 * (min(1, dark / .8) ** .62 if inside else 1); ev = math.log2(want / lum); ev = min(ev, 1.6 + .3 * (ev - 1.6)) if not inside else ev; ev += q.get("bright", 0)          # a court in the shade stays a little darker than one in the sun
    nd = q.get("nd", 1.0); n_ = 0; free = np.ones(idx.shape, bool)
    if seen: nd, n_, free = seen                               # a second look: the windows are known
    elif inside and not q.get("held"):                           # a second look with the windows at half: what became darker is the view through them, and by how much tells how many faces of glass are in the way
        C = snap(.5, 32); lum_ = lambda a: a @ [.2126, .7152, .0722]; a, b = lum_(px), lum_(np.stack([at(("Combined",), "." + c) for c in "RGB"], -1)); m = b < .6 * a; n_ = int(m.sum()); free = ~m
        if n_ > 300: faces = float(np.median(np.log2(a[m] / np.maximum(b[m], 1e-6)))); eff = float(np.clip(.42 / (np.percentile(a[m], 45) * 2 ** ev), .004, 1)); nd = eff ** (1 / max(faces, 2))          # one pane has two faces; a sheer before it hides that
    veil = 1.0
    if inside:                                                 # patches of sun that no exposure can hold beside the walls: how much of the sun would be right
        L_ = (C0 @ [.2126, .7152, .0722]) * 2 ** ev; hot = free & (np.round(idx) > 0) & ~np.isin(np.round(idx), list(none)) & (alb.min(-1) > .02) & (L_ > 4.0); veil = float(np.clip(2.6 / np.median(L_[hot]), .10, 1)) if hot.sum() > .008 * hot.size else 1.0
    if inside:                                                 # the colour of the light comes from everything in the picture that is not too coloured itself: a brick wall beside a lamp says nothing about the daylight on the bed
        g = free & (np.round(idx) > 0) & ~np.isin(np.round(idx), list(none)) & (alb.min(-1) > .05) & (alb.mean(-1) < .92) & (alb.max(-1) - alb.min(-1) < .5 * alb.max(-1)); e = px[g] / alb[g]; k = e @ [.2126, .7152, .0722]; a_, b_ = np.percentile(k, (15, 85)); g = (k > a_) & (k < b_) & (k > 0); c = np.median(e[g] / k[g][:, None], 0)
    # a little of a warm light stays, a blue one goes completely
    k = .45 if not inside else .97 if c[0] < c[2] else .70 if n_ > 1500 else .94          # a little of a warm light stays; beside no window, where only lamps shine, less of it, or white tiles look yellow
    white = (c / c.max()) ** k
    if inside: white[1] *= (c[1] / math.sqrt(c[0] * c[2])) ** (1 - k); white = white * np.array([.975, 1, 1.045])          # the green of the lawn that shines in goes completely too
    print(f"@ meter {q['world']}: light {lum:.3f}, colour {np.round(c / c.max(), 2).tolist()}, exposure {ev:.2f} (written {q['ev']}), window {nd:.2f}, {len(E)} wall pixels, {n_} through glass" + (f", sun held at {veil:.2f}" if veil < 1 else ""), flush=True); return ev, white.tolist(), nd, n_, veil, free


gel = []
bpy.context.view_layer.use_pass_material_index = bpy.context.view_layer.cycles.denoising_store_passes = True          # the layers the meter reads stay on: switching them builds the whole scene again
for name in views:
    for t_, a_, b_ in gel: t_.links.new(a_, b_)
    gel.clear()
    v, _, how = name.partition("+"); clay(False); q = V[v]; sc = bpy.context.scene; sc.camera = bpy.data.objects[f"cam {v}"]; sc.world = bpy.data.worlds[q["world"]]
    for o in bpy.data.objects:                                   # what belongs to one light or one view only
        w = o.get("only")
        if w: o.hide_render = v not in w.split(",")
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "lamp" in o: o.data.energy = o["watt"] * (1.0 if o.get("out") else q.get("inner", 1.0)) * q.get("dim", 4.0 if q.get("meter", True) and not q.get("inside") else 1.0) if q["lamps"] and not (o.get("out") and q.get("meter", True)) else 0          # lamps outside are dark by day
        if o.type == "LIGHT" and "lamp" in o:                    # by day a photographer takes the orange out of the lamps
            if "kelvin" not in o.data: o.data["kelvin"] = o.data.temperature
            o.data.use_temperature = True; o.data.color = (1, 1, 1)
            o.data.temperature = o.data["kelvin"] + (0 if not q.get("meter", True) else 1100 if q.get("inside") else 2600)          # seen from outside in the sun a lit room is not orange but pale
        if o.type == "LIGHT" and "real" in o: *o.data.color, o.data.angle = o["real"]; del o["real"]          # after a clay picture
        if o.type == "LIGHT" and "full" in o: o.data.energy = o["full"] * q.get("sun", SUN_IN if q.get("inside") else 1.0)
    for m in bpy.data.materials:
        if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = q.get("nd", 1.0)
        if m.get("glow") is not None:
            for n in m.node_tree.nodes:
                if n.type == "EMISSION": n.inputs["Strength"].default_value = m["glow"] * min(q.get("dim", 1.0), 1.0) if q["lamps"] and not (m.get("out") and q.get("meter", True)) else 0.0
    sc.render.use_persistent_data = True; sc.render.image_settings.file_format = "PNG"; sc.render.resolution_x = width; sc.render.resolution_y = round(width * q["ratio"]); sc.render.resolution_percentage = 100; sc.cycles.samples = int(samples * q.get("more", 1)); sc.cycles.device = "GPU" if gpu else "CPU"; sc.cycles.denoising_use_gpu = bool(gpu); sc.cycles.use_denoising = True; vs = sc.view_settings; vs.exposure = q["ev"]; vs.look = q["look"]; vs.use_white_balance = bool(q["white"])
    if q["white"]: vs.white_balance_temperature = q["white"]
    if how != "clay" and q.get("meter", True):
        vs.use_white_balance = False; g = meter(sc, q, out)
        if g and g[4] < .85:                                     # a thin cloud before the sun, then a second look at the light
            for o in bpy.data.objects:
                if o.type == "LIGHT" and "full" in o: o.data.energy *= g[4]
            g = meter(sc, q, out, (g[2], g[3], g[5]))
        if g:
            if g[3] > 3000: sc.cycles.samples = int(sc.cycles.samples * 1.8)          # leaves behind a pane are the last thing to come out of the noise
            if q.get("inside"):                                  # a lamp beside a wall in green garden light turns the wall pink: its colour is set so that after the white balance it is a soft warm white
                def tint(t):
                    t = [v / (.2126 * t[0] + .7152 * t[1] + .0722 * t[2]) for v in t]
                    for o in bpy.data.objects:
                        if o.type == "LIGHT" and "lamp" in o and not o.get("out"): o.data.use_temperature = False; o.data.color = t
                    for m in bpy.data.materials:                     # and the glass and the fabric that glow
                        if m.get("glow") is None or m.get("out"): continue
                        for l in [l for n in m.node_tree.nodes if n.type == "BLACKBODY" for l in n.outputs[0].links]: gel.append((m.node_tree, l.from_socket, l.to_socket)); s_ = l.to_socket; m.node_tree.links.remove(l); s_.default_value = (*t, 1)
                if g[3] > 300 and min(g[1]) > .6: tint([a * b for a, b in zip(g[1], (1.0, .93, .74))])
                else: tint((1, 1, 1)); g = meter(sc, q, out, (g[2], g[3], g[5]) if g[3] else None) or g          # only lamps shine here (a jar of glass is no window: the colour of the light tells it): they are white and the light is measured with them. A lamp in the colour of the walls it lights would warm them twice: white tiles turn beige, white fronts pink
            vs.exposure = g[0]; vs.use_white_balance = True; vs.white_balance_whitepoint = g[1]
            for m in bpy.data.materials:
                if m.node_tree and "view" in m.node_tree.nodes: m.node_tree.nodes["view"].outputs[0].default_value = g[2]
    if how == "clay":
        clay(True, q.get("inside", False)); W = bpy.data.worlds.get("clay sky") or bpy.data.worlds.new("clay sky"); W.use_nodes = True; W.node_tree.nodes["Background"].inputs[0].default_value = (.9, .94, 1, 1); W.node_tree.nodes["Background"].inputs[1].default_value = 1.1 if q.get("inside") else .42; sc.world = W; vs.exposure = 1.6 if q.get("inside") else .1; vs.look = q["look"] if q.get("inside") else "AgX - High Contrast"; vs.use_white_balance = False; sc.cycles.samples = min(samples, 160)
        for o in bpy.data.objects:
            if o.type == "LIGHT" and o.get("full") and not q.get("inside") and not o.hide_render: o["real"] = [*o.data.color, o.data.angle]; o.data.color = (1, .97, .93); o.data.energy = 3.4; o.data.angle = .05          # outside the sun of the picture stays, softer: it draws the shape
            elif o.type == "LIGHT": o["was"] = int(o.hide_render); o.hide_render = True          # clay(False) gives it back
    sc.cycles.adaptive_threshold = .012 * 2 ** (-max(vs.exposure, 0) / 2) if how != "clay" else .012          # the noise limit knows nothing of the exposure: a room brightened by six stops would stop far too early, and the denoiser paints patterns into it
    lit = [o.data for o in bpy.data.objects if o.type == "LIGHT" and "lamp" in o and not o.data.use_temperature]; sc.render.use_stamp_note = True; sc.render.stamp_note_text = json.dumps(dict(ev=vs.exposure, white=[vs.white_balance_temperature, vs.white_balance_tint] if vs.use_white_balance else None, lamp=list(lit[0].color) if lit else None, sun=next((o.data.energy / o["full"] for o in bpy.data.objects if o.type == "LIGHT" and o.get("full")), 1.0), window=next((m.node_tree.nodes["view"].outputs[0].default_value for m in bpy.data.materials if m.node_tree and "view" in m.node_tree.nodes), 1.0)))          # what the meter found travels inside the picture: the finished file (dress/export.py) takes the same light
    sc.render.filepath = f"{out}/{name}.png"; t = time.time(); shoot(); print(f"@ {name}: {time.time() - t:.0f} s, {width} px, {sc.cycles.samples} samples", flush=True)
