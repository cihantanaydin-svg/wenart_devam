"""The finished building of one project in one style as two files for other people: a .blend to work with and a .glb for viewers, the web and other programs.
    python3 -m dress.export <project> <style> <folder> [packed scene.blend] [folder with pictures of dress/shot.py] [blend | glb]
    python3 -m dress.export <project> <style> scene [file]          only the scene both are made from: all views of dress/cams.py, every room furnished
The .blend: every view is one frame of the timeline. Camera, exposure, white balance, sun, sky and lamps are the ones the light meter of dress/shot.py found, so F12 gives the picture. The note READ ME in it says so to whoever opens it.
The .glb: glTF knows no node trees, so every material becomes a small picture of itself in real metres; curtains, plants and library models get fewer triangles, single blades and loops stay out.
The building is not touched: the lock test of dress/check.py runs on the finished .blend too."""
from __future__ import annotations
import collections, contextlib, importlib, io, json, math, os, re, resource, subprocess, sys, time
import numpy as np
import bpy, mathutils
from . import stuff
from .shapes import _skin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOST, SKY = 2048, 4096          # pixels of a texture, of the sky
THING = {"sofa3": "Sofa", "sofa2": "Small sofa", "sofa_corner": "Corner sofa", "coffee": "Coffee table", "side": "Side table", "night": "Bedside table", "tablelamp": "Table lamp", "floorlamp": "Floor lamp", "plant2": "Tall plant", "table": "Dining table", "table_small": "Small table", "deskchair": "Desk chair",
         "officechair": "Office chair", "chair_meeting": "Meeting chair", "media": "TV cabinet", "wc": "Toilet", "basin": "Washbasin", "spot": "Ceiling spot", "pendant": "Ceiling lamp", "pendant_table": "Lamp over the table", "pendant_bed": "Lamp beside the bed", "pendant_hall": "Hall lamp", "lever": "Door handle", "handle": "Door pull",
         "joint": "Joint at the wall", "counter": "Kitchen counter", "paper": "Paper holder", "lift button": "Lift button", "centre": "Things on the table", "work": "Things on the desk", "still life": "Small things", "lamp light": "Lamp", "far": "Land around", "cup": "Cups"}
ROOM = dict(living="living room", dining="dining room", bath="bathroom", bed="bedroom", dressing="dressing room", office="study", store="store room", wc="toilet", shower="shower room", meeting="meeting room", technical="technical room")
say = lambda *a: print(" ", *a, flush=True)
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
free = lambda: int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6


def floor_name(s):
    """second -> Second floor"""
    s = re.sub(r"(?<=[a-z])(\d+)$", r" \1", s.replace("_", " ").strip()); s = dict(mezz="mezzanine", base="basement").get(s, s); return (s + " floor" if re.fullmatch(r"(ground|first|second|third|\w+th|floor \d+)", s) and "floor" not in s else s).capitalize()


# ------------------------------------------------------------------ the light of every view
def found(p, sty, views, src, more=()):
    """{view: what the meter found}. shot.py writes it into every picture it makes (the folder package/raw/<style> of the package); views without a picture are measured now if a pod runs: half a minute each"""
    from PIL import Image
    out = importlib.import_module(f"projects.{p}.model").OUT; dirs = [*more, f"{out}/package/raw/{sty}", f"{out}/render/raw/{sty}"]; F = {}
    def read(D):
        for v in views:
            for f in (f"{d}/{v}.png" for d in D):
                if v in F or not os.path.exists(f): continue
                t = Image.open(f).info.get("Note")
                if t: F[v] = json.loads(t)
    read(dirs); left = [v for v in views if v not in F]
    if left and os.path.exists(os.environ.get("DRESS_POD", "/home/user/work/pod.json")):
        d = f"{out}/package/meter/{sty}"; os.makedirs(d, exist_ok=True); subprocess.run([sys.executable, f"{ROOT}/dress/shot.py", src, d, "320", "8", *left], cwd=ROOT); read([d]); left = [v for v in views if v not in F]
    if left: say("not measured, they take the middle of the others:", ", ".join(left))
    for v in left:                                              # a room without a picture: as bright as the other rooms
        L = [F[k]["ev"] for k in views if k in F and k not in left and views[k]["inside"] == views[v]["inside"]]; F[v] = dict(ev=float(np.median(L)) if L else views[v]["ev"] or (5.8 if views[v]["inside"] else .9))
    return F


def lamp_tint(kelvin):
    l = bpy.data.lights.new("t", "POINT"); l.temperature = kelvin; c = list(l.temperature_color); bpy.data.lights.remove(l); return c


def light_of(q, f):
    """one view as numbers: what shot.py sets on hundreds of lamps, as a few factors"""
    on = q["lamps"]; day = q.get("meter", True); dim = q.get("dim", 1.0); out = 0.0 if day else 1.0          # lamps outside are dark by day
    return dict(exposure=f.get("ev", q["ev"]), white=f.get("white") or [q["white"] or 6500, 10], sun=f.get("sun", q.get("sun", 1.0)), window=f.get("window", q.get("nd", 1.0)), lamps=on * dim * q.get("inner", 1.0), garden_lamps=on * dim * out, glow=on * min(dim, 1.0), garden_glow=on * min(dim, 1.0) * out,
                colour=f.get("lamp") or lamp_tint(2900 + (0 if not day else 1100 if q.get("inside") else 2600)))


def drive(owner, path, expr, index=None, **props):
    """a value that follows a few numbers (simple products only: Blender works them out without asking for permission to run scripts). props: name = (kind of block, block, path)"""
    d = (owner.driver_add(path) if index is None else owner.driver_add(path, index)).driver; d.type = "SCRIPTED"
    for k, (kind, block, at) in props.items(): v = d.variables.new(); v.name = k; v.targets[0].id_type = kind; v.targets[0].id = block; v.targets[0].data_path = at
    d.expression = expr


def timeline(views, F):
    """every view is a frame: its camera at a marker, its light in the numbers of one empty object that all lamps follow"""
    sc = bpy.context.scene; bpy.context.preferences.edit.keyframe_new_interpolation_type = "CONSTANT"; c = bpy.data.objects.new("Light of the view", None); c.empty_display_type = "SPHERE"; c.empty_display_size = .3; sc.collection.objects.link(c); vs = sc.view_settings; vs.use_white_balance = True; vs.look = next(iter(views.values()))["look"]
    L = {n: light_of(q, F.get(n, {})) for n, q in views.items()}; keys = ("lamps", "garden_lamps", "glow", "garden_glow", "window"); suns = [o for o in bpy.data.objects if o.type == "LIGHT" and o.get("full") is not None]; hidden = collections.defaultdict(list)
    bpy.context.view_layer.update()
    for o in bpy.data.collections["furniture"].objects:         # the loops of a towel, the pile of a rug: a million small things that fill the memory. Only the cameras near them need them
        if o.get("only") or not len(getattr(o.data, "vertices", ())) or not any(m.type == "NODES" for m in o.modifiers): continue
        P = o.matrix_world @ o.data.vertices[0].co; near = [n for n, q in views.items() for e in (bpy.data.objects[f"cam {n}"].location,) if q["inside"] and abs(e.z - P.z) < 2.6 and (e - P).length < 9]; o["only"] = ",".join(near) or "none"
    for o in bpy.data.objects:
        if o.get("only") and o.type != "LIGHT": hidden[o["only"]].append(o)
    for k, (n, q) in enumerate(views.items(), 1):
        l = L[n]; m = sc.timeline_markers.new(n, frame=k); m.camera = bpy.data.objects[f"cam {n}"]
        for a in keys: c[a] = float(l[a]); c.keyframe_insert(f'["{a}"]', frame=k)
        for a, x in zip(("lamp_red", "lamp_green", "lamp_blue"), l["colour"]): c[a] = float(x); c.keyframe_insert(f'["{a}"]', frame=k)
        vs.exposure = l["exposure"]; vs.white_balance_temperature, vs.white_balance_tint = l["white"]; sc.cycles.adaptive_threshold = .012 * 2 ** (-max(l["exposure"], 0) / 2)
        for a in ("view_settings.exposure", "view_settings.white_balance_temperature", "view_settings.white_balance_tint", "cycles.adaptive_threshold"): sc.keyframe_insert(a, frame=k)
        for o in suns: o.data.energy = o["full"] * l["sun"] if n in o.get("only", n).split(",") else 0.0; o.data.keyframe_insert("energy", frame=k)
        for who, O in hidden.items():
            O[0].hide_render = n not in who.split(","); O[0].keyframe_insert("hide_render", frame=k)
    for o in suns: o.hide_render = False
    for O in hidden.values():                                   # what is there for the same views shares one row of keys
        a = O[0].animation_data
        for o in O[1:]: d = o.animation_data_create(); d.action = a.action; d.action_slot = a.action_slot
    of = lambda k: ("OBJECT", c, f'["{k}"]'); lamps = {}
    for o in bpy.data.objects:                                   # equal lamps share their data: one place to change all ceiling spots
        if o.type != "LIGHT" or "lamp" not in o: continue
        d = o.data; w = float(o.get("watt", d.energy)); out = bool(o.get("out")); k = (d.type, round(w, 4), round(d.shadow_soft_size, 4), round(d.temperature), out) + ((round(d.spot_size, 3), round(d.spot_blend, 3)) if d.type == "SPOT" else ()) + ((d.shape, round(d.size, 3), round(d.size_y, 3)) if d.type == "AREA" else ())
        if k not in lamps: d["watt"] = w; d.use_temperature = False; lamps[k] = d; drive(d, "energy", "on * watt", on=of("garden_lamps" if out else "lamps"), watt=("LIGHT", d, '["watt"]')); [drive(d, "color", "tone", i, tone=of(a)) for i, a in enumerate(("lamp_red", "lamp_green", "lamp_blue"))]
        o.data = lamps[k]
    for m in bpy.data.materials:
        t = m.node_tree
        if not t: continue
        if "view" in t.nodes: drive(t, 'nodes["view"].outputs[0].default_value', "window", window=of("window"))
        if m.get("glow") is not None:
            for n in [n for n in t.nodes if n.type == "EMISSION"]: drive(t, f'nodes["{n.name}"].inputs[{n.inputs.find("Strength")}].default_value', f"on * {float(m['glow']):.6g}", on=of("garden_glow" if m.get("out") else "glow"))
            for n in [n for n in t.nodes if n.type == "BLACKBODY"]:
                r = t.nodes.new("ShaderNodeRGB"); r.location = n.location; [t.links.new(r.outputs[0], s) for s in [l.to_socket for l in n.outputs[0].links]]; [drive(t, f'nodes["{r.name}"].outputs[0].default_value', "tone", i, tone=of(a)) for i, a in enumerate(("lamp_red", "lamp_green", "lamp_blue"))]; t.nodes.remove(n)
    sc.frame_start, sc.frame_end = 1, len(views); sc.world = skies(views); sc.frame_set(1); return c


def skies(views):
    """the skies of all hours in one world; the frame of a view turns its own on"""
    W = list(dict.fromkeys(q["world"] for q in views.values())); w = bpy.data.worlds[W[0]]; w.name = "Sky"
    if len(W) == 1: return w
    t = w.node_tree; out = next(n for n in t.nodes if n.type == "OUTPUT_WORLD"); last = out.inputs[0].links[0].from_socket
    for name in W[1:]:
        s = graft(bpy.data.worlds[name].node_tree, t); m = t.nodes.new("ShaderNodeMixShader"); m.label = name; t.links.new(last, m.inputs[1]); t.links.new(s, m.inputs[2]); last = m.outputs[0]
        for k, q in enumerate(views.values(), 1): m.inputs[0].default_value = float(q["world"] == name); t.keyframe_insert(f'nodes["{m.name}"].inputs[0].default_value', frame=k)
    t.links.new(last, out.inputs[0]); return w


def graft(a, b):
    """copies the nodes of one tree into another -> the socket that went to its output"""
    new = {}; skip = {"name", "select", "parent", "internal_links"}
    for n in a.nodes:
        if n.type == "OUTPUT_WORLD": continue
        q = new[n.name] = b.nodes.new(n.bl_idname)
        for r in n.bl_rna.properties:
            if r.is_readonly or r.identifier in skip: continue
            try: setattr(q, r.identifier, getattr(n, r.identifier))
            except (AttributeError, TypeError, ValueError): pass
        for x, y in [*zip(n.inputs, q.inputs), *zip(n.outputs, q.outputs)]:
            if hasattr(x, "default_value"): y.default_value = x.default_value
    end = None; at = lambda S, s: next(i for i, x in enumerate(S) if x == s)
    for l in a.links:
        s = new[l.from_node.name].outputs[at(l.from_node.outputs, l.from_socket)]
        if l.to_node.type == "OUTPUT_WORLD": end = s
        else: b.links.new(s, new[l.to_node.name].inputs[at(l.to_node.inputs, l.to_socket)])
    return end


# ------------------------------------------------------------------ order in the file
def drawer(name, parent=None):
    """a collection, inside another one"""
    c = bpy.data.collections.get(name)
    if c is None: c = bpy.data.collections.new(name); (parent or bpy.context.scene.collection).children.link(c)
    return c


def move(o, c):
    for q in list(o.users_collection): q.objects.unlink(o)
    c.objects.link(o)


def places(p):
    """the rooms with English names -> f(world point) = (floor, room) or None, the site, the name of a floor. Two equal buildings have two times the same rooms"""
    from shapely.geometry import Point
    from . import whole
    S = importlib.import_module(f"projects.{p}.scene"); s = S.site(); L = []; many = len(s["rooms"]) > 1; name = lambda g, k: floor_name(k) if not many else f"{g[:1].upper()}{g[1:]}, {floor_name(k).lower()}"
    try: H = whole.house(s, S); whole.uses(s, S); words = {k: whole.word(H, r) for k, r in H.rooms.items()}          # what a room without a name on the plan is used for
    except Exception as e: words = {}; say("rooms keep the names of the plan:", type(e).__name__, e)
    try: from . import cams; own = {v["room"].split(",")[0]: n.split("_", 1)[1] for n, v in (cams.all(p) if os.path.exists(cams.file(p)) else {}).items() if v.get("room") and n.startswith(v["room"].split("/")[0] + "_")}          # as the pictures are called
    except Exception: own = {}
    for g, R in s["rooms"].items():
        used = {(r.storey, own[r.key]) for r in R if r.key in own}
        for r in R:
            w = own.get(r.key); k = s["kinds"][r.key]; first = words.get(r.key) or k; i = 1
            while w is None or r.key not in own and (r.storey, w) in used: w = first + (str(i) if i > 1 else ""); i += 1
            used.add((r.storey, w)); f = name(g, r.storey); t = re.sub(r"(?<=[a-z])(\d+)$", r" \1", w.replace("_", " ")); q = re.match(r"([a-z ]+?)( \d+)?$", t); t = ROOM.get(q[1], q[1]) + (q[2] or "") if q else t; L.append((s["frames"][g], r, f, f"{f}, {t}"))
    def at(x, y, z):
        best = (.45, None)
        for fr, r, f, n in L:
            a = fr.into(np.array([[x, y]]))[0] if fr is not None else (x, y); h = z - (fr.dz if fr is not None else 0)
            if not r.z0 - .35 < h < r.z1 + .15: continue
            d = r.area.distance(Point(a)) + 2 * max(0, r.z0 - .02 - h, h - r.z1); best = min(best, (d, (f, n)), key=lambda q: q[0])
        return best[1]
    return at, s, S, name


def spread(stock, at, s, S, name, held):
    """what stands on a floor stands on every equal floor, and in every equal building: the same shapes once more, they cost nothing in the file. stock: {name of a floor: its things}"""
    from . import whole
    def frame(f): M = np.eye(4); f is not None and (M[:2, :2].__setitem__(slice(None), f.R * f.s), M[:2, 3].__setitem__(slice(None), f.o), M[2].__setitem__(3, f.dz)); return M
    try: Q = whole.floors(s, S)
    except Exception as e: say("equal floors stay as they are:", type(e).__name__, e); return
    low = lambda k: min(r.z0 for r in s["rooms"][S.MAIN] if r.storey == k); home = np.linalg.inv(frame(s["frames"][S.MAIN])); n = 0
    for g in s["frames"]:
        if g != S.MAIN and s["rooms"].get(g) is not s["rooms"][S.MAIN]: continue
        for q in Q:
            for k in q.storeys:
                src, to = stock.get(name(S.MAIN, q.storey), []), name(g, k)
                if (g, k) == (S.MAIN, q.storey) or not src: continue
                up = np.eye(4); up[2, 3] = low(k) - low(q.storey); T = frame(s["frames"][g]) @ up @ home; turned = not np.allclose(T[:3, :3], np.eye(3)); bpy.data.batch_remove(stock.pop(to, [])); new = {}
                for o in src:
                    if any(m.type == "NODES" for m in o.modifiers) or turned and o in held: continue          # no loops and no pile on the other floors; the pattern of a rug is read from the place of the first one
                    new[o] = o.copy()
                for o, c in new.items():
                    if o.parent in new: c.parent = new[o.parent]
                    else: c.matrix_world = mathutils.Matrix(T.tolist()) @ o.matrix_world
                    if c.modifiers and all(m.type == "SUBSURF" for m in c.modifiers): c.modifiers.clear()          # one shape for all: curtains of the other floors are a little less fine
                for o, c in new.items(): w = at(*(T @ np.array([*o.matrix_world.translation, 1]))[:3]); (drawer("3 Lamps") if c.type == "LIGHT" else drawer(w[1], drawer(f"Furniture, {w[0].lower()}", drawer("2 Furniture"))) if w else drawer(f"Furniture, {to.lower()}", drawer("2 Furniture"))).objects.link(c)
                stock[to] = list(new.values()); n += len(new)
    say(f"{n} things on equal floors")


def plain(n):
    """a name a person understands: 'chair B084RZVHD2.003' -> Chair"""
    n = re.sub(r"\.\d{3,}$", "", n); n = re.sub(r" \.$|\s+\d{5,}$", "", n); n = re.sub(r" (bk:\S+|B[A-Z0-9]{8,}|\w*_\w*\d+)$", "", n)
    if n in THING: return THING[n]
    if n.startswith("far far"): return "Far thing"          # a name the kit made longer at every copy
    n = re.sub(r"^(far )+", "far ", n); q = re.sub(r"[ \d]+$", "", n); return THING.get(q, q.replace("_", " ").strip().capitalize() or "Thing")


def joined(name, obs, M):
    """the pieces of one thing as one mesh in the frame M: corners, edges, faces, maps and materials one after the other"""
    back = np.linalg.inv(np.array(M)); V, E, C, K, S, I, U, P, sf, se, mats = [], [], [], [], [], [], [], [], [], [], []; nv = ne = nl = 0; get = lambda c, a, n, t=np.float32: (lambda q: (c.foreach_get(a, q), q)[1])(np.empty(n, t))
    for o in obs:
        m = o.data; T = back @ np.array(o.matrix_world); v = get(m.vertices, "co", len(m.vertices) * 3).reshape(-1, 3); V.append(v @ T[:3, :3].T + T[:3, 3]); E.append(get(m.edges, "vertices", len(m.edges) * 2, np.int32) + nv); C.append(get(m.loops, "vertex_index", len(m.loops), np.int32) + nv); K.append(get(m.loops, "edge_index", len(m.loops), np.int32) + ne); S.append(get(m.polygons, "loop_start", len(m.polygons), np.int32) + nl)
        ids = [mats.index(q) if q in mats else (mats.append(q), len(mats) - 1)[1] for q in m.materials]; I.append(np.array(ids, np.int32)[np.clip(get(m.polygons, "material_index", len(m.polygons), np.int32), 0, len(ids) - 1)]); U.append(get(m.uv_layers["m"].data, "uv", len(m.loops) * 2)); P.append(get(m.uv_layers["piece"].data, "uv", len(m.loops) * 2) if "piece" in m.uv_layers else np.full(len(m.loops) * 2, .5, np.float32))
        sf.append(~get(m.polygons, "use_smooth", len(m.polygons), bool)); se.append(get(m.edges, "use_edge_sharp", len(m.edges), bool)); nv += len(m.vertices); ne += len(m.edges); nl += len(m.loops)
    me = bpy.data.meshes.new(name); me.vertices.add(nv); me.edges.add(ne); me.loops.add(nl); me.polygons.add(len(np.concatenate(S))); [me.materials.append(m) for m in mats]
    for c, a, q in ((me.vertices, "co", V), (me.edges, "vertices", E), (me.loops, "vertex_index", C), (me.loops, "edge_index", K), (me.polygons, "loop_start", S), (me.polygons, "material_index", I)): c.foreach_set(a, np.concatenate(q).ravel())
    for n, q in (("m", U), ("piece", P)): me.uv_layers.new(name=n).data.foreach_set("uv", np.concatenate(q))
    me.polygons.foreach_set("use_smooth", ~np.concatenate(sf)); me.edges.foreach_set("use_edge_sharp", np.concatenate(se)); me.update(); return me


def by_floor(o, low):
    """what the kit made in one piece for all windows of a house, cut into one piece for each floor. low: where the floors begin"""
    import bmesh
    c = np.empty(len(o.data.polygons) * 3, np.float32); o.data.polygons.foreach_get("center", c); M = np.array(o.matrix_world); k = np.searchsorted(low, c.reshape(-1, 3) @ M[2, :3] + M[2, 3]); out = [o]
    for i in np.unique(k)[1:]: q = o.copy(); q.data = o.data.copy(); o.users_collection[0].objects.link(q); q.matrix_world = o.matrix_world; out.append(q)
    for i, q in zip(np.unique(k), out if len(out) > 1 else []): b = bmesh.new(); b.from_mesh(q.data); b.faces.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.faces[int(j)] for j in np.nonzero(k != i)[0]], context="FACES"); b.to_mesh(q.data); b.free()
    return out


def order(p):
    """storeys, rooms, lamps, garden, surroundings, cameras: every object in its drawer under a plain name; what belongs to one thing becomes one object"""
    at, site, S, name = places(p); world = site["world"]; stock = collections.defaultdict(list); D = [drawer(n) for n in ("1 Building", "2 Furniture", "3 Lamps", "4 Garden", "5 Surroundings", "6 Cameras and light")]; bpy.context.view_layer.update(); many = len({q.full.split("/")[0] for q in world.parts} - {"site"}) > 1
    for o in list(bpy.data.collections["building"].objects) + list(bpy.data.collections["lining"].objects if "lining" in bpy.data.collections else ()):
        if o.get("full") is None: move(o, drawer("Pool lining", D[0])); continue
        a = o["full"].split("/"); f = re.sub(r"^\d+ ", "", a[1]) if len(a) > 2 else ""; move(o, drawer("Plot" if a[0] == "site" else f"Building, {a[0] + ', ' if many else ''}{f}", D[0])); o.name = f"{a[-1][:1].upper()}{a[-1][1:]}" + (f", {f}" if f and a[0] != "site" else ""); o.data.name = o.name
    held = {n.object for m in bpy.data.materials if m.node_tree for n in m.node_tree.nodes if n.type == "TEX_COORD" and n.object}; made = lambda o: o.type == "MESH" and o.data.users == 1 and not o.modifiers and o not in held and "m" in o.data.uv_layers and len(o.data.polygons) and all(m and m.get("spec") for m in o.data.materials) and not o.data.has_custom_normals and not o.get("only") and all(getattr(o, f"visible_{q}") for q in ("camera", "diffuse", "glossy", "transmission", "shadow"))          # an opal glass lets the light of its bulb out: it stays a piece of its own
    trash = []; F = bpy.data.collections["furniture"]; kids = collections.defaultdict(list); [kids[o.parent].append(o) for o in F.objects if o.parent]
    low = []; [low.append(z) for z in sorted(r.z0 + (f.dz if f is not None else 0) - .3 for g, f in site["frames"].items() for r in site["rooms"][g]) if not low or z > low[-1] + 1.5]
    for r in [q for o in list(F.objects) if o.parent is None for q in (by_floor(o, low) if o.type == "MESH" and o.dimensions.z > 3.2 and not o.modifiers and o.data.users == 1 else [o])]:
        K = kids.get(r, []); n = plain(r.name); X = np.mean([o.matrix_world.translation for o in K] or [r.matrix_world.translation], axis=0); w = at(*r.matrix_world.translation) or at(*X); c = drawer(w[1], drawer(f"Furniture, {w[0].lower()}", D[1])) if w else drawer("Balconies and terraces", D[1])
        if r.type != "EMPTY":
            if r.type == "MESH" and not r.get("only") and r.location.length < 1e-6 and len(r.data.vertices): V = np.empty(len(r.data.vertices) * 3, np.float32); r.data.vertices.foreach_get("co", V); V = V.reshape(-1, 3); w = at(*(V[0] * [1, 1, 0] + [0, 0, V[:, 2].mean()])); c = drawer(f"Furniture, {w[0].lower()}", D[1]) if w and np.ptp(V, axis=0).max() > 3.2 else drawer(w[1], drawer(f"Furniture, {w[0].lower()}", D[1])) if w else c          # by one of its corners: the middle of a long piece may lie in another room
            move(r, D[2] if r.type == "LIGHT" else c); r.name = n; w and stock[w[0]].append(r); continue
        A = [o for o in K if made(o)]; B = [o for o in K if o not in A]
        if len(A) > 1 or A and B: j = bpy.data.objects.new(n, joined(n, A, r.matrix_world)); c.objects.link(j); j.matrix_world = r.matrix_world
        elif len(K) == 1 and K[0].type == "MESH": j = K[0]; m = j.matrix_world.copy(); j.parent = None; j.matrix_world = m; move(j, c); j.name = n; j.data.name = n; trash.append(r); w and stock[w[0]].append(j); continue
        else: j = r; move(r, c); r.name = n
        for o in B: m = o.matrix_world.copy(); o.parent = j; o.matrix_parent_inverse = mathutils.Matrix(); o.matrix_basis = j.matrix_world.inverted() @ m; move(o, D[2] if o.type == "LIGHT" else c); o.name = f"{n}, light" if o.type == "LIGHT" else f"{n}, part"
        if w: stock[w[0]] += [j, *B]
        if j is not r: trash += [o.data for o in A] + A + [r]
    bpy.data.batch_remove(trash); bpy.context.view_layer.update(); spread(stock, at, site, S, name, held)
    for k, c in (("garden", D[3]), ("land", D[4])):
        for o in list(bpy.data.collections[k].objects) if k in bpy.data.collections else (): move(o, c); o.name = plain(o.name)
    for o in bpy.data.objects:
        if o.type == "CAMERA": move(o, D[5]); o.data.name = o.name = o.name.replace("cam ", "", 1)
        elif o.type == "LIGHT" and "lamp" not in o: move(o, D[5]); o.name = plain(o.name)
        elif o.name.startswith("Light of the view"): move(o, D[5])
    for n in ("building", "lining", "furniture", "garden", "land"):
        c = bpy.data.collections.get(n)
        if c is not None and not c.all_objects: bpy.data.collections.remove(c)
    k = 0
    for c in bpy.data.collections:                               # what is copied many times (plants, blades, loops) lies in drawers of its own that are not in the scene
        if c.name.startswith("plant ") or c.name.endswith(" kinds"): k += 1; c.name = f"Source {k}, {plain(c.name.replace(' kinds', ''))}".replace("Source", "Source", 1)
    names = {"boards": "Floor boards", "render": "Outside render", "cloth": "Fabric", "photo": "Surface", "leaf": "Leaves", "veil": "Curtain", "yarn": "Wool", "glow": "Lamp glass"}
    for o in bpy.data.objects:                                   # numbers of the shop say nothing: the material of a sofa is called after the sofa
        for m in (q.material for q in o.material_slots):
            if m and not m.get("spec") and re.search(r'TRB|^"|\d{3,}|_export|vray', m.name): m.name = plain(o.name).split(",")[0] + (", leaves" if re.search("leaf|leaves|foliage", m.name, re.I) else ", material")
    for me in bpy.data.meshes:                                   # the car of the library wears labels of its maker: plain metal there
        for i, m in enumerate(me.materials):
            if m is None: me.materials[i] = stuff.make(dict(kind="lacquer", colour="#e7e7e7", gloss=.5))          # a slot the library left empty: Blender shows it in this grey
        for m in me.materials if me.name.split(".")[0] in ("sedan", "compact") else ():
            b = _skin(m.node_tree) if m and m.node_tree and m.name.startswith("Metal") else None
            if b and b.inputs["Base Color"].is_linked: m.node_tree.links.remove(b.inputs["Base Color"].links[0]); b.inputs["Base Color"].default_value = (.45, .45, .46, 1)
    for m in bpy.data.materials:
        if m.get("spec"): q = json.loads(m["spec"]); t = q.get("wood") or q.get("tex") or q.get("stone") or ""; m.name = " ".join(x for x in (names.get(q["kind"], q["kind"].capitalize()), re.sub(r"_?\d+$", "", t).replace("_", " "), str(q.get("dye") or q.get("to") or q.get("colour") or "")) if x)
    return world


# ------------------------------------------------------------------ size
def smaller(most=MOST, sky=SKY):
    """pictures at the size one can see, as .jpg where nothing is transparent; roughness and height as grey ones of half the size"""
    import cv2, glob, tempfile
    from PIL import Image
    sys.path += glob.glob(bpy.utils.resource_path("LOCAL") + "/python/lib/python3*/site-packages"); import OpenImageIO as oiio          # Blender as a Python module keeps it beside itself
    import hashlib
    a = b = 0; same = {}
    for im in list(bpy.data.images):                            # the same picture twice: once is enough
        if im.packed_file and (k := (hashlib.md5(bytes(im.packed_file.data)).hexdigest(), im.colorspace_settings.name, im.alpha_mode)) in same: im.user_remap(same[k]); bpy.data.images.remove(im)
        elif im.packed_file: same[k] = im
    for im in bpy.data.images:
        if im.source != "FILE" or not im.packed_file: continue
        d = bytes(im.packed_file.data); a += len(d); name = re.sub(r"_(\d)k(\.\w+)?$", "", os.path.splitext(im.name)[0]); new = None
        if im.file_format in ("HDR", "OPEN_EXR"):
            q = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_UNCHANGED)
            if q is not None:
                if q.shape[1] > sky: q = cv2.resize(q, (sky, sky * q.shape[0] // q.shape[1]), interpolation=cv2.INTER_AREA)
                with tempfile.TemporaryDirectory() as t: e = oiio.ImageSpec(q.shape[1], q.shape[0], 3, "half"); e.attribute("compression", "dwaa:45"); w = oiio.ImageOutput.create(f"{t}/a.exr"); w.open(f"{t}/a.exr", e); w.write_image(np.ascontiguousarray(q[..., 2::-1], np.float32)); w.close(); new, ext = open(f"{t}/a.exr", "rb").read(), "exr"
        else:
            q = Image.open(io.BytesIO(d))
            if q.mode in ("I;16", "I", "F"): q = Image.fromarray((np.clip(np.asarray(q).astype(float) / (65535 if q.mode != "F" else 1), 0, 1) * 255).astype(np.uint8))
            clear = "A" in q.getbands() and q.getchannel("A").getextrema()[0] < 250 or "transparency" in q.info; data = im.colorspace_settings.name == "Non-Color"; q = q.convert("RGBA" if clear else "RGB")
            t = np.asarray(q.resize((64, 64), Image.BILINEAR)).astype(int); grey = data and not clear and np.abs(t[..., 0] - t[..., 1]).max() < 6 and np.abs(t[..., 1] - t[..., 2]).max() < 6; n = most // 2 if data else most
            if max(q.size) > n: q = q.resize([max(1, round(s * n / max(q.size))) for s in q.size], Image.LANCZOS)
            f = io.BytesIO(); q.save(f, "PNG", optimize=True) if clear else (q.convert("L") if grey else q).save(f, "JPEG", quality=82 if data else 86, subsampling=0 if data else 2); new, ext = f.getvalue(), "png" if clear else "jpg"
        if new and len(new) < len(d): im.pack(data=new, data_len=len(new)); im.filepath_raw = f"//textures/{name}.{ext}"
        else: im.filepath_raw = f"//textures/{name}{os.path.splitext(im.filepath_raw)[1] or '.jpg'}"
        im.name = name; b += len(im.packed_file.data); im.buffers_free()          # Blender keeps every picture unpacked, 3 GB together
    say(f"{len(bpy.data.images)} pictures: {a / 1e6:.0f} -> {b / 1e6:.0f} MB")


def asks(m):
    """the maps and numbers of a mesh a material reads: (names, does it use the first map without saying so?)"""
    N, plain_ = set(), False
    for t in _trees(m.node_tree) if m and m.node_tree else ():
        for n in t.nodes:
            if n.type in ("UVMAP", "NORMAL_MAP"): N.add(n.uv_map); plain_ |= not n.uv_map
            elif n.type == "ATTRIBUTE": N.add(n.attribute_name)
            elif n.type == "VERTEX_COLOR": N.add(n.layer_name)
            elif n.type == "TEX_IMAGE": plain_ |= not n.inputs[0].is_linked
            elif n.type == "TEX_COORD": plain_ |= n.outputs["UV"].is_linked
    return N, plain_


def leaner(step=2.0 ** -14):
    """what nobody sees goes: numbers no material asks for, digits below 0.06 mm, corners a flat face shares with its neighbour stored twice, the same thing twice. The building keeps every digit"""
    import bmesh, hashlib
    with alone():                                               # the trees of the picture have half a million faces each: less than half of the leaves, a little larger, do the same
        for m in [m for m in bpy.data.meshes if len(m.polygons) > 150000 and green(m) and not (m.materials[0] and m.materials[0].get("spec"))]:
            q = lighter(m, .40 * len(m.polygons), True); q.name, n = m.name, len(m.polygons); m.user_remap(q); say(f"{m.name}: {n} -> {len(q.polygons)} faces"); bpy.data.meshes.remove(m)
    lock = {o.data for o in bpy.data.objects if o.get("part") is not None}; dots = {o.data for o in bpy.data.objects if any(x.type == "NODES" for x in o.modifiers)}; a = b = 0
    land = {o.data for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Neighbour")}
    for m in [m for m in bpy.data.meshes if len(m.polygons) > 25000 and m not in lock and m not in dots and not green(m)]:          # cars, beds, full shelves: a part of the faces does in every view
        q = lighter(m, 200000 if len(m.polygons) > 400000 else 90000 if m in land else 50000)
        if q is not m: a += len(m.polygons); b += len(q.polygons); q.name = m.name; m.user_remap(q); bpy.data.meshes.remove(m)
    say(f"big things: {a / 1e6:.1f} -> {b / 1e6:.1f} million faces"); need = {m: asks(m) for m in bpy.data.materials}; KEEP = {"position", ".edge_verts", ".corner_vert", ".corner_edge", "material_index", "sharp_face", "sharp_edge", "custom_normal"}; slots = collections.defaultdict(set); [slots[o.data].update(q.material for q in o.material_slots) for o in bpy.data.objects if o.type == "MESH"]; same = {}; gone = 0
    for m in list(bpy.data.meshes):
        if m in lock: continue
        N, first = set(), False
        for x in slots[m] | set(m.materials):
            if x: N |= need[x][0]; first |= need[x][1]
        if first: N |= {u.name for u in m.uv_layers if u.active_render}
        for a in [a.name for a in m.attributes if a.name not in KEEP | N and not (m in dots and a.name[0] != ".")]:
            try: m.attributes.remove(m.attributes[a])
            except (RuntimeError, KeyError, TypeError): pass
        n = len(m.polygons)
        if n > 5000 and len(m.vertices) == len(m.loops) and not m.has_custom_normals and m.name.startswith("neighbour"): b = bmesh.new(); b.from_mesh(m); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5); b.to_mesh(m); b.free(); m.polygons.foreach_set("use_smooth", np.zeros(len(m.polygons), bool))
        h = hashlib.md5(repr([x.name if x else "" for x in m.materials]).encode())
        for c, a, k, s in [(m.vertices, "co", 3, step)] + [(u.data, "uv", 2, 2.0 ** (-12 if u.name in ("m", "piece") else -13)) for u in m.uv_layers]: q = np.empty(len(c) * k, np.float32); c.foreach_get(a, q); q = np.round(q / s) * s; c.foreach_set(a, q); h.update(q.astype(np.float32).tobytes())
        for a in m.attributes if m in dots else ():
            if a.domain == "POINT" and a.data_type in ("FLOAT", "INT"): q = np.empty(len(m.vertices), np.float32); a.data.foreach_get("value", q); h.update(a.name.encode() + q.tobytes())
        q = np.empty(len(m.loops), np.int32); m.loops.foreach_get("vertex_index", q); h.update(q.tobytes()); k = h.hexdigest()
        if k in same: m.user_remap(same[k]); gone += 1
        else: same[k] = m
    bpy.data.batch_remove([m for m in bpy.data.meshes if not m.users]); say(f"{gone} shapes were there twice")


CREDIT = "Contains models of Amazon Berkeley Objects (CC BY 4.0), Poly Haven (CC0), BlenderKit (royalty free or CC0) and pictures of The Metropolitan Museum of Art (CC0)."
README = """READ ME

This is the finished building in one style, as in the pictures.
Made with Blender {ver}. Please open it with this version or a newer one.

MAKE A PICTURE
Every view is one frame of the timeline at the bottom.
1. Go to the frame of the view (list below).
2. Press F12.
Camera, sun, sky, lamps, exposure and white balance change with the frame.
"Render > Render Animation" makes all pictures one after the other.
Faster: Edit > Preferences > System > Cycles Render Devices: choose your graphics card, then Render Properties > Device: GPU.
A picture needs 16 GB of memory, better 32 (a graphics card: 16 GB).

{views}

CHANGE THE LIGHT OF A VIEW
Go to its frame. Render Properties > Color Management: Exposure (1 more = twice as bright), White Balance.
Change the value, then put the mouse on it and press I to keep it.
The object "Light of the view" (drawer 6) holds the strength of all lamps, their colour, and how bright the view through the windows is.
One kind of lamp: select it, Object Data Properties > Custom Properties > watt. Equal lamps change together.

WHAT IS WHERE
1 Building: the parts of the building by storey. They are exact: please do not move them.
2 Furniture: by storey and room.   3 Lamps: the light sources.   4 Garden   5 Surroundings   6 Cameras and light
To look into a floor from above: hide the storeys over it (the eye beside the drawer).

The number behind a view in the list is its exposure and its white balance.

{credit} Free for commercial use; keep this line with the file.
"""


def built(p, sty):
    """the scene made by a program of its own: what it took of the memory comes back"""
    f = f"{importlib.import_module(f'projects.{p}.model').OUT}/package/scenes/export_{sty}.blend"
    if subprocess.run([sys.executable, "-m", "dress.export", p, sty, "scene", f], cwd=ROOT).returncode: raise SystemExit(f"no scene for {p} {sty}")
    return f


def finished(p, sty, folder, src=None, raw=(), test=True):
    """<folder>/<p>_<sty>.blend from the packed scene `src` -> its path. raw: more folders with pictures of dress/shot.py, whose light is taken over"""
    from . import check
    t = time.time(); own = src is None; src = src or built(p, sty)
    while free() < 6.5: time.sleep(5)
    bpy.ops.wm.open_mainfile(filepath=src); sc = bpy.context.scene; views = json.loads(bpy.data.texts["views"].as_string()); F = found(p, sty, views, src, raw)
    timeline(views, F); say(f"timeline {time.time() - t:.0f} s"); world = order(p); bpy.data.orphans_purge(do_recursive=True); say(f"in order {time.time() - t:.0f} s, {peak():.1f} GB"); smaller(); say(f"smaller {time.time() - t:.0f} s, {peak():.1f} GB"); leaner(); say(f"leaner {time.time() - t:.0f} s, {peak():.1f} GB")
    for x in list(bpy.data.texts): bpy.data.texts.remove(x)
    L = [f"  frame {k:3d}   {n:28s} {l['exposure']:6.2f}   {l['white'][0]:6.0f} K" for k, (n, q) in enumerate(views.items(), 1) for l in (light_of(q, F.get(n, {})),)]; bpy.data.texts.new("READ ME").write(README.format(ver=".".join(map(str, bpy.app.version[:2])), views="\n".join(L), credit=CREDIT))
    r = sc.render; r.resolution_x, r.resolution_y, r.resolution_percentage = 2560, 1440, 100; r.filepath = "//pictures/"; r.image_settings.file_format = "PNG"; r.use_persistent_data = True; r.stamp_note_text = ""; sc.cycles.samples = 200; sc.cycles.use_denoising = sc.cycles.denoising_use_gpu = True; sc.cycles.device = "CPU"; sc.name = "Finished building"; sc.unit_settings.system = "METRIC"; sc.unit_settings.length_unit = "METERS"
    if test and check.locked(world): raise SystemExit("the building in the finished file is not the clay")
    own and os.remove(src); out = f"{folder}/{p}_{sty}.blend"; os.makedirs(folder, exist_ok=True); bpy.context.preferences.filepaths.save_version = 0; bpy.data.use_autopack = False; bpy.ops.wm.save_as_mainfile(filepath=out, compress=True); say(f"{out}: {os.path.getsize(out) / 1e6:.0f} MB, {len(views)} views, {len(bpy.data.objects)} objects, {time.time() - t:.0f} s, {peak():.1f} GB of memory"); return out


def scene(p, sty, f=None):
    """the scene for both files: every view that stands on the building as it is (floors from above are cut open, they have scenes of their own), and every room of every different floor furnished -> its path"""
    from . import check, render
    out = importlib.import_module(f"projects.{p}.model").OUT; f = f or f"{out}/package/scenes/export_{sty}.blend"; os.makedirs(os.path.dirname(f), exist_ok=True); t = time.time(); S, V, st, site = render.scene(p, sty, need=7, names=["cams"])
    try: from . import whole; S.FURNISHED = [k for q in whole.floors(site, S) for k in q.keys]
    except Exception as e: say("only the rooms with a picture are furnished:", type(e).__name__, e)
    render.settings(bpy.context.scene); render.views(S, V, list(V), st, site, sty); bpy.data.orphans_purge(do_recursive=True)
    if check.locked(site["world"]): raise SystemExit("the building in this scene is not the clay")
    bpy.ops.file.pack_all(); bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=f, compress=True); say(f"{f}: {len(V)} views, {os.path.getsize(f) / 1e6:.0f} MB, {time.time() - t:.0f} s, {peak():.1f} GB of memory"); return f


# ------------------------------------------------------------------ the .glb: every material as a small picture of itself
NONE = ("unseen", "air", "track")                                # surfaces only our own renderer understands
SEEN = dict(glass=("#dfe9e6", .09, .03), clear=("#ffffff", .15, .03), frosted=("#ffffff", .60, .35), water=("#66c3c2", .72, .04), tinted=(None, .55, .05))          # colour, how solid, roughness
DRAWN = ("boards", "tiles", "stone", "photo", "wood", "cloth", "veil", "cane", "weave", "render", "housewall", "print", "screen", "pane", "leaf")          # these need a picture, all others are one colour


def period(k):
    """after how many metres the pattern of a material repeats, along and up; how far a piece of its own is moved in it; mirrored at its edges (patterns without an end)?"""
    q = 2 ** .5; g = k["kind"]; s = k.get("scale", 1.0)
    if g == "boards" and k.get("lay") != "herringbone": l, w = k.get("long", 2.2), k.get("wide", .18); return (2 * l, max(6, round(2.4 / w)) * w), (0, 0), False
    if g == "boards" or k.get("lay") == "herringbone": w, l = (k.get("wide", .18), k.get("long", 2.2)) if g == "boards" else sorted(k["size"]); c = max(2, round(l / w)); return (max(1, round(2.0 / (c * w * q))) * c * w * q, max(3, round(2.0 / (w * q))) * w * q), (0, 0), False
    if g == "tiles" and k.get("lay") == "diagonal": n = max(2, round(1.8 / k["size"][0] / q)); return (n * k["size"][0] * q,) * 2, (0, 0), False
    if g == "tiles": w, h = k["size"]; return (2 * max(1, round(.9 / w)) * w, (6 * max(1, round(.32 / h)) if k.get("shift") else 2 * max(1, round(.9 / h))) * h), (0, 0), False
    if g in ("photo", "cloth", "wood", "veil"): su, sv = (v * s for v in stuff.A.haven(k.get("wood") or k.get("tex", "rough_linen"))["size"]); return (su, sv), (3.7, 2.9) if g == "wood" else (0, 0), False
    if g == "cane": w = k.get("wide", .011); return (12 * w, 12 * w), (0, 0), False
    if g == "weave": return (.144, .1296), (0, 0), True
    if g in ("print", "screen", "pane", "leaf"): return (1.0, 1.0), (0, 0), g == "leaf"
    return (3.0, 3.0), (7.0, 7.0) if g == "stone" else (0, 0), True


@contextlib.contextmanager
def repeating(P, lay):
    """boards and tiles whose choice of colours comes back after P metres, so that a picture of them has no seam. The joints stay where they are; boards start in every row at another place"""
    old = stuff.grid, stuff.herring; mod = lambda n, a, b: n.math("FLOORED_MODULO", a, b)
    def grid(n, u, v, w, h, shift=0.0, loose=False):
        row = n.floor(n.div(v, h)); r = row if lay == "diagonal" else mod(n, row, round(P[1] / h)); x = n.add(u, n.mul(n.frac(n.mul(r, .381966 if loose else shift)), w)); col = n.floor(n.div(x, w)); lx, ly = n.sub(x, n.mul(col, w)), n.sub(v, n.mul(row, h)); edge = n.low(n.low(lx, n.sub(w, lx)), n.low(ly, n.sub(h, ly))); N = 2 * round(P[0] / w / 2 ** .5)
        return (n.rand(mod(n, n.add(col, row), N), mod(n, n.sub(col, row), N)) if lay == "diagonal" else n.rand(r, mod(n, col, round(P[0] / w)))), lx, ly, edge
    def herring(n, u, v, w, l):
        k = max(2, round(l / w)); q = .70710678 / w; x, y = n.mul(n.add(u, v), q), n.mul(n.sub(v, u), q); i, j = n.floor(x), n.floor(y); fx, fy = n.sub(x, i), n.sub(y, j); m = n.floor(n.div(n.sub(i, j), 2 * k)); r = n.sub(n.sub(i, j), n.mul(m, 2 * k)); up = n.math("GREATER_THAN", r, k - .5); pick = lambda a, b: n.add(n.mul(n.sub(1.0, up), a), n.mul(up, b)); lx, ly = n.mul(pick(n.add(r, fx), n.add(n.sub(2 * k - 1, r), fy)), w), n.mul(pick(fy, fx), w); edge = n.low(n.low(lx, n.sub(k * w, lx)), n.low(ly, n.sub(w, ly)))
        a = n.mul(m, k); return n.rand(mod(n, pick(n.add(j, a), n.sub(i, a)), round(P[1] / w / 2 ** .5)), mod(n, m, round(P[0] / (k * w * 2 ** .5))), n.mul(up, 5.0)), lx, ly, edge
    stuff.grid, stuff.herring = grid, herring
    try: yield
    finally: stuff.grid, stuff.herring = old


def clear_of(t):
    """how solid a material is: (value or socket, turned round?)"""
    o = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output and n.inputs[0].is_linked), None); n = o.inputs[0].links[0].from_node if o else None; b = _skin(t)
    if n is not None and n.type == "MIX_SHADER":
        for i in (1, 2):
            if n.inputs[i].is_linked and n.inputs[i].links[0].from_node.type == "BSDF_TRANSPARENT": f = n.inputs[0]; return (f.links[0].from_socket if f.is_linked else f.default_value), i == 2
    if b is None: return 1.0, False
    a = b.inputs["Alpha"]; return (a.links[0].from_socket if a.is_linked else a.default_value), False


class Skin:
    """one material of the .glb: colour, roughness, metal, how solid, light, and its pictures. band: between which heights of a library model (its dyes ask for the height); far: size of the thing it is on"""
    def __init__(self, m, band=None):
        self.m, self.band, self.up, self.big = m, band, 0.0, 0.0; self.k = k = json.loads(m["spec"]) if m.get("spec") else None; self.pics = {}; self.colour, self.solid, self.rough, self.metal, self.light = (.8, .8, .8), 1.0, .5, 0.0, None; self.mirror = False; self.layer = None; self.scale, self.move = (1.0, 1.0), (0.0, 0.0); self.gone = bool(k) and k["kind"] in NONE; self.todo = {}
        if k: self.kit(k)
        else: self.library(m)

    def kit(self, k):
        g = k["kind"]; c = k.get("colour") or k.get("dye") or k.get("to") or k.get("tip") or k.get("old") or k.get("green") or k.get("light") or "#d8d4cb"; self.colour = stuff.rgb(c)[:3]; self.rough = float(np.clip(1 - k.get("gloss", dict(paint=.12, metal=.7, ceramic=.93, lacquer=.55, print=.2).get(g, .1)), .03, 1)); self.layer = "m"
        if g in SEEN: q, self.solid, self.rough = SEEN[g]; self.colour = stuff.rgb(q or c)[:3]
        elif g == "metal": self.metal = float(k.get("metal", 1.0))
        elif g == "mirror": self.colour, self.metal, self.rough = (.86, .88, .87), 1.0, .02
        elif g == "glow": self.colour = stuff.rgb(k.get("body", "#f3f0ea"))[:3]; self.light = (1.0, .84, .62)
        elif g == "paper": self.light = tuple(.25 * v for v in self.colour)
        elif g == "pages": self.colour = stuff.rgb("#e6dcc8")[:3]
        elif g == "ceramic" and "colour" not in k: self.colour = stuff.rgb("#f4f2ee")[:3]
        if g in DRAWN and not (g == "render" and k.get("weather", 1.0) == 0):
            self.P, mv, self.mirror = period(k); self.scale = 1 / self.P[0], 1 / self.P[1]; self.move = mv[0] / self.P[0], mv[1] / self.P[1]; self.todo = dict(color=1)
            if g in ("boards", "tiles", "photo", "cloth", "veil"): self.todo["normal"] = 1
            if g == "weave" and k.get("file"): self.layer = "rug"; self.P = (1.0, 1.0); self.scale, self.mirror = (1.0, 1.0), False
            if g == "leaf": self.big = .1
            if g == "cane": self.todo["alpha"] = 1
            if g == "veil": self.solid = 1 - k.get("open", 0.0)

    def library(self, m):
        b = _skin(m.node_tree) if m.node_tree else None; self.P = (1.0, 1.0)
        if b is None:                                          # a shader of its own: its first colour, and what its name says
            T = m.node_tree.nodes if m.node_tree else (); n = next((n for n in T if n.type.startswith("BSDF") and "Color" in n.inputs), None) or next((n for n in T if n.type == "GROUP" and any(i.type == "RGBA" for i in n.inputs)), None); is_ = lambda w: re.search(w, m.name, re.I); of = lambda w, d: next((float(i.default_value) for i in (n.inputs if n else ()) if i.type == "VALUE" and w in i.name.lower()), d)
            self.colour = (.015, .015, .016) if is_("black|rubber|dark") else tuple(next(i for i in n.inputs if i.type == "RGBA").default_value[:3]) if n else (.5, .5, .5); self.rough = float(np.clip(of("rough", .4), .05, 1)); self.metal = float(bool(is_("chrome|steel|metal|rim|nickel|alumin") or n and n.type in ("BSDF_GLOSSY", "BSDF_METALLIC")))
            if is_("glass|windshield|sunroof|window") or n and n.type in ("BSDF_GLASS", "BSDF_REFRACTION", "BSDF_TRANSPARENT"): self.solid, self.rough, self.metal = .55 if is_("wind|sun|dark") else .25, .03, 0.0; self.colour = (.03, .035, .035) if is_("wind|sun|dark") else self.colour
            return
        i = b.inputs; self.colour, self.rough, self.metal = tuple(i["Base Color"].default_value[:3]), i["Roughness"].default_value, i["Metallic"].default_value
        if i["Transmission Weight"].default_value > .4 and not i["Transmission Weight"].is_linked: self.solid = .3; return
        if i["Base Color"].is_linked: self.todo["color"] = 1
        if i["Roughness"].is_linked or i["Metallic"].is_linked: self.todo["orm"] = 1
        if any(n.type == "NORMAL_MAP" for n in m.node_tree.nodes) and i["Normal"].is_linked: self.todo["normal"] = 1
        a, _ = clear_of(m.node_tree)
        if not isinstance(a, float): self.todo["alpha"] = 1
        else: self.solid = a if not _ else 1 - a

    def tree(self):
        """a copy of the material to be photographed"""
        if self.k is None: m = self.m.copy(); return m
        k = self.k
        if k["kind"] == "weave" and k.get("file"): k = dict(kind="print", file=k["file"], gloss=.05)
        k = {a: b for a, b in k.items() if a != "crease"}; k = dict(k, weather=.6 * k.get("weather", 1.0)) if k["kind"] == "render" else k          # creases and rain do not repeat after a hand
        m = bpy.data.materials.new("photo"); m.use_nodes = True
        with repeating(self.P, k.get("lay")): stuff.KINDS[k["kind"]](stuff.Net(m.node_tree), k)
        if k is not self.k and self.k["kind"] == "weave": b = _skin(m.node_tree); n = stuff.Net.__new__(stuff.Net); n.t = m.node_tree; s = b.inputs["Base Color"]; n.t.links.new(n.tone(s.links[0].from_socket, self.k.get("sat", 1.0), self.k.get("val", 1.0)), s)
        return m


def photograph(skins, batch=10):
    """takes the pictures: a square of each material, as large as its pattern repeats, colour, roughness, relief and holes one after the other"""
    from PIL import Image
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.use_adaptive_sampling = False; sc.cycles.max_bounces = 0; sc.cycles.device = "CPU"; sc.cycles.use_denoising = False; sc.render.bake.margin = 0; S = [s for s in skins if s.todo]
    size = lambda s, what: {True: 1024, False: 512}[s.big > .30 or s.k is not None and s.k["kind"] in ("boards", "tiles", "photo")] // (1 if what in ("color", "alpha") else 2) if s.big > .10 else 256
    for i in range(0, len(S), batch):
        B = S[i:i + batch]; M = [s.tree() for s in B]; end = []
        for m in M: [m.node_tree.nodes.remove(n) for n in list(m.node_tree.nodes) if n.type == "BEVEL"]; o = next(n for n in m.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output); end.append((o, o.inputs[0].links[0].from_socket, _skin(m.node_tree), clear_of(m.node_tree)))
        for what in ("color", "orm", "alpha", "normal"):
            J = [(s, m, e) for s, m, e in zip(B, M, end) if what in s.todo and e[2] is not None]
            if not J: continue
            layers = sorted({n.uv_map for _, m, _ in J for t in _trees(m.node_tree) for n in t.nodes if n.type in ("UVMAP", "NORMAL_MAP") and n.uv_map} | {"m", "piece"}); me = bpy.data.meshes.new("photo"); V, U, one = [], [], np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
            for j, (s, m, e) in enumerate(J):
                V += [(x * s.P[0] + 12 * j, y * s.P[1], 0) for x, y in one]; U.append(one * s.P); me.materials.append(m); t = m.node_tree; n = t.nodes.new("ShaderNodeTexImage"); w = size(s, what); n.image = bpy.data.images.new(f"photo {j}", w, w, alpha=False); n.image.colorspace_settings.name = "sRGB" if what == "color" else "Non-Color"; n.name = "film"
                if what != "normal":
                    b = e[2]; E = t.nodes.new("ShaderNodeEmission"); of = lambda q: q.links[0].from_socket if q.is_linked else None; c = b.inputs["Base Color"]; N = stuff.Net.__new__(stuff.Net); N.t = t
                    if what == "color": a = of(c); t.links.new(a, E.inputs[0]) if a else setattr(E.inputs[0], "default_value", c.default_value)
                    elif what == "orm": q = t.nodes.new("ShaderNodeCombineColor"); q.inputs[0].default_value = 1.0; [N.put(q, z, of(b.inputs[x]) or b.inputs[x].default_value) for z, x in ((1, "Roughness"), (2, "Metallic"))]; t.links.new(q.outputs[0], E.inputs[0])
                    else: a, turned = e[3]; t.links.new(N.sub(1.0, a) if turned else a, E.inputs[0])
                    t.links.new(E.outputs[0], e[0].inputs[0])
                else: t.links.new(e[1], e[0].inputs[0])
                t.nodes.active = n; [setattr(q, "select", q == n) for q in t.nodes]
            me.from_pydata(V, [], [tuple(range(4 * j, 4 * j + 4)) for j in range(len(J))]); me.polygons.foreach_set("material_index", np.arange(len(J), dtype=np.int32))
            for q in layers: me.uv_layers.new(name=q).data.foreach_set("uv", (np.vstack(U) if q == "m" else np.zeros((4 * len(J), 2)) if q == "piece" else np.tile(one, (len(J), 1))).astype(np.float32).ravel())
            film = me.uv_layers.new(name="film"); film.data.foreach_set("uv", np.tile(one, (len(J), 1)).astype(np.float32).ravel()); me.uv_layers.active = film; film.active_render = True; me.attributes.new("up", "FLOAT", "POINT").data.foreach_set("value", np.repeat([s.up for s, _, _ in J], 4).astype(np.float32)); me.update()
            o = bpy.data.objects.new("photo", me); sc.collection.objects.link(o); o.location.z = 40; vl = sc.view_layers[0]; vl.objects.active = o; o.select_set(True); sc.cycles.samples = dict(color=2, normal=4).get(what, 1); bpy.ops.object.bake(type="NORMAL" if what == "normal" else "EMIT", use_clear=True, margin=0)
            for s, m, e in J:
                n = m.node_tree.nodes["film"]; w = n.image.size[0]; p = np.empty(w * w * 4, np.float32); n.image.pixels.foreach_get(p); s.pics[what] = (np.clip(p.reshape(w, w, 4)[::-1, :, :3], 0, 1) * 255 + .5).astype(np.uint8); q = n.image; m.node_tree.nodes.remove(n); bpy.data.images.remove(q)
            bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
        for m in M: bpy.data.materials.remove(m)
        for q in [q for q in bpy.data.images if not q.users]: bpy.data.images.remove(q)
    for s in S:                                                 # what is one colour needs no picture; what has holes keeps them in its colour picture
        c = s.pics.get("color"); a = s.pics.pop("alpha", None)
        if a is not None and a.min() > 250: a = None
        if c is not None and a is None and np.ptp(c.reshape(-1, 3), axis=0).max() < 6: v = np.median(c.reshape(-1, 3), axis=0) / 255; s.colour = tuple(np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)); del s.pics["color"]; c = None
        if a is not None: c = c if c is not None else np.tile((np.array([v * 12.92 if v < .0031308 else 1.055 * v ** (1 / 2.4) - .055 for v in s.colour]) * 255).astype(np.uint8), a.shape[:2] + (1,)); s.pics["color"] = np.dstack([c, a[..., 0]])
        n = s.pics.get("normal")
        if n is not None and np.abs(n[..., :2].astype(int) - 128).mean() < 1.2: del s.pics["normal"]
        for w, p in s.pics.items(): f = io.BytesIO(); Image.fromarray(p).save(f, "PNG", optimize=True) if p.shape[2] == 4 else Image.fromarray(p).save(f, "JPEG", quality=86 if w == "color" else 82); s.pics[w] = f.getvalue(), "image/png" if p.shape[2] == 4 else "image/jpeg"


def _trees(t):
    """a node tree and the groups in it"""
    out = [t]
    for n in t.nodes:
        if n.type == "GROUP" and n.node_tree and n.node_tree not in out: out += [q for q in _trees(n.node_tree) if q not in out]
    return out


# ------------------------------------------------------------------ the .glb: shapes
def heights(m):
    """the heights at which the dye of a library model changes its colour"""
    if m is None or m.get("spec") or not m.node_tree: return []
    return sorted({round(q.default_value, 4) for n in m.node_tree.nodes if n.type == "ATTRIBUTE" and n.attribute_name == "up" for l in n.outputs[2].links if l.to_node.type == "MATH" and l.to_node.operation in ("GREATER_THAN", "LESS_THAN") for q in l.to_node.inputs[:2] if not q.is_linked})


green = lambda me: bool(re.search("tree|maple|shrub", me.name, re.I)) or any(m and ('"leaf"' in (m.get("spec") or "") or re.search("leaf|leaves|foliage", m.name, re.I)) for m in me.materials)


@contextlib.contextmanager
def alone():
    """an empty scene to work in: every step in the full one would wait for all of it"""
    w = bpy.context.window; old = w.scene; new = bpy.data.scenes.new("alone"); w.scene = new
    try: yield new
    finally: w.scene = old; bpy.data.scenes.remove(new)


def lighter(me, most, leaves=False):
    """the same shape with fewer triangles. Leaves: some of them, each a little larger; all else: neighbouring faces melt together"""
    me.calc_loop_triangles(); n = len(me.loop_triangles)
    if n <= most: return me
    q = me.copy(); f = most / n
    if leaves:
        import bmesh
        from .build import pieces
        F = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", F); own = pieces(np.zeros((len(me.vertices), 3)), F.reshape(-1, 3)); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); at = np.zeros(len(v), int); at[F.reshape(-1, 3)] = own[:, None]; c = np.bincount(own); small = c < 60; k = max(f, .02) if not small.any() else float(np.clip((most - c[~small].sum() * f) / max(c[small].sum(), 1), .04, 1)); r = np.random.default_rng(1).random(len(c)); drop = small & (r > k); mid = np.stack([np.bincount(at, v[:, i], len(c)) for i in range(3)], 1) / np.maximum(np.bincount(at, minlength=len(c)), 1)[:, None]
        s = np.where(small, min(k ** -.5, 2.4), 1.0)[at][:, None]; q.vertices.foreach_set("co", (mid[at] + (v - mid[at]) * s).astype(np.float32).ravel()); b = bmesh.new(); b.from_mesh(q); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[int(i)] for i in np.nonzero(drop[at])[0]], context="VERTS"); b.to_mesh(q); b.free(); q.calc_loop_triangles(); n = len(q.loop_triangles)
        if n <= 1.3 * most: return q
        f = most / n
    sc = bpy.context.scene; o = bpy.data.objects.new("less", q); sc.collection.objects.link(o); m = o.modifiers.new("less", "DECIMATE"); m.ratio = f; m.use_collapse_triangulate = True; d = bpy.context.evaluated_depsgraph_get(); r = bpy.data.meshes.new_from_object(o.evaluated_get(d), preserve_all_data_layers=True, depsgraph=d); bpy.data.objects.remove(o); bpy.data.meshes.remove(q); return r


Y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])          # z up -> y up


def shape(me, mats, skins, big=0.0):
    """the triangles of a mesh, one part per material: corners that share place, direction and map are one"""
    me.calc_loop_triangles(); n = len(me.loop_triangles); g = lambda c, a, k, t: (lambda q: (c.foreach_get(a, q), q)[1])(np.empty(k, t)); L = g(me.loop_triangles, "loops", n * 3, np.int32).reshape(-1, 3); W = g(me.loop_triangles, "vertices", n * 3, np.int32).reshape(-1, 3); I = g(me.loop_triangles, "material_index", n, np.int32); V = g(me.vertices, "co", len(me.vertices) * 3, np.float32).reshape(-1, 3); N = g(me.corner_normals, "vector", len(me.loops) * 3, np.float32).reshape(-1, 3); out = []; uv = {}
    def lay(name):
        if name not in uv: uv[name] = g(me.uv_layers[name].data, "uv", len(me.loops) * 2, np.float32).reshape(-1, 2) if name in me.uv_layers else None
        return uv[name]
    I = np.clip(I, 0, max(len(mats) - 1, 0))
    for i in np.unique(I):
        m = mats[i] if len(mats) else None
        if m is None: continue
        f = I == i; H = heights(m); band = np.searchsorted(H, g(me.attributes["up"].data, "value", len(V), np.float32)[W[f]].mean(1)) if H and "up" in me.attributes else np.zeros(f.sum(), int)
        for b in np.unique(band):
            s = skins.setdefault((m.name, int(b)), None) or skins.__setitem__((m.name, int(b)), Skin(m, int(b))) or skins[m.name, int(b)]
            if s.gone: continue
            if H: e = [H[0] - .05, *H, H[-1] + .3]; s.up = (e[b] + e[b + 1]) / 2
            s.big = max(s.big, big); l, w = L[f][band == b], W[f][band == b]; p, q = V[w].reshape(-1, 3), N[l].reshape(-1, 3); t = None
            if s.todo:
                if s.layer is None: name = next((x.uv_map for y in _trees(m.node_tree) for x in y.nodes if x.type == "UVMAP" and x.uv_map in me.uv_layers), None); s.layer = name or (next((x.name for x in me.uv_layers if x.active_render), None) or "")
                if s.layer == "rug": a, c = sorted(s.k["size"], reverse=True); x, y = (p[:, 1], -p[:, 0]) if s.k.get("turn") else (p[:, 0], p[:, 1]); t = np.c_[x / a + .5, y / c + .5]
                else:
                    t = lay(s.layer) if s.layer in me.uv_layers else lay(next((x.name for x in me.uv_layers if x.active_render), "")) if len(me.uv_layers) else None; t = np.zeros((len(p), 2), np.float32) if t is None else t[l].reshape(-1, 2) * s.scale
                    if any(s.move) and lay("piece") is not None: t = t + lay("piece")[l].reshape(-1, 2) * s.move
                t = np.c_[t[:, 0], 1 - t[:, 1]].astype(np.float32)
            K = np.hstack([np.round(p * 2e4), np.round(q * 120)] + ([np.round(t * 4096)] if t is not None else [])).astype(np.int64); h = (K * np.random.default_rng(5).integers(1, 2 ** 62, K.shape[1]) | 0).sum(1); _, first, inv = np.unique(h, return_index=True, return_inverse=True); idx = inv.reshape(-1, 3); idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])]
            if len(idx): out.append(((m.name, int(b)), p[first] @ Y[:3, :3].T, q[first] @ Y[:3, :3].T, None if t is None else t[first], idx))
    return out


FAR = ("Neighbour", "Hills", "Air", "Country", "Land around", "Far", "Ways", "Kerbs of the ways", "Lines of the ways", "Wheel tracks", "Manhole", "Frame of a manhole")


def glb(blend, out, most=2.4e6, seen=4e6):
    """<out> from the finished .blend: the building as it is, everything else lighter, about `most` triangles in the file; what stands there several times counts for `seen`"""
    import bmesh
    from . import garden, slope, things          # they bring kinds of surfaces of their own
    t0 = time.time()
    while free() < 6.5: time.sleep(5)
    bpy.ops.wm.open_mainfile(filepath=blend); sc = bpy.context.scene; bpy.context.view_layer.update(); B = np.array([o.matrix_world @ mathutils.Vector(q) for o in bpy.data.objects if o.get("part") is not None and o.type == "MESH" and o.get("kind") != "ground" for q in o.bound_box]); lo, hi = B.min(0) - 25, B.max(0) + 25; J = []          # J: (path in the file, name, mesh, materials, matrix, size, leaves)
    def take(o, M, path):
        if o.type == "EMPTY" and o.instance_type == "COLLECTION" and o.instance_collection:
            for q in o.instance_collection.all_objects: take(q, M @ mathutils.Matrix.Translation(-o.instance_collection.instance_offset) @ q.matrix_world, path)
            return
        if o.type != "MESH": return
        s = next((m for m in o.modifiers if m.type == "NODES"), None)
        if s:                                                   # plants set out one by one come along; lawns, piles and loops of towels do not
            me = o.data; n = len(me.vertices); c = next(x.inputs["Collection"].default_value for x in s.node_group.nodes if x.type == "COLLECTION_INFO")
            if n > 400 or re.search("grass|lawn|pile|terry", o.name, re.I): return
            K = sorted(c.objects, key=lambda q: q.name); a = {k: [v.value for v in me.attributes[k].data] for k in ("turn", "size", "tilt", "which")}
            for i, v in enumerate(me.vertices): take(K[a["which"][i] % len(K)], M @ mathutils.Matrix.Translation(v.co) @ mathutils.Euler((a["tilt"][i], 0, a["turn"][i])).to_matrix().to_4x4() @ mathutils.Matrix.Scale(a["size"][i], 4), path)
            return
        if not len(o.data.polygons): return
        J.append((path, o.name, o.data, tuple(q.material for q in o.material_slots), M, max((M.to_3x3() @ mathutils.Vector(e)).length for e in ((o.bound_box[6][0] - o.bound_box[0][0], 0, 0), (0, o.bound_box[6][1] - o.bound_box[0][1], 0), (0, 0, o.bound_box[6][2] - o.bound_box[0][2]))), o.get("part") is not None))
    def walk(c, path):
        for o in sorted(c.objects, key=lambda o: o.name):
            if path[0].startswith("5"):                          # of the land around only the ground beside the house, cut off at the same line
                if o.type != "MESH" or o.modifiers or o.name.startswith(FAR): continue
                b = bmesh.new(); b.from_mesh(o.data); b.transform(o.matrix_world)
                for i, at_, n in ((0, lo[0], -1), (0, hi[0], 1), (1, lo[1], -1), (1, hi[1], 1)): p, d = [0, 0, 0], [0, 0, 0]; p[i], d[i] = at_, n; bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=p, plane_no=d, clear_outer=True)
                q = o.copy(); q.data = o.data.copy(); q.name = o.name; b.to_mesh(q.data); b.free(); take(q, mathutils.Matrix(), path); continue
            take(o, o.matrix_world, path)
        for q in c.children: walk(q, path + [q.name])
    for c in sc.collection.children:
        if c.name[0] in "1245": walk(c, [c.name])
    count = {}; size = {}; fix = set(); used = collections.Counter()
    for _, _, me, _, _, big, part in J:
        if me not in count: me.calc_loop_triangles(); count[me] = len(me.loop_triangles)
        size[me] = max(size.get(me, 0), big); used[me] += 1
        if part: fix.add(me)
    cap = lambda me, f: 1e12 if me in fix else f * (600 + 9000 * min(size[me], 1.6) + (30000 if size[me] > 3.4 else 0)); total = lambda f, n=1: sum(min(count[m], cap(m, f)) * (n and 1 or used[m]) for m in count); f = 1.0
    while (total(f) > most or total(f, 0) > seen) and f > .3: f *= .85
    say(f"{len(J)} things, {len(count)} shapes, {sum(count.values()) / 1e6:.1f} -> {total(f) / 1e6:.2f} million triangles, caps at {f:.2f}")
    skins, shapes, same, nodes, made = {}, [], {}, [], {}
    with alone():
        for path, name, me, mats, M, big, part in J:
            k = me.name, tuple(m.name if m else "" for m in mats)
            if k not in made:
                q = me if me in fix else lighter(me, cap(me, f), green(me)); s = shape(q, mats, skins, size[me]); h = hash(tuple((a, p.tobytes(), i.tobytes()) for a, p, _, _, i in s))
                if q is not me: bpy.data.meshes.remove(q)
                if h not in same: same[h] = len(shapes); shapes.append((name, s))
                made[k] = same[h]
            if shapes[made[k]][1]: nodes.append((path, name, made[k], Y @ np.array(M) @ np.linalg.inv(Y)))
    t1 = time.time(); used_ = {a for _, s in shapes for a, *_ in s}; skins = {k: s for k, s in skins.items() if k in used_}
    with alone(): photograph(list(skins.values()))
    say(f"{len(skins)} materials, {sum(len(q[0]) for s in skins.values() for q in s.pics.values()) / 1e6:.0f} MB of pictures, {time.time() - t1:.0f} s")
    write(out, shapes, nodes, skins, [o for o in bpy.data.objects if o.type == "CAMERA"]); say(f"{out}: {os.path.getsize(out) / 1e6:.0f} MB, {sum(len(i) for _, s in shapes for *_, i in s) / 1e6:.2f} million triangles in the file, {sum(len(i) for _, _, k, _ in nodes for *_, i in shapes[k][1]) / 1e6:.2f} on the screen, {time.time() - t0:.0f} s, {peak():.1f} GB of memory"); return out


def write(out, shapes, nodes, skins, cams):
    """the file itself: numbers and pictures one after the other, and a table of contents (glTF 2.0)"""
    import struct
    bin_ = bytearray(); j = dict(asset=dict(version="2.0", generator="dress", copyright=CREDIT), scene=0, buffers=[{}], bufferViews=[], accessors=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=w, wrapT=w) for w in (10497, 33648)], textures=[], materials=[], meshes=[], nodes=[], cameras=[]); mat, pic, like = {}, {}, {}
    def view(b, target=None): bin_.extend(b"\0" * (-len(bin_) % 4)); j["bufferViews"].append(dict(buffer=0, byteOffset=len(bin_), byteLength=len(b), **({"target": target} if target else {}))); bin_.extend(b); return len(j["bufferViews"]) - 1
    def numbers(a, kind, of, target, box=False): j["accessors"].append(dict(bufferView=view(a.tobytes(), target), componentType=of, count=len(a) if a.ndim > 1 else a.size, type=kind, **(dict(min=a.min(0).tolist(), max=a.max(0).tolist()) if box else {}))); return len(j["accessors"]) - 1
    def picture(q, mirror):
        k = hash(q[0]), mirror
        if k not in pic: j["images"].append(dict(bufferView=view(q[0]), mimeType=q[1])); j["textures"].append(dict(source=len(j["images"]) - 1, sampler=int(mirror))); pic[k] = len(j["textures"]) - 1
        return dict(index=pic[k])
    for k, s in skins.items():
        c = s.pics.get("color"); r = dict(baseColorFactor=[*((1.0, 1.0, 1.0) if c else map(float, s.colour)), float(s.solid)], roughnessFactor=float(s.rough), metallicFactor=float(s.metal)); m = dict(name=s.m.name, pbrMetallicRoughness=r, doubleSided=True)
        if c: r["baseColorTexture"] = picture(c, s.mirror)
        if "orm" in s.pics: r["metallicRoughnessTexture"] = picture(s.pics["orm"], s.mirror); r["roughnessFactor"] = r["metallicFactor"] = 1.0
        if "normal" in s.pics: m["normalTexture"] = picture(s.pics["normal"], s.mirror)
        if s.solid < .97: m["alphaMode"] = "BLEND"
        elif c and c[1] == "image/png": m.update(alphaMode="MASK", alphaCutoff=.4)
        if s.light: m["emissiveFactor"] = [float(min(1, v)) for v in s.light]
        t = json.dumps({a: b for a, b in m.items() if a != "name"}); mat[k] = like.setdefault(t, len(j["materials"])); mat[k] == len(j["materials"]) and j["materials"].append(m)          # equal ones are one
    for name, s in shapes:
        P = []
        for k, p, n, t, i in s:
            a = dict(POSITION=numbers(p.astype(np.float32), "VEC3", 5126, 34962, True), NORMAL=numbers((n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]).astype(np.float32), "VEC3", 5126, 34962))
            if t is not None: a["TEXCOORD_0"] = numbers(t.astype(np.float32), "VEC2", 5126, 34962)
            P.append(dict(attributes=a, indices=numbers(i.astype(np.uint16 if len(p) < 65535 else np.uint32).ravel(), "SCALAR", 5123 if len(p) < 65535 else 5125, 34963), material=mat[k]))
        j["meshes"].append(dict(name=name, primitives=P or []))
    top = dict(name="Finished building", children=[]); j["nodes"].append(top); at = {(): top}
    def drawer_(path):
        if path not in at: up = drawer_(path[:-1]); at[path] = dict(name=re.sub(r"^\d ", "", path[-1]), children=[]); j["nodes"].append(at[path]); up["children"].append(len(j["nodes"]) - 1)
        return at[path]
    for path, name, k, M in nodes: d = drawer_(tuple(path)); n = dict(name=name, mesh=k); np.allclose(M, np.eye(4)) or n.update(matrix=[float(v) for v in M.T.ravel()]); j["nodes"].append(n); d["children"].append(len(j["nodes"]) - 1)
    for o in cams: d = drawer_(("6 Cameras",)); c = o.data; w = 2 * math.atan(c.sensor_width / 2 / c.lens); j["cameras"].append(dict(type="perspective", name=o.name, perspective=dict(aspectRatio=16 / 9, yfov=2 * math.atan(math.tan(w / 2) * 9 / 16), znear=max(.03, float(c.clip_start)), zfar=1000))); M = Y @ np.array(o.matrix_world); j["nodes"].append(dict(name=f"View {o.name}", camera=len(j["cameras"]) - 1, matrix=[float(v) for v in M.T.ravel()])); d["children"].append(len(j["nodes"]) - 1)
    j["scenes"] = [dict(name="Finished building", nodes=[0])]; j = {k: v for k, v in j.items() if v != []}; bin_.extend(b"\0" * (-len(bin_) % 4)); j["buffers"] = [dict(byteLength=len(bin_))]; t = json.dumps(j, separators=(",", ":")).encode(); t += b" " * (-len(t) % 4)
    with open(out, "wb") as f: f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(bin_)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(bin_), 0x004E4942)); f.write(bin_)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[2] == "scene": scene(*a[:2], *a[3:]); sys.exit()
    what = [q for q in a[3:] if q in ("blend", "glb")] or ["blend", "glb"]; src = next((q for q in a[3:] if q.endswith(".blend")), None); raw = [q for q in a[3:] if os.path.isdir(q)]
    if "blend" in what: finished(a[0], a[1], a[2], src, raw)
    if "blend" in what and "glb" in what: sys.exit(subprocess.run([sys.executable, "-m", "dress.export", *a[:3], "glb"], cwd=ROOT).returncode)          # a program of its own: the memory comes back
    if "glb" in what: glb(f"{a[2]}/{a[0]}_{a[1]}.blend", f"{a[2]}/{a[0]}_{a[1]}.glb")
