"""One scene per project and style, with all its cameras.
    python3 -m dress.render <project> <style> <view> [width] [samples]      a small picture here
    python3 -m dress.render <project> <style> pack                          the scene for the GPU, one file, after the lock test
    python3 -m dress.render <project> <style> pack cams <file>              the same with all cameras that dress/cams.py found; one of its names or more instead of "cams" gives these"""
from __future__ import annotations
import importlib, math, os, sys, time
import numpy as np
import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def style(name):
    import yaml
    return yaml.safe_load(open(f"{ROOT}/styles/{name}.yaml"))


def settings(sc, samples=128, gpu=False):
    from . import look; look.lend()
    sc.render.engine = "CYCLES"; c = sc.cycles; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = .012; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"; c.denoising_prefilter = "ACCURATE"
    c.max_bounces = 14; c.diffuse_bounces = 7; c.glossy_bounces = 6; c.transmission_bounces = 12; c.transparent_max_bounces = 48; c.volume_bounces = 0; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 6; c.sample_clamp_direct = 0; c.blur_glossy = .4; c.use_light_tree = True
    sc.render.use_persistent_data = True; sc.render.image_settings.file_format = "PNG"; sc.render.film_transparent = False; c.pixel_filter_type = "BLACKMAN_HARRIS"; c.filter_width = 1.4
    if gpu:
        p = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA"):
            try: p.compute_device_type = t; p.get_devices(); break
            except TypeError: continue
        for d in p.devices: d.use = d.type != "CPU"
        c.device = "GPU"
    else: c.device = "CPU"


def scene(project, sty, need=6.0, names=None):
    """the building in one style. A scene takes 4 to 7 GB: it waits until the others on this machine leave so much (DRESS_ROOM: another number). names: when these are views of dress/cams.py, its cameras are taken instead of those of views.py"""
    from . import build, cams, whole
    own = names and cams.knows(project, names) and cams.cameras(project)
    while int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6 < min(need, float(os.environ.get("DRESS_ROOM", need))): time.sleep(5)
    bpy.ops.wm.read_factory_settings(use_empty=True); S = importlib.import_module(f"projects.{project}.scene"); V = own or importlib.import_module(f"projects.{project}.views").VIEWS; st = style(sty); site = S.site(); own and whole.uses(site, S); t = time.time(); build.Lock(site, st).add(); print(f"  building {time.time() - t:.0f} s", flush=True)
    return S, V, st, site


def views(S, V, names, st, site, sty):
    """cameras, skies, garden and rooms for the wanted views, in one scene"""
    import json
    from . import cams, furnish, light, whole
    sc = bpy.context.scene; note = {}; suns = {}; W = set()
    for n in names:
        v = V[n]; az, el = light.sun_at(S.LAT, v.get("day", 172), v["hour"]); k = f"{v.get('day', 172)}_{v['hour']}"
        if k not in suns: old = set(bpy.data.objects); w = light.sky(az, el, S.NORTH, clouds=v.get("clouds", .8), haze=v.get("haze", 1.3), back=v.get("back", getattr(S, "BACK", None))); w.name = "sky " + k; w.use_fake_user = True; suns[k] = (w.name, [o for o in bpy.data.objects if o not in old], [])
        suns[k][2].append(n); c = light.camera(v["eye"], v["to"], v.get("lens", 24), v.get("shift", 0), stop=v.get("stop"), focus=v.get("focus"), level=v.get("level", True), ratio=v.get("ratio", 9 / 16)); c.name = f"cam {n}"; c.data.clip_start = v.get("clip", .03); note[n] = dict(world=suns[k][0], ev=v.get("ev", 0), white=v.get("white"), look=v.get("look", "AgX - Medium High Contrast"), lamps=v.get("lamps", False), ratio=v.get("ratio", 9 / 16), nd=v.get("nd", .42 if v.get("room") else 1.0), held="nd" in v, inside=bool(v.get("room")), more=v.get("more", 1), meter=v.get("meter", v["hour"] < 19.2 and v["hour"] > 5), bright=v.get("bright", 0), dim=v.get("dim", 1.0 if v.get("room") else 4.0 if v["hour"] < 19.2 else 1.0), inner=1.0 if v["hour"] < 19.2 else st["decor"].get("dusk", 1.0), sun=v.get("sun", .27 if v.get("room") else 1.0))
    for w, obs, who in suns.values():
        for o in obs:
            o["only"] = ",".join(who)
            if o.type == "LIGHT": o["full"] = o.data.energy
    from . import garden as G
    G.around(S.garden(), [dict(V[n], name=n) for n in names], list(V.values())); rooms = sorted({r for n in names for r in (V[n].get("room") or "all").split(",")}); F = furnish.Furnish(site, S.MAIN, whole.items(S, site) if isinstance(V, cams.Views) else S.layout(site), st); isinstance(V, cams.Views) and cams.keep_free(F, V); F.run(None if "all" in rooms and not hasattr(S, "FURNISHED") else [r for r in rooms if r != "all"] + (list(S.FURNISHED) if "all" in rooms else []))
    if "all" in rooms:                                          # who looks from outside sees every window of every house
        if hasattr(S, "FURNISHED"): F.curtains_only(set(rooms) | set(S.FURNISHED), [n for n in names if not V[n].get("room")] or ["none"])
        for g in site["frames"]:
            if g != S.MAIN: furnish.Furnish(site, g, [], st, seed=2).curtains_only()
    if hasattr(S, "outside") and not getattr(F, "aired", False): S.outside(F)          # a whole building has it already (dress/whole.py open_air)
    if st["decor"].get("evening") and any(V[n]["hour"] > 19.2 for n in names): F.evening(st["decor"]["evening"])
    from . import check
    late = ",".join(n for n in names if not V[n].get("room") and not 5 < V[n]["hour"] < 19.2) or "none"; [o.__setitem__("only", late) for o in bpy.data.objects if o.get("evening")]
    check.clashes(F); isinstance(V, cams.Views) and cams.before(F, V, names)
    for o in bpy.data.objects:
        if o.type == "LIGHT" and "lamp" in o: o["watt"] = o.data.energy
    for m in bpy.data.materials:
        for n in m.node_tree.nodes if m.node_tree else ():
            if n.type == "EMISSION" and m.get("spec") and '"glow"' in m["spec"]: m["glow"] = n.inputs["Strength"].default_value
    bpy.data.texts.new("views").write(json.dumps(note)); return note


def pack(project, sty, names=None, out=None):
    """the whole scene in one file for the GPU, after the lock test"""
    from . import check
    t = time.time(); S, V, st, site = scene(project, sty, names=names); names = list(V) if not names or names == ["cams"] else names; sc = bpy.context.scene; settings(sc); views(S, V, names, st, site, sty); L = [("scene", time.time())]; bpy.data.orphans_purge(do_recursive=True); L.append(("purge", time.time()))
    if check.locked(site["world"]): raise SystemExit("the building in this scene is not the clay: no picture")
    out = out or f"{site['out']}/render/{sty}.blend"; os.makedirs(os.path.dirname(out), exist_ok=True); L.append(("lock", time.time())); bpy.ops.file.pack_all(); L.append(("pictures", time.time())); bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=out, compress=True); L.append(("saved", time.time())); print("  time: " + ", ".join(f"{k} {b - a:.0f} s" for (k, b), a in zip(L, [t] + [q[1] for q in L])), flush=True); print(f"  packed {', '.join(names)}: {os.path.getsize(out) / 1e6:.0f} MB in {time.time() - t:.0f} s  {out}", flush=True); return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[2] == "check":                                        # everything built, tested and thrown away
        from . import check
        S, V, st, site = scene(a[0], a[1]); settings(bpy.context.scene); views(S, V, list(V), st, site, a[1]); sys.exit(1 if check.locked(site["world"]) else 0)
    if a[2] == "pack": pack(a[0], a[1], a[3].split(",") if len(a) > 3 else None, a[4] if len(a) > 4 else None)
    else:
        import subprocess
        f = pack(a[0], a[1], [a[2]], f"/tmp/dress_{a[0]}_{a[1]}_{a[2]}.blend"); o = a[5] if len(a) > 5 else "/tmp"; sys.exit(subprocess.run([sys.executable, f"{ROOT}/dress/shot.py", f, o, a[3] if len(a) > 3 else "960", a[4] if len(a) > 4 else "32", a[2]]).returncode)
