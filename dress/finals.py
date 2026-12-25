"""The final pictures of a project: for every style the scene is packed (lock test inside: a difference stops it), rendered on the pod, finished; then one sheet per view with all styles side by side.
    python3 -m dress.finals <project> <style,style | all> [view,view | all] [--width 2560] [--samples 120]
    python3 -m dress.finals <project> sheets [view,view]
Pictures: <work>/<project>/render/final/<style>/<view>.jpg and .../sheets/<view>.jpg. A picture that is there and newer than its scene is not made again (--again makes it)."""
from __future__ import annotations
import glob, importlib, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLES = ["scandinavian", "japandi", "modern_minimal", "mediterranean", "classic", "industrial"]
NAMES = dict(modern_minimal="Modern minimal")


def out(p): return importlib.import_module(f"projects.{p}.model").OUT


def pack(p, style, views, tries=3):
    """one scene at a time on this machine (DRESS_LOCK: the name of another lock, for a second row beside it); a killed one (memory) is tried again"""
    f = f"{out(p)}/render/{style}.blend"; log = f"{out(p)}/render/{style}.log"; os.makedirs(os.path.dirname(f), exist_ok=True)
    src = [f"{ROOT}/styles/{style}.yaml", f"{ROOT}/projects/{p}/scene.py", f"{ROOT}/projects/{p}/views.py"] + [q for q in glob.glob(f"{ROOT}/dress/*.py") if os.path.basename(q) not in ("shot.py", "finish.py", "finals.py", "pod.py", "assets.py")]
    if os.path.exists(f + ".views") and os.path.exists(f) and set(views) <= set(open(f + ".views").read().split(",")) and os.path.getmtime(f) > max(map(os.path.getmtime, src)): print(f"  {p} {style}: the packed scene is still good", flush=True); return f
    room = lambda: int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6
    for k in range(tries):
        while room() < float(os.environ.get("DRESS_ROOM", 9.5)): time.sleep(10)          # a scene needs 5 to 9 GB to build
        with open(log, "w") as l: r = subprocess.run(["flock", os.path.join(os.path.dirname(out(p)), os.environ.get("DRESS_LOCK", "scene.lock")), sys.executable, "-m", "dress.render", p, style, "pack", ",".join(views), f], stdout=l, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        t = [x for x in open(log).read().splitlines() if x.startswith(("  !", "lock test", "  packed", "furniture"))]; print("\n".join(t[-12:]), flush=True)
        if r == 0: open(f + ".views", "w").write(",".join(views)); return f
        if 0 < r < 128: raise SystemExit(f"{p} {style}: no scene, see {log}")
        time.sleep(30)                                          # flock says 137 when the memory ran out: tried again
    raise SystemExit(f"{p} {style}: killed {tries} times")


def pictures(p, style, f, views, width, samples):
    from PIL import Image
    from . import pod
    from .finish import finish
    raw, d = f"{out(p)}/render/raw/{style}", f"{out(p)}/render/final/{style}"; os.makedirs(raw, exist_ok=True); os.makedirs(d, exist_ok=True); t = time.time()
    n = min(pod.here().get("cards", 1) if os.path.exists(pod.KEEP) else 1, len(views))
    with ThreadPoolExecutor(n) as ex: ok = all(ex.map(lambda k: pod.lend(f, raw, width, samples, views[k::n]), range(n)))          # each card takes its share
    if not ok: raise SystemExit("no pod is running: python3 -m dress.pod start --minutes 240 --idle 25 --why ..")
    for v in views: finish(Image.open(f"{raw}/{v}.png").convert("RGB")).save(f"{d}/{v}.jpg", quality=94, subsampling=0)
    if shutil.disk_usage(f).free < 14e9: os.remove(f)          # kept while there is room: a change of the light alone needs no new scene
    print(f"  {p} {style}: {len(views)} pictures of {width} px in {time.time() - t:.0f} s  {d}", flush=True)


def sheets(p, views=None, cols=2, w=1280):
    """one sheet per view, all styles side by side, the name of the style under each"""
    from PIL import Image, ImageDraw, ImageFont
    base = f"{out(p)}/render/final"; have = [s for s in STYLES if os.path.isdir(f"{base}/{s}")]; views = views or sorted({os.path.basename(f)[:-4] for s in have for f in glob.glob(f"{base}/{s}/*.jpg")}); os.makedirs(f"{base}/sheets", exist_ok=True); font = ImageFont.truetype(next(f for f in glob.glob("/usr/share/fonts/truetype/*/*.ttf") if "Sans" in f and "Bold" not in f and "Mono" not in f and "Oblique" not in f), 30)
    for v in views:
        I = [(s, Image.open(f"{base}/{s}/{v}.jpg")) for s in have if os.path.exists(f"{base}/{s}/{v}.jpg")]
        if not I: continue
        h = round(w * I[0][1].height / I[0][1].width); g, b = 20, 56; rows = -(-len(I) // cols); im = Image.new("RGB", (cols * w + (cols + 1) * g, rows * (h + b) + g), "white"); d = ImageDraw.Draw(im)
        for k, (s, q) in enumerate(I): x, y = g + k % cols * (w + g), g + k // cols * (h + b); im.paste(q.resize((w, h), Image.LANCZOS), (x, y)); d.text((x + 2, y + h + 8), NAMES.get(s, s.capitalize()), font=font, fill="#333333")
        im.save(f"{base}/sheets/{v}.jpg", quality=90); print(f"{base}/sheets/{v}.jpg")


if __name__ == "__main__":
    a = sys.argv[1:]; o = {}; r = []
    while a: q = a.pop(0); o.update({q[2:]: True if q == "--again" else a.pop(0)}) if q.startswith("--") else r.append(q)
    p, st = r[0], r[1]; want = r[2].split(",") if len(r) > 2 and r[2] != "all" else None
    if st == "sheets": sheets(p, want); sys.exit()
    V = importlib.import_module(f"projects.{p}.views").VIEWS
    old = lambda s, v: "again" in o or not os.path.exists(f"{out(p)}/render/final/{s}/{v}.jpg") or os.path.getmtime(f"{out(p)}/render/final/{s}/{v}.jpg") < max(os.path.getmtime(f"{ROOT}/styles/{s}.yaml"), os.path.getmtime(f"{ROOT}/projects/{p}/scene.py"))
    J = [(s, [v for v in (want or V) if old(s, v)]) for s in (STYLES if st == "all" else st.split(","))]; J = [j for j in J if j[1]]
    with ThreadPoolExecutor(1) as ex:                        # while the pod renders one style, the next one is packed here
        nxt = ex.submit(pack, p, *J[0]) if J else None
        for k, (s, need) in enumerate(J): f = nxt.result(); nxt = ex.submit(pack, p, *J[k + 1]) if k + 1 < len(J) else None; pictures(p, s, f, need, int(o.get("width", 2560)), int(o.get("samples", 120)))
