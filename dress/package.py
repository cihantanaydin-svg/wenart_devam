"""Everything of one project in one go, from its finished clay to one zip.
    python3 -m dress.package <project> [style,style | all] [--again] [--width 2560] [--samples 100]      all steps
    python3 -m dress.package <project> [styles] plans | scenes | pictures | models | sheets | zip        one step; "scenes" builds them before a pod is rented
What comes out, in <work>/<project>/package/<project>/:
    1_outside/<style>/   five views round the building        2_clay/     the same five without any finish
    3_floors/<style>/    every different floor from above     4_rooms/<style>/   one picture of every different room
    5_directions/        for every picture the plan with the place of the camera and the way it looks; one plan with all of them per floor and one of the plot
    6_side_by_side/      every view in all styles, its direction plan beside them
    7_models/            the finished building per style as .blend and .glb, and the clay
    overview_<style>.jpg everything of one style on one sheet
    index.html           all of it on one page
A picture that is there stays (--again makes it new), so a run that broke off goes on where it was."""
from __future__ import annotations
import glob, html, os, queue, shutil, subprocess, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from .finals import NAMES, STYLES, out

say = lambda *a: print(time.strftime("%H:%M"), *a, flush=True)
label = lambda s: NAMES.get(s, s.capitalize())
free = lambda: int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6
PARTS = dict(outside="1_outside", clay="2_clay", floors="3_floors", rooms="4_rooms")


def home(p): d = f"{out(p)}/package/{p}"; os.makedirs(d, exist_ok=True); return d


def views(p):
    """{part: [view names]} in the order of the pictures, and the views themselves. The cameras are found once and kept: every style has the same"""
    from . import cams
    V = cams.all(p); r = dict(outside=[n for n, v in V.items() if not v.get("room") and not n.startswith("floor_")], rooms=[n for n, v in V.items() if v.get("room")], floors=[n for n in V if n.startswith("floor_")]); return r, V


def number(p):
    """{view: name of its files}: number, name and the direction it looks to"""
    R, V = views(p); L = [*R["outside"], *R["floors"], *R["rooms"]]
    return {n: f"{k + 1:02d}_{n.split('_', 1)[1] if n[:1].isdigit() else n}" + ("" if n.startswith("floor_") else f"_looking_{V[n]['looks']}") for k, n in enumerate(L)}


def bundles(names, most=10):
    """rooms that go into one scene: neighbours in the list, no more than the memory of the card and of this machine takes, all scenes about as full"""
    n = -(-len(names) // most); return [names[len(names) * i // n:len(names) * (i + 1) // n] for i in range(n)]


def jobs(p, styles, again=False):
    """[(style, part, [views])]: what is still missing"""
    R, V = views(p); N = number(p); J = []; have = lambda part, s, n: not again and os.path.exists(f"{home(p)}/{PARTS[part]}/{s + '/' if s else ''}{N[n]}.jpg")
    for k, s in enumerate(styles):
        o = [n for n in R["outside"] if not have("outside", s, n)]; c = [n + "+clay" for n in R["outside"] if not have("clay", "", n)] if k == 0 else []
        if o or c: J.append((s, "outside", o + c))
        q = [n for n in R["floors"] if not have("floors", s, n)]
        if q:
            from . import floors
            for b in floors.bundles(p, q): J.append((s, "floors", b))          # five furnished floors at once would take 8 GB
        for b in bundles([n for n in R["rooms"] if not have("rooms", s, n)]): J.append((s, "rooms", b))
    return J


def pack(p, job, tries=3):
    """the scene of one job in one file. It waits for memory; one that was killed for lack of it is tried again"""
    s, part, names = job; d = f"{out(p)}/package/scenes"; os.makedirs(d, exist_ok=True); f = f"{d}/{s}_{part}_{names[0].split('+')[0]}.blend"; log = f[:-6] + ".log"; mod = "dress.floors" if part == "floors" else "dress.render"; todo = ",".join(dict.fromkeys(n.split("+")[0] for n in names))
    if os.path.exists(f) and os.path.exists(f + ".ok") and open(f + ".ok").read() == todo and os.path.getmtime(f) > max(os.path.getmtime(q) for q in [f"{ROOT}/styles/{s}.yaml", f"{out(p)}/cams.json", *glob.glob(f"{ROOT}/projects/{p}/*.py"), *glob.glob(f"{ROOT}/dress/*.py")] if os.path.basename(q) not in ("package.py", "pod.py", "finals.py", "finish.py", "export.py", "shot.py", "cams.py", "pages.py")): return f
    for _ in range(tries):
        with LOCK:                                              # one after the other looks at the memory, or all of them start at once
            while free() < 6.5: time.sleep(5)
            with open(log, "w") as l: q = subprocess.Popen([sys.executable, "-m", mod, p, s, "pack", *((f, todo) if part == "floors" else (todo, f))], stdout=l, stderr=subprocess.STDOUT, cwd=ROOT)
            for _ in range(25):
                if q.poll() is None: time.sleep(1)
        r = q.wait(); t = open(log).read()
        if r == 0: open(f + ".ok", "w").write(todo); bad = [x for x in t.splitlines() if x.startswith("  !")]; say(f"packed {s} {part} {len(names)} views, {os.path.getsize(f) / 1e6:.0f} MB", *bad[:6]); return f
        if 0 < r < 128: say(f"NO SCENE {s} {part}, see {log}\n" + "\n".join(t.splitlines()[-4:])); return None
        time.sleep(20)
    say(f"NO SCENE {s} {part}: killed {tries} times"); return None


LOCK = threading.Lock()


def shoot(p, f, job, width, samples):
    """the pictures of one packed scene, on the pod, with the lens finish, under their final names"""
    from PIL import Image
    from . import pod
    from .finish import finish
    s, part, names = job; N = number(p); raw = f"{out(p)}/package/raw/{s}"; os.makedirs(raw, exist_ok=True); t = time.time()
    if not pod.lend(f, raw, width, samples, names): raise SystemExit("no pod is running: python3 -m dress.pod start --minutes 240 --cards 2 --why ..")
    for n in names:
        v, _, clay = n.partition("+"); d = f"{home(p)}/{PARTS['clay']}" if clay else f"{home(p)}/{PARTS[part]}/{s}"; os.makedirs(d, exist_ok=True); finish(Image.open(f"{raw}/{n}.png").convert("RGB"), .5 if clay or part == "floors" else 1.0).save(f"{d}/{N[v]}.jpg", quality=93, subsampling=0)
    say(f"{s} {part}: {len(names)} pictures in {time.time() - t:.0f} s")


def pictures(p, styles, width=2560, samples=100, again=False, rows=2):
    """scenes are packed here, `rows` at a time, while the pod renders those that are ready"""
    from . import pod
    J = jobs(p, styles, again); say(f"{p}: {sum(len(j[2]) for j in J)} pictures in {len(J)} scenes"); Q = queue.Queue(maxsize=3); bad = []; cards = pod.here().get("cards", 1) if os.path.exists(pod.KEEP) else 1
    if J and not os.path.exists(pod.KEEP): raise SystemExit("no pod is running: python3 -m dress.pod start --minutes 240 --cards 2 --why ..")
    def make(j):
        f = pack(p, j); Q.put((f, j)) if f else bad.append(j)
    def take():
        while (q := Q.get()) is not None:
            for last in (False, True):
                try: shoot(p, *q, width, samples); os.remove(q[0]); break          # the disk is small
                except Exception as e:
                    say(f"  {q[1][0]} {q[1][1]}: {type(e).__name__} {str(e)[:160]}")
                    if last: bad.append(q[1])
    T = [threading.Thread(target=take, daemon=True) for _ in range(cards)]; [t.start() for t in T]
    with ThreadPoolExecutor(rows) as ex: list(ex.map(make, J))
    [Q.put(None) for _ in T]; [t.join() for t in T]
    if bad: say("STILL MISSING:", *[f"{s} {part}" for s, part, _ in bad])
    return not bad


def scenes(p, styles, again=False, rows=2):
    """all scenes before a pod runs: it costs money while it waits. They stay on the disk (about 3 GB a style) until their pictures are there"""
    J = jobs(p, styles, again); say(f"{p}: {sum(len(j[2]) for j in J)} pictures in {len(J)} scenes")
    with ThreadPoolExecutor(rows) as ex: return all(list(ex.map(lambda j: pack(p, j), J)))


def plans(p):
    """the direction plans under the numbers of the pictures"""
    from . import cams
    R, V = views(p); d = f"{home(p)}/5_directions"; os.makedirs(d, exist_ok=True); cams.where(p, number(p), d); say(f"{len(glob.glob(d + '/*.png'))} direction plans")


def models(p, styles, again=False):
    """the finished building per style, and the clay as it was delivered"""
    d = f"{home(p)}/7_models"; os.makedirs(d, exist_ok=True)
    for e in ("blend", "glb"): shutil.copy(f"{out(p)}/{p}.{e}", f"{d}/{p}_clay.{e}")
    for s in styles:
        if again or not (os.path.exists(f"{d}/{p}_{s}.blend") and os.path.exists(f"{d}/{p}_{s}.glb")):
            while free() < 6.5: time.sleep(5)
            r = subprocess.run([sys.executable, "-m", "dress.export", p, s, d, *(q for q in [f"{out(p)}/package/raw/{s}"] if os.path.isdir(q))], cwd=ROOT, stdout=open(f"{out(p)}/package/export_{s}.log", "w"), stderr=subprocess.STDOUT).returncode; say(f"models {s}: " + (", ".join(f"{e} {os.path.getsize(f'{d}/{p}_{s}.{e}') / 1e6:.0f} MB" for e in ("blend", "glb")) if r == 0 else f"FAILED, see {out(p)}/package/export_{s}.log"))


def sheets(p, styles, w=1280):
    """every view in all styles side by side; under them the plan with the place and the direction of the camera"""
    from PIL import Image, ImageDraw, ImageFont
    R, V = views(p); N = number(p); H = home(p); d = f"{H}/6_side_by_side"; os.makedirs(d, exist_ok=True); font = lambda k: ImageFont.truetype(FONT(), k); from .cams import title
    for part in ("outside", "floors", "rooms"):
        for n in R[part]:
            I = [(label(s), f"{H}/{PARTS[part]}/{s}/{N[n]}.jpg") for s in styles] + ([("Clay", f"{H}/{PARTS['clay']}/{N[n]}.jpg")] if part == "outside" else []); I = [q for q in I if os.path.exists(q[1])]
            if not I: continue
            cols = 1 if len(I) == 1 else 2; q = Image.open(I[0][1]).size; h = round(w * q[1] / q[0]); g, b, top = 24, 54, 92; q = f"{H}/5_directions/{N[n]}.png"; P = Image.open(q).convert("RGB") if os.path.exists(q) else None; cell = I + ([("", P)] if P else []); rows = -(-len(cell) // cols); im = Image.new("RGB", (cols * w + (cols + 1) * g, top + rows * (h + b) + g), "white"); D = ImageDraw.Draw(im); D.text((g, 24), f"{nr(N[n])}   {title(N[n].split('_', 1)[1].split('_looking')[0])}" + ("" if part == "floors" else ", looking " + V[n]["looks"].replace("_", "-")), font=font(42), fill="#222222")
            for k, (t, f) in enumerate(cell):
                x, y = g + k % cols * (w + g), top + k // cols * (h + b)
                if t: im.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (x, y)); D.text((x + 2, y + h + 8), t, font=font(28), fill="#333333")
                else: z = min(w / f.width, (h + b - 8) / f.height); f = f.resize((round(f.width * z), round(f.height * z)), Image.LANCZOS); im.paste(f, (x + (w - f.width) // 2, y))
            im.save(f"{d}/{N[n]}.jpg", quality=90)
    say(f"{len(glob.glob(d + '/*.jpg'))} sheets")


def overview(p, styles, cols=5, w=520, g=10):
    """one sheet per style with everything that was made in it, small"""
    from PIL import Image, ImageDraw, ImageFont
    from .cams import title
    R, _ = views(p); N = number(p); H = home(p); font = lambda k: ImageFont.truetype(FONT(), k)
    for s in styles:
        P = [(t, [(f"{nr(N[n])} {title(N[n].split('_', 1)[1].split('_looking')[0])}", f) for n in R[q] if os.path.exists(f := f"{H}/{PARTS[k]}/{s + '/' if k != 'clay' else ''}{N[n]}.jpg")]) for t, q, k in (("Outside", "outside", "outside"), ("Clay", "outside", "clay"), ("Every different floor from above", "floors", "floors"), ("Every different room", "rooms", "rooms"))]
        if not P[0][1] and not P[3][1]: continue
        im = Image.new("RGB", (cols * (w + g) + g, 400 + sum(80 + (w + 40) * -(-len(L) // cols) for _, L in P)), "white"); D = ImageDraw.Draw(im); D.text((g, 14), f"{p}   {label(s)}", font=font(40), fill="#222222"); y = 80
        for t, L in P:
            if not L: continue
            D.text((g, y), t, font=font(28), fill="#222222"); y += 44
            for i in range(0, len(L), cols):
                I = [Image.open(f).convert("RGB") for _, f in L[i:i + cols]]; h = max(round(w * q.height / q.width) for q in I)
                for k, ((n, _), q) in enumerate(zip(L[i:i + cols], I)): im.paste(q.resize((w, round(w * q.height / q.width)), Image.LANCZOS), (x := g + k * (w + g), y)); D.text((x, y + h + 3), n, font=font(15), fill="#555555")
                y += h + 30
            y += 12
        im.crop((0, 0, im.width, y)).save(f"{H}/overview_{s}.jpg", quality=88)


nr = lambda name: int(name.split("_")[0])
FONT = lambda: next(f for f in sorted(glob.glob("/usr/share/fonts/truetype/*/*.ttf")) if "Sans" in f and not any(x in f for x in ("Bold", "Mono", "Oblique", "Italic", "Narrow", "Condensed")))


def index(p, styles):
    """one page with everything on it; it opens from the folder, without a network"""
    from .cams import title
    R, V = views(p); N = number(p); H = home(p); T = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{p}</title><style>body{{font:16px/1.5 system-ui,sans-serif;margin:32px;color:#222;background:#fff}}h1{{font-weight:600}}h2{{margin-top:48px}}h3{{margin:28px 0 8px;font-weight:600}}.r{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}figure{{margin:0}}img{{width:100%;display:block;background:#f3f3f3}}figcaption{{font-size:13px;color:#666;padding:4px 0}}a{{color:inherit}}</style><h1>{p}</h1>"]
    pic = lambda f, t: f"<figure><a href='{html.escape(f)}'><img loading=lazy src='{html.escape(f)}'></a><figcaption>{html.escape(t)}</figcaption></figure>" if os.path.exists(f"{H}/{f}") else ""
    for part, t in (("outside", "Outside"), ("floors", "Floors from above"), ("rooms", "Rooms")):
        T.append(f"<h2>{t}</h2>")
        for n in R[part]: T.append(f"<h3>{nr(N[n])} &nbsp; {html.escape(title(N[n].split('_', 1)[1].split('_looking')[0]))}" + ("" if part == "floors" else f", looking {V[n]['looks'].replace('_', '-')}") + "</h3><div class=r>" + pic(f"5_directions/{N[n]}.png", "where the picture was taken from") + "".join(pic(f"{PARTS[part]}/{s}/{N[n]}.jpg", label(s)) for s in styles) + (pic(f"2_clay/{N[n]}.jpg", "Clay") if part == "outside" else "") + "</div>")
    all_ = [os.path.basename(f) for f in sorted(glob.glob(f"{H}/5_directions/*.png")) if os.path.basename(f)[:-4] not in N.values()]; T.append("<h2>All cameras</h2><div class=r>" + "".join(pic(f"5_directions/{f}", f[:-4].replace("_", " ")) for f in all_) + "</div>")
    T.append("<h2>Models</h2><ul>" + "".join(f"<li><a href='7_models/{os.path.basename(f)}'>{os.path.basename(f)}</a> {os.path.getsize(f) / 1e6:.0f} MB</li>" for f in sorted(glob.glob(f"{H}/7_models/*"))) + "</ul><p>The furniture and materials are free for commercial use. Models from Amazon Berkeley Objects need the credit line “Amazon Berkeley Objects, CC BY 4.0”.</p>"); open(f"{H}/index.html", "w").write("\n".join(T))


READ = """READ ME

Open index.html first: it shows everything on one page.

1_outside        five pictures round the building, one folder per style
2_clay           the same five of the plain model
3_floors         every different floor from straight above, without its ceiling
4_rooms          one picture of every different room
5_directions     for every picture a plan: where the camera stood and which way it looked
6_side_by_side   every view in all styles on one sheet, with its plan
7_models         the finished building per style (.blend for Blender 5.3 or newer, .glb for all other 3D programs) and the clay
overview_...     all pictures of one style on one sheet

The number of a picture is the same everywhere.
Rooms and floors that are the same (or turned, or mirrored) are shown once.
In very small rooms the camera stands behind the wall, or one would see only half of the room. The plan says so.

Commercial use: yes. Please keep this line with the pictures: contains models of Amazon Berkeley Objects (CC BY 4.0).
"""


def pack_zip(p, styles):
    """one zip; pictures and models are packed already, so nothing is pressed again"""
    index(p, styles); open(f"{home(p)}/READ ME.txt", "w").write(READ); H = home(p); f = f"{out(p)}/package/{p}_package.zip"; F = sorted(q for q in glob.glob(H + "/**/*", recursive=True) if os.path.isfile(q))
    with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED, allowZip64=True) as z: [z.write(q, os.path.relpath(q, os.path.dirname(H))) for q in F]
    say(f"{f}: {len(F)} files, {os.path.getsize(f) / 1e6:.0f} MB"); return f


if __name__ == "__main__":
    a = sys.argv[1:]; o = {}; r = []
    while a: q = a.pop(0); o.update({q[2:]: True if q == "--again" else a.pop(0)}) if q.startswith("--") else r.append(q)
    STEP = ("plans", "scenes", "pictures", "models", "sheets", "zip"); p = r[0]; steps = [q for q in r[1:] if q in STEP] or STEP; st = [q for q in r[1:] if q not in STEP]; styles = STYLES if not st or st[0] == "all" else st[0].split(","); again = "again" in o
    if "plans" in steps: plans(p)
    if "scenes" in steps: scenes(p, styles, again)
    ok = pictures(p, styles, int(o.get("width", 2560)), int(o.get("samples", 100)), again) if "pictures" in steps else True
    if "models" in steps: models(p, styles, again)
    if "sheets" in steps: sheets(p, styles); overview(p, styles)
    if "zip" in steps: pack_zip(p, styles)
    sys.exit(0 if ok else 1)
