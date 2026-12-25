"""Small tools while a model is being made. python3 -m clay.desk
  survey <file.dwg> <out>                    first look at an unknown file: counts, layers, big texts, groups of lines; a picture of the whole and one of every group
  pics <p> 01 05 ..                          quick test pictures of the project p from the code as it is now -> OUT/test
  spot <p> <out.png> <eye> <target> <fov|oWIDTH> [cut=nx,ny,nz:px,py,pz] [f=regex of parts]   one look at any place (after `pics`; oWIDTH = no perspective)
  checks <p> name name ..                    some checks side by side, only what is open
  walk <p> [level ..]                        a walk through the model (clay/walk.py): rooms nobody can reach, holes, open edges; with levels: a map of each -> OUT/test/walk_<level>.png
  wall <out.png> <columns> <width> a.png ..  many pictures on one
  publish <p>                                the same into the repository: results/<p>/ with clay/ and overlays/ as .jpg, .blend, .glb (only after a delivery, git keeps every version)
  pack <p> 01 05 ..                          the delivery: zip of all pictures and overlays, page, .blend, .glb and the named pictures -> OUT/pack
On a shared machine: CLAY_AT_ONCE=2 limits pics and checks to two at a time. CLAY_SPOTS=1 makes the checks print the place of every open line (run projects.<p>.checks <name> itself)."""
from __future__ import annotations
import collections, glob, importlib, os, re, shutil, subprocess, sys, time

nums = lambda s: tuple(float(v) for v in s.split(","))


def survey(path, out):
    import numpy as np
    from . import dwg, look
    os.makedirs(out, exist_ok=True); d = dwg.load(path, out); E = d.ents
    print(f"{len(E)} entities, skipped: {dict(d.skipped) if d.skipped else 0}"); lo, hi = np.percentile(d.lo, 1, axis=0), np.percentile(d.hi, 99, axis=0); print("most of it lies in", lo.round(3).tolist(), hi.round(3).tolist())
    for n, (l, k) in enumerate(collections.Counter(e.layer for e in E).most_common(60)): print(f"  {k:6d} {l}", end="\n" if n % 4 == 3 else "")
    print("\ntitles:"); [print("  %-60s at %s" % (e.text.strip()[:60], e.pts[0].round(3).tolist())) for e in sorted((e for e in E if e.kind == "text" and re.search(r"PLAN[Iİ]|KES[İI]T|G[ÖO]R[ÜU]N[ÜU][ŞS]|VAZ[İI]YET|YERLE[ŞS][İI]M|1 ?/ ?\d{2,3}\b", e.text, re.I)), key=lambda e: -e.height)[:70]]
    B = [b for b in dwg.blocks(path, out, 400) if b[2] < 2]; print("\nbig blocks that model space shows once or never (0 = whole sheets may hide here, with the level numbers that an exploded copy lost; read one with dwg.load(.., block=name)):" if B else ""); [print("  %-40s %6d entities, shown %d times" % b) for b in B[:30]]
    n0 = 0
    for m, q in enumerate(look.islands(d)):
        if len(q.ents) < 30: print(f"\nstray: {len(q.ents)} entities at {q.lo.min(0).round(1).tolist()}, layers {sorted({e.layer for e in q.ents})[:6]}"); continue
        lo, hi = np.percentile(q.lo, 1, axis=0), np.percentile(q.hi, 99, axis=0); g = max(hi - lo) / 300; C = look.clusters(q, g)
        while g > max(hi - lo) / 5000 and (len(C) < 6 or max(n for _, n in C) > .5 * len(q.ents)): g /= 1.5; C = look.clusters(q, g)
        if not C: continue
        box = (*np.min([c[0][:2] for c in C], axis=0), *np.max([c[0][2:] for c in C], axis=0)); look.view(q, box, f"{out}/whole{m or ''}.png", px=3000, texts=False)
        print(f"\nplace {m} (whole{m or ''}.png): {len(q.ents)} entities, {len(C)} groups of lines (gap {g:.3g}):")
        for i, (b, n) in enumerate(C, n0):
            T = sorted((e for e in q.inside(b) if e.kind == "text" and e.text), key=lambda e: -e.height); print(f"  {i:2d} {np.round(b, 3).tolist()} n={n}: " + " | ".join(dict.fromkeys(e.text.strip()[:40] for e in T[:8])))
            if i < 80: look.view(q, b, f"{out}/group_{i:02d}.png", px=2000)
        n0 += len(C)


def pics(p, *names):
    from .world import keep
    M = importlib.import_module(f"projects.{p}.model"); os.environ.pop("CLAY_MODEL", None); keep(M.build(), M.OUT + "/test.pkl"); os.environ["CLAY_MODEL"] = M.OUT + "/test.pkl"; os.makedirs(M.OUT + "/test", exist_ok=True)
    P = importlib.import_module(f"projects.{p}.pictures"); live, V = [], P.views()
    code = f"import sys; from projects.{p} import pictures as P, model as M; from clay import shots; shots.gallery(sys.argv[1], P.views(), P.world, 'x', M.OUT + '/test', 1500, 12)"
    for k in [k for n in names for k in V if k.startswith(n)] or list(V):
        while sum(l.poll() is None for _, l in live) >= int(os.environ.get("CLAY_AT_ONCE", 3)): time.sleep(.3)
        live.append((k, subprocess.Popen([sys.executable, "-c", code, k], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)))
    for k, l in live:
        e = l.communicate()[1]; print(f"{M.OUT}/test/{k}.png" if not l.returncode else f"{k}: {e[-500:]}")


def spot(p, out, eye, target, fov, *more):
    from . import shots
    from .world import kept
    M = importlib.import_module(f"projects.{p}.model"); w = kept(M.OUT + "/test.pkl"); o = dict(m.split("=", 1) for m in more)
    if "f" in o: w.parts = [q for q in w.parts if re.search(o["f"], q.full)]
    if "cut" in o: n, q = o["cut"].split(":"); w = shots.cut(w, nums(q), nums(n))
    flat = fov[0] == "o"; shots.picture(w, out, nums(eye), nums(target), 30 if flat else float(fov), float(fov[1:]) if flat else None, (1200, 900), 12, fill=1.0 if "cut" in o else 0)


def checks(p, *names):
    n = int(os.environ.get("CLAY_AT_ONCE", 4))
    for i in range(0, len(names), n):
        for k, l in [(k, subprocess.Popen([sys.executable, "-m", f"projects.{p}.checks", k], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for k in names[i:i + n]]:
            t = l.communicate()[0]; print("\n".join(r[:300] for r in t.splitlines() if l.returncode or re.match(r"==|\s+[?%] |\s*level", r)))


def walk(p, *levels):
    from . import walk as W
    from .world import kept, keep
    M = importlib.import_module(f"projects.{p}.model"); f = M.OUT + "/test.pkl"
    if not os.path.exists(f): keep(M.build(), f)
    r = W.say(kept(f), 40); os.makedirs(M.OUT + "/test", exist_ok=True)
    for l in levels: W.plan(r, float(l), f"{M.OUT}/test/walk_{l}.png"); print(f"{M.OUT}/test/walk_{l}.png")


def wall(out, cols, width, *files):
    from PIL import Image, ImageDraw
    cols, w = int(cols), int(width); I = []
    for f in files: i = Image.open(f).convert("RGB"); i = i.resize((w, i.height * w // i.width)); ImageDraw.Draw(i).text((8, 6), os.path.basename(f), fill=(200, 0, 0)); I.append(i)
    R = [I[i:i + cols] for i in range(0, len(I), cols)]; S = Image.new("RGB", (w * cols, sum(max(i.height for i in r) for r in R)), "white"); y = 0
    for r in R: [S.paste(i, (j * w, y)) for j, i in enumerate(r)]; y += max(i.height for i in r)
    S.save(out)


def pack(p, *names):
    import io, zipfile
    from PIL import Image
    M = importlib.import_module(f"projects.{p}.model"); O = M.OUT; R = O + "/pack"; page = os.path.join(os.path.dirname(M.__file__), "page.md"); shutil.rmtree(R, ignore_errors=True); os.makedirs(R)
    with zipfile.ZipFile(f"{R}/{p}_all.zip", "w", zipfile.ZIP_STORED) as z:
        for d in ("clay", "overlays"):
            for f in sorted(glob.glob(f"{O}/{d}/*.png")): b = io.BytesIO(); Image.open(f).convert("RGB").save(b, "JPEG", quality=90); z.writestr(f"{d}/{os.path.basename(f)[:-4]}.jpg", b.getvalue())
        z.write(page, "page.md")
    for f, t in [(f"{O}/{p}.blend", f"{p}.blend"), (f"{O}/{p}.glb", f"{p}.glb"), (page, f"{p}_page.md")] + [(f, os.path.basename(f)) for n in names for f in glob.glob(f"{O}/clay/{n}*.png")]: shutil.copy(f, f"{R}/{t}")
    print("\n".join(f"{os.path.getsize(f) / 1e6:6.1f} MB {f}" for f in sorted(glob.glob(R + "/*"))))


def publish(p):
    from PIL import Image
    M = importlib.import_module(f"projects.{p}.model"); root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = f"{root}/results/{p}"; shutil.rmtree(R, ignore_errors=True)
    for d in ("clay", "overlays"):
        os.makedirs(f"{R}/{d}")
        for f in sorted(glob.glob(f"{M.OUT}/{d}/*.png")): Image.open(f).convert("RGB").save(f"{R}/{d}/{os.path.basename(f)[:-4]}.jpg", "JPEG", quality=85, optimize=True)
    for f in (f"{p}.blend", f"{p}.glb"): shutil.copy(f"{M.OUT}/{f}", R)
    o = ["# Results", "", "One folder per project: `clay/` all pictures, `overlays/` the model laid over every sheet, the Blender file and the .glb. Every page starts with what is still wrong.", ""]
    for q in sorted(os.path.basename(f) for f in glob.glob(f"{root}/results/*") if os.path.isdir(f)):
        L = lambda t, u: f"[{t}]({u})"; o += [f"## {open(f'{root}/projects/{q}/page.md').readline()[2:].strip()}", "", " · ".join((L("page", f"../projects/{q}/page.md"), L("pictures", f"{q}/clay"), L("overlays", f"{q}/overlays"), L(".blend", f"{q}/{q}.blend"), L(".glb", f"{q}/{q}.glb"), L("drawing", f"../drawings/{q}"))), "",
                                                  f'<img src="{q}/clay/{os.path.basename(sorted(glob.glob(f"{root}/results/{q}/clay/*.jpg"))[0])}" width="800">', ""]
    open(f"{root}/results/README.md", "w").write("\n".join(o))
    print(f"{R}: {sum(os.path.getsize(f) for f in glob.glob(R + '/**/*.*', recursive=True)) / 1e6:.0f} MB")


if __name__ == "__main__":
    a = sys.argv[1:]; f = dict(survey=survey, pics=pics, spot=spot, checks=checks, walk=walk, wall=wall, pack=pack, publish=publish).get(a[0] if a else "")
    f(*a[1:]) if f else print(__doc__)
