"""One command per project: checks, sheet pictures, overlays, clay pictures, .blend, .glb. A project's run.py only names its checks:
    from clay import run;  run.main("projects.real07", [["ground", "first"], ["south", "north"]])"""
from __future__ import annotations
import importlib, os, subprocess, sys, time


def together(jobs):
    """run a few commands side by side and show what they say; returns how many failed"""
    live = [(j, subprocess.Popen([sys.executable, "-m", *j], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for j in jobs]
    bad = 0
    for j, p in live:
        t = p.communicate()[0]; bad += p.returncode != 0
        print("\n".join(l for l in t.splitlines() if l.strip().startswith(("==", "?", "level", "+", "shared", "Trace", "saved", "!")) or p.returncode), flush=True)
    return bad


def files(project):
    """the site as real<nn>.blend and .glb, and the parts that take up the same space"""
    from clay import render, check
    M = importlib.import_module(project + ".model"); name = project.split(".")[-1]
    w = M.build(); w.report()
    for r in check.shared(w)[:8]:
        print("   shared space %.2f m3: %s | %s" % r)
    for r in check.skins(w)[:12]:
        print("   ! skin of no thickness: %s at %s, %s m" % r)
    for r in check.buried(w)[:12]:
        print("   ! stands against earth: %s at %s (%s)" % (r[0], r[1], ", ".join(r[2])))
    for r in check.flooded(w)[:12]:
        print("   ! earth inside: on %s, %.1f m2 at %s" % r)
    render.save(w, f"{M.OUT}/{name}.blend", f"{M.OUT}/{name}.glb")
    print(f"  saved {name}.blend and {name}.glb")


def main(project, checks, width=2400, samples=16):
    """checks: groups of check names, one group after the other, the names of a group side by side"""
    a = sys.argv[1:]
    if a[:1] == ["files"]:
        return files(project)
    t = time.time(); M = importlib.import_module(project + ".model"); M.load()      # reads the DWG once, the others use the copy
    os.makedirs(M.OUT + "/overlays", exist_ok=True); bad = 0
    for g in checks:
        bad += together([(project + ".checks", k) for k in g])
    bad += together([(project + ".sheets",), (project + ".run", "files")])
    subprocess.run([sys.executable, "-m", project + ".pictures", "all", *map(str, a or (width, samples))])
    print(f"done in {time.time() - t:.0f} s, {bad} steps failed; everything is in {M.OUT}")
