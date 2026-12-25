"""One command per project: checks, sheet pictures, overlays, clay pictures, .blend, .glb. A project's run.py only names its checks:
    from clay import run;  run.main("projects.real07", [["ground", "first"], ["south", "north"]])"""
from __future__ import annotations
import importlib, os, re, subprocess, sys, time

SAID = []          # what the steps of this run have printed


def together(jobs, again=True):
    """run a few commands side by side and show what they say; returns how many failed. A step the machine killed (memory shared with another job) runs once more, alone"""
    live = [(j, subprocess.Popen([sys.executable, "-m", *j], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for j in jobs]
    bad, dead = 0, []
    for j, p in live:
        t = p.communicate()[0]
        if p.returncode < 0: print(f"  !! {' '.join(j)} was killed (signal {-p.returncode}, mostly: no memory left)" + (", once more alone" if again else "")); dead.append(j); continue
        bad += p.returncode != 0
        SAID.append(t)
        print("\n".join(l for l in t.splitlines() if l.strip().startswith(("==", "?", "%", "level", "+", "shared", "Trace", "saved", "!")) or p.returncode), flush=True)
    return bad + sum(together([j], False) if again else 1 for j in dead)


def left(text):
    """what a run must not hide: the sheets with drawn lines that are neither in the model nor explained, and door leaves without a door"""
    L = [(n, float(m)) for n, m in re.findall(r"^== (.+?): drawn lines .* unexplained ([\d.]+) m", text, re.M) if float(m) > .05]; d = len(re.findall(r"! a leaf swings here", text))
    return ("OPEN LINES: " + ", ".join(f"{n} {m:.1f} m" for n, m in L) if L else "every drawn line is in the model or has a written reason") + (f"; {d} door leaves drawn without a door in the model (look at each)" if d else "")


def files(project):
    """the site as real<nn>.blend and .glb, and the parts that take up the same space"""
    from clay import render, check, walk, world
    M = importlib.import_module(project + ".model"); name = project.split(".")[-1]
    w = M.build(); w.report(); world.keep(w, M.OUT + "/model.pkl")
    for r in check.shared(w)[:8]:
        print("   shared space %.2f m3: %s | %s" % r)
    for r in check.skins(w)[:12]:
        print("   ! skin of no thickness: %s at %s, %s m" % r)
    for r in check.fins(w)[:12]:
        print("   ! false wall: %s at %s, %s mm thick, %s m long" % r)
    for r in check.slots(w, skip=("cabin", "partition"))[:12]:
        print("   ! open slot over a door: %s at %s, %s m high" % r)
    for r in check.buried(w)[:12]:
        print("   ! stands against earth: %s at %s (%s)" % (r[0], r[1], ", ".join(r[2])))
    for r in check.flooded(w)[:12]:
        print("   ! earth inside: on %s, %.1f m2 at %s" % r)
    walk.say(w)
    render.save(w, f"{M.OUT}/{name}.blend", f"{M.OUT}/{name}.glb")
    print(f"  saved {name}.blend and {name}.glb")


def main(project, checks, width=2400, samples=16):
    """checks: groups of check names, one group after the other, the names of a group side by side"""
    a = sys.argv[1:]
    if a[:1] == ["files"]:
        return files(project)
    t = time.time(); M = importlib.import_module(project + ".model"); M.load()      # reads the DWG once, the others use the copy
    os.makedirs(M.OUT + "/overlays", exist_ok=True); bad = 0; os.environ.pop("CLAY_MODEL", None)
    if subprocess.run([sys.executable, "-c", f"from clay import world; from {project} import model as M; world.keep(M.build(), M.OUT + '/model.pkl')"]).returncode == 0:
        os.environ["CLAY_MODEL"] = M.OUT + "/model.pkl"                             # the model is built once, every check and picture takes this one
    else: bad += 1
    for g in checks:
        bad += together([(project + ".checks", k) for k in g])
    bad += together([(project + ".sheets",), (project + ".run", "files")])
    if a[:1] != ["checks"]: bad += subprocess.run([sys.executable, "-m", project + ".pictures", "all", *map(str, a or (width, samples))]).returncode != 0
    print(f"done in {time.time() - t:.0f} s, {bad} steps failed; {left(chr(10).join(SAID))}. Everything is in {M.OUT}")
