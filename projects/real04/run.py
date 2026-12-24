"""real04 from the DWG to the clay, one command: python -m projects.real04.run [width] [samples]
drawing/  the final sheets as pictures      overlays/ the model on every sheet      clay/ the pictures
real04.blend, real04.glb                    everything lands in the work folder (client drawings stay out of git)"""
import os, subprocess, sys, time
from projects.real04 import model as M


def together(jobs):
    """run a few commands side by side and show what they say"""
    live = [(j, subprocess.Popen([sys.executable, "-m", *j], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for j in jobs]
    bad = 0
    for j, p in live:
        t = p.communicate()[0]; bad += p.returncode != 0
        print("\n".join(l for l in t.splitlines() if l.startswith(("==", "   ?", "   level", "   +", "   shared", "Trace", "  saved")) or p.returncode), flush=True)
    return bad


def files():
    from clay import render, check
    w = M.build(); w.report()
    for r in check.shared(w)[:6]:
        print("   shared space %.2f m3: %s | %s" % r)
    render.save(w, M.OUT + "/real04.blend", M.OUT + "/real04.glb")
    print("  saved real04.blend and real04.glb")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["files"]:
        files(); sys.exit()
    t = time.time(); M.load()                                  # reads the DWG once, the others use the copy
    os.makedirs(M.OUT + "/overlays", exist_ok=True)
    bad = together([("projects.real04.checks", k) for k in ("bas", "zem", "cat")])
    bad += together([("projects.real04.checks", k) for k in ("roof", "sec", "site")])
    bad += together([("projects.real04.sheets",), ("projects.real04.run", "files")])
    from projects.real04 import pictures
    pictures.main("all", *(a or ("2400", "48")))
    print(f"done in {time.time() - t:.0f} s, {bad} steps failed; everything is in {M.OUT}")
