"""real12: office building of two vaulted wings round a court, two basements, sloping garden. Every position comes from a drawn entity."""
import os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg
from clay.sheet import Sheet
from clay.solid import Frame
from clay.world import World, once, settle

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real12/real12.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real12"

# Model space holds the plotted sheets as exploded copies without their level numbers and room names; the file still holds the same sheets as blocks (in cm), numbers included.
# The match is exact (longest lines voted: 0.02 mm). Site frame = the blocks' own frame in metres: origin = plot corner 14, x east, y north, z = written levels.
X0, Y0 = 43169.0, -25545.0
region = lambda x0, y0, x1, y1: (X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)
PLANS = dict(b2="2BK", b1="1BK", ground="ZK", mezz="AK", tech="TESISAT KATI", f1="1-2 K", f2="1-2 K", f3="1-2 K", attic="CK", roof="CATI")      # one sheet every 1.18; 0.02 units per metre
SHEETS = {k: (Frame((X0 + .004 + 1.18 * i, Y0 + .11), scale=.02), region(-.0841 + 1.18 * i, .092, 1.0959 + 1.18 * i, 1.47)) for i, k in enumerate(PLANS)}
# sections and facades at 0.04 units per metre; u is the plan coordinate itself: A-A looks west (u = y), B-B looks north (u = x), south u = x, east u = y, north u = -x, west u = -y
SIDES = dict(aa=("KESIT", 49.466, 3.036, (53.2, 110)), bb=("KESIT", 1.27, 3.036, (0, 52.6)), south=("CEPHE", .50, 0, (0, 48.6)), east=("CEPHE", 48.466, 0, (48.7, 107.5)), north=("CEPHE", 163.41, 0, (107.6, 162.5)), west=("CEPHE", 228.486, 0, (162.6, 225)))
AT = dict(KESIT=(11.97588, .452), CEPHE=(16.37588, .452))
for k, (b, u, z, (a, e)) in SIDES.items():
    ax, ay = AT[b]; SHEETS[k] = (Frame((X0 + ax + .04 * u, Y0 + ay + .04 * z), scale=.04), region(ax + .04 * a, ay - .04 * 9.0, ax + .04 * e, ay + .04 * 24.4))
BLOCKS = {**{k: (b, Frame(scale=100), None) for k, b in PLANS.items()}, **{k: (b, Frame((100 * u, 100 * z), scale=100), (100 * a, -900, 100 * e, 2440)) for k, (b, u, z, (a, e)) in SIDES.items()},
          "survey": ("*_plankote", Frame(scale=100), None), "site": ("_VAZIYET PAFTA", Frame(scale=100), None)}
FILL = "tarama.*|agac_sgh|cim_sgh|pafta.*"                    # hatches exploded to 300 000 strokes, trees, sheet frames


def load():
    """(drawing, sheets as plotted, the same sheets from their blocks: with numbers, names and hatches)"""
    p = OUT + "/sheets.pkl"
    if not os.path.exists(p) or os.path.getmtime(p) < max(os.path.getmtime(DWG), os.path.getmtime(dwg.__file__)):
        import re
        d = dwg.load(DWG, OUT); d = dwg.Drawing([e for e in d.ents if e.pts[0, 0] > 43000 and not re.fullmatch(FILL, e.layer)], d.skipped, d.layers, d.header); q = {b: dwg.load(DWG, OUT, block=b) for b in sorted({v[0] for v in BLOCKS.values()})}
        pickle.dump((d, q), open(p + ".new", "wb"), protocol=5); os.replace(p + ".new", p)
    d, q = pickle.load(open(p, "rb"))
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}, {k: Sheet(q[n], f, b, k) for k, (n, f, b) in BLOCKS.items()}


_B = {}


@once
def build():
    from projects.real12 import low, floors, top, core, ground
    if "w" not in _B:
        d, sh, bl = load(); w = World(); X = floors.Shape(bl); floors.build(w, bl, X); low.build(w, bl, X); core.build(w, bl, X); top.build(w, bl, X); floors.tower_front(w, X); ground.build(w, bl, X); settle(w); _B.update(w=w, X=X)
    return _B["w"]
