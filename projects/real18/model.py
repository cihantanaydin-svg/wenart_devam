"""real18: one block of flats on a sloping street: two basements (garage with ramp, shelter, two flats), ground floor, three equal floors, rooms under a hipped roof.
Every position comes from a drawn entity."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg
from clay.sheet import Sheet
from clay.solid import Frame
from clay.world import World, once, settle

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real18/real18.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real18"

# The file is in cm at 1:1 for the 1:50 sheets; the site plan is drawn 4 times smaller (25 units per metre).
# World = building frame: origin where axis A (outer face of the entrance side) meets axis 8 (outer face towards the road), x = axis A -> F, y = axis 8 -> 1 (away from the road), z = written levels, +-0.00 = 8.09.
# The north arrow points down the sheet: the road lies in the north, the entrance side (A) in the east.
Y8, Z0 = -10623.42, -10563.42                                 # axis 8 on all plans, level +-0.00 on both sections and all facades
XA = dict(low=41161.79, base=43165.76, ground=45023.41, floor1=47051.06, floor2=49131.81, floor3=51092.34, attic=52895.42)      # axis A on every plan; attic: from the stair hall, see understanding.md
plan = lambda x: (Frame((x, Y8), scale=100), (x - 220, Y8 - 560, x + 1260, Y8 + 1960))
SHEETS = {k: plan(x) for k, x in XA.items()}
SHEETS["attic"] = (SHEETS["attic"][0], (52600, -10950, 54060, -9000))
side = lambda x, x0, x1: (Frame((x, Z0), scale=100), (x0, Z0 - 560, x1, Z0 + 1560))
# A-A: cut at y = 5.60, looks away from the road, right hand +x.  B-B: cut at x = 8.02, looks from A to F, right hand -y (shown as +u).  Facades: front +x, right (F side) +y, rear -x, left (A side, entrance) -y
SHEETS.update(aa=side(54497.08, 54180, 55880), bb=side(57636.96, 55990, 57860), front=side(58512.64, 58160, 59640), right=side(59963.20, 59740, 61480), rear=side(62929.09, 61830, 63210), left=side(64890.80, 63370, 65150))
CUT_AA, CUT_BB = 5.60, 8.02
SHEETS["site"] = (Frame((39279.45, -10588.57), scale=25), (38990, -10975, 39790, -9790))


def load():
    d = dwg.load(DWG, OUT)
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}


_B = {}


@once
def build():
    """the whole site in the building frame"""
    from projects.real18 import block, ground, top
    if "w" not in _B:
        d, sh = load(); w = World(); X = block.build(w, sh); top.build(w, sh); ground.build(w); settle(w, only=lambda a, b: b.group == "site" and b.kind in ("ground", "paving", "wall")); _B.update(w=w, X=X)
    return _B["w"]
