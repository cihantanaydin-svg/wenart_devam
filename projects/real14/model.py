"""real14: two T-shaped blocks of flats, A (north, with an attic under a gable roof) and B (south, flat roof), a shared shelter under the car park between them.
Every position comes from a drawn entity."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg
from clay.sheet import Sheet
from clay.solid import Frame, Warp
from clay.world import World, once

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real14/real14.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real14"

# The file is in cm at 1:1 for the 1:50 sheets; the site plan is drawn 4 times smaller (25 units per metre).
# Building frame: origin where axis A meets axis 1; x = axis A -> J (sheet east), y = axis 1 -> 8 (sheet north); z = levels as the block's own sheets write them (+-0.00).
AX, AY, STEP = 7399.58, 9625.54, 3602.555                     # axis A and axis 1 on the ground floor plan of block A; the next plan stands STEP further right
ROW = 17059.605                                              # the sheets of block B stand this much lower
NAMES = ["ground", "floor1", "floor2", "floor3", "floor4", "floor5", "floor6", "roof", "top"]          # +0.50, +3.50 .. +18.50, +21.50, +24.00
SHEETS = {}
for b, dy in (("A", 0.0), ("B", ROW)):
    for k, n in enumerate(NAMES):
        x = AX + STEP * k; SHEETS[b + "_" + n] = (Frame((x, AY - dy), scale=100), (x - 720, AY - dy - 620, x + 2620, AY - dy + 2520))
# Heights: every storey is written 3.00 (titles, level marks, dimensions 270 + 30) and drawn 2.95: the lintel zone over 2.40 is drawn 25 cm high and written 30.
FLOORS = [0.50 + 3 * k for k in range(8)]                     # +0.50 .. +21.50
ZT = [(-9.0, -9.0)] + [(0.5 + 2.95 * k + a, 0.5 + 3 * k + b) for k in range(7) for a, b in ((0, 0), (2.40, 2.40), (2.65, 2.70))] + [(21.15, 21.50), (40, 40.35)]
ZA, ZB = 9311.09, -7748.52
for b, z, aa, bb, q in (("A", ZA, 39958.66, 45395.94, 0), ("B", ZB, 39958.22, 45509.52, .439)):
    s = lambda x, x0, x1: (Warp((x, z), ZT, scale=100), (x0, z - 560, x1, z + 2760))
    SHEETS.update({b + "_aa": s(aa, 39640, 42250), b + "_bb": s(bb, 43200, 46100),                            # A-A looks north: right hand +x, cut at y = 9.64; B-B looks east: right hand -y (shown as +u), cut at x = 10.59
                   b + "_south": s(47065.01 - q, 46740, 49340), b + "_west": s(52539.32 - q, 50430, 53000), b + "_north": s(56291.15 - q, 53950, 56650), b + "_east": s(57979.16 - q, 57650, 60200)})      # right hand +x, -y, -x, +y
CUT_AA, CUT_BB = 9.635, 10.59
SHEETS["shelter"] = (Frame((62220, 10850), scale=100), (61150, 9650, 63700, 11200))          # origin: first riser of its stair on the outer face of the north wall
# Site frame: metres, x and y along the sheet, origin near the south-west corner of the plot; z = survey levels of the plot corners (+0.70, +0.66, +0.15, +0.32).
SX, SY = 2000.0, 9420.0
SHEETS["site"] = (Frame((SX, SY), scale=25), (1200, 8850, 3080, 11930)); SHEETS["plot"] = (Frame((SX + 2202.0, SY + 0.0), scale=25), (3400, 8900, 5700, 11930))


# Place of the blocks on the site plan: two corners of the south balcony walls (x = -2.0 and 22.3, y = 8.245), 5.000 degrees; +-0.00 of block A = +0.70, of block B = +0.15 (land section)
def _on(p, q, dz):
    p, q = np.array(p), np.array(q); a = float(np.arctan2(*(q - p)[::-1])); f = Frame((0, 0), a); return Frame(p - f.out([(-2.0, 8.245)])[0], a, dz=dz)


site = lambda x, y: ((x - SX) / 25, (y - SY) / 25)
PLACE = dict(A=_on(site(1910.24, 11305.88), site(2515.42, 11358.82), .70), B=_on(site(2048.83, 9765.79), site(2654.02, 9818.74), .15))


def load():
    d = dwg.load(DWG, OUT)
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}


_B = {}


@once
def build():
    """the whole site: both blocks, the shelter, the ground. World: metres of the site plan, z = survey levels"""
    from projects.real14 import block, shelter, ground
    if "w" not in _B:
        d, sh = load(); w = World(); X = block.both(sh); w.place(X["A"], PLACE["A"], "block A"); w.place(X["B"], PLACE["B"], "block B"); shelter.build(w, lambda x, y: ground.level(*shelter.PLACE.out([(x, y)])[0])); ground.build(w); _B.update(w=w, X=X)
    return _B["w"]


def block_parts(b):
    """block A or B in its own frame, for the comparison with its sheets"""
    build(); return _B["X"][b].parts if "X" in _B else None
