"""real17: one corner building on a sloping plot, basement to attic. Every position comes from a drawn entity."""
import os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg, solid as S
from clay.sheet import Sheet, noded
from clay.solid import Frame
from clay.world import World, once

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real17/real17.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real17"

# The whole file is drawn in centimetres at one scale (dimension 1269 = 1269 units).
X, Y = 386000.0, 4539000.0
at = lambda x, y: Frame((X + x, Y + y), scale=100)
region = lambda x0, y0, x1, y1: (X + x0, Y + y0, X + x1, Y + y1)

# building frame = site frame: origin where the axes 1 and A cross (corner beside the neighbour on Halil Fahri Orman Cad.),
# x to the back (axis 6), y away from 3023 Sokak (so the building lies at y < 0), z = the written levels (+-0.00 = 161.18).
# The plans follow each other every 2539.21 units; sections and facades have +-0.00 at 1160.
STEP = 2539.21
PLANS = dict(basement=0, ground=1, typical=2, third=3, attic=4, roof=5)
SHEETS = {k: (at(2846.02 + STEP * n, 2627.38), region(2252 + STEP * n, 440, 4780 + STEP * n, 3280)) for k, n in PLANS.items()}
SHEETS.update(
    aa=(at(17882.91, 1160), region(17486, 440, 19600, 3280)),            # looks to the neighbour (+y): right hand = +x
    bb=(at(21336.5, 1160), region(19640, 440, 21752, 3280)),             # looks to the front street (-x): right hand = +y
    front=(at(22125.22, 1160), region(21794, 440, 23905, 3280)),         # ön görünüş, from Halil Fahri Orman Cad.: right hand = -y
    side=(at(24322.55, 1160), region(23947, 440, 26058, 3280)),          # sağ yan görünüş, from 3023 Sokak: right hand = +x
    back=(at(27773.14, 1160), region(26101, 440, 28212, 3280)),          # arka görünüş: right hand = +y
    site=(Frame((X + 1671.20, Y + 1928.40), scale=25), region(1290, 1080, 2250, 2110)))       # the site plan is drawn at a quarter of the scale


def load():
    d = dwg.load(DWG, OUT)
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}


_B = {}


@once
def build():
    """the whole site"""
    from projects.real17 import building, ground
    if "w" not in _B:
        d, sh = load(); w = World(); b, X = building.build(sh, True); ground.build(w, sh, X); w.place(b, Frame(), "building"); _B["w"] = w
    return _B["w"]


CUT_AA, CUT_BB = -10.027, 8.313               # section lines (plans, layer Standart)
