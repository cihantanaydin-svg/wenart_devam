"""real08: towers A and B on a shared base with a wedding hall below, block C apart, an underground car park with a ramp between them. Every position comes from a drawn entity."""
import os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg, solid as S
from clay.sheet import Sheet, noded
from clay.solid import Frame
from clay.world import World, once

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real08/real08.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real08"

# The file is drawn in metres of paper: 1:50 (0.02 units per metre), one group of plans 1:100, the site plan 1:200.
# site frame: origin where the axes 5A and A cross; x = axis 5A -> 5B (south), y = axis A -> I (east), z = written levels (+-0.00 = pavement and ground floor).
# So west (24 m road, shop doors) is y = 0, north (10 m road) is x = 0. Tower B is the mirror of tower A about axis 0A (x = 19.275).
X0, Y0 = -828.20865334, 102837.0283873
at = lambda x, y, s: Frame((X0 + x, Y0 + y), scale=s)
region = lambda x0, y0, x1, y1: (X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)
A, A2, MID = -0.2487, -0.21596, 19.275
P50 = dict(basement=(-7.77074, A, (-7.84, -.32, -6.93, .215)), ground=(-6.81185, A, (-6.88, -.32, -5.97, .235)), mezzanine=(-5.84211, A, (-5.94, -.32, -4.99, .225)), serviceA=(-3.90254, A2, (-3.99, -.28, -3.6, .18)), serviceB=(-2.89741, A2, (-2.48, -.28, -2.05, .18)),
           floorA=(-3.40722, A2, (-3.51, -.32, -3.08, .23)), floorB=(-2.36567, A2, (-1.92, -.32, -1.49, .23)), terraceA=(-2.88814, A2, (-2.99, -.325, -2.58, .22)), terraceB=(-1.85193, A2, (-1.39, -.325, -.98, .22)))
SHEETS = {k: (at(x, y, .02), region(*b)) for k, (x, y, b) in P50.items()}
# at 1:100: basement of A and B, car park and basement of block C, all at their true distance from each other
SHEETS["low"] = (at(-8.53117, -.21239, .01), region(-8.57, -.245, -7.9, .30)); SHEETS["site"] = (at(-9.1307, .0212, .005), region(-9.36, -.12, -8.70, .38))
# sections and facades 1:50. The titles KUZEY (north) and GÜNEY (south) are swapped: the sheet called north shows the shop glass at the left and the low wing at the right, as seen from the south
Z1, Z2 = -.2299, -.3125
SHEETS.update(aa=(at(-.6569, Z1, .02), region(-.76, -.345, .52, .4)), bb=(at(1.1079, Z1, .02), region(.59, -.345, 1.22, .375)),        # A-A looks east: right hand +x; B-B looks south: right hand -y
              west=(at(2.2056, Z2, .02), region(2.15, -.322, 3.03, .32)), east=(at(4.7629, Z2, .02), region(3.94, -.322, 4.82, .32)),        # right hand +x, -x
              south=(at(1.4522, Z2, .02), region(1.4, -.322, 1.85, .32)), north=(at(3.6528, Z2, .02), region(3.25, -.322, 3.71, .32)))        # right hand +y, -y


def load():
    d = dwg.load(DWG, OUT)
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}


_B = {}
# section lines (layer KESİT, the same on every plan): they jump. A-A: from x, to x, y; B-B: from y, to y, x
CUT_AA = ((-3.0, 8.35, 8.10), (8.35, 30.20, 6.93), (30.20, 57.5, 8.10)); CUT_BB = ((10.61, 22.8, 5.27), (6.84, 10.61, 8.11), (-3.2, 6.84, 5.43))


@once
def build():
    """the whole site: the base of A and B, block C with the car park, the tower three times, the ground"""
    from projects.real08 import base, tower, block_c, ground
    if "w" not in _B:
        d, sh = load(); w = World(); BX = base.build(w, sh); T, TX = tower.build(sh); X = block_c.build(w, sh, TX, BX)
        w.place(T, Frame(), "tower A"); w.place(T, Frame((38.55, 0), mirror=True), "tower B"); w.place(T, block_c.PLACE, "tower C"); ground.build(w, sh, X); w.notes = {k: X[k] for k in ("plot", "inner", "bays")}; _B.update(w=w, X=X, TX=TX, BX=BX)
    return _B["w"]
