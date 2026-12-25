"""real13: one building between two roads at different levels: three basements, four floors, attic under a vault. Every position comes from a drawn entity."""
import os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg, solid as S
from clay.sheet import Sheet, noded
from clay.solid import Frame
from clay.world import World, once

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real13/real13.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real13"

# Everything in centimetres; the two site plans at a quarter of the scale.
# building frame = site frame: origin where the axes 1 and A cross, x to the 25 m road (east), y = 0 along axis A (entrance side), going down to the
# 10 m road, z = written levels (+-0.00 = pavement of the 25 m road). Sections and facades have +-0.00 at Y = -23368.23
at = lambda x, y, s=100: Frame((x, y), scale=s)
A, Z0 = -22296.34, -23368.23
PLANS = dict(b3=(46617.39, A, 45740, 48420), b2=(49632.32, -22295.96, 48420, 51790), b1=(52867.54, A, 51790, 54940), ground=(55735.06, A, 54950, 57560), first=(58341.06, A, 57560, 60165), second=(60947.06, A, 60165, 62770),
             third=(63553.06, A, 62770, 65370), attic=(66159.06, A, 65370, 67980), roof=(68845.06, A, 67980, 70650))
SHEETS = {k: (at(x, y), (x0, -24250, x1, -21750)) for k, (x, y, x0, x1) in PLANS.items()}
SHEETS.update(
    aa=(at(72200.62, Z0), (71000, -24060, 74560, -21400)),              # looks to the entrance side (+y): right hand = +x
    bb=(at(76368.92, Z0), (74560, -24060, 77000, -21400)),              # looks to -x: right hand = +y
    east=(at(78573.10, Z0), (77072, -24060, 78960, -21450)),            # doğu cephesi: right hand = +y
    west=(at(79481.60, Z0), (78960, -24060, 80860, -21450)),            # batı cephesi: right hand = -y
    south=(at(81809.50, Z0), (80860, -24060, 84130, -21450)),           # güney cephesi: right hand = +x
    north=(at(86708.50, Z0), (84130, -24060, 87500, -21450)),           # kuzey cephesi: right hand = -x
    site=(at(43266.80, -22148.60, 25), (42740, -23000, 44300, -21450)), site2=(at(44744.38, -22148.60, 25), (44300, -23000, 45610, -21450)))


def load():
    d = dwg.load(DWG, OUT)
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}


_B = {}
CUT_AA, CUT_BB = -1.227, 5.339                # section lines (roof plan, layer MERBAS)


@once
def build():
    """the whole site"""
    from projects.real13 import building, openings
    if "w" not in _B:
        d, sh = load(); w = World(); b, X = building.build(sh, True); w.place(b, Frame(), "building"); w.notes["moves"] = list(openings.MOVES); _B["w"] = w
        try:
            from projects.real13 import ground; ground.build(w, sh, X)
        except ImportError:
            pass
    return _B["w"]
