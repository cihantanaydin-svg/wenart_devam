"""real07: one villa type placed twice (A and B block) on a flat plot. Every position comes from a drawn entity."""
import os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg, solid as S
from clay.sheet import Sheet, noded
from clay.solid import Frame
from clay.world import World, once

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real07/real07.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real07"

# The file is drawn in metres of paper: plans, sections and facades at 1:50, the site plan at 1:200, details at 1:20.
X, Y = 3907.0, -3055.0
at = lambda s, x, y: Frame((X + x / s, Y + y / s), scale=1 / s)
region = lambda x0, y0, x1, y1: (X + x0 / 100, Y + y0 / 100, X + x1 / 100, Y + y1 / 100)      # paper cm

# villa frame: x from the garage wall (0) to the kitchen wall (16.00), y from the entrance front (0) to the terrace piers (14.70),
# z = the written levels. Each sheet's origin is the corner of the same outer walls / columns (all at 1 mm).
SHEETS = dict(
    ground=(at(50, 50.548, 36.199), region(97, 62, 138, 127.6)), first=(at(50, 74.323, 36.199), region(144, 62, 185, 122.5)), roof=(at(50, 96.562, 36.199), region(190, 62, 230, 122.5)),
    aa=(at(50, 119.531, 53.469), region(234, 101, 277, 127)), bb=(at(50, 141.144, 34.609), region(234, 62.5, 285, 88)),
    south=(at(50, 163.664, 53.469), region(289, 101, 336, 127)), north=(at(50, 148.256, 34.609), region(289, 62.5, 336, 90)),
    west=(at(50, 198.379, 53.469), region(339, 101, 410, 127)), east=(at(50, 174.391, 34.609), region(339, 62.5, 410, 90)),
    site=(at(200, 90.0, 190.0), region(43, 91, 91.4, 127.6)))


def load():
    d = dwg.load(DWG, OUT)
    return d, {k: Sheet(d, f, b, k) for k, (f, b) in SHEETS.items()}


# ------------------------------------------------------------------ the two places
def fit(local, site):
    """the turn and shift (no scaling, no mirror) that lays points of the villa on points of the site plan"""
    l, s = np.asarray(local, float), np.asarray(site, float); cl, cs = l.mean(0), s.mean(0)
    U, _, V = np.linalg.svd((l - cl).T @ (s - cs)); R = V.T @ U.T
    assert np.linalg.det(R) > 0, "the site plan shows the villa mirrored"
    f = Frame(cs - R @ cl, np.arctan2(R[1, 0], R[0, 0]))
    return f, float(np.abs(f.out(l) - s).max())


# main roof outline: the same six corners on the roof plan (lines 4FF81, 4FF75.. ) and on the site plan
ROOF = dict(plan=("50DDA", "50DD5", "50DD8", "50DD7", "50DE0", "50DDE", "50DDD", "50DDB"),
            A=("731BD", "731B8", "731BB", "731BA", "731C3", "731C1", "731C0", "731BE"),
            B=("72E9F", "72E9A", "72E9D", "72E9C", "72EA5", "72EA3", "72EA2", "72EA0"))


def places(sh, say=False):
    """A and B block on the site: fitted on the middle points of the hips and valleys, which both sheets draw"""
    mid = lambda s, h: s.pts(h).mean(0); out = {}
    for n in "AB":
        f, r = fit([mid(sh["roof"], h) for h in ROOF["plan"]], [mid(sh["site"], h) for h in ROOF[n]]); out[n + " block"] = f
        if say:
            print(f"  {n} block: turned {np.degrees(f.a):.2f} deg, origin {f.o.round(3)}, worst point {r*1000:.1f} mm")
    return out


# ------------------------------------------------------------------ the roofs (surface = the roof lines of the facades)
CUT_AA, CUT_BB = 3.76, (11.94, 13.46, 7.82)  # the section lines: middle of the dotted circles on the plans (B-B steps from x = 11.94 to 13.46 at y = 7.82)
BASE = -2.2                                  # underside of the modelled earth
SLOPE = 0.33                                 # facade lines: 8.659 - 6.721 over 5.874 m
EAVE = dict(main=6.777, garage=3.777)        # roof surface above the drawn eaves outline (80 cm outside the walls); the ridges come out at 8.65 and 5.15 as written
TILES, OVER = 0.105, 0.231                  # roof covering, measured vertically; rafters and tiles run 23 cm past the eaves outline into the gutter (sections)
GARAGE_ROOF = ("44536", "4453E", "44540", "44793", "44794", "44795")      # on the first floor plan: there it runs up to the house walls


def roofs(sh):
    from clay.roof import Roof
    s = sh["roof"]
    main = Roof([s.line(e) for e in s.ents(layer="ÇATI", kind="line")], EAVE["main"], SLOPE)
    f = sh["first"]; x1 = f.pts("4453E")[:, 0].max(); P = {h: f.pts(h) for h in GARAGE_ROOF}      # closed at the stair wall, x = 6.20; what lies inside the house is cut off later
    far = lambda h: P[h][P[h][:, 0].argmax()]
    garage = Roof([LineString(P[h]) for h in GARAGE_ROOF] + [LineString([far(h), (x1, far(h)[1])]) for h in ("44793", "44794")] + [LineString([(x1, P["44540"][:, 1].min()), (x1, P["44540"][:, 1].max())])],
                  EAVE["garage"], SLOPE, open_ends=[x1])
    return main, garage


def block_model():
    """step 1: masses on the flat plot"""
    d, sh = load(); w = World(); v = World(); main, garage = roofs(sh); g, s = sh["ground"], sh["site"]
    foot = box(5.5, 1.7, 16, 14.7) | box(0, 0, 12, 6.7)
    up = box(5.5, 1.7, 16, 11.7) | box(6.2, 0, 12, 6.7) | box(8.7, 11.7, 12.8, 14.7)
    v.add("ground floor", S.prism(foot, 0, 3.5)); v.add("first floor", S.prism(up, 3.5, 6.5)); v.add("main roof", main.body(6.2)); v.add("garage roof", garage.body(3.2) - S.prism(up, 0, 9))
    dx = box(-.8, 20.1, 4.2, 25.1); v.add("gazebo", S.union([S.under_roof(dx, 2.55, [S.Plane.from_edge(p, q, 2.703, .35, (1.7, 22.6)) for p, q in (((-.8, 20), (-.8, 25)), ((4.2, 20), (4.2, 25)), ((0, 20.1), (4, 20.1)), ((0, 25.1), (4, 25.1)))]),
          *[S.prism(box(x, y, x + .3, y + .3), 0, 2.6) for x in (-.3, 3.4) for y in (20.6, 24.3)]]))
    v.add("portico", S.prism(box(8.6, -2.5, 12.2, 0), 3.4, 3.55) + S.prism(box(9, -2.1, 9.3, -1.8) | box(11.5, -2.1, 11.8, -1.8), 0, 3.5))
    v.add("entrance steps", S.prism(box(8.6, -2.5, 12.2, 0), 0, .5))
    plot = Polygon(plot_ring(s))
    earth = S.prism(plot.buffer(12), -2.2, 0)
    for n, f in places(sh).items():
        w.place(v, f, n); q = f.geom(box(6.7, 16.8, 14.7, 21.8)); deck = f.geom(box(4.2, 7.5, 16.8, 22.6) | box(-.8, -.8, 8.6, 7.5) | box(12, .9, 16.8, 8))
        earth = earth - S.prism(q, -1.4, 1); w.add("deck " + n, S.prism(deck - q, 0, .15))
    w.add("earth", earth, kind="ground"); w.add("garden wall", S.prism(plot - plot.buffer(-.2, join_style=2), 0, 1.0))
    return w


PLOT = ("72E20", "72E0D", "72E10", "72E13", "72E15", "72E19", "72E1C")


def plot_ring(s):
    """the plot's corners from its seven boundary lines"""
    r = [f for f in polygonize(unary_union(noded([s.line(h) for h in PLOT])))]
    assert len(r) == 1
    return np.asarray(r[0].exterior.coords)


_V = {}


def villa(sh):
    """the villa in its own frame, built once"""
    if "v" not in _V:
        from projects.real07 import villa as V
        _V["v"] = V.build(sh)
    return _V["v"]


@once
def build():
    """the whole site: the villa modelled once, placed twice, on the flat plot"""
    from projects.real07 import ground
    d, sh = load(); w = World(); fr = places(sh)
    ground.build(w, sh, fr)
    for n, f in fr.items():
        w.place(villa(sh), f, n)
    return w


if __name__ == "__main__":
    places(load()[1], True); w = build(); w.report(); print([round(float(v), 2) for v in w.bounds()])
