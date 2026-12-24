"""real04: two twin blocks (4 villas) stepping down one plot. Every position comes from a drawn entity (its DWG handle)."""
import math, os, sys
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, split
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from clay import dwg, solid as S
from clay.sheet import Sheet
from clay.solid import Frame, Plane
from clay.world import World

DWG = os.environ.get("CLAY_DRAWINGS", "/home/user/old/old_run/projects") + "/real04/deneme1.dwg"
OUT = os.environ.get("CLAY_OUT", "/home/user/work") + "/real04"

# ---- levels, absolute metres (see understanding.md)
LOW, MID, TOP = 40.00, 43.00, 46.00          # the three platforms: finished level marks on the site plan
POOLS = ("2F8D0", "2F8CD", "2FA20", "2F88D")
BASE = 34.0                                  # underside of the modelled earth


def load():
    d = dwg.load(DWG, OUT)
    # site plan (final version, frame 4): drawn in cm; local origin near the south-west corner
    site = Sheet(d, Frame((716200, 4488300), scale=100), (715486, 4486031, 721489, 4493909), "site plan")
    return d, site


def blocks(site):
    """each twin block's place on the site, from the villa outlines: local origin = garden front, left end;
    x runs along the garden front, y from the garden front (0) to the entrance front (12.00)"""
    lower = Frame.on(site.pts("2FB7C")[3], site.pts("2F890")[3], dz=LOW)
    upper = Frame.on(site.pts("2FB7D")[3], site.pts("2F8C8")[3], dz=MID)
    return {"lower block": lower, "upper block": upper}


# ------------------------------------------------------------------ the ground
def site_areas(site):
    """the plot split into its platforms, along the drawn wall faces and entrance fronts"""
    plot = site.poly("2F894")
    v = {k: site.pts(k) for k in ("2F890", "2FB7C", "2F8C8", "2FB7D", "2F8A9", "2F8AB")}

    def ext(p, q, n=60):
        p, q = np.asarray(p), np.asarray(q); u = (q - p) / np.linalg.norm(q - p)
        return LineString([p - u * n, q + u * n])
    front1 = ext(v["2F890"][0], v["2FB7C"][0])                 # entrance front of the lower block, both ways
    front2 = ext(v["2F8C8"][0], v["2FB7D"][0])                 # entrance front of the upper block
    w1, w2 = v["2F8A9"], v["2F8AB"]                            # the two retaining walls along the drive: outer faces
    a, b, c, e = w1[3], w1[4], w2[0], w2[5]
    u = (b - a) / np.linalg.norm(b - a); t = (e - c) / np.linalg.norm(e - c)
    south = LineString([a - 20 * u, a, b, c, e, e + 20 * t])
    side = lambda g, l, p: next(q for q in split(g, l).geoms if q.buffer(1e-6).contains(Point(p)))
    drive_s = side(plot, south, (20, 5.0))
    rest = side(plot, south, (15, 20))
    low = side(rest, front1, (4, 20)); r = side(rest, front1, (22, 20))
    mid = side(r, front2, (22, 20)); top = side(r, front2, (38, 25))
    return dict(plot=plot, drive=drive_s, low=low, mid=mid, top=top, front1=front1, front2=front2,
                rail=[tuple(p) for p in (a, b, c, e)])


# finished land and road level marks on the plot line (red marks): corners and three points between
def edge_levels(site):
    c = site.pts("2F894")[:4]                                  # SE, NE, NW, SW
    ring = LineString([c[3], c[0], c[1], c[2], c[3]])
    marks = [(tuple(c[3]), 40.0), ((22.3, 1.7), 43.0), (tuple(c[0]), 46.0), ((42.0, 23.6), 45.0), (tuple(c[1]), 44.0),
             ((17.5, 34.3), 40.0), (tuple(c[2]), 37.0)]
    # the marks between the corners: the cross of the mark symbol, taken from the drawing
    sym = []
    for e in site.ents(layer="VAZİYET PLANI KOT SEMBOL.*", kind="circle"):
        p = site.pts(e); sym.append((p.min(0) + p.max(0)) / 2)
    marks = [(min(sym, key=lambda q: np.hypot(*(q - np.asarray(p)))) if k in (1, 3, 5) else np.asarray(p), z)
             for k, (p, z) in enumerate(marks)]
    s = [0.0 if k == 0 else ring.project(Point(p)) for k, (p, z) in enumerate(marks)] + [ring.length]
    z = [m[1] for m in marks] + [40.0]
    A = np.array([[1, *m[0]] for m in marks]); co, *_ = np.linalg.lstsq(A, [m[1] for m in marks], rcond=None)
    plane = Plane(*co)

    def on_edge(x, y):
        return float(np.interp(ring.project(Point(x, y)), s, z))

    def land(x, y):
        """land outside: the plane through the marks, shifted so that it meets the plot line at its drawn level"""
        q = ring.interpolate(ring.project(Point(x, y)))
        return plane(x, y) + on_edge(q.x, q.y) - plane(q.x, q.y)
    return ring, on_edge, land


def drive_level(a, on_edge):
    """the drive and parking along the road: its outer edge follows the road marks 40-43-46, its inner edge meets the
    43.00 court between the blocks and the 46.00 drive of the upper block"""
    r = np.array(a["rail"]); w, m1, m2, e = r
    court = w + (np.array([23.303, 8.842]) - w)                # end of the paved court, from its hatch
    u = (e - w) / np.linalg.norm(e - w)
    s = lambda p: float(np.dot(np.asarray(p) - w, u))
    inner = ([0, s(m1), s(court), s(e), 100], [LOW, MID, MID, TOP, TOP])
    n = np.array([-u[1], u[0]]); ease = np.linspace(-1, 1, 9)  # the change of slope is rounded over 2 m, as any drive is built

    def z(x, y):
        p = np.array([x, y]); t = float(np.dot(w - p, n))      # distance outwards from the wall line
        q = p - n * 0                                          # foot on the plot line, along the normal
        L = 5.05                                               # the strip is about 5 m wide
        o = p - n * (L - t)
        k = min(max(t / L, 0), 1)
        return (1 - k) * float(np.mean(np.interp(s(p) + ease, *inner))) + k * on_edge(*o)
    z.direction, z.breaks = (w, u), [0, s(m1), s(court), s(e), s(np.array([22.3, 1.7]))]
    return z


def block_model():
    """step 1: each building as a mass on the stepped ground"""
    d, site = load(); w = World(); a = site_areas(site); ring, on_edge, land = edge_levels(site)
    for n, lv in (("low", LOW), ("mid", MID), ("top", TOP)):
        w.add(f"platform {lv:.2f}", S.prism(a[n], BASE, lv), kind="ground")
    z = drive_level(a, on_edge)
    w.add("drive", S.ribbon(a["drive"], z, BASE, z.direction, z.breaks), kind="ground")
    for n, f in blocks(site).items():
        L = 15.172
        w.add("basement and ground floor", f.solid(S.prism(box(0, 0, L, 12), -0.15, 6.0)), n, "mass")
        eave = box(-.5, -.5, L + .5, 12.5); br = box(1.5, 1.5, L - 1.5, 10.5)
        pl = [Plane.from_edge(p, q, 6.65, 1.70 / 2.0, (L / 2, 6)) for p, q in
              (((-.5, 0), (-.5, 1)), ((L + .5, 0), (L + .5, 1)), ((0, -.5), (1, -.5)), ((0, 12.5), (1, 12.5)))]
        top = [Plane.from_edge((1.5, 0), (1.5, 1), 8.35, 1.4386 / 6.086, (L / 2, 6)), Plane.from_edge((L - 1.5, 0), (L - 1.5, 1), 8.35, 1.4386 / 6.086, (L / 2, 6))]
        w.add("roof", f.solid(S.under_roof(eave, 6.0, pl + top)), n, "mass")
    for h in POOLS:
        lv = LOW if h in ("2F8D0", "2F8CD") else MID
        for p in w.parts:
            if p.group == "site":
                p.solid = S.cut(p.solid, S.prism(site.poly(h), lv - 1.4, lv + 1))
    return w


def build(house_only=False):
    """the whole site: the twin block modelled once, placed twice, on the ground"""
    from projects.real04 import house, ground
    d, site = load(); w = World()
    ground.build(w, site, [f.geom(box(0, 0, house.L, house.D)) for f in blocks(site).values()])   # the drawn outlines differ from it by under 1 cm
    h = house.build(d)
    for n, f in blocks(site).items():
        w.place(h, f, n)
    return w


if __name__ == "__main__":
    w = build()
    w.report(); print([round(float(v), 2) for v in w.bounds()])
