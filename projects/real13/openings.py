"""real13: walls and openings. A plan gives place and width of an opening (wall ends that face each other), the facade gives its shape, heights and bars"""
import re
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union, polygonize
from clay import parts as P, solid as S
from clay.sheet import gaps, noded

BOX = (-6.2, -11, 17.5, 1.2)
# right hand of each facade in the plan, and the direction it looks at us. A place on a facade is (u, z); d = distance along the outward direction
SIDE = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1)}
OUT = {k: (u[1], -u[0]) for k, u in SIDE.items()}


def up(side, g, d0, d1):
    """an outline on a facade (u, z) raised between the planes d0 and d1 (north: y, south: -y, east: x, west: -x)"""
    return S.upright(g, SIDE[side], d0, d1)


def walls(s, extra=()):
    """closed shapes of the wall and column lines -> (walls, columns). Shapes wider than a wall are rooms, small triangles are section arrows"""
    es = s.ents(layer="DUVAR|KOLON", kind=["line", "poly"], box=BOX); fs = s.faces(es, extra=extra, tol=.006); W, C = [], []
    for f in fs:
        c = f.centroid; tri = len(f.exterior.coords) == 4 and f.area < .20
        if 2 * f.area / f.length > .252 or tri and (c.x < -2.4 or c.y > .2 or c.y < -9.6 or c.x > 16.4):
            continue
        if tri and f.area > .10: continue                         # the pipe shafts (T.B.) in the corners of the stair hall are hollow
        q = f.simplify(1e-3); b = f.bounds; r = sorted((b[2] - b[0], b[3] - b[1]))
        (C if len(q.exterior.coords) == 5 and (abs(r[0] - .30) < .005 and abs(r[1] - .60) < .005 or abs(r[1] - 2.05) < .005) else W).append(f)
    return W, C


def doors(s, G):
    """gaps that carry a door label -> [(outline, width, label)]"""
    T = [(s.pts(e)[0], e.text.replace("\n", " ")) for e in s.ents(kind="text") if re.match(r"[Kk]\d", e.text.strip())]; out = []
    for g, w, t in G:
        lab = sorted((g.distance(Point(p)), x) for p, x in T)
        if min(abs(w - v) for v in (.8, .9, 1.0)) < .012 and t < .27 and lab and lab[0][0] < .75:
            out.append((g, w, lab[0][1]))
    return out


JOIN = "KAPI-GOR|PENCERE|tar"                                                 # window and door lines on the facades (blue)


def lines(s, layer, bx, sym=True):
    """straight and curved lines of a facade inside a box, without the opening signs (slanted single lines)"""
    out = []
    for e in s.ents(layer=layer, kind=["line", "poly", "arc", "circle", "ellipse"], box=bx):
        q = s.pts(e)
        if e.layer == "tar" and len(q) < 7:                      # strokes that mean glass; the long closed ones are the inner line of a sash
            continue
        if len(q) < 2 or q[:, 0].min() < bx[0] - .02 or q[:, 0].max() > bx[2] + .02 or q[:, 1].min() < bx[1] - .02 or q[:, 1].max() > bx[3] + .02:
            continue
        out.append(LineString(s.curve(e)))
    return out


def shape(s, u, z0, z1, w, reach=.30, frame="DUVAR|1-UYGULAMA|KOLON|MERDIVEN|MERD"):
    """one opening as a facade draws it near the place u: (outline of the opening, outline of the band round it or None, blue lines)"""
    bx = (u - w / 2 - reach, z0, u + w / 2 + reach, z1); blue = lines(s, JOIN, bx); all_ = unary_union(blue)
    other = [l for l in lines(s, frame, bx)]; fs = [Polygon(f.exterior) for f in polygonize(unary_union(noded(other + blue, .004)))]; full = unary_union([f.buffer(1e-4) for f in fs])
    rings = [Polygon(f.exterior) for f in polygonize(unary_union(noded(other, .004)))] if other else []; rings = sorted((f for f in rings if f.buffer(.012).covers(all_)), key=lambda f: f.area)
    if rings:
        return rings[0], (rings[1] if len(rings) > 1 else None), blue
    return max(S.polys(unary_union([Polygon(f.exterior).buffer(2e-3, join_style=2) for f in polygonize(unary_union(noded(blue, .004)))]).buffer(-2e-3, join_style=2)), key=lambda f: f.area), None, blue


MOVES = []                                                                # every opening carried from the facade to its place on the plan: (side, box on the facade, range there, range on the plan)


def note(side, g, a, b, reach=.03):
    x0, z0, x1, z1 = g.bounds; MOVES.append((side, (x0 - reach, z0 - reach, x1 + reach, z1 + reach), a, b))


def moved(g, a, b, dz=0.0):
    """an outline (or line) on the facade carried from its drawn range a = (u0, u1) to the range b of the plan"""
    k = (b[1] - b[0]) / (a[1] - a[0]); return shapely.transform(g, lambda p: np.c_[b[0] + (p[:, 0] - a[0]) * k, p[:, 1] + dz])


def framed(side, parts, m, op=None, depth=.04, grow=.012, move=None):
    """frame fields raised about the plane m, each a little less deep than its neighbour; op: the opening, the frame reaches a little into the wall round it"""
    out = [up(side, move(f) if move else f, m - depth + s, m + depth - s) for f, s in parts]
    if op is not None: out.append(up(side, op.buffer(grow, join_style=2) - op, m - depth, m + depth))
    return S.union(out)
