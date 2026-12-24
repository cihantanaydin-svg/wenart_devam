"""real07: the villa, modelled once in its own frame (x from the garage wall, y from the entrance front, z = written levels).
Plans give x and y, the facades and sections give z. Numbers in this file are written dimensions and level marks or the exact
ends of drawn lines; the sheet they come from stands beside them."""
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
from clay import solid as S, parts as P
from clay.roof import gutter
from clay.sheet import noded
from clay.solid import Plane
from clay.world import World
from projects.real07 import model as M
from projects.real07.openings import GF, FF, FOOT, SIDE, walls, windows, doors

# levels (level marks; section A-A and B-B)
WALK, STEP = 0.15, 0.325                      # raised walk round the house, step of the terrace
BEAM, SLAB, TOP = 2.40, 2.90, 3.00            # above each floor: underside of the beams, of the slab, next floor
RF = 6.50                                     # top of the roof slab
BAND, RELIEF = 0.15, 0.10                     # surround of the openings (söve): 15 wide, 10 cm out of the wall (plans, sections)
TERRACE = box(5.5, 11.7, 16, 14.7); BALCONY = box(8.7, 11.7, 12.8, 14.7)
STAIR = box(6.45, 3.3, 9.7, 5.5); VOID = box(9.3, 0.2, 11.55, 2.0)                     # stair and gallery (GALERI) on the first floor plan
POOL = box(6.7, 16.9, 14.7, 21.9)             # 2.20 m from the piers: written on the ground floor plan, and so in section B-B; site, roof and first floor plan have 2.10
B, G, F, R = "0 base", "1 ground floor", "2 first floor", "3 roof"
RUN_ON = box(6.0, -.8, 9.0, 7.5)             # behind this line the garage roof runs against the house wall


def normal(side):
    ux, uy = SIDE[side]; return np.array([uy, -ux], float)


def lines(s, layer, bx, color=None):
    return [s.line(e) for e in s.ents(layer=layer, kind="line", box=bx, color=color)]


def cells(cuts, z0, z1, sash, rows, bar=0.05, thin_=0.025):
    """the usual window of this project as an outline in (u, z): 5 cm frame and posts, sashes with 2.5 cm more, 2 cm glazing bars"""
    fr = [box(cuts[0], z0, cuts[-1], z1)]; hole = []; ring = []
    for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        l = a + (bar if k == 0 else bar / 2); r = b - (bar if k == len(cuts) - 2 else bar / 2); t = z1 - bar; lo = z0 + (bar if z0 > 0.6 or not sash[k] else 0)
        q = box(l, lo, r, t)
        if sash[k]:
            ring.append(q - q.buffer(-thin_, join_style=2)); q = q.buffer(-thin_, join_style=2)
        hole.append(q - unary_union([box(l, z - .01, r, z + .01) for z in rows] or [Polygon()]))
    g = unary_union(hole)
    return fr[0] - g, g, unary_union(ring)


def frame_of(o, sh):
    """the joinery of an opening: as its facade draws it, or the usual pattern where the facade hides it"""
    w, h = o["u1"] - o["u0"], o["z1"] - o["z0"]; r = (o["u0"], o["z0"], o["u1"], o["z1"])
    if o["drawn"] and o.get("facade", True):                        # only where the facade has the opening at the place of the plan
        s = sh[o["side"]]; ls = [l for l in lines(s, "DOĞRAMA", (r[0] - .01, r[1] - .01, r[2] + .01, r[3] + .01), [2, 6]) if min(abs(np.diff(np.asarray(l.coords), axis=0)[0])) < 1e-3]
        if sum(l.length for l in ls) > 3 * (w + h):
            return (*P.joinery(ls, r), Polygon())
    if o.get("cuts"):
        return cells(o["cuts"], o["z0"], o["z1"], [True, False, True], [])
    n = max(1, round(w / 0.9)); rows = [o["z0"] + h * f for f in (.35, .65)] if h > 1 else []
    return cells(list(np.linspace(o["u0"], o["u1"], n + 1)), o["z0"], o["z1"], [True] * n, rows)


def set_window(w, o, sh, storey, name, foot):
    """frame, glass and surround of one opening in its wall"""
    fr, gl, sa = frame_of(o, sh); u = SIDE[o["side"]]; d = float(o["p"] @ normal(o["side"]))
    w["frames"] += [S.upright(fr, u, d - .025, d + .025), S.upright(sa, u, d - .035, d + .035)]; w["glass"].append(S.upright(gl, u, d - .01, d + .01))
    if o.get("band"):
        face = d + o["to_face"]; g = P.surround((o["u0"], o["z0"], o["u1"], o["z1"]), BAND, o["band"])
        w["bands"].append(S.upright(g, u, face, face + RELIEF))
        # sill board: 3 cm thick, 4 cm over the wall inside and over the surround outside (1:20 detail; its edges are on the plans)
        w["bands"].append(S.upright(box(o["u0"] + .04, o["z0"], o["u1"] - .04, o["z0"] + .03), u, d + o["to_in"] - .04, face + RELIEF + .04))


# ------------------------------------------------------------------ the storeys
def storey(w, sh, k, z):
    """walls with their openings, beams, windows and doors of one floor"""
    s, foot = sh[k], FOOT[k]; name = G if k == "ground" else F; ws, flue = walls(s, foot); inside = [q for q in ws if foot.buffer(.01).contains(q)]
    wins = windows(s, foot, sh, z); hinged, op, joints = doors(s, ws, foot); acc = dict(frames=[], glass=[], bands=[]); holes = []; leaves = []; cases = []
    for o in wins:
        if o["side"] is None:                                        # the small window of the bathroom to its air shaft
            m = (o["p"] + o["q"]) / 2; g = min(op, key=lambda g: g[0].distance(Point(m)))[0]; holes.append((g, o["z0"], o["z1"]))
            fr, gl = P.window(o["p"], o["q"], o["z0"], o["z1"], depth=.05, bar=.05); acc["frames"].append(fr); acc["glass"].append(gl); continue
        if o["w"] < 0.8 and o["w"] > 0.75:                           # side panel of the entrance door: part of the door below
            continue
        near = [f for f in inside if f.distance(LineString([o["p"], o["q"]])) < .06]
        lo, hi = wall_faces(o, near, op, foot); o["to_face"] = hi - float(o["p"] @ normal(o["side"])); o["to_in"] = lo - float(o["p"] @ normal(o["side"]))
        u = np.array(SIDE[o["side"]], float); n = normal(o["side"]); hole = Polygon([u * a + n * b for a, b in ((o["u0"], lo), (o["u1"], lo), (o["u1"], hi), (o["u0"], hi))])
        if o["w"] > 3.4:                                             # garage door: rolling shutter behind the opening
            holes.append((hole, z, o["z1"])); leaves.append(S.upright(box(o["u0"], z, o["u1"], o["z1"]), u, float(o["p"] @ n) - .045, float(o["p"] @ n) - .015))                 # roller shutter: slats of 12 cm, 2 cm behind the wall face
            leaves += [S.upright(box(o["u0"], a, o["u1"], a + .105), u, float(o["p"] @ n) - .02, float(o["p"] @ n) + .005) for a in np.arange(z, o["z1"] - .1, .12)]; continue
        if k == "ground" and o["side"] == "west" and o["w"] > 2.6:    # garage window: 70 cm high on its label and in section A-A, 60 on the west facade
            o["z0"] = o["z1"] - 0.70; o["facade"] = False; o["cuts"] = [o["u0"], o["u0"] + .775, o["u1"] - .775, o["u1"]]
        tall = o["side"] == "east" and o["w"] < 1.3
        o["band"] = "lrtb"
        if tall:                                                     # two glazed units one above the other in one surround (east facade); beam and slab edge between them
            holes.append((hole, z, z + BEAM)); tall_window(acc, sh, o, hi, z); continue
        holes.append((hole, o["z0"], o["z1"])); set_window(acc, o, sh, name, "", foot)
    for g, wd, t in op:                                              # sliding doors to terrace and balcony
        x0, y0, x1, y1 = g.bounds
        if abs(y1 - 11.7) < .01 and wd > 2:
            u0, u1 = -x1, -x0; e = u1 - u0; rows = [z + .025 + .575 * q for q in (1, 2, 3)]
            cuts = [u0, u0 + .825, (u0 + u1) / 2, u1 - .825, u1] if e > 3 else [u0, (u0 + u1) / 2, u1]
            fr, gl, sa = cells(cuts, z, z + BEAM, [False, True, True, False] if e > 3 else [True, True], rows)
            holes.append((g, z, z + BEAM)); acc["frames"] += [S.upright(fr, (-1, 0), 11.575, 11.625), S.upright(sa, (-1, 0), 11.565, 11.635)]; acc["glass"].append(S.upright(gl, (-1, 0), 11.59, 11.61))
    for q in hinged:
        if q["gap"] is None:
            raise ValueError("door without a gap")
        g, wd, t = q["gap"]; h = float(q["written"].split("/")[1]) / 100
        if wd > 1.5:                                                 # entrance: door and side panel in one frame, 2.20 high on the north facade
            holes.append((g, z, z + 2.20)); leaves.append(entrance(sh)); continue
        if h > 2.3:                                                  # back door of the laundry: shown closed, with the panes that section A-A draws (there 5 cm to the right)
            x0, y0, x1, y1 = g.bounds; ls = [LineString(np.asarray(l.coords) - [.05, 0]) for l in lines(sh["aa"], "DOĞRAMA", (4.5, .45, 5.5, 2.95), [2])]
            ls = [l for l in ls if min(abs(np.diff(np.asarray(l.coords), axis=0)[0])) < 1e-3]; fr, gl = P.joinery(ls, (x0, z, x1, z + h), bar=.06)
            holes.append((g, z, z + h)); leaves += [S.upright(fr, (1, 0), -(y0 + y1) / 2 - .03, -(y0 + y1) / 2 + .03), S.upright(gl, (1, 0), -(y0 + y1) / 2 - .01, -(y0 + y1) / 2 + .01)]; continue
        holes.append((g, z, z + h)); bx = g.bounds; along_x = bx[2] - bx[0] > bx[3] - bx[1]
        if q["leaf"] is not None:
            leaves.append(P.panelled(q["leaf"], z + .005, z + h - .055, [(.14, .849), (1.042, 1.142), (1.242, 1.95)]))      # fields as section A-A draws them
        a0, a1 = (bx[0], bx[2]) if along_x else (bx[1], bx[3]); c0, c1 = (bx[1], bx[3]) if along_x else (bx[0], bx[2])
        jamb = [f for f in joints if 2 * f.area / f.length < .05 and .15 < f.length / 2 - .05 < .32 and f.distance(g) < .03 and min(f.bounds[2] - f.bounds[0], f.bounds[3] - f.bounds[1]) > .04]
        js = unary_union(jamb)
        if len(jamb) >= 2:
            cases.append(S.prism(js, z, z + h) + S.prism(js.convex_hull, z + h - .05, z + h))
    # round heads between hall, living and dining (KEMER): the round one is drawn in section A-A
    for g, wd, t in op:
        x0, y0, x1, y1 = g.bounds
        if k == "ground" and abs(wd - 1.6) < .01 and y0 > 5:
            holes.append((g, z, z + BEAM, S.upright(S.arched(x0, x1, z, 2.10, 2.90), (1, 0), -y1 - .01, -y0 + .01)))
        if k == "ground" and abs(wd - 2.7) < .01:
            holes.append((g, z, z + BEAM, S.upright(S.arched(y0, y1, z, 2.50, 2.90), (0, 1), x0 - .01, x1 + .01)))
    wall = P.openings(inside, z, z + SLAB, [h[:3] for h in holes if len(h) == 3])
    for h in holes:
        if len(h) == 4:
            wall = (wall + S.prism(h[0].buffer(.002, join_style=2), z, z + SLAB)) - h[3]
    for f in flue:
        wall = wall - S.prism(f, z - 1, z + 9)
    for e in s.ents(kind="circle", box=(11.7, 1.6, 12.4, 2.4)):        # two round pipes in the kitchen flue (plans, roof plan)
        if .14 < np.ptp(s.pts(e)[:, 0]) < .18:
            wall = wall - S.prism(s.poly(e), z - 1, z + 9)
    # beams (sections): 25 cm wide under the slab along the outer walls, 5 cm wider than the walls
    ring = foot - foot.buffer(-.25, join_style=2)
    wall = wall + (S.prism(ring, z + BEAM, z + SLAB) - S.union([S.prism(h[0].buffer(.06, join_style=2), z, h[2]) for h in holes if len(h) == 3 and h[2] > z + BEAM]))
    if k == "ground":
        wall = wall + S.prism(box(11.75, 6.40, 15.75, 6.65), z + BEAM, z + SLAB)
        w.add("walls, columns and beams", wall, storey=name, kind="wall")
    else:
        wall = wall + S.prism(box(11.75, 5.50, 15.75, 5.75), z + BEAM, z + SLAB)
        w.add("walls, columns and beams", wall, storey=name, kind="wall")
    w.add("window frames", S.union(acc["frames"]), storey=name, kind="frame"); w.add("glass", S.union(acc["glass"]), storey=name, kind="glass")
    w.add("surrounds of the openings", S.union(acc["bands"]), storey=name, kind="wall")
    w.add("doors", S.union(leaves), storey=name, kind="door"); w.add("door frames", S.union(cases), storey=name, kind="door")
    return holes


def wall_faces(o, near, op, foot):
    """inner and outer face of the wall round an opening, along the facade's normal: from the gap in the wall, else from the walls beside it and the edge of the house"""
    n = normal(o["side"]); m = (o["p"] + o["q"]) / 2; g = [g for g, wd, t in op if g.contains(Point(m)) and abs(wd - o["w"]) < .02]
    c = np.vstack([np.asarray(f.exterior.coords) for f in g or near]) @ n; m = float(m @ n)
    if g:
        return min(c), max(c)
    p = (o["p"] + o["q"]) / 2; out = LineString([p, p + n * .5]).intersection(foot.boundary)
    return max(v for v in c if v < m - .02), float(np.array([out.x, out.y]) @ n)


def entrance(sh):
    """side panel and door in one frame, with their raised fields, the handle and the letter slot, from the north facade"""
    s = sh["north"]; x = lambda h: float(s.pts(h)[0, 0]); z0, z1 = GF, float(s.pts("596D5")[0, 1]); rect = box(x("596F0"), z0, x("596E1"), float(s.pts("596DE")[0, 1]))
    leaf = box(x("596EF"), z0, x("596ED"), z1) | box(x("596F4"), z0, x("596E0"), z1); fs = [f for f in polygonize(unary_union(noded(lines(s, "DOĞRAMA", (9.68, .6, 11.1, 2.62)), .002))) if f.area > 1e-5]
    outer = [Polygon(q.exterior) for q in S.polys(unary_union([f.buffer(1e-4) for f in fs])) if q.area > .05]; knob = s.poly(s.ents(layer="DOĞRAMA", kind="circle", box=(10.3, 1.2, 10.6, 1.5))[0])
    ring = unary_union(outer) - unary_union([o.buffer(-.028, join_style=2) for o in outer]); field = [o.buffer(-.10, join_style=2) for o in outer]
    return S.union([S.upright(rect - leaf, (1, 0), -.15, -.05), S.upright(leaf, (1, 0), -.12, -.07), S.upright(ring, (1, 0), -.07, -.055), S.upright(unary_union(field), (1, 0), -.07, -.055),
                    S.upright(box(10.646, 1.30, 10.874, 1.33) | knob, (1, 0), -.07, -.045)])


def tall_window(acc, sh, o, face, z):
    """one of the two units of the window beside the entrance; the band goes up on its left and over the top, on the right it meets the kitchen wall"""
    u = SIDE["east"]; d = float(o["p"] @ normal("east")); s = sh["east"]; hs = sorted({round(float(s.pts(e)[0, 1]), 3) for e in s.ents(layer="DOĞRAMA", kind="line", box=(.45, .5, 1.75, 5.95)) if abs(np.ptp(s.pts(e)[:, 1])) < 1e-3 and np.ptp(s.pts(e)[:, 0]) > .4 and e.color == 6})
    fr, gl, sa = cells([.5, 1.7], z, z + BEAM, [False], [q for q in hs if z < q < z + BEAM - .06]); acc["frames"].append(S.upright(fr, u, d - .025, d + .025)); acc["glass"].append(S.upright(gl, u, d - .01, d + .01))
    if z == FF:
        acc["bands"].append(S.upright(P.surround((.5, GF, 1.7, FF + BEAM), BAND, "lt"), u, face, face + .015))      # flat: neither plan nor the north facade shows it standing out


# ------------------------------------------------------------------ stair, terrace, porch
def stair(w):
    """18 risers of 16.66 (written 18 (27.5x16.66)): nine up to the landing at +2.00, nine back to +3.50; undersides from section A-A"""
    x = lambda k: 9.70 - .275 * k; r = 1.5 / 9; y0, y1, y2, y3 = 3.3, 4.35, 4.45, 5.5
    low = [S.prism(box(x(k + 1), y0, x(k), y1), 0, GF + r * (k + 1)) for k in range(8)] + [S.prism(box(7.197, y0, x(8), y1), 0, 2.0)]; land = S.prism(box(6.45, y0, x(8), y3) - box(7.197, y0, x(8), y1), 1.90, 2.0)
    low.append(S.prism(Polygon([(9.42, 3.3), (9.42, 3.2), (9.625, 3.2), (9.70, 3.275), (9.70, 3.3)]), 0, GF + r))          # the first step passes in front of the wall end
    up = [S.prism(box(x(8 - k), y2, x(7 - k), y3), 0, 2.0 + r * (k + 1)) for k in range(8)] + [S.prism(box(9.70, y2, 9.937, y3), 0, 3.40)]
    a = S.above(S.union(low), Plane.through((7.197, 0, 1.9), (9.45, 0, .535), (7.197, 1, 1.9))) ^ S.prism(box(0, 0, 20, 20), GF - .1, 9)
    b = S.above(S.union(up), Plane.through((8.368, 0, 2.41), (9.937, 0, 3.36), (8.368, 1, 2.41))) ^ S.prism(box(0, 0, 20, 20), 1.9, 9)
    w.add("stair", S.union([a, land, b]) - S.prism(box(6.44, 3.1, 9.95, y1), 0, GF), storey=G, kind="stair")
    # balustrade: three wooden rails on posts (section A-A), 5 cm wide on the edge of each flight (plans)
    rail = []
    def flight(y, xa, za, xb, zb, last):
        for t, h in ((0, .1165), (.35, .117), (last, .059)):
            rail.append(S.upright(Polygon([(xa, za - t - h), (xb, zb - t - h), (xb, zb - t), (xa, za - t)]), (1, 0), -y - .025, -y + .025))
    flight(4.325, 7.5, 2.90, 9.7, 1.567, .70); flight(4.475, 7.5, 2.963, 9.7, 4.394, .644)
    rail += [S.prism(box(7.40, 4.30, 7.50, 4.50), 2.0, 2.90), S.prism(box(9.6, 4.30, 9.70, 4.35), GF, 1.50), S.prism(box(9.70, 4.40, 9.80, 4.50), FF, 4.394)]      # posts 10 x 10 (section A-A)
    for z0, z1 in ((4.277, 4.394), (3.927, 4.044), (3.691, 3.75)):                                             # round the stairwell on the first floor
        rail.append(S.prism(box(9.70, 3.25, 9.75, 4.50) | box(9.30, 3.25, 9.75, 3.30), z0, z1))
        rail.append(S.prism(box(9.30, 2.0, 11.5, 2.05), z0, z1))
    rail += [S.prism(box(x0, y, x0 + .05, y + .05), FF, 4.394) for x0, y in ((9.70, 3.25), (9.30, 2.0), (10.40, 2.0), (11.45, 2.0))]
    w.add("stair and gallery rails", S.union(rail), storey=F, kind="guard")


def terrace(w, sh):
    """four piers with flat arches, the balcony over the middle bay, tiled lean-to roofs over the outer bays"""
    piers = [box(x, 14.4, x + .3, 14.7) for x in (5.5, 8.7, 12.5, 15.7)]
    def bay(u0, u1, spring, crown, z0, z1, side, d0, d1):
        g = box(u0, spring - .25, u1, z1) - S.arched(u0, u1, z0, spring, crown); return S.upright(g, SIDE[side], d0, d1)
    south = [bay(-a, -b, z, c, GF, FF - .1, "south", 14.4, 14.7) for a, b, z, c in ((8.7, 5.8, 2.996, 3.2), (12.5, 9.0, 2.983, 3.2), (15.7, 12.8, 2.996, 3.2))]
    ends = [bay(-14.4, -11.7, 2.94, 3.2, GF, FF - .1, "west", -x - .3, -x) for x in (5.5, 15.7)]
    w.add("terrace piers and arches", S.union([S.prism(unary_union(piers), -.475, FF - .1)] + south + ends), storey=G, kind="wall")
    top = box(5.8, 11.7, 15.7, 14.4); edge = TERRACE - top - unary_union(piers)
    w.add("terrace floor and step", S.prism(top, GF - .10, GF) + S.prism(top - box(5.9, 11.0, 15.6, 14.3), .325, GF) + S.prism(edge, -.475, STEP), storey=B, kind="slab")
    # the back door of the laundry stands 35 cm above the deck: a landing and one step, 1.30 wide on the south facade
    w.add("steps at the laundry door", S.prism(box(4.2, 6.7, 5.5, 7.6), 0, GF) + S.prism(box(4.2, 7.6, 5.5, 7.9), 0, STEP), storey=B, kind="stair", inferred="the south facade draws the landing and a step 1.30 m wide, the plan does not; the depth is mine")
    # first floor: side parapets with openings above, front opening with the balustrade
    up = [S.prism(box(x, 14.4, x + .3, 14.7), FF, RF - .1) for x in (8.7, 12.5)]
    up += [S.prism(box(x, 11.7, x + .2, 14.4), FF, 4.30) for x in (8.7, 12.6)]
    up += [bay(-14.4, -11.7, 5.94, 6.2, 4.3, RF - .1, "west", -x - .3, -x) for x in (8.7, 12.5)]
    up += [bay(-12.5, -9.0, 5.983, 6.2, FF, RF - .1, "south", 14.4, 14.7)]
    w.add("balcony piers, arches and parapets", S.union(up), storey=F, kind="wall")
    s = sh["south"]; ls = lines(s, "BLK-DOG", (-12.6, 3.55, -8.9, 4.4)); fs = polygonize(unary_union(noded(ls + [LineString([(x, 3.6), (x, 4.35)]) for x in (-9.0, -12.5)], .003)))
    w.add("balcony balustrade", S.upright(unary_union([f for f in fs if f.interiors]), (-1, 0), 14.65, 14.70), storey=F, kind="guard")
    pl = Plane.through((0, 14.9, 3.511), (0, 11.7, 4.251), (1, 14.9, 3.511)); low = pl.shift(-.052)
    for n, x0, x1, xw in (("west", 5.3, 8.7, 5.5), ("east", 12.8, 16.2, 15.8)):
        tile = S.above(S.under_roof(box(x0, 11.7, x1, 14.9), 3.3, [pl]), low); gable = S.under_roof(box(xw, 11.7, xw + .2, 14.7), FF, [low.shift(.005)])
        w.add(f"lean-to roof {n}", tile + S.prism(box(x0, 14.7, x1, 14.9), 3.40, 3.50) + S.under_roof(box(x0, 14.82, x1, 14.9), 3.45, [pl]), storey=F, kind="roof")
        w.add(f"lean-to gable {n}", gable, storey=F, kind="wall")


def porch(w):
    """two columns on stepped bases, beams with flat arches, a gable roof, a floor at +0.50 with three risers across the front"""
    A = box(8.6, -2.5, 12.2, 0) | box(11.75, -.5, 12.2, 1.7)
    w.add("porch floor and steps", S.prism(A, 0, GF) + S.prism(box(8.6, -2.8, 12.2, -2.5), 0, .334) + S.prism(box(8.6, -3.1, 12.2, -2.8), 0, .167), storey=B, kind="stair")
    col = []
    for x in (9.0, 11.5):
        col += [S.prism(box(x, -2.1, x + .3, -1.8), GF, 3.4), S.prism(box(x - .1, -2.2, x + .4, -1.7), GF, .7), S.prism(box(x - .05, -2.15, x + .35, -1.75), .7, .8)]
    under = lambda a, b: box(a, 2.6, b, 3.4) - S.arched(a, b, 0, 3.148 - 2.125 + np.sqrt(2.125 ** 2 - ((b - a) / 2) ** 2), 3.148)      # radius 2.125, crown 3.148 on three facades
    front, side = under(9.3, 11.5), under(-1.8, 0)
    col += [S.upright(front, (1, 0), 1.83, 2.07)] + [S.upright(side, (0, 1), x + .03, x + .27) for x in (9.0, 11.5)]                             # the column edge runs on beside the arch: the panel stands back
    w.add("porch columns and arches", S.union(col), storey=G, kind="wall")
    pl = [Plane.from_edge((8.6, 0), (8.6, 1), 3.553, .35, (10.4, 0)), Plane.from_edge((12.2, 0), (12.2, 1), 3.553, .35, (10.4, 0))]
    w.add("porch roof", S.under_roof(box(8.6, -2.5, 12.2, 0), 3.4, pl), storey=G, kind="roof")


def rosette(w, sh):
    """the round ornament in the gable of the porch, from its lines on the north facade"""
    s = sh["north"]; es = s.ents(layer="TARAMA", box=(9.9, 3.4, 10.9, 4.1)); c = [e for e in es if e.kind == "circle"]
    P0 = np.vstack([s.pts(e) for e in es]); m = (P0.min(0) + P0.max(0)) / 2; r = float((P0.max(0) - P0.min(0)).max() / 2)
    petals = [f for f in polygonize(unary_union(noded([s.line(e) for e in es if len(e.pts) > 1], .002))) if f.area > 2e-5]
    disk = Point(m).buffer(r, 48)
    w.add("rosette in the gable", S.upright(disk, (1, 0), 2.5, 2.515) + S.upright(unary_union([f.buffer(-.002) for f in petals[::1]]), (1, 0), 2.515, 2.525), storey=G, kind="wall")


# ------------------------------------------------------------------ roofs
def eaves(outline, house, z, on=None):
    """on: ground on which the roof meets a house wall, there is no moulding on that side. roof slab with its box eaves (1:20 detail): slab 10 cm, stepped down-stand 20 wide and 30 deep, closed ceiling, kerb under the rafters"""
    o = outline; i = lambda d: (o if on is None else o | on).buffer(-d, join_style=2)
    m = [S.prism(o, z - .10, z), S.prism(o - i(.20), z - .20, z - .05), S.prism(i(.05) - i(.20), z - .25, z - .15), S.prism(i(.10) - i(.20), z - .30, z - .20), S.prism(i(.15) - house, z - .30, z - .28)]
    return S.union(m)


def roofs(w, sh):
    main, garage = M.roofs(sh); first = FOOT["first"] | BALCONY; hole = unary_union([STAIR, VOID])
    w.add("first floor slab", S.prism((first | TERRACE) - hole, FF - .10, FF), storey=F, kind="slab")
    w.add("garage roof slab and eaves", eaves(garage.outline, box(-0.001, 0, 11.75, 6.7), FF, on=RUN_ON) - S.prism(first | box(6.2, -3, 20, 9), 0, 9), storey=R, kind="slab")
    w.add("main roof slab and eaves", eaves(main.outline, first, RF), storey=R, kind="slab")
    for n, r, z, cut in (("main", main, RF, None), ("garage", garage, FF, S.prism(first | box(6.2, -3, 20, 9), 0, 9))):
        shell = r.shell(M.TILES, out=M.OVER); o = r.outline if n == "main" else r.outline | RUN_ON; kerb = (o.buffer(-.01, join_style=2) - o.buffer(-.10, join_style=2)) & r.outline
        kb = S.union([S.under_roof(kerb & f.buffer(1e-3), z, [p.shift(-M.TILES + .002)]) for f, p in r.faces])
        gut = gutter(r.outline, M.OVER, z + .201)                                # 20 cm wide, 15 deep (sections and facades)
        shell = shell - S.prism(unary_union([box(*b) for b in SHAFT.values()]), 0, 12)
        if cut is not None:
            shell, kb, gut = shell - cut, kb - cut, gut - cut
        if n == "garage":                                                        # the box eaves in front of the house wall end at x = 6.20: closed with a board
            i = lambda d: o.buffer(-d, join_style=2) & box(6.15, -3, 6.2, 0)
            w.add("end board of the garage eaves", S.union([S.prism(i(.002), z - .2, z), S.prism(i(.05), z - .25, z - .2), S.prism(i(.1), z - .3, z - .25)] + [S.under_roof(i(.012) & f, z, [p.shift(-M.TILES + .001)]) for f, p in r.faces if f.intersects(i(.012))]),
                  storey=R, kind="slab", inferred="the open end of the box eaves beside the house wall is closed; the sheets show only its front")
        w.add(f"{n} roof", shell, storey=R, kind="roof"); w.add(f"{n} roof kerb", kb, storey=R, kind="slab"); w.add(f"{n} roof gutter", gut, storey=R, kind="roof")
    return main, garage


SHAFT = dict(main=(12.8, 5.5, 13.4, 6.2), kitchen=(11.65, 1.85, 12.25, 2.25), garage=(3.7, 1.5, 4.3, 2.1))      # chimneys on the roof plan


def chimneys(w, main, garage):
    """shaft, two bands, a plate and a pyramid (four facades); places from the roof plan"""
    for n, top, z0 in (("main", 8.80, RF), ("kitchen", 8.80, RF), ("garage", 5.325, FF)):
        b = x0, y0, x1, y1 = SHAFT[n]; g = box(*b); k = .10 if top > 6 else .075; e = lambda d: g.buffer(d, join_style=2)
        z = [top, top + k, top + (.2 if top > 6 else .2), top + (.3 if top > 6 else .275)]; plate = top + (.35 if top > 6 else .325)
        m = [S.prism(g, z0, plate), S.prism(e(.05), z[0], z[1]), S.prism(e(.05), z[2], z[3]), S.prism(e(.10), plate, plate + .05)]
        c = ((x0 + x1) / 2, (y0 + y1) / 2); q = np.asarray(e(.10).exterior.coords)[:4]
        m.append(S.M.hull_points(np.array([(*p, plate + .05) for p in q] + [(*c, plate + .45)])))
        r = main if top > 6 else garage                                                                        # flashing round the foot, lying on the tiles
        fl = e(.15); m.append(S.union([S.under_roof(fl & f, z0, [p.shift(.05)]) - S.under_roof((fl & f).buffer(.01), z0 - 1, [p.shift(-.05)]) for f, p in r.faces if f.intersects(fl)]))
        w.add(f"chimney {n}", S.union(m), storey=R, kind="wall")


# ------------------------------------------------------------------ base
def base(w, sh):
    foot = FOOT["ground"]
    w.add("ground floor slab", S.prism(foot, GF - .10, GF), storey=B, kind="slab")
    beams = (foot - foot.buffer(-.25, join_style=2)) | box(6.2, 0, 6.45, 6.7) | box(11.5, 6.4, 16, 6.65) | box(9.45, 3.3, 9.7, 4.35)
    w.add("foundation walls", S.prism(beams, -.30, GF - .10), storey=B, kind="wall", inferred="sections show them under some walls only; run under all outer walls")
    w.add("stone fill under the floor", S.prism((foot | box(5.8, 11.7, 15.7, 14.4)) - beams, 0, GF - .10) - S.prism(box(5.8, 11.7, 15.7, 14.4) - box(5.9, 11.0, 15.6, 14.3), .325, GF), storey=B, kind="ground")
    walk = Polygon([(-.8, -.8), (16.8, -.8), (16.8, 22.7), (4.2, 22.7), (4.2, 7.5), (-.8, 7.5)]) - box(12.2, -1, 17, .9)
    pool = POOL; keep = foot | TERRACE | box(8.6, -3.1, 12.2, 1.7) | box(0, -2.8, 3.7, 0) | box(4.2, 6.7, 5.5, 7.9)
    w.add("raised walk and pool deck", S.prism(walk - keep - pool.buffer(.60, join_style=2), 0, WALK), storey=B, kind="paving")
    # ramp to the garage: 2.80 long on both plans
    w.add("garage ramp", S.under_roof(box(0, -2.8, 3.7, 0), 0, [Plane.through((0, 0, GF), (0, -2.8, 0), (1, 0, GF))]), storey=B, kind="paving")


def pool(w):
    """section B-B: shell 20 cm, floor -1.40, water level with the deck, an overflow channel with a grating all round; four steps on the plan"""
    p = POOL; o = lambda d: p.buffer(d, join_style=2)
    shell = S.prism(o(.20), -1.75, WALK) - S.prism(p, -1.40, 1); rim = S.prism(o(.60) - o(.20), -.15, WALK) - S.prism(o(.40) - o(.20), 0, 1)
    st = [S.prism(box(6.7, 16.9, 6.95 + .25 * k, 21.9), -1.40, WALK - (k + 1) * (WALK + 1.40) / 5) for k in range(4)]
    w.add("pool shell", S.union([shell] + st), storey="4 garden", kind="wall"); w.add("pool rim with channel", rim, storey="4 garden", kind="paving")
    w.add("pool overflow grating", S.prism(o(.39) - o(.21), WALK - .08, WALK), storey="4 garden", kind="paving")
    w.add("pool water", S.prism(p, -1.40, WALK - .01) - S.union(st), storey="4 garden", kind="water")


def gazebo(w):
    """KAMELYA / PAVILION: 5 x 5 roof on four posts with flat arches"""
    z = .15; ro = box(-.8, 20.1, 4.2, 25.1); t = .242                                       # posts 24 cm on four facades (30 on the ground floor plan)
    w.add("gazebo floor", S.prism(ro, 0, z), storey="4 garden", kind="paving")
    X, Y = (-.3, 3.7 - t), (20.6, 24.6 - t); posts = [box(x, y, x + t, y + t) for x in X for y in Y]
    sp = lambda a, b: box(a, 2.1, b, 2.55) - S.arched(a, b, z, 2.15, 2.35)
    arc = [S.upright(sp(X[0] + t, X[1]), (1, 0), -y - t + .03, -y - .03) for y in Y] + [S.upright(sp(Y[0] + t, Y[1]), (0, 1), x + .03, x + t - .03) for x in X]
    w.add("gazebo posts and arches", S.union([S.prism(unary_union(posts), z, 2.55)] + arc), storey="4 garden", kind="garden")
    pl = [Plane.from_edge(a, b, 2.703, .35, (1.7, 22.6)) for a, b in (((-.8, 20), (-.8, 25)), ((4.2, 20), (4.2, 25)), ((0, 20.1), (4, 20.1)), ((0, 25.1), (4, 25.1)))]
    w.add("gazebo roof", S.under_roof(ro, 2.55, pl), storey="4 garden", kind="roof")


def beds(w):
    """two square beds for the palms and the long flower bed: outlines on the plans, a low edge so that they can be seen"""
    q = [box(6.7, 23.7, 8.1, 25.1), box(13.3, 23.7, 14.7, 25.1), box(-.8, 9.1, 2.8, 18.5)]
    w.add("flower beds", S.prism(unary_union([g - g.buffer(-.08, join_style=2) for g in q]), 0, .10), storey="4 garden", kind="garden", inferred="outline on the plans; the 10 cm high edge is mine")


def timber(w, sh, main, garage):
    """the roof timber exactly as the two sections draw it, 10 cm thick behind the section line; no sheet says how many frames follow. The eaves purlin runs all round"""
    out = []
    for k, bx, u, d, r, z in (("aa", (6.0, 6.5, 16.2, 8.6), (1, 0), -M.CUT_AA, main, RF), ("aa", (0, 3.5, 6.2, 5.2), (1, 0), -M.CUT_AA, garage, FF),
                              ("bb", (-14.8, 6.5, -M.CUT_BB[2], 8.7), (0, -1), -M.CUT_BB[0], main, RF), ("bb", (-M.CUT_BB[2], 6.5, -1.6, 8.7), (0, -1), -M.CUT_BB[1], main, RF)):
        s = sh[k]; ls = lines(s, "DUVAR|MB", bx if k == "aa" else (-14.8, 6.5, -1.6, 8.7), [2]); flat = lambda l: abs(l.coords[0][1] - l.coords[-1][1]) < 1e-3
        foot = [box(l.bounds[0], z, l.bounds[2], z + .09) for l in ls if flat(l) and abs(l.coords[0][1] - z - .09) < .012 and .12 < l.length < .45]      # sole plates on the slab
        g = unary_union([P.bars(ls)] + foot)
        if r is garage:                                            # the ties are drawn up to the plaster: carried on to the bare wall
            g = g.union(box(g.bounds[2] - .001, 0, 6.2, 9) & unary_union([box(q.bounds[2] - .1, q.bounds[1], 6.2, q.bounds[3]) for q in [g & box(g.bounds[2] - .1, z + .3, 7, 9)] for q in S.polys(q) if q.bounds[3] - q.bounds[1] < .13]))
        m = S.upright(g & box(bx[0], z, bx[2], 9), u, d - .12, d - .02)
        out.append(m ^ r.body(z, drop=M.TILES + .005))
    for r, z, cut in ((main, RF, None), (garage, FF, RUN_ON)):
        o = r.outline if cut is None else r.outline | cut; ring = lambda a, b: (o.buffer(-a, join_style=2) - o.buffer(-b, join_style=2)) & r.outline
        m = (S.prism(ring(.10, .24), z, z + .09) + S.prism(ring(.10, .20), z, z + .24)) ^ r.body(z, drop=M.TILES + .005)
        out.append(m if cut is None else m - S.prism(FOOT["first"] | BALCONY | box(6.2, -3, 20, 9), 0, 9))
    w.add("roof timber at the section lines", S.union(out), storey=R, kind="timber")


def build(sh):
    w = World()
    base(w, sh); storey(w, sh, "ground", GF); storey(w, sh, "first", FF); stair(w); terrace(w, sh); porch(w); rosette(w, sh)
    main, garage = roofs(w, sh); chimneys(w, main, garage); timber(w, sh, main, garage); pool(w); gazebo(w); beds(w)
    return w


if __name__ == "__main__":
    d, sh = M.load(); w = build(sh); w.report(); print([round(float(v), 2) for v in w.bounds()])
