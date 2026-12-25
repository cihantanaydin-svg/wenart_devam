"""real18: the plot (15 x 30 m) on a street that falls 2.40 m along its front. Written levels: corners of the plot, corners of the house, axis of the road (site plan); finished ground round the house
from the four facades and both sections: 0.00 on the entrance side (the bank there is dug away, KAZI), -0.85 to -0.69 on the ramp side. x, y as the building."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import solid as S
from projects.real18 import block as B
from projects.real18.block import FLAT, GARAGE, HOUSE, LOW, BASE, SLAB, prec

DEEP = -6.5; UPSTAND = .10                                    # UPSTAND: the outer wall of the ramp stands 10 cm over the ground of the neighbour, as the one on the garden side (section A-A draws it level with the ground)
f1 = lambda x: -5.205 + (x + 3.0) * .255 / 15              # front border of the plot (site plan)
f2 = lambda x: 24.79 + (x + 3.0) * .26 / 15                # rear border
PLOT = Polygon([(-3.0, f1(-3)), (12.0, f1(12)), (12.0, f2(12)), (-3.0, f2(-3))]); LIMIT = box(-8.5, -18.2, 17.5, 28.0)
road = lambda x: float(np.interp(x, [-8.5, -3.0, .06, 9.15, 11.88, 17.5], [1.26, .38, -.15, -1.31, -2.02, -2.92]))                  # 8.47, 7.94, 6.78, 6.07 on the axis of the road
KERB = .15; HALFROAD, WALK = 5.0, 1.5                         # "7,94 + 0,15 = 8,09": the pavement lies 15 cm over the road. The levels of the road stand on its axis, 5 m in front of the plot
START, SLOPE = -2.07, .15                                    # the ramp starts at the corner of the plot (6.02) and falls 15 % to the garage floor, level from side to side
drive = lambda y: START - SLOPE * (y + 4.95)                 # 4 cm under the ramp floor of section A-A (-3.61 at y = 5.60)
plot = lambda x: float(np.interp(x, [-3, 12], [.87, -2.07])) + (road(x) - road(float(np.clip(x, -3, 12))) if not -3 <= x <= 12 else 0.0)          # ground on the front border: straight between the corners 8.96 and 6.02, beside the plot as steep as the road
soft = lambda v: v * v * (3 - 2 * v); dip = lambda x: (drive(f1(9)) - plot(9.0) + KERB) * soft(float(np.clip((x - 5.0) / 4, 0, 1))) if x <= 9 else float(np.interp(x, [11.8, 14.0], [drive(f1(11.8)) - plot(11.8) + KERB, 0]))


def street(x, y):
    """surface of the road: straight cross fall from its axis to the front border (there 15 cm under the ground), so that it meets the pavement and the mouth of the ramp. The mouth lies up to 44 cm lower
    than the street beside it: `dip` lets the road fall towards it over 4 m on the left and 2 m on the right"""
    w = float(np.clip((y - f1(x)) / HALFROAD + 1, 0, 1)); a = road(x)
    if 9 < x < 11.8: return a * (1 - w) + drive(f1(x)) * w
    return a + w * (plot(x) - KERB - a + dip(x))


def walk(x, y):
    """pavement: front edge 15 cm over the road, back edge on the levels of the border"""
    w0 = 1 - WALK / HALFROAD; w = float(np.clip((y - f1(x)) / HALFROAD + 1, w0, 1)); a = road(x); return a + KERB + w * (plot(x) - KERB - a) + (dip(x) * w0 * (1 - w) / (1 - w0) if not 9 < x < 11.8 else 0)


house = lambda x: float(np.interp(x, [0, 9], [0, -.85])); yard = lambda x: float(np.interp(x, [0, 9], [0, -.69]))
left = lambda y: float(np.interp(y, [f1(-3), 0, 12.9, 24.8], [.87, 1.31, 1.40, 1.91]))                                   # neighbour left: 8.96, 9.40, 9.49, 10.00
right = lambda y: float(np.interp(y, [f1(12), 0, 12.5, 14.6, 25.05], [-2.07, -.85, -.69, -.69, -1.64]))                 # neighbour right: 6.02, 7.24, 7.40 (drawn level across the border in section A-A), 6.45
rear = lambda x: float(np.interp(x, [-3, 12], [1.91, -1.64]))


def ramp(x, y): return max(drive(y), LOW)


def garden(x, y):
    """in front of the house: from the border to the ground line of the front facade"""
    t = float(np.clip((y - f1(x)) / (0 - f1(x)), 0, 1)); return plot(x) * (1 - t) + house(x) * t


def back(x, y):
    """garden behind the house: from the ground line of the rear facade to the written levels of the rear corners (10.00 and 6.45). Over the garage roof (-1.75) it never gets lower than -1.17"""
    y0 = float(np.interp(x, [0, 9], [12.90, 12.503])); t = float(np.clip((y - y0) / (f2(x) - y0), 0, 1)); return yard(x) * (1 - t) + rear(x) * t


# garden walls: 50 cm over the higher ground beside them; the pieces meet at one level in the rear corners
wall_left = lambda y: float(np.interp(y, [f1(-3), 0, 12.9, f2(-3) - .2], [1.37, 1.81, 1.90, 2.41])); wall_right = lambda y: float(np.interp(y, [9.647, 14.6, f2(12) - .2], [-.19, -.19, -1.14])); wall_back = lambda x: float(np.interp(x, [-2.8, 11.8], [2.41, -1.14]))


def pieces(area, xs=(), ys=()):
    """an area cut along lines where its slope changes"""
    out = [area]
    for x in xs: out = [q for g in out for q in S.polys(g & box(-99, -99, x, 99)) + S.polys(g & box(x, -99, 99, 99))]
    for y in ys: out = [q for g in out for q in S.polys(g & box(-99, -99, 99, y)) + S.polys(g & box(-99, y, 99, 99))]
    return out


def build(w):
    def add(n, m, kind="ground", why="", st="land"): w.add(n, m, "site", st, kind, why)
    tin = lambda area, zf, z0=DEEP, step=1.2, xs=(), ys=(): S.union([S.tin(prec(g), zf, z0, step=step) for g in pieces(area, xs, ys)]); KX = (0.0, .06, 9.0, 9.15, 11.88)
    WL, WR, WB = box(-3.0, f1(-3), -2.8, f2(-3)), box(11.8, 18.70, 12.0, 25.1) & PLOT, (PLOT - Polygon([(-9, -9), (20, -9), (20, f2(20) - .2), (-9, f2(-9) - .2)]))
    hole = S.union([S.prism(prec(GARAGE), LOW - SLAB, BASE), S.prism(prec(HOUSE), LOW - SLAB, 30), S.prism(box(-1, 4.45, 0, 4.75), -.6, -.10)]); RAMP = Polygon([(9.0, f1(9)), (11.8, f1(11.8)), (11.8, 9.447), (9.0, 9.447)]); CHEEK = Polygon([(8.85, f1(8.85) - WALK), (9.0, f1(9) - WALK), (9.0, f1(9)), (8.85, f1(8.85))])
    shafts = unary_union([box(.473, -.511, 1.473, 0), box(1.58, -.511, 2.58, 0)]); well = Polygon([(1.20, 12.6), (1.20, 13.40), (3.08, 13.31), (3.08, 12.6)]); lid = box(3.42, -.95, 4.12, -.25); PATH = Polygon([(-1.0, f1(-1)), (0, f1(0)), (0, 0), (0, 4.50), (-1.0, 4.50)])
    # ---- the plot
    front = Polygon([(-2.8, f1(-2.8)), (8.85, f1(8.85)), (8.85, 0), (-2.8, 0)]) - PATH; beside = box(-2.8, 0, 0, 12.90) - PATH; behind = (Polygon([(-2.8, 12.0), (12.0, 12.0), (12.0, 30), (-2.8, 30)]) | box(9.0, 9.647, 12.0, 12.0)) & (PLOT - WL - WR - WB) - HOUSE - box(-2.8, 12, 0, 12.90)
    top = lambda m: m - hole
    add("front garden", top(tin(front - shafts - lid, garden, xs=KX) + tin(shafts, garden, xs=(.973, 2.08)) - S.prism(shafts, -2.6, 5)))
    add("strip on the entrance side", S.prism(prec(beside), DEEP, 0.0) - hole); add("garden behind the house and over the garage", top(tin(behind - well, back, xs=(0, 9), ys=(12.503, 12.90)) + tin(well, lambda x, y: -.50, xs=())))
    add("path to the house door", top(tin(PATH, lambda x, y: garden(x, y) if y < 0 else 0.0, ys=(0,), step=1.0)), "paving", "two lines on the site plan, 1.00 m wide as the steps")
    add("rim of the window well", tin((well - well.buffer(-.10, join_style=2)) - HOUSE.buffer(.0), lambda x, y: back(x, y) + .06, -.55) - S.prism(prec(HOUSE), -9, 9), "wall", "the rear facade draws this basement window 20 cm lower than the ground in front of it")
    add("earth under the house", S.prism(prec(GARAGE), DEEP, LOW - SLAB))
    # ---- ramp
    strip = lambda zf, z0, g=RAMP: S.ribbon(prec(g), zf, z0, ((9.0, -4.95), (0, 1)), (4.95, FLAT + 4.95), step=1.0, lane=.7)
    under = strip(lambda x, y: ramp(x, y) - .10, DEEP); add("ramp", strip(ramp, DEEP) - strip(lambda x, y: ramp(x, y) - .10, DEEP - 1, RAMP.buffer(1, join_style=2)), "paving")
    add("earth under the ramp", under); last = box(9.0, 9.447, 11.8, FLAT + .02); add("last piece of the ramp", (S.tin(last, lambda x, y: max(ramp(x, y), LOW), LOW - .5, step=.4) - S.prism(last, LOW - 1, LOW - .1)), "paving")
    add("wall beside the ramp, border", S.union([S.tin(g, lambda x, y: right(y) + UPSTAND, DEEP) for g in pieces(Polygon([(11.8, f1(11.8)), (12.0, f1(12)), (12.0, 9.447), (11.8, 9.447)]), ys=(0,))]), "wall"); add("footing of the ramp wall", S.tin(box(11.0, f1(11), 12.0, 9.4), lambda x, y: ramp(11.9, y) - .16, DEEP + .2, step=1.0) - S.tin(box(11.0, f1(11), 12.0, 9.4), lambda x, y: ramp(11.9, y) - 1.0, DEEP - 1, step=1.0) - S.prism(box(11.8, -6, 12.1, 9.5), -9, 2), "wall")
    add("wall beside the ramp, front garden", S.tin(box(8.85, f1(8.9), 9.0, -.001), lambda x, y: garden(8.85, y) + .10, DEEP, step=1.0), "wall"); add("wall between pavement and mouth of the ramp", S.tin(CHEEK, lambda x, y: walk(8.85, y) + .10, DEEP, step=.5), "wall", "the ramp lies level at 6.02, the ground on the border beside it 0.59 m higher"); head = box(8.80, 9.447, 12.0, 9.647) - HOUSE
    add("wall over the garage door", S.prism(head, BASE, right(9.447) + UPSTAND), "wall", "holds the earth over the garage roof; both sections draw the earth, none its front edge")
    doorz = LOW + .10; k = 8; h = (-2.25 - doorz) / k; slats = [S.prism(box(9.0, 9.450, 11.8, 9.51), doorz + h * i + .025, doorz + h * (i + 1) - .025) for i in range(k)]
    add("garage door", S.union(slats) + S.prism(box(9.0, 9.51, 11.8, 9.53), doorz, -2.25) + S.union([S.prism(box(a, 9.447, a + .05, 9.548), LOW + .05, -2.25) for a in (9.0, 11.75)]), "door", "three lines across the ramp on the basement plan: a rolling door; its height is mine")
    mine = "no sheet draws a guard at the edge of the ramp (drop of up to 3.50 m)"
    add("guard over the ramp", S.guard([(8.925, f1(8.9) - 1.2), (8.925, f1(8.9)), (8.925, -.1)], lambda x, y: (garden(8.85, y) if y > f1(8.85) else walk(8.85, y)) + .10, h=.90, every=1.2, mids=3) + S.guard([(11.9, f1(11.9) + .1), (11.9, 0), (11.9, 9.547), (9.05, 9.547)], lambda x, y: right(min(y, 9.447)) + UPSTAND, h=.90, every=1.2, mids=3), "guard", mine, "garden")
    # ---- garden walls: the drawn finished ground lies up to 1.90 m lower than the plots beside it
    mw = "holds the earth where the levels inside and outside the border differ, else a low border wall; no sheet draws it"
    add("garden wall, neighbour left", tin(WL - WB, lambda x, y: wall_left(y), step=2.5, ys=(0, 12.9)), "wall", mw, "garden"); add("garden wall, rear", tin(WB, lambda x, y: wall_back(x), step=2.5, xs=(-2.8, 11.8)), "wall", mw, "garden")
    add("garden wall, neighbour right", tin(WR - WB, lambda x, y: wall_right(y), step=2.5) + tin(box(11.8, 9.647, 12.0, 18.70), lambda x, y: wall_right(y), BASE, step=2.5, ys=(14.6,)), "wall", mw, "garden")
    # ---- air shafts of the shelter, manhole
    cells = [box(.523, -.471, .979, 0), box(1.029, -.471, 1.423, 0), box(1.63, -.471, 2.086, 0), box(2.136, -.471, 2.53, 0)]; zt = lambda x, y: garden(x, y) + .05
    add("air shafts of the shelter", tin(shafts - unary_union(cells), zt, -2.6, .6) + S.prism(shafts, -2.6, -2.5), "wall"); add("gratings of the air shafts", S.union([S.tin(box(c.bounds[0] - .01, y, c.bounds[2] + .01, y + .02), lambda x, y: zt(x, y) - .005, -.35, step=.6) - S.tin(box(0, -.6, 3, .1), lambda x, y: zt(x, y) - .035, -3, step=.6) for c in cells for y in np.arange(-.46, -.02, .055)]), "guard", "the plan draws the shafts, no sheet their upper end")
    add("manhole", tin(lid, lambda x, y: garden(x, y) + .02), "paving", "size 70 x 70 written beside the site plan")
    # ---- road, pavement, neighbours
    a1, a0, a2 = lambda x: f1(x) - WALK, lambda x: f1(x) - HALFROAD, lambda x: f1(x) - 10.0; along = lambda u, v, x0=-8.5, x1=17.5: Polygon([(x0, u(x0)), (x1, u(x1)), (x1, v(x1)), (x0, v(x0))]); RX = (-3.0, .06, 9.15, 11.88)
    mouth = along(a1, f1, 9.0, 11.8); NX = RX + (5.0, 6.0, 7.0, 8.0, 9.0, 11.8, 12.0, 14.0); add("road", tin(along(a2, a0), lambda x, y: road(x), xs=RX, step=4) + tin(along(a0, a1), street, xs=NX, step=.8), "paving")
    add("pavement", tin(along(a1, f1) - mouth - CHEEK, walk, xs=NX, step=.8), "paving", "front edge 15 cm over the road (written: 7,94 + 0,15 = 8,09), back edge on the written levels of the border; 1.50 m wide is mine")
    add("mouth of the ramp", tin(mouth, street, xs=(9.15,), step=.7), "paving", "takes up the cross fall between the level ramp and the falling street"); add("other side of the road", tin(LIMIT & Polygon([(-9, a2(-9)), (18, a2(18)), (18, -30), (-9, -30)]), lambda x, y: road(x) + KERB, xs=RX, step=4))
    fade = lambda x, y, c: float(np.clip(1 - (y - f1(x)) / 6, 0, 1)) * (plot(x) - plot(c)); n5 = LIMIT & Polygon([(-9, f1(-9)), (-3, f1(-3)), (-3, f2(-3)), (-9, f2(-9))]); n3 = LIMIT & Polygon([(12, f1(12)), (18, f1(18)), (18, f2(18)), (12, f2(12))])
    add("neighbour left", tin(n5, lambda x, y: left(y - f1(x) + f1(-3)) + fade(x, y, -3), step=1.5, ys=(0, 12.9)), "ground", "level as at the border"); add("neighbour right", tin(n3, lambda x, y: right(y - f1(x) + f1(12)) + fade(x, y, 12), step=1.5, ys=(0, 12.5, 14.6)), "ground", "level as at the border (section A-A)")
    add("behind the plot", tin(LIMIT & Polygon([(-9, f2(-9)), (18, f2(18)), (18, 40), (-9, 40)]), lambda x, y: rear(x), xs=(-3, 12), step=4), "ground", "between the two written corners")
