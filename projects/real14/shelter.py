"""real14: the shared shelter under the car park, with pump room, water tank and its open stair. Frame: origin at the foot of the stair on the outer face of the north wall; its place
on the site: the first riser and the wall line, drawn on the shelter plan (1:50) and on the site plan (1:200). The floor is written -2.50. Counted from the +-0.00 of block B (survey level +0.15) it lies 2.86 m
under the yard at the stair head, which is what the note on the stair (18 x 15.52) asks for. Heights here are survey levels."""
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from clay.solid import Frame
from projects.real14.block import join, leafs, prec, single, up

PLACE = Frame((9.121, 51.270), np.radians(5.0))
FL, ROOF, UNDER = -2.35, .25, -.05                             # floor written; roof slab: mine, under the paving of the yard
OUT = unary_union([box(-8.60, -9.986, 11.85, .014), box(1.499, 0, 12.749, 2.764)]); INN = box(-8.351, -9.736, 11.599, -.236); PUMP, TANK = box(1.749, .014, 5.15, 2.514), box(5.35, .014, 12.499, 2.514)
WELL, WELL_I = box(11.849, -2.434, 12.749, .014), box(11.849, -2.234, 12.549, -.236)
PIT = box(-4.761, .014, 1.499, 1.214); N = 18; TREADS = [box(-.001 - .28 * (k + 1), .014, -.001 - .28 * k, 1.214) for k in range(17)]
BAFFLE = Polygon([(-1.001, -2.486), (1.999, -2.486), (1.999, -.986), (10.099, -.986), (10.099, -.236), (1.249, -.236), (1.249, -1.736), (-1.001, -1.736)]) | box(-1.001, -.736, -.251, -.236)
COLS = [box(1.249, -5.111, 1.749, -4.861)] + [box(x, y, x + .5, y + .25) for y in (-9.986, -.236) for x in (-3.816, 1.218, 6.284, 11.349)]
CROSS = [-2.234, -3.585, -4.936, -6.586, -8.161]               # upper faces of the partitions between the WCs

PUMP_DOOR, MANHOLE = box(1.499, .264, 1.749, 1.064), box(5.60, 1.60, 6.20, 2.20)          # ways into the pump room and the water tank: the plan draws none
END = box(1.499, .014, 1.699, 1.414)                          # end wall of the stair pit, one piece from the floor to its top, with the door to the pump room
LOW = box(-4.761, -.186, 1.699, .014)                            # wall beside the stair, on the edge of the shelter roof


def build(w, top):
    """top(x, y): level of the yard in this frame"""
    add = lambda n, m, kind, why="", st="0 shelter": w.add(n, PLACE.solid(m), "shelter", st, kind, why); zt = top(-4.6, .6); r = (zt - FL) / N
    wc = [box(10.099, -9.736, 10.199, -.236)] + [box(10.1, y - .10, 11.6, y) for y in CROSS]; W = join(OUT - INN - PUMP - TANK, BAFFLE, *COLS, *wc) - END
    d = [(box(.199, -.236, 1.199, .014), 2.10), (PUMP_DOOR, 2.00), (box(-1.001, -1.736, -.901, -.736), 2.10), (box(10.099, -2.184, 10.199, -1.284), 2.10)] + [(box(10.099, a, 10.199, b), 2.10) for a, b in ((-3.535, -2.735), (-4.535, -3.735), (-6.086, -5.086), (-8.087, -7.311), (-9.111, -8.311))]
    win = [(box(11.599, -1.735, 11.849, -.735), FL + 1.60, FL + 2.10), (box(5.15, .064, 5.35, 1.064), FL + 1.60, FL + 2.10)]
    add("walls and columns", P.openings(W, FL, UNDER, [(g - END, FL, FL + h) for g, h in d] + win), "wall"); add("doors", S.union([leafs([g], FL, h) for g, h in d]), "door")
    fr, gl = [], []
    for p, q in (((11.724, -1.735), (11.724, -.735)), ((5.25, .064), (5.25, 1.064))): f, g = single(1.0, FL + 1.60, FL + 2.10); a, b = P.set_in(p, q, f, g); fr.append(a); gl.append(b)
    add("window frames", S.union(fr), "frame"); add("glass", S.union(gl), "glass")
    full = OUT | WELL | PIT.buffer(.0); add("floor slab", S.prism(prec(OUT | PIT), FL - .40, FL) + S.prism(WELL, FL + 1.30, FL + 1.45), "slab"); add("roof slab", S.prism(prec(OUT - MANHOLE - END), UNDER, ROOF), "slab", "thickness and height are mine: the car park lies on it, 28 cm slab, 2.30 clear")
    add("light well", S.prism(prec(WELL - WELL_I), FL + 1.45, top(12.3, -1.2) + .10), "wall"); add("grating of the light well", S.union([S.prism(box(x, -2.234, x + .03, -.236), top(12.3, -1.2) + .02, top(12.3, -1.2) + .06) for x in np.arange(11.90, 12.52, .10)] + [S.prism(box(11.849, y, 12.549, y + .03), top(12.3, -1.2) + .02, top(12.3, -1.2) + .06) for y in (-2.234, -1.24, -.266)]), "guard", "a car park needs one; not drawn")
    add("stair", S.steps(TREADS, FL, r, base=FL), "stair"); n = box(-4.761, 1.214, 1.499, 1.414); s_ = lambda x, y: top(x, y) + .90
    add("walls of the stair", S.prism(n, FL - .4, -.5) + S.tin(n, s_, -.6, step=1.6) + S.tin(END, s_, FL, step=1.0) - S.prism(PUMP_DOOR, FL, FL + 2.0), "wall", "20 cm wall on both plans; 90 cm over the yard as guard is mine")
    add("low wall beside the stair", S.tin(LOW, lambda x, y: top(x, y) + .90, ROOF, step=1.6), "wall", "edge of the stair pit towards the car park; the sheets draw no guard")
    return r


HOLE = [(OUT, FL - .40), (box(-4.761, 0, 1.699, 1.414), FL - .40), (WELL, FL + 1.30)]
