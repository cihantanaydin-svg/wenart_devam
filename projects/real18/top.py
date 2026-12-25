"""real18: rooms under the roof, stair hall that rises through it, hipped roof with dormers and chimneys. Outlines from the attic plan; heights from section A-A (eaves 12.50, slope 33 %, ridge 14.58)."""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import solid as S
from projects.real18 import block as B
from projects.real18.block import ATTIC, BODY, EAVE, MIRROR, join, prec, ring

RISE, EDGE, THICK, RIDGE = .33, 12.60, .10, 14.58           # written slope, roof surface at the edge, thickness of the covering, ridge
EAVES = Polygon([(-1.499, -2.0), (10.501, -2.0), (10.501, 14.424), (-1.499, 15.086)])
R1, R2 = (4.501, 3.997), (4.501, 8.746)                      # ends of the ridge
_c = list(EAVES.exterior.coords)[:4]
FACES = [(Polygon(g), S.Plane.through(*[(*p, EDGE) for p in g[:2]], (*g[2], RIDGE))) for g in ([_c[0], _c[1], R1], [_c[1], _c[2], R2, R1], [_c[2], _c[3], R2], [_c[3], _c[0], R1, R2])]
top = lambda x, y: min(pl(x, y) for _, pl in FACES)
under = lambda g, z0, d=0.0: S.under_roof(prec(g), z0, [pl.shift(-d) for _, pl in FACES])

FRONT, REAR = Polygon([(2.651, 2.15), (6.351, 2.15), (6.351, 4.85), (2.651, 4.85)]), Polygon([(2.651, 7.65), (6.351, 7.65), (6.351, 10.480), (2.651, 10.70)])           # inner outlines of the two rooms (area polygons of the plan)
HALL = box(3.301, 5.0, 6.901, 7.5); HALL_TOP = 15.03
grow = lambda g, d=.15: g.buffer(d, join_style=2)
CHIMNEYS = [box(4.251, .500, 4.401, 1.267), box(4.251, 11.496, 4.401, 12.246)]
FLUES = [[(4.325, .576 + .1545 * k) for k in range(5)], [(4.325, 11.572 + .15 * k) for k in range(5)]]


# ---- dormers: four alike. Point on the outer wall face of the room, direction into the room
# Sill +13.56 and ridge +14.36 as the front facade draws them (the front dormer from the side on the left facade has the same ridge). The sheets put them at two places: in the room wall on the plan, 78 cm in front
# of it on the front and rear facade. Built: the face stands where its sill meets the roof; the opening in the room wall (plan 100/80) and the dormer are joined by two cheeks and a sloping floor
_n = np.array([(5.083, 10.566), (6.081, 10.511)]); _u = (_n[1] - _n[0]) / np.linalg.norm(_n[1] - _n[0])
DORMERS = [((2.501, 3.50), (1, 0)), ((2.501, 9.073), (1, 0)), ((5.595, 2.0), (0, 1)), ((5.590, 10.675), (_u[1], -_u[0]))]
APEX, TALL, HALF, POST, SILL, PITCH, BOARD, NOSE = 14.362, .80, .55, .50, .05, .596 / .55, .068, .05          # ridge, height with sill, half width of roof boards and posts, sill board, slope, thickness of the boards, how far sill and boards stand out


def hip_end(h, d, p1, p2):
    """the small roof at the back of a dormer whose ridge would run over a hip: a plane through the hip line, as steep as the dormer. h: where the ridge meets the hip in plan"""
    n = lambda q: np.array([-q.b, -q.c, 1.0]); h = np.array([*h, p1(*h)]); u = np.cross(n(p1), n(p2)); A = np.linspace(.05, 1.5, 2901)
    s = [abs(np.hypot(q.b, q.c) - PITCH) for a in A for q in [S.Plane.through(h, h + u, (*(h[:2] - d * a), APEX))]]; return S.Plane.through(h, h + u, (*(h[:2] - d * A[int(np.argmin(s))]), APEX))


def dormer(p, d):
    """-> (body with gable roof, cheeks and floor of the recess, frame, glass, sill, the space inside: to cut out of roof and room wall). s runs to the right as seen from outside, t into the house"""
    p, d = np.array(p), np.array(d, float); d /= np.linalg.norm(d); right = np.array([d[1], -d[0]]); z0 = APEX - TALL; rise = top(*p) - top(*(p - d)); out = (top(*p) - z0) / rise - NOSE; o = p - d * out
    T = np.arange(0, 6, .002); Q = [(o + d * t) for t in T]; K = np.array([np.argmin([pl(*q) for _, pl in FACES]) for q in Q]); far = T[next(i for i, q in enumerate(Q) if K[i] != K[0] or top(*q) >= APEX)]; i = int(far / .002)
    end = hip_end(o + d * far, d, FACES[K[0]][1], FACES[K[i]][1]) if K[i] != K[0] else None; below = lambda m, dz=0.0: m if end is None else m ^ S.under_roof(EAVES.buffer(1), 0, [end.shift(-dz)]); far += .6
    up = lambda g, t0, t1: S.upright(g, right, -t1, -t0, o=o); along = lambda g, s0, s1: S.upright(g, d, s0, s1, o=o); roof = lambda s, dz=0.0: APEX - PITCH * abs(s) - dz; gable = lambda s, z, dz: Polygon([(-s, z), (s, z), (s, roof(s, dz)), (0, roof(0, dz)), (-s, roof(s, dz))])
    zw = top(*(p + d * .15)) - THICK - .80; front = z0 + SILL; F = [(0, front), (.10, front), (out, zw), (out + .05, zw)]; low = [(t, z - .08) for t, z in F][::-1]           # floor of the recess: from the sill down to the opening in the wall, 80 cm high
    band = Polygon([(-HALF, roof(HALF, BOARD)), (0, roof(0, BOARD)), (HALF, roof(HALF, BOARD)), (HALF, roof(HALF)), (0, APEX), (-HALF, roof(HALF))])
    void = Polygon([*F, (out + .20, zw), (out + .20, 16), (0, 16)])                            # recess and wall opening: full width up to the underside of the roof
    space = below(up(gable(POST - .05, zw - 1, BOARD), 0, far), BOARD) ^ along(Polygon([*F, (far + 1, zw), (far + 1, 16), (0, 16)]), -1, 1)
    space = space + (along(void, .05 - POST, POST - .05) ^ under(EAVES, 0, THICK - .001))
    body = below(up(band.union(gable(POST, z0 - .3, .01)), 0, far)) - space - under(EAVES, 0) + up(band, -NOSE, 0)
    side = Polygon([*F, (out + .05, 16), (0, 16)]); recess = (along(Polygon(F + low), -POST, POST) + along(side, -POST, .05 - POST) + along(side, POST - .05, POST)) ^ under(EAVES, 0, THICK)
    light = gable(POST - .05, front, BOARD) - box(-.025, 0, .025, 20); pane = light.buffer(-.03, join_style=2)
    return body, recess, up(gable(POST - .05, front, BOARD) - light, .02, .08) + up(light - pane, .03, .07), up(pane, .04, .055), up(box(-HALF, z0, HALF, front), -NOSE, 0) - under(EAVES, 0), space


def build(w, sh):
    add = lambda n, m, kind, why="", F=ATTIC: w.add(n, m, "block", "6 attic", kind, why); D = [dormer(*q) for q in DORMERS]; hole = S.union([d[5] for d in D]); hall = grow(HALL)
    rooms = join(grow(FRONT) - FRONT, grow(REAR) - REAR) - hall; doors = [box(3.451, 4.85, 4.051, 5.0), box(3.451, 7.5, 4.051, 7.65)]; doors = [d.buffer(1e-3) for d in doors]
    add("walls of the rooms", under(rooms, ATTIC, THICK) - hole, "wall"); add("walls of the stair hall", S.prism(prec(hall - HALL), ATTIC, HALL_TOP) - S.union([S.prism(d, ATTIC, ATTIC + 1.40) for d in doors]), "wall")
    add("doors for the escape 70/140", B.leaves(doors, ATTIC, 1.40), "door")
    # ---- edge beam, eaves slab, roof
    add("edge beam and eaves slab", S.prism(prec(ring(BODY, .20)), ATTIC, EAVE) + S.prism(prec(EAVES - BODY), EAVE - .10, EAVE), "slab")
    add("rafter ends", rafter_ends(sh), "roof"); ch = [S.prism(c, ATTIC, 14.925) - S.union([S.cylinder(f, .069, 13.0, 15.0, 16) for f in fs]) for c, fs in zip(CHIMNEYS, FLUES)]
    add("roof", S.roof_shell(FACES, THICK) - S.prism(prec(hall), 12, 16) - hole - S.union([S.prism(c, 12, 15) for c in CHIMNEYS]), "roof")
    for k, n in enumerate(("side dormers", "front and rear dormer")):
        q = D[:2] if k == 0 else D[2:]; add(n, S.union([d[0] for d in q]) - S.prism(prec(hall), 12, 16), "roof"); add(f"cheeks and floor, {n}", S.union([d[1] for d in q]) - S.prism(prec(rooms), ATTIC, 16), "wall", "the plan draws the opening in the room wall, the facades the window further out: joined so that light comes in")
        add(f"window frames, {n}", S.union([d[2] for d in q]), "frame"); add(f"glass, {n}", S.union([d[3] for d in q]), "glass"); add(f"sills, {n}", S.union([d[4] for d in q]), "frame")
    add("chimneys", S.union(ch), "wall")
    cap = [S.prism(box(c.bounds[0], c.bounds[1] + .008, c.bounds[2], c.bounds[1] + .758), 15.025, 15.075) + S.union([S.prism(box(c.bounds[0] + .02, y, c.bounds[2] - .02, y + .05), 14.925, 15.025) for y in (c.bounds[1] + .098, c.bounds[1] + .623)]) for c in CHIMNEYS]
    add("chimney caps", S.union(cap), "wall"); add("collars of the chimneys", S.union([under(grow(c, .10) - c, 12.5, -.06) - under(EAVES, 0, .02) for c in CHIMNEYS]), "roof", "a collar of 35 x 15 cm on front and rear facade; here it follows the slope")
    add("glass roof of the stair hall", S.prism(box(3.235, 4.925, 6.975, 7.575), HALL_TOP, HALL_TOP + .05), "glass"); x, y = 5.105, 6.25
    add("vent on the glass roof", S.prism(box(x - .375, y - .375, x + .375, y + .375), 15.18, 15.23) + S.union([S.prism(box(x + a, y + b, x + a + .05, y + b + .05), 15.08, 15.18) for a in (-.285, .235) for b in (-.285, .235)]), "frame")
    add("guard at the stair head", B.railing([(4.385, 7.48, ATTIC + .7675), (4.385, 6.338, ATTIC + .7675), (4.268, 6.338, ATTIC + .7675), (4.268, 6.162, ATTIC + .7675)], [(4.385, 7.48 - .19 * k, ATTIC) for k in range(7)] + [(4.268, 6.338, ATTIC)]), "guard")
    for n, m in (("front", MIRROR), ("rear", lambda g: g)):
        path = list(m(LineString([(3.865, 8.365), (5.435, 8.365), (5.435, 8.465), (6.165, 8.465), (6.165, 7.66)])).coords); add(f"guard of the inner stair, {n} room", B.railing([(x, y, ATTIC + .88) for x, y in path], [(*np.array(LineString(path).interpolate(s).coords[0]), ATTIC) for s in np.linspace(0, LineString(path).length, 24)], bar=.02), "guard", "open edge of the stair; the plan draws only the edge")
    timbers(add, S.union([S.prism(prec(hall), 12, 16), under(grow(FRONT) | grow(REAR), 12), hole] + [d[1] for d in D] + [S.prism(grow(c, .02), 12, 16) for c in CHIMNEYS]))


def rafter_ends(sh):
    """the pairs of short strokes in the edge of the eaves on all four facades: rafter ends, 5 cm wide, over the full height of the board; 1.5 cm proud so that they show"""
    skin = EAVES.buffer(.015, join_style=2) - EAVES; out = []
    for k, f in (("front", lambda a, b: box(a, -2.1, b, -1.9)), ("right", lambda a, b: box(10.4, a, 10.6, b)), ("rear", lambda a, b: box(-b, 14.2, -a, 15.3)), ("left", lambda a, b: box(-1.6, -b, -1.4, -a))):
        s = sh[k]; u = sorted({round(float(s.pts(e)[:, 0].mean()), 3) for e in s.ents(kind="line") if abs(np.ptp(s.pts(e)[:, 0])) < .01 and .08 < np.ptp(s.pts(e)[:, 1]) < .12 and abs(s.pts(e)[:, 1].mean() - 12.45) < .02})
        out += [f(a, b) for a, b in zip(u[:-1], u[1:]) if .04 < b - a < .06]
    return S.prism(prec(unary_union(out) & skin), EAVE - .10, EDGE - .002)


def timbers(add, free):
    """roof timbers of sections A-A and B-B: plates on the eaves slab, two rows of posts with a purlin, tie beams"""
    P = []; e = EAVES.buffer(-.206, join_style=2); P.append(under(e - e.buffer(-.10, join_style=2), 12.561, THICK) + S.prism(prec(EAVES.buffer(-.10, join_style=2) - EAVES.buffer(-.388, join_style=2)), EAVE, 12.561))
    for x in (1.476, 7.526):
        P.append(under(box(x - .05, 1.0, x + .05, 11.6), 13.36, THICK))
        for y in (1.55, 3.0, 4.6, 7.95, 9.6, 11.15): P.append(under(box(x - .05, y - .05, x + .05, y + .05), ATTIC, THICK)); P.append(S.prism(box(-1.1, y - .03, 10.1, y + .03), EAVE, 12.561))
    add("roof timbers", S.union(P) - free, "wall", "posts and purlins stand as the sections draw them; their number along the house is mine")
