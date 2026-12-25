"""real18: the building from the second basement to floor 3. Plans give place and width of walls, doors and windows; sections A-A and B-B give slabs (10 cm), beams (50 cm with the slab),
dropped floors under the wet rooms; facades give heights and the division of the windows."""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from clay.sheet import arcs, gaps, swings

LOW, BASE, GROUND, F1, F2, F3, ATTIC, EAVE = -4.35, -1.75, 1.00, 3.75, 6.50, 9.25, 12.00, 12.50
STOREY = {LOW: "0 second basement", BASE: "1 first basement", GROUND: "2 ground floor", F1: "3 floor 1", F2: "4 floor 2", F3: "5 floor 3", ATTIC: "6 attic"}
PLAN = {LOW: "low", BASE: "base", GROUND: "ground", F1: "floor1", F2: "floor2", F3: "floor3"}
UP = {LOW: BASE, BASE: GROUND, GROUND: F1, F1: F2, F2: F3, F3: ATTIC}
SLAB, BEAM, HEAD = .10, .50, 2.25                              # slab, beam with slab, window head over the floor (= underside of the beams)
join = lambda *g: unary_union([q.buffer(2e-3, join_style=2) for p in g for q in S.polys(p)]).buffer(-2e-3, join_style=2)
prec = lambda g: shapely.set_precision(g, 1e-4)

# ---- outlines (corner points of the drawn slab and balcony edges)
HOUSE = Polygon([(0, 0), (9, 0), (9, 12.503), (0, 12.90)])                                                      # first basement and ground floor
BODY = Polygon([(0, -1.5), (9, -1.5), (9, 14.005), (0, 14.401)])                                                # floors 1 to 3: 1.50 m further out in front and behind
FULL = Polygon([(-1, -1.5), (10, -1.5), (10, 13.961), (9, 14.005), (0, 14.401), (-1, 14.446)])                  # with the side balconies
BALC0 = [Polygon([(0, -1.5), (10, -1.5), (10, 12.459), (9, 12.503), (9, 0), (0, 0)]), box(-1, 7.119, 0, 12.90)]        # ground floor: balcony round front and right side, balcony of the rear flat
LANDING = box(-1, 5.50, 0, 7.119)                                                                               # landing in front of the house door
KITCHEN = [box(4.25, -1.6, 6.25, -.60), Polygon([(4.25, 13.25), (6.25, 13.25), (6.25, 14.3), (4.25, 14.3)])]     # recessed kitchen balconies of floors 1 to 3
GARAGE = Polygon([(0, 0), (9, 0), (9, 9.447), (12.0, 9.447), (12.0, 18.70), (0, 19.10)])                         # second basement: under the house, behind it, and the last part of the ramp
STAIR = box(4.40, 5.00, 6.90, 7.50) - box(6.10, 4.85, 7.05, 5.05) - box(6.10, 7.45, 7.05, 7.65)
SHAFT = STAIR & box(0, 0, 6.80, 20)                                                                            # opening in the floors: the beam over the right wall (25 x 50, section A-A) stands 10 cm into the stair hall
WET = {BASE: [box(7.05, 3.95, 8.75, 8.55), box(6.35, 4.05, 7.05, 4.85), box(6.35, 7.65, 7.05, 8.45)]}; WET[GROUND] = WET[BASE]
WET[F1] = WET[F2] = WET[F3] = [box(7.05, 4.05, 8.75, 8.45), box(7.45, 3.05, 8.75, 4.05), box(7.45, 8.45, 8.75, 9.45), box(6.35, 4.15, 7.05, 4.85), box(6.35, 7.65, 7.05, 8.35)]


# ---- plans
class Plan:
    """walls and columns of a plan as closed faces, and the openings between them"""
    def __init__(self, s, box_=(-1.6, -5.2, 12.2, 19.2)):
        es = s.ents(layer="07|Kolon", kind=["line", "poly"], box=box_); self.faces = [f for f in s.faces(es, tol=.008, cap=.21, reach=.02, say=False) if 2 * f.area / f.length < .36]
        self.W = join(*self.faces); self.gaps = [g for g, w, t in gaps(self.faces, .49, 1.6, .32) if not (w > 1.4 and t < .12)]
        L = s.ents(layer="02", kind=["line", "poly", "arc"], box=box_); more = []                    # doors at a cross wall, where no wall end faces the opening: from their swings, 5 cm frame on both sides
        for h, g, r in swings(s, arcs(s, L), [e for e in L if e.kind != "arc"], [e for e in s.ents(layer="02|07", kind=["line", "poly"], box=box_)]):
            if g is None or r < .5: continue
            x0, y0, x1, y1 = g.bounds; g = box(x0 - .05, y0, x1 + .05, y1) if x1 - x0 > y1 - y0 else box(x0, y0 - .05, x1, y1 + .05)
            if not any(q.intersection(g).area > .3 * g.area for q in self.gaps + more): more.append(g)
        self.swung = more; self.gaps += more


def middle(g, side):
    """the middle line of an opening in an outer wall, left to right as seen from outside. side: A (left, entrance), F (right), front, rear"""
    c = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; e = [(c[i] + c[(i + 1) % 4]) / 2 for i in range(4)]
    a, b = max(((e[0], e[2]), (e[1], e[3])), key=lambda t: np.linalg.norm(t[1] - t[0])); d = dict(front=(1, 0), rear=(-1, 0), A=(0, -1), F=(0, 1))[side]
    return (a, b) if (b - a) @ d > 0 else (b, a)


# ---- windows and doors as the facades draw them
SASH = .559                                                  # width of the opening sash with its half posts: the same in every window


def window(p, q, z0, z1, light=True, flip=False, ends=(.10, .10), kind=""):
    """fixed pane and, on the right (rear facade: on the left), a sash with 2 x 3 panes and a top light; without top light in the basement. ends: how far the sill runs on beside the
    opening (0 where a balcony door stands). kind: "twin" a top light over the fixed pane too (kitchen of the ground floor in front); "pair" two plain panes (basement, entrance side);
    "bare" no sill outside -> (frame, glass, sill). Sills on both faces of the wall, 5 cm out and 5 cm in (section B-B)"""
    w = float(np.linalg.norm(np.subtract(q, p)))
    if w < .7:                                               # 50 x 50: frame 5 cm, tilting sash 5 cm
        R = box(0, z0, w, z1); a = R.buffer(-.05, join_style=2); g = a.buffer(-.05, join_style=2); parts, gl = [(R - a, 0.0), (a - g, .012)], g
    elif kind == "pair":
        R = box(0, z0, w, z1); a = box(.043, z0 + .036, w / 2 + .016, z1 - .05) | box(w / 2 + .066, z0 + .036, w - .05, z1 - .05); g = a.buffer(-.015, join_style=2); parts, gl = [(R - a, 0.0), (a - g, -.012)], g
    else:
        cols = [("f", w - SASH), ("s" if light else "o", SASH)]; parts, gl = P.casement(w, z0, z1, cols[::-1] if flip else cols, sash=.05, light=.275)
        s0 = 0 if flip else w - SASH; a, b = s0 + (.10 if flip else .075), s0 + SASH - (.075 if flip else .10)
        if light:
            t = z1 - .375; bars = unary_union([box((a + b) / 2 - .01, z0 + .1, (a + b) / 2 + .01, t)] + [box(a, z0 + .1 + (t - z0 - .1) * k / 3 - .01, b, z0 + .1 + (t - z0 - .1) * k / 3 + .01) for k in (1, 2)]); parts.append((bars, 0.0)); gl = gl - bars
        if kind == "twin": bar = box(.05, z1 - .375, w - SASH - .025, z1 - .275); parts.append((bar, 0.0)); gl = gl - bar
    fr, g = P.set_in(p, q, parts, gl, depth=.0375); u = np.subtract(q, p) / w
    sill = box(-ends[0], z0 - .056, w + ends[1], z0 - .026); return fr, g, S.upright(sill, u, -.125, -.075, o=p) + (S.upright(sill, u, .075, .125, o=p) if kind != "bare" else S.EMPTY)


def balcony_door(p, q, F):
    """80/210 with its frame up to the beam: panes with thin bars above and in the middle, a panel below (section B-B draws it whole)"""
    w = float(np.linalg.norm(np.subtract(q, p))); k = w / .80; R = box(0, F, w, F + HEAD); leaf = box(.05, F + .02, w - .05, F + HEAD - .05); up, mid = box(.09 * k, F + 1.048, .71 * k, F + 2.156), box(.09 * k, F + .648, .71 * k, F + .858)
    bars = unary_union([box(x * k, F + .6, (x + .03) * k, F + 2.2) for x in (.22, .55)] + [box(0, F + z, w, F + z + .03) for z in (.737, 1.198, 1.976)]); gl = (up | mid) - bars; pan = box(.05 * k + .02, F + .269, .75 * k - .02, F + .578)
    knob = Point(.165 * k, F + .96).buffer(.046, quad_segs=4); return P.set_in(p, q, [(R - leaf, 0.0), (leaf - gl - pan, -.012), (pan, .006), (knob, .03)], gl, depth=.0425)


def flat_door(g, F, out):
    """entrance door of a flat, 100/210 (section A-A): four fields, the upper two under an arch, each with a groove of 2 cm round it. out: which way the stair hall lies (+1 up, -1 down the sheet)"""
    x0, y0, x1, y1 = g.bounds; w = x1 - x0; p, q = ((x1, (y0 + y1) / 2), (x0, (y0 + y1) / 2)) if out > 0 else ((x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)); R = box(0, F, w, F + 2.20); a = box(.05, F + .01, w - .05, F + 2.15)
    arch = lambda d: Polygon([(.15 + d, F + 1.10 + d), (w - .15 - d, F + 1.10 + d)] + [(w / 2 + (w / 2 - .15 - d) * np.cos(t), F + 1.85 + (.19 - d * .6) * np.sin(t)) for t in np.linspace(0, np.pi, 17)]); low = lambda d: box(.15 + d, F + .15 + d, w - .15 - d, F + 1.0 - d)
    split = box(w / 2 - .0155, F, w / 2 + .0155, F + 3); inner = (arch(.07) | low(.07)) - split; ring = (arch(0) | low(0)) - inner
    m = S.union([S.upright(o, np.subtract(q, p) / w, -d, d, o=p) for o, d in ((R - a, (y1 - y0) / 2 + .01), (a - ring - inner, .030), (ring, .0095), (inner, .030))]); return m


def house_door(g, F):
    """house door 100/220 with a side light of 50/220 (left facade): two raised fields and a middle rail"""
    p, q = middle(g, "A"); w = float(np.linalg.norm(q - p)); u = (q - p) / w; f = lambda o, d: S.upright(o, u, -d, d, o=p); H = HEAD
    R = box(0, F, w, F + H); leaf = box(.05, F + .01, .95, F + 2.15); side = box(.997, F + .172, 1.144, F + 2.147); gl = box(.189, F + 1.10, .817, F + 1.95) | box(1.024, F + .20, 1.115, F + .60) | box(1.024, F + 1.03, 1.115, F + 2.01)
    pan = box(.135, F + .174, .871, F + .619) | box(.135, F + 1.012, .871, F + 2.014) | box(.093, F + .619, .911, F + 1.012); return f(R - leaf - side, .06) + f(leaf - gl, .025) + f(pan - gl, .050) + f(side - gl, .025), f(gl, .008)


def leaves(items, F, h=2.10):
    """plain inner doors 80/210 and 90/210 with two fields"""
    out = []
    for g in items:
        c = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; w = max(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])); out.append(P.doors([(g, w)], F, h, deep=.02))
    return S.union(out)


# ---- stairs
X0, TREAD = 4.40, .25
YA, YB = (6.35, 7.50), (5.00, 6.15)                          # first flight away from the road, second flight towards it


def treads():
    """1 to 6 straight, 7 a wedge, 8 the landing, 9 a wedge, 10 to 15 straight back (drawn nosing lines); riser 16 is the next floor"""
    s = lambda y: 5.90 + (abs(y - 6.25) - .10) * (.478 / 1.10); a = [box(X0 + TREAD * k, YA[0], X0 + TREAD * (k + 1), YA[1]) for k in range(6)]; b = [box(5.90 - TREAD * (k + 1), YB[0], 5.90 - TREAD * k, YB[1]) for k in range(6)]
    seven = Polygon([(5.90, 6.35), (s(7.5), 7.5), (5.90, 7.5)]); nine = Polygon([(5.90, 6.15), (5.90, 5.0), (s(5.0), 5.0)]); eight = Polygon([(5.90, 6.15), (s(5.0), 5.0), (6.90, 5.0), (6.90, 7.5), (s(7.5), 7.5), (5.90, 6.35)])
    return [S.polys(prec(g & STAIR))[0] for g in a + [seven, eight, nine] + b]


def railing(hand, posts, thick=.035, wide=.03, bar=.03):
    """handrail along the 3D points `hand` (its middle), posts [(x, y, foot)] that stand on the steps and end under it"""
    out = [S.bar(p, q, wide, thick) for p, q in zip(hand[:-1], hand[1:])] + [S.prism(box(x - wide / 2, y - wide / 2, x + wide / 2, y + wide / 2), z - thick / 2, z + thick / 2) for x, y, z in hand]; P = np.array(hand, float)
    for x, y, z in posts:
        q = np.array([x, y]); D = [np.linalg.norm(P[i, :2] - q) + np.linalg.norm(P[i + 1, :2] - q) - np.linalg.norm(P[i + 1, :2] - P[i, :2]) for i in range(len(P) - 1)]; i = int(np.argmin(D)); s = np.linalg.norm(P[i, :2] - q) / max(np.linalg.norm(P[i + 1, :2] - P[i, :2]), 1e-9)
        out.append(S.prism(box(x - bar / 2, y - bar / 2, x + bar / 2, y + bar / 2), z - .02, P[i, 2] + (P[i + 1, 2] - P[i, 2]) * min(s, 1)))
    return S.union(out)


def main_stair(F):
    """two flights round a well of 20 cm, 10 cm thick, the two wedges and the landing as level slabs, a drop beam of 20 x 20 where the landing meets the wall (section A-A). Railing of the same section: one post on every step, handrail 78 cm over the middle of the step"""
    T, r = treads(), (UP[F] - F) / 16; k = F + 8 * r; H = .7675; xs = [4.54 + TREAD * i for i in range(6)]; near = lambda a, b: prec(a & b.buffer(.15, join_style=2))
    m = P.flight(T[:6], F, r, waist=.107, above=SLAB, base=F) + P.flight(T[9:], F + 9 * r, r, waist=.107, above=SLAB) + S.union([S.prism(T[i], F + (i + 1) * r - SLAB, F + (i + 1) * r) for i in (6, 7, 8)])
    m = m + S.prism(near(T[7], T[6]), F + 7 * r - SLAB, k) + S.prism(near(T[8], T[7]), k - SLAB, k + r) + S.prism(prec(box(6.85, 5.0, 6.90, 7.5) & STAIR), k - 2 * SLAB, k - SLAB); y0, y1, e = 6.338, 6.162, 5.885
    up = lambda x: F + r * (1 + (x - 4.54) / TREAD) + H; down = lambda x: UP[F] - r * (1 + (x - 4.54) / TREAD) + H
    hand = [(4.268, y0, up(4.268)), (e, y0, up(e)), (e, y1, down(e)), (4.268, y1, down(4.268))]
    feet = [(4.268, y0, F), *[(x, y0, F + r * (i + 1)) for i, x in enumerate(xs)], (e, y0, F + 6 * r), (e, y1, k), *[(x, y1, UP[F] - r * (i + 1)) for i, x in enumerate(xs)], (4.268, y1, UP[F])]
    return m, railing(hand, feet)


STEEP = [Polygon([(5.45, 8.35), (6.15, 8.233), (6.15, 8.45), (5.45, 8.45)]), Polygon([(5.45, 8.35), (6.15, 8.001), (6.15, 8.233)]), Polygon([(5.45, 8.35), (6.15, 7.723), (6.15, 8.001)]), Polygon([(5.45, 8.35), (5.898, 7.65), (6.15, 7.65), (6.15, 7.723)]),
         Polygon([(5.45, 8.35), (5.647, 7.65), (5.898, 7.65)]), Polygon([(5.45, 8.35), (5.45, 7.65), (5.647, 7.65)])] + [box(5.25 - .20 * k, 7.65, 5.45 - .20 * k, 8.35) for k in range(8)]
MIRROR = lambda g: shapely.transform(g, lambda p: np.c_[p[:, 0], 12.50 - p[:, 1]])                              # the two flats lie mirrored about y = 6.25
INNER = box(3.85, 7.65, 6.15, 8.35) | box(5.45, 8.35, 6.15, 8.45)                                               # opening of the inner stair in the attic floor


def inner_stair(T):
    """from floor 3 up to the room under the roof: 14 treads and the attic floor, 15 risers of 18.3 cm"""
    r = (ATTIC - F3) / 15; m = P.flight(T[6:], F3 + 6 * r, r, waist=.10, above=SLAB, landing=0) + S.union([S.prism(g, max(F3, F3 + (k - 1) * r - .02), F3 + (k + 1) * r) for k, g in enumerate(T[:6])]); s = np.sign(T[0].centroid.y - 6.25); y = 6.25 + s * 2.085
    z = lambda x: F3 + 7 * r + .88 + (5.35 - x) * r / .20; hand = [(5.40, y, z(5.40)), (3.95, y, z(3.95)), (3.865, y, ATTIC + .88)]; feet = [(5.35 - .20 * k, y, F3 + (7 + k) * r) for k in range(8)] + [(3.865, y, ATTIC)]; return m, railing(hand, feet, bar=.02)


# ---- beams and slabs
def ring(g, d):
    return g - g.buffer(-d, join_style=2)


def beams(F):
    """beams under the floor F, as outlines: under the outer walls, along the balcony edges, round the stair hall, where the sections cut them"""
    b = [box(3.15, 4.85, 3.40, 7.65), box(6.80, 4.75, 7.05, 7.75), box(3.15, 4.75, 8.80, 5.0), box(3.15, 7.50, 8.80, 7.75)]
    b += [box(6.25, 3.95, 8.80, 4.20), box(6.25, 8.30, 8.80, 8.55)] if F in (BASE, GROUND) else [box(7.05, 4.05, 8.80, 4.30), box(7.05, 8.20, 8.80, 8.45)]          # section B-B: flush with the wall face on the side of the bedroom / WC, 15 cm into the bath
    if F == BASE: return b + [ring(HOUSE, .25), box(8.75, 9.447, 9.0, 12.5) | box(8.75, 9.20, 12.0, 9.447 + .05)]
    if F == GROUND: return b + [ring(HOUSE, .25)] + [ring(g, .25) & g for g in (join(BALC0[0] | HOUSE), join(BALC0[1] | HOUSE))]
    k = unary_union([g.buffer(.01, join_style=2) for g in KITCHEN]); o = BODY if F == ATTIC else FULL; r = ring(o, .25) - (k if F != F1 else Polygon()); r2 = ring(BODY, .25) - (k if F != F1 else Polygon())
    return b + [r, r2] + ([HOUSE & (box(0, 0, 9, .25) | Polygon([(0, 12.90), (9, 12.503), (9, 12.253), (0, 12.65)]))] if F == F1 else [])


def floor_slab(add, F, outline, void):
    b = unary_union(beams(F)) & outline - void; wet = unary_union(WET.get(F, [])); w = wet - b
    add("floor slab", S.prism(prec(outline - void - w), F - SLAB, F), F, "slab"); add("beams", S.prism(prec(b), F - BEAM, F - SLAB), F, "slab")
    if not wet.is_empty: add("dropped slab under the wet rooms", S.prism(prec(w), F - BEAM, F - BEAM + SLAB), F, "slab"); add("fill of the wet rooms", S.prism(prec(w), F - BEAM + SLAB, F), F, "slab")
    skin = b.buffer(.006, join_style=2) - outline.buffer(-.001, join_style=2)                          # hairline rests of the wall in front of a beam
    return S.prism(prec(b), F - BEAM, F) + S.prism(prec(wet), F - BEAM, F) + S.prism(skin, F - BEAM, F)


# ---- storeys
def add_openings(add, F, items, W):
    """[((p, q), sill, head, kind)] -> solids of frames, doors, glass and sills"""
    fr, gl, si, do, dg = [], [], [], [], []
    for (p, q), z0, z1, k in items:
        if k == "door": f, g = balcony_door(p, q, F); do.append(f); dg.append(g); continue
        D = [np.asarray(e) for d in items if d[3] == "door" for e in d[0]]; ends = [0 if any(np.linalg.norm(e - np.asarray(c)) < .05 for e in D) else .10 for c in (p, q)]
        f, g, s = window(p, q, z0, z1, light=k in ("light", "rear", "twin"), flip=k == "rear", ends=ends, kind=k); fr.append(f); gl.append(g); si.append(s)
    add("window frames", S.union(fr), F, "frame"); add("glass", S.union(gl), F, "glass"); add("window sills", S.union(si) - S.prism(prec(W), F, F + 3), F, "frame")
    if do: add("balcony doors", S.union(do), F, "door"); add("panes of the balcony doors", S.union(dg), F, "glass")


def balustrades(add, F, balconies, walls):
    """solid balcony walls, 10 cm, 90 cm high (section A-A)"""
    o = FULL if F != GROUND else None; r = unary_union([ring(o, .10) & b for b in balconies]) if o else unary_union([ring(BALC0[0] | HOUSE, .10) & BALC0[0], ring(BALC0[1] | HOUSE, .10) & BALC0[1] & box(-2, 7.7, .0, 13)])
    add("balcony walls", S.prism(prec(r - walls), F, F + .90), F, "wall")


def upper(add, F, X):
    """floors 1 to 3: two equal flats, mirrored about y = 6.25"""
    it, ho, inn = [], [], []; z0, z1 = F + .90, F + HEAD
    for g in X.gaps:
        x0, y0, x1, y1 = g.bounds; w = max(x1 - x0, y1 - y0); side = "A" if x1 < .2 else "F" if x0 > 8.8 else "front" if y1 < -1.3 else "rear" if y0 > 13.8 else None
        if side is None:
            if y1 > -.3 and y0 < 12.9: inn.append(g)
            continue
        if w < .85 and side in "AF" and w > .6: it.append((middle(g, side), F, z1, "door")); ho.append((g, F, z1)); continue
        s = z0 if w > .6 else F + 1.745; it.append((middle(g, side), s, z1, "rear" if side == "rear" else "light")); ho.append((g, s, z1))
    for y, side in ((-.525, "front"), (13.175, "rear")):       # kitchens: door and window side by side under one lintel
        d, a, b = (4.399, 5.199, 6.199) if side == "front" else (4.375, 5.175, 6.175); D, V = box(d, y - .075, a, y + .075), box(a, y - .075, b, y + .075); it += [(middle(D, side), F, z1, "door"), (middle(V, side), z0, z1, "rear" if side == "rear" else "light")]; ho += [(D, F, z1), (V, z0, z1)]
    flats = [g for g in inn if g.bounds[0] > 3.4 and g.bounds[2] < 4.4 and g.bounds[1] > 4.8 and g.bounds[3] < 7.7]; inn = [g for g in inn if g not in flats]
    return it, ho + [(g, F, F + 2.10) for g in inn] + [(g, F, F + 2.20) for g in flats], inn, flats


def build(w, sh):
    add = lambda n, m, F, kind, why="": w.add(n, m, "block", STOREY[F], kind, why); X = {F: Plan(sh[k]) for F, k in PLAN.items()}; T = treads(); cuts = {}
    # ---- floors with their beams; cuts: what the walls below must leave free
    cuts[BASE] = floor_slab(add, BASE, GARAGE, SHAFT); cuts[GROUND] = floor_slab(add, GROUND, join(HOUSE, *BALC0, LANDING), SHAFT)
    for F in (F1, F2, F3): cuts[F] = floor_slab(add, F, FULL, SHAFT)
    cuts[ATTIC] = floor_slab(add, ATTIC, BODY, unary_union([SHAFT, INNER, MIRROR(INNER)]))
    for F in (F1, F2, F3):
        it, ho, inn, flats = upper(add, F, X[F]); add("walls and columns", P.openings(X[F].W, F, UP[F] - SLAB if F != F3 else 12.40, ho, grid=1e-4) - cuts[UP[F]] - (S.prism(BODY.buffer(.002, join_style=2), ATTIC - SLAB, 13) if F == F3 else S.EMPTY), F, "wall")
        add_openings(add, F, it, X[F].W); add("inner doors", leaves(inn, F), F, "door"); add("entrance doors of the flats", S.union([flat_door(g, F, 1 if g.centroid.y < 6 else -1) for g in flats]), F, "door")
        balustrades(add, F, [box(-2, -2, 0, 15), box(9, -2, 11, 15), *KITCHEN], X[F].W)
    ground_floor(add, X[GROUND], cuts[F1]); first_basement(add, X[BASE], cuts[GROUND]); second_basement(add, X[LOW], cuts[BASE])
    for F in PLAN:
        m, r = main_stair(F); add("stair", m, F, "stair"); add("stair railing", r, F, "guard")
    for n, t in (("rear flat", STEEP), ("front flat", [MIRROR(g) for g in STEEP])):
        m, r = inner_stair(t); add(f"inner stair of the {n}", m, F3, "stair"); add(f"railing of the inner stair, {n}", r, F3, "guard", "the plans draw no railing")
    return X


def ground_floor(add, X, cut):
    F = GROUND; it, ho, inn = [], [], []; z0, z1 = F + .90, F + HEAD
    G = list(X.gaps) + [box(0, 3.25, .15, 4.45), box(4.399, 0, 5.199, .15), box(5.199, 0, 6.099, .15), box(0, 9.825, .15, 10.625), box(0, 10.625, .15, 11.825)]; house = next(g for g in G if g.bounds[0] < .01 and 5.6 < g.bounds[1] < 5.8)
    for g in G:
        x0, y0, x1, y1 = g.bounds; W = max(x1 - x0, y1 - y0); side = "A" if x1 < .2 else "F" if x0 > 8.8 else "front" if y1 < .2 else "rear" if y0 > 12.3 else None
        if g is house: continue
        if side is None: inn.append(g); continue
        if .6 < W < .85: it.append((middle(g, side), F, z1, "door")); ho.append((g, F, z1)); continue
        s = z0 if W > .6 else F + 1.745; it.append((middle(g, side), s, z1, "light" if side != "front" or x0 < 4.9 else "twin" if x0 < 6.5 else "plain")); ho.append((g, s, z1))
    it, ho = once(it, ho); add_openings(add, F, it, X.W); flats = [g for g in inn if g.bounds[0] > 3.4 and g.bounds[2] < 4.4 and g.bounds[1] > 4.8 and g.bounds[3] < 7.7]; inn = [g for g in inn if g not in flats]
    a, b = house_door(house, F); add("house door", a, F, "door"); add("panes of the house door", b, F, "glass"); add("inner doors", leaves(inn, F), F, "door"); add("entrance doors of the flats", S.union([flat_door(g, F, 1 if g.centroid.y < 6 else -1) for g in flats]), F, "door")
    holes = ho + [(house, F, F + HEAD)] + [(g, F, F + 2.10) for g in inn] + [(g, F, F + 2.20) for g in flats]; add("walls and columns", P.openings(X.W, F, F1 - SLAB, holes, grid=1e-4) - cut, F, "wall"); balustrades(add, F, None, X.W)
    # ---- steps to the house door: five risers of 20 cm along the wall, a railing with upright bars (left facade)
    T = [box(-1, 4.50 + .25 * k, 0, 4.75 + .25 * k) for k in range(4)]; add("steps to the house door", P.flight(T, 0.0, .20, waist=.10, above=SLAB, base=-.25) + S.prism(box(-1, 4.45, 0, 4.75), -.60, -.10), F, "stair")
    x = -.975; hand = [(x, 4.52, .20 + .87), (x, 5.50, F + .87), (x, 7.10, F + .87)]; feet = [(x, 4.53, .20), (x, 4.72, .20), (x, 4.97, .40), (x, 5.22, .60), (x, 5.47, .80)] + [(x, 5.52 + .2275 * k, F) for k in range(7)] + [(x, 7.10, F)]; add("railing of the steps", railing(hand, feet, thick=.03, wide=.05), F, "guard")


def once(it, ho):
    """gaps and hand-named openings may hold the same place twice"""
    k = []
    for i, h in enumerate(ho):
        if not any(h[0].intersection(ho[j][0]).area > .5 * h[0].area for j in k): k.append(i)
    return [it[i] for i in k], [ho[i] for i in k]


def first_basement(add, X, cut):
    """sills from the facades: they lie on the ground outside (left 0.00, front -0.10 / -0.50 / -0.70, right -0.70 / -0.60, rear 0.00 / 0.00 / -0.31); the plan still writes the heights of the floor above at the rear. bare: the front facade draws no sill under the middle and the right window"""
    F = BASE; it, ho, inn = [], [], []; z1 = F + HEAD; G = list(X.gaps) + [box(0, 3.25, .15, 4.45), box(5.199, 0, 6.099, .15)]
    for g in G:
        x0, y0, x1, y1 = g.bounds; W = max(x1 - x0, y1 - y0); side = "A" if x1 < .2 else "F" if x0 > 8.8 else "front" if y1 < .2 else "rear" if y0 > 12.3 else None
        if side is None: inn.append(g); continue
        s = {"A": 0.0, "front": -.10 if x0 < 3 else -.50 if x0 < 6.5 else -.70, "F": -.0 if W < .6 else -.70 if y0 < 5 else -.60, "rear": -.31 if x0 < 3 else 0.0}[side]
        it.append((middle(g, side), s, z1, "bare" if side == "front" and x0 > 3 else "pair" if side == "A" else "plain")); ho.append((g, s, z1))
    it, ho = once(it, ho); add_openings(add, F, it, X.W); flats = [g for g in inn if g.bounds[0] > 3.4 and g.bounds[2] < 4.4 and g.bounds[1] > 4.8 and g.bounds[3] < 7.7]; inn = [g for g in inn if g not in flats]
    add("inner doors", leaves(inn, F), F, "door"); add("entrance doors of the flats", S.union([flat_door(g, F, 1 if g.centroid.y < 6 else -1) for g in flats]), F, "door")
    add("walls and columns", P.openings(X.W, F, GROUND - SLAB, ho + [(g, F, F + 2.10) for g in inn] + [(g, F, F + 2.20) for g in flats], grid=1e-4) - cut, F, "wall")


RAMP_SIDE = box(8.7, -6, 12.1, -.001) | box(11.7, -6, 12.1, 9.447)                                              # retaining walls of the open ramp: in ground.py


def second_basement(add, X, cut):
    F = LOW; W = X.W - RAMP_SIDE; G = [g for g in X.gaps if g.bounds[2] < 6]; add("walls and columns", P.openings(W, F, BASE - SLAB, [(g, F, F + 2.10) for g in G]) - cut, F, "wall"); add("doors", leaves(G, F), F, "door")
    add("floor slab", S.prism(prec(GARAGE - box(9, 9.4, 12, FLAT)), F - SLAB, F), F, "slab"); tanks = [box(7.085, 6.41, 8.815, 7.465), box(7.085, 5.035, 8.815, 6.075) - box(8.35, 6.0, 9, 6.4)]
    tanks = [t - box(8.38, 6.05, 9, 6.45) for t in tanks]; add("water tanks", S.union([S.prism(ring(t, .02), F, F + 2.0) + S.prism(t, F, F + .02) for t in tanks]), F, "furniture", "two tanks of 4 tons; height is mine")
    strips = [box(a, 0, b, 12.5) for a, b in ((0, 1), (2.715, 3.715), (6.43, 7.43), (8.025, 9))] + [box(0, 0, 9, 1), box(0, 3.64, 9, 5.28), box(0, 7.30, 9, 9.02), Polygon([(0, 11.90), (9, 11.503), (9, 12.503), (0, 12.90)]), Polygon([(0, 19.1), (12, 18.7), (12, 17.7), (0, 18.1)]), box(0, 12, 1, 19), box(11, 9.4, 12, 18.6)]
    add("foundation strips", S.prism(prec(unary_union(strips) & GARAGE), F - 1.0, F - SLAB), F, "slab", "width and depth from both sections, how they run from the walls above; no foundation plan in the set. The strip under the wall of the ramp side is drawn from x = 8.00, 2 cm past the cut of section B-B, which shows earth there: built from 8.025")


FLAT = 10.25                                                 # where the ramp of 15 % meets the garage floor
