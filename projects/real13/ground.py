"""real13: the ground between two roads. Written levels stand at the plot corners, in the yard and on the roads; between them the surfaces run evenly.
Car access as on both site plans: gate in the south-west corner, ramp along the west wall down to the lift gate at -3.00; entrance yard -0.50 north, which ends as a deck over the lift"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S

DEEP = -7.6
YARD, DECK, LANE, PAD = -0.50, -0.50, -3.00, -1.50                             # entrance yard (written), lift gate = floor of the 2nd basement, south garden (section B-B)
LIMIT = box(-13.5, -29.5, 34.0, 7.0)


def ring(sh):
    """the five corners of the plot (shop plan, drawn 1:1): north-west, north-east, east, south-east, south-west"""
    s = sh["b1"]; Q = [s.pts(e) for e in s.ents(layer="TEFRIS", kind=["line", "poly"]) if np.linalg.norm(np.ptp(s.pts(e), axis=0)) > 5]; p = np.vstack(Q); near = lambda x, y: p[np.argmin(np.hypot(p[:, 0] - x, p[:, 1] - y))]
    return np.array([near(-8.6, 3.1), near(22.08, 3.1), near(23.1, -5.5), near(16.04, -16.15), near(-8.6, -12.8)])


def border(R):
    """levels along the plot border, from the marks beside it"""
    f = lambda x: R[4][1] + (R[3][1] - R[4][1]) * (x - R[4][0]) / (R[3][0] - R[4][0])
    pts = [(*R[0], YARD), (*R[1], -.13), (*R[2], 0.0), (*R[3], -1.65), (-2.3, f(-2.3), -1.75), (*R[4], -1.45), (*R[0], YARD)]          # north-west: both sections and the north facade run on at -0.50 behind the wall
    l = LineString([p[:2] for p in pts]); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(pts)[:, :2], axis=0), axis=1))]; z = [p[2] for p in pts]
    return l, lambda x, y: float(np.interp(l.project(Point(x, y)), c, z))


def build(w, sh, X):
    R = ring(sh); plot = Polygon(R); BL, zb = border(R); foot = X.b1; prec = lambda g: shapely.set_precision(g, 1e-4); add = lambda n, m, kind="ground", why="", st="land": w.add(n, m, storey=st, kind=kind, inferred=why)
    # what the building takes out of the earth
    wells = [(o, r, z) for o, r, z in X.wells]; house = S.union([S.prism(X.b3.buffer(.001), DEEP - 1, -2.99), S.prism(X.b2 | X.lift.buffer(.25, join_style=2), -3.01, 9), S.prism(foot, -.81, 9)] + [S.prism(o, z - .16, 9) for o, _, z in wells])
    T = .20; wall_n = plot & box(-20, R[0][1] - T, 40, 9) - box(R[1][0] - .3, 0, 40, 9) | plot & box(R[0][0], R[0][1] - T, 22.1, 9); wall_w = plot & box(-20, -20, R[0][0] + T, 9)
    so = LineString([R[4], R[3]]); wall_s = plot & so.buffer(T, cap_style=2); gx = (R[4][0] + T, -3.51); gate = box(gx[0], -20, gx[1], -9); wall_s = wall_s - gate - wall_w
    # ---- north: entrance yard -0.50, up to the 25 m road; deck over the lift is a slab of the building
    e0 = 11.55; e1 = 16.30; top_x = 17.406; yn = R[0][1]; north = prec(plot & box(-5.595, 0, 40, yn) - wall_n); fore = prec(plot & Polygon([(top_x, 0), (40, 0), tuple(R[2]), (e1, -6.698), (e1, -6.398), (top_x, -6.398)]))
    zn = lambda x, y: float(np.interp(x, [e0, e1], [YARD, 0.0])) if x <= e1 else float(-.13 * np.clip(y / yn, 0, 1) * np.clip((x - e1) / (R[1][0] - e1), 0, 1))
    zf = lambda x, y: 0.0
    # ---- ramp along the west wall
    edge = [(-6.07, -4.048), (-6.07, -8.69), (-5.69, -13.19)]; west = prec(plot & Polygon([(-20, yn), (-5.595, yn), (-5.595, -4.048), *edge, (-5.69, -20), (-20, -20)]) - wall_w - wall_n); y0 = -3.80; lane = west & box(-20, y0, 0, 9); ramp = prec(west - lane)
    yr = lambda x: so.interpolate(so.project(Point(x, R[4][1]))).y; zr = lambda x, y: float(np.interp(y, [yr(x), y0], [zb(x, yr(x)), LANE]))
    # ---- south: parking places 1 and 2, garden, bank to the road corner
    south = prec(plot & Polygon([(-5.69, -20), (40, -20), (40, 0), tuple(R[2]), (e1, -6.698), (14.643, -9.2), (2.1, -9.2), (-1.35, -8.73), (-1.35, -4.048), *edge]) - wall_s); south = max(S.polys(south), key=lambda g: g.area)
    flat = [(*edge[0], PAD), (*edge[1], PAD), (-1.35, -8.73, PAD), (-1.35, -4.048, PAD)]; pad = prec(Polygon([p[:2] for p in flat])); garden = prec(south - pad)
    foot_l = LineString([(-6.07, -8.69), (-1.35, -8.73), (2.1, -9.2), (10.3, -9.2), (14.643, -9.2), (e1, -6.698), tuple(R[2])]); fz = [PAD, PAD, PAD, PAD, -.95, 0.0, 0.0]; fc = [foot_l.project(Point(p)) for p in foot_l.coords]
    zgate = lambda x, y: float(np.interp(y, [yr(x), -8.69], [zb(x, yr(x)), PAD]))
    def ze(x, y):
        p = Point(x, y)
        if foot_l.distance(p) < .02: return float(np.interp(foot_l.project(p), fc, fz))
        if LineString(edge[1:]).distance(p) < .02: return zgate(x, y)
        return zb(x, y)
    gf = S.between(garden, ze); under = house
    zg = lambda x, y: PAD if pad.buffer(.02).contains(Point(x, y)) else gf(x, y)
    tin = lambda g, f, st=.8: S.union([S.tin(q, f, DEEP, step=st) for q in S.polys(g) if q.area > .005])
    add("entrance yard", tin(north, zn) - under); add("forecourt of the shop", tin(fore, zf, 2.0) - under, "paving"); add("lane to the car lift", tin(lane, lambda x, y: LANE, 3.0) - under, "paving"); add("ramp", tin(ramp, zr, .7) - under, "paving", "course from both site plans; 13 % is written, between the road (-1.5) and the lift gate (-3.00) it needs 16 %")
    add("parking places 1 and 2", tin(pad, lambda x, y: PAD, 3.0) - under, "paving", "level of the south garden in section B-B; the site plan writes none"); add("south garden", tin(garden, gf, .7) - under)
    # bays: thin lines as on the site plan
    s = sh["site2"]; bays = [s.pts(e) for e in s.ents(layer="MERD.*|DUVAR|OLÇÜ", kind="poly") if abs(np.ptp(s.pts(e)[:, 0]) - 2.2) < .06 and abs(np.ptp(s.pts(e)[:, 1]) - 4.5) < .06]
    lines = [S.prism(Polygon(q).exterior.buffer(.04, join_style=2), zg(*Polygon(q).centroid.coords[0]) - .02 if q[:, 1].max() < -4 else DECK - .02, (zg(*Polygon(q).centroid.coords[0]) if q[:, 1].max() < -4 else DECK) + .008) for q in bays]
    if lines: add("lines of the parking places", S.union(lines), "paint", "drawn on the site plans", "garden")
    # ---- walls: garden wall 20 cm with coping (detail: 100 high, coping wider than the wall); top +0.90 in the north (sections, facades), 1.00 over the ground beside it elsewhere
    def garden_wall(g, zt, n, why=""):
        # coping of the detail sheet: 15 cm high outside, falling to 5 cm on the side of the garden
        body = S.union([S.tin(q, lambda x, y: zt(x, y) - .15, DEEP, step=1.5) for q in S.polys(g)]); cap = prec(g.buffer(.075, join_style=2)); off = lambda x, y: plot.exterior.distance(Point(x, y)) * (1 if plot.contains(Point(x, y)) else -1); h = lambda x, y: zt(x, y) - .10 * float(np.clip((off(x, y) + .015) / .26, 0, 1))
        a, b = plot.buffer(.015, join_style=2), plot.buffer(-.245, join_style=2); cope = S.union([S.tin(q, h, DEEP, step=1.5) for part in (cap - a, cap & a - b, cap & b) for q in S.polys(prec(part)) if q.area > 1e-4]) - S.union([S.tin(q, lambda x, y: zt(x, y) - .15, DEEP - 1, step=1.5) for q in S.polys(cap.buffer(.01))])
        add(n, (body + cope) - under - (S.prism(gate, -9, 9) if "south" in n else S.prism(box(0, 0, .001, .001), 0, .001)), "wall", why, "garden")
    garden_wall(wall_n, lambda x, y: .90, "garden wall north"); garden_wall(wall_w - wall_n, lambda x, y: zb(R[0][0], y) + 1.0, "garden wall west", "height by the detail sheet: 1.00 over the ground of the neighbour"); garden_wall(wall_s, lambda x, y: zb(x, y) + 1.0, "garden wall south", "height by the detail sheet; the gate opening reaches to the end of the drawn gate leaf")
    # retaining walls: end of the yard at the lane (2nd basement plan), between ramp and parking places
    rw = box(-5.595, 0, -5.345, yn - T); add("retaining wall at the lane", S.prism(rw, DEEP, YARD) - under, "wall", "", "garden"); ramp_w = prec(LineString(edge).buffer(.10, cap_style=2, join_style=2) & plot - gate & box(-9, -20, -1.4, 0)); hi = lambda x, y: max(zr(x, y), PAD if y > -8.69 else zgate(x, y)) + .10
    ramp_w = LineString([(-6.0, -4.06), (-6.0, -8.69), (-5.60, yr(-5.6) + .02)]).buffer(.10, cap_style=2, join_style=2); add("wall between ramp and parking places", S.tin(ramp_w, hi, DEEP, step=.8) - under, "wall", "the ramp lies up to 1.40 m lower than the parking places", "garden")
    rail = S.guard([(-5.52, yn - T - .05), (-5.52, -3.97), (-1.42, -3.97)], DECK, h=1.0, every=1.25) + S.guard([(-6.0, -4.15), (-6.0, -8.60)], PAD + .10, h=.90, every=1.25); add("railings of the deck and the ramp wall", rail, "guard", "up to 2.50 m drop; no sheet draws a railing", "garden")
    # shop steps: three risers down to the landing in front of the door
    st = [box(16.906, -6.398, 17.156, 0), box(17.156, -6.398, top_x, 0)]; land = box(e1, -6.398, 16.906, 0); add("steps in front of the shop", S.prism(land, DEEP, -.50) + S.steps(st, -.50, .50 / 3, base=DEEP) - under, "stair", "", "garden")
    sides = box(e1, 0, top_x, .15) | box(e1, -6.698, top_x, -6.398); add("side walls of the shop steps", S.prism(sides, DEEP, .05) - under, "wall", "the landing lies 50 cm below the forecourt", "garden")
    # light wells: walls to the ground, grating
    for k, (o, r, z) in enumerate(wells):
        zt = zn if o.centroid.y > 0 else zg; x0, y0, x1, y1 = o.bounds; inn = o - r; lv = max(zt(x, y) for x in (x0, (x0 + x1) / 2, x1) for y in ((y0, y1) if y0 < 0 else (y0, min(y1, yn - .2)))) + .03          # level rim, 3 cm over the highest point of the ground beside it
        bars = S.union([S.prism(LineString([(x, y0), (x, y1)]).buffer(.012, cap_style=2) & inn, lv - .05, lv - .005) for x in np.arange(x0 + .10, x1, .10)]); m = S.prism(r, z - .15, lv) + S.prism(o, z - .15, z) + bars; w.add(f"light well {k + 1}", m, storey="garden", kind="wall", inferred="bottom -4.00 / -1.50 is written; its top at the ground and the grating are my choice")
    # septic tank under the forecourt: only the cover shows
    t = [s.pts(e) for e in s.ents(kind="poly", box=(18, -2, 22.5, 0)) if e.closed or len(e.pts) == 5]; t = [q for q in t if 2.2 < np.ptp(q[:, 0]) < 2.6 and .8 < np.ptp(q[:, 1]) < 1.2]
    if t: b = box(*t[0].min(0), *t[0].max(0)); add("cover of the septic tank", S.prism(b, -.10, .02) + S.prism(box(b.centroid.x - .3, b.centroid.y - .3, b.centroid.x + .3, b.centroid.y + .3), 0, .05), "paving", "FOSEPTİK is a buried tank", "garden")
    # ---- roads and neighbours
    nb6 = prec(LIMIT & Polygon([(-20, yn), tuple(R[1]), (R[1][0] - .116 * 1.17, yn + 10), (-20, yn + 10)])); nb8 = prec(LIMIT & Polygon([(-20, yn), tuple(R[0]), tuple(R[4]), (-20, R[4][1] + .136 * 11.4)])); road = prec(LIMIT - plot - nb6 - nb8); road = max(S.polys(road), key=lambda g: g.area)
    zrd = lambda x, y: zb(x, y) if BL.distance(Point(x, y)) < .02 else (float(np.interp(x, [-13.5, R[4][0], -2.3, 15.5, 25.5], [-1.45, -1.45, -1.75, -1.65, 0.0])) if y < -8 or x < 0 else float(np.interp(y, [-9, 7], [0, -.2])))
    e = sh["site"].pts(next(e for e in sh["site"].ents(layer="TEFRIS", kind=["line", "poly"], box=(-14, -30, 34, -20)) if np.ptp(sh["site"].pts(e)[:, 0]) > 30)); u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); e = np.array([e[0] - u * 60, e[1] + u * 60]); far = prec(road & Polygon([*e, (e[1][0], -80), (e[0][0], -80)])); road = prec(road - far); zr2 = S.between(road, zrd)      # far edge of the 10 m road (site plan)
    add("roads", tin(road, zr2, 1.2)); add("land beyond the 10 m road", tin(far, lambda x, y: zrd(x, y - 10) if y - 10 < -8 else zrd(x, -9), 2.0), why="level with the road; nothing is drawn there"); add("neighbour plot north", tin(nb6, lambda x, y: zb(np.clip(x, R[0][0], R[1][0]), yn), 2.0), why="level with the border; nothing is drawn there"); add("neighbour plot west", tin(nb8, lambda x, y: zb(R[0][0], np.clip(y, R[4][1], yn)), 2.0), why="level with the border; nothing is drawn there")
    add("ground under the building", S.prism(X.b3, DEEP, -6.51))
    G = S.union([p.solid for p in w.parts if p.storey == "garden" and p.kind in ("wall", "stair", "paving")])          # walls, steps and wells stand in the earth
    for p in w.parts:
        if p.storey == "land" and p.group == "site": p.solid = p.solid - G
