"""real04: the twin block (2 villas), modelled once in its own frame. x along the garden front (0 - 15.172), y from the
garden front (0) to the entrance front (12.00), z = 0 at the garden / basement floor. Plans give x and y, the section z."""
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union
from shapely import affinity
from clay import solid as S, parts as P
from clay.sheet import Sheet, thin, at, gaps, rooms, written_areas
from clay.solid import Frame, Plane
from clay.world import World

L, D = 15.172, 12.0                                # outline of the block, from the plans
# heights from the section (see understanding.md), block-relative
GF, AF = 3.00, 6.15                                # floors: ground, attic
S1, S2 = 2.85, 6.00                                # undersides of the slabs above
EAVES, BREAK, RIDGE = 6.65, 8.35, 6.15 + 3.64      # top of the fascia, break of the mansard, peak (364 above the attic floor)
STEEP, FLAT = 0.26, 0.2055                         # roof thicknesses, measured vertically
OV = 0.50                                          # eaves outside the walls
# heights no sheet gives
DOOR, HEAD, SILL = 2.10, 2.30, 1.00                # 2.30: the only door height written in the file (tag K01 95/230)


def sheets(d):
    return dict(
        bas=Sheet(d, Frame((725362.90, 4491480.38), scale=100), (725330, 4491450, 726910, 4492710), "basement"),
        zem=Sheet(d, Frame((723221.26, 4489906.90), scale=100), (723190, 4489880, 724770, 4491140), "ground floor"),
        cat=Sheet(d, Frame((724157.20, 4487865.60), scale=100), (724120, 4487830, 725710, 4489095), "attic"))


def mirror(g):
    return affinity.affine_transform(g, [-1, 0, 0, 1, L, 0])


def read(s, reach=0.52):
    """closed wall shapes, columns, glass centre lines and doors of one plan"""
    es = s.ents(layer=["DBM_w_sld", "A-BA"], kind=["poly", "line"], mode="touch")
    walls = thin(s.faces(es, reach=reach), 0.41)
    glass = P.pairs([s.line(e) for e in s.ents(layer="0", color=4, kind=["poly", "line"])])
    doors = []
    dr = s.ents(layer="0", color=8, block="eeere")
    for h in sorted({e.handle for e in dr}):
        leaf = next(s.pts(e) for e in dr if e.handle == h and e.kind == "poly")
        arc = next(s.pts(e) for e in dr if e.handle == h and e.kind == "arc")
        p, q = P.door_symbol(leaf, arc); m = (p + q) / 2
        gap = [g for g, w, t in gaps(walls) if g.distance(Point(m)) < 0.03]
        doors.append((gap[0] if gap else P.through(walls, p, q), leaf, p, q, not gap))
    return walls, glass, doors


def roof():
    """the mansard: steep faces from the eaves to the break, four flat faces from the break to the peak on the party wall"""
    c = (L / 2, D / 2)
    side = [Plane.from_edge((x, 0), (x, 1), BREAK, (RIDGE - BREAK) / (L / 2 - 1.50), c) for x in (1.50, L - 1.50)]
    ends = [Plane.from_edge((0, y), (1, y), BREAK, (RIDGE - BREAK) / (D / 2 - 1.70), c) for y in (1.70, D - 1.70)]
    steep = [Plane.from_edge((0, y), (1, y), EAVES, (BREAK - EAVES) / (1.70 + OV), c) for y in (-OV, D + OV)]
    over = unary_union([box(1.50, -OV, L - 1.50, D - 1.70), box(3.017, D - 1.70, L - 3.017, D + OV)])
    outer = S.under_roof(over, S2, side + ends + steep)
    inner = S.under_roof(over.buffer(1), S2 - 1, [p.shift(-FLAT) for p in side + ends] + [p.shift(-STEEP) for p in steep])
    under = [p.shift(-FLAT + 0.02) for p in side + ends] + [p.shift(-STEEP + 0.02) for p in steep]
    return outer - inner, under, over


def stair(s, z0, rise, storey, w):
    """both flights of the stair, from the riser lines of the plan block: 6 straight, 6 winding, 6 straight = 18 risers"""
    broken = lambda q: abs(q[0, 1] - 8.713) < 0.01                  # the two slanted lines of the cut symbol
    ls = [LineString(s.pts(e)) for e in s.ents(block="merdiven", box=(4.6, 7.5, 7.5, 9.8)) if len(e.pts) == 2 and not broken(s.pts(e))]
    walk = LineString([(4.68, 9.218), (6.2, 9.218), (6.75, 9.05), (6.95, 8.643), (6.75, 8.2), (6.2, 8.068), (4.70, 8.068)])
    r = P.risers(ls, walk)
    assert len(r) == 18, f"stair: {len(r)} riser lines instead of 18"
    well = box(4.0, 8.543, 6.415, 8.743)
    region = box(4.735, 7.593, 7.386, 9.693) - well - box(4.0, 7.5, 4.795, 8.6)
    t = P.treads(region, r[1:17], walk)
    assert len(t) == 17, f"stair: {len(t)} treads instead of 17"
    a = [S.steps(t, z0, rise, thick=0.16)]
    # balustrade around the drawn well between the flights
    x = lambda k: LineString(r[k]).centroid.x
    pit = lambda px, py: z0 + rise * (np.interp(px, [x(0), x(5)], [1, 6]) if py > 8.643 else np.interp(px, [x(17), x(12)], [18, 13]))
    a += [S.guard([(4.767, 8.721), (6.393, 8.721)], pit, 0.90, post=0.035, rail=0.044), S.guard([(6.393, 8.565), (4.767, 8.565)], pit, 0.90, post=0.035, rail=0.044)]
    m = S.union(a)
    w.add("stair left villa", m, storey=storey, kind="stair")
    w.add("stair right villa", m.mirror((1, 0, 0)).translate((L, 0, 0)), storey=storey, kind="stair")


def build(d):
    w = World(); sh = sheets(d)
    hole = unary_union([h for h in (box(4.795, 7.593, 7.386, 9.693),) for h in (h, mirror(h))])
    full = box(0, 0, L, D)
    B, G, A, R = "1 basement", "2 ground floor", "3 attic", "4 roof"

    # ---------------------------------------------------------------- basement
    s = sh["bas"]; walls, glass, doors = read(s)
    w.add("floor slab", S.prism(full, -0.15, 0.0), storey=B, kind="slab")
    holes, fr, gl, lv = [], [], [], []
    for p, q in glass:
        o = P.through(walls, p, q); front = abs(p[1] - q[1]) < 0.01
        sill, head = (0.0, S1) if front else (SILL, HEAD)      # garden front: glass from floor to slab
        holes.append((o, sill, head))
        f, g = P.window(p, q, sill, head, panes=5 if front else 4); fr.append(f); gl.append(g)
    for o, leaf, p, q, uncut in doors:
        holes.append((o, 0.0, DOOR)); lv.append(S.prism(Polygon(leaf), 0.005, DOOR - 0.03))
    w.add("walls and columns", P.openings(walls, 0.0, S1, holes), storey=B, kind="wall")
    w.add("window frames", S.union(fr), storey=B, kind="frame"); w.add("glass", S.union(gl), storey=B, kind="glass")
    w.add("inner doors", S.union(lv), storey=B, kind="door")
    stair(s, 0.0, GF / 18, B, w)

    # ---------------------------------------------------------------- ground floor
    s = sh["zem"]; walls, glass, doors = read(s)
    w.add("floor slab with balconies", S.prism(full - hole, S1, GF), storey=G, kind="slab")
    holes, fr, gl, lv, ent = [], [], [], [], []
    for p, q in glass:
        o = P.through(walls, p, q); holes.append((o, GF, GF + HEAD))
        f, g = P.window(p, q, GF, GF + HEAD, panes=2); fr.append(f); gl.append(g)
    for x in ((0.10, 8.62, 10.42), (L - 0.10, 8.62, 10.42)):   # inferred: above the kitchen window, on the same centre line
        p, q = np.array([x[0], x[1]]), np.array([x[0], x[2]])
        holes.append((P.through(walls, p, q), GF + SILL, GF + HEAD))
        f, g = P.window(p, q, GF + SILL, GF + HEAD, panes=2)
        w.add("back bedroom window", S.union([f, g]), storey=G, kind="frame", inferred="no window is drawn for this room; outer wall from the user's answer of 25 Oct 2026 (WenArt_RUN), place and size are mine")
    for o, leaf, p, q, uncut in doors:
        if uncut:                                              # the entrance door: drawn on wall lines that were never cut
            holes.append((o, GF, GF + HEAD)); u = (q - p) / np.linalg.norm(q - p); y = o.centroid.y
            ent.append(P.door((p[0], y), (q[0], y), GF, GF + HEAD))
        else:
            holes.append((o, GF, GF + DOOR)); lv.append(S.prism(Polygon(leaf), GF + 0.005, GF + DOOR - 0.03))
    w.add("walls and columns", P.openings(walls, GF, S2, holes), storey=G, kind="wall")
    w.add("window frames", S.union(fr), storey=G, kind="frame"); w.add("glass", S.union(gl), storey=G, kind="glass")
    w.add("inner doors", S.union(lv), storey=G, kind="door"); w.add("entrance doors", S.union(ent), storey=G, kind="door")
    rail = [S.guard([(a, 0.04), (b, 0.04)], GF, 1.0) for a, b in ((0.10, 3.217), (3.317, 7.486), (7.686, 11.855), (11.955, 15.072))]
    w.add("balcony guards", S.union(rail), storey=G, kind="guard")
    stair(s, GF, (AF - GF) / 18, G, w)

    # ---------------------------------------------------------------- attic
    s = sh["cat"]; walls, glass, doors = read(s)
    shell, under, over = roof()
    eaves = box(-OV, -OV, L + OV, D + OV)
    # the eaves edge is a closed box: 20 cm fascia under the roof slopes, filled up to the parapet beside the open terraces
    rim = (eaves - eaves.buffer(-0.20, join_style=2)) | ((eaves - full) - over)
    terr = unary_union(at(rooms(full, walls, [o[0] for o in doors]), (0.9, 5.0), (L - 0.9, 5.0)))   # the two L-shaped terraces
    core = max(S.polys(full.buffer(-0.20, join_style=2) - terr), key=lambda g: g.area)     # inside of the outer walls, without the terraces
    core = core.buffer(-0.25, join_style=2).buffer(0.25, join_style=2)                    # drops the columns that stand in the parapet
    room = (core.buffer(0.2, join_style=2) & full) - terr
    para = unary_union([q for q in S.polys(unary_union(walls) & (full - room))])
    inner = unary_union(walls) & room
    top = (rim | para).buffer(0.013, join_style=2).buffer(-0.013, join_style=2).simplify(0.003)      # one piece with the parapets of the terraces
    slab = S.prism(eaves - hole, S2, AF) + S.prism(top, AF, EAVES)
    # end boards: the eaves box is closed at both ends of the steep slopes
    ends = unary_union([box(x, y, x + 0.15, y + OV) for a, y in ((1.50, -OV), (3.017, D)) for x in (a, L - a - 0.15)])
    slab = slab + S.under_roof(ends, AF, under)
    w.add("floor slab with eaves and parapets", slab, storey=A, kind="slab")
    holes, fr, gl, lv = [], [], [], []
    for p, q in glass:
        o = P.through(walls, p, q); holes.append((o, AF, AF + 2.0))
        f, g = P.window(p, q, AF, AF + 2.0, panes=2); fr.append(f); gl.append(g)
    for o, leaf, p, q, uncut in doors:
        out = o.distance(terr) < 0.01; head = 2.0 if out else DOOR
        holes.append((o, AF, AF + head))
        if out:
            c = o.centroid; ax = np.asarray(p) - np.asarray(q); m = np.array([c.x, c.y])
            lv.append(P.door(m - ax / 2, m + ax / 2, AF, AF + head, depth=0.10))
        else:
            lv.append(S.prism(Polygon(leaf), AF + 0.005, AF + head - 0.03))
    m = P.openings(inner, AF, 12.0, holes)
    for pl in under:
        m = S.below(m, pl)
    lv = S.union(lv)                                           # the bathroom doors stand where the drawn roof is too low for them
    for pl in under:
        lv = S.below(lv, pl)
    w.add("walls and columns", m, storey=A, kind="wall")
    w.add("window frames", S.union(fr), storey=A, kind="frame"); w.add("glass", S.union(gl), storey=A, kind="glass")
    w.add("doors", lv, storey=A, kind="door")
    g = S.guard([(1.48, 0.10), (0.10, 0.10), (0.10, 11.90), (3.00, 11.90)], EAVES, 0.60)
    w.add("terrace guards", S.union([g, g.mirror((1, 0, 0)).translate((L, 0, 0))]), storey=A, kind="guard")
    g = S.guard([(4.76, 8.56), (4.76, 9.70)], AF, 0.95)
    w.add("stairwell guards", S.union([g, g.mirror((1, 0, 0)).translate((L, 0, 0))]), storey=A, kind="guard", inferred="open stairwell edge, no line")
    w.add("roof", shell - slab, storey=R, kind="roof")
    return w


def areas(d):
    """room areas in the model's plans against the areas written in the rooms"""
    out = []
    for k, s in sheets(d).items():
        walls, glass, doors = read(s)
        out += [(s.name, *r) for r in written_areas(s, rooms(box(0, 0, L, D), walls, [o[0] for o in doors]))]
    return out


if __name__ == "__main__":
    from projects.real04 import model
    for r in areas(model.load()[0]):
        print("  %-13s %-42s written %5.1f  model %5.1f" % r)
    w = build(model.load()[0]); w.report(); print([round(v, 3) for v in w.bounds()])
    for p in w.parts:
        print(f"  {p.storey:15s} {p.name:28s} {p.solid.volume():8.2f} m3")
