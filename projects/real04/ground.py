"""real04: the ground made of areas and edges. Areas are the drawn surfaces, levels the drawn marks; where two areas meet at
different levels stands a retaining wall, a stair or the sloping drive. Everything is on the site grid: s runs along the north
plot line from the north-west corner, t from that line into the plot (metres)."""
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, nearest_points
from shapely import transform
from clay import solid as S, parts as P
from clay.solid import Plane, Frame
import projects.real04.model as M

PITCH = 0.15                                                   # 20 drawn risers for 3.00 m
UP, RAIL = 0.10, 0.90                                          # upstand of a retaining wall over the higher ground, railing on it


def build(w, site, footprints):
    a = M.site_areas(site); ring, on_edge, land = M.edge_levels(site)
    LOW, MID, TOP, BASE = M.LOW, M.MID, M.TOP, M.BASE
    plot = a["plot"]; c = site.pts("2F894")
    g = Frame.on(c[2], c[1])                                   # s along the north plot line, t = -y
    st = lambda p: (g.into(p) * [1, -1]) if np.ndim(p) > 1 else (g.into(p) * [1, -1])[0]
    xy = lambda *p: g.out(np.asarray(p, float).reshape(-1, 2) * [1, -1])
    strip = lambda s0, t0, s1, t1: Polygon(xy((s0, t0), (s1, t0), (s1, t1), (s0, t1)))
    drive = M.drive_level(a, on_edge)
    foot = unary_union(footprints)
    F1, F2 = 14.909, 33.482                                    # entrance fronts of both blocks on the grid (villa outlines)

    # ---------------------------------------------------------------- drawn surfaces
    pools = {"pool NW": ("2F8CD", LOW), "pool SW": ("2F8D0", LOW), "pool NE": ("2F88D", MID), "pool SE": ("2FA20", MID)}
    decks = {"sun deck NW": ("2F888", LOW), "sun deck SW": ("2F885", LOW), "sun deck NE": ("2F88F", MID), "sun deck SE": ("2FA22", MID)}
    pool = unary_union([site.poly(h) for h, _ in pools.values()])
    walls = {k: site.poly(h) for k, h in (("low south and east", "2F8A9"), ("mid south and east", "2F8AB"), ("mid north and east", "2F897"),
                                          ("low north", "2FB44"), ("low east", "2F899"))}
    gap = strip(F1 - 0.202, 5.003, F1, 6.02)                   # the last metre up to the building, not drawn: 3 m of earth stands there
    wall_area = unary_union(list(walls.values()) + [gap])
    stairs = []
    for name, h0, h1, z0 in (("garden stair 40-43", 0x2F8C0, None, LOW), ("garden stair 43-46", 0x2F934, None, MID)):
        ls = [e for e in site.ents(layer="_P3_S_Duvar_Ç", kind=["poly", "line"]) if _riser(st(site.pts(e)))]
        s = sorted({round(float(st(site.pts(e))[:, 0].mean()), 2) for e in ls})
        s = [v for v in s if (v < F1 + 0.01 if z0 == LOW else v > 26)]
        s = [v for i, v in enumerate(s) if i == 0 or v - s[i - 1] > 0.1]
        assert len(s) == 20, (name, s)
        stairs.append((name, s, z0))

    # the plot line where a platform stands above the land outside
    why = "the platform stands up to 3 m above the land outside; the site plan draws no wall there"
    e1, e2 = c[1], c[0]                                        # east side: north-east corner, south-east corner
    ue = (e2 - e1) / np.linalg.norm(e2 - e1); wdir = c[3] - c[2]; lw = np.linalg.norm(wdir)
    west = [tuple(c[2] + wdir / lw * q) for q in (0.0, 24.95)]
    edges = [("west 40", LOW, LineString(west), None), ("north 40", LOW, LineString(xy((0.0, 0.0), (stairs[0][1][0], 0.0))), None),
             ("north 43", MID, LineString(xy((stairs[0][1][-1], 0.0), (stairs[1][1][0], 0.0))), None),
             ("north 46", TOP, LineString(xy((stairs[1][1][-1], 0.0), (np.linalg.norm(c[1] - c[2]), 0.0))), None),
             ("east 46", TOP, LineString([tuple(e1), tuple(e1 + ue * 25.0)]), None)]
    strips = {n: l.buffer(0.20, cap_style=2, join_style=2) & plot for n, _, l, _ in edges}
    stair_area = unary_union([strip(s[0], -0.2, s[-1], 1.0) for _, s, _ in stairs])
    lap = lambda p, q: tuple(np.asarray(p) + (p - q) / np.linalg.norm(p - q) * 0.03)      # the kerb runs 3 cm into the wall it continues
    kerbs = {n: (LineString([lap(p, q), tuple(q)]).buffer(0.20, cap_style=2) & plot)
             for n, p, q in (("west", c[2] + wdir / lw * 24.95, c[3]), ("east", e1 + ue * 25.0, e2))}
    solidwalls = unary_union([wall_area, stair_area] + list(strips.values()) + list(kerbs.values())) - foot   # everything that goes down to the base by itself

    # ---------------------------------------------------------------- earth: one level per platform, lawn 3 cm below the paving
    for n, area, lv in (("earth and lawn 40.00", a["low"], LOW), ("earth and lawn 43.00", a["mid"], MID), ("earth 46.00", a["top"], TOP)):
        m = S.union([S.prism(area - foot - pool - solidwalls, BASE, lv - 0.03), S.prism(area & foot, BASE, lv - 0.15), S.prism((area & pool) - foot, BASE, lv - 1.40)])
        w.add(n, m, storey="earth", kind="ground")
    w.add("drive and parking along the road 40-46", S.ribbon(a["drive"] - unary_union(list(kerbs.values()) + list(strips.values())), drive, BASE, drive.direction, drive.breaks), storey="paving", kind="ground")

    # ---------------------------------------------------------------- paving, each drawn surface on its own
    keep = plot - foot - pool - solidwalls

    def pave(name, area, lv, th=0.10):
        w.add(name, S.prism((area & keep) - a["drive"], lv - th, lv), storey="paving", kind="paving")
    for n, (h, lv) in decks.items():
        pave(n, site.poly(h), lv)
    pave("path NW", (site.poly("2F8CE") & a["low"]) - site.poly("2FA31"), LOW)      # the fill runs a little under the garden outline
    pave("path NE", site.poly("2FA24") & a["mid"], MID)
    pave("court 43.00", unary_union([site.poly("2F88A"), strip(F1, 18.2, 16.0, 20.3)]).buffer(0.01, join_style=2) & a["mid"], MID)
    pave("drive 46.00", a["top"], TOP)
    slats = [site.poly(e) for e in site.ents(layer="_P2_D_4_Ç", kind="poly") if e.closed]
    slats = [q for q in slats if 0.15 < q.area < 0.25]
    # both rows of slabs run to the drive, which lies about half a metre higher there: the last slabs rise as steps
    MOUTH = {LOW: (1.88, 2.90, 24.95), MID: (20.45, 21.48, 25.20)}       # s from, s to, t of the edge of the drive
    for n, lv, m in (("stepping slabs 40.00", LOW, a["low"]), ("stepping slabs 43.00", MID, a["mid"])):
        own = [q for q in slats if m.buffer(0.2).contains(q.centroid)]; s0, s1, t1 = MOUTH[lv]
        dz = drive(*xy(((s0 + s1) / 2, t1))[0]) - lv; k = int(np.ceil(dz / 0.17))
        ts = sorted({round(float(st(np.array(q.exterior.coords))[:, 1].min()), 2) for q in own}, reverse=True)[:k - 1]
        rise = lambda q: next((lv + dz * (k - 1 - i) / k for i, t in enumerate(ts) if abs(st(np.array(q.exterior.coords))[:, 1].min() - t) < 0.02), lv)
        w.add(n, S.union([S.prism(q & keep, lv - 0.10, rise(q)) for q in own]), storey="paving", kind="paving")
        bed = [S.prism((strip(s0, t, s1, u) & keep) - a["drive"], BASE, lv + dz * (k - 1 - i) / k - 0.03) for i, (t, u) in enumerate(zip(ts, [t1] + ts[:-1]))]
        w.add(f"steps to the drive {lv:.0f}", S.union(bed), storey="paving", kind="ground", inferred=f"the path ends {dz:.2f} m below the drive: {k} risers in the last slabs")
    laid = S.union([p.solid for p in w.parts if p.storey == "paving" and not p.name.startswith("drive and")])
    for p in w.parts:                                          # the paving lies in the earth, it does not share its space
        if p.storey == "earth":
            p.solid = p.solid - laid
    for n, (h, lv) in pools.items():
        w.add(n + " water", S.prism(site.poly(h), lv - 1.40, lv - 0.12), storey="pools", kind="water")

    # parking bays: painted lines, 10 cm wide
    def level(x, y):
        return TOP if a["top"].buffer(1e-6).contains(Point(x, y)) else drive(x, y)
    bays = [LineString(site.pts(h)) for h in ("2F89D", "2F89E", "2F89F", "2F8A0", "2F8A1", "2FB42", "2F8A2", "2F8A4")]
    seg = unary_union([LineString([p, q]) for l in bays for p, q in zip(l.coords[:-1], l.coords[1:]) if Point(p).distance(Point(q)) > .3])
    inside = plot.buffer(-0.05, join_style=2)
    seg = seg & (inside - unary_union([strip(s[-1] - 0.1, 0, s[-1] + 0.2, 1.1) for _, s, _ in stairs]))      # no paint across the head of a stair
    marks = [P.drape(q, 0.10, level, h=0.025, base=0.03, step=0.25) for q in getattr(seg, "geoms", [seg]) if q.length > 0.2]
    w.add("parking bay lines", S.union(marks), storey="paving", kind="paving")

    # ---------------------------------------------------------------- outdoor stairs: 10 risers, landing, 10 risers
    pitch = {}
    for name, s, z0 in stairs:
        tr = [strip(s[k], 0.0, s[k + 1], 1.0) & plot for k in range(19)]
        lo = [S.prism(q - wall_area, BASE, z0 + (k + 1) * PITCH) for k, q in enumerate(tr)]
        w.add(name, S.union(lo), storey="outdoor stairs", kind="stair")
        pitch[z0] = (lambda s, z0: lambda v: z0 + float(np.interp(v, [s[0] - 0.02, s[0], s[9], s[10], s[19]], [0, PITCH, 10 * PITCH, 11 * PITCH, 20 * PITCH])))(s, z0)
        pitch[z0].range = (s[0], s[-1])

    # ---------------------------------------------------------------- retaining walls: 20 cm as drawn, a little higher than the higher side
    def top_low(x, y):
        s, t = st((x, y)); return max(LOW, pitch[LOW](s)) if t < 1.25 else MID

    def top_mid(x, y):
        s, t = st((x, y)); return max(MID, pitch[MID](s)) if t < 1.25 else TOP

    def top_drive(platform):
        def f(x, y):
            s, t = st((x, y))
            return max(drive(x, y), platform) if t > 24.85 else (MID if platform == LOW else TOP)
        return f
    tops = {"low north": top_low, "low east": lambda x, y: MID, "mid north and east": top_mid,
            "low south and east": top_drive(LOW), "mid south and east": top_drive(MID)}
    for k, q in walls.items():
        pieces = S.polys(q - foot)
        cutters = [strip(-3, -3, 60, 1.25), strip(-3, 1.25, 60, 24.85), *[strip(u, 24.85, v, 40) for u, v in ((-3, MOUTH[LOW][0]), MOUTH[LOW][:2], (MOUTH[LOW][1], 60))]]
        # where the path crosses the wall of the drive the wall is flush with the drive, no railing
        flush = lambda r: k == "low south and east" and MOUTH[LOW][0] < st(np.array(r.centroid.coords))[0, 0] < MOUTH[LOW][1] and st(np.array(r.centroid.coords))[0, 1] > 24.8
        m = [P.wall_along(r, None, BASE, drive if flush(r) else lambda x, y, f=tops[k]: f(x, y) + UP, step=0.3 if t != 1 else None)
             for p in pieces for t, cc in enumerate(cutters) for r in S.polys(p & cc) if r.area > 1e-3]
        w.add(f"retaining wall {k}", S.union(m), storey="retaining walls", kind="wall")
    w.add("retaining wall low east, last metre", S.prism(gap - foot, BASE, MID + UP), storey="retaining walls", kind="wall",
          inferred="the drawn wall stops 1 m before the building; 3 m of earth stands behind this metre")
    up = lambda f: (lambda x, y: f(x, y) + UP)
    rails = [("low, stair and court", [xy((8.05, 1.10), (14.80, 1.10)), xy((14.81, 1.15), (14.81, 5.98))], [top_low, lambda x, y: MID]),
             ("low, drive and court", [xy((2.95, 24.99), (14.83, 25.05)), xy((14.83, 25.0), (14.81, 21.2))], [top_drive(LOW), lambda x, y: MID]),
             ("mid, stair and bays", [xy((26.62, 1.10), (33.38, 1.10)), xy((33.38, 1.15), (33.38, 5.98))], [top_mid, lambda x, y: TOP]),
             ("mid, drive", [xy((21.55, 25.07), (33.36, 25.07)), xy((33.38, 25.0), (33.38, 21.2))], [top_drive(MID), lambda x, y: TOP])]
    for n, paths, fs in rails:
        w.add(f"railing {n}", S.union([S.guard(p, up(f), RAIL, every=1.5) for p, f in zip(paths, fs)]), storey="retaining walls", kind="guard",
              inferred="open drop of 1 to 3 m, no line")

    # ---------------------------------------------------------------- plot line: the platforms stand above the land outside
    m = [S.prism(strips[n] - stair_area - wall_area, BASE, lv + UP) for n, lv, _, _ in edges]
    m += [P.wall_along(k - wall_area, None, BASE, lambda x, y: drive(x, y) + UP, step=0.5) for k in kerbs.values()]    # the drive ends up to 0.6 m above the land: a kerb runs out to the corner
    w.add("boundary walls and kerbs", S.union(m), storey="retaining walls", kind="wall", inferred=why)
    for n, lv, l, _ in edges:
        o = l.parallel_offset(0.05, "right" if n.startswith("north") or n.startswith("east") else "left")
        o = o if plot.contains(o.interpolate(0.5, True)) else l.parallel_offset(0.05, "left" if n.startswith("north") or n.startswith("east") else "right")
        q = o.intersection(plot.buffer(-0.045))
        w.add(f"boundary railing {n}", S.guard(list(q.coords), lv + UP, RAIL, every=1.5), storey="retaining walls", kind="guard", inferred=why)
    for (name, s, z0) in stairs:                               # the outer edge of both stairs is the plot line
        w.add(f"railing {name}", S.guard(xy(*[(v, 0.04) for v in (s[0], s[9], s[10], s[19])]), lambda x, y, z0=z0: pitch[z0](st((x, y))[0]), 1.0, every=1.5),
              storey="outdoor stairs", kind="guard", inferred=why)

    # ---------------------------------------------------------------- garden things
    for h, lv in (("2F89B", LOW), ("2F89C", MID)):
        q = LineString(site.pts(h)).buffer(0.05, cap_style=2) & plot.buffer(-0.20, join_style=2)
        w.add("garden divider " + ("lower" if lv == LOW else "upper"), S.prism(q - foot, lv - 0.2, lv + 0.85), storey="garden", kind="wall",
              inferred="one line between the two gardens of a block; thickness and height are mine")
    hedge = []; clear = plot.buffer(-0.11, join_style=2) - stair_area.buffer(0.08); at = np.zeros((0, 2))
    for e in site.ents(layer="BS_09.*", kind="circle"):
        p = site.pts(e); m = (p.min(0) + p.max(0)) / 2; r = (p.max(0) - p.min(0)).max() / 2
        lv = LOW if a["low"].contains(Point(m)) else MID
        if len(at) and np.hypot(*(at - m).T).min() < r * 0.95:       # the same bush drawn twice (the rows of two gardens meet here)
            continue
        at = np.vstack([at, m])
        # where the circle touches the plot line or a stair, the bush is a little flatter on that side and stands clear of the railing
        near = clear.boundary.distance(Point(m)) if clear.contains(Point(m)) else 0.0; e, turn = max(0.0, (r - near) / 2), 0.0
        if e > 0:
            v = m - np.array(nearest_points(clear.boundary, Point(m))[0].coords[0]); v = v / np.linalg.norm(v); m = m + v * e; turn = np.degrees(np.arctan2(v[1], v[0]))
        hedge.append(S.M.sphere(r, 32).scale(((r - e) / r, 1, 0.45 / r)).rotate((0, 0, turn)).translate((*m, lv + 0.40)))
    w.add("hedges", S.union(hedge) - S.union([p.solid for p in w.parts if p.name.startswith("garden divider")]), storey="planting", kind="plant", inferred="height 0.85 m")
    pergola(w, site, MID)
    q = site.ents(block="2FA2D|.*", kind="circle", box=(16.0, 29.5, 18.0, 31.5))
    f = [e for e in q if 0.35 < (site.pts(e).max(0) - site.pts(e).min(0)).max() / 2 < 0.5]
    if f:
        p = site.pts(f[0]); m = (p.min(0) + p.max(0)) / 2; r = (p.max(0) - p.min(0)).max() / 2
        w.add("fire pit", S.cut(S.cylinder(m, r, MID - .02, MID + 0.40, 40), S.cylinder(m, r - 0.08, MID + 0.25, MID + 1, 40)), storey="garden", kind="garden", inferred="height 0.40 m")

    # ---------------------------------------------------------------- land outside
    out = Polygon(ring.buffer(14, join_style=2).union(plot).convex_hull.exterior) - plot
    w.add("land around the plot", S.tin(out, land, BASE, step=2.5), storey="land", kind="ground")
    return dict(st=st, xy=xy, areas=a, drive=drive, on_edge=on_edge, land=land)


def _riser(q):
    return len(q) == 2 and abs(q[0, 0] - q[1, 0]) < 0.02 and -0.05 < min(q[:, 1]) < 0.05 and 0.8 < abs(q[0, 1] - q[1, 1]) < 1.05


def pergola(w, site, lv, h=2.40):
    """the pergola over the fire pit: every drawn timber raised to its layer: frame on posts, two side beams, rafters on top"""
    f = Frame((15.0, 28.0), np.radians(-78.8457 + 90)); T = lambda g: f.geom(g)
    x0, x1, y0, y1 = 1.148, 4.043, 0.300, 3.195
    posts = [S.prism(T(box(x - .06, y - .06, x + .06, y + .06)), lv - 0.05, lv + h) for x in (x0 + .06, x1 - .06) for y in (y0 + .06, y1 - .06)]
    frame = S.prism(T(box(x0, y0, x1, y1) - box(x0 + .068, y0 + .068, x1 - .068, y1 - .068)), lv + h, lv + h + 0.14)
    side = [S.prism(T(box(x, -0.152, x + .045, 3.648)), lv + h + 0.14, lv + h + 0.26) for x in (1.171, 3.976)]
    tails = [S.prism(T(box(x, y, x + .045, y + .475)), lv + h + 0.02, lv + h + 0.14) for x in (1.646, 2.098, 2.573, 3.048, 3.500) for y in (-0.152, 3.173)]
    raft = [S.prism(T(box(0.696, y, 4.495, y + .045)), lv + h + 0.26, lv + h + 0.38) for y in (.323, .798, 1.25, 1.725, 2.2, 2.653, 3.128)]
    w.add("pergola", S.union(posts + [frame] + side + tails + raft), storey="garden", kind="garden", inferred="height 2.40 m under the frame")
