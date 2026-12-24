"""real13: attic and roof. One barrel vault along y (circle of section A-A), cut by the terraces; walls that stand in it carry a coping 20 cm above it"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union, polygonize
from clay import parts as P, solid as S
from clay.sheet import noded
from projects.real13 import openings as O
from projects.real13.building import AT, SLAB, ST, SLAB, B1, FL, join

BAND, PLATE, RISE, LIP = 14.20, 0.15, 0.20, 0.05            # parapet (written), thickness of the vault (section B-B), wall tops above the vault, coping
st, rf = ST[AT], ST["roof"]


class Vault:
    """the circle of the drawn arc: axis along y"""
    def __init__(self, X):
        a = X.sh["aa"]; q = a.pts("9A5318"); A, B, C = q[0], q[len(q) // 2], q[-1]; M = 2 * np.array([B - A, C - A]); self.c = np.linalg.solve(M, [B @ B - A @ A, C @ C - A @ A]); self.r = float(np.linalg.norm(A - self.c))

    def z(self, x, d=0.0):
        return self.c[1] + np.sqrt((self.r + d) ** 2 - (np.asarray(x, float) - self.c[0]) ** 2)

    def under(self, d=0.0, z0=0.0, x0=-4.0, x1=18.5):
        """everything between z0 and the vault surface moved out by d"""
        x = np.linspace(x0, x1, 136); g = Polygon([(x0, z0), *zip(x, self.z(x, d)), (x1, z0)]); return S.upright(g, (1, 0), -1.5, 12)

    def wall(self, g, z0, d=RISE, flat=None):
        """an outline raised from z0 up to d above the vault, at least up to `flat`"""
        m = S.prism(g, z0, 20) ^ self.under(d); return m if flat is None else m + S.prism(g, z0, flat)


def outlines(X):
    """walls and terraces of the attic: corner points of the lines of attic and roof plan"""
    a = X.sh["attic"]; q = lambda h: a.pts(h); X.sw = box(q("9DFA7E")[0][0], -9.65, 4.10, -7.5); X.se = box(11.55, -9.65, 14.582, -7.5)
    X.band_out = Polygon([(-2.5, -3.2), (.3, -3.2), (.3, 0), (16.9, 0), (16.9, -9.85), (12.1, -9.85), (12.1, -9.2), (2.3, -9.2), (2.3, -9.85), (-2.5, -9.85)])
    X.band = {"west": box(-2.5, -9.85, -2.3, -3.2), "south west": box(-2.5, -9.85, 2.3, -9.65) | box(2.1, -9.85, 2.3, -9.2), "south east": box(12.1, -9.85, 16.9, -9.65) | box(12.1, -9.85, 12.3, -9.2), "east": box(16.7, -9.85, 16.9, 0), "north east": box(11.55, -.2, 16.9, 0)}
    X.high = {"north gable": box(.3, -.25, 11.55, 0), "south gable": box(2.1, -9.2, 12.3, -9.0) | box(4.1, -9.2, 11.55, -8.95), "wall over the north-west terrace": box(.3, -3.4, .5, 0) | box(-2.5, -3.4, .5, -3.2),
              "wall at the common terrace": box(11.35, -3.35, 11.55, 0) | box(11.55, -3.35, 16.9, -3.15), "walls of the south-west terrace": box(q("9DFA7F")[0][0], -7.5, 4.35, -7.3) | box(q("9DFA7F")[0][0], -9.65, q("9DFA7E")[0][0], -7.3) | box(4.10, -9.0, 4.35, -7.3) | box(-1.42, -9.65, .5, -9.45),                      # the last piece closes the vault behind the parapet
              "walls of the south-east terrace": box(11.30, -7.5, 14.782, -7.3) | box(14.582, -9.65, 14.782, -7.3) | box(11.30, -9.0, 11.55, -7.3) | box(14.7, -9.65, 15.82, -9.45)}


def build(w, X):
    sh = X.sh; V = X.V = Vault(X); outlines(X); X.i8 = box(5.65, -5.45, 7.10, -3.45); X.i7 = box(8.75, -4.40, 11.35, -3.45)
    sw = [m for m in X.stairwin["holes"]]
    w.add("attic slab", S.prism(X.band_out - unary_union([X.shaft, X.hall_hole, X.i8, X.i7, X.air_attic]), AT - SLAB, AT) - sw[-1], storey=st, kind="slab")
    X.bandall = unary_union(list(X.band.values())); keep = unary_union([q for m, q in X.high.items() if "gable" in m])
    w.add("parapet", S.prism(X.bandall, AT, BAND - LIP) + S.prism(X.bandall.buffer(LIP, join_style=2) - keep, BAND - LIP, BAND), storey=st, kind="wall"); par = S.prism(X.bandall, AT, BAND) + S.prism(X.bandall.buffer(LIP, join_style=2), BAND - LIP, BAND)
    # walls that rise through the vault, with their coping
    holes = attic_openings(w, X); flat = {"wall over the north-west terrace", "wall at the common terrace"}; hi = {}
    for n, g in X.high.items():
        cap = box(-2.55, -9.2, .55, 1) if n == "wall over the north-west terrace" else None
        m = V.wall(g, AT, RISE - LIP, BAND - LIP if n in flat else None); o = g.buffer(.03, join_style=2)                       # the coping stands out 3 cm, so that its lower line (facades) shows
        c = V.wall(o, AT, RISE) - V.under(RISE - LIP) if n not in flat else (S.prism(o, AT, BAND) + V.wall(o, AT, RISE)) - S.prism(o.buffer(.1), 0, BAND - LIP) - V.under(RISE - LIP)      # along the higher of the two: the level parapet or the vault
        hi[n] = S.cut(m + c, *holes) - (par if "gable" not in n else S.prism(X.bandall - keep, AT, BAND))
    done = None
    for n, m in hi.items():
        w.add(n, m if done is None else m - done, storey=rf, kind="wall"); done = m if done is None else done + m
    X.hi = done
    # rooms: walls up to the underside of the vault
    W = join(*X.W["attic"], *X.C["attic"]) & box(4.10, -9.2, 11.55, 0) - X.inner_piers; W = W - unary_union(list(X.high.values())); w.add("corner walls of the stair hall", S.prism(join(*X.W["third"], *X.C["third"]) & X.hall_hole & X.floor.buffer(-.25), AT - SLAB, AT), storey=st, kind="wall")
    f, t = P.casement(.50, AT + 1.60, AT + 2.10, [("o", 1)]); f, t = P.set_in((7.868, -5.35), (7.368, -5.35), f, t); w.add("bath window to the air shaft", f, storey=st, kind="frame"); w.add("glass of the bath window", t, storey=st, kind="glass"); holes = holes + [S.prism(box(7.368, -5.41, 7.868, -5.29), AT + 1.60, AT + 2.10)]; W = W | box(7.36, -5.40, 7.876, -5.30)
    w.add("guard at the lift shaft", S.guard([(5.85, -1.875), (7.45, -1.875)], AT, h=.90), storey=st, kind="guard", inferred="open edge of the shaft in the lift room; no sheet draws a front")
    D = [q for q in O.doors(sh["attic"], X.G["attic"]) if 4.3 < q[0].centroid.x < 11.6 and q[0].centroid.y > -7]
    if not any(abs(q[0].centroid.y + 3.4) < .1 and q[0].centroid.x < 5.6 for q in D): D.append((box(4.76, -3.45, 5.56, -3.35), .80, "K3"))
    if not any(abs(q[0].centroid.y + 5.5) < .1 and q[0].centroid.x < 5.6 for q in D): D.append((box(4.60, -5.55, 5.50, -5.45), .90, "K2"))
    D = [q for q in D if q[0].centroid.x < 11.3]; X.attic_doors = D; w.add("walls and columns", S.cut(P.openings(W, AT, 17, [(g, AT, AT + 2.10) for g, _, _ in D]) ^ V.under(-PLATE), *holes) - done, storey=st, kind="wall")
    w.add("doors", P.doors(D, AT) - done if False else P.doors(D, AT), storey=st, kind="door")
    vault(w, X, V, done); chimneys(w, X, V); south(w, X, V)


def attic_openings(w, X):
    """south windows, round bath window, doors to the terraces -> solids to cut"""
    from projects.real13.building import windows
    sh = X.sh; s = sh["attic"]; cut, fr, gl, bands = [], [], [], []
    for g, c in ((box(4.95, -9.2, 6.45, -8.95), 5.7), (box(7.95, -9.2, 9.45, -8.95), 8.7)):
        o, ring, blue = O.shape(sh["south"], c, 13.6, 15.2, 1.5); a, b = g.bounds[0], g.bounds[2]; fro = (o.bounds[0], o.bounds[2]); f, t = P.fields(o, blue); mv = lambda q: O.moved(q, fro, (a, b)); op = mv(o)
        O.note("south", o, fro, (a, b)); O.note("south", ring, (ring.bounds[0], ring.bounds[2]), (a - .20, b + .20)); cut.append(O.up("south", op, 8.9, 9.25)); fr.append(O.framed("south", f, 9.055, op, move=mv)); gl.append(O.up("south", mv(t), 9.045, 9.065)); bands.append(O.up("south", O.moved(ring, (ring.bounds[0], ring.bounds[2]), (a - .20, b + .20)) - op, 9.20, 9.40))
    o, ring, blue = O.shape(sh["north"], -4.75, 14.5, 15.6, .5); f, t = P.fields(o, blue); fro = (o.bounds[0], o.bounds[2]); mv = lambda q: O.moved(q, fro, (-5.0, -4.5)); op = mv(o)
    O.note("north", o, fro, (-5.0, -4.5)); O.note("north", ring, (ring.bounds[0], ring.bounds[2]), (-5.1, -4.4)); cut.append(O.up("north", op, -.3, .05)); fr.append(O.framed("north", f, -.125, op, move=mv)); gl.append(O.up("north", mv(t), -.135, -.115)); bands.append(O.up("north", O.moved(ring, (ring.bounds[0], ring.bounds[2]), (-5.1, -4.4)) - op, 0, .10))
    cut.append(X.stairwin["holes"][-1]); cut.append(S.prism(box(11.34, -3.05, 11.56, -2.15), AT, AT + 2.10))      # door to the common terrace
    for side, x0, x1 in (("west", 4.10, 4.35), ("east", 11.30, 11.55)):   # terrace doors 100/210, glazed
        cut.append(S.prism(box(x0 - .02, -8.60, x1 + .02, -7.60), AT, AT + 2.10)); u = sorted((8.6, 7.6)) if side == "west" else [-8.6, -7.6]; f, t = P.leaves(*u, AT, AT + 2.10, 1, sash=.05); m = -(x0 + .12) if side == "west" else x1 - .12
        fr.append(O.framed(side, f, m)); gl.append(O.up(side, t, m - .01, m + .01))
    f, t = P.leaves(-3.05, -2.15, AT, AT + 2.10, 1); fr.append(O.framed("east", f, 11.45)); gl.append(O.up("east", t, 11.44, 11.46))      # door to the common terrace, glazed frame of the east facade
    w.add("window frames", S.union(fr), storey=st, kind="frame"); w.add("glass", S.union(gl), storey=st, kind="glass"); w.add("window bands", S.union(bands), storey=st, kind="wall")
    return cut


def vault(w, X, V, walls):
    area = unary_union([box(.3, -9.2, 11.55, 0), box(-2.3, -9.65, .5, -3.4), box(11.55, -9.65, 16.7, -3.35)]) - X.sw - X.se; area = area - (box(2.1, -9.85, 4.1, -9.0) | box(11.55, -9.85, 12.3, -9.0))
    plate = (S.prism(area, AT, 20) ^ V.under(0)) - V.under(-PLATE); plate = plate - walls
    for side, x0, sg in (("west", -.5, 1), ("east", 14.9, -1)):
        body, void, parts = dormer(X, V, side, x0, sg); plate = plate - void - body; w.add(f"dormer {side}", body - V.under(-.02), storey=rf, kind="roof"); w.add(f"dormer window {side}", parts[0], storey=rf, kind="frame"); w.add(f"dormer glass {side}", parts[1], storey=rf, kind="glass")
    for q in X.flues: plate = plate - S.prism(q, 13, 20)
    w.add("vaulted roof", plate, storey=rf, kind="roof")
    # truss in the unused attic (section A-A), one frame at the section line
    s = X.sh["aa"]; ls = [s.line(e) for e in s.ents(layer="MERD.*", kind=["line", "poly"], box=(.2, 13.2, 5.7, 15.8)) if len(e.pts) == 2]; t = P.bars(ls, lo=.05, hi=.12, least=.3, run=.05) & box(.5, 13.3, 4.10, 16)
    w.add("roof truss", S.upright(t, (1, 0), 1.227 - .05, 1.227 + .05) ^ V.under(-PLATE), storey=st, kind="timber", inferred="section A-A draws one frame; how many there are is not written")


def dormer(X, V, side, x0, sg):
    """a gable dormer: front wall 20 cm thick standing 20 cm above its roof, ridge +15.34, five-sided window (facades)"""
    s = X.sh[side]; u0, u1 = (4.35, 6.35) if side == "west" else (-6.35, -4.35); um = (u0 + u1) / 2
    gr = [LineString(s.pts(e)) for e in s.ents(layer="MERD.*", kind=["line", "poly"], box=(u0 - .1, 14.3, u1 + .1, 15.6)) if len(e.pts) > 1]; f = unary_union([Polygon(q.exterior).buffer(1e-3, join_style=2) for q in polygonize(unary_union(noded(gr, .006))) if q.bounds[2] - q.bounds[0] < 2.1]).buffer(-1e-3, join_style=2); f = Polygon(f.exterior); zt = f.bounds[3]; ridge = 15.34; eave = ridge - (zt - side_top(f))
    prof = Polygon([(u0, 13.3), (u0, eave), (um, ridge), (u1, eave), (u1, 13.3)]); inn = Polygon([(u0 + .10, 13.0), (u0 + .10, eave - .06), (um, ridge - .11), (u1 - .10, eave - .06), (u1 - .10, 13.0)]); d = -x0 if side == "west" else x0
    front = f | box(u0, 13.3, u1, f.bounds[1] + .001); L = 3.2; o, _, blue = O.shape(s, um, 14.40, 15.5, 1.6, reach=.05); fr, gl = P.fields(o, blue)
    body = O.up(side, box(u0, f.bounds[1], u1, f.bounds[1] + .05), d - .10, d + .03) + O.up(side, front, d - .20, d) + O.up(side, prof, d - L, d - .19) - O.up(side, inn, d - L - 1, d - .20) - O.up(side, o, d - .3, d + .1)
    return body, O.up(side, inn, d - L, d - .20) + O.up(side, box(u0 + .1, 13.0, u1 - .1, 14.3), d - .21, d - .20), (O.framed(side, fr, d - .095, o), O.up(side, gl, d - .105, d - .085))


def side_top(f):
    c = np.asarray(f.exterior.coords); return max(z for u, z in c if min(abs(u - f.bounds[0]), abs(u - f.bounds[2])) < .02)


def chimneys(w, X, V):
    """stacks of the roof plan; the air shaft and the one on the terrace wall have their heights on the facades (+16.45, +14.70)"""
    r = X.sh["roof"]; top = 16.45; rows = [("chimney of flat 8", "99FF38", "99FF39", "99FF3A", top), ("chimney of flat 7", "99FF35", "99FF36", "99FF37", top), ("bath shaft", "9A2D13", "9A2D14", None, top), ("chimney at the common terrace", "9C7D39", "9C7D38", None, 14.70)]
    n = X.sh["north"]; q = np.vstack([n.pts(e) for e in n.ents(layer="tar", kind=["line", "poly"], box=(-8.1, 16.0, -7.0, 16.5))]); e_ = X.sh["east"]; p = np.vstack([e_.pts(e) for e in e_.ents(layer="MERD.*", kind=["line", "poly"], box=(-6.1, 16.1, -5.2, 16.5))])
    cap = box(-q[:, 0].max(), p[:, 0].min(), -q[:, 0].min(), p[:, 0].max()); rows.append(("air shaft", cap.buffer(-.055, join_style=2), cap, None, top))
    X.stack = cap.buffer(-.055, join_style=2)
    for name, s, c, i, z in rows:
        s, c = (r.poly(g) if isinstance(g, str) else g for g in (s, c)); inn = r.poly(i) if i else s.buffer(-.08, join_style=2); x0, y0, x1, y1 = s.bounds; op = unary_union([box(x0 - 1, y0 + .07, x1 + 1, y1 - .07), box(x0 + .07, y0 - 1, x1 - .07, y1 + 1)])
        low = z - .05 - .25; m = S.prism(s, AT, z - .05) - S.prism(op, low, z - .05) - S.prism(inn, low - .3, z); m = m if name == "chimney of flat 8" else m - V.under(-PLATE) if z > 15 else m - S.prism(box(-9, -20, 30, 9), 0, BAND - .001)
        w.add(name, (m - X.hi if z > 15 else m - X.hi) + S.prism(c, z - .05, z), storey=rf, kind="wall", inferred="" if name in ("air shaft", "chimney at the common terrace") else "place and size from the roof plan; no sheet gives its height, taken as high as the air shaft")


def south(w, X, V):
    """field over the big arch of the south facade: stands out 17 cm (section B-B), between the two tall frames"""
    s = X.sh["south"]; e = max((e for e in s.ents(layer="KOLON|1-UYGULAMA|DUVAR", kind=["arc", "poly"], box=(3.5, 14.5, 11, 15.95)) if np.ptp(s.pts(e)[:, 0]) > 5), key=lambda e: np.ptp(s.pts(e)[:, 1])); c = s.curve(e, 2.0); x = np.linspace(c[-1][0], c[0][0], 60)
    g = Polygon([*c, *[(a, V.z(a, RISE - LIP)) for a in x]]).buffer(0)
    x0, x1 = min(q.bounds[0] for _, r in X.tallring for q in [box(r[1][0], 0, r[1][1], 1)]), max(r[1][1] for _, r in X.tallring); lo = max(c[0][1], c[-1][1]); x = np.linspace(x0, x1, 90); full = Polygon([(x0, lo), *[(a, V.z(a, RISE - LIP)) for a in x], (x1, lo)]).buffer(0)
    legs = unary_union([Polygon(O.moved(q, *r).exterior).buffer(1e-3) for q, r in X.tallring]); over = full - Polygon([(c[0][0], lo - 1), *c, (c[-1][0], lo - 1)]).buffer(0) - legs - unary_union([box(b[0], lo - 1, b[2], b[3] - .8) for b in [q.bounds for q in S.polys(legs)]]); over = unary_union([q for q in S.polys(over) if q.area > .02])       # it runs on over the round heads of the tall frames
    w.add("field over the south arch", O.up("south", over, 9.20, 9.37), storey=rf, kind="wall", inferred="the arch is drawn on the south facade, the 17 cm in section B-B only")
