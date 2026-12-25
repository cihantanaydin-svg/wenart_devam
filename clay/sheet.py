"""A sheet (or one drawing on a sheet) in metres: select drawn entities, get their exact shapes."""
from __future__ import annotations
import re
import numpy as np
from shapely.geometry import Polygon, LineString, MultiLineString, Point, box as sbox
from shapely.ops import polygonize, unary_union
from .solid import Frame, polys


class Sheet:
    def __init__(self, d, frame, box=None, name=""):
        """frame: where metre (0,0) lies in the drawing and its x direction; box: the region in drawing units"""
        self.d, self.f, self.box, self.name = d, frame, box, name

    # ---- selecting
    def ents(self, layer=None, kind=None, color=None, block=None, box=None, where=None, mode="mid"):
        """drawn entities of the region; layer/kind/block may be a list or a regular expression; box in sheet metres"""
        es = self.d.inside(self.box, mode) if self.box else self.d.ents

        def ok(v, want):
            return want is None or (v in want if isinstance(want, (list, tuple, set)) else re.fullmatch(want, v) is not None)
        out = []
        for e in es:
            if not ok(e.layer, layer) or not ok(e.kind, kind) or (color is not None and e.color not in np.atleast_1d(color)):
                continue
            if block is not None and not any(ok(b, block) for b in (e.path or ("",))):
                continue
            if box is not None:
                p = self.pts(e); c = (p.min(0) + p.max(0)) / 2
                if not (box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3]):
                    continue
            if where and not where(e):
                continue
            out.append(e)
        return out

    def __getitem__(self, handle):
        return self.d.h(handle)

    # ---- shapes, in metres
    def pts(self, e):
        return self.f.into((self.d.h(e) if isinstance(e, str) else e).pts)

    def line(self, e):
        return LineString(self.pts(e))

    def curve(self, e, step=4.0):
        """like pts, but arcs and circles come out round: one point every `step` degrees instead of the coarse reading"""
        e = self.d.h(e) if isinstance(e, str) else e; q = self.pts(e)
        if e.kind not in ("arc", "circle") or len(q) < 4:
            return q
        a, b, c = q[0], q[len(q) // 3], q[2 * len(q) // 3]; M = 2 * np.array([b - a, c - a]); o = np.linalg.solve(M, [b @ b - a @ a, c @ c - a @ a])
        if e.kind == "circle":
            s = np.linspace(0, 2 * np.pi, int(360 / step) + 1); return o + np.linalg.norm(a - o) * np.c_[np.cos(s), np.sin(s)]
        t = np.unwrap(np.arctan2(*(q - o).T[::-1])); n = max(len(q), int(np.ceil(abs(t[-1] - t[0]) / np.radians(step))) + 1); s = np.linspace(t[0], t[-1], n)
        out = o + np.linalg.norm(a - o) * np.c_[np.cos(s), np.sin(s)]; out[0], out[-1] = q[0], q[-1]
        return out

    def poly(self, *es):
        """the closed shape(s) of closed polylines or hatches"""
        out = []
        for e in es:
            e = self.d.h(e) if isinstance(e, str) else e
            if e.kind == "hatch":
                g = None
                for l in e.data["loops"]:
                    q = Polygon(self.f.into(l)).buffer(0)
                    g = q if g is None else g.symmetric_difference(q)
                out.append(g)
            else:
                out.append(Polygon(self.pts(e)).buffer(0))
        return out[0] if len(out) == 1 else unary_union(out)

    def lines(self, es):
        return [LineString(self.pts(e)) for e in es if len(e.pts) > 1 and np.ptp(e.pts, 0).max() > 0]

    def faces(self, es, extra=(), tol=0.003, reach=0.0, min_area=1e-4, say=True, cap=0.0, thin=0.04):
        """every closed shape that the chosen lines make together. tol: near misses that count as touching;
        reach: open ends are lengthened by at most this much if that makes them meet another chosen line (printed);
        extra: closing lines in metres, for the ends you closed yourself;
        cap: walls up to this thick whose two lines end side by side (at a door frame) get their end closed;
        thin: from this thickness on (cabin boards: 0.015)"""
        ls = noded(self.lines(es) + [l if isinstance(l, LineString) else LineString(l) for l in extra], tol)
        if cap:
            ls = noded(ls + caps(ls, cap, tol, least=thin), tol)
        if reach:
            add = closings(ls, reach, tol)
            if say:
                for l in add:
                    print(f"  {self.name}: open end closed over {l.length*100:.1f} cm at ({l.coords[0][0]:.2f}, {l.coords[0][1]:.2f})")
            ls = noded(ls + add, tol)
        return [p for p in polygonize(unary_union(ls)) if p.area > min_area]

    def open_ends(self, es, extra=(), tol=0.003, reach=0.0):
        """points where a chosen line ends without touching another one: a shape does not close there"""
        ls = noded(self.lines(es) + [l if isinstance(l, LineString) else LineString(l) for l in extra], tol)
        if reach:
            ls = noded(ls + closings(ls, reach, tol), tol)
        return [p for p, _ in _loose(ls, tol)]


def noded(ls, tol=0.003):
    """pull line ends and corners that miss each other by less than tol together, so that shapes close"""
    from scipy.spatial import cKDTree
    from shapely.geometry import MultiPoint
    V = np.array([p for l in ls for p in l.coords])
    own = np.arange(len(V))
    for i, j in cKDTree(V).query_pairs(tol):
        a, b = min(own[i], own[j]), max(own[i], own[j])
        own[own == b] = a
    V = V[own]
    U = np.unique(V, axis=0); T = cKDTree(U)
    out, k = [], 0
    for l in ls:
        n = len(l.coords); c = V[k:k + n]; k += n
        q = [c[0]]
        for p, r in zip(c[:-1], c[1:]):                 # corners of other lines that lie on this one become its corners
            d = r - p; L = np.linalg.norm(d)
            if L < 1e-9:
                continue
            near = U[T.query_ball_point((p + r) / 2, L / 2 + tol)]
            t = (near - p) @ d / L; off = np.abs((near - p) @ np.array([-d[1], d[0]]) / L)
            m = (off < tol) & (t > tol) & (t < L - tol)
            q += list(near[m][np.argsort(t[m])]) + [r]
        if len(q) > 1:
            out.append(LineString(q))
    return out


def _loose(ls, tol):
    from shapely import STRtree
    T = STRtree(ls); out = []
    for i, l in enumerate(ls):
        c = np.asarray(l.coords)
        if np.allclose(c[0], c[-1], atol=1e-9):
            continue
        for p, q in ((c[0], c[1]), (c[-1], c[-2])):
            P = Point(p)
            if not any(j != i and ls[j].distance(P) < tol for j in T.query(P.buffer(tol * 2))):
                out.append((tuple(p), (p - q) / np.linalg.norm(p - q)))
    return out


def caps(ls, width, tol=0.003, skew=0.02, least=0.04):
    """the end lines of walls that stay open where a door frame or window stands: two parallel lines that stop side by side. least: thinnest wall (cabin boards: 0.015)"""
    E = _loose(ls, tol); out, used = [], set(); c = []
    for i, (p, u) in enumerate(E):
        for j in range(i + 1, len(E)):
            q, v = E[j]; d = np.subtract(q, p); L = np.linalg.norm(d)
            if least < L <= width and np.dot(u, v) > 0.99 and abs(np.dot(d, u)) < skew:
                c.append((L, i, j))
    for L, i, j in sorted(c):
        if i not in used and j not in used:
            used |= {i, j}; out.append(LineString([E[i][0], E[j][0]]))
    return out


def closings(ls, reach, tol=0.003):
    """short straight pieces that carry open ends on to the next line"""
    from shapely import STRtree
    T = STRtree(ls); out = []; ends = [(np.asarray(p), u) for p, u in _loose(ls, tol)]
    paired = set()
    for i, (p, _) in enumerate(ends):                      # two open ends that miss each other by a few cm belong together
        for j in range(i + 1, len(ends)):
            if i not in paired and j not in paired and np.linalg.norm(p - ends[j][0]) < min(reach, 0.05):
                paired |= {i, j}; out.append(LineString([p, ends[j][0]]))
    for i, (p, u) in enumerate(ends):
        if i in paired:
            continue
        ray = LineString([p + u * tol, p + u * reach]); best = None
        for j in T.query(ray):
            x = ray.intersection(ls[j])
            for g in getattr(x, "geoms", [x]):
                if not g.is_empty:
                    q = np.asarray(g.coords[0]); d = np.linalg.norm(q - p)
                    if best is None or d < best[0]:
                        best = (d, q)
        if best is not None:
            out.append(LineString([p, p + u * (best[0] + tol / 3)]))
    return out


def thin(faces, wmax, wmin=0.0):
    """faces whose mean width is that of a wall (area / half perimeter between wmin and wmax)"""
    return [f for f in faces if wmin <= 2 * f.area / f.length <= wmax]


def at(faces, *points):
    """the faces that hold the given points: how a model program names a shape it saw in a picture"""
    out = []
    for p in points:
        f = [q for q in faces if q.contains(Point(p))]
        if not f:
            raise ValueError(f"no closed shape at {p}")
        out.append(min(f, key=lambda q: q.area))
    return out


def gaps(walls, lo=0.55, hi=1.35, tmax=0.32):
    """door openings: pairs of wall ends that face each other. Returns [(opening outline, width, thickness)]"""
    ends = []
    for p in polys(unary_union(walls).simplify(1e-4)):
        for k, ring in enumerate([p.exterior] + list(p.interiors)):
            c = np.asarray(ring.coords)
            if ring.is_ccw == (k > 0):                              # the wall lies on the left: outer rings anticlockwise, holes clockwise
                c = c[::-1]
            for a, b in zip(c[:-1], c[1:]):
                L = np.linalg.norm(b - a)
                if 0.05 <= L <= tmax:
                    n = np.array([(b - a)[1], -(b - a)[0]]) / L          # pointing out of the wall
                    ends.append((a, b, n))
    out = []
    for i, (a, b, n) in enumerate(ends):
        for a2, b2, n2 in ends[i + 1:]:
            m, m2 = (a + b) / 2, (a2 + b2) / 2; w = np.dot(m2 - m, n)
            if np.dot(n, n2) < -0.99 and lo <= w <= hi and abs(np.dot(m2 - m, [-n[1], n[0]])) < 0.06:
                q = Polygon([a, b, a2, b2]).convex_hull
                if q.intersection(unary_union(walls)).area < 0.02 * q.area:
                    out.append((q, float(w), float(np.linalg.norm(b - a))))
    return out


def framed(sheet, layer, lo=0.55, hi=1.95, plaster=0.025, thick=(0.08, 0.36)):
    """door openings from the door blocks of a plan: the two outermost lines of a block that run across the wall are its jambs. Finds the doors that were set on a wall
    line that nobody cut (no gap there). Returns [(outline, width, handle)]; plaster: how far the jamb stands out of the bare wall on both faces"""
    import collections
    H = collections.defaultdict(list); out = []
    for e in sheet.ents(layer=layer): H[e.top or e.handle].append(e)
    for h, es in H.items():
        if not any(e.kind == "arc" and lo - .1 < e.data["r"] / sheet.f.s < hi for e in es): continue          # a leaf that swings
        J = {}
        for e in es:
            q = sheet.pts(e)
            for a, b in zip(q[:-1], q[1:]) if e.kind in ("line", "poly") else ():
                for ax in (0, 1):
                    if abs(a[ax] - b[ax]) < 1e-3 and thick[0] <= abs(a[1 - ax] - b[1 - ax]) <= thick[1]: J.setdefault((ax, *np.round(sorted((a[1 - ax], b[1 - ax])), 2)), []).append(a[ax])
        J = [(max(v) - min(v), k, min(v), max(v)) for k, v in J.items() if lo <= max(v) - min(v) <= hi]
        if J: w, (ax, c, d), a, b = max(J, key=lambda t: (t[1][2] - t[1][1] > .05, t[0])); c, d = (c + plaster, d - plaster) if d - c > 2.5 * plaster else (c, d); out.append((sbox(a, c, b, d) if ax == 0 else sbox(c, a, d, b), float(b - a), h))
    return out


def loose(walls, openings, reach=0.04, least=0.9):
    """door openings [outline] that do not end at a wall on both sides: a slit is left beside the frame, or the door stands beside its wall. -> [(outline, share of wall at both ends)]"""
    W = walls if hasattr(walls, "geom_type") else unary_union(polys(walls)); out = []
    for g in openings:
        x0, y0, x1, y1 = g.bounds; f = lambda a, b, c, d: round(float((W & sbox(a, b, c, d)).area / max((c - a) * (d - b), 1e-9)), 2)
        e = (f(x0, y0 - reach, x1, y0 - .005), f(x0, y1 + .005, x1, y1 + reach)) if y1 - y0 > x1 - x0 else (f(x0 - reach, y0, x0 - .005, y1), f(x1 + .005, y0, x1 + reach, y1))
        if min(e) < least: out.append((g, e))
    return out


def opening(walls, frame, point, most=3.0, plaster=0.025):
    """one door or window opening, named by a point in it: the free width between the walls on both sides, the thickness from the drawn frame lines
    (they run across the wall and stand out by the plaster on both faces). For openings that start at a cross wall, where `gaps` sees no wall end"""
    W = unary_union(walls); p = np.asarray(point, float); best = None
    for u in (np.array([1.0, 0]), np.array([0, 1.0])):
        n = np.array([-u[1], u[0]]); s = []
        for v in (u, -u):
            x = LineString([p, p + v * most]).intersection(W)
            if x.is_empty: break
            s.append(min(Point(p).distance(g) for g in getattr(x, "geoms", [x])))
        if len(s) < 2:
            continue
        w = sum(s); c = []
        for l in frame:
            q = np.asarray(l.coords if hasattr(l, "coords") else l, float)[[0, -1]] - p; a, b = q @ u, q @ n
            if abs(a[0] - a[1]) < .004 and .05 < abs(b[0] - b[1]) < .62 and (-.012 < s[0] - a[0] < .062 or -.012 < a[0] + s[1] < .062) and b.min() < 0 < b.max(): c.append((b.min(), b.max()))
        if c and (best is None or w < best[0]):
            c = max(c, key=lambda t: t[1] - t[0]); best = (w, Polygon([p + u * i + n * j for i, j in ((-s[1], c[0] + plaster), (s[0], c[0] + plaster), (s[0], c[1] - plaster), (-s[1], c[1] - plaster))]))
    if best is None:
        raise ValueError(f"no opening with a drawn frame at {tuple(point)}")
    return best[1]


def rooms(outline, walls, doors=()):
    """the spaces of a floor: its outline without the walls, with every door opening closed"""
    solid = unary_union([q.buffer(0.012, join_style=2) for q in polys(list(walls)) + polys(list(doors))])
    return [q.buffer(0.012, join_style=2) for q in polys(outline - solid) if q.area > 0.3]


def written_areas(sheet, spaces, pattern=r"([\d.,]+)\s*M2", text=None):
    """compare each room with the area written in it -> [(label, written, measured)]"""
    out = []
    for e in sheet.ents(kind="text"):
        for m in re.finditer(pattern, e.text or "", re.I):
            c = sheet.pts(e)[0]
            r = [q for q in spaces if q.distance(Point(c)) < 0.05]
            if r:
                out.append((re.sub(r"\s+", " ", e.text).strip()[:40], float(m.group(1).replace(",", ".")), round(min(r, key=lambda q: q.distance(Point(c))).area, 1)))
    return out


def swings(sheet, arcs, leaves, jambs, near=0.03):
    """door openings from the drawn swings: the hinge is the centre of the arc, the other end of the opening is the end of the arc where no leaf is drawn, the thickness of
    the wall comes from the jamb lines that cross the wall there. Also finds doors at a cross wall, which `gaps` misses.
    -> [(handle, outline or None if no jamb is drawn, width)]"""
    import collections
    strokes = lambda es: [np.array(s) for q in (sheet.pts(e) for e in es) for s in zip(q[:-1], q[1:])]; J, Lf = strokes([e for e in jambs if len(e.pts) <= 5]), strokes(leaves); out = []
    for e in arcs:
        c = sheet.f.into([e.data["c"]])[0]; p = sheet.curve(e); a, b = p[0], p[-1]; r = float(np.linalg.norm(a - c)); best = []
        leaf = [min([np.abs(l - x).max(1).min() + np.abs(l - c).max(1).min() for l in Lf] + [9.0]) for x in (a, b)]
        for q, open_ in ((b, leaf[0]), (a, leaf[1])):               # the leaf stands at the other end; a block that draws the closing line too says nothing: then the jambs decide
            u = (q - c) / r; n = np.array([-u[1], u[0]]); t = []
            for l in J:
                k, m = (l - c) @ u, (l - c) @ n
                if abs(k[0] - k[1]) < .004 and .07 < abs(m[0] - m[1]) < .62 and min(abs(k[0]), abs(k[0] - r)) < near and np.abs(m).min() < near: t.append((round(float(m.min()), 3), round(float(m.max()), 3)))
            best.append((abs(leaf[0] - leaf[1]) < .02 or open_ == min(leaf), len(t), q, n, t))
        _, _, q, n, t = max(best, key=lambda v: v[:2])
        if not t:
            out.append((e.handle, None, r)); continue
        far = -np.sign(((a if q is b else b) - c) @ n); N = collections.Counter(t); lo, hi = max(N, key=lambda k: (N[k], far * sum(k)))      # two pairs of jambs (a wall that was moved): the leaf hangs on the side it opens to
        out.append((e.handle, Polygon([c + n * lo, q + n * lo, q + n * hi, c + n * hi]), r))
    return out


def arcs(sheet, es, least=.25, most=1.6, tol=.004):
    """the swings among drawn entities: real arcs, and polylines of which a stretch runs along a quarter of a circle (many door blocks are one polyline: swing and leaf together).
    Every one comes out as an arc with centre and radius in `data`, so that `swings` and `framed` can use it"""
    import copy
    out = []; s = sheet.f.s
    for e in es:
        if e.kind == "arc": out.append(e); continue
        q = np.asarray(e.pts, float); i = 0
        while e.kind in ("poly", "spline", "ellipse") and i + 5 <= len(q):
            a, b, c = q[i], q[i + 2], q[i + 4]; M = 2 * np.array([b - a, c - a]); j = i
            if abs(np.linalg.det(M)) > 1e-9 * s * s:
                o = np.linalg.solve(M, [b @ b - a @ a, c @ c - a @ a]); r = float(np.linalg.norm(a - o)); on = np.abs(np.linalg.norm(q[i:] - o, axis=1) - r) < tol * s; j = i + (int(np.argmin(on)) if not on.all() else len(on)) - 1
                if j - i >= 4 and least < r / s < most:
                    u, v = q[i] - o, q[j] - o; turn = abs(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))
                    if .9 < turn < 2.2: f = copy.copy(e); f.kind, f.pts, f.closed, f.data = "arc", q[i:j + 1], False, dict(e.data, c=tuple(o), r=r); out.append(f)
            i = max(j, i + 1)
    return out
