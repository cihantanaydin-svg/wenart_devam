"""Solids for the clay: exact boolean solids (manifold3d) from exact outlines (shapely). Metres, z up."""
from __future__ import annotations
import math
import numpy as np
import manifold3d as m3
from shapely.geometry import Polygon, MultiPolygon, LineString, Point, box as sbox
from shapely.geometry.polygon import orient
from shapely.ops import unary_union, triangulate
from shapely import affinity, constrained_delaunay_triangles

M, CS = m3.Manifold, m3.CrossSection
EMPTY = M()


def clean(g, thin=.012):
    """outline without the strips thinner than `thin` that stay where two outlines miss each other by a hair; raised they are false walls (check.fins)"""
    r = thin / 2; return g.buffer(-r, join_style=2).buffer(r, join_style=2)


def polys(g):
    """every polygon in a shapely geometry (or a list of them)"""
    if g is None:
        return []
    if isinstance(g, (list, tuple)):
        return [p for q in g for p in polys(q)]
    if g.geom_type == "Polygon":
        return [] if g.is_empty or g.area < 1e-7 else [g]
    return [p for q in getattr(g, "geoms", []) for p in polys(q)]


def prism(g, z0, z1):
    """an outline raised from z0 to z1"""
    out = []
    for p in polys(g):
        p = orient(p.buffer(0) if not p.is_valid else p)
        for q in polys(p):
            loops = [np.asarray(q.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in q.interiors]
            out.append(M.extrude(CS(loops), z1 - z0).translate((0, 0, z0)))
    return union(out)


def union(ms):
    ms = [m for m in ms if m is not None and not m.is_empty()]
    return EMPTY if not ms else ms[0] if len(ms) == 1 else M.batch_boolean(ms, m3.OpType.Add)


def cut(a, *bs):
    b = union(bs)
    return a if b.is_empty() else a - b


def surface_prism(tris, z_base):
    """tris: list of 3x3 arrays (a height field over a plan area, no overlaps) -> the solid from z_base up to it"""
    key, V, F = {}, [], []

    def v(p, top):
        k = (round(p[0], 5), round(p[1], 5), top)
        if k not in key:
            key[k] = len(V)
            V.append((p[0], p[1], p[2] if top else z_base))
        return key[k]
    edges = {}
    for t in tris:
        t = np.asarray(t, float)
        a = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0])
        if abs(a) < 1e-9:
            continue
        if a < 0:
            t = t[::-1]
        i = [v(p, True) for p in t]; j = [v(p, False) for p in t]
        if len(set(i)) < 3:
            continue
        F.append(i); F.append(j[::-1])
        for q in range(3):
            e = (i[q], i[(q + 1) % 3], j[q], j[(q + 1) % 3])
            if (e[1], e[0]) in edges:
                del edges[(e[1], e[0])]
            else:
                edges[(e[0], e[1])] = e
    for a, b, c, d in edges.values():
        F.append([a, c, d]); F.append([a, d, b])
    if not F:                                                  # only hairline triangles
        return M()
    me = m3.Mesh64(vert_properties=np.asarray(V, np.float64), tri_verts=np.asarray(F, np.uint64))
    m = M(me)
    if m.is_empty() and len(F):
        raise ValueError(f"surface_prism: not a closed solid ({m.status()})")
    return m


def tin(area, zf, z_base, step=None):
    """the solid under a height function zf(x, y) over an area; the area is triangulated, optionally on a grid"""
    ts = []
    for p in polys(area):
        cells = [p]
        if step:
            x0, y0, x1, y1 = p.bounds
            nx, ny = max(1, math.ceil((x1 - x0) / step)), max(1, math.ceil((y1 - y0) / step))
            cells = [c for i in range(nx) for j in range(ny)
                     for c in polys(p.intersection(sbox(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny, x0 + (x1 - x0) * (i + 1) / nx, y0 + (y1 - y0) * (j + 1) / ny)))]
        for c in cells:
            for t in constrained_delaunay_triangles(c).geoms:
                q = np.asarray(t.exterior.coords)[:3]
                ts.append([(x, y, zf(x, y)) for x, y in q])
    return union([surface_prism([t], z_base) for t in ts]) if step else surface_prism(ts, z_base)


def ribbon(area, zf, z_base, direction, breaks, step=1.0, lane=1.3):
    """like tin, for a long sloping strip (drive, ramp): cut across its direction, also at every change of slope, so that the
    creases run across the strip; and into lanes, so that a twisted surface has no long diagonal fold. direction: (point, unit vector); breaks: distances along it where the slope changes"""
    o, u = np.asarray(direction[0], float), np.asarray(direction[1], float); n = np.array([-u[1], u[0]])
    P = np.vstack([np.asarray(p.exterior.coords) for p in polys(area)]); s = (P - o) @ u
    ks = sorted({round(float(v), 4) for v in [*np.arange(s.min(), s.max(), step), *breaks, s.min() - 1, s.max() + 1]})
    ks = [k for i, k in enumerate(ks) if i == 0 or k - ks[i - 1] > 0.05 or k in {round(float(b), 4) for b in breaks}]
    t = (P - o) @ n; m = max(1, round((t.max() - t.min()) / lane)); ts = np.linspace(t.min(), t.max(), m + 1); ts[0] -= 1; ts[-1] += 1
    out = []
    for a, b in zip(ks[:-1], ks[1:]):
        for c, d in zip(ts[:-1], ts[1:]):
            cell = Polygon([o + u * a + n * c, o + u * b + n * c, o + u * b + n * d, o + u * a + n * d])
            for q in polys(area.intersection(cell)):
                out.append(tin(q, zf, z_base))
    return union(out)


def between(area, zedge, step=0.5):
    """a smooth height function over an area from the levels of its edges only: zedge(x, y) gives the level of an edge point.
    Mean value interpolation: no folds, exact on every edge"""
    A, B, Z = [], [], []
    for p in polys(area):
        p = orient(p)
        for r in [p.exterior, *p.interiors]:
            c = np.asarray(r.segmentize(step).coords); A.append(c[:-1]); B.append(c[1:]); z = np.array([zedge(*q) for q in c]); Z.append(np.c_[z[:-1], z[1:]])
    A, B, Z = np.vstack(A), np.vstack(B), np.vstack(Z); edge = area.boundary

    def f(x, y):
        q = np.array([x, y])
        if edge.distance(Point(q)) < 1e-4:
            return float(zedge(x, y))
        a, b = A - q, B - q; ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        t = np.tan(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)) / 2)
        return float((t / ra * Z[:, 0] + t / rb * Z[:, 1]).sum() / (t / ra + t / rb).sum())
    return f


class Plane:
    """z = a + b x + c y"""
    def __init__(self, a, b=0.0, c=0.0):
        self.a, self.b, self.c = float(a), float(b), float(c)

    def __call__(self, x, y):
        return self.a + self.b * x + self.c * y

    @staticmethod
    def through(p, q, r):
        A = np.array([[1, *map(float, v[:2])] for v in (p, q, r)])
        return Plane(*np.linalg.solve(A, [v[2] for v in (p, q, r)]))

    @staticmethod
    def from_edge(p, q, z, slope, side):
        """rises from the edge p-q (at level z) with `slope` (rise/run) towards the point `side`"""
        p, q = np.asarray(p[:2], float), np.asarray(q[:2], float)
        n = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p)
        if np.dot(np.asarray(side[:2], float) - p, n) < 0:
            n = -n
        return Plane(z - slope * np.dot(n, p), slope * n[0], slope * n[1])

    def shift(self, dz):
        return Plane(self.a + dz, self.b, self.c)


def below(m, plane):
    """the part of a solid under a plane"""
    n = np.array([-plane.b, -plane.c, 1.0]); L = np.linalg.norm(n)
    return m.trim_by_plane(tuple(-n / L), -plane.a / L)


def above(m, plane):
    n = np.array([-plane.b, -plane.c, 1.0]); L = np.linalg.norm(n)
    return m.trim_by_plane(tuple(n / L), plane.a / L)


def under_roof(g, z0, planes, zmax=1000.0):
    """an outline raised from z0 to the lowest of the planes (walls under a roof, the body of a hipped roof)"""
    m = prism(g, z0, zmax)
    for p in planes:
        m = below(m, p)
    return m


def roof_shell(faces, thick, vertical=True):
    """a roof from its faces [(outline, Plane)]: each face is a slab, `thick` measured vertically"""
    return union([above(under_roof(g, -100.0, [pl]), pl.shift(-thick)) for g, pl in faces])


def band(path, w0, w1=0.0, cap=2):
    """the plan strip between offsets -w1 (right) and +w0 (left) of a path"""
    l = LineString(path)
    a = l.buffer(w0, single_sided=True, join_style=2) if w0 else None
    b = l.buffer(-w1, single_sided=True, join_style=2) if w1 else None
    return unary_union([q for q in (a, b) if q is not None])


def bar(p, q, w, h=None, up=(0, 0, 1)):
    """a square bar between two 3D points: rails, posts, rafters, mullions"""
    h = h or w
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p; L = np.linalg.norm(d)
    if L < 1e-6:
        return EMPTY
    x = d / L
    u = np.asarray(up, float)
    if abs(np.dot(u, x)) > 0.99:
        u = np.array([1.0, 0, 0])
    y = np.cross(u, x); y /= np.linalg.norm(y); z = np.cross(x, y)
    m = M.cube((L, w, h)).translate((0, -w / 2, -h / 2))
    T = np.c_[x, y, z, p]
    return m.transform(T)


_bar = bar


def cylinder(c, r, z0, z1, n=24):
    return M.cylinder(z1 - z0, r, r, n).translate((c[0], c[1], z0))


def dome(c, r, z, h, n=16):
    m = M.sphere(r, n).scale((1, 1, h / r)).translate((c[0], c[1], z))
    return m.trim_by_plane((0, 0, 1), z - 0.05)


def guard(path, z, h=1.0, post=0.04, rail=0.05, infill="rails", every=1.2, closed=False, mids=3):
    """a guard along a plan path; z is a level or a function of (x, y): handrail, posts and thin rails (or a panel)"""
    zf = z if callable(z) else (lambda x, y: z)
    P = [np.asarray(p[:2], float) for p in path]
    if closed:
        P.append(P[0])
    out = []
    for a, b in zip(P[:-1], P[1:]):
        L = np.linalg.norm(b - a)
        if L < 1e-3:
            continue
        n = max(1, round(L / every))
        q = [a + (b - a) * k / n for k in range(n + 1)]
        for k, s in enumerate(q):
            zz = zf(*s)
            out.append(bar((*s, zz), (*s, zz + h), post))
        for s, t in zip(q[:-1], q[1:]):
            za, zb = zf(*s), zf(*t)
            out.append(bar((*s, za + h - rail / 2), (*t, zb + h - rail / 2), rail))
            if infill == "rails":
                for k in range(1, mids + 1):
                    f = 0.06 + (h - 0.06) * k / (mids + 1)
                    out.append(bar((*s, za + f), (*t, zb + f), 0.018))
            if infill == "panel":
                o = _n(a, b) * 0.006
                m = M.hull_points(np.array([(*(p + k * o), z0) for k in (1, -1) for p, z0 in
                                            ((s, za + 0.08), (s, za + h - 0.08), (t, zb + 0.08), (t, zb + h - 0.08))]))
                out.append(m)
    return union(out)


def balustrade(path, z, rails=((.04, .08), (.64, .68), (.75, .80)), bar=0.03, every=0.127, wide=0.05, ends=0.05, at=None):
    """a railing with upright bars along a plan path (corners and curves as points), standing on level z: rails = heights of the level bars over z, the uprights
    fill the space between the first two. ends: width of the end posts (0: none); at: places of the bars along the path, if the drawing gives them. z: a level, or a list of levels at the path points for a railing that climbs"""
    P = np.asarray(path, float); l = LineString(P); out = []; L = l.length
    if not np.isscalar(z):
        Z = np.asarray(z, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; zf = lambda t: float(np.interp(t, s, Z))
        for a, b, i in zip(s[:-1], s[1:], range(len(P))):
            for r0, r1 in rails: out.append(_bar((*P[i], zf(a) + (r0 + r1) / 2), (*P[i + 1], zf(b) + (r0 + r1) / 2), wide, r1 - r0))
    else:
        zf = lambda t: z; g = l.buffer(wide / 2, cap_style=2, join_style=2, quad_segs=8); out += [prism(g, z + r0, z + r1) for r0, r1 in rails]
    def up(t, w, d, z0, z1):
        t = min(max(t, w / 2), L - w / 2); a, b = (np.array(l.interpolate(min(max(t + k, 0), L)).coords[0]) for k in (-w / 2, w / 2)); u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]]) * d / 2
        out.append(prism(Polygon([a + n, b + n, b - n, a - n]), zf(t) + z0, zf(t) + z1))
    n = max(1, int(round((L - 2 * ends) / every)))
    for t in (ends + (L - 2 * ends) * np.arange(1, n) / n if at is None else at): up(t, bar, bar, rails[0][1] - .01, rails[1][0] + .01)
    if ends:
        for t in (0, L): up(t, ends, wide, 0, rails[-1][1])
    return union(out)


def _n(a, b):
    d = b - a
    return np.array([-d[1], d[0]]) / np.linalg.norm(d)


def steps(treads, z0, rise, base=None, thick=None):
    """a stair from its tread outlines in climbing order. Tread k has its top at z0 + (k+1)*rise.
    base: solid down to that level; thick: a flight with an open underside, `thick` below each step"""
    out = []
    for k, g in enumerate(treads):
        top = z0 + (k + 1) * rise
        lo = base if thick is None else max(z0 if base is None else base, top - rise - thick)
        out.append(prism(g, lo, top))
    return union(out)


class Frame:
    """a sheet or building frame: origin and x axis in the parent's coordinates, optional mirror; scale = parent units per metre"""
    def __init__(self, origin=(0, 0), angle=0.0, mirror=False, scale=1.0, dz=0.0):
        self.o, self.a, self.m, self.s, self.dz = np.asarray(origin, float), float(angle), mirror, float(scale), float(dz)
        c, s = math.cos(self.a), math.sin(self.a)
        self.R = np.array([[c, -s], [s, c]]) @ (np.diag([-1.0, 1.0]) if mirror else np.eye(2))

    @staticmethod
    def on(origin, xpoint, mirror=False, scale=1.0, dz=0.0):
        d = np.asarray(xpoint, float) - np.asarray(origin, float)
        return Frame(origin, math.atan2(d[1], d[0]) + (math.pi if mirror else 0), mirror, scale, dz)

    def out(self, p):
        """local metres -> parent units"""
        return np.asarray(p, float).reshape(-1, 2) @ self.R.T * self.s + self.o

    def into(self, p):
        """parent units -> local metres"""
        return (np.asarray(p, float).reshape(-1, 2) - self.o) / self.s @ self.R

    def geom(self, g, inverse=False):
        from shapely import transform
        return transform(g, self.into if inverse else self.out)

    def solid(self, m):
        """place a solid (metres) in the parent (metres)"""
        T = np.zeros((3, 4)); T[:2, :2] = self.R * self.s; T[2, 2] = 1; T[:2, 3] = self.o; T[2, 3] = self.dz
        return m.transform(T)

    def back(self, m):
        """a placed solid (metres of the parent) in its own frame again"""
        T = np.zeros((3, 4)); T[:2, :2] = self.R.T / self.s; T[2, 2] = 1; T[:2, 3] = -self.R.T @ self.o / self.s; T[2, 3] = -self.dz
        return m.transform(T)


class Warp(Frame):
    """the frame of a section or facade whose heights are drawn wrong: the written levels and dimensions were changed later, the lines were not (storeys drawn 2.95, written
    3.00). table: [(height as drawn, height as written)] in metres; between two entries the difference is spread evenly, above and below it stays"""
    def __init__(self, origin, table, scale=1.0):
        super().__init__(origin, scale=scale); self.t = np.asarray(sorted(table), float)

    def _z(self, z, a, b):
        return np.where(z < a[0], z - a[0] + b[0], np.where(z > a[-1], z - a[-1] + b[-1], np.interp(z, a, b)))

    def into(self, p):
        q = super().into(p).copy(); q[:, 1] = self._z(q[:, 1], self.t[:, 0], self.t[:, 1]); return q

    def out(self, p):
        q = np.asarray(p, float).reshape(-1, 2).copy(); q[:, 1] = self._z(q[:, 1], self.t[:, 1], self.t[:, 0]); return super().out(q)


# ---- shapes drawn on a facade or section: u to the right as the viewer sees it, z up; d = distance along the normal that points at the viewer
def upright(g, u, d0, d1, o=(0, 0)):
    """an outline in (u, z) raised along the viewer's direction from d0 to d1. u: plan direction of the sheet's right hand side"""
    ux, uy = np.asarray(u, float) / np.linalg.norm(u)
    m = prism(g, min(d0, d1), max(d0, d1))
    return m.transform(np.array([[ux, 0, uy, o[0]], [uy, 0, -ux, o[1]], [0, 1, 0, 0]], float))


def arched(u0, u1, z0, spring, crown, n=28):
    """the outline of an opening with a round head: straight sides up to `spring`, a circle through both springs and the crown"""
    a, h = (u1 - u0) / 2, crown - spring
    if h < 1e-6:
        return sbox(u0, z0, u1, spring)
    r = (a * a + h * h) / (2 * h); c = crown - r; t = math.asin(min(1.0, a / r)); t = math.pi - t if h > a else t
    p = [((u0 + u1) / 2 + r * math.sin(s), c + r * math.cos(s)) for s in np.linspace(t, -t, n)]
    return Polygon([(u0, z0), (u1, z0)] + p).buffer(0)
