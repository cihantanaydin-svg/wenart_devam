"""Hipped roofs from a roof plan: the drawn eaves, hips, valleys and ridges close into faces; every face rises from its eaves edge."""
from __future__ import annotations
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import polygonize, unary_union
from . import solid as S
from .sheet import noded


class Roof:
    def __init__(self, lines, z, slope, tol=0.003, cover=None, open_ends=(), say=True):
        """lines: drawn roof lines (metres); z: height of the roof surface at the drawn eaves outline; slope: rise / run.
        A face without an eaves edge takes its plane from the three corners its neighbours give it.
        open_ends: x values of straight sides of the outline that are no eaves (the roof ends there at a wall)"""
        self.z, self.slope = z, slope
        fs = [f for f in polygonize(unary_union(noded([l if hasattr(l, "coords") else LineString(l) for l in lines], tol))) if f.area > 1e-3]
        if cover is not None:
            fs = [f for f in fs if cover.buffer(0.01).contains(f)]
        self.outline = unary_union([f.buffer(1e-4, join_style=2) for f in fs]).buffer(-1e-4, join_style=2).simplify(1e-3)
        ring = self.outline.exterior
        P = [None] * len(fs); H = {}
        key = lambda p: (round(p[0], 2), round(p[1], 2))
        for i, f in enumerate(fs):
            c = np.asarray(f.exterior.coords)
            e = [(np.linalg.norm(b - a), a, b) for a, b in zip(c[:-1], c[1:]) if ring.distance(Point((a + b) / 2)) < 0.01 and np.linalg.norm(b - a) > 0.05
                 and not any(abs(a[0] - x) < 0.01 and abs(b[0] - x) < 0.01 for x in open_ends)]
            if e:
                _, a, b = max(e, key=lambda t: t[0]); r = f.representative_point()
                P[i] = S.Plane.from_edge(a, b, z, slope, (r.x, r.y))
                for p in c[:-1]:
                    H.setdefault(key(p), []).append(P[i](*p))
        for i, f in enumerate(fs):
            if P[i] is None:
                c = [p for p in np.asarray(f.exterior.coords)[:-1] if key(p) in H]
                A = np.array([[1, *p] for p in c]); P[i] = S.Plane(*np.linalg.lstsq(A, [np.mean(H[key(p)]) for p in c], rcond=None)[0])
                for p in c:
                    H[key(p)].append(P[i](*p))
        self.faces = list(zip(fs, P))
        gap = [(k, max(v) - min(v)) for k, v in H.items()]; self.worst = max(gap, key=lambda t: t[1]); self.top = max(max(v) for v in H.values())
        if say:
            print(f"  roof: {len(fs)} faces, top {self.top:.3f}, faces meet within {self.worst[1]*1000:.1f} mm")

    def z_at(self, x, y):
        p = Point(x, y); f, pl = min(self.faces, key=lambda t: t[0].distance(p)); return pl(x, y)

    def grown(self, out):
        """the same roof with its eaves carried on by `out` metres: [(outline, plane)]"""
        if out <= 0:
            return list(self.faces)
        inner = np.asarray(self.outline.exterior.coords)[:-1]; outer = self.outline.buffer(out, join_style=2, mitre_limit=5)
        oc = np.asarray(outer.exterior.coords)[:-1]
        joints = [LineString([p, oc[np.linalg.norm(oc - p, axis=1).argmin()]]) for p in inner]
        cells = polygonize(unary_union(noded([LineString(self.outline.exterior.coords), LineString(outer.exterior.coords)] + joints)))
        extra = {}
        for c in cells:
            r = c.representative_point()
            if self.outline.buffer(1e-3).contains(r):
                continue
            i = max(range(len(self.faces)), key=lambda i: self.faces[i][0].buffer(0.004).intersection(c.buffer(0.004)).area)
            extra.setdefault(i, []).append(c)
        return [(unary_union([f.buffer(1e-4, join_style=2)] + [c.buffer(1e-4, join_style=2) for c in extra.get(i, [])]).buffer(-1e-4, join_style=2), p) for i, (f, p) in enumerate(self.faces)]

    def body(self, z0, out=0.0, drop=0.0):
        """everything between z0 and the roof surface lowered by `drop`"""
        return S.union([S.under_roof(f, z0, [p.shift(-drop)]) for f, p in self.grown(out)])

    def shell(self, thick, out=0.0):
        """the covering: from the roof surface down by `thick` (vertical)"""
        fs = self.grown(out); lo = min(p(*q) for f, p in fs for q in f.exterior.coords) - thick - 0.5
        g = unary_union([f.buffer(1e-4, join_style=2) for f, _ in fs]).buffer(-1e-4, join_style=2)
        a = S.union([S.under_roof(f, lo, [p]) for f, p in fs]); far = S.union([S.under_roof(f, lo - 1, [p.shift(-thick)]) for f, p in self.grown(out + 0.3)])
        return a - far


def corners(poly, d):
    """the corners of an outline moved out by d along the mitre: corner k stays corner k (a buffer may lose or reorder them)"""
    from shapely.geometry.polygon import orient
    c = np.asarray(orient(poly).exterior.coords)[:-1]; u = np.roll(c, -1, 0) - c; u /= np.linalg.norm(u, axis=1)[:, None]
    n = np.c_[u[:, 1], -u[:, 0]]; m = np.roll(n, 1, 0)                     # outward normals of the side after and before each corner
    return c + d * (n + m) / (1 + np.einsum("ij,ij->i", n, m))[:, None]


def gutter(outline, d0, z, r=0.10, up=0.05, wall=0.015, n=20):
    """a half round gutter all round an outline: its inner edge d0 outside it, its rim at height z; r: radius, up: straight part of the sides"""
    t = np.linspace(np.pi, 2 * np.pi, n + 1); prof = [(-r, 0.0)] + [(r * np.cos(a), -up + r * np.sin(a)) for a in t] + [(r, 0.0)]
    q = r - wall; inner = [(-q, 0.0)] + [(q * np.cos(a), -up + q * np.sin(a)) for a in t] + [(q, 0.0)]; out = []
    P = [(corners(outline, d0 + r + x), z + h) for x, h in prof]; Q = [(corners(outline, d0 + r + x), z + h) for x, h in inner]
    for k in range(len(prof) - 1):
        for i in range(len(P[0][0])):
            j = (i + 1) % len(P[0][0])
            out.append(S.M.hull_points(np.array([(*c[e], h) for c, h in (P[k], P[k + 1], Q[k], Q[k + 1]) for e in (i, j)])))
    return S.union(out)
