"""A sheet (or one drawing on a sheet) in metres: select drawn entities, get their exact shapes."""
from __future__ import annotations
import re
import numpy as np
from shapely.geometry import Polygon, LineString, MultiLineString, Point, box as sbox
from shapely.ops import polygonize, unary_union, snap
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

    def faces(self, es, extra=(), snap_tol=0.004, min_area=1e-4):
        """every closed shape that the chosen lines (and extra closing lines, in metres) make together"""
        ls = self.lines(es) + [l if isinstance(l, LineString) else LineString(l) for l in extra]
        u = noded(ls, snap_tol)
        return [p for p in polygonize(u) if p.area > min_area]

    def open_ends(self, es, extra=(), tol=0.004):
        """points where a chosen line ends without touching another one: a shape does not close there"""
        ls = self.lines(es) + [l if isinstance(l, LineString) else LineString(l) for l in extra]
        out = []
        for i, l in enumerate(ls):
            if l.is_closed:
                continue
            for p in (l.coords[0], l.coords[-1]):
                if not any(j != i and m.distance(Point(p)) < tol for j, m in enumerate(ls)):
                    out.append(p)
        return out


def noded(ls, tol=0.004):
    """lines cut at every crossing, with ends that miss a neighbour by less than tol pulled onto it"""
    from shapely import set_precision, node
    pts = {}
    fixed = []
    for l in ls:                       # lengthen every line by tol at both open ends so that near misses cross
        c = np.asarray(l.coords, float)
        if not l.is_closed and len(c) > 1:
            for a, b in ((0, 1), (-1, -2)):
                v = c[a] - c[b]; n = np.linalg.norm(v)
                if n > 0:
                    c[a] = c[a] + v / n * tol
        fixed.append(LineString(c))
    return unary_union(fixed)


def thin(faces, wmax, wmin=0.0):
    """faces whose mean width is that of a wall (area / half perimeter between wmin and wmax)"""
    return [f for f in faces if wmin <= 2 * f.area / f.length <= wmax]
