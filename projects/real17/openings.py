"""real17: walls and openings. A plan gives place and width (closed shapes of the wall, cut and column lines), the facades and sections give heights and bars"""
import re
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S

BOX = (-1.9, -14.8, 14.9, 0.3)
WALLS = "DUVAR|duvar-kesim|kolon"


def cells(s):
    """the closed shapes of a plan -> dict(walls, columns, holes (openings), rooms). An opening is a shape that the cut lines (layer duvar-kesim) close on both long sides"""
    es = [e for e in s.ents(layer=WALLS, kind=["line", "poly"], box=BOX) if not (e.layer == "duvar-kesim" and e.path)]
    fs = s.faces(es, tol=.006); left = s.open_ends(es, tol=.006)
    if left:
        print(f"  ! {s.name}: open wall ends at {np.round(left, 2).tolist()}")
    cut = unary_union([s.line(e).buffer(.004) for e in es if e.layer == "duvar-kesim"]); col = [s.poly(e) for e in es if e.layer == "kolon"]
    out = dict(walls=[], columns=col, holes=[], rooms=[])
    for f in fs:
        w = 2 * f.area / f.length
        if any(f.symmetric_difference(c).area < .02 * f.area + 1e-4 for c in col):
            continue
        if f.exterior.intersection(cut).length > .6 * f.exterior.length and w < .245:
            out["holes"].append(f)
        elif w < .2449:
            out["walls"].append(f)
        else:
            out["rooms"].append(f)
    return out


class Hole:
    """an opening of a plan with its own axes: a along the wall, n across; u range and n range in metres along them"""
    def __init__(self, f, s):
        self.f, self.s = f, s; c = np.asarray(f.minimum_rotated_rectangle.exterior.coords)[:4]; e = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]; k = int(np.argmax(e[:2]))
        self.a = (c[k + 1] - c[k]) / e[k]; self.a = self.a * (1 if self.a[np.argmax(np.abs(self.a))] > 0 else -1); self.n = np.array([-self.a[1], self.a[0]])
        p = np.asarray(f.exterior.coords); self.u0, self.u1 = (p @ self.a).min(), (p @ self.a).max(); self.n0, self.n1 = (p @ self.n).min(), (p @ self.n).max(); self.w = self.u1 - self.u0
        self.mid = np.array([f.centroid.x, f.centroid.y]); near = f.buffer(.045, join_style=2)
        self.ents = [e for e in s.ents(layer="kapi|pencere", kind=["line", "poly"]) if near.contains(LineString(s.pts(e)).envelope if len(e.pts) > 1 else Point(0, 99))]
        d = [e for e in self.ents if e.layer == "kapi"]; self.kind = "door" if len(d) > len(self.ents) / 2 else "window" if self.ents else "gap"

    def quad(self, u0, u1, n0, n1):
        return Polygon([self.a * u + self.n * n for u, n in ((u0, n0), (u1, n0), (u1, n1), (u0, n1))])

    def un(self, e):
        p = self.s.pts(e); return np.c_[p @ self.a, p @ self.n]

    def casing(self, z0, z1, sill=False):
        """the thin L-shaped casings of the block, on both faces: upright on both sides and across the head"""
        out = []; done = set()
        for e in self.ents:
            q = self.un(e)
            if e.kind != "poly" or len(q) != 4 or e.closed or np.ptp(q[:, 0]) > .06 or np.ptp(q[:, 1]) > .2 or min(abs(q[:, 0] - self.u0).min(), abs(q[:, 0] - self.u1).min()) > .03:
                continue                                         # small U shapes further in are the handles
            out.append(S.prism(LineString(self.s.pts(e)).buffer(.0075, cap_style=2, join_style=2), z0, z1))
            sd = q[0, 1] > (self.n0 + self.n1) / 2
            if sd not in done:                                   # across the head: the same profile lying
                done.add(sd); a, b = sorted((q[0, 1], q[1, 1])); c, d = sorted((q[2, 1], q[3, 1])); t = abs(q[2, 0] - q[1, 0])
                out += [S.prism(self.quad(self.u0, self.u1, b - .015 if sd else a, b if sd else a + .015), z1 - t, z1), S.prism(self.quad(self.u0, self.u1, c, d), z1 - t, z1 - t + .015)]
        return S.union(out)

    def door(self, z0, z1, cap=None):
        """frame, leaf (one or two) and casing exactly at the lines of the door block, closed"""
        L = [self.un(e) for e in self.ents if e.kind == "line" and e.layer == "kapi" and e.color != 8]
        L = [q for q in L if np.ptp(q[:, 1]) < 2e-3]; long = [q for q in L if np.ptp(q[:, 0]) > .3 * self.w]; mid = (self.n0 + self.n1) / 2; leaves = []
        for q in sorted(long, key=lambda q: q[:, 0].min()):
            r = (q[:, 0].min(), q[:, 0].max()); m = next((l for l in leaves if min(l[1], r[1]) - max(l[0], r[0]) > .5 * (r[1] - r[0])), None)
            if m: m[0], m[1] = min(m[0], r[0]), max(m[1], r[1]); m[2].append(q[0, 1])
            else: leaves.append([*r, [q[0, 1]]])
        jn = [q[0, 1] for q in L if .05 < np.ptp(q[:, 0]) < .13 and (abs(q[:, 0].min() - self.u0) < .02 or abs(q[:, 0].max() - self.u1) < .02)]
        j0, j1 = (min(jn), max(jn)) if jn and max(jn) - min(jn) > .02 else (mid - .025, mid + .025); top = z1 - .09; out = []
        if not leaves:
            leaves = [[self.u0 + .09, self.u1 - .09, [mid - .025, mid + .025]]]
        for u0, u1, n in leaves:
            a, b = (min(n), max(n)) if max(n) - min(n) > .02 else (min(n) - .025, min(n) + .025); leaf = self.quad(u0, u1, a, b); out.append(S.prism(leaf, z0 + .005, top + .005))
            if u1 - u0 > .4 and z1 - z0 > 1.9:                    # the field that sections A-A and B-B draw on every door
                out.append(S.prism(self.quad(u0 + .13, u1 - .13, a - .02, b + .02), z0 + .235, top - .10))
        for e in self.ents:                                      # handles: the small U of the plan, a lever 1.00 m over the floor
            q = self.un(e)
            if e.kind == "poly" and len(q) == 4 and max(np.ptp(q[:, 0]), np.ptp(q[:, 1])) < .06 and min(abs(q[:, 0] - self.u0).min(), abs(q[:, 0] - self.u1).min()) > .05 and z1 - z0 > 1.9:
                k = q[0, 1] > mid; a, b = sorted((mid, q[:, 1].max() + .03 if k else q[:, 1].min() - .03)); s0 = q[:, 0].mean(); sg = 1 if s0 < (self.u0 + self.u1) / 2 else -1; lo, hi = sorted((s0 - sg * .015, s0 + sg * .11))
                out += [S.prism(self.quad(s0 - .015, s0 + .015, a, b), z0 + 1.0, z0 + 1.03), S.prism(self.quad(lo, hi, *((b - .02, b) if k else (a, a + .02))), z0 + 1.0, z0 + 1.03)]
        out += [S.prism(self.quad(self.u0, leaves[0][0] + .01, j0, j1), z0, z1), S.prism(self.quad(leaves[-1][1] - .01, self.u1, j0, j1), z0, z1), S.prism(self.quad(self.u0, self.u1, j0, j1), top, z1)]
        return S.union(out + [self.casing(z0, z1)])

    def glass_n(self):
        """middle of the window block across the wall"""
        q = [self.un(e)[:, 1] for e in self.ents if e.path]; return (min(v.min() for v in q) + max(v.max() for v in q)) / 2 if q else (self.n0 + self.n1) / 2


SIDE = {"front": (0, -1), "side": (1, 0), "back": (0, 1)}        # right hand side of each facade in the plan


def facade_rects(sh):
    """the opening outlines on the facades: closed rectangles of the window, door and band layers -> {facade: [(u0, z0, u1, z1)]}"""
    out = {}
    for k in SIDE:
        s = sh[k]; R = set()
        for e in s.ents(layer="pencere|kapı|DVAR|KP", kind="poly"):
            q = s.pts(e)
            if len(q) in (4, 5) and np.ptp(q[:, 0]) > .3 and np.ptp(q[:, 1]) > .3 and all(abs(np.diff(q, axis=0)).min(1) < 2e-3):
                R.add(tuple(np.round([*q.min(0), *q.max(0)], 3).tolist()))
        out[k] = sorted(R)
    return out


def facade_of(h, outline):
    """which facade an opening lies on, None for an inner one: 'blind' on the neighbour's side"""
    for v in (h.n, -h.n):
        if not outline.buffer(.02).contains(Point(h.mid + v * (h.n1 - h.n0 + .1))):
            return min(SIDE, key=lambda k: np.abs(np.array([SIDE[k][1], -SIDE[k][0]], float) - v).sum())
    return None


def pane(u0, u1, z0, z1, cuts=(), bar=.05):
    """frame with one or more panes: (frame outline, glass outline) in (u, z)"""
    c = [u0, *cuts, u1]; g = unary_union([box(a + (bar if i == 0 else bar / 2), z0 + bar, b - (bar if i == len(c) - 2 else bar / 2), z1 - bar) for i, (a, b) in enumerate(zip(c[:-1], c[1:]))])
    return box(u0, z0, u1, z1) - g, g
