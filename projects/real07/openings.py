"""real07: every opening of the villa: place and width from the plans, sill, head and joinery from the facades, label sizes as a check"""
import re
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from clay.sheet import thin, gaps

GF, FF = 0.50, 3.50                           # floors (level marks)
FOOT = {"ground": box(0, 0, 11.75, 6.7) | box(5.5, 1.7, 16, 11.7), "first": box(5.5, 5.5, 16, 11.7) | box(6.2, 0, 11.75, 5.5) | box(11.75, 1.7, 16, 5.5)}   # written dimensions
SIDE = {"south": (-1, 0), "north": (1, 0), "west": (0, -1), "east": (0, 1)}          # right hand side of each facade in the plan


def walls(s, foot):
    """closed wall shapes, columns and flue shafts of a plan; without the flues and without the window surrounds outside the wall face"""
    fs = s.faces(s.ents(layer=["DUVAR", "KOLON"], kind=["line", "poly"], box=(-0.2, -0.3, 16.3, 14.8)))
    flue = [f for f in fs if any(f.symmetric_difference(g.buffer(0)).area < 0.6 * f.area for g in [Polygon(q.exterior).buffer(-0.099, join_style=2) for q in fs if q.interiors]) ] + \
           [Polygon(r) for f in fs for r in f.interiors if Polygon(r).area < 0.3]
    body = [f for f in fs if not any(f.buffer(0.001).contains(g) and g.buffer(0.001).contains(f) for g in flue)]
    keep = foot.buffer(1e-3, join_style=2) | box(5.4, 14.3, 16.1, 14.8)
    return [q for f in body for q in S.polys(f & keep) if q.area > 1e-3], flue


def outward(a, b, foot):
    """which facade a wall line belongs to; None for an inner one"""
    m = (a + b) / 2; u = (b - a) / np.linalg.norm(b - a); n = np.array([-u[1], u[0]])
    for v in (n, -n):
        if not foot.contains(Point(m + v * 0.35)) and foot.contains(Point(m - v * 0.35)):
            return min(SIDE, key=lambda k: np.abs(np.array([SIDE[k][1], -SIDE[k][0]]) - v).sum())
    return None


def windows(s, foot, facades, floor):
    """glazed openings: two frame lines 5 cm apart in the plan -> dict(side, u0, u1, z0, z1, plane, written)"""
    ls = [s.pts(e) for e in s.ents(layer="DOĞRAMA", kind="line", box=(-0.2, -0.3, 16.3, 12.0))]
    ls = [l for l in ls if 0.39 < np.linalg.norm(l[1] - l[0]) < 4 and np.abs(l[1] - l[0]).min() < 1e-3]
    runs = {}                                                      # sliding doors are drawn as several pieces in line: joined
    for l in ls:
        ax = int(abs(l[1, 1] - l[0, 1]) > abs(l[1, 0] - l[0, 0])); runs.setdefault((ax, round(float(l[0, 1 - ax]), 3)), []).append(sorted(l[:, ax]))
    seg = []
    for (ax, c), iv in runs.items():
        iv.sort(); cur = list(iv[0])
        for a, b in iv[1:]:
            if a <= cur[1] + 0.02:
                cur[1] = max(cur[1], b)
            else:
                seg.append((ax, c, *cur)); cur = [a, b]
        seg.append((ax, c, *cur))
    out = []; T = [(s.pts(e)[0], float(e.text)) for e in s.ents(layer="DOĞRAMA", kind="text") if re.fullmatch(r"\d+", e.text)]
    for i, (ax, c, a, b) in enumerate(seg):
        for ax2, c2, a2, b2 in seg:
            if ax2 == ax and abs(c2 - c - 0.05) < 0.003 and abs(a - a2) < 0.02 and abs(b - b2) < 0.02:
                p, q = (np.array([v, c + .025]) if ax == 0 else np.array([c + .025, v]) for v in (a, b)); m = (p + q) / 2
                near = sorted((t for t in T if np.linalg.norm(t[0] - m) < 1.0), key=lambda t: np.linalg.norm(t[0] - m))[:2]
                size = sorted((t[1] / 100 for t in near), key=lambda v: abs(v - (b - a)))
                out.append(dict(p=p, q=q, w=round(b - a, 3), side=outward(p, q, foot), written=tuple(size), floor=floor))
    uniq = []
    for o in out:
        if not any(np.allclose(o["p"], v["p"], atol=.03) and np.allclose(o["q"], v["q"], atol=.03) for v in uniq):
            uniq.append(o)
    for o in uniq:
        z0 = z1 = None
        if o["side"]:
            f = facades[o["side"]]; r = np.array(SIDE[o["side"]], float); u = sorted((float(o["p"] @ r), float(o["q"] @ r))); o["u0"], o["u1"] = u
            z = set()
            for e in f.ents(layer="DUVAR", kind="line"):
                l = f.pts(e)
                if abs(l[0, 1] - l[1, 1]) < 1e-3 and abs(min(l[:, 0]) - u[0]) < 0.02 and abs(max(l[:, 0]) - u[1]) < 0.02 and floor - 0.01 <= l[0, 1] <= floor + 2.6:
                    z.add(round(float(l[0, 1]), 3))
            if len(z) == 2:
                z0, z1 = sorted(z)
        o["drawn"] = z0 is not None
        if z0 is None:
            z1 = floor + 2.40; z0 = z1 - o["written"][-1] if o["written"] else floor
            z0 = max(z0, floor)
        o["z0"], o["z1"] = z0, z1
    return uniq


def doors(s, ws, foot):
    """hinged doors: swing arc and open leaf -> dict(gap, leaf, written)"""
    lf = [f for f in s.faces(s.ents(layer="DOĞRAMA", kind="line", box=(-0.2, -0.3, 16.3, 12.0)), say=False)]
    out = []; op = gaps(ws, 0.38, 3.6, 0.27); T = [(s.pts(e)[0], e.text) for e in s.ents(layer="DOĞRAMA", kind="text") if "/" in e.text]
    for e in s.ents(layer="DOĞRAMA", kind="arc", box=(-0.2, -0.3, 16.3, 12.0)):
        a = s.pts(e); r = e.data["r"] / s.f.s
        if r > 1.1:
            continue
        c = s.f.into([e.data["c"]])[0]; m = a[len(a) // 2]
        g = min((g for g in op if g[0].distance(Point(c)) < 0.12), key=lambda g: g[0].distance(Point(c)) + 0.01 * abs(g[1] - r), default=None)
        leaf = min((f for f in lf if 2 * f.area / f.length < 0.045 and f.length > 1.2), key=lambda f: f.distance(Point(c)), default=None)
        t = min(T, key=lambda t: np.linalg.norm(t[0] - (c + m) / 2))[1]
        out.append(dict(c=c, r=r, gap=g, leaf=leaf, written=t))
    return out, op, lf


if __name__ == "__main__":
    from projects.real07 import model as M
    d, sh = M.load()
    for k, z in (("ground", GF), ("first", FF)):
        ws, flue = walls(sh[k], FOOT[k]); print(k, len(ws), "wall faces,", len(flue), "flues", [np.round(f.bounds, 2).tolist() for f in flue])
        for o in windows(sh[k], FOOT[k], sh, z):
            print("  window", o["side"], o["p"].round(2), o["q"].round(2), "w", o["w"], "z", o["z0"], o["z1"], "from facade" if o["drawn"] else "from label", o["written"])
        ds, op, lf = doors(sh[k], ws, FOOT[k])
        for q in ds:
            print("  door", q["c"].round(2), "leaf", None if q["leaf"] is None else np.round(q["leaf"].bounds, 2).tolist(), "gap", None if q["gap"] is None else (np.round(q["gap"][0].bounds, 2).tolist(), round(q["gap"][1], 2)), q["written"])
        print("  all gaps", [(np.round(g.bounds, 2).tolist(), round(w, 2)) for g, w, t in op])
