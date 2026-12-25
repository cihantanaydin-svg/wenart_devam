"""Does the model say what the sheets say? The model is seen exactly as a sheet shows it (plan cut, section, elevation, from
above), its visible edges are compared with the drawn lines, both ways:
  drawn line without a model edge   -> a part is missing, or there must be a written reason
  model edge without a drawn line   -> a part is invented or misplaced, or it is marked as inferred"""
from __future__ import annotations
import os, re
import numpy as np
from scipy.spatial import cKDTree
from . import solid as S
from .world import mesh
from .rays import Rays


class View:
    """how a sheet looks at the model: origin and axes u (right), v (up) of the sheet in model space; the viewer looks along -w.
    near: everything closer to the viewer than this w is cut away; far: things deeper than this are not drawn"""
    def __init__(self, u, v, origin=(0, 0, 0), near=None, far=None):
        self.u, self.v = np.asarray(u, float), np.asarray(v, float)
        self.u /= np.linalg.norm(self.u); self.v /= np.linalg.norm(self.v)
        self.w = np.cross(self.u, self.v); self.o = np.asarray(origin, float); self.near, self.far = near, far
        self.R = np.array([self.u, self.v, self.w])

    def __call__(self, P):
        return (np.asarray(P, float) - self.o) @ self.R.T

    @staticmethod
    def plan(z, depth=None, origin=(0, 0, 0)):
        return View((1, 0, 0), (0, 1, 0), origin, near=z, far=None if depth is None else z - depth)


def edges(parts, view, step=0.03, angle=12.0, delta=0.004, eps=0.006, joints=True):
    """visible edges of the model in a view -> (points (n,2), part index per point, segment id per point, segments)
    joints=False: where two parts lie in one plane their joint is no edge (but a face of concrete against cut earth is one)"""
    import trimesh
    V, F, count, n = [], [], np.zeros(len(parts), int), 0          # count: triangles of each part
    E = []
    for k, p in enumerate(parts):
        m = p.solid
        if view.near is not None:
            m = m.trim_by_plane(tuple(-view.w), -(view.near + float(view.o @ view.w)))
        if m.is_empty():
            continue
        v, f = mesh(m); v = view(v)
        t = trimesh.Trimesh(v, f, process=True, validate=False)
        a = t.face_adjacency_angles; i = a > np.radians(angle if p.kind != "plant" else 60)
        nz = t.face_normals[t.face_adjacency][:, :, 2]; i |= (a > np.radians(0.2)) & (np.abs(nz).max(1) > 1e-6) & (nz.min(1) <= 1e-6) & (nz.max(1) >= -1e-6) & (nz[:, 0] * nz[:, 1] <= 1e-9)      # horizon of a curved surface
        E += [(v0, v1, k) for v0, v1 in zip(t.vertices[t.face_adjacency_edges[i, 0]], t.vertices[t.face_adjacency_edges[i, 1]])]
        V.append(t.vertices); F.append(t.faces + n); n += len(t.vertices); count[k] = len(t.faces)
    if not E:
        return np.zeros((0, 2)), np.zeros(0, int), np.zeros(0, int), []
    me = Rays(np.vstack(V), np.vstack(F))
    P, own, seg = [], [], []; D = []
    for j, (a, b, k) in enumerate(E):
        L = np.linalg.norm((b - a)[:2])
        if L < 0.006:
            continue
        m = max(1 if L < 0.02 else 2, int(L / step) + 1); t = (np.arange(m) + .5) / m
        P.append(a + (b - a) * t[:, None]); own += [k] * m; seg += [j] * m
        d = (b - a)[:2] / L; D += [(-d[1], d[0])] * m
    P = np.vstack(P); own, seg, D = np.array(own), np.array(seg), np.array(D)
    if view.far is not None:
        i = P[:, 2] > view.far; P, own, seg, D = P[i], own[i], seg[i], D[i]
    vis = np.zeros(len(P), bool); top = me.V[:, 2].max() + 1; side = []
    for s in (1, -1):
        o = np.c_[P[:, :2] + s * delta * D, np.full(len(P), top)]
        d = np.repeat([[0.0, 0.0, -1.0]], len(P), 0)
        f, t = me.hit(o, d); z = top - t; side.append((f, z))
        vis |= z <= P[:, 2] + eps
    if not joints:
        (f1, z1), (f2, z2) = side; ok = (f1 >= 0) & (f2 >= 0); n = np.zeros(len(P), bool)
        n[ok] = (np.abs(np.einsum("ij,ij->i", me.normals[f1[ok]], me.normals[f2[ok]])) > .9999) & (np.abs(z1[ok] - z2[ok]) < 1.5e-3 + 2 * delta * np.linalg.norm(me.normals[f1[ok], :2], axis=1) / np.maximum(np.abs(me.normals[f1[ok], 2]), 1e-6))
        if view.near is not None:                      # in a cut the face of a wall, slab or footing against the earth is a drawn line, although both lie in the cut plane
            kind = np.repeat([p.kind in SOIL for p in parts], count); n[ok] &= ~((kind[f1[ok]] != kind[f2[ok]]) & (np.abs(z1[ok] - view.near) < .002) & (np.abs(z2[ok] - view.near) < .002))
        vis &= ~n
    return P[vis, :2], own[vis], seg[vis], [(a[:2], b[:2], k) for a, b, k in E]


def inside(parts, view, P, eps=0.003, skip=()):
    """which points of a sheet lie in the cut mass of the model (a line there is a joint inside the solid). skip: kinds of parts that do not count"""
    out = np.zeros(len(P), bool)
    if view.near is None or not len(P):
        return out
    import shapely
    from shapely.geometry import Polygon
    T = np.zeros((3, 4)); T[:, :3] = view.R; T[:, 3] = -view.R @ view.o
    for p in parts:
        if p.kind in skip: continue
        cs = p.solid.transform(T).slice(view.near - 1e-4)
        loops = [Polygon(l) for l in cs.to_polygons() if len(l) > 2]
        if loops:
            g = None
            for l in loops:
                g = l.buffer(0) if g is None else g.symmetric_difference(l.buffer(0))
            g = g.buffer(eps); shapely.prepare(g)
            out |= shapely.contains_xy(g, P[:, 0], P[:, 1])
    return out


def drawn(sheet, box, kinds=("line", "poly", "arc", "circle", "ellipse", "spline"), step=0.02):
    """the drawn lines of a sheet region, sampled: (points, entity index per point, entities, lines as drawn)"""
    P, own, keep, L = [], [], [], []
    for e in sheet.ents(mode="touch"):
        if e.kind not in kinds:
            continue
        qs = [sheet.f.into(l) for l in e.data["loops"]] if e.kind == "hatch" else [sheet.pts(e)]
        ps = []
        for q in qs:
            if len(q) < 2 or q[:, 0].max() < box[0] or q[:, 0].min() > box[2] or q[:, 1].max() < box[1] or q[:, 1].min() > box[3]:
                continue
            if (e.closed or e.kind == "hatch") and not np.allclose(q[0], q[-1]):
                q = np.vstack([q, q[:1]])
            d = np.linalg.norm(np.diff(q, axis=0), axis=1)
            if d.sum() < 1e-6:
                continue
            s = np.r_[0, np.cumsum(d)]; n = max(1, int(s[-1] / step)); t = (np.arange(n) + .5) / n * s[-1]
            p = np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]
            i = (p[:, 0] >= box[0]) & (p[:, 0] <= box[2]) & (p[:, 1] >= box[1]) & (p[:, 1] <= box[3])
            if i.any():
                ps.append(p[i])
        if ps:
            P += ps; own += [len(keep)] * sum(map(len, ps)); keep.append(e); L.append(qs)
    return np.vstack(P), np.array(own), keep, L


def reason(e, sheet, rules):
    """the first written reason that fits a drawn entity: rules = [(dict(layer=, block=, kind=, color=, handle=, box=, test=), text)]"""
    for r, why in rules:
        if "layer" in r and not re.fullmatch(r["layer"], e.layer): continue
        if "block" in r and not any(re.fullmatch(r["block"], b) for b in (e.path or ("",))): continue
        if "kind" in r and not re.fullmatch(r["kind"] if isinstance(r["kind"], str) else "|".join(r["kind"]), e.kind): continue
        if "color" in r and e.color not in np.atleast_1d(r["color"]): continue
        if "handle" in r and e.handle not in r["handle"]: continue
        if "test" in r and not r["test"](sheet.pts(e)): continue          # any other property of the line, in sheet metres
        if "box" in r:
            p = sheet.pts(e); c = (p.min(0) + p.max(0)) / 2; b = r["box"]
            if not (b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]): continue
        return why
    return None


SOIL = ("ground", "paving")         # masses that go down into the earth: a line inside them may be a wall that is missing
HARD = r"(?i).*(duv|kolon|perde|beton|k[iİı]r[iİı][sşŞ]|wall|column|concrete|A-BA\b|b\.a\b).*"         # layers that hold the structure itself


def compare(name, sheet, parts, view, box, rules=(), extra=(), known=(), kinds=None, tol=0.03, out=None, px=2400, bit=0.12, say=True, joints=True, also=(), moved=(), hard=HARD, loose=SOIL):
    """both directions for one sheet, judged point by point along every line.
    rules: written reasons for drawn lines that are no part of the model; known: outlines the model uses although no edge shows them
    (openings, painted lines); extra: reasons for model parts that the sheet does not draw [(name pattern, text)].
    also: [(parts, view)] what the sheet draws although something covers it (steps above the cut, walls under a roof, a window behind a glass
    railing): seen on its own, compared like the rest.
    moved: [(box, function, reason)] things that two sheets draw at slightly different places: the lines in the box are carried by the function (the same
    that the model used) and then compared, so only the place is excused, never the shape. A leftover shorter than `bit` metres per drawn line is ignored.
    loose: kinds whose cut mass proves nothing: a line drawn where the model has only cut earth may be a wall, a shaft or a footing that is missing there. Lines inside other cut mass are joints and pass.
    hard: layers of walls, columns and concrete. A line there that is only excused is counted on its own and drawn violet: look at every one of them.
    A sheet without such layers is judged on the layers most of whose lines were built. Returns a report dict"""
    import collections, fnmatch
    from . import look
    from shapely.geometry import LineString
    mp, mo, ms, segs = edges(parts, view, joints=joints)
    i = (mp[:, 0] >= box[0]) & (mp[:, 0] <= box[2]) & (mp[:, 1] >= box[1]) & (mp[:, 1] <= box[3]); mp, mo = mp[i], mo[i]
    dp, do, es, ls = drawn(sheet, box, **({"kinds": kinds} if kinds else {}))
    kp = [np.array([l.interpolate(t).coords[0] for t in np.arange(0, l.length, 0.02)]) for g in known
          for q in getattr(g, "geoms", [g]) for l in ([q.exterior, *q.interiors] if q.geom_type == "Polygon" else [q]) if l.length > 0]
    kp += [q for ps, v in also for q in [edges(ps, v, joints=joints)[0]] if len(q)]
    ref = np.vstack([mp] + kp) if kp else mp
    ok = (cKDTree(ref).query(dp)[0] < tol) | inside(parts, view, dp, skip=loose)
    tree = cKDTree(ref); shift = []; dq = [dp]
    for bx, fn, text in moved:
        j = np.nonzero(~ok & (dp[:, 0] >= bx[0]) & (dp[:, 0] <= bx[2]) & (dp[:, 1] >= bx[1]) & (dp[:, 1] <= bx[3]))[0]
        if len(j):
            q = np.asarray(fn(dp[j])); hit = tree.query(q)[0] < tol; ok[j[hit]] = True; dq.append(q[hit]); shift.append((text, int(hit.sum()) * 0.02))
    fine = cKDTree(np.vstack(dq)).query(mp)[0] < tol
    miss = np.bincount(do, ~ok, len(es)) * 0.02
    why = [reason(e, sheet, rules) if miss[k] > 0 else None for k, e in enumerate(es)]
    un, lo = collections.defaultdict(lambda: [0, 0.0, []]), collections.defaultdict(lambda: [0, 0.0]); soft = collections.Counter()
    by = collections.defaultdict(lambda: [0, 0])                             # layer -> points, points in the model
    for e, n, m in zip(es, np.bincount(do, minlength=len(es)), np.bincount(do, ok, len(es))):
        if e.kind not in ("hatch", "text", "point"): by[e.layer][0] += n; by[e.layer][1] += m
    lead = {y for y in by if re.fullmatch(hard, y)}; told = ""
    if sum(by[y][0] for y in lead) < 0.05 * len(dp):                         # the sheet has no layer of walls (one layer for everything): the layers most of whose lines were built take its place
        lead |= {y for y, (n, m) in by.items() if n > 0.05 * len(dp) and m > 0.5 * n}; told = " (no wall layer here, counted on: " + (", ".join(sorted(lead)) or "nothing, give hard=") + ")"
    spots, violet = [], []; state = np.where(ok, 0, 1)                                    # 0 in the model, 1 left out with a reason or a bit, 2 unexplained, 3 wall or concrete, only excused
    for k, e in enumerate(es):
        if why[k]:
            lo[why[k]][0] += 1; lo[why[k]][1] += miss[k]
            if miss[k] > bit and e.kind not in ("hatch", "text", "point") and e.layer in lead:
                soft[why[k]] += miss[k]; state[(do == k) & ~ok] = 3; q = dp[(do == k) & ~ok]
                violet.append((round(float(miss[k]), 2), e.layer, e.handle, *np.round(np.r_[q.min(0), q.max(0)], 2).tolist(), why[k][:40]))
        elif miss[k] > bit:
            u = un[(e.layer, e.path[0] if e.path else "", e.color)]; u[0] += 1; u[1] += miss[k]; u[2].append((e.handle, round(float(miss[k]), 2), tuple(dp[(do == k) & ~ok].mean(0).round(2).tolist())))
            state[(do == k) & ~ok] = 2; q = dp[(do == k) & ~ok]; spots.append((round(float(miss[k]), 2), e.layer, e.handle, *np.round(np.r_[q.min(0), q.max(0)], 2).tolist()))
    model_only = []
    if say and os.environ.get("CLAY_SPOTS"):                       # CLAY_SPOTS=1: every unexplained line with its place (x0, y0, x1, y1 in sheet metres), then the walls that are only excused
        for r in sorted(spots, reverse=True)[:int(os.environ["CLAY_SPOTS"]) * 40]: print("      ", *r)
        for r in sorted(violet, reverse=True)[:int(os.environ["CLAY_SPOTS"]) * 40]: print("     %", *r)
    for k, p in enumerate(parts):
        n = mo == k; a, b = int(n.sum()), int((n & fine).sum())
        if (a - b) * 0.03 > 0.3:
            at = mp[n & ~fine]; at = at[np.linalg.norm(at - np.median(at, axis=0), axis=1).argmin()]
            model_only.append((f"{p.full} near ({at[0]:.1f}, {at[1]:.1f})" if not (p.inferred or any(fnmatch.fnmatch(p.full, q) or fnmatch.fnmatch(p.name, q) for q, t in extra)) else p.full, round((a - b) * 0.03, 1), round(1 - b / a, 2),
                               p.inferred or next((t for q, t in extra if fnmatch.fnmatch(p.full, q) or fnmatch.fnmatch(p.name, q)), None)))
    tot = len(dp) * 0.02
    rep = dict(name=name, drawn_m=round(tot), in_model_m=round(float(ok.sum()) * 0.02), left_out={k: (v[0], round(v[1], 1)) for k, v in lo.items()},
               unexplained={str(k): (v[0], round(float(v[1]), 2), v[2][:8]) for k, v in un.items()}, unexplained_m=round(sum(v[1] for v in un.values()), 2),
               model_m=round(len(mp) * 0.03), model_drawn_m=round(float(fine.sum()) * 0.03), model_only=model_only, excused_m=round(float(sum(soft.values())), 1))
    if say:
        print(f"== {name}: drawn lines {tot:.0f} m, in the model {rep['in_model_m']} m, unexplained {rep['unexplained_m']:.1f} m")
        for k, v in sorted(rep["unexplained"].items(), key=lambda t: -t[1][1])[:14]:
            print("   ? drawn, not in the model:", k, v)
        if soft: print(f"   % walls and concrete not in the model, only excused: {sum(soft.values()):.1f} m (violet){told}: " + "; ".join(f"{m:.1f} m {t[:90]}" for t, m in soft.most_common(6)))
        for x in sorted({x for x, _ in shift}):
            print(f"   ~ compared after moving: {x} ({sum(m for y, m in shift if y == x):.1f} m fit)")
        for k, v in rep["left_out"].items():
            print(f"   - left out: {k} ({v[0]} lines, {v[1]} m)")
        if view.near is not None and view.near < 50 and view.w[2] > 0.999:
            for h, c, r in swings(sheet, parts, view.near + float(view.o @ view.w) - 0.02, at=0, box=box, view=view)[:12]: print(f"   ! a leaf swings here on the plan, no door in the model: {h} at {c}, {r} m wide")
        for p, m, sh, w in sorted(model_only, key=lambda t: -t[1]):
            print(f"   {'+ inferred' if w else '! model edge, not drawn'}: {p}: {m} m ({sh:.0%}) {w or ''}")
    if out:
        c = look.Canvas(box, px)
        for k in range(len(es)):
            for q in ls[k]:
                c.line(q, (214, 214, 214), 1, closed=es[k].kind == "hatch" or es[k].closed)
        for st, col, r in ((0, (60, 160, 60), 1.6), (3, (170, 40, 200), 2.5), (2, (235, 0, 0), 4)):
            for p in dp[state == st]:
                c.dot(tuple(p), col, r)
        for lab, col, r in ((fine, (30, 60, 200), 1.0), (~fine, (255, 140, 0), 1.6)):
            for p in mp[lab]:
                c.dot(tuple(p), col, r)
        x, y = box[0], box[3]
        for j, (t, col) in enumerate((("drawn and in the model (blue or green)", (30, 90, 160)), ("drawn, not in the model, no reason", (235, 0, 0)),
                                      ("wall or concrete, only a written reason", (170, 40, 200)), ("other lines left out for a written reason", (150, 150, 150)), ("in the model, not on this sheet", (255, 140, 0)))):
            c.text((x + 14 / c.s, y - (24 + 20 * j) / c.s), t, col, 16)
        c.save(out)
    return rep


def shared(world, least=2e-3, skip=("plant", "glass", "water")):
    """parts that take up the same space, largest first: where their faces lie in one plane the render flickers or smears"""
    P = [p for p in world.parts if p.kind not in skip]; B = [np.array(p.solid.bounding_box()) for p in P]; out = []
    for i, a in enumerate(P):
        for j in range(i + 1, len(P)):
            if (B[i][:3] < B[j][3:]).all() and (B[j][:3] < B[i][3:]).all():
                v = (a.solid ^ P[j].solid).volume()
                if v > least:
                    out.append((v, a.full, P[j].full))
    return sorted(out, reverse=True)


def skins(world, thick=5e-4):
    """loose pieces thinner than half a millimetre, left where two cuts meet: they render as black patches -> [(part, place, size)]"""
    out = []
    for p in world.parts:
        for c in p.solid.decompose():
            if c.surface_area() > 1e-3 and 2 * c.volume() / c.surface_area() < thick: b = np.array(c.bounding_box()); out.append((p.full, tuple(np.round((b[:3] + b[3:]) / 2, 2).tolist()), tuple(np.round(b[3:] - b[:3], 3).tolist())))
    return out


def steps(world, kinds=("wall", "slab"), least=5e-4, most=0.012, tall=0.3):
    """hairline steps in walls: upright strips a few mm wide; they show as stray lines on a plain face -> {part: [(place, width in mm, height)]}"""
    from .world import mesh
    out = {}
    for p in world.parts:
        if p.kind not in kinds: continue
        v, f = mesh(p.solid); q = v[f]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); l = np.linalg.norm(n, axis=1); d = np.ptp(q, axis=1); w = np.hypot(d[:, 0], d[:, 1])
        for i in np.nonzero((np.abs(n[:, 2]) < 0.1 * l) & (w > least) & (w < most) & (d[:, 2] > tall))[0]:
            k = tuple(np.round(q[i].mean(0), 1).tolist())
            if k not in [r[0] for r in out.setdefault(p.full, [])]: out[p.full].append((k, round(float(w[i]) * 1000, 1), round(float(d[i, 2]), 2)))
    return out


def fins(world, kinds=("wall", "slab", "roof", "ground", "paving", "stair"), most=0.012, long=0.3, every=0.9):
    """walls a few mm thick that hang on a real one, left where two outlines miss each other by a hair: they stand up as a false wall or a black line -> [(part, place, thickness in mm, length)]"""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = []
    for p in world.parts:
        if p.kind not in kinds: continue
        b = p.solid.bounding_box(); n = max(1, int(np.ceil((b[5] - b[2]) / every))); seen = []
        for z in b[2] + (b[5] - b[2]) * (np.arange(n) + .5) / n:
            q = [Polygon(c) for c in p.solid.slice(float(z)).to_polygons() if len(c) > 2]; full = unary_union([g.buffer(0) for g in q if g.exterior.is_ccw]) - unary_union([g.buffer(0) for g in q if not g.exterior.is_ccw])
            thin = full - full.buffer(-most / 2, join_style=2).buffer(most / 2 + 1e-4, join_style=2)
            for g in getattr(thin, "geoms", [thin]):
                if g.length / 2 < long or 2 * g.area / g.length < 3e-4: continue
                c = g.representative_point(); k = (round(2000 * g.area / g.length), round(g.length / 2, 1))
                if k not in seen: seen.append(k); out.append((p.full, (round(c.x, 2), round(c.y, 2), round(float(z), 2)), round(2000 * g.area / g.length, 1), round(g.length / 2, 2)))
    return out


def buried(world, reach=0.15, kinds=("glass", "door"), earth=("ground", "paving"), share=0.3):
    """windows and doors that stand against earth or another solid ground: every pane is moved `reach` to both sides and must meet air there -> [(part, place, side)]"""
    E = [p for p in world.parts if p.kind in earth and p.group == "site"]; B = [np.array(p.solid.bounding_box()) for p in E]; out = []
    for p in world.parts:
        if p.kind not in kinds:
            continue
        for c in p.solid.decompose():
            b = np.array(c.bounding_box()); d = b[3:] - b[:3]; v = c.volume()
            if v < 1e-4 or d[2] < 0.25: continue
            k = [e for e, q in zip(E, B) if (q[:3] < b[3:] + reach).all() and (b[:3] - reach < q[3:]).all()]
            if not k: continue
            ax = int(np.argmin(d[:2])) if min(d[:2]) < 0.3 * max(d[:2]) else None; ways = [np.eye(3)[ax] * s for s in (1, -1)] if ax is not None else [np.array(w) / 2 ** .5 for w in ((1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0))]
            bad = [w for w in ways if sum((c.translate(tuple(w * reach)) ^ e.solid).volume() for e in k) > share * v]
            if len(bad) and (ax is not None or len(bad) >= 2): out.append((p.full, tuple(np.round((b[:3] + b[3:]) / 2, 2).tolist()), [k[0].name]))
    return out


def flooded(world, over=0.06, least=0.4):
    """earth inside a building: places where earth stands on a floor that has a ceiling over it (a pit or a room that nobody dug out) -> [(floor, area, place)]"""
    from . import solid as S
    E = [p for p in world.parts if p.group == "site" and p.kind in ("ground", "paving")]; F = [p for p in world.parts if p.group != "site" and p.kind == "slab"]; out = []
    B = [np.array(p.solid.bounding_box()) for p in F]
    for p, b in zip(F, B):
        near = [e.solid for e in E if (np.array(e.solid.bounding_box())[:3] < b[3:] + over).all() and (np.array(e.solid.bounding_box())[3:] > b[:3]).all()]
        if not near: continue
        roof = [q.solid for q in world.parts if q.group != "site" and q.kind in ("slab", "roof") and q is not p]
        m = S.union(near) ^ (p.solid.translate((0, 0, over)) - p.solid)
        for c in m.decompose():
            q = np.array(c.bounding_box()); a = c.volume() / over
            if a < least or min(q[3:5] - q[:2]) < 0.3: continue
            pin = S.prism(__import__("shapely").geometry.box(*(q[:2] * .5 + q[3:5] * .5 - .05), *(q[:2] * .5 + q[3:5] * .5 + .05)), q[5] + .5, q[5] + 90)
            if any(not (r ^ pin).is_empty() for r in roof): out.append((p.full, round(a, 2), tuple(np.round((q[:3] + q[3:]) / 2, 2).tolist())))
    return out


def height(world, x, y, zmax=1000.0, skip=("plant", "guard", "water", "garden")):
    """the top of the model at a point"""
    if not hasattr(world, "_top"):
        ms = [mesh(p.solid) for p in world.parts if p.kind not in skip]
        n, V, F = 0, [], []
        for v, f in ms:
            V.append(v); F.append(f + n); n += len(v)
        world._top = Rays(np.vstack(V), np.vstack(F))
    f, z = world._top.hit(np.array([[x, y, zmax]], float), np.array([[0, 0, -1.0]]))
    return float(zmax - z[0]) if f[0] >= 0 else None


MARK = r"(?:%%p|±|[+\-])\s*\d+[.,]\d\d"
number = lambda t: float(re.sub(r"\s", "", re.search(r"[+\-]?\s*\d+[.,]\d\d", t).group()).replace(",", "."))      # words may follow: "-0.90 (finished level)"


def marks_side(sheet, parts, view, tol=.04, pattern=MARK):
    """every level written on a section or facade must lie on a level edge of the model -> [(sheet, text, model level, ok)]"""
    P, _, seg, E = edges(parts, view); Z = np.unique(np.round([(a[1] + b[1]) / 2 for a, b, _ in E if abs(a[1] - b[1]) < 1e-3], 3)); out = []
    for t in sorted({e.text.strip() for e in sheet.ents(kind="text") if re.fullmatch(pattern, e.text.strip())}):
        z = float(Z[np.abs(Z - number(t)).argmin()]); out.append((sheet.name, t, round(z, 2), abs(z - number(t)) <= tol))
    return out


def slots(world, least=.02, most=.9, reach=3.0, tall=1.8, skip=()):
    """open slots over doors: from the middle of every door head straight up there may be no air before the next floor -> [(part, place of the slot, its height)]. A gap higher than `most` is meant to
    be open (a wall that ends in a gallery); skip: words in the names of doors that end in the open (cabins). A leaf that stands open in the room has a jamb on one side only and is passed over"""
    from shapely.geometry import box as sbox, Polygon
    P = [(p, np.array(p.solid.bounding_box())) for p in world.parts]; out = []
    for p, _ in P:
        if p.kind != "door" or any(k in p.name for k in skip): continue
        for c in p.solid.decompose():
            b = np.array(c.bounding_box()); d = b[3:] - b[:3]
            if d[2] < tall or min(d[:2]) < .005: continue
            x, y = (b[:2] + b[3:5]) / 2; top = float(b[5]); cut = c.slice(float(b[2] + d[2] / 2)).to_polygons()
            if not cut: continue
            q = np.array(Polygon(max(cut, key=len)).minimum_rotated_rectangle.exterior.coords)[:4]; q = q if np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[2] - q[1]) else np.roll(q, -1, 0)
            e0, e1 = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2; u = (e1 - e0) / max(np.linalg.norm(e1 - e0), 1e-9) * .12; zm = float(b[2] + d[2] / 2)
            jamb = lambda s: any((o.solid ^ S.prism(sbox(s[0] - .03, s[1] - .03, s[0] + .03, s[1] + .03), zm - .03, zm + .03)).volume() > 1e-7 for o, e in P if o is not p and (e[:2] < s + .03).all() and (e[3:5] > s - .03).all() and e[2] < zm < e[5])
            if not (jamb(e0 - u) and jamb(e1 + u)): continue
            col = S.prism(sbox(x - .02, y - .02, x + .02, y + .02), top + .001, top + reach)
            iv = sorted((*np.array(k.bounding_box())[[2, 5]], o.kind) for o, e in P if o is not p and (e[:2] < (x + .02, y + .02)).all() and (e[3:5] > (x - .02, y - .02)).all() and e[5] > top and e[2] < top + reach for q in [o.solid ^ col] if q.volume() > 1e-7 for k in q.decompose())
            for lo, hi, kind in iv:
                if least < lo - top <= most: out.append((p.full, tuple(np.round((x, y, top), 2).tolist()), round(float(lo - top), 2)))
                if lo - top > most or kind in ("slab", "roof", "ground", "paving"): break
                top = max(top, hi)
    return out


def swings(sheet, parts, level, layer=".*", at=1.0, r=(.4, 1.4), kinds=("door", "glass", "frame"), box=None, view=None, skip=r"(?i).*(merd|stair|araba|vehic|b[oö]rd[uü]r|tefr|mobil|furn|vitr).*"):
    """every door leaf that swings on a plan needs a door in the model: quarter circles are leaves, also those drawn as part of a polyline; at `level` + `at` a part of these kinds must fill the closed leaf (one of the two straight
    sides of the quarter circle; 70 degrees and more count) -> [(handle, hinge, width)] of the swings without a door. A line check does not see a forgotten door: its lines are few and look like furniture.
    view: where the sheet does not lie straight over the model (compare calls this for every plan); skip: layers whose arcs are no doors (walking lines of stairs, cars, kerbs, shower trays)"""
    from shapely.geometry import LineString, Polygon, Point
    from shapely.ops import unary_union
    from .sheet import arcs
    z = level + at; put = (lambda c: view(np.c_[c, np.full(len(c), z)])[:, :2]) if view else (lambda c: c)
    g = [Polygon(put(c)).buffer(0) for p in parts if p.kind in kinds for bb in [p.solid.bounding_box()] for y in (z, z - .9) if bb[2] < y < bb[5] for c in p.solid.slice(y).to_polygons() if len(c) > 2]          # some plans are cut over the door heads
    D = unary_union(g).buffer(.17); out = []          # the leaf is drawn on the face of the wall, the door may stand in its middle
    for e in arcs(sheet, sheet.ents(kind=["arc", "poly"], layer=layer, **({"box": box} if box else {})), *r):
        if re.fullmatch(skip, e.layer): continue
        q = sheet.pts(e); a, m, b = q[0], q[len(q) // 2], q[-1]; k = np.array([m - a, b - a]) * 2
        if abs(np.linalg.det(k)) < 1e-9: continue
        c = np.linalg.solve(k, [m @ m - a @ a, b @ b - a @ a]); w = np.linalg.norm(a - c)
        if not r[0] <= w <= r[1] or not 1.14 < np.linalg.norm(b - a) / w < 2 ** .5 + .12: continue
        ends = [a, b]                                      # a leaf drawn open by only 70 to 85 degrees: the closed leaf may lie a quarter turn from either end
        if np.linalg.norm(b - a) / w < 2 ** .5 - .12: s = np.sign(np.linalg.det([a - c, b - c])); ends += [c + s * np.array([-(a - c)[1], (a - c)[0]]), c - s * np.array([-(b - c)[1], (b - c)[0]])]
        near = D.buffer(-.12).intersection(Polygon([c, *q]).buffer(.15))                            # a leaf built half open fills neither side: one piece from the hinge outwards will do as well
        if any(D.intersection(l).length > .7 * l.length for l in (LineString([c, v]) for v in ends)) or any(n.distance(Point(c)) < .3 * w and max(np.linalg.norm(np.array(v) - c) for v in n.exterior.coords) > .7 * w for n in getattr(near, "geoms", [near]) if n.geom_type == "Polygon" and not n.is_empty): continue
        out.append((e.handle, tuple(np.round(c, 2).tolist()), round(float(w), 2), c, (m - c) / w))

    def leaf(c, w):          # a straight line from the hinge, as long as the arc is wide
        for e in sheet.ents(kind=["line", "poly"], box=(*(c - w), *(c + w))):
            q = sheet.pts(e); l = np.linalg.norm(np.diff(q, axis=0), axis=1); near = np.minimum(np.linalg.norm(q[:-1] - c, axis=1), np.linalg.norm(q[1:] - c, axis=1)) < .07
            if (near & (l > .8 * w) & (l < 1.15 * w)).any(): return True
        return False
    corner = lambda t: any(o is not t and np.linalg.norm(o[3] - t[3]) < .02 and .02 < abs(o[2] - t[2]) < .3 and o[4] @ t[4] > .98 for o in out) and not leaf(t[3], t[2])          # two arcs round one centre and no leaf: the rounded corner of a wall or parapet
    return [t[:3] for t in out if not corner(t)]


def marks_plan(sheet, parts, symbols, reach=1.0, tol=.04, pattern=MARK, near=(0, .15, .3, .5), lid=None):
    """every level written on a plan against the top of the model at the middle of its mark. symbols: the drawn mark circles.
    lid: level where the parts were cut; the cut face is no floor, else every wall under it would confirm a mark written near that level"""
    from .world import World
    w = World(); w.parts = list(parts); C = [(sheet.pts(e).min(0) + sheet.pts(e).max(0)) / 2 for e in symbols]; out = []
    for e in sheet.ents(kind="text"):
        t = e.text.strip()
        if re.fullmatch(pattern, t) and C:
            p = sheet.pts(e)[0]; c2 = [c for c in sorted(C, key=lambda q: np.hypot(*(q - p)))[:2] if np.hypot(*(c - p)) <= reach]      # a text may stand nearer to the next mark than to its own
            if not c2:
                continue
            zs = [z for c in c2 for r in near for a in np.arange(0, 6.28, .785) for z in [height(w, c[0] + r * np.cos(a), c[1] + r * np.sin(a))] if z is not None and (lid is None or abs(z - lid) > .005)]
            z = min(zs, key=lambda z: abs(z - number(t)), default=None); out.append((sheet.name, t, None if z is None else round(z, 2), z is not None and abs(z - number(t)) <= tol))
    return out
