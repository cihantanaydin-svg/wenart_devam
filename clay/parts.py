"""Building parts made from drawn lines: windows, doors, stairs. Metres."""
from __future__ import annotations
import numpy as np
import shapely
from shapely.geometry import Polygon, LineString, Point, box
from shapely.ops import unary_union, polygonize
from . import solid as S


def window(p, q, z0, z1, panes=1, rows=(), depth=0.07, bar=0.06, mullion=0.05, glass=0.02):
    """a glazed opening along the drawn glass line p-q, from sill z0 to head z1: frame, upright bars, glass.
    rows: heights of cross bars. Returns (frame, glass)"""
    p, q = np.asarray(p[:2], float), np.asarray(q[:2], float)
    L = np.linalg.norm(q - p); u = (q - p) / L; n = np.array([-u[1], u[0]])
    at = lambda s, z: (*(p + u * s), z)
    up = (*n, 0)
    b = [S.bar(at(0, z0 + bar / 2), at(L, z0 + bar / 2), depth, bar), S.bar(at(0, z1 - bar / 2), at(L, z1 - bar / 2), depth, bar)]
    for s in (bar / 2, L - bar / 2):
        b.append(S.bar(at(s, z0), at(s, z1), depth, bar, up=(*u, 0)))
    for k in range(1, panes):
        b.append(S.bar(at(L * k / panes, z0), at(L * k / panes, z1), depth, mullion, up=(*u, 0)))
    for z in rows:
        b.append(S.bar(at(0, z), at(L, z), depth, mullion))
    g = S.prism(Polygon([p + n * glass / 2, q + n * glass / 2, q - n * glass / 2, p - n * glass / 2]), z0 + 0.01, z1 - 0.01)
    return S.union(b), g


def door(p, q, z0, z1, thick=0.05, frame=0.05, depth=0.12):
    """a closed door leaf with its frame, along p-q"""
    p, q = np.asarray(p[:2], float), np.asarray(q[:2], float)
    L = np.linalg.norm(q - p); u = (q - p) / L; n = np.array([-u[1], u[0]])
    at = lambda s, z: (*(p + u * s), z)
    fr = [S.bar(at(s, z0), at(s, z1), depth, frame, up=(*u, 0)) for s in (frame / 2, L - frame / 2)] + [S.bar(at(0, z1 - frame / 2), at(L, z1 - frame / 2), depth, frame)]
    a, b = p + u * frame, q - u * frame
    leaf = S.prism(Polygon([a + n * thick / 2, b + n * thick / 2, b - n * thick / 2, a - n * thick / 2]), z0 + 0.005, z1 - frame)
    return S.union(fr + [leaf])


def through(walls, p, q, reach=0.5):
    """the opening outline p-q cut through the wall it lies on or beside (a door drawn on a wall that was never cut)"""
    p, q = np.asarray(p[:2], float), np.asarray(q[:2], float)
    u = (q - p) / np.linalg.norm(q - p); n = np.array([-u[1], u[0]]) * reach
    g = Polygon([p + n, q + n, q - n, p - n]).intersection(unary_union(walls))
    best = [a for a in S.polys(g) if a.distance(LineString([p, q])) < 0.03]
    if not best:
        raise ValueError(f"no wall beside the opening {p.round(2)} - {q.round(2)}")
    return max(best, key=lambda a: a.area)


def door_symbol(leaf, arc):
    """a door symbol (leaf outline drawn open + swing arc) -> (p, q) the opening on the wall face, hinge side first"""
    leaf, arc = np.asarray(leaf, float), np.asarray(arc, float)
    a, b = arc[0], arc[-1]                                      # the arc runs from the leaf tip to the closed position
    L = Polygon(leaf)
    tip, shut = (a, b) if L.distance(Point(a)) < L.distance(Point(b)) else (b, a)
    c = leaf[:4]; far = max(range(4), key=lambda i: np.linalg.norm(c[i] - tip))
    u = shut - c[far]                                           # along the wall face, from the outer hinge corner
    h = max((k for k in c if abs(np.dot(k - shut, (tip - shut) - u * np.dot(tip - shut, u) / np.dot(u, u))) < 0.02 * np.linalg.norm(tip - shut)),
            key=lambda k: np.linalg.norm(k - shut), default=c[far])
    return h, shut


def pairs(lines, apart=0.05):
    """glass drawn as two close parallel lines -> one centre line per window"""
    ls = [np.asarray(l.coords if hasattr(l, "coords") else l, float)[[0, -1]] for l in lines]
    out, used = [], set()
    for i, a in enumerate(ls):
        if i in used:
            continue
        for j in range(i + 1, len(ls)):
            b = ls[j]
            if j in used:
                continue
            b = b if np.linalg.norm(a[0] - b[0]) < np.linalg.norm(a[0] - b[1]) else b[::-1]
            if np.linalg.norm(a[0] - b[0]) < apart and np.linalg.norm(a[1] - b[1]) < apart:
                used.add(j); a = (a + b) / 2
                break
        out.append(a)
    return out


def treads(region, nosings, walk):
    """the tread outlines of a stair in climbing order: the stair's outline cut by its nosing lines, ordered along the walking line"""
    ls = []
    for l in nosings:
        c = np.asarray(l.coords if hasattr(l, "coords") else l, float)
        u = (c[-1] - c[0]) / np.linalg.norm(c[-1] - c[0])
        far = LineString([c[0] - u * 0.35, c[-1] + u * 0.35]).intersection(region)     # a line that a cut symbol shortened runs on to the edge
        if far.is_empty or far.length < 0.05:              # the first and last riser lie on the edge of the area
            continue
        m = Point((c[0] + c[-1]) / 2)
        q = np.asarray(min(getattr(far, "geoms", [far]), key=lambda g: g.distance(m)).coords)
        ls.append(LineString([q[0] - u * 0.01, q[-1] + u * 0.01]))
    rings = [LineString(r.coords) for p in S.polys(region) for r in [p.exterior] + list(p.interiors)]
    fs = [f for f in polygonize(unary_union(rings + ls)) if region.buffer(1e-6).contains(f.representative_point()) and f.area > 0.002]
    w = walk if hasattr(walk, "coords") else LineString(walk)
    key = []
    for f in fs:
        i = f.intersection(w)
        key.append(w.project(i.centroid) if not i.is_empty and i.length > 1e-6 else None)
    main = sorted((k, i) for i, k in enumerate(key) if k is not None)
    out = [fs[i] for _, i in main]
    for f, k in zip(fs, key):                       # slivers that the walking line misses join their longest neighbour
        if k is None:
            j = max(range(len(out)), key=lambda j: out[j].buffer(0.002).intersection(f).area)
            out[j] = unary_union([out[j], f])
    return out


def risers(lines, walk, merge=0.06):
    """the riser (nosing) lines of a drawn stair in climbing order: the lines that cross the walking line; a second line close
    behind the first one is the riser face under the nosing and is dropped"""
    w = walk if hasattr(walk, "coords") else LineString(walk)
    k = []
    for l in lines:
        l = l if hasattr(l, "coords") else LineString(l)
        x = l.intersection(w)
        if not x.is_empty and l.length > 0.4:
            k.append((w.project(x.centroid), l))
    k.sort(key=lambda t: t[0]); out = []
    for d, l in k:
        if not out or d - out[-1][0] > merge:
            out.append((d, l))
    return [l for _, l in out]


def drape(line, width, zf, h=0.01, step=0.5, base=0.03):
    """a strip lying on a sloped surface (bay lines, kerbs): h above it, base below it"""
    l = LineString(line); n = max(1, int(np.ceil(l.length / step)))
    out = []
    for k in range(n):
        a, b = (np.asarray(l.interpolate(l.length * t / n).coords[0]) for t in (k, k + 1))
        u = (b - a) / np.linalg.norm(b - a); w = np.array([-u[1], u[0]]) * width / 2
        q = [a + w, b + w, b - w, a - w]
        out.append(S.M.hull_points(np.array([(*p, zf(*p) + d) for p in q for d in (h, -base)])))
    return S.union(out)


def openings(walls, z0, z1, holes, grid=0.004):
    """walls raised from z0 to z1 with openings. holes: [(outline, sill, head)] in absolute heights, or (outline, solid) for an opening of any shape;
    an outline that lies in a drawn gap gets its lintel (and sill) closed by the wall. grid: corners are rounded to it; for walls out of square take 1e-4, else a long face
    tilts by a hair against slab and beam in the same plane and shows as a faint line"""
    g = unary_union([*S.polys(walls)] + [h[0].buffer(0.001, join_style=2) for h in holes])
    g = g.buffer(0.013, join_style=2).buffer(-0.013, join_style=2).simplify(0.003)   # hairline slits and steps between wall and column lines
    g = shapely.set_precision(g, grid)
    return S.cut(S.prism(g, z0, z1), *[h[1] if len(h) == 2 else S.prism(_across(h[0]).buffer(0.002, join_style=2), h[1], h[2]) for h in holes])


def _across(g, d=0.006):
    """an opening made a little deeper than its wall, so that no skin of the smoothed wall outline stays in front of it"""
    c = np.asarray(g.minimum_rotated_rectangle.exterior.coords); a, b = c[1] - c[0], c[2] - c[1]; n = a if np.linalg.norm(a) < np.linalg.norm(b) else b; n = n / np.linalg.norm(n) * d
    return unary_union([g, shapely.transform(g, lambda p: p + n), shapely.transform(g, lambda p: p - n)])


def wall_along(line, width, zlo, ztop, step=0.5):
    """a wall over a plan strip whose top follows ztop(x, y); zlo a level. line: a polygon or a path with a width"""
    if hasattr(line, "geom_type") and "Polygon" in line.geom_type:
        return S.tin(line, ztop, zlo, step=step)
    return S.tin(S.band(line, width / 2, width / 2), ztop, zlo, step=step)


def joinery(lines, rect, bar=0.055, single=0.02):
    """window or door exactly as a facade draws it: the drawn lines cut the opening `rect` (u0, z0, u1, z1) into fields;
    narrow fields are frame, wide ones glass, and a single line between two panes is a glazing bar. Returns (frame outline, glass outline)"""
    from .sheet import noded
    R = box(*rect); ls = [l.intersection(R.buffer(1e-3)) for l in lines]; ls = [q for l in ls for q in getattr(l, "geoms", [l]) if q.length > 1e-3 and q.geom_type == "LineString"]
    fs = [f for f in polygonize(unary_union(noded(ls + [LineString(R.exterior.coords)], 0.004))) if f.area > 1e-6]
    solid = [f for f in fs if 2 * f.area / f.length < bar or f.buffer(-bar / 2 * 0.98).is_empty]; glass = [f for f in fs if f not in solid]
    bars = [l.buffer(single / 2, cap_style=2) for i, a in enumerate(glass) for b in glass[i + 1:] for l in getattr(a.intersection(b), "geoms", [a.intersection(b)]) if l.geom_type == "LineString" and l.length > 0.02]
    fr = unary_union([f.buffer(1e-4, join_style=2) for f in solid] + bars) & R
    return fr, R - fr


def fields(outline, lines, bar=0.062, step=0.012):
    """frame, sash and glass of an opening of any shape: the drawn lines cut the outline into fields, wide ones are glass. Narrow ones that touch each other
    get a small step in depth, so that every drawn profile line is an edge. Give all lines of the window, the short strokes too: without them two panes run together.
    Returns ([(field, depth step)], glass outline)"""
    from .sheet import noded
    ls = [l.intersection(outline.buffer(2e-3)) for l in lines]; ls = [q for l in ls for q in getattr(l, "geoms", [l]) if q.geom_type == "LineString" and q.length > 1e-3]
    fs = [f for f in polygonize(unary_union(noded(ls + [LineString(outline.exterior.coords)], 0.004))) if f.area > 1e-6]
    glass = unary_union([f for f in fs if not f.buffer(-bar / 2 * 0.98).is_empty and 2 * f.area / f.length >= bar]); slim = sorted((f for f in fs if f.intersection(glass).area < 0.5 * f.area), key=lambda f: -f.length); lv = []
    for i, f in enumerate(slim):                                # neighbours never share a depth
        near = {lv[j] for j in range(i) if f.buffer(1e-4).intersection(slim[j]).area > 1e-6 and f.buffer(1e-4).intersection(slim[j]).length > 0.04}; lv.append(next(k for k in range(9) if k not in near))
    rest = outline - glass - unary_union(slim); out = [(f, k * step) for f, k in zip(slim, lv)]
    return out + ([(rest, 0.0)] if rest.area > 1e-5 else []), glass


def leaves(u0, u1, z0, z1, n=2, frame=0.05, sash=0.03, step=0.012, sill=True):
    """a glazed door or window of n equal leaves: frame round everything, a sash in each leaf. Same result as `fields`"""
    c = np.linspace(u0, u1, n + 1); R = box(u0, z0, u1, z1); inner = [box(a + (frame if k == 0 else frame / 2), z0 + (frame if sill else 0), b - (frame if k == n - 1 else frame / 2), z1 - frame) for k, (a, b) in enumerate(zip(c[:-1], c[1:]))]
    g = [i.buffer(-sash, join_style=2) for i in inner]; return [(R - unary_union(inner), 0.0)] + [(i - q, step) for i, q in zip(inner, g)], unary_union(g)


def casement(w, z0, z1, cols, frame=0.05, sash=0.025, light=0.35, transom=0.05, step=0.012, sill=True):
    """a window as permit facades draw it, from its division. cols: fields from left to right as (kind, share of the width): "f" fixed pane, "s" sash with a
    top light above it, "o" sash over the full height. light: height of the top light with its frames. Same result as `fields`, in (s, z) with s from 0 to w"""
    t = sum(c[1] for c in cols); x = np.r_[0, np.cumsum([c[1] for c in cols])] / t * w; R = box(0, z0, w, z1); gl, sa = [], []; b0 = z0 + (frame if sill else 0)
    for k, (kind, _) in enumerate(cols):
        a, b = x[k] + (frame if k == 0 else frame / 2), x[k + 1] - (frame if k == len(cols) - 1 else frame / 2); top = z1 - frame
        if kind == "s":
            gl.append(box(a, top - light + frame, b, top)); top = top - light + frame - transom
        if kind in "so":
            q = box(a, b0, b, top); n = q.buffer(-sash, join_style=2); sa.append((q - n, step)); gl.append(n)
        else:
            gl.append(box(a, b0, b, top))
    g = unary_union(gl); return [(R - g - unary_union([f for f, _ in sa]), 0.0)] + sa, g


def set_in(p, q, parts, glass, depth=0.03, pane=0.012):
    """frame fields and glass from `casement` / `fields` / `leaves` put upright into the plan along the line p-q (the middle of the drawn window block; left to right as
    seen from outside) -> (frame solid, glass solid)"""
    p, q = np.asarray(p[:2], float), np.asarray(q[:2], float); u = (q - p) / np.linalg.norm(q - p); up = lambda g, d0, d1: S.upright(g, u, d0, d1, o=p)
    return S.union([up(f, -depth + s, depth - s) for f, s in parts]), up(glass, -pane, pane)


def doors(items, F, h=2.10, frame=0.05, fields=((.097, .806), (.945, 1.868)), deep=0.01):
    """closed inner doors in drawn openings [(outline, width, ...)]: frame, leaf and raised fields. deep: how far the fields stand out (from 0.02 on their outline is drawn at any distance)"""
    out = []
    for g, w, *_ in items:
        c = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; e = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]; k = 0 if abs(e[0] - w) < .02 else 1
        a, b = c[k], c[k + 1]; n = c[(k + 2) % 4] - b; t = np.linalg.norm(n); n = n / t; u = (b - a) / w; m = (a + b) / 2 + n * t / 2; W = w / 2
        q = lambda s0, s1, d: Polygon([m + u * s + n * r for s, r in ((s0, -d), (s1, -d), (s1, d), (s0, d))])
        out += [S.prism(q(-W, -W + frame, t / 2 + .01), F, F + h), S.prism(q(W - frame, W, t / 2 + .01), F, F + h), S.prism(q(-W, W, t / 2 + .01), F + h - frame, F + h), S.prism(q(-W + frame, W - frame, .02), F + .005, F + h - frame)]
        out += [S.prism(q(-W + .20, W - .20, .02 + deep), F + z0, F + z1) for z0, z1 in fields if W > .3]
    return S.union(out)


def traced(lines, thick=0.012, slim=0.045):
    """the outline of an ornament from its drawn lines: narrow closed fields are bars, a single line is a thin rod or ring"""
    from .sheet import noded
    ls = noded(lines, 0.0015); u = unary_union(ls); fs = [f for f in polygonize(u) if f.area > 1e-6]
    solid = [f.buffer(1e-4, join_style=2) for f in fs if f.buffer(-slim / 2 * 0.98).is_empty and 2 * f.area / f.length < slim]; edge = unary_union([f.exterior for f in solid]).buffer(1e-3) if solid else Point(1e9, 0)
    rod = [l.difference(edge) for l in ls]; rod = [q for l in rod for q in getattr(l, "geoms", [l]) if q.length > 1e-3]
    return unary_union(solid + [q.buffer(thick / 2, quad_segs=1) for q in rod]).buffer(1e-3, quad_segs=1).buffer(-1e-3, quad_segs=1)


def pane(u0, u1, z0, z1, cuts=(), bar=0.05):
    """frame with one or more panes: (frame outline, glass outline) in (u, z); cuts: middles of the uprights"""
    c = [u0, *cuts, u1]; g = unary_union([box(a + (bar if i == 0 else bar / 2), z0 + bar, b - (bar if i == len(c) - 2 else bar / 2), z1 - bar) for i, (a, b) in enumerate(zip(c[:-1], c[1:]))])
    return box(u0, z0, u1, z1) - g, g


def surround(rect, width, sides="lrtb"):
    """the band round an opening (söve), as an outline on the facade"""
    u0, z0, u1, z1 = rect; g = box(u0 - (width if "l" in sides else 0), z0 - (width if "b" in sides else 0), u1 + (width if "r" in sides else 0), z1 + (width if "t" in sides else 0))
    return g - box(*rect)


def bars(lines, lo=0.03, hi=0.125, least=0.08, join=0.06, run=0.0):
    """timbers (posts, ties, braces, rafters) drawn as pairs of parallel lines: the outline between each pair, where both lines run side by side.
    Closed shapes are not needed, so a tie that ends open at a wall is found too, and the triangle beside a brace stays open.
    A level line bounds a timber on one side only (rafter, gap, tie): lines that start and end together belong together. join: level timbers that end this close to a post run into it;
    run: posts and braces are made longer by this at both ends, so that they meet (cut the rest off at floor and roof)"""
    L = [np.asarray(l.coords if hasattr(l, "coords") else l, float)[[0, -1]] for l in lines]; L = [l for l in L if np.linalg.norm(l[1] - l[0]) > least]; out = []; flat = []
    for i, a in enumerate(L):
        d = np.linalg.norm(a[1] - a[0]); u = (a[1] - a[0]) / d; n = np.array([-u[1], u[0]])
        for j, b in enumerate(L[i + 1:], i + 1):
            v = (b[1] - b[0]) / np.linalg.norm(b[1] - b[0])
            if abs(v[0] * u[1] - v[1] * u[0]) > 0.02:
                continue
            h = float(((b - a[0]) @ n).mean())
            if not lo <= abs(h) <= hi:
                continue
            t = np.sort((b - a[0]) @ u); s0, s1 = max(0.0, t[0]), min(d, t[1])
            if s1 - s0 > least:
                q = Polygon([a[0] + u * s0, a[0] + u * s1, a[0] + u * s1 + n * h, a[0] + u * s0 + n * h])
                if abs(u[1]) < 0.01 and s1 - s0 > 0.3:
                    flat.append(((s1 - s0) / (max(d, t[1]) - min(0.0, t[0])), i, j, q))
                else:
                    out.append(Polygon([a[0] + u * (s0 - run), a[0] + u * (s1 + run), a[0] + u * (s1 + run) + n * h, a[0] + u * (s0 - run) + n * h]) if run else q)
    side = []                                                     # (line, above or below, from, to) already taken
    post = unary_union([q for q in out if q.bounds[3] - q.bounds[1] > 0.3])
    for _, i, j, q in sorted(flat, key=lambda f: -f[0]):
        x0, z0, x1, z1 = q.bounds; mine = [(k, L[k][0][1] < (z0 + z1) / 2) for k in (i, j)]
        if any(k == k2 and up != up2 and min(x1, b2) - max(x0, a2) > 0.05 for k, up in mine for k2, up2, a2, b2 in side):
            continue
        side += [(k, up, x0, x1) for k, up in mine]
        e = [x0 - join if post.intersects(box(x0 - join, z0, x0, z1)) else x0, x1 + join if post.intersects(box(x1, z0, x1 + join, z1)) else x1]; out.append(box(e[0], z0, e[1], z1))
    return unary_union([q.buffer(5e-4, join_style=2) for q in out])


def panelled(leaf, z0, z1, fields, edge=0.10, relief=0.01):
    """a door leaf from its outline on the plan, with raised fields on both sides. fields: [(from, to)] heights above z0"""
    c = np.asarray(leaf.minimum_rotated_rectangle.exterior.coords)[:4]; e = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]; k = int(np.argmax(e[:2]))
    a, b = c[k], c[k + 1]; u = (b - a) / e[k]; w = c[(k + 3) % 4] - a; t = w / np.linalg.norm(w)
    q = Polygon([a + u * edge - t * relief, b - u * edge - t * relief, b - u * edge + w + t * relief, a + u * edge + w + t * relief])
    return S.prism(leaf, z0, z1) + S.union([S.prism(q, z0 + f, z0 + g) for f, g in fields if z0 + g < z1])


def folded(risers, z0, rise, thick=0.15, end=None):
    """a stair whose underside is stepped like its top (a folded slab), as an outline in (u, z) for `solid.upright`. risers: u of every riser in climbing order (landings are
    simply longer gaps); the first tread lies at z0 + rise. end: where the last tread ends (default: at the last riser, the floor goes on there)"""
    r = list(map(float, risers)); d = 1 if r[-1] > r[0] else -1; out = []
    for k, u in enumerate(r):
        top = z0 + (k + 1) * rise; far = r[k + 1] + d * thick if k < len(r) - 1 else (end if end is not None else u + d * thick)
        out += [box(min(u, far), top - thick, max(u, far), top), box(min(u, u + d * thick), top - rise - (thick if k else 0), max(u, u + d * thick), top)]
    return unary_union(out)


def numbered(faces, labels, last=None):
    """stair treads named by the numbers written on them: faces of the drawn stair lines, labels [(point, number)] -> outlines in climbing order.
    Strips between a nosing line and the riser line behind it join the tread above. last: leave out this and higher numbers (they stand on the landing)"""
    T, C = {}, {}
    for p, n in labels:
        f = [q for q in faces if q.contains(Point(p))]
        if f and (last is None or n < last):
            f = min(f, key=lambda q: q.area); C.setdefault(n, []); C[n] += [f] if not any(f is g for g in C[n]) else []
    side = lambda f, n: sum(any(g is not f and f.buffer(.045).intersection(g).area > .04 * .25 for g in C.get(m, [])) for m in (n - 1, n + 1))      # a dimension text may be the same number: the step is the one beside its neighbours
    for n, fs in C.items():
        T[n] = max(fs, key=lambda f: (side(f, n), -abs(f.area - .3)))
    named = list(T.values())
    for f in faces:                                             # an arrow head or another small sign drawn inside a step is part of the step
        if f.area < .08 and not any(f is u for u in named):
            for n in T:
                if Polygon(T[n].exterior).buffer(1e-3).covers(f) or T[n].buffer(.002).intersection(f.exterior).length > .55 * f.exterior.length: T[n] = unary_union([T[n].buffer(1e-4), f.buffer(1e-4)]).buffer(-1e-4); break
    miss = [n for n in range(1, max(T) + 1) if n not in T]
    if miss:
        raise ValueError(f"no closed tread for the numbers {miss}")
    used = list(T.values())
    for f in faces:
        if any(f is u for u in used) or 2 * f.area / f.length > 0.05:
            continue
        near = [n for n in T if T[n].buffer(0.004).intersection(f).area > 0.25 * 0.004 * f.length / 2 * 0.5 and T[n].buffer(0.004).intersection(f).length > 0.4 * f.length / 2]
        if near:
            n = max(near); T[n] = unary_union([T[n].buffer(1e-4), f.buffer(1e-4)]).buffer(-1e-4)
    return [max(S.polys(T[n]), key=lambda q: q.area) for n in sorted(T)]


def walking(lines, end=0.08, tread=(0.18, 0.42), least=2):
    """the walking lines among the lines of a stair: they meet several risers in the middle, one tread apart. A riser meets the stringers and the walking
    line much further apart"""
    L = []
    for l in lines:
        if not any(l.equals_exact(m, 2e-3) or l.reverse().equals_exact(m, 2e-3) for m in L): L.append(l)
    bad = []
    for i, l in enumerate(L):
        n = []
        for j, m in enumerate(L):
            if i == j or m.length < 0.4 or l.distance(m) > 0.02:
                continue
            x = l.intersection(m); x = getattr(x, "geoms", [x])[0] if not x.is_empty else min((Point(l.coords[0]), Point(l.coords[-1])), key=m.distance)      # it may start at the first riser
            if x.geom_type == "Point" and end < m.project(x) < m.length - end: n.append(l.project(x))
        n = sorted(n); n = [a for k, a in enumerate(n) if k == 0 or a - n[k - 1] > 0.06]          # nosing and riser are one step
        if sum(tread[0] <= b - a <= tread[1] for a, b in zip(n[:-1], n[1:])) >= least: bad.append(l)
    return [i for i, l in enumerate(lines) if any(l.equals_exact(b, 2e-3) or l.reverse().equals_exact(b, 2e-3) for b in bad)]


def bridged(lines, others, most=0.6):
    """risers and strings that a break line interrupts: two strokes on one line whose facing ends both stand on slanting strokes -> (the missing pieces, the strokes of the break line)"""
    out, cut = [], []; L = [np.asarray(l.coords)[[0, -1]] for l in lines if len(l.coords) == 2 and l.length > 0.05]
    def slant(p, u):
        for i, o in enumerate(others):
            c = np.asarray(o.coords)[[0, -1]]; v = c[1] - c[0]; n = np.linalg.norm(v)
            if n > 0.3 and 0.17 < abs(float(v @ u)) / n < 0.985 and o.distance(Point(p)) < 0.02: return i + 1
    for i, a in enumerate(L):
        u = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0]); w = np.array([-u[1], u[0]])
        for b in L[i + 1:]:
            if np.abs((b - a[0]) @ w).max() > 0.004: continue
            s, t = np.sort((a - a[0]) @ u), np.sort((b - a[0]) @ u); lo, hi = (s[1], t[0]) if s[1] < t[0] else (t[1], s[0])
            if 0.003 < hi - lo < most:
                p, q = slant(a[0] + u * lo, u), slant(a[0] + u * hi, u)
                if p and q: out.append(LineString([a[0] + u * lo, a[0] + u * hi])); cut += [others[p - 1], others[q - 1]] if p != q else []
    return out, cut


def stair(sheet, area, last, layer="MERD.*", walls="DUVAR|KOLON", drop=(), extra=(), labels=(), tol=0.012, reach=0.0):
    """the treads of a drawn stair whose steps carry their numbers: the stair and wall lines round `area` close into faces, the numbers name them.
    last: number of risers (the last one is the floor above). extra: closing lines, labels: numbers the sheet forgot [(point, n)];
    walking lines are found and left out; drop: handles of break lines and other strokes; reach: open ends run on to the next line if it is this near"""
    from .sheet import noded, closings
    x0, y0, x1, y1 = area; big = (x0 - 1.5, y0 - 1.5, x1 + 1.5, y1 + 1.5)
    es = [e for e in sheet.ents(layer=layer, kind=["line", "poly", "arc"], box=area) if e.handle not in drop and not (e.kind == "arc" or e.kind == "poly" and not e.closed and len(e.pts) != 2)]
    own = [sheet.line(e) for e in es]; w = set(walking([l for l in own])); own = [l for i, l in enumerate(own) if i not in w]; add, cut = bridged(own, [sheet.line(e) for e in sheet.ents(kind=["line", "poly"], box=area) if len(e.pts) == 2]); own = [l for l in own if not any(l.equals_exact(c, 1e-6) or l.reverse().equals_exact(c, 1e-6) for c in cut)] + add
    ls = noded(own + [sheet.line(e) for e in sheet.ents(layer=walls, kind=["line", "poly"], box=big)] + [LineString(l) for l in extra], tol)
    fs = [f for f in polygonize(unary_union(ls + (closings(ls, reach, tol) if reach else []))) if f.area > 1e-4]
    import re
    n = [(sheet.pts(e)[0], int(e.text)) for e in sheet.ents(kind="text", box=area) if re.fullmatch(r"\d{1,2}", e.text.strip()) and int(e.text) <= last and not re.search("L[CÇ][UÜ]", e.layer)]
    T = numbered(fs, n + list(labels), last=last); one = [(i + 1, j + 1) for i in range(len(T)) for j in range(i + 1, len(T)) if T[i].intersection(T[j]).area > .02]
    if one: raise ValueError(f"{sheet.name}: the steps {one} are one piece: a riser between them is open or ends short (see reach, extra)")
    U = unary_union([t.buffer(2e-3) for t in T])
    for f in fs:                                               # a piece of a step that carries no number is a hole in the stair: say so
        r = f - U; touch = [t for t in T if t.buffer(4e-3).intersection(f.exterior).length > .10]
        if r.area > .02 and len(touch) and f.area < .5 and 2 * f.area / f.length > .06 and any(f.equals_exact(g, 1e-6) for g in fs if g.buffer(1e-3).within(unary_union(T).convex_hull.buffer(.02))):
            print(f"  ? {sheet.name}: a piece of {f.area:.2f} m2 beside the steps has no number, at ({f.centroid.x:.2f}, {f.centroid.y:.2f})")
    return T


def _edge(a, b):
    """the edge of outline a that lies against b: (end, end, direction into b)"""
    l = a.simplify(0.002).exterior; c = np.asarray(l.coords); e = [LineString(c[i:i + 2]) for i in range(len(c) - 1)]; e = max(e, key=lambda q: q.intersection(b.buffer(0.02)).length); p, q = np.asarray(e.coords); u = (q - p) / np.linalg.norm(q - p); n = np.array([-u[1], u[0]]); m = (p + q) / 2
    return p, q, n if b.distance(Point(m + n * 0.05)) < b.distance(Point(m - n * 0.05)) or a.contains(Point(m - n * 0.05)) else -n


def flight(treads, z0, rise, waist=0.15, base=None, landing=0.15, above=0.0, screw=True):
    """a stair from its tread outlines in climbing order with a smooth sloping underside, `waist` below the inner corners of the steps.
    Tread k has its top at z0 + (k+1) rise. base: nothing below this level (the floor it stands on).
    A tread much larger than the others is a landing: a level slab `landing` thick, into which the slope of the flight below runs.
    above: thickness of the floor slab at the upper end; the slope runs on until it meets its underside
    screw: False gives every winding step a plain underside; use it for narrow winders, where the turning one breaks into slivers near the newel"""
    out = []; n = len(treads); mid = float(np.median([g.area for g in treads]))
    def wedge(p, q, u, depth, top, thick):
        L = (rise + waist - thick) * depth / rise
        return S.M.hull_points(np.array([(*a, z) for a in (p, q) for z in (top - thick, top - rise - waist)] + [(*(a + u * L), top - thick) for a in (p, q)])) if L > 0.02 else S.EMPTY
    if above and n > 1:
        p, q, u = _edge(treads[-2], treads[-1]); d = treads[-1].area / np.linalg.norm(q - p); out.append(wedge(p + u * d, q + u * d, u, d, z0 + (n + 1) * rise, above))
    for k, g in enumerate(treads):
        if landing and 0 < k < n - 1 and g.area > 2.2 * mid and 2 * g.area / g.length > 0.4:
            top = z0 + (k + 1) * rise; p, q, u = _edge(treads[k - 1], g); m = S.prism(g, top - landing, top) + (wedge(p, q, u, treads[k - 1].area / np.linalg.norm(q - p), top, landing) ^ S.prism(g, top - 3, top))
            out.append(m if base is None else m.trim_by_plane((0, 0, 1), base)); continue
        top = z0 + (k + 1) * rise; c = np.asarray(g.simplify(0.002).exterior.coords)[:-1]; lo = []
        for p in c:
            P = Point(p); before = k > 0 and treads[k - 1].distance(P) < 0.02; after = k < n - 1 and treads[k + 1].distance(P) < 0.02
            if before == after:                                # a corner at a wall, or the point round which the steps turn: by its place between both edges
                a = treads[k - 1].distance(P) if k else None; b = treads[k + 1].distance(P) if k < n - 1 else None
                t = 0.5 if a is None or b is None or a + b < 1e-6 else a / (a + b)
                if a is None: t = 0.0 if b and b > 0.05 else 1.0
                if b is None: t = 1.0 if a and a > 0.05 else 0.0
            else:
                t = 0.0 if before else 1.0
            lo.append(top - rise - waist + rise * t)
        m = S.M.hull_points(np.array([(*p, top) for p in c] + [(*p, z) for p, z in zip(c, lo)])) ^ S.prism(g, top - 3, top + 0.01)
        if screw and 0 < k < n - 1:                             # a winding step: its underside turns with it, like a screw
            a, b = _edge(treads[k - 1], g), _edge(treads[k + 1], g)
            if abs(float(a[2] @ b[2])) < 0.996:
                a, b = LineString(a[:2]), LineString(b[:2])
                def low(x, y, a=a, b=b, z=top - rise - waist): d, e = a.distance(Point(x, y)), b.distance(Point(x, y)); return z + rise * (d / (d + e) if d + e > 1e-6 else 0.5)
                m = S.prism(g, top - rise - waist - 0.02, top) - S.tin(g.buffer(0.004, join_style=2), low, top - rise - waist - 0.5, step=0.07)
        out.append(m if base is None else m.trim_by_plane((0, 0, 1), base))
    return S.union(out)


def climb(path, treads, z0, rise, z1=None, step=0.05):
    """a plan path beside a stair with the height of the steps next to it: (points, levels) for `solid.balustrade`. The line runs over the front edges of the
    steps; it stays level where the path runs along a landing. z1: floor at the upper end"""
    l = LineString(path); n = max(2, int(l.length / step)); s = np.unique(np.r_[np.linspace(0, l.length, n), [l.project(Point(p)) for p in l.coords]]); P = np.array([l.interpolate(t).coords[0] for t in s])
    near = np.array([int(np.argmin([g.distance(Point(p)) for g in treads])) for p in P]); k, z = [], []
    for i in np.unique(near):
        j = np.nonzero(near == i)[0]; k.append(s[j[0]]); z.append(z0 + (i + 1) * rise); L = s[j[-1]] - s[j[0]]
        if L > 0.6: k.append(s[j[-1]] - 0.02); z.append(z0 + (i + 1) * rise)
    o = np.argsort(k); Z = np.interp(s, np.array(k)[o], np.maximum.accumulate(np.array(z)[o])); return P, list(Z if z1 is None else np.minimum(Z, z1))


def stair_rail(path, treads, z0, rise, h=0.9, rail=0.05, post=0.03, mids=2, every=1, z1=None, closed=False):
    """a railing beside a stair: the path runs along the free side; its height follows the steps next to it (their front edges), `h` above.
    z1: floor level at the upper end when the path goes on past the last step"""
    l = LineString(path); n = max(2, int(l.length / 0.03)); S_ = np.linspace(0, l.length, n); P = np.array([l.interpolate(s).coords[0] for s in S_])
    near = np.array([int(np.argmin([t.distance(Point(p)) for t in treads])) for p in P]); k = []; 
    for i in range(len(treads)):                                # where the path first runs beside tread i
        j = np.nonzero(near == i)[0]
        if len(j):
            k.append((S_[j[0]], z0 + (i + 1) * rise))
    k = sorted(k); s = [a for a, _ in k]; z = np.maximum.accumulate([b for _, b in k]) if k[0][1] <= k[-1][1] else [b for _, b in k]
    zf = lambda t: float(np.interp(t, s, z)) if z1 is None or t <= s[-1] else min(z1, float(z[-1]) + (t - s[-1]) * rise / max(1e-6, (s[-1] - s[0]) / max(1, len(s) - 1)))
    c = [l.project(Point(p)) for p in l.coords]; ts = sorted({0.0, l.length, *c, *s[::every]}); out = []
    at = lambda t: np.array(l.interpolate(t).coords[0])
    for t in ts:
        p = at(t); out.append(S.bar((*p, zf(t) - 0.02), (*p, zf(t) + h - rail / 2), post))
    for a, b in zip(ts[:-1], ts[1:]):
        if b - a < 1e-3:
            continue
        for q, w in [(h - rail / 2, rail)] + [(h * (j + 1) / (mids + 1), post) for j in range(mids)]:
            out.append(S.bar((*at(a), zf(a) + q), (*at(b), zf(b) + q), w))
    return S.union(out)
