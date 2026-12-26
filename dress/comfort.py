"""What makes a furnished room usable, the same in every style: room behind a chair, legs before a sofa, free doors, lamps of the right size over a table, curtains beside the glass, shops with goods in them. Called by furnish.py; F is its Furnish"""
from __future__ import annotations
import math
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union
from . import things as T, ware as W
from .shapes import Group, outline, pebble

SOFAS = ("sofa3", "sofa2", "sofa_corner")
SEATS = SOFAS + ("armchair",)


def turned(x, y, w, d, face, cx=0.0, cy=0.0):
    """a rectangle of w x d in the frame of a piece (its front looks to -y), its middle cx to the right and cy to the back of x, y"""
    return affinity.translate(affinity.rotate(box(cx - w / 2, cy - d / 2, cx + w / 2, cy + d / 2), face, origin=(0, 0)), x, y)


def size(F, name, w=None, d=None):
    """how big the model of a style really is (it is built once and thrown away; its shape stays for the next one)"""
    import bpy
    k = F.__dict__.setdefault("_sizes", {}); q = (name, w and round(w, 2), F.count)
    if q not in k:
        n = len(F.made); g = F.piece(name, x=0, y=0, z=0, face=0, w=w, d=d); k[q] = tuple(float(v) for v in g.size); del F.made[n:]
        for o in g.obs: bpy.data.objects.remove(o)
        g.obs = []
    return k[q]


def name_of(F, i): return i.kind if i.kind in F.P else "sofa3"


def width(F, i): return i.w if i.kind in F.P else min(i.w, 2.3)


def foot(F, i):
    """what a seat, a table or any other piece really covers"""
    if i.kind in SOFAS: w, d, _ = size(F, name_of(F, i), width(F, i))
    elif i.kind == "armchair": w, d, _ = size(F, "armchair", i.w)
    else: w, d = i.w, i.d
    return turned(i.x, i.y, w, d, i.face), w, d


def legs(F, i, far=.42):
    """the floor before a seat that legs need"""
    _, w, d = foot(F, i); return turned(i.x, i.y, w * .80, far, i.face, 0, -d / 2 - far / 2)


def is_door(F, r, q):
    """a glass door to a balcony: its pane begins at the floor, or it sits in a leaf of the clay that does"""
    if q.z0 < r.z0 + .3: return True
    k = F.__dict__.setdefault("_leaves", None)
    if k is None: k = F._leaves = [(b[2], b[5], box(b[0], b[1], b[3], b[4])) for p in F.parts if p.kind == "door" for c in p.solid.decompose() for b in [c.bounding_box()] if b[5] - b[2] > 1.7]
    return any(abs(z0 - r.z0) < .25 and b.distance(Point(q.mid)) < .32 for z0, _, b in k)


def leaf(F, r, q):
    """the stretch of a glass door that opens: all of it up to 2.4 m; of a wall of glass 90 cm on both sides of the bar that carries the pull (Furnish.stile). None where nothing opens"""
    if q.w <= 2.4: return q.a, q.b
    s = F.stile(q, r.z0 + 1.05) if F.leads(q, r) else None; u = (q.b - q.a) / q.w; return s and (q.a + u * max(0.0, s[0] - .90), q.a + u * min(q.w, s[0] + .90))


def air(F, r, x, y, k, high):
    """can a small thing of radius k stand there: floor under it, no stair over it, the ceiling higher than `high`"""
    for a, b in ((0, 0), (k, 0), (-k, 0), (0, k), (0, -k)):
        d, u = F.ray((x + a, y + b, r.z0 + .6), (0, 0, -1), 1.2), F.ray((x + a, y + b, r.z0 + .1), (0, 0, 1), 2.3)
        if d is None or d[2] == "stair" or abs(d[0] - .6) > .12 or u and (u[2] == "stair" or u[0] + .1 < high): return False
    return True


def ways(F, r, far=.68):
    """the floor before every door: of an inner door its whole width; of a glass door to a balcony one leaf, at least 75 cm -> [(all of it, how wide the free way must be)]"""
    out = []
    for q in F.gap[r.key]:
        if q.glass and (not is_door(F, r, q) or q.w > 3.0): continue          # a glass wall is no door
        u = (q.b - q.a) / q.w; k = -.02 if q.glass else .02; a, b = q.a + u * k, q.b - u * k; out.append((Polygon([a, b, b + q.n * far, a + q.n * far]), min(q.w - .06, .75), a, u, q.n))
    return out


def door_zones(F, r, far=.75, side=.10, wide=False):
    """the floor before every door that opens (its pane or its leaf reaches the floor), a little wider than the leaf: no small table, plant, lamp or armchair stands there. wide: also before the leaf that opens in a wall of glass"""
    out = []
    for q in F.gap[r.key]:
        if q.glass and (not is_door(F, r, q) or q.w > 3.0 and not wide): continue
        e = leaf(F, r, q) if q.glass and wide else (q.a, q.b)
        if e: u = (q.b - q.a) / q.w; a, b = e[0] - u * side, e[1] + u * side; out.append(Polygon([a, b, b + q.n * far, a + q.n * far]))
    return out


def curtain_bands(F, r, deep=.25):
    """the strip before the windows in which the cloth hangs"""
    if F.D.get("curtains", {}).get("none"): return []
    out = []
    for q in F.gap[r.key]:
        if q.glass and q.z1 - q.z0 > .8: u = (q.b - q.a) / q.w; a, b = q.a - u * .10, q.b + u * .10; out.append(Polygon([a, b, b + q.n * deep, a + q.n * deep]))
    return out


def side_places(F, r, a, k, aw, w=.42):
    """where the small table beside a sofa may stand, the wanted end (k) first: never before a door (nor so near that it hides it), not in the curtain, in no other piece, not under a stair nor at its foot"""
    shut = door_zones(F, r, .90, .45, wide=True) + curtain_bands(F, r, .16) + [foot(F, i)[0].buffer(-.03) for i in F.items if i.room == r.key and i is not a and i.kind not in ("coffee", "free", "dining")] + chairs_out(F, r, [i for i in F.items if i.room == r.key]); out = []
    for e in (k, -k):
        x, y = F.off(a, e * (aw / 2 + .31), .08); f = Point(x, y).buffer(w / 2)
        if r.area.buffer(-.2).contains(Point(x, y)) and not any(f.intersects(q) for q in shut) and air(F, r, x, y, w / 2, .95): out.append((e, x, y))
    return out


def pair(F, r, arms):
    """two armchairs side by side with their backs to a wall: (left one, right one, how much air is between them) or None"""
    for n, i in enumerate(arms):
        for j in arms[n + 1:]:
            if abs((i.face - j.face + 180) % 360 - 180) > 8: continue
            c, s = math.cos(math.radians(i.face)), math.sin(math.radians(i.face)); dx, dy = (j.x - i.x) * c + (j.y - i.y) * s, -(j.x - i.x) * s + (j.y - i.y) * c; w = foot(F, i)[1] / 2 + foot(F, j)[1] / 2
            if abs(dy) > .35 or not .5 * w < abs(dx) < w + .75: continue
            if any((h := F.ray((*F.off(q, 0, q.d / 2 - .05), r.z0 + .6), (*(np.array(F.off(q, 0, 1)) - F.off(q, 0, 0)), 0), .7)) is None or h[2] not in ("wall", "column") for q in (i, j)): continue
            return (i, j, abs(dx) - w) if dx > 0 else (j, i, abs(dx) - w)


def blocked(way, things):
    """is no stretch of a door free that is wide enough to walk through"""
    zone, need, a, u, n = way; hit = unary_union([zone & t for t in things if t.intersects(zone)])
    if hit.is_empty: return False
    L = max((np.asarray(p) - a) @ u for p in zone.exterior.coords); cut = sorted((min(s), max(s)) for q in getattr(hit, "geoms", [hit]) if q.area > 1e-4 for s in [[(np.asarray(p) - a) @ u for p in q.exterior.coords]]); t = 0.0; best = 0.0
    for c0, c1 in cut + [(L, L)]: best = max(best, c0 - t); t = max(t, c1)
    return best < need - .01


def usable(F, r, its):
    """before anything is built: two sofas that jam each other's legs become a sofa and an armchair, the low table stands 42 cm before the sofa, an armchair leaves doors and dining chairs free. The drawn places are kept wherever they work"""
    from .layout import Item
    say = lambda t: print(f"  {r.key}: {t}", flush=True); sofas = sorted((i for i in its if i.kind in SOFAS), key=lambda i: -i.w); arms = [i for i in its if i.kind == "armchair"]; ct = next((i for i in its if i.kind == "coffee"), None); inside = r.area.buffer(-.02)
    if not sofas: return
    for i in sofas:                                             # the model may be deeper than the drawn sofa: up to 8 cm forward, so that the curtain of the window behind it hangs free
        old = last = i.x, i.y; band = curtain_bands(F, r, .19)
        for k in range(5):
            last = i.x, i.y; i.x, i.y = map(float, F.off(type(i)(i.kind, i.room, *old, i.w, i.d, i.face), 0, -.02 * k))
            if k and any(blocked(q, [foot(F, i)[0]]) for q in ways(F, r)): i.x, i.y = last; break          # never into the way of a door
            if not any(foot(F, i)[0].intersection(q).area > .01 for q in band): break
    a = sofas[0]; A, aw, ad = foot(F, a); other = [turned(i.x, i.y, i.w, i.d, i.face) for i in its if i.kind in ("tv", "closet", "shelf", "desk", "dining", "bed1", "bed2", "run", "tall", "table")]
    if a.kind != "sofa_corner":
        for b in sofas[1:]:
            B, bw, bd = foot(F, b)
            if A.distance(B) > .28 and legs(F, a).intersection(B).area < .01 and legs(F, b).intersection(A).area < .01: continue
            w, d, _ = size(F, "armchair", .82); e = max((-1, 1), key=lambda e: Point(F.off(b, e * (bw / 2 - w / 2), 0)).distance(A)); b.x, b.y = F.off(b, e * max(0, b.w / 2 - w / 2), 0); b.kind, b.w, b.d = "armchair", w, d; arms.append(b); say("the second sofa becomes an armchair: no room for legs in the corner")
        sofas = [i for i in sofas if i.kind in SOFAS]
    if ct and "coffee" in F.P:
        w, d, _ = size(F, "coffee", ct.w); turn = abs(math.cos(math.radians(ct.face - a.face))) > .7; along, deep = (w, d) if turn else (d, w); c, s = math.cos(math.radians(-a.face)), math.sin(math.radians(-a.face)); x, y = ct.x - a.x, ct.y - a.y; x, y = c * x - s * y, s * x + c * y; near = -ad / 2 - .42 - deep / 2          # the table in the frame of the sofa
        if y < 0 and abs(x) < aw / 2 and (y > near or y < near - .22): ct.x, ct.y = F.off(a, x, near); say(f"low table at 42 cm from the sofa (moved {abs(y - near) * 100:.0f} cm)")
        old = ct.x, ct.y
        for b in sofas[1:]:                                     # and leaves room for the legs of the other sofa
            v = np.array([math.sin(math.radians(b.face)), -math.cos(math.radians(b.face))])
            for _ in range(10):
                if legs(F, b, .38).intersection(turned(ct.x, ct.y, w, d, ct.face)).area < .015: break
                ct.x += .05 * float(v[0]); ct.y += .05 * float(v[1])
        if legs(F, a, .34).intersection(turned(ct.x, ct.y, w, d, ct.face)).area > .03: ct.x, ct.y = (old[0] + ct.x) / 2, (old[1] + ct.y) / 2          # drawn too close for both: in the middle
    table = [turned(ct.x, ct.y, *size(F, "coffee", ct.w)[:2], ct.face)] if ct and "coffee" in F.P else []; soft = [True]
    for b in sofas[1:] if table else ():                        # still no room for legs: the other sofa moves back a little, as far as nothing stands behind it, and the low table takes its place 42 cm before the long one again
        v = np.array([math.sin(math.radians(b.face)), -math.cos(math.radians(b.face))]); old = last = b.x, b.y; home = F.off(a, x, near) if a.kind != "sofa_corner" and y < 0 and abs(x) < aw / 2 else (ct.x, ct.y); found = None
        for k in range(9):
            b.x, b.y = float(old[0] - .05 * k * v[0]), float(old[1] - .05 * k * v[1])
            if k and (not inside.contains(foot(F, b)[0]) or any(foot(F, b)[0].buffer(.05).intersects(q) for q in other + door_zones(F, r))): break
            last = b.x, b.y; way = [(ct.x + (home[0] - ct.x) * e, ct.y + (home[1] - ct.y) * e) for e in (0, .25, .5, .75, 1)]; found = next((c for c in way for t in [turned(*c, w, d, ct.face)] if legs(F, b, .38).intersection(t).area < .012 and legs(F, a, .38).intersection(t).area < .012), None)
            if found: break
        b.x, b.y = last; ct.x, ct.y = map(float, found or min(way, key=lambda c: max(legs(F, i, .38).intersection(turned(*c, w, d, ct.face)).area for i in (a, b)))); table = [turned(ct.x, ct.y, w, d, ct.face)]
        if math.dist(last, old) > .01: say(f"the other sofa {math.dist(last, old) * 100:.0f} cm further back: room for legs")
    for i in arms:
        rest = [foot(F, j)[0] for j in sofas + arms if j is not i]; W_ = ways(F, r); eat = [(q, min(.75, foot(F, i)[0].distance(q) + .001)) for j in its if j.kind == "dining" for q in [turned(j.x, j.y, j.w, j.d, j.face)]]; way_ = [q for q in door_zones(F, r, wide=True) if q.intersection(foot(F, i)[0]).area < .004]          # it never moves nearer than 75 cm to a dining table, nor before a leaf that was free
        def bad(x, y):
            i_ = Item(i.kind, i.room, x, y, i.w, i.d, i.face); P, _, _ = foot(F, i_); L = legs(F, i_, .40)
            return not inside.contains(P) or any(P.buffer(.08).intersects(q) for q in rest + other + table) or any(L.intersection(q).area > .02 for q in rest + other) or any(legs(F, i_, .36).intersection(q).area > .022 for q in table) or any(q.intersection(P).area > .02 for q in chairs_out(F, r, its)) or any(P.distance(q) < k for q, k in eat) or any(q.intersection(P).area > .004 for q in way_) or any(k[0].intersection(P).area > .02 for k in W_) or any(q.intersection(P).area > .004 for q in door_zones(F, r) + (curtain_bands(F, r) if soft[0] else []))
        if not bad(i.x, i.y): continue
        spots = sorted(((dx, dy) for dx in np.arange(-1.5, 1.51, .05) for dy in np.arange(-1.5, 1.51, .05)), key=lambda q: math.hypot(*q)); hit = next(((i.x + dx, i.y + dy) for dx, dy in spots if not bad(i.x + dx, i.y + dy)), None)
        if (hit is None or math.dist(hit, (i.x, i.y)) > .45) and soft[0]:          # no room 25 cm before the curtains: then the drape ends before the chair (beside)
            soft[0] = False; hit = (i.x, i.y) if not bad(i.x, i.y) else next(((i.x + dx, i.y + dy) for dx, dy in spots if not bad(i.x + dx, i.y + dy)), None); soft[0] = True
        if hit: say(f"armchair moved {math.dist(hit, (i.x, i.y)) * 100:.0f} cm: it stood in a way"); i.x, i.y = map(float, hit)
        else: its.remove(i); F.items = [j for j in F.items if j is not i]; say("armchair left out: no place where one can sit and pass")
    arms = [i for i in arms if i in its]; two = pair(F, r, arms)
    if two:                                                     # they stand 48 cm apart, a small table between them, and look a little to the middle of the group
        i, j, air = two; need = max(0.0, .48 - air); v = np.array(F.off(i, 1, 0)) - F.off(i, 0, 0); old = i.x, i.y, j.x, j.y; aim = (ct.x, ct.y) if ct else F.off(a, 0, -1.2); keep = [foot(F, q)[0] for q in sofas] + other + table + chairs_out(F, r, its) + door_zones(F, r)
        ok = lambda q: inside.contains(foot(F, q)[0]) and not any(foot(F, q)[0].intersection(k).area > .02 for k in keep)
        for part in (.5, 0.0, 1.0, .25, .75):
            i.x, i.y = np.array(old[:2]) - v * need * part; j.x, j.y = np.array(old[2:]) + v * need * (1 - part)
            if ok(i) and ok(j): break
        else: i.x, i.y, j.x, j.y = old; need = 0.0
        for q in (i, j): q.x, q.y = float(q.x), float(q.y); q.opt = dict(q.opt, turn=float(np.clip((math.degrees(math.atan2(aim[0] - q.x, -(aim[1] - q.y))) - q.face + 180) % 360 - 180, -9, 9)))
        if air + need > .44: i.opt["pair"] = j; say(f"two armchairs {(air + need) * 100:.0f} cm apart, a small table between them")


def chairs_out(F, r, its):
    """the floor behind the dining chairs"""
    return [turned(i.x, i.y, i.w - .1, i.d + 2 * .95, i.face) for i in its if i.kind == "dining"]


def seat_places(F, r, it, g, seats, far, chair):
    """places of the chairs round a table that a person can use: 55 cm of floor beyond the edge of the table to a wall, 60 cm behind the back of the chair to a sofa; the end chairs clear of the feet of the table. -> [(dx, dy, turn)]"""
    w, d = g.size[0], g.size[1]; cw, cd, _ = size(F, chair); n = max(1, (seats - 2) // 2) if seats > 4 else seats // 2; n = min(n, max(1, int(w / (cw + .035) - .25))); P = []
    for k in range(n): t = (k - (n - 1) / 2) * (w / (n + (.25 if n > 1 else 0))); P += [(t, -d / 2 - far, 0), (t, d / 2 + far, 180)]
    if seats > 4:
        e = max(far, end_free(g, w) + cd / 2 - w / 2)
        if d / 2 + far - cd / 2 < cw / 2 + .03: e = max(e, max(p[0] for p in P) + cw / 2 + .07 + cd / 2 - w / 2)          # at a short table the end chairs stand clear of those at the sides
        if e < .34: P += [(-w / 2 - e, 0, 270), (w / 2 + e, 0, 90)]
    soft = [foot(F, i)[0] for i in F.items if i.room == r.key and i.kind in SEATS]; wall = r.area.buffer(.03); roof = F.roofed(r); out = []
    for dx, dy, a in P:
        p = np.array(F.off(it, dx, dy)); v = np.array(F.off(it, dx * 9 if a in (90, 270) else dx, dy * 9 if a in (0, 180) else dy)) - p; v = v / max(np.linalg.norm(v), 1e-9); back = cd / 2; edge = far if a in (0, 180) else e; way = LineString([p + v * (back - .02), p + v * (back + .58)]).buffer(cw * .36, cap_style=2)          # behind the back of the chair
        room = min(LineString([p, p + v * 3]).intersection(wall.exterior).distance(Point(p)), 9) if wall.contains(Point(p)) else 0
        if room + edge < .60 or room < back + .14 or any(way.intersects(q) for q in soft): continue
        if roof and (h := F.ray((*(p + v * (back + .25)), r.z0 + .3), (0, 0, 1), 1.0)): continue          # under a slope nobody gets up from a chair with less than 1.3 m over the floor behind it
        out.append((dx, dy, a))
    return out


def behind_chairs(F):
    """the floor behind the chairs that stand already"""
    out = []
    for g in F.made:
        if g.name != "chair" or not getattr(g, "root", None): continue
        o = g.root; a = o.rotation_euler.z; p = np.array(o.location[:2]); v = np.array([math.sin(a), -math.cos(a)]); c, q = F.f.into(np.array([p, p + v])); v = (q - c) / np.linalg.norm(q - c); out.append(LineString([c - v * .25, c - v * .80]).buffer(.20, cap_style=2))
    return out


def end_free(g, w):
    """how far the feet and bars of a table reach at its ends, in its middle, below the knees"""
    import bpy
    bpy.context.view_layer.update(); m = 0.0; M0 = np.array(g.root.matrix_world.inverted()) if getattr(g, "root", None) else np.eye(4)
    for o in g.obs:
        if o.type != "MESH": continue
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); M = M0 @ np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; k = (v[:, 2] < .45) & (np.abs(v[:, 1]) < .24)
        if k.any(): m = max(m, float(np.abs(v[k, 0]).max()))
    return min(m, w / 2 + .10) - .03 if m else 0.0


def table(F, it, name):
    """a table of the style; where its model is deeper than the place the architect drew, one of the kit in the drawn size: a board, an apron, four legs"""
    w, d, _ = size(F, name, it.w)
    if d <= it.d + dict(table=.17, table_small=.07).get(name, .40) and w <= it.w * 1.17: return F.piece(name, it)
    g = Group(name); top_table(g, it.w, it.d, F.S, F.D); F.put(g, it.x, it.y, it.z, it.face); return g


def top_table(g, w, d, s, D, h=.75):
    """a plain table: boards along its length, legs of the same wood (of black steel where the lamps of the style are of steel)"""
    m = s["wood"]; X, Y = w / 2, d / 2; steel = D.get("sconce") == "cage"; n = max(3, round(d / .16)); f = d / n; t = .032
    for k in range(n): g.block((-X, -Y + k * f + .0001, h - t), (X, -Y + (k + 1) * f - .0001, h), m, .0005, grain=0)
    if steel: [g.block((x - .02, y - .02, 0), (x + .02, y + .02, h - t), s["metal"], .002) for x in (-X + .06, X - .06) for y in (-Y + .05, Y - .05)]; [g.block((x - .02, -Y + .05, h - t - .04), (x + .02, Y - .05, h - t), s["metal"], .002) for x in (-X + .06, X - .06)]
    else:
        [g.block(a, b, m, .002, grain=0) for a, b in (((-X + .07, -Y + .035, h - t - .075), (X - .07, -Y + .055, h - t)), ((-X + .07, Y - .055, h - t - .075), (X - .07, Y - .035, h - t)))]; [g.block((x - .01, -Y + .07, h - t - .075), (x + .01, Y - .07, h - t), m, .002, grain=1) for x in (-X + .045, X - .045)]
        for x in (-1, 1):
            for y in (-1, 1): c = np.array([x * (X - .055), y * (Y - .055)]); q = lambda k: outline(k, k, .006, 4) + c; from_ = [np.c_[q(k), np.full(len(q(k)), z)] for z, k in ((0, .036), (h - t - .08, .056), (h - t, .056))]; g.loft(from_, m, smooth=30)
    g.size = (w, d, h)


def make_nest(g, w, d, p, s):
    """two low round tables of one family, the smaller one a little under the larger: solid tops, three slim legs"""
    m = s["wood"]; a, b = .37, .25
    for (x, y, r, h) in ((-.14, .02, a, .40), (.30, -.10, b, .315)):
        g.lathe([(.0005, h - .026), (r - .012, h - .026), (r - .002, h - .018), (r, h - .008), (r - .004, h), (.0005, h)], m, at=(x, y, 0), n=96); [g.tube([(x + (r - .085) * math.cos(q), y + (r - .085) * math.sin(q), h - .026), (x + (r - .035) * math.cos(q), y + (r - .035) * math.sin(q), 0)], .0135, m, n=20) for q in np.radians([100, 220, 340] if r > .3 else [40, 160, 280])]
    g.size = (1.02, .76, .40)


WALLED = ("closet", "shelf", "tall", "run", "tv", "dresser", "rack", "laundry", "shower", "tub", "tub_corner", "vanity", "basin", "wc", "reception", "toys")          # what stands at a wall down to the floor


def bare(F, r, doors=.82, off=.15):
    """the floor a rug may lie on: level, 15 cm off walls, trims and tall furniture, out of the swing of doors (doors: how deep that is; 0 = only that of the front door)"""
    k = F.__dict__.setdefault("_level", {})
    if r.key not in k:                                          # where the floor is open, a step begins or the roof comes down on it
        x0, y0, x1, y1 = r.area.bounds; s = .10; k[r.key] = unary_union([box(x - s / 2, y - s / 2, x + s / 2, y + s / 2) for x in np.arange(x0 + s / 2, x1, s) for y in np.arange(y0 + s / 2, y1, s) if r.area.contains(Point(x, y)) and ((h := F.ray((x, y, r.z0 + .6), (0, 0, -1), 1.2)) is None or abs(h[0] - .6) > .03 or h[2] == "stair")]).buffer(.05, join_style=2)
    tall = [turned(i.x, i.y, i.w, i.d, i.face).buffer(off, join_style=2) for i in F.items if i.room == r.key and i.kind in WALLED]
    return r.area.buffer(-off, join_style=2) - unary_union([k[r.key]] + tall + (door_zones(F, r, doors, .12, wide=True) if doors else front_door(F, r)))


def front_door(F, r, far=1.0):
    """the swing of the doors that lead out of the flat: they open into it, all others into their rooms"""
    out = []
    for q in F.gap[r.key]:
        k = next((o for d in (.12, .2, .3, .42, .55) for o in F.rooms.values() if o is not r and o.z0 == r.z0 and o.area.buffer(.01).contains(Point(q.mid - q.n * d))), None)
        if q.w < 2.4 and (k is None and (not q.glass or is_door(F, r, q)) or k and F.s["kinds"][k.key] == "stairs"): u = (q.b - q.a) / q.w; out.append(Polygon([q.a - u * .05, q.b + u * .05, q.b + u * .05 + q.n * far, q.a - u * .05 + q.n * far]))
    return out


def trimmed(free, at, want, must, n=12):
    """the largest part of a wanted rug that lies whole on free floor. at: x, y, face of the piece it belongs to; want, must: (x0, y0, x1, y1) in the frame of that piece; must = what stays on it in any case -> (x0, y0, x1, y1) or None"""
    import shapely
    if free.is_empty: return None
    S = [np.linspace(a, b, min(n, max(1, math.ceil(abs(b - a) / .05) + 1))) if (b - a) * e > 0 else np.array([a]) for a, b, e in zip(want, must, (1, 1, -1, -1))]; Q = np.stack(np.meshgrid(*S, indexing="ij"), -1).reshape(-1, 4); a = math.radians(at[2]); c, s = math.cos(a), math.sin(a); X, Y = Q[:, [0, 2, 2, 0]], Q[:, [1, 1, 3, 3]]; shapely.prepare(free)
    A = (Q[:, 2] - Q[:, 0]) * (Q[:, 3] - Q[:, 1]) - .12 * np.abs((Q[:, 0] - want[0]) - (want[2] - Q[:, 2])); ok = np.nonzero(shapely.contains(free, shapely.polygons(np.stack([at[0] + c * X - s * Y, at[1] + s * X + c * Y], -1))))[0]; return tuple(map(float, Q[ok[A[ok].argmax()]])) if len(ok) else None


def spread(F, r, at, want, must, away=(), off=.15):
    """a rug where there is room for it: first out of the way of every door, then at least out of that of the front door -> (x0, y0, x1, y1) in the frame of the piece, or None"""
    return next((q for doors in (.82, .45, 0) if (q := trimmed(bare(F, r, doors, off) - unary_union(list(away)), at, want, must))), None)


def rug_seats(F, r, sofas, seat, ct):
    """the rug of a seating group: 20 cm wider than its sofa on both sides, under its front legs, with the whole low table on it, at least 1.6 x 2.3 m; on every side as much less as walls, stairs, doors and the chairs of a dining table ask for -> (place in the frame of the sofa, sofa)"""
    a = sofas[0] if sofas else seat[0]; _, aw, ad = foot(F, a); t = math.radians(-a.face); c, s = math.cos(t), math.sin(t); home = lambda p: affinity.rotate(affinity.translate(p, -a.x, -a.y), -a.face, origin=(0, 0)); mid = Point(ct.x, ct.y) if ct else foot(F, a)[0].centroid
    U = unary_union([home(turned(i.x, i.y, i.w, i.d, i.face)) for i in seat if turned(i.x, i.y, i.w, i.d, i.face).distance(mid) < 2.2]).bounds; m = F.D["rug"].get("in", .30)          # a chair at a far window is not of this group
    T_ = home(turned(ct.x, ct.y, *(size(F, "coffee", ct.w)[:2] if "coffee" in F.P else (ct.w, ct.d)), ct.face)).bounds if ct else (-aw * .3, -ad / 2 - .7, aw * .3, -ad / 2 - .1); front = -ad / 2 + .25
    want = [min(U[0] + m, -aw / 2 - .22), min(U[1] + m, T_[1] - .28, front - 1.6), max(U[2] - m, aw / 2 + .22), max(U[3] - m, front)]; less = max(0.0, 2.3 - want[2] + want[0]) / 2; want[0] -= less; want[2] += less
    must = (min(T_[0] - .06, -aw * .3), T_[1] - .06, max(T_[2] + .06, aw * .3), -ad / 2 + .03); eat = [turned(i.x, i.y, i.w, i.d, i.face).buffer(.42, join_style=2) for i in F.items if i.room == r.key and i.kind == "dining"]; at = (a.x, a.y, a.face)
    q = spread(F, r, at, want, must, eat) or spread(F, r, at, want, must) or spread(F, r, at, want, (T_[0] + .03, T_[1] + .03, T_[2] - .03, T_[3] - .03))          # at least the legs of the table stand on it
    q = q or next((k for far in (.03, .30, .45) if (k := spread(F, r, at, want, (T_[0] + .03, T_[1] + far, T_[2] - .03, T_[3] - .03), off=.06))), None)          # a large table right at a window: nearer to the wall
    if q and max(q[2] - q[0], q[3] - q[1]) < 2.3: q = spread(F, r, at, (q[0], q[3] - 2.3, q[2], q[3]), q, eat) or q          # too narrow between two doors: longer to the front
    return q, a


def rug_bed(F, r, i):
    """the rug that comes out from under a double bed at its foot and both sides; where a wall is near it stays under the bed on that side -> (x0, y0, x1, y1) in the frame of the bed, or None"""
    X, y = i.w / 2, -i.d * .30; q = spread(F, r, (i.x, i.y, i.face), (-X - .65, y - .85, X + .65, y + .85), (-X + .12, -i.d / 2 + .25, X - .12, y + .30))
    return q and (q[0] if q[0] < -X - .18 else -X + .12, q[1], q[2] if q[2] > X + .18 else X - .12, q[3]) if q and (q[0] < -X - .18 or q[2] > X + .18 or q[1] < -i.d / 2 - .18) else None


def runner(F, r, wide=.80, most=2.7):
    """a slim carpet along a hall: in the middle of its longest free stretch, never before the front door -> (x, y, width, length, face) or None"""
    import shapely
    free = bare(F, r, 0); E = np.asarray(r.area.simplify(.02).exterior.coords); d = max(zip(E, E[1:]), key=lambda q: math.dist(*q)); a0 = math.degrees(math.atan2(*(d[1] - d[0])[::-1])) - 90; x0, y0, x1, y1 = r.area.bounds
    if free.is_empty: return None
    P = np.stack(np.meshgrid(np.arange(x0 + .3, x1 - .25, .05), np.arange(y0 + .3, y1 - .25, .05)), -1).reshape(-1, 2); shapely.prepare(free); P = P[shapely.contains_xy(free, P)]
    for L in np.arange(most, 1.35, -.15):
        for w in (wide, .9 * wide, .8 * wide, .7 * wide):
            for a in (a0, a0 + 90):
                q = np.array(turned(0, 0, w, L, a).exterior.coords); hit = P[shapely.contains(free, shapely.polygons(P[:, None] + q[None]))] if len(P) else P
                if len(hit): c = hit.mean(0); k = hit[np.linalg.norm(hit - c, axis=1).argmin()]; return float(k[0]), float(k[1]), w, float(L), a


def rug_under(F, r, f):
    """the rug under a dining table: 70 cm beyond it on every side, but never under a wall and never on the rug beside it; None where too little of it would be left"""
    b = getattr(F, "busy_rug", {}).get(r.key); k = F.D.get("rug_dining") or {}
    if b and (k.get("art"), k.get("mark")) == (F.D["rug"].get("art"), F.D["rug"].get("mark")): return None          # not the same rug twice in one room
    x, y = (f[0] + f[2]) / 2, (f[1] + f[3]) / 2; X, Y = (f[2] - f[0]) / 2, (f[3] - f[1]) / 2; q = spread(F, r, (x, y, 0), (-X - .75, -Y - .70, X + .75, Y + .70), (-X - .30, -Y - .30, X + .30, Y + .30), [box(*b).buffer(.10, join_style=2)] if b else ()); return q and [x + q[0], y + q[1], x + q[2], y + q[3]]


def lamp(F, i, r, top, n=2, name="pendant_table"):
    """the lamps over a table: a shade not wider than about half the table (at most 55 cm), its lower edge 75 cm over the top, two of them only where they hang well apart. -> places along the table"""
    name = name if name in F.P else "pendant"; p = F.P[name]; high = F.top(r, i.x, i.y) - r.z0
    if high < 1.9: return []                                    # under a low roof
    long, deep = max(i.w, i.d), min(i.w, i.d); room = high - top - .75; n = min(n, 1 if long < 1.6 else 2 if long < 2.6 else 3); most = min(.58 * deep, .55) if n == 1 else min(.45 * deep, .46); X = [(k - (n - 1) / 2) * (long * .46 if n < 3 else long * .30) for k in range(n)]
    for x in X:
        g = Group("pendant_table"); X_ = x if i.w >= i.d else 0, 0 if i.w >= i.d else x
        if "id" in p: T.hung(g, dict(p, free=False, drop=max(.3, min(room, high - 1.2)), w=most * 1.12 if p["id"].startswith(("Chandelier", "bk:chand")) else most, most=.6), high, F.S, on=F.lamps, kelvin=p.get("kelvin", 2900))
        elif p.get("shade") == "bar": T.pendant(g, room, F.S, "bar", min(p.get("size", 1.5), .75 * long), on=F.lamps, mat=p.get("mat", "shade"), kelvin=p.get("kelvin", 2900))
        else: T.pendant(g, 9, F.S, p.get("shade", "dome"), min(p.get("size", .45), most), on=F.lamps, mat=p.get("mat", "shade"), kelvin=p.get("kelvin", 2900), most=room)
        F.put(g, *F.off(i, *X_), F.top(r, *F.off(i, *X_)), i.face)
    return X


def bunch(F, g, at, form, mat, big=1.0, h=.45, n=9, seed=0, kind=None):
    """a vase with its branches: all of them come out of the opening, close together in the neck, and open above it"""
    prof = T.VASES[form]; T.vase(g, at, prof, mat, big); H = prof[-1][1] * big; neck = min(a for a, z in prof if z > .5 * prof[-1][1]) * big - .008; q = Group(g.name, g.col); T.stems(q, (0, 0, 0), h, n, seed=seed, kind=kind or F.D.get("stems", "leaf")); X, Y, Z = at; low = H - .05
    for o in q.obs:
        if o.type == "MESH" and not any(m.type == "NODES" for m in o.modifiers):
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); rr = np.hypot(v[:, 0], v[:, 1]); z = v[:, 2]; most = neck * .92 + np.clip((z - .055) / .16, 0, None) ** 1.25 * .62; k = np.minimum(1, most / np.maximum(rr, 1e-6)); v[:, 0] *= k; v[:, 1] *= k; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); o.data.update()
        o.location = (o.location.x + X, o.location.y + Y, o.location.z + Z + low)
    g.obs.extend(q.obs)


def table_top(F, i, g, z, X):
    """what stands on a dining table: under the lamps only low things, a bowl in the middle and two candles beside it"""
    h = Group("centre"); T.bowl(h, (0, 0, 0), .15, .075, F.S["pot2"]); from .furnish import fruit
    fruit(h, (0, 0, .018), F.D.get("fruit", "#c9a24a")); [T.candle(h, (.27 + .09 * k, -.03 + .06 * k, 0), .10 - .03 * k, holder=F.S["metal"]) for k in range(2)]
    F.put(h, i.x, i.y, z, i.face if i.w >= i.d else i.face + 90); return h


class Top:
    """the upper side of a table, measured on the model: near(x, y, r) = the place nearest to x, y (frame of the table) where a disc of radius r lies on one level inside the real edge -> (x, y, height) or None. full: [(x, y, radius)] of what stands there already"""
    def __init__(self, g, step=.02):
        import bpy, mathutils
        bpy.context.view_layer.update(); w, d = g.size[0], g.size[1]; T_ = []
        for o in g.obs:
            if o.type == "MESH" and len(o.data.polygons): M = o.matrix_world; T_.append(mathutils.bvhtree.BVHTree.FromPolygons([M @ v.co for v in o.data.vertices], [p.vertices for p in o.data.polygons]))
        self.X, self.Y = np.meshgrid(np.arange(-w / 2 - .08, w / 2 + .081, step), np.arange(-d / 2 - .08, d / 2 + .081, step), indexing="ij"); self.H = np.full(self.X.shape, -9.0); self.step = step
        for i in np.ndindex(self.X.shape):
            for t in T_:
                p = t.ray_cast((float(self.X[i]), float(self.Y[i]), 3), (0, 0, -1), 4)[0]
                if p is not None: self.H[i] = max(self.H[i], p.z)

    def near(self, x, y, r, full=()):
        H = self.H; k = int(np.ceil(r / self.step)); best = None
        for i in sorted(np.ndindex(H.shape), key=lambda i: (self.X[i] - x) ** 2 + (self.Y[i] - y) ** 2):
            if H[i] < .15 or i[0] < k or i[1] < k or any(math.dist((self.X[i], self.Y[i]), q[:2]) < q[2] for q in full): continue
            a = (slice(i[0] - k, i[0] + k + 1), slice(i[1] - k, i[1] + k + 1)); near = (self.X[a] - self.X[i]) ** 2 + (self.Y[a] - self.Y[i]) ** 2 <= r * r
            if near.shape == (2 * k + 1, 2 * k + 1) and np.abs(H[a][near] - H[i]).max() < .006: best = float(self.X[i]), float(self.Y[i]), float(H[i]); break
        return best


def knees(F, name, w):
    """is there room for legs under a desk of the style: nothing of its model in the 45 cm behind the front edge, from 10 to 55 cm over the floor, half a metre wide"""
    import bpy, mathutils
    k = F.__dict__.setdefault("_knees", {}); q = (name, round(w, 2), F.count)
    if q not in k:
        n = len(F.made); g = F.piece(name, x=0, y=0, z=0, face=0, w=w); del F.made[n:]; bpy.context.view_layer.update(); Q = g.root.matrix_world.inverted(); d = g.size[1]; near = 9.0
        for o in g.obs:
            if o.type != "MESH" or not len(o.data.polygons): continue
            M = Q @ o.matrix_world; t = mathutils.bvhtree.BVHTree.FromPolygons([M @ v.co for v in o.data.vertices], [p.vertices for p in o.data.polygons])
            for x in (-.24, -.12, 0, .12, .24):
                for z in (.10, .16, .22, .30, .40, .50, .56):
                    p = t.ray_cast((x, -d / 2 - .3, z), (0, 1, 0), 2)
                    if p[0] is not None: near = min(near, p[3] - .3)
        k[q] = near > min(.42, .75 * d); [bpy.data.objects.remove(o) for o in g.obs]; bpy.data.objects.remove(g.root) if getattr(g, "root", None) else None; print(f"  {name}: {'room for legs' if k[q] else f'something {near * 100:.0f} cm behind its front edge: a desk of the kit instead'}", flush=True)
    return k[q]


def sheet_art(k):
    """what a screen of an office shows: a page of text, a table of numbers, a plan"""
    import os
    from PIL import Image, ImageDraw
    from . import assets as A
    path = f"{A.STORE}/art/desk_{k}.png"
    if os.path.exists(path): return path
    os.makedirs(os.path.dirname(path), exist_ok=True); im = Image.new("RGB", (960, 560), "#e9ebec"); d = ImageDraw.Draw(im); g = np.random.default_rng(k + 3)
    if k == 0:
        d.rectangle((0, 0, 960, 36), fill="#5d6a72"); d.rectangle((250, 60, 710, 560), fill="#ffffff"); d.rectangle((290, 100, 560, 116), fill="#3a3f44")
        for y in range(140, 540, 17): d.rectangle((290, y, 290 + int(g.uniform(220, 380)), y + 6), fill="#9aa0a5") if y % 5 else None
    elif k == 1:
        d.rectangle((0, 0, 960, 44), fill="#4f6b5c")
        for y in range(60, 560, 24): d.line((0, y, 960, y), fill="#c9cdd0"); [d.rectangle((x + 14, y + 8, x + 14 + int(g.uniform(20, 78)), y + 15), fill="#8d9499") for x in range(0, 960, 120)]
        for x in range(0, 960, 120): d.line((x, 44, x, 560), fill="#c9cdd0")
    else:
        d.rectangle((0, 0, 960, 560), fill="#2c3136"); d.rectangle((0, 0, 170, 560), fill="#3a4046")
        for a in ((260, 90, 560, 330), (560, 90, 820, 220), (560, 220, 820, 470), (260, 330, 560, 470)): d.rectangle(a, outline="#c4cbd0", width=5)
        [d.rectangle((20, y, 20 + int(g.uniform(40, 120)), y + 8), fill="#7d868d") for y in range(40, 520, 28)]
    im.save(path); return path


def monitor(g, at, turn, k, dark=dict(kind="lacquer", colour="#17181a", gloss=.4)):
    """a flat screen on its foot with keyboard and mouse. k: what it shows, None = it is off"""
    q = Group(g.name, g.col); w, h, z = .545, .325, .125; q.block((-.12, .05, 0), (.12, .21, .008), dark, .003); q.block((-.02, .135, .006), (.02, .150, z + .16), dark, .003); q.block((-w / 2, .100, z), (w / 2, .128, z + h), dark, .004); x, z0, z1 = w / 2 - .008, z + .012, z + h - .008
    q.add([(-x, .0996, z0), (x, .0996, z0), (x, .0996, z1), (-x, .0996, z1)], [(0, 1, 2, 3)], dict(kind="lacquer", colour="#060707", gloss=.86) if k is None else dict(kind="screen", file=sheet_art(k)), smooth=0, uv=[(0, 0), (1, 0), (1, 1), (0, 1)]); q.block((-.215, -.19, .002), (.215, -.065, .013), dark, .003); q.block((.27, -.16, 0), (.325, -.06, .022), dark, .010)
    with q.one(): [q.block((-.207 + c * .0277, -.182 + r_ * .0225, .013), (-.207 + c * .0277 + .024, -.182 + r_ * .0225 + .019, .0155), dict(kind="lacquer", colour="#2b2d2f", gloss=.3), 0) for r_ in range(5) for c in range(15)]
    for o in q.obs: a, b = math.cos(turn), math.sin(turn); x, y, z_ = o.location; o.location = (at[0] + a * x - b * y, at[1] + b * x + a * y, at[2] + z_); o.rotation_euler = (0, 0, turn)
    g.obs += q.obs


def desk_height(g, want=.745):
    """how high the writing surface of a desk lies. Library desks grow with their width: one that became too high or too low is brought to the height one works at"""
    import bpy, mathutils
    bpy.context.view_layer.update(); Q = g.root.matrix_world.inverted(); w, d, h = g.size; T_ = []
    for o in g.obs:
        if o.type != "MESH" or not len(o.data.polygons): continue
        M = Q @ o.matrix_world; T_.append(mathutils.bvhtree.BVHTree.FromPolygons([M @ v.co for v in o.data.vertices], [p.vertices for p in o.data.polygons]))
    Z = [max((k[0].z for t in T_ for k in [t.ray_cast(mathutils.Vector((x * w, y * d, h + 1)), mathutils.Vector((0, 0, -1)))] if k[0] is not None), default=0) for x in (-.36, -.2, 0, .2, .36) for y in (-.3, -.1, .1)]; z = float(np.median(Z))
    if not .55 < z < 1.05: return min(h, .78)
    if abs(z - want) > .02: g.root.scale.z *= want / z; bpy.context.view_layer.update(); z = want
    return z + .0005


def home_desk(F, h, w, d, k, rng):
    """the one desk of a study or a bedroom: a laptop or a screen in the middle, a lamp with a joint at the back, books at the other end, a cup or pencils. k: the how manieth room of its kind; every one is another person's"""
    from .furnish import cup
    s = F.S; tones = F.D.get("books", ("#d8cfc0",)); X, Y = w / 2, d / 2; e = 1 if k % 2 else -1; m = s["metal"]; x, y = -(X - .15) * e, Y - .13; books = dict(seed=31 + 7 * k, tones=tones)
    monitor(h, (0, .02, 0), 0, None) if k % 3 == 2 and w > 1.15 else T.laptop(h, (.03 * e, -.05, 0), float(rng.uniform(-.16, .16)))
    h.lathe([(.0005, 0), (.070, 0), (.073, .004), (.071, .013), (.0005, .017)], m, at=(x, y, 0), n=48); a, b = (x - .05 * e, y + .02, .27), (x + .13 * e, y - .07, .42); h.tube([(x, y, .014), a, b], .0055, m, n=12, soft=1); h.lathe([(.015, 0), (.019, -.012), (.058, -.082), (.0565, -.082), (.017, -.014), (.0005, -.006)], m, at=(b[0], b[1], b[2] + .004), n=44); h.lathe([(.0005, -.052), (.020, -.050), (.024, -.036), (.012, -.016), (.0005, -.014)], dict(kind="glow", kelvin=2900, strength=1.0), at=(b[0], b[1], b[2] + .004), n=20)
    q = (X - .16) * e
    if k % 3 == 1: T.books(h, (q - .09, Y - .13, 0), 5, lying=False, **books)
    else: T.books(h, (q, Y - .17, 0), 3 + k % 2, big=.85, turn=.2 * e, **books)
    cup(h, (q - .05 * e, -Y + .15, 0), s[("pot", "pot2")[k % 2]])
    if k % 3 != 1: paper = dict(kind="lacquer", colour="#f1efe9", gloss=.08); o = h.block((-.074, -.105, 0), (.074, .105, .011), dict(kind="lacquer", colour=str(tones[k % len(tones)]), gloss=.2), .002); o.location = (x + .06 * e, -Y + .17, .0004); o.rotation_euler = (0, 0, .15 * e); h.tube([(x + .06 * e - .05, -Y + .15, .0155), (x + .06 * e + .06, -Y + .20, .0155)], .0036, T.BLACK, n=10)


def desk_top(F, h, w, d, k, rng):
    """what lies on the desks of an office: every one is another person's. k: the how manieth desk it is"""
    from .furnish import cup
    s = F.S; paper = dict(kind="lacquer", colour="#f1efe9", gloss=.08); tones = F.D.get("books", ("#d8cfc0",)); how = ("laptop", "monitor", "closed", "papers", "monitor2", "empty", "laptop2", "monitor3", "books")[(k * 4 + 1) % 9]; e = 1 if rng.random() < .6 else -1; X = w / 2; turn = float(rng.uniform(-.22, .22))
    def sheets(x, y, n, a):
        for j in range(n): c, t = np.array([x + rng.uniform(-.008, .008), y + rng.uniform(-.008, .008)]), a + rng.uniform(-.06, .06); u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)]); z0 = j * .0022; h.block((-.105, -.1485, 0), (.105, .1485, .0018), paper, 0).__setattr__("location", (*map(float, c), z0 + .0002)); h.obs[-1].rotation_euler = (0, 0, t)
    if how.startswith("laptop"): T.laptop(h, (rng.uniform(-.10, .14), -.03, 0), turn)
    elif how == "closed": o = h.block((-.156, -.11, 0), (.156, .11, .016), dict(kind="metal", colour="#b9bbbd", gloss=.6), .004); o.location = (-.05, -.05, .0005); o.rotation_euler = (0, 0, turn); sheets(.36 * e, -.06, 3, turn)
    elif how.startswith("monitor"): monitor(h, (rng.uniform(-.06, .06), 0, 0), turn * .4, {"monitor": 1, "monitor2": None, "monitor3": 0}[how])
    if how == "papers":
        sheets(0, -.10, 5, turn); sheets(.40 * e, .02, 9, -turn); T.books(h, (-.45 * e, .10, 0), 2, seed=int(rng.integers(99)), tones=tones, big=.9); m = s["metal"]; x, y = -.58 * e, .22; h.lathe([(.0005, 0), (.075, 0), (.078, .004), (.076, .014), (.0005, .018)], m, at=(x, y, 0), n=48)
        a, b = (x, y, .34), (x + .22 * e, y - .10, .47); h.tube([(x, y, .015), a, b], .006, m, n=12, soft=1); h.lathe([(.016, 0), (.020, -.012), (.060, -.085), (.0585, -.085), (.018, -.014), (.0005, -.006)], m, at=(b[0], b[1], b[2] + .004), n=40)
    if how == "books": T.books(h, (.30 * e, .12, 0), 4, seed=int(rng.integers(99)), tones=tones, big=.95); sheets(-.10 * e, -.10, 2, turn)
    if how in ("laptop", "monitor", "papers", "monitor3"): cup(h, (rng.uniform(.36, .52) * -e, rng.uniform(-.02, .14), 0), s[("pot", "pot2")[int(rng.integers(2))]])
    if how in ("laptop2", "monitor2"): T.books(h, (.56 * e, rng.uniform(.02, .14), 0), int(rng.integers(1, 4)), seed=int(rng.integers(99)), tones=tones, big=.85)
    if how in ("monitor", "empty"): m = s["pot"]; x, y = -.60 * e, .20; h.lathe([(.0005, .004), (.034, .004), (.034, .098), (.038, .098), (.038, 0), (.0005, 0)][::-1], m, at=(x, y, 0), n=36); [h.tube([(x + .010 * math.cos(q), y + .010 * math.sin(q), .006), (x + .030 * math.cos(q), y + .030 * math.sin(q), .15 + .012 * math.sin(3 * q))], .0035, dict(kind="lacquer", colour=c, gloss=.4), n=8) for q, c in ((.4, "#2a2b2c"), (2.3, "#9a6a3a"), (4.3, "#3f5a6b"))]


def bounds(g):
    """the box of a thing that is not yet put anywhere"""
    P = []
    for o in g.obs:
        if o.type != "MESH" or not len(o.data.vertices): continue
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_basis); P.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
    P = np.vstack(P) if P else np.zeros((1, 3)); return P.min(0), P.max(0)


def bedside(F, r, i, k):
    """a table beside the bed: the lamp at the back, books in front of it with air between them; on a small top one small book or none"""
    import bpy
    from .furnish import glow_shade
    g = F.piece("night", i, w=None); z = i.z + g.size[2]; w, d = g.size[0], g.size[1]; lw, ld, lh = size(F, "tablelamp"); e = 1 if k % 2 else -1; y = d / 2 - ld / 2 - .02 if d > ld + .06 else 0.0; x = -e * max(0.0, w / 2 - lw / 2 - .02) if w > lw + .16 else 0.0; up = lambda x: min((s[0] if (s := F.ray((*F.off(i, x + a, y + b), z + .01), (0, 0, 1), 3)) else 9) for a, b in ((0, 0), (lw / 2, 0), (-lw / 2, 0), (0, ld / 2), (0, -ld / 2))); x = x if up(x) > lh + .05 else max((x, -x), key=up); small = min(1.0, max(.5, (up(x) - .05) / lh)); p = F.off(i, x, y); h = F.piece("tablelamp", i, x=p[0], y=p[1], z=z, face=i.face + 20 * (-1) ** k, w=None); glow_shade(F, h, type(i)(i.kind, i.room, *p, i.w, i.d, i.face), z); from . import check
    if small < 1:                                               # under a slope a smaller lamp, its light with it
        for q in (h, F.made[-1]): q.root.scale = (small,) * 3
    foot_ = [f for f in low_part(h, z + F.f.dz, .10)]; base = max([lw * .30] + [max(abs(a), abs(b)) for a, b in foot_]); room = (d / 2 - .02) - (base - y)          # what the foot of the lamp leaves free before it
    for big, n in ((.72, 2), (.6, 1)):
        b = Group("still life"); T.books(b, (0, 0, 0), n, seed=20 + k, tones=F.D.get("books", ("#d8cfc0",)), big=big); lo, hi = bounds(b); bw, bd = hi[:2] - lo[:2]; X = [q for q in np.linspace(-w / 2 + bw / 2 + .015, w / 2 - bw / 2 - .015, 7) if w > bw + .03]; Y = [q for q in np.linspace(-d / 2 + bd / 2 + .015, d / 2 - bd / 2 - .015, 7) if d > bd + .03]
        hit = next(((q, s) for s in Y for q in sorted(X, key=lambda q: -q * e) if max(abs(q - x) - bw / 2 - base, abs(s - y) - bd / 2 - base) > .03), None)
        if hit: c = (lo + hi)[:2] / 2; q = F.off(i, hit[0] - c[0], hit[1] - c[1]); F.put(b, *q, z, i.face); return
        [bpy.data.objects.remove(o) for o in b.obs]


def low_part(h, z, high):
    """half widths of the foot of a placed lamp"""
    import bpy
    bpy.context.view_layer.update(); out = []; c = h.root.matrix_world.translation
    for o in h.obs:
        if o.type != "MESH": continue
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; k = v[:, 2] < z + high
        if k.any(): r = float(np.hypot(v[k, 0] - c.x, v[k, 1] - c.y).max()); out.append((r, r))
    return out


def low_lamps(F, r, c, most=2):
    """a room too low for a hanging lamp: a flat one at the ceiling, or where that is a slope two small ones on the walls"""
    if "lamp_over" in vars(F): return                           # a floor seen from above has no lamps (dress/floors.py)
    h = F.ray((*c, r.z0 + .5), (0, 0, 1), 6)
    if h and abs(h[1][2]) > .99 and h[0] > 1.5: g = Group("pendant_hall"); m = F.S["metal"]; g.lathe([(.146, -.020), (.150, -.018), (.150, 0)], m, n=72); g.lathe([(.142 * math.cos(a), -.016 - .050 * math.sin(a)) for a in np.linspace(0, math.pi / 2 - .004, 16)][::-1], T.opal(10, .08, 2900), n=72).visible_shadow = False; F._small_light(g, (0, 0, -.075), 10, 2900, .07); return F.put(g, *c, r.z0 + .5 + h[0], 0)
    return wall_lamps(F, r, most)


def wall_lamps(F, r, most=2, watt=16):
    n = 0
    for e, t0, t1 in F.free_walls(r, .5):
        p = e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * (t0 + t1) / 2; z = next((z for z in (1.95, 1.75, 1.55) if (s := F.flat(p, e[2], r.z0 + z, .25, .5)) and (h := F.ray((*(p + e[2] * .15), r.z0 + z), (0, 0, 1), 9)) and h[0] > .25 and F.ray((*(p + e[2] * .05), r.z0 + z), (*e[2], 0), .7) is None and not any(b @ s[1] > .9 and np.linalg.norm(q - s[0]) < k / 2 + .22 for q, b, k in getattr(F, "prints", {}).get(r.key, []))), None)
        if z: g = Group("wall lamp"); W.sconce(g, F.S, F.D.get("sconce", "tube"), watt=watt); F.stick(g, s, r.z0 + z); n += 1
        if n == most: break
    return n


# ------------------------------------------------------------------ windows
def together(F, r, q):
    """openings side by side in one wall, less than 45 cm apart, are dressed as one: curtains at the outer ends only -> (the whole opening, is q its first one)"""
    u = (q.b - q.a) / q.w; near = [g for g in F.gap[r.key] if g.glass and g.z1 - g.z0 > .8 and g.n @ q.n > .99 and abs((g.mid - q.mid) @ q.n) < .30 and F.hangs(r, g)]; S = sorted((((g.a - q.a) @ u, (g.b - q.a) @ u, g) for g in near), key=lambda k: k[0]); row = []
    for s in S:
        if row and s[0] - max(k[1] for k in row) > .45:
            if any(k[2] is q for k in row): break
            row = []
        row.append(s)
    if len(row) < 2: return q, True
    d = max(((k[2].a - q.a) @ q.n) for k in row); return type(q)(q.a + u * row[0][0] + q.n * d, q.a + u * max(k[1] for k in row) + q.n * d, q.n, min(k[2].z0 for k in row), max(k[2].z1 for k in row), True, q.deep), row[0][2] is q


def beside(F, r, q, most=.60, seats=True):
    """how much plain wall there is on both sides of an opening for a gathered curtain: up to a corner, a column, another opening, furniture that stands at the wall, a curtain that hangs there already"""
    u = (q.b - q.a) / q.w; hung = F.__dict__.setdefault("hung", {}).setdefault(r.key, []); inside = r.area.buffer(.004); tall = [turned(i.x, i.y, i.w, i.d, i.face).buffer(.03) for i in F.items if i.room == r.key and i.kind in ("desk", "dresser", "night", "bed1", "bed2", "closet", "shelf", "worktop", "run", "tall", "tv")]; soft = [foot(F, i)[0].buffer(.04) for i in F.items if seats and i.room == r.key and i.kind in SEATS and i.kind in (*F.P, "sofa_corner")]; other = [LineString([g.a, g.b]).buffer(.05) for g in F.gap[r.key] if np.linalg.norm(g.mid - q.mid) > (g.w + q.w) / 2 - .02 or abs(g.n @ q.n) < .9]; z = min(q.z1 - .15, r.z0 + 1.9); flat0 = None
    def side(p, v):
        last = 0.0
        for k in np.arange(.02, most + .001, .02):
            c = p + v * k; f = Point(c + q.n * .10)
            if not inside.contains(Point(c + q.n * .06)) or any(t.contains(f) for t in tall + hung) or any(t.intersects(LineString([c + q.n * .03, c + q.n * .20])) for t in soft) or any(o.contains(Point(c)) for o in other): break
            s = F.ray((*(c + q.n * .5), z), (*-q.n, 0), .8)
            if (s is None or s[2] not in ("wall", "column", "beam") or s[0] > .56) and k < .17: continue          # the frame reaches on behind the edge of the wall
            if s is None or s[2] not in ("wall", "column", "beam") or .5 - s[0] > .05: break
            last = float(k)
        return max(0.0, last - .015)
    return side(q.a, -u), side(q.b, u)


def corners(F, r, q, lo, hi, off=.148):
    """where the rod of a window ends beside a corner of the room: clear of the other wall; and when a window stands on that wall too, the two rods meet in the corner and make one"""
    u = (q.b - q.a) / q.w; joint = [False, False]; z = q.z1 - .1
    for e, p in ((0, q.a), (1, q.b)):
        v = u if e else -u; s = F.ray((*(p + q.n * .20 - v * .02), z), (*v, 0), .75)
        if s is None: continue
        d = s[0] - .02; c = p + v * d; near = any(g is not q and g.glass and abs(g.n @ q.n) < .3 and min(np.linalg.norm(k - c) for k in (g.a, g.b)) < .55 for g in F.gap[r.key]); joint[e] = near; most = d - off if near else d - .10
        if e: hi = q.w + most if near else min(hi, q.w + most)
        else: lo = -most if near else max(lo, -most)
    return lo, hi, tuple(joint)


def drapes(F, g, W_, h, seed, sheer, rail, left, right, glass, part=0.0, joint=(False, False)):
    """rod or slim track of the length W_, a gathered curtain at one or both ends, close to the wall a fine sheer over the glass that glides in its own white track. glass: (from, to) along the rod, measured from its middle"""
    m = F.S[rail]; s = F.S; y = -.148 if sheer else -.095; slim = rail == "trim"; z = h + (.011 if slim else .042); X = W_ / 2
    if slim: g.block((-X - .01, y - .011, h + .003), (X + .01, y + .011, h + .019), m, .002)
    else: g.tube([(-X - .04 * (not joint[0]), y, z), (X + .04 * (not joint[1]), y, z)], .011, m); [g.lathe([(.0, -.005), (.018, 0), (.022, .014), (.018, .03), (0, .034)] if not j else [(.0005, -.0135), (.009, -.0105), (.0135, 0), (.009, .0105), (.0005, .0135)], m, at=(x, y, z - .015 * (not j)), n=24) for x, j in ((-X - .045 * (not joint[0]), joint[0]), (X + .045 * (not joint[1]), joint[1]))]
    [g.tube([(x, y, z), (x, -.004, z)], .007, m) for x in np.linspace(-X + .05, X - .05, max(2, math.ceil(W_ / 1.6) + (W_ > 1.6)))]
    def put(q, x, y): [setattr(o, "location", (o.location.x + x, o.location.y + y, o.location.z)) for o in q.obs]; g.obs.extend(q.obs)
    for k, (c, x) in enumerate(((left, -X + left / 2), (right, X - right / 2))):
        if c: q = Group(g.name, g.col); T.curtain(q, round(c, 2), h, s, "curtain", seed * 7 + k, 2.0 + .15 * (seed + k & 1), wall=-y - .085 * sheer, track=slim); put(q, x, y)
    if sheer:
        a, b = max(-X + .02, glass[0] - .06), min(X - .02, glass[1] + .06); ws = (b - a) * (1 - (part if b - a > 1.5 else 0)); c = (a + b) / 2 + (b - a - ws) / 2 * (1 if seed % 2 else -1); q = Group(g.name, g.col); T.curtain(q, round(ws, 2), h - .01, s if "sheer" in s else dict(s, sheer=s["curtain"]), "sheer", seed * 7 + 5, 1.45 + .5 * part, wall=.046, track=True); put(q, c, -.046); [o.__setitem__("sheer", 1) for o in q.obs]; t = s.get("trim", T.WHITE)          # marked: on the copies of a floor every window gets its own (life)
        slim and g.block((a - .02, -.054, h + .003), (b + .02, -.038, h + .015), t, .002); slim or g.tube([(a - .02, -.046, h + .008), (b + .02, -.046, h + .008)], .0065, m, n=20); [g.tube([(x, -.046, h + .009), (x, -.004, h + .009)], .004, t if slim else m, n=10) for x in np.linspace(a + .10, b - .10, max(2, round((b - a) / .8)))]


def life(F, rooms, places=(None,), seed=0, kind=None):
    """windows as the street sees them, in every flat others: a light cloth of few points behind each one, closed, half open or drawn to both sides, a blind at another height, now and then the thick curtain closed or nothing at all, a standing lamp in some rooms. One mesh for each material of a house. rooms: which; places: None = here, or matrices (world to world) for floors that are copies of this one; kind: what a room is, where the project calls it a store"""
    s = F.S; kind = kind or (lambda k: F.s["kinds"][k]); thin, thick, m = dict(s.get("sheer", s["curtain"]), colour="#f4f1ea", open=.08, glow=.30), s["curtain"], s["metal"]; W_ = [(r, q) for k in rooms for r in [F.rooms[k]] if kind(k) not in ("garage", "store", "hall", "stairs", "technical", "lift", "shop", None) for q in F.gap[k] if q.glass and q.z1 - q.z0 > .5 and q.w > .35 and q.w < 5 and F.hangs(r, q)]; made = []
    for n, M in enumerate(places):
        g = Group("window cloth")
        with g.one():
            for j, (r, q) in enumerate(W_):
                rng = np.random.default_rng([seed, n, sum(map(ord, r.key)) % 9973, j]); u = (q.b - q.a) / q.w; a, b = .03, q.w - .03; top = q.z1 + .06; low = max(r.z0 + .02, q.z0 - .20); wet = kind(r.key) in ("bath", "kitchen", "laundry"); small = q.z1 - q.z0 < .9; out = F.proud(r, q, a, b, top, .25)[0]          # clear of the casing and the sill
                def fall(x0, x1, mat, d=.045, gather=1.4, amp=.016):
                    t = np.linspace(0, 1, max(8, int((x1 - x0) * gather / .028))); f, p = (x1 - x0) * gather / .14, rng.uniform(0, 6.28); X = []
                    for z, k in ((top, .55), (top - .4 * (top - low), 1.0), (low, 1.15)): y = d + amp * k * np.sin(2 * math.pi * f * t + p) + .35 * amp * k * np.sin(2 * math.pi * f * .37 * t + 2 * p); c = q.a + np.outer(x0 + (x1 - x0) * t, u) + np.outer(y + out, q.n); X.append(np.c_[c, np.full(len(t), z)])
                    X = np.array(X); g.sheet(X, np.dstack([np.broadcast_to(t * (x1 - x0) * gather, X.shape[:2]), X[..., 2]]), mat)
                w = b - a; c = rng.random(); lamp = False
                if wet or small or c < .10:                     # a blind, seldom at the height of its neighbour
                    k = float(rng.choice([0, .18, .32, .45, .62, 1.0], p=[.16, .20, .20, .16, .14, .14])); d = -(q.deep - .05) if q.deep > .12 else .018 + out; z = q.z1 + .02 - k * (q.z1 - q.z0)
                    if k: A, B = q.a + u * (a + .02) + q.n * d, q.a + u * (b - .02) + q.n * d; mat = thin if rng.random() < .6 else thick; g.sheet(np.array([[(*A, q.z1 + .02), (*B, q.z1 + .02)], [(*A, z), (*B, z)]]), np.array([[(0, 0), (w, 0)], [(0, q.z1 - z), (w, q.z1 - z)]]), mat)
                elif c < .46: fall(a, b, thin)                   # closed
                elif c < .76: k = float(rng.uniform(.35, .72)); e = rng.random() < .5; fall(a if e else b - k * w, a + k * w if e else b, thin, gather=1.4 / k ** .5, amp=.026); lamp = True
                elif c < .92: k = float(rng.uniform(.16, .30)); l = float(rng.uniform(.8, 1.3)); fall(a, a + k * w, thin, gather=2.6, amp=.036); fall(b - k * l * w, b, thin, gather=2.6, amp=.036); lamp = True
                elif c < .96: fall(a, b, thick, .06)
                else: lamp = True
                if lamp and rng.random() < .45:
                    p = q.a + u * rng.uniform(.3, .7) * q.w + q.n * rng.uniform(.7, 1.3)
                    if r.area.buffer(-.25).contains(Point(p)): h = float(rng.uniform(1.35, 1.6)); g.tube([(*p, r.z0), (*p, r.z0 + h)], .010, m, n=8); g.lathe([(.18, h), (.13, h + .24)], dict(kind="glow", kelvin=3000, strength=1.6), at=(*map(float, p), r.z0), n=24, caps=False)
        if not g.obs: continue
        F.lay(g, 0); F.made.remove(g); made += g.obs
        for o in g.obs:
            if M is not None: o.matrix_world = M
    return made


def reveal(F, q):
    """the opening in the wall round a window, inside the casing that lines it, measured on the clay: (from, to) along the gap, its head"""
    u = (q.b - q.a) / q.w; p = q.mid - q.n * max(.012, min(.05, q.deep * .5)); side = []; ok = ("wall", "column", "beam", "slab")
    for e in (-1, 1): D = [F.ray((*p, z), (*(u * e), 0), q.w / 2 + .30) for z in (q.z1 - .20, (q.z0 + q.z1) / 2)]; D = [k[0] for k in D if k and (k[2] in ok or k[2] == "frame" and k[0] > .35 * q.w)]; side.append(min(D) if D else q.w / 2)
    s = F.ray((*p, q.z1 - .20), (0, 0, 1), .6); return q.w / 2 - side[0], q.w / 2 + side[1], q.z1 - .20 + s[0] if s and s[2] in (*ok, "frame") else q.z1


# ------------------------------------------------------------------ bath
def roll(g, x, y, z):
    """a paper roll on a bar that runs along x: it hangs on the bar by its core of grey board, the loose end in front"""
    pap = dict(kind="cloth", tex="hessian_230", dye="#fbfaf7", sheen=.1, relief=.25); z -= .0135
    for p, m in (([(.0215, -.05), (.052, -.05), (.053, -.048), (.053, .048), (.052, .05), (.0215, .05)], pap), ([(.0196, -.0502), (.0215, -.0502), (.0215, .0502), (.0196, .0502), (.0196, -.0502)], dict(kind="lacquer", colour="#a98f6d", gloss=.05))): q = g.lathe(p, m, n=48, caps=False); q.rotation_euler = (0, math.pi / 2, 0); q.location = (x, y, z)
    X = np.array([[(x - .05 + .10 * u, y - .0535 - .002 * math.sin(3 * v), z - .10 * v) for u in np.linspace(0, 1, 8)] for v in np.linspace(0, 1, 12)]); g.sheet(X, np.dstack([X[..., 0], X[..., 2]]), pap)


def roll_holder(g, s, at=(0, 0, 0)):
    """a paper roll at the wall (back at y = 0): one round plate, one arm that turns and carries the roll, a small stop at its end"""
    x, y, z = at; m = s["tap"]; o = g.lathe([(.024, 0), (.024, .006), (.021, .009), (.0005, .009)], m, at=(x - .078, y, z), n=40); o.rotation_euler = (math.pi / 2, 0, 0); g.tube([(x - .078, y - .004, z), (x - .078, y - .064, z), (x + .064, y - .064, z)], .0062, m, soft=2); q = g.lathe([(.0005, 0), (.010, 0), (.010, .005), (.0005, .005)], m, at=(x + .062, y - .064, z), n=28); q.rotation_euler = (0, math.pi / 2, 0); roll(g, x, y - .064, z)


def paper(F, r, i, eyes=True):
    """the place of the paper: on a flat piece of the side wall beside the front of the pan, else on the wall behind it beside the flush plate, else on a stand of its own. A plate never reaches over a corner, a joint of two wall planes or behind another thing, nor hangs right before a camera (eyes), if there is another place"""
    a = math.radians(i.face); u, n = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)]); near = [turned(j.x, j.y, j.w, j.d, j.face) for j in F.items if j.room == r.key and j is not i]
    near += [LineString([q.a, q.b]).buffer(.10) for q in F.gap[r.key]]          # nor beside a door or a window
    near += F.busy.get(r.key, []) if eyes else []
    for f in (.66, .56, .76, .46):
        for e in (1, -1):
            c = np.array(F.off(i, 0, i.d / 2)) + n * f; s = F.ray((*c, i.z + .72), (*(u * e), 0), .72)
            if s and s[2] in ("wall", "column") and not any(LineString([c, c + u * e * s[0]]).buffer(.11).intersects(q) for q in near):
                k = F.flat(c + u * e * (s[0] - .01), -u * e, i.z + .70, .30, .30)
                if k: g = Group("paper"); roll_holder(g, F.S); F.hold(r, *(k[0] + k[1] * .08), .16); return F.stick(g, k, i.z + .72)          # no towel rail over it
    for e in (1, -1):
        c = np.array(F.off(i, e * .34, i.d / 2)); k = F.flat(c, n, i.z + .70, .30, .30)
        if k and r.area.buffer(-.03).contains(LineString([c + n * .07 - u * .10, c + n * .07 + u * .10])) and not any(Point(c + n * .06).buffer(.14).intersects(q) for q in near): g = Group("paper"); roll_holder(g, F.S); F.hold(r, *(k[0] + k[1] * .08), .16); return F.stick(g, k, i.z + .72)
    for f in (.40, .30, .52):
        for e in (1, -1):
            p = np.array(F.off(i, e * .32, i.d / 2 - f)); b = turned(*p, .27, .20, i.face)          # a round foot, a post, one arm at its top
            if r.area.buffer(-.02).contains(b) and not any(b.intersects(q) for q in near) and not any(b.intersects(q) for q in door_zones(F, r, .75, .0)): g = Group("paper stand"); m = F.S["tap"]; g.lathe([(.0005, 0), (.085, 0), (.088, .004), (.088, .012), (.084, .015), (.0005, .015)], m, at=(-.045, 0, 0), n=56); g.tube([(-.045, 0, .012), (-.045, 0, .655), (.105, 0, .655)], .0075, m, soft=2); g.lathe([(.0005, 0), (.0115, 0), (.0115, .006), (.0005, .006)], m, at=(.103, 0, .655), n=28).rotation_euler = (0, math.pi / 2, 0); roll(g, .035, 0, .655); F.hold(r, *p, .16); return F.put(g, *p, i.z, i.face)
    if eyes and F.busy.get(r.key): return paper(F, r, i, False)


def shower_side(F, r, i, g):
    """a window over the tray: pipe, mixer and rain head move from before it to the side wall of the shower"""
    a = math.radians(i.face); u, n = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)]); back = np.array(F.off(i, 0, i.d / 2))
    if not any(q.glass and q.n @ n > .95 and abs((q.mid - back) @ n) < .35 and abs((q.mid - back) @ u) < (q.w + .26) / 2 for q in F.gap[r.key]): return
    for e, k in ((-1, "left"), (1, "right")):
        if k in i.opt.get("glass", ("front",)): continue
        c = np.array(F.off(i, e * i.w / 2, 0)); s = F.flat(c, -u * e, i.z + 1.25, .40, .40)
        if not s: continue
        gapx = (np.array([i.x, i.y]) - s[0]) @ (-u * e) - i.w / 2
        for o in g.obs:                                         # in the frame of the thing: x along the back wall, y from 0 to the room
            if o.type != "MESH": continue
            v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_basis); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            if v[:, 2].min() < .30 or abs(v[:, 0].mean()) > .16 or v[:, 1].min() < -.56 or np.ptp(v[:, 2]) > 1.6: continue
            import mathutils
            o.matrix_basis = mathutils.Matrix.Translation((e * (i.w / 2 + gapx), -i.d / 2, 0)) @ mathutils.Matrix.Rotation(math.pi / 2 * -e, 4, "Z") @ o.matrix_basis
        return


def hand_towel(F, r, places, near=None):
    """a bath too small for a heated rail has a short bar with one towel, or at least a hook. near: a basin: a hook with the hand towel on the wall within reach of it"""
    for w, how in ((.42, "bar"), (.26, "holder"))[near is not None:]:
        at = lambda q: q[0][0] + (q[0][1] - q[0][0]) / np.linalg.norm(q[0][1] - q[0][0]) * q[1]; P = places(w, .10, .85, 1.45); lamp = next((i.w / 2 + .36 for i in F.items if near and (i.x, i.y) == tuple(near) and i.w < .7), .40); P = P if near is None else sorted((q for q in P if lamp < math.dist(at(q), near) < .85), key=lambda q: math.dist(at(q), near))
        if not P: continue
        e, t = P[len(P) // 2 if near is None else 0]; g = Group("towel rail"); m = F.S["tap"]
        if how == "bar": g.tube([(-.19, 0, 1.30), (-.19, -.06, 1.30), (.19, -.06, 1.30), (.19, 0, 1.30)], .0075, m, soft=1); W.towel(g, (0, -.06, 1.30), s=F.S, w=.32, drop=.40, back=.30, seed=3)
        else: g.tube([(-.115, 0, 1.45), (-.115, -.045, 1.45), (.115, -.045, 1.45), (.115, 0, 1.45)], .006, m, soft=1); [g.lathe([(.017, -.006), (.017, 0)], m, at=(x, -.001, 1.45), n=32).__setattr__("rotation_euler", (math.pi / 2, 0, 0)) for x in (-.115, .115)]; W.towel(g, (0, -.045, 1.45), s=F.S, w=.15, drop=.46, back=.40, seed=3, folds=3, bar=.006)          # a holder one sees beside the towel
        return F.wall(g, e, t, r.z0)


# ------------------------------------------------------------------ shops
def shop(F, r, its):
    """a shop as one sees it through its window: a counter at the back wall, open shelves with goods along the free walls, one or two low tables with a few pieces in the middle, a row of quiet lamps. Nothing stands within 90 cm of the glass or of a door"""
    from .layout import Item
    from .furnish import _edges
    seed = sum(map(ord, r.key)); s = F.S; glass = [q for q in F.gap[r.key] if q.glass]; busy = [turned(i.x, i.y, i.w, i.d, i.face).buffer(.5) for i in its]; way = unary_union([LineString([q.a, q.b]).buffer(.9) for q in F.gap[r.key]]) if F.gap[r.key] else Polygon(); light = np.mean([q.mid for q in glass], 0) if glass else np.array(r.area.centroid.coords[0]); far = lambda e, t0, t1: np.linalg.norm(e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * (t0 + t1) / 2 - light)
    clear = lambda e, t: all(LineString([q.a, q.b]).distance(Point(e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * t)) > .9 for q in glass); walls = []
    for e, t0, t1 in F.free_walls(r, 1.3):                      # the part of each wall that stands clear of the glass; a long one carries two or three shelves with air between them
        T_ = [t for t in np.arange(t0, t1 + .01, .1) if clear(e, t)]; a, b = (T_[0], T_[-1]) if T_ else (0, 0); n = max(1, round((b - a) / 4.2)) if b - a > 4.8 else 1; walls += [(e, float(a + (b - a) * k / n + (.25 if k else 0)), float(a + (b - a) * (k + 1) / n - (.25 if k < n - 1 else 0))) for k in range(n) if (b - a) / n > 1.3]
    walls.sort(key=lambda k: -far(*k)); shelves = []; solid = lambda f: not r.area.buffer(-.02).contains(f) or f.intersects(way) or any(f.intersects(b) for b in busy); level = lambda f: F.level(r, f)
    if not any(i.kind == "reception" for i in its) and walls:   # the counter, 1.1 m before the wall that is farthest from the street, a shelf behind it
        for e, t0, t1 in walls[:4]:
            u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); w = min(t1 - t0 - .3, 2.2); c = e[0] + u * (t0 + t1) / 2 + e[2] * 1.55; a = math.degrees(math.atan2(e[2][0], -e[2][1])); f = turned(*c, w, .62, a)
            if w > 1.1 and not solid(f) and level(f): F.reception(r, Item("reception", r.key, *map(float, c), w, .62, a, r.z0)); busy.append(f.buffer(.75)); break
    n = 0
    for k, (e, t0, t1) in enumerate(walls):
        u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); a = math.degrees(math.atan2(e[2][0], -e[2][1])); hit = None
        for p, q in ((0, 0), (.55, 0), (0, .55), (.55, .55)):   # where another shelf stands in the corner it begins half a metre further on
            w = min(t1 - t0 - p - q - .2, 3.6); c = e[0] + u * (t0 + p + t1 - q) / 2 + e[2] * .21; f = turned(*c, w, .38, a) if w > .9 else None
            if f and r.area.buffer(.01).contains(f) and not f.intersects(way) and not any(f.intersects(turned(i.x, i.y, i.w, i.d, i.face)) for i in its) and not any(f.buffer(.25).intersects(s_) for s_ in shelves) and level(f): hit = 1; break
        if n >= 8 or not hit: continue
        goods(F, r, *c, w, .38, a, seed * 31 + 7 * k); busy.append(f.buffer(.75)); shelves.append(f); n += 1
    free = r.area.buffer(-.9) - way - unary_union(busy); P = []
    no = 3 * [k for k in F.rooms if F.s["kinds"][k] == "shop"].index(r.key) if F.s["kinds"].get(r.key) == "shop" else seed          # the next shop goes on where this one ends: no table twice
    for _ in range(int(np.clip(r.area.area / 20, 1, 6))):          # a table for every 20 m2
        import shapely
        free = free - unary_union([Point(p).buffer(1.9) for p in P[-1:]])
        if free.is_empty or free.area < .3: break
        q = max(getattr(free, "geoms", [free]), key=lambda k: k.area); c = shapely.maximum_inscribed_circle(q).coords[0] if q.area > .05 else None
        if c is None: break
        rr = q.minimum_rotated_rectangle.exterior.coords; b = max(zip(rr, rr[1:]), key=lambda k: math.dist(*k)); a = math.degrees(math.atan2(b[1][1] - b[0][1], b[1][0] - b[0][0])); f = turned(*c, 1.5, .8, a)
        if not level(f): P.append(c); continue
        display(F, r, *c, a, no + len(P)); P.append(c)
        if "pendant_table" in F.P or "pendant" in F.P: lamp(F, Item("dining", r.key, *map(float, c), 1.5, .8, a, r.z0), r, .75, 2)
    m = 0; doors = [Polygon([q.a, q.b, q.b + q.n * 1.1, q.a + q.n * 1.1]).buffer(.15) for q in F.gap[r.key] if not q.glass or is_door(F, r, q)]; eyes = F.busy.get(r.key, []); stand = [turned(i.x, i.y, i.w, i.d, i.face) for i in its]          # low plinths behind the panes: what the street sees first
    for q in sorted((q for q in glass if q.w > 1.1 and not is_door(F, r, q) and r.z0 + .15 < q.z0 < r.z0 + 1.0), key=lambda q: -q.w):
        u = (q.b - q.a) / q.w; w = min(q.w - .3, 1.5)
        for t in sorted(np.arange(w / 2, q.w - w / 2 + .01, .15), key=lambda t: abs(t - q.w / 2)):
            c = q.a + u * t + q.n * .42; a = math.degrees(math.atan2(-q.n[0], q.n[1])); f = turned(*c, w, .42, a)
            if m < 2 and r.area.buffer(-.02).contains(f) and level(f) and not any(f.intersects(k) for k in doors + stand) and not any(f.buffer(.7).intersects(k) for k in shelves + eyes) and not any(f.distance(Point(p)) < 1.5 for p in P): plinth(F, r, *c, w, a, no + m); m += 1; break
    return bool(n or P)


def plinth(F, r, x, y, w, face, seed):
    """a low display at a shop window: a box of wood, on it two or three large pieces; its front looks to the street"""
    g = Group("podium"); s = F.S; g.block((-w / 2, -.21, .03), (w / 2, .21, .36), s["wood"], .003); g.block((-w / 2 + .03, -.18, 0), (w / 2 - .03, .18, .031), T.BLACK, 0); F.put(g, x, y, r.z0, face); h = Group("still life"); e = 1 if seed % 2 else -1; bunch(F, h, (e * w * .30, .02, 0), ("tall", "jug")[seed % 2], s["pot"], 1.05, .60, 9, seed=20 + seed)
    if seed % 3 == 0: T.vase(h, (-e * w * .12, -.04, 0), T.VASES["round"], s["pot2"], 1.0); T.bowl(h, (-e * w * .34, .03, 0), .13, .06, s["pot"])
    elif seed % 3 == 1: basket(h, (-e * w * .24, 0, 0), .34, .30, .22, s); W.rolls(h, (-e * w * .24, 0, .10), .28, s, n=2, r=.055, l=.26)
    else: T.books(h, (-e * w * .10, -.02, 0), 4, seed=seed, tones=F.D.get("books", ("#d8cfc0",)), big=1.1); T.vase(h, (-e * w * .34, .03, 0), T.VASES["bottle"], s["pot2"], 1.0)
    F.put(h, x, y, r.z0 + .36, face)


def basket(g, at, w, d, h, s):
    """an open basket of woven cane"""
    x, y, z = at; k = lambda a, v: np.c_[outline(w * a, d * a, .06, 5) + (x, y), np.full(len(outline(w, d, .06, 5)), z + v)]; g.loft([k(.84, .001), k(.95, h * .55), k(1.0, h), k(.955, h), k(.90, h * .55), k(.80, .012)], s.get("cane", dict(kind="cane", colour="#b58f60")), smooth=50)


def goods(F, r, x, y, w, d, face, seed):
    """an open shelf in a shop: folded cloth, boxes, bowls, bottles and baskets in groups, with air between them"""
    g = Group("bookcase"); s = F.S; m, k = s["wood"], s["metal"]; X = w / 2; H = min(2.05, r.z1 - r.z0 - .15); rows = 5; h = (H - .10) / rows; n = max(1, round(w / 1.0)); L = w / n; rng = np.random.default_rng(seed); tones = [s[q] for q in ("linen", "accent", "wool", "sheet") if q in s]; pots = [s[q] for q in ("pot", "pot2") if q in s]; card = [dict(kind="lacquer", colour=c, gloss=.15) for c in ("#c7b79c", "#e6e0d4", "#8d8578", "#5d6259")]
    [g.block((-X + i * L - .012, y_ - .012, 0), (-X + i * L + .012, y_ + .012, H), k, .001) for i in range(n + 1) for y_ in (-d / 2 + .02, d / 2 - .02)]; [g.block((-X, -d / 2, .10 + q * h), (X, d / 2, .125 + q * h), m, .001, grain=0) for q in range(rows)]; g.block((-X, -d / 2, H - .02), (X, d / 2, H), m, .001, grain=0)
    things = ("cloth", "box", "vase", "bowl", "books", "basket", "row"); main = [int(v) for v in rng.permutation(len(things))]; tone = F.D.get("books", ("#d8cfc0",))
    for i in range(n):                                          # each bay is another corner of the shop: two kinds of goods lead, a third comes in between, one board stays almost empty
        lead = [things[main[(i * 2 + k) % len(things)]] for k in range(3)]; calm = int(rng.integers(rows))
        for q in range(rows):
            z = .125 + q * h + .0005; x0 = -X + i * L + .05 + float(rng.uniform(0, .10)); end = -X + (i + 1) * L - .05; got = 0; last = None
            while x0 < end - .16 and not (q == calm and got):
                what = next(k for k in [lead[int(rng.choice(3, p=[.45, .33, .22]))] for _ in range(6)] + ["bowl", "vase"] if k != last); last = what; got += 1; wide = min(float(rng.uniform(.24, .34)), end - x0); a = x0 + wide / 2; pot = pots[int(rng.integers(len(pots)))]
                if what == "cloth": t = tones[int(rng.integers(len(tones)))] if tones else card[0]; deep = float(rng.uniform(.11, .135)); [T.pad(g, (a - wide * .44, -deep + rng.uniform(-.006, .006), z + j * .030), (a + wide * .44, deep, z + .029 + j * .030), t, .010, .002) for j in range(int(rng.integers(1, 6)))]
                elif what == "box":
                    top = z
                    for j in range(int(rng.integers(1, 3))):    # one box, or a smaller one on a larger one
                        b = card[int(rng.integers(4))]; e = float(rng.uniform(.08, .20 if j == 0 else .10)); c = wide * (.42 - .08 * j)
                        if top + e + .03 > z + h - .05: break
                        g.block((a - c, -.13 + .02 * j, top), (a + c, .13 - .02 * j, top + e), b, .002); g.block((a - c - .003, -.133 + .02 * j, top + e), (a + c + .003, .133 - .02 * j, top + e + .022), b, .002); top += e + .0225
                elif what == "vase": T.vase(g, (a, float(rng.uniform(-.03, .03)), z), T.VASES[str(rng.choice(["bottle", "round", "jug"]))], pot, min(float(rng.uniform(.6, .95)), (h - .06) / .31)); wide = .20 if wide > .28 else wide
                elif what == "bowl": k = float(rng.uniform(.07, .115)); [T.bowl(g, (a, 0, z + .5 * k * .4 * j), k, .5 * k, pot, t=.004) for j in range(int(rng.integers(1, 5)))]
                elif what == "books": wide = T.books(g, (x0 + .01, 0, z), int(rng.integers(4, 9)), lying=False, seed=int(rng.integers(999)), tones=tone) if rng.random() < .6 and end - x0 > .30 else (T.books(g, (a, 0, z), int(rng.integers(2, 5)), seed=int(rng.integers(999)), tones=tone, big=.8), wide)[1]
                elif what == "basket": basket(g, (a, 0, z), wide * .88, .26, float(rng.uniform(.12, .19)), s)
                else: k = int(rng.integers(2, 4)); size = float(rng.uniform(.36, .52)); [T.vase(g, (x0 + .05 + .098 * j, float(rng.uniform(-.02, .02)), z), T.VASES["tall" if rng.random() < .5 else "bottle"], pot, size) for j in range(k) if x0 + .05 + .098 * j < end - .04]; wide = .10 * k
                x0 += wide + float(rng.uniform(.03, .20))
    F.put(g, x, y, r.z0, face)


def display(F, r, x, y, face, seed):
    """a table in the middle of a shop. seed: its number in the building; six tables carry six different things, the seventh the first again with other places and numbers; one of the six is almost empty"""
    from .furnish import cup
    g = Group("table"); top_table(g, 1.5, .8, F.S, F.D); F.put(g, x, y, r.z0, face); h = Group("still life"); s = F.S; rng = np.random.default_rng([seed, 5]); e = 1 if (seed // 6 + seed) % 2 else -1; q = lambda a: float(rng.uniform(-a, a)); t = [s[k] for k in ("linen", "accent", "sheet", "wool") if k in s]; tone = F.D.get("books", ("#d8cfc0",))
    pile = lambda x_, y_, n, k, w=.28: [T.pad(h, (x_ - w / 2 + q(.004), y_ - .14, j * .030), (x_ + w / 2, y_ + .14, .029 + j * .030), t[(k + j // 2) % len(t)], .010, .002) for j in range(n)]
    if seed % 6 == 0: T.vase(h, (e * .50, .12 + q(.04), 0), T.VASES["jug"], s["pot"], 1.0); T.vase(h, (e * .30, -.10 + q(.04), 0), T.VASES["round"], s["pot2"], .8); T.vase(h, (e * .12, .16, 0), T.VASES["bottle"], s["pot"], .75); T.bowl(h, (-e * .42, q(.08), 0), .16, .07, s["pot2"])
    elif seed % 6 == 1: pile(e * .48, .10, 6 + seed % 3, 0); pile(e * .14, -.06, 3, 2); pile(-e * .20, .14, 2, 3, .36); [T.candle(h, (-e * (.50 + .10 * k), -.12 + .10 * k, 0), .16 - .05 * k, holder=s["metal"]) for k in range(2)]
    elif seed % 6 == 2: T.bowl(h, (e * .22 + q(.06), .04, 0), .19, .08, s["pot"]); T.books(h, (-e * .46, -.10, 0), 1, seed=seed, tones=tone)          # almost empty
    elif seed % 6 == 3: basket(h, (e * .42, .04, 0), .44, .32, .20, s); W.rolls(h, (e * .42, .04, .09), .36, s, n=3, r=.056, l=.27); bunch(F, h, (-e * .10, .14, 0), "jug", s["pot"], .9, .48, 9, seed=seed); T.bowl(h, (-e * .48, -.08, 0), .09, .05, s["pot2"])
    elif seed % 6 == 4: [cup(h, (e * (.24 + .13 * i), -.16 + .13 * j, 0), s[("pot", "pot2")[(i + j) % 2]]) for i in range(3) for j in range(2 + (i == 0))]; [T.bowl(h, (-e * .16, .10, .016 * j), .13, .022, s["pot"], t=.005) for j in range(6)]; [T.bowl(h, (-e * .46, -.04, .030 * j), .085, .05, s["pot2"], t=.004) for j in range(4)]
    else: b = [dict(kind="lacquer", colour=c, gloss=.15) for c in ("#c7b79c", "#e6e0d4", "#8d8578")]; [(h.block((x_ - w / 2, -w * .4 + y_, z), (x_ + w / 2, w * .4 + y_, z + .11), b[k], .002), h.block((x_ - w / 2 - .003, -w * .4 - .003 + y_, z + .11), (x_ + w / 2 + .003, w * .4 + .003 + y_, z + .135), b[k], .002)) for k, (x_, y_, z, w) in enumerate(((e * .44, .06, 0, .34), (e * .46, .05, .1355, .25), (e * .10, -.12, 0, .22)))]; T.books(h, (-e * .22, .10, 0), 4, seed=seed, tones=tone); T.vase(h, (-e * .52, -.04, 0), T.VASES["tall"], s["pot2"], .8)
    F.put(h, x, y, r.z0 + .75, face)


# ------------------------------------------------------------------ the check
def check(F, L, say=print):
    """places nobody can use, on the finished room: chairs that cannot be pulled out, seats without room for legs, doors behind furniture. L: [(name, footprint, z0, z1, thing)] -> [(room, what, why, place)]"""
    bad = []
    for r in F.rooms.values():
        if not any(i.room == r.key for i in F.items): continue
        H = [q for q in L if r.z0 - .1 < q[2] < r.z0 + 1.0 and r.area.buffer(.1).contains(q[1].centroid)]; big = [q for q in H if q[3] - q[2] > .25 and q[0] in ("sofa3", "sofa2", "sofa_corner", "armchair", "coffee", "table", "table_small", "counter", "tall units", "wardrobe", "media", "bed", "desk", "side", "console", "bench", "dresser", "bookcase", "plant", "plant2", "floorlamp", "sideboard", "reception")]; T_ = [q for q in H if q[0] in ("table", "table_small", "meeting")]
        def front(q):
            o = q[4].root.matrix_world; a, b = F.f.into(np.array([[*o.translation][:2], [*(o @ __import__("mathutils").Vector((0, -1, 0)))][:2]])); v = b - a; return a, v / np.linalg.norm(v)
        at = lambda q: tuple(np.round(q[1].centroid.coords[0], 2).tolist())
        for q in H:
            if q[0] in ("chair", "chair_meeting") and T_:
                c, v = front(q); d = max(float((c - np.asarray(p)) @ v) for p in q[1].exterior.coords); way = LineString([c - v * (d + .02), c - v * (d + .50)]).buffer(.17, cap_style=2); hit = [k[0] for k in big if k[1].intersection(way).area > .012]
                if hit: bad.append((r.key, "chair", f"less than 50 cm behind it ({hit[0]})", at(q)))
                elif not r.area.buffer(.06).contains(LineString([c - v * d, c - v * (d + .12)])): bad.append((r.key, "chair", "stands against a wall", at(q)))
            if q[0] in SEATS or q[0].startswith("sofa"):
                c, v = front(q); u = np.array([-v[1], v[0]]); P = np.asarray(q[1].exterior.coords); d, w = float(((P - c) @ v).max()), float(np.abs((P - c) @ u).max()); zone = Polygon([c + v * (d + .02) + u * w * k for k in (-.8, .8)] + [c + v * (d + .36) + u * w * k for k in (.8, -.8)]); hit = [k[0] for k in big if k is not q and k[1].intersection(zone).area > .03]
                if hit: bad.append((r.key, q[0], f"no room for legs ({hit[0]})", at(q)))
        shut = door_zones(F, r, .75, .10, wide=True)
        for q in big:                                           # small things and chairs right before a door, also where a way of 75 cm is left beside them
            if q[0] in ("side", "plant", "plant2", "floorlamp", "armchair") and (a := max([z.intersection(q[1]).area for z in shut] + [0])) > (.03 if q[0].startswith("plant") else .006): bad.append((r.key, q[0], "stands before a door", at(q)))
        for q in H:                                             # cloth of the curtains: near its wall, in no piece of furniture
            if q[0] != "curtains": continue
            for o in q[4].obs:
                if o.type != "MESH" or not len(o.data.vertices): continue
                v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_world); v = v.reshape(-1, 3)[::7] @ M[:3, :3].T + M[:3, 3]
                if len(v) < 40 or np.ptp(v[:, 2]) < 1: continue
                f = MultiPoint(F.f.into(v[:, :2])).convex_hull; off = r.area.exterior.distance(f)
                if off > .30: bad.append((r.key, "curtains", f"hang {off * 100:.0f} cm off the wall", at(q)))
                for k in big:
                    if k[0] not in ("plant", "plant2", "counter", "tall units", "wardrobe") and k[1].intersection(f).area > (.08 if k[0].startswith("sofa") or k[0] == "floorlamp" else .006): bad.append((r.key, k[0], "stands in the curtain", at(k)))
        for k in ways(F, r):
            hit = [q for q in big if q[1].intersection(k[0]).area > .004]
            if hit and blocked(k, [q[1] for q in hit]): bad.append((r.key, hit[0][0], f"stands before a door, less than {k[1] * 100:.0f} cm free", tuple(np.round(k[0].centroid.coords[0], 2).tolist())))
    say(f"use: {len(bad)} places nobody can use"); [say("  !", *b) for b in bad]; return bad
