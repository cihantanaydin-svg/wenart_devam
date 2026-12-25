"""What makes a furnished room usable, the same in every style: room behind a chair, legs before a sofa, free doors, lamps of the right size over a table, curtains beside the glass, shops with goods in them. Called by furnish.py; F is its Furnish"""
from __future__ import annotations
import math
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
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


def ways(F, r, far=.68):
    """the floor before every door: of an inner door its whole width; of a glass door to a balcony one leaf, at least 75 cm -> [(all of it, how wide the free way must be)]"""
    out = []
    for q in F.gap[r.key]:
        if q.glass and (not is_door(F, r, q) or q.w > 3.0): continue          # a glass wall is no door
        u = (q.b - q.a) / q.w; k = -.02 if q.glass else .02; a, b = q.a + u * k, q.b - u * k; out.append((Polygon([a, b, b + q.n * far, a + q.n * far]), min(q.w - .06, .75), a, u, q.n))
    return out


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
    table = [turned(ct.x, ct.y, *size(F, "coffee", ct.w)[:2], ct.face)] if ct and "coffee" in F.P else []
    for i in arms:
        rest = [foot(F, j)[0] for j in sofas + arms if j is not i]; W_ = ways(F, r)
        def bad(x, y):
            i_ = Item(i.kind, i.room, x, y, i.w, i.d, i.face); P, _, _ = foot(F, i_); L = legs(F, i_, .40)
            return not inside.contains(P) or any(P.buffer(.08).intersects(q) for q in rest + other + table) or any(L.intersection(q).area > .02 for q in rest + other) or any(legs(F, i_, .36).intersection(q).area > .022 for q in table) or any(q.intersection(P).area > .02 for q in chairs_out(F, r, its)) or any(k[0].intersection(P).area > .02 for k in W_)
        if not bad(i.x, i.y): continue
        spots = sorted(((dx, dy) for dx in np.arange(-1.5, 1.51, .1) for dy in np.arange(-1.5, 1.51, .1)), key=lambda q: math.hypot(*q)); hit = next(((i.x + dx, i.y + dy) for dx, dy in spots if not bad(i.x + dx, i.y + dy)), None)
        if hit: say(f"armchair moved {math.dist(hit, (i.x, i.y)) * 100:.0f} cm: it stood in a way"); i.x, i.y = map(float, hit)
        else: its.remove(i); F.items = [j for j in F.items if j is not i]; say("armchair left out: no place where one can sit and pass")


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
    soft = [foot(F, i)[0] for i in F.items if i.room == r.key and i.kind in SEATS]; wall = r.area.buffer(.03); out = []
    for dx, dy, a in P:
        p = np.array(F.off(it, dx, dy)); v = np.array(F.off(it, dx * 9 if a in (90, 270) else dx, dy * 9 if a in (0, 180) else dy)) - p; v = v / max(np.linalg.norm(v), 1e-9); back = cd / 2; edge = far if a in (0, 180) else e; way = LineString([p + v * (back - .02), p + v * (back + .58)]).buffer(cw * .36, cap_style=2)          # behind the back of the chair
        room = min(LineString([p, p + v * 3]).intersection(wall.exterior).distance(Point(p)), 9) if wall.contains(Point(p)) else 0
        if room + edge < .60 or room < back + .14 or any(way.intersects(q) for q in soft): continue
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


def rug_under(F, r, f):
    """the rug under a dining table: 70 cm beyond it on every side, but never under a wall and never on the rug beside it; None where too little of it would be left"""
    x0, y0, x1, y1 = r.area.bounds; q = [max(f[0] - .75, x0 + .12), max(f[1] - .70, y0 + .12), min(f[2] + .75, x1 - .12), min(f[3] + .70, y1 - .12)]; b = getattr(F, "busy_rug", {}).get(r.key); k = F.D.get("rug_dining") or {}
    if b and (k.get("art"), k.get("mark")) == (F.D["rug"].get("art"), F.D["rug"].get("mark")): return None          # not the same rug twice in one room
    if b and q[0] < b[2] and q[2] > b[0] and q[1] < b[3] and q[3] > b[1]:
        cut = [(b[2] - q[0], 0, b[2] + .10), (b[3] - q[1], 1, b[3] + .10), (q[2] - b[0], 2, b[0] - .10), (q[3] - b[1], 3, b[1] - .10)]; _, k, v = min(cut); q[k] = v
    ok = q[0] < f[0] - .15 and q[1] < f[1] - .15 and q[2] > f[2] + .15 and q[3] > f[3] + .15 and r.area.buffer(.02).contains(box(*q)); return q if ok else None


def lamp(F, i, r, top, n=2, name="pendant_table"):
    """the lamps over a table: a shade not wider than about half the table (at most 55 cm), its lower edge 75 cm over the top, two of them only where they hang well apart. -> places along the table"""
    name = name if name in F.P else "pendant"; p = F.P[name]; high = r.z1 - r.z0; long, deep = max(i.w, i.d), min(i.w, i.d); room = high - top - .75; n = min(n, 1 if long < 1.6 else 2 if long < 2.6 else 3); most = min(.58 * deep, .55) if n == 1 else min(.45 * deep, .46); X = [(k - (n - 1) / 2) * (long * .46 if n < 3 else long * .30) for k in range(n)]
    for x in X:
        g = Group("pendant_table"); X_ = x if i.w >= i.d else 0, 0 if i.w >= i.d else x
        if "id" in p: T.hung(g, dict(p, free=False, drop=max(.3, min(room, high - 1.2)), w=most * 1.12 if p["id"].startswith(("Chandelier", "bk:chand")) else most, most=.6), high, F.S, on=F.lamps, kelvin=p.get("kelvin", 2900))
        elif p.get("shade") == "bar": T.pendant(g, room, F.S, "bar", min(p.get("size", 1.5), .75 * long), on=F.lamps, mat=p.get("mat", "shade"), kelvin=p.get("kelvin", 2900))
        else: T.pendant(g, 9, F.S, p.get("shade", "dome"), min(p.get("size", .45), most), on=F.lamps, mat=p.get("mat", "shade"), kelvin=p.get("kelvin", 2900), most=room)
        F.put(g, *F.off(i, *X_), r.z1, i.face)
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
    g = F.piece("night", i, w=None); z = i.z + g.size[2]; w, d = g.size[0], g.size[1]; lw, ld, _ = size(F, "tablelamp"); e = 1 if k % 2 else -1; y = d / 2 - ld / 2 - .02 if d > ld + .06 else 0.0; x = -e * max(0.0, w / 2 - lw / 2 - .02) if w > lw + .16 else 0.0; p = F.off(i, x, y); h = F.piece("tablelamp", i, x=p[0], y=p[1], z=z, face=i.face + 20 * (-1) ** k, w=None); glow_shade(F, h, type(i)(i.kind, i.room, *p, i.w, i.d, i.face), z); from . import check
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


# ------------------------------------------------------------------ windows
def together(F, r, q):
    """openings side by side in one wall, less than 45 cm apart, are dressed as one: curtains at the outer ends only -> (the whole opening, is q its first one)"""
    u = (q.b - q.a) / q.w; near = [g for g in F.gap[r.key] if g.glass and g.z1 - g.z0 > .8 and g.n @ q.n > .99 and abs((g.mid - q.mid) @ q.n) < .30]; S = sorted((((g.a - q.a) @ u, (g.b - q.a) @ u, g) for g in near), key=lambda k: k[0]); row = []
    for s in S:
        if row and s[0] - max(k[1] for k in row) > .45:
            if any(k[2] is q for k in row): break
            row = []
        row.append(s)
    if len(row) < 2: return q, True
    d = max(((k[2].a - q.a) @ q.n) for k in row); return type(q)(q.a + u * row[0][0] + q.n * d, q.a + u * max(k[1] for k in row) + q.n * d, q.n, min(k[2].z0 for k in row), max(k[2].z1 for k in row), True, q.deep), row[0][2] is q


def beside(F, r, q, most=.60):
    """how much plain wall there is on both sides of an opening for a gathered curtain: up to a corner, a column, another opening, furniture that stands at the wall, a curtain that hangs there already"""
    u = (q.b - q.a) / q.w; hung = F.__dict__.setdefault("hung", {}).setdefault(r.key, []); inside = r.area.buffer(.004); tall = [turned(i.x, i.y, i.w, i.d, i.face).buffer(.03) for i in F.items if i.room == r.key and i.kind in ("desk", "dresser", "night", "bed1", "bed2", "closet", "shelf", "worktop", "run", "tall", "tv")]; other = [LineString([g.a, g.b]).buffer(.05) for g in F.gap[r.key] if np.linalg.norm(g.mid - q.mid) > (g.w + q.w) / 2 - .02 or abs(g.n @ q.n) < .9]; z = min(q.z1 - .15, r.z0 + 1.9); flat0 = None
    def side(p, v):
        last = 0.0
        for k in np.arange(.02, most + .001, .02):
            c = p + v * k; f = Point(c + q.n * .10)
            if not inside.contains(Point(c + q.n * .06)) or any(t.contains(f) for t in tall + hung) or any(o.contains(Point(c)) for o in other): break
            s = F.ray((*(c + q.n * .5), z), (*-q.n, 0), .8)
            if (s is None or s[2] not in ("wall", "column", "beam") or s[0] > .56) and k < .17: continue          # the frame reaches on behind the edge of the wall
            if s is None or s[2] not in ("wall", "column", "beam") or .5 - s[0] > .05: break
            last = float(k)
        return max(0.0, last - .015)
    return side(q.a, -u), side(q.b, u)


def drapes(F, g, W_, h, seed, sheer, rail, left, right, glass, part=0.0):
    """rod or slim track of the length W_, a gathered curtain at one or both ends, close to the wall a fine sheer over the glass that glides in its own white track. glass: (from, to) along the rod, measured from its middle"""
    m = F.S[rail]; s = F.S; y = -.148 if sheer else -.095; slim = rail == "trim"; z = h + (.011 if slim else .042); X = W_ / 2
    if slim: g.block((-X - .01, y - .011, h + .003), (X + .01, y + .011, h + .019), m, .002)
    else: g.tube([(-X - .04, y, z), (X + .04, y, z)], .011, m); [g.lathe([(.0, -.005), (.018, 0), (.022, .014), (.018, .03), (0, .034)], m, at=(x, y, z - .015), n=24) for x in (-X - .045, X + .045)]
    [g.tube([(x, y, z), (x, -.004, z)], .007, m) for x in np.linspace(-X + .05, X - .05, max(2, math.ceil(W_ / 1.6) + (W_ > 1.6)))]
    def put(q, x, y): [setattr(o, "location", (o.location.x + x, o.location.y + y, o.location.z)) for o in q.obs]; g.obs.extend(q.obs)
    for k, (c, x) in enumerate(((left, -X + left / 2), (right, X - right / 2))):
        if c: q = Group(g.name, g.col); T.curtain(q, round(c, 2), h, s, "curtain", seed * 7 + k, 2.0 + .15 * (seed + k & 1), wall=-y - .085 * sheer, track=slim); put(q, x, y)
    if sheer:
        a, b = max(-X + .02, glass[0] - .06), min(X - .02, glass[1] + .06); ws = (b - a) * (1 - (part if b - a > 1.5 else 0)); c = (a + b) / 2 + (b - a - ws) / 2 * (1 if seed % 2 else -1); q = Group(g.name, g.col); T.curtain(q, round(ws, 2), h - .01, s if "sheer" in s else dict(s, sheer=s["curtain"]), "sheer", seed * 7 + 5, 1.45 + .5 * part, wall=.046, track=True); put(q, c, -.046); t = s.get("trim", T.WHITE)
        g.block((a - .02, -.054, h + .003), (b + .02, -.038, h + .015), t, .002); [g.tube([(x, -.046, h + .009), (x, -.004, h + .009)], .004, t, n=10) for x in np.linspace(a + .10, b - .10, max(2, round((b - a) / .8)))]


def reveal(F, q):
    """the opening in the wall round a window, measured on the clay: (from, to) along the gap, its head"""
    u = (q.b - q.a) / q.w; p = q.mid - q.n * max(.012, min(.05, q.deep * .5)); side = []; ok = ("wall", "column", "beam", "slab")
    for e in (-1, 1): D = [F.ray((*p, z), (*(u * e), 0), q.w / 2 + .30) for z in (q.z1 - .20, (q.z0 + q.z1) / 2)]; D = [k[0] for k in D if k and k[2] in ok]; side.append(min(D) if D else q.w / 2)
    s = F.ray((*p, q.z1 - .20), (0, 0, 1), .6); return q.w / 2 - side[0], q.w / 2 + side[1], q.z1 - .20 + s[0] if s and s[2] in ok else q.z1


# ------------------------------------------------------------------ bath
def roll_holder(g, s, at=(0, 0, 0)):
    """a paper roll on a bar at the wall (back at y = 0)"""
    x, y, z = at; m = s["tap"]; o = g.lathe([(.022, -.012), (.022, 0)], m, at=(x - .075, y - .001, z)); o.rotation_euler = (math.pi / 2, 0, 0); g.tube([(x - .075, y, z), (x - .075, y - .062, z), (x + .065, y - .062, z)], .006, m, soft=1); pap = dict(kind="cloth", tex="hessian_230", dye="#fbfaf7", sheen=.1, relief=.25)
    q = g.lathe([(.020, -.05), (.052, -.05), (.053, -.048), (.053, .048), (.052, .05), (.020, .05)], pap, n=48); q.rotation_euler = (0, math.pi / 2, 0); q.location = (x, y - .062, z - .013); X = np.array([[(x - .05 + .10 * u, y - .062 - .0535 - .002 * math.sin(3 * v), z - .013 - .10 * v) for u in np.linspace(0, 1, 8)] for v in np.linspace(0, 1, 12)]); g.sheet(X, np.dstack([X[..., 0], X[..., 2]]), pap)


def paper(F, r, i):
    """no wall beside the flush plate for the paper: on the side wall within reach, or on a slim stand beside the pan"""
    a = math.radians(i.face); u, n = np.array([math.cos(a), math.sin(a)]), np.array([math.sin(a), -math.cos(a)]); near = [turned(j.x, j.y, j.w, j.d, j.face) for j in F.items if j.room == r.key and j is not i]
    for e in (1, -1):
        c = np.array(F.off(i, 0, i.d / 2)) + n * .62; s = F.ray((*c, i.z + .72), (*(u * e), 0), .75)
        if s and s[2] in ("wall", "column") and not any(LineString([c, c + u * e * s[0]]).buffer(.05).intersects(q) for q in near):
            k = F.flat(c + u * e * (s[0] - .01), -u * e, i.z + .72, .20, .16)
            if k: g = Group("paper"); roll_holder(g, F.S); return F.stick(g, k, i.z + .72)
    for e in (1, -1):
        p = np.array(F.off(i, e * .31, i.d / 2 - .16))
        if r.area.buffer(-.09).contains(Point(p)) and not any(Point(p).buffer(.085).intersects(q) for q in near): g = Group("paper stand"); m = F.S["tap"]; g.lathe([(.0005, 0), (.075, 0), (.078, .003), (.078, .010), (.010, .014)], m, n=48); g.tube([(0, .02, .008), (0, .02, .66)], .007, m); roll_holder(g, F.S, (.0, .02, .62)); return F.put(g, *p, i.z, i.face)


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
    for w, how in ((.42, "bar"), (.16, "hook"))[near is not None:]:
        at = lambda q: q[0][0] + (q[0][1] - q[0][0]) / np.linalg.norm(q[0][1] - q[0][0]) * q[1]; P = places(w, .10, .85, 1.45); P = P if near is None else sorted((q for q in P if .45 < math.dist(at(q), near) < 1.5), key=lambda q: math.dist(at(q), near))
        if not P: continue
        e, t = P[len(P) // 2 if near is None else 0]; g = Group("towel rail"); m = F.S["tap"]
        if how == "bar": g.tube([(-.19, 0, 1.30), (-.19, -.06, 1.30), (.19, -.06, 1.30), (.19, 0, 1.30)], .0075, m, soft=1); W.towel(g, (0, -.06, 1.30), s=F.S, w=.32, drop=.40, back=.30, seed=3)
        else: g.lathe([(.024, -.008), (.024, 0)], m, at=(0, -.001, 1.45)).rotation_euler = (math.pi / 2, 0, 0); g.tube([(0, 0, 1.45), (0, -.035, 1.445), (0, -.045, 1.47)], .006, m, soft=1); W.towel(g, (0, -.030, 1.44), s=F.S, w=.13, drop=.46, back=.40, seed=3, folds=3, bar=.004)
        return F.wall(g, e, t, r.z0)


# ------------------------------------------------------------------ shops
def shop(F, r, its):
    """a shop as one sees it through its window: a counter at the back wall, open shelves with goods along the free walls, one or two low tables with a few pieces in the middle, a row of quiet lamps. Nothing stands within 90 cm of the glass or of a door"""
    from .layout import Item
    from .furnish import _edges
    seed = sum(map(ord, r.key)); s = F.S; glass = [q for q in F.gap[r.key] if q.glass]; busy = [turned(i.x, i.y, i.w, i.d, i.face).buffer(.5) for i in its]; way = unary_union([LineString([q.a, q.b]).buffer(.9) for q in F.gap[r.key]]) if F.gap[r.key] else Polygon(); light = np.mean([q.mid for q in glass], 0) if glass else np.array(r.area.centroid.coords[0]); far = lambda e, t0, t1: np.linalg.norm(e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * (t0 + t1) / 2 - light)
    clear = lambda e, t0, t1: all(LineString([q.a, q.b]).distance(Point(e[0] + (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]) * t)) > .9 for q in glass for t in (t0, (t0 + t1) / 2, t1)); walls = sorted((k for k in F.free_walls(r, 1.3) if clear(*k)), key=lambda k: -far(*k)); shelves = []; solid = lambda f: not r.area.buffer(-.02).contains(f) or f.intersects(way) or any(f.intersects(b) for b in busy); level = lambda f: F.level(r, f)
    if not any(i.kind == "reception" for i in its) and walls:   # the counter, 1.1 m before the wall that is farthest from the street, a shelf behind it
        for e, t0, t1 in walls[:4]:
            u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); w = min(t1 - t0 - .3, 2.2); c = e[0] + u * (t0 + t1) / 2 + e[2] * 1.55; a = math.degrees(math.atan2(e[2][0], -e[2][1])); f = turned(*c, w, .62, a)
            if w > 1.1 and not solid(f) and level(f): F.reception(r, Item("reception", r.key, *map(float, c), w, .62, a, r.z0)); busy.append(f.buffer(.75)); break
    n = 0
    for k, (e, t0, t1) in enumerate(walls):
        u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0]); a = math.degrees(math.atan2(e[2][0], -e[2][1])); w = min(t1 - t0 - .2, 3.6); c = e[0] + u * (t0 + t1) / 2 + e[2] * .21; f = turned(*c, w, .38, a)
        if n >= 8 or not r.area.buffer(.01).contains(f) or f.intersects(way) or any(f.intersects(turned(i.x, i.y, i.w, i.d, i.face)) for i in its) or any(f.buffer(.25).intersects(q) for q in shelves) or not level(f): continue
        goods(F, r, *c, w, .38, a, seed + k); busy.append(f.buffer(.75)); shelves.append(f); n += 1
    free = r.area.buffer(-.9) - way - unary_union(busy); P = []
    for _ in range(int(np.clip(r.area.area / 20, 1, 6))):          # a table for every 20 m2
        import shapely
        free = free - unary_union([Point(p).buffer(1.9) for p in P[-1:]])
        if free.is_empty or free.area < .3: break
        q = max(getattr(free, "geoms", [free]), key=lambda k: k.area); c = shapely.maximum_inscribed_circle(q).coords[0] if q.area > .05 else None
        if c is None: break
        rr = q.minimum_rotated_rectangle.exterior.coords; b = max(zip(rr, rr[1:]), key=lambda k: math.dist(*k)); a = math.degrees(math.atan2(b[1][1] - b[0][1], b[1][0] - b[0][0])); f = turned(*c, 1.5, .8, a)
        if not level(f): P.append(c); continue
        display(F, r, *c, a, seed + len(P)); P.append(c)
        if "pendant_table" in F.P or "pendant" in F.P: lamp(F, Item("dining", r.key, *map(float, c), 1.5, .8, a, r.z0), r, .75, 2)
    return bool(n or P)


def goods(F, r, x, y, w, d, face, seed):
    """an open shelf in a shop: folded cloth, boxes, bowls, bottles and baskets in groups, with air between them"""
    g = Group("bookcase"); s = F.S; m, k = s["wood"], s["metal"]; X = w / 2; H = min(2.05, r.z1 - r.z0 - .15); rows = 5; h = (H - .10) / rows; n = max(1, round(w / 1.0)); L = w / n; rng = np.random.default_rng(seed); tones = [s[q] for q in ("linen", "accent", "wool", "sheet") if q in s]; pots = [s[q] for q in ("pot", "pot2") if q in s]; card = [dict(kind="lacquer", colour=c, gloss=.15) for c in ("#c7b79c", "#e6e0d4", "#8d8578", "#5d6259")]
    [g.block((-X + i * L - .012, y_ - .012, 0), (-X + i * L + .012, y_ + .012, H), k, .001) for i in range(n + 1) for y_ in (-d / 2 + .02, d / 2 - .02)]; [g.block((-X, -d / 2, .10 + q * h), (X, d / 2, .125 + q * h), m, .001, grain=0) for q in range(rows)]; g.block((-X, -d / 2, H - .02), (X, d / 2, H), m, .001, grain=0)
    for i in range(n):
        for q in range(rows):
            z = .125 + q * h + .0005; x0 = -X + i * L + .05; end = -X + (i + 1) * L - .05
            while x0 < end - .16:
                c = rng.random(); wide = min(float(rng.uniform(.24, .34)), end - x0); a = x0 + wide / 2
                if c < .38: t = tones[int(rng.integers(len(tones)))] if tones else card[0]; [T.pad(g, (a - wide * .44, -.13 + rng.uniform(-.006, .006), z + j * .030), (a + wide * .44, .13, z + .029 + j * .030), t, .010, .002) for j in range(int(rng.integers(2, 6)))]
                elif c < .58: b = card[int(rng.integers(4))]; e = float(rng.uniform(.12, h * .62)); g.block((a - wide * .42, -.13, z), (a + wide * .42, .13, z + e), b, .002); g.block((a - wide * .43, -.135, z + e), (a + wide * .43, .135, z + e + .022), b, .002)
                elif c < .78: T.vase(g, (a, 0, z), T.VASES[str(rng.choice(["bottle", "round", "jug"]))], pots[int(rng.integers(len(pots)))], min(.85, (h - .06) / .31)); wide = .20 if wide > .28 else wide
                elif c < .90: [T.bowl(g, (a, 0, z + .022 * j), .11, .055, pots[int(rng.integers(len(pots)))], t=.004) for j in range(int(rng.integers(1, 4)))]
                x0 += wide + float(rng.uniform(.03, .14))
    F.put(g, x, y, r.z0, face)


def display(F, r, x, y, face, seed):
    """a table in the middle of a shop with a few goods on it"""
    g = Group("table"); top_table(g, 1.5, .8, F.S, F.D); F.put(g, x, y, r.z0, face); h = Group("still life"); s = F.S; T.vase(h, (-.48, .10, 0), T.VASES["jug"], s["pot"], .95); T.vase(h, (-.28, -.08, 0), T.VASES["round"], s["pot2"], .8); T.bowl(h, (.02, .06, 0), .15, .075, s["pot"]); t = [s[q] for q in ("linen", "accent", "sheet") if q in s]
    for j in range(5): T.pad(h, (.30, -.16, j * .030), (.58, .12, .029 + j * .030), t[(j + seed) % len(t)], .010, .002)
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
        for k in ways(F, r):
            hit = [q for q in big if q[1].intersection(k[0]).area > .004]
            if hit and blocked(k, [q[1] for q in hit]): bad.append((r.key, hit[0][0], f"stands before a door, less than {k[1] * 100:.0f} cm free", tuple(np.round(k[0].centroid.coords[0], 2).tolist())))
    say(f"use: {len(bad)} places nobody can use"); [say("  !", *b) for b in bad]; return bad
