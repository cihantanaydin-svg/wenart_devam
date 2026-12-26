"""The building is locked: every part of the clay must be in the scene with the same surface (0.1 mm). Run on the scene that goes to the renderer; a difference stops the render.
    python3 -m dress.check <scene.blend> <model.pkl>"""
from __future__ import annotations
import sys
import numpy as np

TOL = 1e-4


def surface(V, F, n, seed=0):
    """corners and scattered points of a surface"""
    T = V[F]; a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; g = np.random.default_rng(seed); i = g.choice(len(T), n, p=a / a.sum()); r = g.random((n, 2)); r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    return np.vstack([V[np.unique(F)], T[i, 0] + r[:, :1] * (T[i, 1] - T[i, 0]) + r[:, 1:] * (T[i, 2] - T[i, 0])]), float(a.sum())


def exact(p, A, B, C):
    """distance of one point to many triangles, double precision, needles included: to the plane where the foot lies inside, else to the nearest edge"""
    def edge(a, b):
        d = b - a; t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-30), 0, 1); return np.linalg.norm(a + t[:, None] * d - p, axis=1)
    n = np.cross(B - A, C - A); l = np.linalg.norm(n, axis=1); ok = l > 1e-12; n = n / np.maximum(l, 1e-30)[:, None]; inside = ok.copy()
    for a, b in ((A, B), (B, C), (C, A)): inside &= (np.cross(b - a, p - a) * n).sum(1) >= 0
    return float(np.minimum(np.where(inside, np.abs(((p - A) * n).sum(1)), np.inf), np.minimum(np.minimum(edge(A, B), edge(B, C)), edge(C, A))).min())


def far(P, V, F):
    """greatest distance of points to a surface. The quick search is single precision and slips on needles: what it calls far is measured again exactly"""
    from mathutils.bvhtree import BVHTree
    o = V.mean(0); v, q = V - o, P - o; t = BVHTree.FromPolygons(v.tolist(), F.tolist(), all_triangles=True); d = np.array([t.find_nearest(p)[3] or 9.0 for p in q.tolist()]) if len(q) else np.zeros(1); m = float(d[d <= TOL / 2].max(initial=0))
    slow = np.nonzero(d > TOL / 2)[0]
    if len(slow):
        A, B, C = (v[F[:, k]] for k in range(3)); lo, hi = np.minimum(np.minimum(A, B), C) - TOL, np.maximum(np.maximum(A, B), C) + TOL; order = np.argsort(lo[:, 0]); lo, hi, A, B, C = lo[order], hi[order], A[order], B[order], C[order]; wide = float((hi[:, 0] - lo[:, 0]).max())
        for i in slow:                                          # first the triangles whose box holds the point, all of them only if none of those is near enough
            p = q[i]; a, b = np.searchsorted(lo[:, 0], (p[0] - wide, p[0]), side="right"); k = a + np.nonzero((hi[a:b, 0] >= p[0]) & (lo[a:b, 1] <= p[1]) & (hi[a:b, 1] >= p[1]) & (lo[a:b, 2] <= p[2]) & (hi[a:b, 2] >= p[2]))[0]
            e = exact(p, A[k], B[k], C[k]) if len(k) else 9.0; m = max(m, e if e <= TOL else exact(p, A, B, C))
    return m


def locked(world, skip=("plant",), points=400, say=print):
    """compares the open scene with the clay -> list of differences"""
    import bpy
    from clay.world import mesh
    bpy.context.view_layer.update(); have = {}; bad = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o.get("part") is not None: have.setdefault(int(o["part"]), []).append(o)
    n = 0
    for i, p in enumerate(world.parts):
        if p.kind in skip: continue
        obs = have.pop(i, [])
        if len(obs) != 1: bad.append((p.full, f"{len(obs)} times in the scene")); continue
        o = obs[0]; me = o.data
        if o.hide_render: bad.append((p.full, "hidden")); continue
        if [m for m in o.modifiers if m.show_render]: bad.append((p.full, "has modifiers")); continue
        if any(m and m.use_nodes and any(x.type == "DISPLACEMENT" for x in m.node_tree.nodes) for m in me.materials): bad.append((p.full, "a material moves the surface")); continue
        v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); M = np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; me.calc_loop_triangles(); f = np.empty(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get("vertices", f); f = f.reshape(-1, 3)
        V, F = mesh(p.solid); P, a = surface(V, F, points); Q, b = surface(v, f, points, 1)
        if abs(a - b) > 2e-5 * a + 2e-5 * len(F) ** .5: bad.append((p.full, f"area {b:.5f}, clay {a:.5f} m2")); continue
        d = max(far(P, v, f), far(Q, V, F)); n += 1
        if d > TOL: bad.append((p.full, f"{d * 1000:.2f} mm away"))
    for i in have: bad.append((str(i), "a part the clay does not have"))
    say(f"lock test: {n} parts have the surface of the clay" + (f", {len(bad)} DIFFER" if bad else ", no difference")); [say("  !!", *b) for b in bad[:30]]; return bad


if __name__ == "__main__":
    import bpy
    from clay.world import kept
    bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); sys.exit(1 if locked(kept(sys.argv[2])) else 0)


# ------------------------------------------------------------------ furniture
FLAT = ("rug", "mat", "doormat", "cable", "joint", "lever", "handle", "wall lamp")                                   # one stands on them
ON = ("bath mixer", "worktop", "cushion", "still life", "cup", "centre", "work", "lamp light", "throw", "plant", "tablelamp")       # things that lie on other things
SOFT = ("curtains", "blind")


def standing(g, frame):
    """footprint (frame of the building) and height of a placed thing"""
    import bpy
    from shapely.geometry import MultiPoint
    P = []
    for o in g.obs:
        if o.type != "MESH" or o.name.endswith("pile") or any(m.type == "NODES" for m in o.modifiers): continue
        n = len(o.data.vertices); v = np.empty(n * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_world); v = v.reshape(-1, 3)[::max(1, n // 900)] @ M[:3, :3].T + M[:3, 3]; P.append(v)
    if not P: return None
    P = np.vstack(P); return MultiPoint(frame.into(P[:, :2])).convex_hull, float(P[:, 2].min()) - frame.dz, float(P[:, 2].max()) - frame.dz


def outside(F, say=print):
    """what belongs to a room and comes out of the building: cloth at any window (also the light one in all other flats) and every thing that stands or hangs in a room, on its outer side of the walls or under the open sky -> [(name, why, place)]"""
    import bpy, shapely
    from shapely.ops import unary_union
    R = [r for r in F.rooms.values() if F.s["kinds"][r.key] not in ("balcony", "terrace")]; shell = {k: unary_union([r.reach.buffer(.03) for r in R if (r.z0, r.z1) == k]) for k in {(r.z0, r.z1) for r in R}}; every = unary_union(list(shell.values())); bad = []; n = 0
    for o in [o for g in F.made for o in g.obs] + [o for o in bpy.data.objects if o.name.startswith("window cloth")]:
        if o.type != "MESH" or not len(o.data.vertices): continue
        N = len(o.data.vertices); soft = o.name.startswith(SOFT + ("window cloth",)); v = np.empty(N * 3); o.data.vertices.foreach_get("co", v); M = np.array(o.matrix_world); v = v.reshape(-1, 3)[::max(1, N // (2000 if o.name.startswith("window cloth") else 160 if soft else 16))] @ M[:3, :3].T + M[:3, 3]; v = np.c_[F.f.into(v[:, :2]), v[:, 2] - F.f.dz]; c = shapely.Point(v[:, :2].mean(0)); z = v[:, 2].mean()
        if o.name.startswith("window cloth"): v = v[shapely.distance(every, shapely.points(v[:, :2])) < 2]          # the cloth of the other houses is theirs
        elif not soft and not any(r.z0 - .2 < z < r.z1 + .1 and r.area.contains(c) for r in R): continue
        inside = np.zeros(len(v), bool); n += 1
        for (a, b), q in shell.items(): k = (v[:, 2] > a - .4) & (v[:, 2] < b + .4); inside[k] |= shapely.contains_xy(q, v[k, 0], v[k, 1])
        for i in np.nonzero(~inside)[0]:                        # a bay before the wall: the glass still lies beyond it
            q = shapely.shortest_line(shapely.Point(v[i, :2]), every).coords; d = np.array(q[0]) - q[-1]; l = float(np.hypot(*d)); h = F.ray(v[i], (*d / l, 0), .5) if l > 1e-4 else None; inside[i] = bool(h) and h[2] in ("glass", "frame", "door", "wall", "column")
        roof = np.array([F.ray(p, (0, 0, 1), 60) is not None for p in v], bool); w = ~inside | ~roof
        for p in {tuple(np.round(q).tolist()): q for q in v[w]}.values() if w.sum() > 1 else (): bad.append((o.name.split(".")[0], "comes out of the building", tuple(np.round(p, 2).tolist())))
    say(f"outside: {n} pieces of the rooms, {len(bad)} places where one comes out of the building"); [say("  !", *b) for b in bad[:20]]; return bad


def clashes(F, say=print):
    """what cuts into a wall, into another thing, floats, or stands in the way of a door (a counter is cut out round a pier: its outline here is the full one). F: dress.furnish.Furnish after run()"""
    import bpy
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union
    bpy.context.view_layer.update(); L = []; bad = []; use = []; rooms = list(F.rooms.values())
    for g in F.made:
        s = standing(g, F.f)
        if s: L.append((g.name, *s)); use.append((g.name, *s, g))
    for i, (n, a, z0, z1) in enumerate(L):
        c = a.centroid; r = next((r for r in rooms if r.z0 - .2 <= (z0 + z1) / 2 <= r.z1 + .1 and r.reach.buffer(.05).contains(c)), None)
        if r is None: continue
        wide = r.reach.buffer(.02) if n not in SOFT else r.reach.buffer(.06); out = a.difference(wide).area
        if n not in ("worktop", "skirting", "door trim", "switch", "socket", "blind", "curtains", "picture", "mirror") and out > (.15 if n == "counter" else .004) and z1 - z0 > .02: bad.append((r.key, n, f"{out * 1e4:.0f} cm2 inside a wall", tuple(np.round(c.coords[0], 2).tolist())))
        if n in FLAT + ON + SOFT + ("skirting", "switch", "lift button", "socket", "picture", "mirror", "pendant", "pendant_table", "pendant_bed", "pendant_hall", "hooks", "spot"): continue
        if z0 > r.z0 + .03 and n not in ("wall panel", "vanity", "wc", "basin", "towel rail", "paper", "stool", "wall panel") and z0 < r.z0 + 1.2 and not any(m != n and abs(q1 - z0) < .03 and b.intersects(a) for m, b, q0, q1 in L): bad.append((r.key, n, f"floats {100 * (z0 - r.z0):.0f} cm over the floor", tuple(np.round(c.coords[0], 2).tolist())))
        for q in F.gap[r.key] if n not in ("door trim", "wall panel") else ():
            if not q.glass and .5 < q.w < 1.5:
                way = LineString([q.mid - q.n * .05, q.mid + q.n * .75]).buffer(.36, cap_style=2)
                if a.intersection(way).area > (.045 if n == "basin" else .02):          # a slim guest basin may reach a hand into the way
                    bad.append((r.key, n, "stands in a door", tuple(np.round(c.coords[0], 2).tolist())))
        for m, b, q0, q1 in L[i + 1:]:
            if m in FLAT + ON + SOFT + ("skirting", "switch", "lift button", "socket", "picture", "mirror", "spot", "pendant", "pendant_table", "pendant_bed", "pendant_hall", "hooks") or min(z1, q1) - max(z0, q0) < .02: continue
            k = a.intersection(b).area; pair = {n, m}
            if n == m == "wall panel" or pair == {"wall panel", "door trim"} or "door" in pair: continue          # two walls meet in a corner
            if pair & {"chair", "deskchair", "officechair", "chair_meeting"} and pair & {"table", "table_small", "desk", "meeting"}: k -= .16             # a chair pushed under its table
            if n == m == "counter": k -= .06                      # in a corner the plinth of one runs in to that of the other
            if k > .008: bad.append((r.key, f"{n} + {m}", f"{k * 1e4:.0f} cm2 in one another", tuple(np.round(a.intersection(b).centroid.coords[0], 2).tolist())))
    say(f"furniture: {len(L)} things, {len(bad)} clashes"); [say("  !", *b) for b in bad]
    from .comfort import check as useful
    useful(F, [q for q in use if q[1].geom_type == "Polygon" and getattr(q[4], "root", None)], say); outside(F, say); return bad
