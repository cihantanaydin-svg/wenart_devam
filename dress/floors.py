"""Each different floor from straight above: the building is cut open at about two metres over the floor, below the heads of its doors and windows, and furnished as in the pictures of its rooms.
The cut takes away, it never moves anything: whatever is not a cut face lies on the clay (0.1 mm), or there is no picture.
    python3 -m dress.floors <project> list                                       the floors, how each is cut and turned; no scene
    python3 -m dress.floors <project> <style> pack <out.blend> [floor,floor]     one file with one view per floor, floor_<name>, for dress/shot.py"""
from __future__ import annotations
import gc, glob, importlib, math, os, resource, sys, time
from dataclasses import dataclass, field, replace
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

CUT = dict(kind="lacquer", colour="#37342f", gloss=.12)          # the cut faces of walls: one dark tone as in a printed plan; a style may own another one (finishes: out/cut)
GROUND = dict(kind="paint", colour="#e4e0d8", relief=0, wave=0)          # the calm ground the floor lies on
PIT = dict(kind="lacquer", colour="#1d1c1b", gloss=.05)          # the bottom of a shaft
UNDER = .28          # so much stays under the floor: the edge of its slab
KNEE = .95           # under a sloping roof: so low the roof itself is cut; where it hangs lower nobody stands, there it stays
LENS, MARGIN, RATIO = 70.0, .045, 9 / 16          # a long lens: walls show little of their sides
SUN = dict(from_=-52, high=50, power=2.6, soft=9.0)          # degrees from the top of the picture (clockwise), height, strength, how wide its disc is
SKY, SKY_COLOUR, FILL = .85, (.93, .965, 1.0), 1.7
PAPER = 1.32          # how bright the ground beside the floor comes out (1 = a white wall in full light): the meter of dress/shot.py works from it


@dataclass
class Floor:
    name: str               # its storey
    z0: float               # finished floor, in the frame of the building
    z1: float
    keys: list              # its rooms
    same: list = field(default_factory=list)          # all storeys that look like it, itself included
    cut: float = 0.0        # the knife, over z0
    below: float = 0.0      # the floor under it, seen through the stair well
    wells: list = field(default_factory=list)          # where the slab is open: stair wells, shafts
    bare: object = None     # under a sloping roof: the outline of its rooms with their walls. There the roof is taken off above KNEE, or one would see tiles instead of rooms

    @property
    def view(self): return f"floor_{self.name}"


def unique(site, S):
    """the different floors. Two storeys are one if their walls, windows, doors and stairs are the same at the height of a hand (dress.whole decides it for the whole package)"""
    from .tags import cut_at
    R = site["rooms"][S.MAIN]; by = {}; groups = None; P = site["world"].home(site["frames"][S.MAIN], S.MAIN)
    for r in R: by.setdefault(r.storey, []).append(r)
    try:
        from . import whole
        groups = [[g] if isinstance(g, str) else list(g) for g in whole.floors(site, S)]
    except (ImportError, AttributeError): pass
    if groups is None:
        groups = []; own = {k.split("/")[0] for k in getattr(S, "FURNISHED", ())}; body = {n: cut_at([p for p in P if p.kind in ("wall", "column", "beam", "glass", "frame", "door")], L[0].z0 + 1.0) | unary_union([box(b[0], b[1], b[3], b[4]) for p in P if p.kind == "stair" for b in (p.solid.bounding_box(),) if b[2] < L[0].z0 + 1.2 < b[5]]) for n, L in by.items()}
        for n in sorted(by, key=lambda n: (n not in own, by[n][0].z0)):          # the furnished one stands for its copies
            g = next((g for g in groups if body[g[0]].symmetric_difference(body[n]).buffer(-.02).area < .02 * body[n].area), None); g.append(n) if g else groups.append([n])
        groups.sort(key=lambda g: min(by[n][0].z0 for n in g))
    out = []
    for g in groups:
        L = by[g[0]]; z0 = min(r.z0 for r in L); f = Floor(g[0], z0, max(r.z1 for r in L), [r.key for r in L], g, below=max([r.z0 for r in R if r.z0 < z0 - 1.5], default=z0 - 1.6) - .12); f.cut = level(P, f); f.wells = wells(P, f, L); f.bare = bare(P, f, L); out.append(f)
    return out


def level(parts, f):
    """how high over the floor the knife goes: as high as it can while the openings of doors and windows stay open, never along a level face of the building"""
    from clay.world import mesh
    from .tags import cut_at
    Z = []
    for p in parts: V, F = mesh(p.solid); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); Z.append(np.unique(np.round(V[F[np.abs(n[:, 2]) > .999 * np.linalg.norm(n, axis=1)]][:, 0, 2], 4)))
    Z = np.concatenate(Z); W = [p for p in parts if p.kind in ("wall", "column", "beam", "slab")]; A = [(h, cut_at(W, f.z0 + h).area) for h in np.arange(2.10, 1.70, -.01) if f.z0 + h < f.z1 - .05 and np.abs(Z - f.z0 - h).min() > .004]; least = min((a for _, a in A), default=0); return round(float(next((h for h, a in A if a < 1.02 * least + .05), min(2.0, f.z1 - f.z0 - .12))), 3)


def wells(parts, f, rooms):
    """where the slab is open, and the outline of the slab with it (f.hull); a floor on the bare ground has the outline of its rooms"""
    from clay.solid import polys
    from .tags import cut_at
    body = cut_at([p for p in parts if p.kind in ("wall", "slab", "column", "beam", "roof", "paving")], f.z0 - .03).buffer(.002, join_style=2); f.hull = unary_union([Polygon(q.exterior) for q in polys(body)]); R = unary_union([r.area for r in rooms])
    if f.hull.intersection(R).area < .6 * R.area: f.hull = R.buffer(.25, join_style=2); return []
    return [q for q in polys(f.hull - body) if q.area > .02]


def bare(parts, f, rooms):
    """the rooms of an attic with their walls, where the roof comes down below the knife; None for a floor with upright walls"""
    from .tags import cut_at
    roof = [p for p in parts if p.kind == "roof"]; R = unary_union([r.area for r in rooms]).buffer(.002)
    if not roof or unary_union([cut_at(roof, f.z0 + z) & R for z in np.arange(.4, f.cut, .3)]).area < .5: return None
    doors = cut_at([p for p in parts if p.kind in ("door", "frame", "glass")], f.z0 + 1.0).buffer(.14, join_style=2)
    return ((R | ((cut_at([p for p in parts if p.kind in ("wall", "column")], f.z0 + .15) | doors) & R.buffer(.34))).buffer(.13, join_style=2).buffer(-.126, join_style=2))          # doorways closed; 4 mm larger than the walls: the edge of the cut is no face of theirs


def open_corners(site, group, floors):
    """uses and floors of the rooms, where a false room (the space under a step or a low beam: open to the room beside it at the height of a hand) has those of its neighbour, or a patch of other tiles lies in the floor"""
    from .tags import cut_at
    K, C = dict(site["kinds"]), dict(site["cover"]); P = site["world"].home(site["frames"][group], group)
    for f in floors:
        R = [r for r in site["rooms"][group] if r.key in f.keys]; shut = cut_at([p for p in P if p.kind in ("wall", "column", "door", "glass", "frame")], f.z0 + 1.0).buffer(.03)
        for r in R:
            n = max((o for o in R if o is not r and o.area.distance(r.area) < .25), key=lambda o: o.area.area, default=None)
            if n and r.area.area < 3 and r.area.exterior.difference(shut).length > .35 * r.area.exterior.length: K[r.key], C[r.key] = K[n.key], C[n.key]; print(f"  {r.key}: open to {n.key}, the same floor")
    return dict(kinds=K, cover=C)


def _open(p, s, f, home):
    """a part of an attic without what lies over its rooms: the roof above knee height, the windows and cheeks of its dormers, a flue that begins in the roof. What stands on the floor stays"""
    from clay.solid import prism, union
    from .tags import cut_at
    if p.kind == "roof":
        a = f.bare - cut_at([replace(p, solid=home(s, True))], f.z0 + .15).buffer(.01, join_style=2); return s - home(prism(a, f.z0 + KNEE, f.z0 + f.cut + .5)) if a.area > .01 else s
    C = s.decompose(); keep = []
    for c in C:
        b = home(c, True).bounding_box(); keep += [c] if b[2] < f.z0 + .35 or not f.bare.buffer(-.30).contains(Point((b[0] + b[3]) / 2, (b[1] + b[4]) / 2)) else []
    return s if len(keep) == len(C) else union(keep)


# ------------------------------------------------------------------ the cut
def cut(site, group, floors):
    """each storey between its knife and the underside of its slab; in a stair well one sees down to the next floor -> (one world with all of them, [(floor, number of the part in the clay, was more of it taken away than the two cuts do)])"""
    from clay.solid import prism
    from clay.world import World
    fr = site["frames"][group]; dz = fr.dz if fr is not None else 0.0; w = World(); who = []; home = lambda s, back=False: s if fr is None else fr.back(s) if back else fr.solid(s)
    for f in floors:
        top, low = f.z0 + f.cut + dz, f.z0 - UNDER + dz; f.look = unary_union([q.buffer(.45, join_style=2) for q in f.wells]) & f.hull.buffer(-.02, join_style=2) if f.wells else Polygon(); deep = home(prism(f.look, f.below, f.z0 - UNDER)) if f.wells else None
        for i, p in enumerate(site["world"].parts):
            b = p.solid.bounding_box()
            if p.group != group or p.kind in ("plant", "ground") or b[2] > top or b[5] < (f.below + dz if f.wells else low): continue
            s = p.solid.trim_by_plane((0, 0, -1.0), -top) if b[5] > top else p.solid; a = s.trim_by_plane((0, 0, 1.0), low) if b[2] < low else s
            if deep is not None and b[2] < low:
                k = s ^ deep; a = k if a.is_empty() else a if k.is_empty() else a + k
            v = a.volume()
            if f.bare is not None and p.kind in ("roof", "wall", "frame", "glass", "slab") and v > 1e-7: a = _open(p, a, f, home)
            if not a.is_empty() and a.volume() > 1e-7: w.parts.append(replace(p, solid=a)); who.append((f, i, a.volume() < v - 1e-7))
    return w, who


def held(site, group, world, who, made, floors, say=print):
    """the test of the cut building: every face that is no cut face lies on the clay, as much of it is there as the clay has between the two levels, and no part is missing -> list of differences. What an attic loses with its roof is named"""
    from clay.world import mesh
    from . import check
    from .tags import cut_at
    fr = site["frames"][group]; dz = fr.dz if fr is not None else 0.0; bad = check.locked(world, say=say); P = site["world"].parts; clay = lambda i: (lambda q: q[0][q[1]])(mesh(P[i].solid)); have = {}
    for o in made:
        f, i, less = who[o["part"]]; have[f.name, i] = less; T = _faces(o); top, low = f.z0 + f.cut + dz, f.z0 - UNDER + dz; z = T[:, :, 2]; Q = T[~(np.abs(z - top) < 2e-4).all(1) & (z.max(1) > low + 2e-4)]          # in a stair well faces run on below the slab: both sides are clipped at the same two levels
        C = clay(i); a, b = _between(Q, low, top), _between(C, low, top)
        if not less and abs(a - b) > 1e-4 * b + 2e-3: bad.append((o["full"], f"{a:.4f} m2 between the cuts, the clay has {b:.4f}"))
        if not len(Q): continue
        q = check.surface(Q.reshape(-1, 3), np.arange(len(Q) * 3).reshape(-1, 3), 300)[0]; q = q[q[:, 2] > low + 2e-4]
        if less: edge = unary_union([(f.bare if fr is None else fr.geom(f.bare)).boundary, cut_at([P[i]], f.z0 + .15 + dz).buffer(.01, join_style=2).boundary]); q = q[[edge.distance(Point(c[:2])) > 1e-3 and abs(c[2] - f.z0 - KNEE - dz) > 1e-3 for c in q]]          # the edge where the roof was taken off
        d = check.far(q, C.reshape(-1, 3), np.arange(len(C) * 3).reshape(-1, 3))
        if d > check.TOL: bad.append((o["full"], f"{d * 1000:.2f} mm off the clay"))
    for f in floors:
        top, low = f.z0 + f.cut + dz, f.z0 - UNDER + dz; gone = [p.full.split("/", 1)[1] for i, p in enumerate(P) if p.group == group and p.kind not in ("plant", "ground") and (f.name, i) not in have and _between(clay(i), low, top) > 2e-3]; part = [P[i].full.split("/", 1)[1] for (n, i), less in have.items() if n == f.name and less]
        if f.bare is None: bad += [(q, "missing") for q in gone]
        elif gone or part: say(f"  {f.name}: over the rooms taken off: {', '.join(gone + part)}")
    say(f"cut test: {len(made)} parts, " + (f"{len(bad)} DIFFER" if bad else "every face left is a face of the clay")); [say("  !!", *b) for b in bad[:20]]; return bad


def _points(o): v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); return v.reshape(-1, 3)


def _faces(o): m = o.data; m.calc_loop_triangles(); t = np.empty(len(m.loop_triangles) * 3, int); m.loop_triangles.foreach_get("vertices", t); return _points(o)[t.reshape(-1, 3)]


def _between(T, low, top):
    """how much of a surface lies between two levels: each triangle clipped at both"""
    def under(z):
        q = np.sort(T[:, :, 2], axis=1); a, b, c = q.T; area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; g = np.maximum(c - a, 1e-12); s = np.where(z >= c, 1.0, np.where(z <= a, 0.0, np.where(z < b, (z - a) ** 2 / (g * np.maximum(b - a, 1e-12)), 1 - (c - z) ** 2 / (g * np.maximum(c - b, 1e-12))))); return area * s
    q = T[:, :, 2]; flat = np.ptp(q, axis=1) < 2e-4; return float((under(top) - under(low))[~flat].sum() + (np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2)[flat & (q[:, 0] > low + 2e-4) & (q[:, 0] < top - 2e-4)].sum())


def _roofs(site, group, f, dz):
    """tells the faces that the taken off roof laid bare: its own edge, and the sloping tops of the walls that carried it. They get the tone of the cut"""
    from clay.world import mesh
    from mathutils.bvhtree import BVHTree
    V, F, n = [], [], 0; fr = site["frames"][group]; edge = f.bare.boundary; inner = f.bare.buffer(.002)
    for p in site["world"].parts:
        if p.group == group and p.kind == "roof": a, b = mesh(p.solid); V.append(a); F.append(b + n); n += len(a)
    T = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
    def laid(c):
        if not f.z0 + .25 < c[2] - dz < f.z0 + f.cut: return False
        q = Point(c[:2] if fr is None else fr.into(c[:2])[0]); return edge.distance(q) < 2e-4 or inner.contains(q) and abs(c[2] - dz - f.z0 - KNEE) < 1e-4 or inner.contains(q) and T.find_nearest(c.tolist(), .012)[0] is not None
    return laid


# ------------------------------------------------------------------ the camera
def place(site, group, f, points=None, turn=None, ratio=RATIO):
    """the camera straight over a floor (turn: one for the whole building, see turned) -> dict(eye, turn, lens, wide, high). turn: degrees, against the clock, from the x axis of the world to the right-hand side of the picture; up in the picture is turn + 90. wide, high: metres of the floor the picture holds; ratio: height of the picture / its width (see shaped)"""
    fr = site["frames"][group]; dz = fr.dz if fr is not None else 0.0; out = (lambda q: fr.out(q)) if fr is not None else np.asarray
    if points is None: q = np.vstack([np.asarray(g.exterior.coords) for g in getattr(f.hull, "geoms", [f.hull])]); q = out(q); points = np.vstack([np.c_[q, np.full(len(q), z + dz)] for z in (f.z0, f.z0 + f.cut)])
    W = []; R = [r for r in site["rooms"][group] if r.key in f.keys]
    for r in R:
        c = out(np.asarray(r.area.simplify(.02).exterior.coords)); d = np.diff(c, axis=0); W += zip(np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90, np.hypot(*d.T))
    A, L = np.array(W).T; off = lambda b: (A - b + 45) % 90 - 45; base = max(np.arange(0, 90, .5), key=lambda b: (L * (np.abs(off(b)) < 1)).sum()); k = np.abs(off(base)) < 1.2; base = float(base + (off(base)[k] * L[k]).sum() / L[k].sum()); t = 18 / LENS * (1 - 2 * MARGIN); best = None; P = np.asarray(points, float)
    for a in [base + 90 * k for k in range(4)] if turn is None else [turn]:
        a = (a + 180) % 360 - 180; c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); X, Y, Z = P[:, 0] * c + P[:, 1] * s, P[:, 1] * c - P[:, 0] * s, P[:, 2]; lx, hx, ly, hy = (-X + t * Z).max(), (X + t * Z).max(), (-Y + t * ratio * Z).max(), (Y + t * ratio * Z).max(); d = max((lx + hx) / (2 * t), (ly + hy) / (2 * t * ratio)); cx, cy = (hx - lx) / 2, (hy - ly) / 2
        if best is None or d < best[0] * .985 or d < best[0] * 1.015 and abs(a) < abs(best[1]) - 1: best = (d, a, cx * c - cy * s, cx * s + cy * c)          # as large as it can be; of two that are equal the one that stands as it is drawn
    d, a, x, y = best; h = d - (f.z0 + f.cut + dz); return dict(eye=(float(x), float(y), float(d)), turn=round(float(a), 2), lens=LENS, wide=36 / LENS * h, high=36 / LENS * h * ratio)


def turned(site, group, floors):
    """one turn for all floors of a building: the one of its biggest floor"""
    return max((place(site, group, f) for f in floors), key=lambda q: q["wide"])["turn"]


def shaped(site, group, floors, turn):
    """the format of the pictures, one for all floors of a building: a floor that is almost square would fill only half of a wide one"""
    w = lambda r: max(place(site, group, f, turn=turn, ratio=r)["wide"] for f in floors); full = w(1.0); return next((r for r in (9 / 16, 2 / 3, 3 / 4, .88) if w(r) < 1.05 * full), 1.0)


def camera(f, q):
    import bpy
    c = bpy.data.cameras.new("cam"); o = bpy.data.objects.new(f"cam {f.view}", c); bpy.context.scene.collection.objects.link(o); o.location = q["eye"]; o.rotation_euler = (0, 0, math.radians(q["turn"])); c.lens = q["lens"]; c.sensor_width = 36; c.clip_start = 1; c.clip_end = 1000; bpy.context.scene.camera = o; return o


def light(f, q):
    """an even bright sky and a wide soft sun from the upper left of the picture; the sky is one for all floors"""
    import bpy, mathutils
    w = bpy.data.worlds.get("sky floors")
    if w is None: w = bpy.data.worlds.new("sky floors"); w.use_nodes = True; w.use_fake_user = True; b = w.node_tree.nodes["Background"]; b.inputs[0].default_value = (*SKY_COLOUR, 1); b.inputs[1].default_value = SKY
    f_ = bpy.data.lights.new("fill", "SUN"); f_.energy = FILL; f_.angle = math.radians(70); o = bpy.data.objects.new(f"fill {f.name}", f_); bpy.context.scene.collection.objects.link(o); o["only"] = f.view          # from straight above, very wide: small rooms are no dark pits
    bpy.context.scene.world = w; l = bpy.data.lights.new("sun", "SUN"); l.energy = SUN["power"]; l.color = (1.0, .945, .87); l.angle = math.radians(SUN["soft"]); s = bpy.data.objects.new(f"sun {f.name}", l); bpy.context.scene.collection.objects.link(s); a, e = math.radians(q["turn"] + 90 - SUN["from_"]), math.radians(SUN["high"]); s.rotation_euler = mathutils.Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler(); s["only"] = f.view; return s


# ------------------------------------------------------------------ what stands on the floor
WHOLE = ("plant", "plant2", "floorlamp", "tablelamp", "outdoor pot", "armchair", "bed", "chair")          # models are never cut
OFF = ("pendant", "pendant_table", "pendant_bed", "pendant_hall", "spot", "blind", "curtains", "lamp light", "evening lamp")          # a curtain from above is a crumpled strip before the window


def fill(F, keys):
    """furnishes these rooms like for their own pictures, without making what is taken away again: lamps and spots of the ceiling, the cloth of curtains and blinds. Their places are still found, so that every plant stands where it stands in the room"""
    from . import comfort
    old = comfort.drapes; F.spots = F.lamp_over = F.blind = lambda *a, **k: None; comfort.drapes = lambda *a, **k: None
    try: F.run(keys)
    finally: comfort.drapes = old; del F.spots, F.lamp_over, F.blind


def clear(F, floors, say=print):
    """takes away what hangs over the knife or would hide what stands under it (lamps of the ceiling, rails, wall cabinets, hoods), and cuts what stands through it (wardrobes, tall units, curtains). Things on floors nobody sees go too"""
    import bpy, mathutils
    bpy.context.view_layer.update(); dz = F.f.dz if F.f is not None else 0.0; gone = n = 0; keep = []
    for g in F.made:
        B = {o.name: [(o.matrix_world @ mathutils.Vector(c)).z - dz for c in o.bound_box] for o in g.obs if o.type != "LIGHT"}; z = min((min(b) for b in B.values()), default=-99); f = next((f for f in floors if f.z0 - .15 < z < f.z1 + .25), None); left = []
        for o in list(g.obs):
            b = B.get(o.name)
            if f is None or b is None or g.name in OFF or min(b) > f.z0 + f.cut - .03 or g.name == "bookcase" and min(b) > max(max(b) for b in B.values()) - .046 or g.name == "counter" and min(b) > f.z0 + 1.32: bpy.data.objects.remove(o); gone += 1; continue
            o["only"] = f.view; left.append(o)
            at = f.z0 + f.cut - .005
            if g.name == "bookcase": at = min(at, max(max(b) for b in B.values()) - .045)          # shelves and racks without their top board: one sees what lies in them
            if max(b) > at + .001 and g.name not in WHOLE and o.type == "MESH" and not o.modifiers: knife(o, at + dz); n += 1
        g.obs = left
        if left: keep.append(g)
    F.made = keep; say(f"  {gone} things over the cut left out, {n} cut")


def knife(o, z):
    """cuts a thing level at z (world) and closes it; what is no closed body (a curtain) stays open"""
    import bmesh, mathutils
    if o.data.users > 1: o.data = o.data.copy()
    M = o.matrix_world.inverted(); at = M @ mathutils.Vector((0, 0, z)); up = (o.matrix_world.to_3x3().transposed() @ mathutils.Vector((0, 0, 1))).normalized(); bm = bmesh.new(); bm.from_mesh(o.data)
    r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=at, plane_no=up, clear_outer=True, dist=1e-6); E = [e for e in r["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid]; V = {v for e in E for v in e.verts}
    if E and all(sum(e in E_ for e in v.link_edges) % 2 == 0 for E_ in [set(E)] for v in V):
        got = bmesh.ops.triangle_fill(bm, use_beauty=False, use_dissolve=False, edges=E, normal=up); L = bm.loops.layers.uv
        for f in [f for f in got["geom"] if isinstance(f, bmesh.types.BMFace)]:
            f.smooth = False; by = next((k for e in f.edges for k in e.link_faces if k is not f and k not in got["geom"]), None)
            if by: f.material_index = by.material_index
            for l in f.loops:
                if "m" in L: l[L["m"]].uv = l.vert.co.xy
                if by and "piece" in L: l[L["piece"]].uv = by.loops[0][L["piece"]].uv
    bm.to_mesh(o.data); bm.free(); o.data.update()


def lifts(F, floors):
    """a lift stands on each floor, or one looks down a dark shaft: a floor, three light walls, open to its door"""
    from .shapes import Group
    from .tags import cut_at
    made = []; is_lift = lambda r: any(q in " ".join(r.texts).upper() for q in ("ASANS", "LIFT", "ELEVATOR"))
    for f in floors:
        R = [r.area for r in F.rooms.values() if r.key in f.keys and (is_lift(r) or F.s["kinds"][r.key] == "lift")]; doors = [p for p in F.parts if p.kind == "door"]
        for q in f.wells:
            if not 1.0 < q.area < 8 or not any(q.intersection(a).area > .5 * q.area for a in R): continue
            b = q.buffer(-.05, join_style=2); b = max(getattr(b, "geoms", [b]), key=lambda g: g.area); c = np.asarray(b.minimum_rotated_rectangle.exterior.coords)[:-1]
            if b.area < .9 * Polygon(c).area: b = max((box(*k) for k in [b.bounds]), key=lambda g: g.area)
            c = np.asarray(Polygon(c).exterior.coords)[:-1]; m = c.mean(0); leaf = cut_at(doors, f.z0 + 1.0); E = [(c[i], c[(i + 1) % 4]) for i in range(4)]; way = min(range(4), key=lambda i: Point((E[i][0] + E[i][1]) / 2).distance(leaf)); g = Group("lift"); steel = dict(kind="lacquer", colour="#dfdfdc", gloss=.45); h = f.cut - .06
            g.plate(Polygon(c), -.03, -.004, dict(kind="lacquer", colour="#d6d2ca", gloss=.4), .001)
            for i, (p, k) in enumerate(E):
                if i == way: continue
                n = m - (p + k) / 2; n = n / np.linalg.norm(n); g.plate(Polygon([p, k, k + n * .035, p + n * .035]), 0, h, steel, .001)
            F.lay(g, f.z0); made.append(g)
            for o in g.obs: o["only"] = f.view
    return made


def base(site, group, f, dz):
    """the ground under a floor, open where one looks down a well, and the dark end of each shaft"""
    from .shapes import Group
    fr = site["frames"][group]; c = f.hull.centroid; z = f.z0 - UNDER - .003; g = Group("under the floor"); r = 160; area = box(c.x - r, c.y - r, c.x + r, c.y + r) - (f.look.buffer(-.01) if f.wells else Polygon()); P = lambda q: [(*(fr.out(q[:, :2]) if fr is not None else q[:, :2])[k], z + dz) for k in range(len(q))]
    from .tags import _tri
    V, F_ = [], []
    for t in _tri(area): a, b = t[1] - t[0], t[2] - t[0]; t = t if a[0] * b[1] > a[1] * b[0] else t[::-1]; F_.append((len(V), len(V) + 1, len(V) + 2)); V += P(np.asarray(t))
    a = np.asarray(V); up = np.cross(a[1] - a[0], a[2] - a[0])[2] > 0; g.add(V, F_ if up else [q[::-1] for q in F_], GROUND, smooth=0)
    if f.wells:
        for o in g.obs: o.visible_shadow = o.visible_diffuse = False          # the light of the sky reaches the storey below as it does through its windows, or every stair ends in a black hole
        x0, y0, x1, y1 = f.look.bounds; q = np.array([(x0 - 1, y0 - 1), (x1 + 1, y0 - 1), (x1 + 1, y1 + 1), (x0 - 1, y1 + 1)]); z = f.below - .01; V = P(q); g.add(V, [(0, 1, 2, 3)], PIT, smooth=0)
    for o in g.obs: o["only"] = f.view
    g.obs[0].data.materials[0]["paper"] = 1; return g


# ------------------------------------------------------------------ the whole
def items(S, site):
    """what stands where: every room when dress.whole knows it, else the furnished flat of the project"""
    try: from . import whole
    except ImportError: return S.layout(site)
    return whole.items(S, site)


def bundles(project, names=None, most=24):
    """which floors go into one file: a furnished flat floor of 20 rooms takes 3 GB while it is built, a cellar almost nothing -> [[view, ..]]; names: only these views"""
    S = importlib.import_module(f"projects.{project}.scene"); site = S.site(); out = []; full = 99
    for f in unique(site, S):
        if names and f.view not in names and f.name not in names: continue
        n = sum(site["kinds"][k] not in ("lift", "shaft", "stairs", "store", "garage", "technical", "balcony") for k in f.keys)
        if full + n > most: out.append([]); full = 0
        out[-1].append(f.view); full += n
    return out


def pack(project, sty, out=None, names=None):
    """all wanted floors in one style in one file -> its path. Its text "views" holds one view for each, floor_<name>, as dress/shot.py wants it"""
    import bpy, json
    from . import build, check, furnish, render
    while int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]) / 1e6 < min(5.0, float(os.environ.get("DRESS_ROOM", 5.0))): time.sleep(5)
    T = [("start", time.time())]; mark = lambda n: (T.append((n, time.time())), print(f"  {n}: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True) if os.environ.get("DRESS_MEM") else None); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; S = importlib.import_module(f"projects.{project}.scene"); st = render.style(sty); st["finishes"].setdefault("out/cut", CUT); site = S.site(); g = S.MAIN; fr = site["frames"][g]; dz = fr.dz if fr is not None else 0.0; its = items(S, site)
    floors = [f for f in unique(site, S) if not names or f.name in names or f.view in names]; mark("read"); w, who = cut(site, g, floors); mark("cut"); old = site.get("zone"); knives = [f.z0 + f.cut + dz for f in floors]; under = [_roofs(site, g, f, dz) for f in floors if f.bare is not None]
    zone = lambda c, q: "cut" if min(abs(c[2] - k) for k in knives) < 1e-4 or any(u(c) for u in under) else old(c, q) if old else None
    made = build.Lock(dict(site, **open_corners(site, g, floors), world=w, cache=None, zone=zone, rules=[(glob.escape(p.full), "cut", "stair/floor") for p in w.parts if p.kind == "stair"] + [("*", "cut", "out/cut")] + list(site.get("rules", ()))), st).add(); mark("building")
    for o in made: o["only"] = who[o["part"]][0].view
    if held(site, g, w, who, made, floors): raise SystemExit("the cut building is not the clay: no picture")
    mark("test"); render.settings(sc); F = furnish.Furnish(site, g, its, st); mark("windows and doors"); fill(F, [k for f in floors for k in f.keys if site["kinds"][k] not in ("lift", "shaft")]); mark("furniture"); check.clashes(F); mark("clashes"); clear(F, floors); lifts(F, floors); note = {}; turn = turned(site, g, unique(site, S)); ratio = shaped(site, g, unique(site, S), turn)
    for f in floors:
        P = np.vstack([_points(o) for o in made if o["only"] == f.view]); q = place(site, g, f, P[P[:, 2] > f.z0 - UNDER + dz - .01], turn, ratio); camera(f, q); light(f, q); base(site, g, f, dz)
        note[f.view] = dict(world="sky floors", ev=0.0, white=None, look="AgX - Medium High Contrast", lamps=False, ratio=ratio, nd=1.0, held=True, inside=False, more=1, meter=True, above=PAPER, bright=0, dim=0.0, inner=1.0, sun=1.0, floor=dict(name=f.name, same=f.same, cut=f.cut, **q))
    bpy.data.texts.new("views").write(json.dumps(note)); mark("light"); out = out or f"{site['out']}/render/{sty}_floors.blend"; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); del F, made, w, who, its; gc.collect(); bpy.data.orphans_purge(do_recursive=True)
    for m in bpy.data.images: m.buffers_free()          # the pictures were opened to read their middle colour: five floors would need 8 GB
    bpy.ops.file.pack_all(); bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True); mark("saved")
    print("  time: " + ", ".join(f"{k} {b - a:.0f} s" for (_, a), (k, b) in zip(T, T[1:])) + f"; most memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True); print(f"  packed {', '.join(note)}: {os.path.getsize(out) / 1e6:.0f} MB in {T[-1][1] - T[0][1]:.0f} s  {out}", flush=True); return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[1] == "list":
        S = importlib.import_module(f"projects.{a[0]}.scene"); s = S.site()
        print("  files:", "; ".join(", ".join(b) for b in bundles(a[0]))); L = unique(s, S); turn = turned(s, S.MAIN, L)
        for f in L: q = place(s, S.MAIN, f, turn=turn); print(f"  {f.view:22s} = {', '.join(f.same):24s} floor {f.z0:6.2f}, cut {f.cut:.2f} over it, {len(f.keys)} rooms, {len(f.wells)} wells, turned {q['turn']:.1f}, picture holds {q['wide']:.1f} x {q['high']:.1f} m")
    else: pack(a[0], a[1], a[3] if len(a) > 3 else None, a[4].split(",") if len(a) > 4 else None)
