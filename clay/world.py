"""The model of a whole site: named solids in one coordinate system (metres, absolute levels)."""
from __future__ import annotations
import fnmatch, os
from dataclasses import dataclass, replace
import numpy as np
from . import solid as S


@dataclass
class Part:
    name: str           # what it is, e.g. "outer walls"
    group: str          # building or "site"
    storey: str         # storey name, or the kind of ground
    solid: object
    kind: str = ""      # wall, slab, roof, glass, stair, guard, ground, water, plant ...
    inferred: str = ""  # why it is there when no line draws it

    @property
    def full(self):
        return f"{self.group}/{self.storey}/{self.name}"


class World:
    def __init__(self):
        self.parts: list[Part] = []
        self.notes = {}     # outlines the checks need besides the solids (plot, painted lines); they are kept with the model

    def add(self, name, solid, group="site", storey="ground", kind="", inferred=""):
        if solid is None or solid.is_empty():
            print(f"  ! empty part left out: {group}/{storey}/{name}")
            return None
        p = Part(name, group, storey, solid, kind, inferred)
        self.parts.append(p)
        return p

    def place(self, other: "World", frame, group):
        """a building modelled once, placed at its position, rotation, mirroring and level"""
        for p in other.parts:
            self.parts.append(replace(p, solid=frame.solid(p.solid), group=group))

    def home(self, frame, group):
        """the parts of a placed building in its own frame again, to compare them with its own sheets. Works on the finished model from a file too, where the building before placing is gone"""
        return [replace(p, solid=frame.back(p.solid)) for p in self.parts if p.group == group]

    def pick(self, group="*", storey="*", name="*", kind="*", skip=()):
        return [p for p in self.parts if fnmatch.fnmatch(p.group, group) and fnmatch.fnmatch(p.storey, storey)
                and fnmatch.fnmatch(p.name, name) and fnmatch.fnmatch(p.kind, kind) and p.kind not in skip]

    def solid(self, parts=None):
        return S.union([p.solid for p in (self.parts if parts is None else parts)])

    def bounds(self, parts=None):
        b = np.array([p.solid.bounding_box() for p in (self.parts if parts is None else parts)])
        return tuple(b[:, :3].min(0)) + tuple(b[:, 3:].max(0))

    def report(self):
        import collections
        g = collections.Counter((p.group, p.storey) for p in self.parts)
        for k, n in g.items():
            print(f"  {k[0]:14s} {k[1]:14s} {n} parts")
        bad = [p.full for p in self.parts if p.solid.volume() < 1e-6]
        if bad:
            print("  ! parts without volume:", bad)


def settle(world, order=("wall", "slab", "roof", "stair", "frame", "door", "glass", "guard", "paving", "ground"), least=5e-4, only=lambda a, b: True):
    """no two parts take up the same space: what comes later in `order` (same kind: later in the model) gives way. Then loose pieces without thickness are dropped"""
    rank = {k: i for i, k in enumerate(order)}; P = sorted((p for p in world.parts if p.kind in rank), key=lambda p: rank[p.kind]); B = [np.array(p.solid.bounding_box()) for p in P]; n = 0
    for j, b in enumerate(P):
        cut = [a.solid for i, a in enumerate(P[:j]) if (B[i][:3] < B[j][3:]).all() and (B[j][:3] < B[i][3:]).all() and only(a, b)]; cut = [c for c in cut if (c ^ b.solid).volume() > least]
        if cut: b.solid = b.solid - S.union(cut); n += 1
    for p in world.parts:
        c = p.solid.decompose(); good = [q for q in c if q.surface_area() > 1e-9 and 2 * q.volume() / q.surface_area() >= 6e-4]
        if len(good) < len(c) and good: p.solid = S.union(good)
    return n


def keep(world, path):
    """write a finished model to a file, so that the picture processes need not build it again"""
    import pickle
    with open(path + ".new", "wb") as f:
        pickle.dump(([(p.name, p.group, p.storey, *mesh(p.solid), p.kind, p.inferred) for p in world.parts], world.notes), f, protocol=5)
    os.replace(path + ".new", path)


def kept(path):
    import pickle
    from manifold3d import Manifold, Mesh64
    w = World(); parts, w.notes = pickle.load(open(path, "rb"))
    for n, g, s, V, F, k, i in parts:
        w.parts.append(Part(n, g, s, Manifold(Mesh64(vert_properties=V, tri_verts=F.astype(np.uint64))), k, i))
    return w


def once(build):
    """for the build() of a project: takes the finished model from the file named in CLAY_MODEL if there is one"""
    def f(*a, **k):
        p = os.environ.get("CLAY_MODEL")
        return kept(p) if p and os.path.exists(p) else build(*a, **k)
    f.__doc__ = build.__doc__; return f


def mesh(m):
    q = m.to_mesh64()
    return np.asarray(q.vert_properties)[:, :3].astype(float), np.asarray(q.tri_verts).astype(int)
