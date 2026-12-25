"""ground that is not level: the plot of the clay carried on over its edge, surfaces and plants that follow it. A project says g = Slope(M.OUT, G.LIMIT, far) and then g.level(x, y), g.carpet(area, ..), g.drape(plants)"""
import numpy as np
from clay.solid import polys, tin
from clay.world import mesh
from dress import build as B, site as D, stuff


class Slope:
    """out: work folder of the project; limit: outline of the ground in the clay; far: level of the land behind it; reach: metres until the ground beyond the clay has come to that level"""
    def __init__(self, out, limit, far, reach=16, kinds=("ground", "paving")): self.out, self.limit, self.far, self.reach, self.kinds, self.tree = out, limit, far, reach, kinds, None

    def level(self, x, y):
        """height of the ground: the top of the clay, beyond its edge carried on and let down to the level of the land"""
        from mathutils import Vector
        from mathutils.bvhtree import BVHTree
        if self.tree is None:
            V, F, n = [], [], 0
            for p in D.kept(self.out + "/model.pkl").parts:
                if p.group == "site" and p.kind in self.kinds: v, f = mesh(p.solid); V.append(v); F.append(f + n); n += len(v)
            self.tree = BVHTree.FromPolygons(np.vstack(V).tolist(), np.vstack(F).tolist(), all_triangles=True)
        a, b, c, d = self.limit.bounds; p = np.clip([x, y], [a + .02, b + .02], [c - .02, d - .02]); h = self.tree.ray_cast(Vector((*map(float, p), 60)), Vector((0, 0, -1)))[0]
        t = np.clip((np.hypot(*(p - [x, y])) - 7) / self.reach, 0, 1); z = h.z if h else self.far; return float(z + (self.far - z) * t * t * (3 - 2 * t))

    def on(self, x, y, up=1.65): return x, y, self.level(x, y) + up          # a place on the ground, by eye height

    def carpet(self, area, up, spec, name, step=1.0, at=None):
        """a surface that follows the ground, `up` metres over it, with its edges. at: another height for each point (a street that is level across)"""
        at = at or self.level; out = [mesh(tin(g, lambda x, y: at(x, y) + up, self.far - 4, step=step)) for g in polys(area)]; X = np.vstack([v[f] for v, f in out]); n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); flat = np.abs(n[:, 2]) > .3 * np.linalg.norm(n, axis=1)
        return B.mesh_object(name, X, np.where(flat[:, None, None], X[:, :, :2], np.stack([X[:, :, 0] + X[:, :, 1], X[:, :, 2]], 2)), np.zeros(len(X)), [stuff.make(spec)], col=B.collection("land"))

    def drape(self, o):
        """plants scattered on a level field come down on the slope"""
        v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); v[:, 2] += [self.level(x, y) for x, y in v[:, :2]]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel()); return o
