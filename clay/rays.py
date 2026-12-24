"""Rays against triangles (embree) in its watertight mode: no ray slips through the joint of two triangles."""
import numpy as np


class Rays:
    def __init__(self, V, F):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh
        self.V, self.F = np.asarray(V, float), np.asarray(F).astype(np.int32)
        self.o = (self.V.min(0) + self.V.max(0)) / 2
        self.scene = rtcore_scene.EmbreeScene(robust=True)
        TriangleMesh(scene=self.scene, vertices=(self.V - self.o).astype(np.float32), indices=self.F)
        a, b, c = (self.V[self.F[:, k]] for k in range(3)); n = np.cross(b - a, c - a)
        long = np.max([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], axis=0)
        self.sliver = np.linalg.norm(n, axis=1) < 0.002 * long  # triangles thinner than 2 mm: left over from booleans, their direction means nothing
        self.first, self.normals = a, n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        self._keep_thin_parts_of_real_faces()

    def _keep_thin_parts_of_real_faces(self):
        """a long curved strip is cut into triangles that are thin too: one that lies in the plane of a real face beside it belongs to that face"""
        t = np.nonzero(self.sliver)[0]
        if not len(t):
            return
        n = len(self.V); key = lambda f: (lambda a, b: np.minimum(a, b) * n + np.maximum(a, b))(self.F[f][:, [0, 1, 2]].ravel().astype(np.int64), self.F[f][:, [1, 2, 0]].ravel().astype(np.int64))
        mine = key(t); all_ = key(slice(None)); hit = np.nonzero(np.isin(all_, mine))[0]; o = np.argsort(all_[hit], kind="stable"); k, f = all_[hit][o], hit[o] // 3
        i = np.nonzero(k[:-1] == k[1:])[0]; a, b = f[i], f[i + 1]; flat = np.abs(np.einsum("ij,ij->i", self.normals[a], self.normals[b])) > 0.9999; a, b = a[flat], b[flat]
        for _ in range(200):
            m = self.sliver[a] != self.sliver[b]
            if not m.any():
                break
            self.sliver[a[m]] = False; self.sliver[b[m]] = False

    def hit(self, o, d):
        """first triangle (-1: none) and distance along d, computed from its plane (double precision)"""
        f = self.scene.run((o - self.o).astype(np.float32), d.astype(np.float32), query="INTERSECT")
        g = f >= 0; m = self.normals[f[g]]; den = np.einsum("ij,ij->i", m, d[g]); z = np.full(len(o), np.inf)
        z[g] = np.einsum("ij,ij->i", self.first[f[g]] - o[g], m) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        return f, z
