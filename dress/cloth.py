"""A small cloth solver in numpy. A sheet is a grid of points that keeps the lengths of its pattern, falls, lies on things and on itself; two sheets sewn at the edge are a bag that keeps its volume.
Fine grids (8 to 15 mm) settle in seconds, that is where seams pucker and wool falls into small folds. Results are stored: the same cloth is not computed twice."""
from __future__ import annotations
import hashlib, math, os
import numpy as np
from . import assets as A

VERSION = 1                                                     # another number here: every stored cloth is computed again


def _keep(path, write):
    """stores a result in one step: several programs may want the same one at a time"""
    os.makedirs(os.path.dirname(path), exist_ok=True); t = f"{path}.{os.getpid()}"
    with open(t, "wb") as f: write(f)
    os.replace(t, path)


class Solid:
    """what the cloth lies on: a grid of distances to the surface of some objects, negative inside. Closed meshes are taken as they are; library models with open shells are solid below their top"""
    def __init__(self, obs, cell=.02, near=.09, low=None):
        import bpy
        from mathutils.bvhtree import BVHTree
        from scipy import ndimage as nd
        bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); V, T, sets = [], [], []; n = 0; key = hashlib.sha256(repr((cell, near, low, VERSION)).encode())
        for o in obs:
            if o.type != "MESH" or not len(o.data.polygons): continue
            e = o.evaluated_get(dg); m = e.to_mesh(); m.calc_loop_triangles(); v = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get("co", v); M = np.array(o.matrix_world); v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; t = np.empty(len(m.loop_triangles) * 3, np.int32); m.loop_triangles.foreach_get("vertices", t); t = t.reshape(-1, 3); e.to_mesh_clear()
            if np.linalg.det(M[:3, :3]) < 0: t = t[:, ::-1]
            key.update(np.round(v, 3).astype(np.float32).tobytes()); E = np.sort(np.vstack([t[:, :2], t[:, 1:], t[:, ::2]]), axis=1); _, c = np.unique(E, axis=0, return_counts=True); sets.append(((v, t), bool((c == 2).all()), v.min(0), v.max(0))); V.append(v); T.append(t + n); n += len(v)
        self.key = key.hexdigest(); self.c = cell; self.mesh = np.vstack(V), np.vstack(T); path = f"{A.STORE}/cloth/solid_{self.key[:20]}.npz"
        if os.path.exists(path): q = np.load(path); self.d, self.lo = q["d"].astype(np.float32), q["lo"]; self.n = np.array(self.d.shape); return
        V = np.vstack(V); self.lo = lo = V.min(0) - near - 2 * cell; hi = V.max(0) + near + 2 * cell; N = np.ceil((hi - lo) / cell).astype(int) + 1; full = np.zeros(N, bool); z = lo[2] + cell * np.arange(N[2])
        for (v, t), closed, a, b in sets:                       # which grid points lie inside: a ray down every column
            tree = BVHTree.FromPolygons(v.tolist(), t.tolist())
            for i in range(max(0, int((a[0] - lo[0]) / cell)), min(N[0], int((b[0] - lo[0]) / cell) + 2)):
                for j in range(max(0, int((a[1] - lo[1]) / cell)), min(N[1], int((b[1] - lo[1]) / cell) + 2)):
                    p = [float(lo[0] + cell * i) + 1e-5, float(lo[1] + cell * j) + 1e-5, float(b[2]) + .01]; deep, top = 0, None
                    for _ in range(60):
                        h, q, _, _ = tree.ray_cast(p, (0, 0, -1))
                        if h is None: break
                        if not closed: full[i, j] |= (z < h.z) & (z > (a[2] if low is None else low)); break
                        if deep <= 0 < deep + (1 if q.z > 0 else -1): top = h.z
                        was = deep; deep += 1 if q.z > 0 else -1
                        if was > 0 >= deep and top is not None: full[i, j] |= (z < top) & (z > h.z)
                        p[2] = h.z - 1e-5
        d = np.where(full, -(nd.distance_transform_edt(full) - .5), nd.distance_transform_edt(~full) - .5) * cell; tree = BVHTree.FromPolygons(V.tolist(), np.vstack(T).tolist()); I = np.argwhere((np.abs(d) < 2.6 * cell)); sign = np.where(full[tuple(I.T)], -1.0, 1.0)
        d[tuple(I.T)] = sign * np.array([(tree.find_nearest(p)[3] or 0.0) for p in (lo + cell * I).tolist()]); self.d = d.astype(np.float16).astype(np.float32); self.n = np.array(N); _keep(path, lambda f: np.savez_compressed(f, d=self.d.astype(np.float16), lo=lo))

    def _mix(self, P, D):
        """the values of a grid at points between its nodes"""
        q = (P - self.lo) / self.c; i = np.minimum(np.maximum(q, 0).astype(np.int32), self.n - 2); f = np.minimum(np.maximum(q - i, 0), 1).astype(np.float32); s1 = int(self.n[2]); s0 = int(self.n[1]) * s1; k = i[:, 0] * s0 + i[:, 1] * s1 + i[:, 2]; x, y, z = (f.T if D.ndim == 1 else f.T[..., None])
        c00 = D[k] * (1 - z) + D[k + 1] * z; c01 = D[k + s1] * (1 - z) + D[k + s1 + 1] * z; c10 = D[k + s0] * (1 - z) + D[k + s0 + 1] * z; c11 = D[k + s0 + s1] * (1 - z) + D[k + s0 + s1 + 1] * z; return (c00 * (1 - y) + c01 * y) * (1 - x) + (c10 * (1 - y) + c11 * y) * x, q

    def at(self, P):
        """distance to the surface at points (n, 3)"""
        d, q = self._mix(P, self.d.ravel()); o = q - np.minimum(np.maximum(q, 0), self.n - 1); return d + np.sqrt((o * o).sum(1)) * self.c

    def out(self, P):
        """the way out of the solid at these points"""
        if not hasattr(self, "g"): self.g = np.stack(np.gradient(self.d), -1).reshape(-1, 3)
        g = self._mix(P, self.g)[0]; return g / np.maximum(np.sqrt((g * g).sum(1)), 1e-6)[:, None]

    def exact(self, P):
        """distance to the faces themselves (minus: behind them) and the way out. The grid rounds edges and folds off by some mm, this does not"""
        if not hasattr(self, "tree"): from mathutils.bvhtree import BVHTree; self.tree = BVHTree.FromPolygons(self.mesh[0].tolist(), self.mesh[1].tolist())
        d, u = np.empty(len(P), np.float32), np.empty((len(P), 3), np.float32)
        for i, p in enumerate(P.tolist()): q, n, _, r = self.tree.find_nearest(p); v = np.subtract(p, q); s = 1 if v @ np.array(n) >= 0 else -1; d[i] = s * r; u[i] = v * s / r if r > 1e-4 else n
        return d, u


def _pull(A, B, l, k, squeeze=1.0, stick=False):
    """points A and B come back to their distance l. squeeze below 1: they give way when pushed together; stick: only pushed apart, never pulled"""
    D = B - A; r = np.sqrt(np.einsum("...i,...i", D, D)) + 1e-9; c = (r - l) / r * (.5 * k)
    if stick: c = np.minimum(c, 0)
    elif squeeze < 1: c = np.where(c < 0, c * squeeze, c)
    D *= c[..., None]; A += D; B -= D


def areas(X):
    """the area vector of every point of the sheets"""
    a, b = np.empty_like(X), np.empty_like(X); a[:, :, 1:-1] = X[:, :, 2:] - X[:, :, :-2]; a[:, :, 0] = X[:, :, 1] - X[:, :, 0]; a[:, :, -1] = X[:, :, -1] - X[:, :, -2]; b[:, 1:-1] = X[:, 2:] - X[:, :-2]; b[:, 0] = X[:, 1] - X[:, 0]; b[:, -1] = X[:, -1] - X[:, -2]; N = np.cross(a, b) * .25
    if len(X) == 2: N[1] *= -1
    return N


def settle(X, D, solid=None, secs=1.0, sub=1200, g=9.8, stretch=1.0, squeeze=1.0, shear=.25, bend=.05, bend2=0.0, gap=.004, own=0.0, mu=.6, drag=2.0, stuff=None, fill=.25, air=0.0, weld=None, pin=None, keep=None, hold=0.0, tie=None, tied=0.0, stop=.4, ease=None, limp=None, name="", store=None):
    """X (sheets, rows, columns, 3): where the points start; D (rows, columns, 2): the pattern, it gives the lengths. gap: how far the points stay off the solid (minus: they sink in); own: distance the cloth keeps to itself; stuff, fill: how thick the filling between two sheets is at every point, how firmly it pushes; air: pressure as well;
    weld: points where the two sheets are sewn together; pin: points that do not move; keep, hold: a filling remembers this shape, how strongly; tie, tied: a place every point is drawn to; squeeze below 1: the threads give way when pushed together; stop: damping at the end; ease (rows, columns[, 2]): how much longer (minus: shorter, as in a seam) the threads are than the pattern, across and along; limp (0 to 1 per point): where the stiffness against bending is lost, as in an ironed fold"""
    X = np.array(X, np.float32); D = np.asarray(D, np.float32); path = None
    if store:
        h = hashlib.sha256(X.tobytes() + D.tobytes() + (solid.key if solid else "").encode() + repr((VERSION, secs, sub, g, stretch, squeeze, shear, bend, bend2, gap if np.ndim(gap) == 0 else float(np.sum(gap)), own, mu, drag, air, fill, hold, tied, stop, name)).encode() + b"".join(np.asarray(q).tobytes() for q in (weld, pin, keep, ease, stuff, tie, limp) if q is not None)); path = f"{store}/{h.hexdigest()[:24]}.npy"
        if os.path.exists(path): return np.load(path)
    L, ny, nx, _ = X.shape; dt = 1.0 / sub; V = np.zeros_like(X); n = L * ny * nx; S = slice; links = []; E = None if ease is None else np.broadcast_to(np.asarray(ease, np.float32)[..., None] if np.ndim(ease) == 2 else ease, (ny, nx, 2)); long = lambda a, b, ax=None: np.sqrt(((D[b] - D[a]) ** 2).sum(-1)) * np.float32(1 if E is None else 1 + .5 * (E[a] + E[b])[..., ax] if ax is not None else 1 + .5 * (E[a] + E[b]).mean(-1))
    for step, k in ((1, stretch), (2, bend), (4, bend2)):       # threads, then stiffness against bending over two and four cells; in colours: no point twice at a time
        for c in range(2 * step if k else 0):
            for ax, m in ((1, nx), (0, ny)):
                a, b = S(c, m - step, 2 * step), S(c + step, m, 2 * step); a, b = ((S(None), a), (S(None), b)) if ax else ((a,), (b,)); links.append((X[(S(None), *a)], X[(S(None), *b)], long(a, b, 1 - ax), k if limp is None or step == 1 else k * (1 - np.maximum(limp[a], limp[b])).astype(np.float32), squeeze, step > 1))
    for c in (0, 1) if shear else ():
        r0, r1 = S(c, ny - 1, 2), S(c + 1, ny, 2); links += [(X[:, r0, a], X[:, r1, b], long((r0, a), (r1, b)), shear, 1.0, False) for a, b in ((S(0, nx - 1), S(1, nx)), (S(1, nx), S(0, nx - 1)))]
    links = [q for q in links if q[0].size]
    fixed = X[:, pin].copy() if pin is not None else None; G = np.float32(g * dt * dt); steps = int(secs * sub); pairs = None; near = None; flat = np.tile(D.reshape(-1, 2), (L, 1)); gp = np.broadcast_to(np.asarray(gap, np.float32), (L, ny, nx)).reshape(-1)
    cell2 = float(np.linalg.norm(D[ny // 2, nx // 2 + 1] - D[ny // 2, nx // 2]) * np.linalg.norm(D[ny // 2 + 1, nx // 2] - D[ny // 2, nx // 2])); stuff = None if stuff is None else np.asarray(stuff, np.float32)
    tie = None if tie is None else np.asarray(tie, np.float32)
    if keep is not None: keep = np.asarray(keep, np.float32); k0 = keep.reshape(-1, 3) - keep.reshape(-1, 3).mean(0)
    for it in range(steps):
        t = it / steps; P = X.copy(); q = drag if t < 1 - stop else drag + 14.0 * (t - 1 + stop) / max(stop, 1e-6); V *= 1 - min(q * dt, .5); X += V * dt; X[..., 2] -= G
        for q in links: _pull(*q)
        if stuff is not None: _pull(X[0], X[1], stuff * min(1.0, .1 + 2.2 * t), fill, .5)
        if air: X += areas(X) * np.float32(air * dt * dt / cell2)
        if weld is not None: m = X[:, weld].mean(0); X[:, weld] = m
        if hold and it % 4 == 0: F = X.reshape(-1, 3); c = F.mean(0); U, _, W = np.linalg.svd((F - c).T @ k0); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ W))]) @ W; F += ((k0 @ R.T.astype(np.float32)) + c - F) * np.float32(hold)
        if tie is not None: X += (tie - X) * np.float32(tied)
        F = X.reshape(-1, 3)
        if own:
            if it % 10 == 0:
                from scipy.spatial import cKDTree
                pr = cKDTree(F).query_pairs(own * 1.6, output_type="ndarray"); far = ((flat[pr[:, 0]] - flat[pr[:, 1]]) ** 2).sum(1) > (own * 1.9) ** 2; pairs = pr[far]
            if len(pairs):
                a, b = pairs.T; d = F[b] - F[a]; r = np.sqrt((d * d).sum(1)) + 1e-9; m = r < own
                if m.any():
                    a, b, d, r = a[m], b[m], d[m], r[m]; w = d * ((own - r) / r * .5)[:, None]; cnt = np.bincount(np.r_[a, b], minlength=n); idx = np.r_[a, b]; q = np.vstack([-w, w]); rel = ((F[b] - P.reshape(-1, 3)[b]) - (F[a] - P.reshape(-1, 3)[a])) * .10; q += np.vstack([rel, -rel])
                    for c in range(3): F[:, c] += (np.bincount(idx, q[:, c], n) / np.maximum(cnt, 1) * np.minimum(cnt, 1.6)).astype(np.float32)
        if solid is not None:
            if it % 8 == 0: near = np.flatnonzero(solid.at(F) < gp + .03)
            if len(near):
                Q = F[near]; d = solid.at(Q) - gp[near]; m = d < 0
                if m.any(): i = near[m]; Q = Q[m]; d = d[m]; u = solid.out(Q); Q = Q - u * d[:, None]; w = Q - P.reshape(-1, 3)[i]; w -= u * (w * u).sum(1)[:, None]; r = np.sqrt((w * w).sum(1)) + 1e-9; F[i] = Q - w * np.minimum(1.0, mu * -d / r + .02)[:, None]
        if pin is not None: X[:, pin] = fixed
        V = (X - P) * np.float32(sub)
    if path: _keep(path, lambda f: np.save(f, X))
    return X


class Room:
    """a wall behind (its face at y, the room before it) and the floor at z, as a solid"""
    def __init__(self, y, z): self.y, self.z = y, z; self.key = f"room {y:.4f} {z:.4f}"

    def at(self, P): return np.minimum(self.y - P[:, 1], P[:, 2] - self.z)

    def out(self, P): u = np.zeros_like(P); k = self.y - P[:, 1] < P[:, 2] - self.z; u[k, 1] = -1; u[~k, 2] = 1; return u


class Solids:
    """several solids as one, so that a growing pile need not be measured again"""
    def __init__(self, *s): self.s = [q for q in s if q is not None]; self.key = "".join(q.key for q in self.s)

    def at(self, P): return np.min([q.at(P) for q in self.s], axis=0)

    def exact(self, P):
        d, u = np.full(len(P), 9.0, np.float32), np.zeros((len(P), 3), np.float32); u[:, 2] = 1
        for s in self.s:
            i = np.flatnonzero(np.abs(s.at(P)) < .06)           # only what is near is measured
            if len(i): e, w = s.exact(P[i]); m = e < d[i]; d[i[m]], u[i[m]] = e[m], w[m]
        return d, u

    def out(self, P): d = np.argmin([q.at(P) for q in self.s], axis=0); u = np.zeros_like(P); [u.__setitem__(d == k, q.out(P[d == k])) for k, q in enumerate(self.s) if (d == k).any()]; return u


def touch(X, solid, gap, deep=.02):
    """the last mm: points that ended in the skin of what they lie on come out of it, up to deep; the rest stays"""
    X = np.array(X, np.float32); F = X.reshape(-1, 3)
    for _ in range(2):
        i = np.flatnonzero(np.abs(solid.at(F)) < gap + deep)
        if not len(i): break
        d, u = solid.exact(F[i]); m = (d < gap) & (d > -deep); F[i[m]] += u[m] * (gap - d[m])[:, None]
    from scipy.spatial import cKDTree
    N = areas(X).reshape(-1, 3); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]; N *= np.where((N * solid.out(F)).sum(1) < 0, -1, 1)[:, None]; up = np.zeros(len(F), np.float32); tree = cKDTree(F); wide = 1.2 * float(np.linalg.norm(X[0, 0, 1] - X[0, 0, 0]))
    for s in getattr(solid, "s", [solid]):                      # and the other way round: a seam or a thin edge below that would show between two threads lifts them
        if not hasattr(s, "mesh"): continue
        V = s.mesh[0]; V = V[(V > F.min(0) - .02).all(1) & (V < F.max(0) + .02).all(1)]
        if not len(V): continue
        r, i = tree.query(V, k=4, distance_upper_bound=wide); j, k = np.nonzero(np.isfinite(r)); i = i[j, k]; h = ((V[j] - F[i]) * N[i]).sum(1); m = (h > -gap) & (h < .012); np.maximum.at(up, i[m], (h[m] + gap).astype(np.float32))
    F += N * up[:, None]; return X


def lean(P, solid, back=(0, 1), sink=.008, most=.45):
    """moves a stiff thing (sheets of points) down until it stands and back until it leans on something -> its new place"""
    P = np.array(P, np.float32); F = P.reshape(-1, 3); b = np.array([*back, 0], np.float32); gone = 0.0
    for _ in range(80):                                         # what starts inside something comes forward first
        s = float(solid.at(F[::3]).min()) + sink
        if s >= 0: break
        F -= b * min(max(-s, .004), .04)
    for _ in range(6):
        for way, lim in ((np.array([0, 0, -1], np.float32), 9.0), (b, most)):
            q = 0.0
            for _ in range(60):
                s = float(solid.at(F[::3]).min()) + sink
                if s < 5e-4 or (way is b and gone + q + s > lim): break
                F += way * s; q += s
            gone += q if way is b else 0
        s = float(solid.at(F[::3]).min()) + sink
        if s > -5e-4: F -= b * .002; gone -= .002                # a hair off the back, then down again
    return P


def room(X, D, near):
    """how much room every point of a sheet has above and below before the sheet meets itself (half of the way to the other fold); near: how far to look. Two places belong to two folds when the way along the cloth is much longer than the way through the air"""
    from scipy.ndimage import minimum_filter
    from scipy.spatial import cKDTree
    ny, nx, _ = X.shape; N = areas(X[None])[0].reshape(-1, 3); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]; F = X.reshape(-1, 3); U = np.asarray(D, np.float32).reshape(-1, 2); R = np.full((2, len(F)), 9.0, np.float32); q = cKDTree(F).query_pairs(near, output_type="ndarray"); q = q[((F[q[:, 0]] - F[q[:, 1]]) ** 2).sum(1) < .36 * ((U[q[:, 0]] - U[q[:, 1]]) ** 2).sum(1)]; side = 1.2 * float(np.linalg.norm(U[1] - U[0]))
    for a, b in (q.T, q.T[::-1]):
        d = F[b] - F[a]; s = (d * N[a]).sum(1); m = (d * d).sum(1) - s * s < side * side          # only what lies straight above or below the point
        for k, e in ((0, 1), (1, -1)): i = m & (e * s > 0); np.minimum.at(R[k], a[i], np.abs(s[i]) / 2)
    return [minimum_filter(r.reshape(ny, nx), 3, mode="nearest") for r in R]


def raised(M, N, h, least=.3):
    """heights h over a sheet (along its normals N), made lower where the raised sheet would turn over in a narrow fold"""
    from scipy.ndimage import gaussian_filter, maximum_filter
    a = areas(M[None])[0]; q = np.maximum((a * a).sum(-1), 1e-16)
    for _ in range(24):
        bad = (areas((M + N * h[..., None])[None])[0] * a).sum(-1) < least * q
        if not bad.any(): break
        h = h * (1 - .3 * np.minimum(1.6 * gaussian_filter(maximum_filter(bad.astype(np.float32), 5), 1.5), 1))
    return h


def calm(X, D, still, k=30):
    """in a narrow valley the points of a sheet crowd and tangle: there they are drawn to the middle of their neighbours until one smooth valley is left. still: points that stay (the seam)"""
    from scipy.ndimage import gaussian_filter, maximum_filter
    X = np.array(X, np.float32); W = 0
    for _ in range(3):
        c = np.ones(X.shape[:3], np.float32); S = slice; o = S(None)
        for q in (1, 3):                                        # seen over one and over three cells, straight and across: crowded, or folded like a fan
            hi, lo, mid = S(2 * q, None), S(None, -2 * q), S(q, -q)
            for a, b, m in (((o, hi), (o, lo), (o, mid)), ((hi, o), (lo, o), (mid, o)), ((hi, hi), (lo, lo), (mid, mid)), ((hi, lo), (lo, hi), (mid, mid))): c[(o, *m)] = np.minimum(c[(o, *m)], np.linalg.norm(X[(o, *a)] - X[(o, *b)], axis=-1) / np.maximum(np.linalg.norm(D[a] - D[b], axis=-1), 1e-9))
        W = np.maximum(W, np.stack([np.minimum(1.5 * gaussian_filter(maximum_filter(np.clip((.72 - q) / .25, 0, 1), 5), 2.0), 1) for q in c]) * ~still)
        for _ in range(k): Y = X.copy(); Y[:, 1:-1, 1:-1] = .25 * (X[:, 2:, 1:-1] + X[:, :-2, 1:-1] + X[:, 1:-1, 2:] + X[:, 1:-1, :-2]); X += (Y - X) * (.8 * W)[..., None].astype(np.float32)
    return X


def flat(w, l, cell):
    """a pattern: rows along l, columns along w, its middle at 0"""
    nx, ny = max(6, round(w / cell) + 1), max(6, round(l / cell) + 1); return np.stack(np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-l / 2, l / 2, ny)), axis=-1)


def smooth(X, k=1):
    """takes the last roughness of the grid out"""
    for _ in range(k): Y = X.copy(); Y[..., 1:-1, :] = .5 * X[..., 1:-1, :] + .25 * (X[..., 2:, :] + X[..., :-2, :]); X = Y.copy(); X[..., 1:-1, :, :] = .5 * Y[..., 1:-1, :, :] + .25 * (Y[..., 2:, :, :] + Y[..., :-2, :, :])
    return X
