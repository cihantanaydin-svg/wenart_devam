"""A walk through the finished model: which floors can a person reach from the street, and where would they fall?
A line check never sees a hole in front of a stair, a forgotten door, a room without a way in or an open edge; a walk does.
    python3 -m clay.desk walk <project> [level ..]      the lists, and for every level a map: black wall, blue glass, brown door, green reached, yellow only through glass, red not reached
Every upright line of a 10 cm grid is cut with all solids. A place to stand has 1.60 m of air over it (low, so that only real walls stop the walk) and nothing solid within 20 cm; one goes on to places at most 20 cm away
and 25 cm higher or lower. Doors and gates count as open, glass as closed (a floor that is reached only through glass needs a door leaf there: look)."""
from __future__ import annotations
import re
import numpy as np
from .world import mesh

STEP, HEAD, KNEE, FALL = .25, 1.60, .62, .60
FLOORS = ("slab", "stair", "ground", "paving", "roof")


class Table:
    """solid intervals over every grid point, sorted by point and height"""
    def __init__(self, col, lo, hi, part, z0):
        o = np.lexsort((hi, col)); self.col, self.lo, self.hi, self.part, self.z0 = col[o], lo[o], hi[o], part[o], z0; self.key = self.col * 1000.0 + (self.hi - z0)

    def above(self, c, z):
        """first interval at point c whose top is over z: index and whether there is one"""
        i = np.searchsorted(self.key, c * 1000.0 + (z - self.z0), "right"); ok = i < len(self.key); ok[ok] = self.col[i[ok]] == c[ok]; return np.where(ok, i, 0), ok

    def below(self, c, z):
        i = np.searchsorted(self.key, c * 1000.0 + (z - self.z0), "right") - 1; ok = i >= 0; ok[ok] = self.col[i[ok]] == c[ok]; return np.where(ok, i, 0), ok

    def blocks(self, c, z, a, b):
        """is something solid at point c between z + a and z + b"""
        if not len(self.key): return np.zeros(len(c), bool)
        i, ok = self.above(c, z + a); return ok & (self.lo[i] < z + b)


def _cut(parts, idx, G):
    """all solids cut by upright lines: exact crossings with every triangle, joined to solid intervals"""
    x0, y0, nx, ny, h, z0 = G; C, Z, U, P = [], [], [], []
    for k, p in zip(idx, parts):
        V, F = mesh(p.solid); V = np.asarray(V, float); A, B, D = (V[np.asarray(F)[:, i]] for i in range(3)); n2 = (B[:, 0] - A[:, 0]) * (D[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (D[:, 0] - A[:, 0])
        g = np.abs(n2) > 1e-9; A, B, D, n2 = A[g], B[g], D[g], n2[g]
        if not len(A): continue
        T = np.stack([A, B, D]); lo, hi = T.min(0), T.max(0)
        i0 = np.maximum(np.ceil((lo[:, 0] - x0) / h), 0).astype(int); i1 = np.minimum(np.floor((hi[:, 0] - x0) / h), nx - 1).astype(int); j0 = np.maximum(np.ceil((lo[:, 1] - y0) / h), 0).astype(int); j1 = np.minimum(np.floor((hi[:, 1] - y0) / h), ny - 1).astype(int)
        w, l = i1 - i0 + 1, j1 - j0 + 1; m = np.where((w > 0) & (l > 0), w * l, 0); order = np.nonzero(m)[0]; cs = np.cumsum(m[order]); s = 0
        while s < len(order):
            e = max(s + 1, int(np.searchsorted(cs, (cs[s - 1] if s else 0) + 4_000_000))); t = order[s:e]; r = np.repeat(t, m[t]); q = np.arange(len(r)) - np.repeat(np.cumsum(m[t]) - m[t], m[t])
            i, j = i0[r] + q % w[r], j0[r] + q // w[r]; X, Y = x0 + i * h, y0 + j * h
            a = ((B[r, 0] - X) * (D[r, 1] - Y) - (B[r, 1] - Y) * (D[r, 0] - X)) / n2[r]; b = ((D[r, 0] - X) * (A[r, 1] - Y) - (D[r, 1] - Y) * (A[r, 0] - X)) / n2[r]; c = 1 - a - b
            f = (a >= 0) & (b >= 0) & (c >= 0); r, i, j = r[f], i[f], j[f]; C.append(i.astype(np.int64) * ny + j); Z.append(a[f] * A[r, 2] + b[f] * B[r, 2] + c[f] * D[r, 2]); U.append(n2[r] > 0); P.append(np.full(len(r), k, np.int32)); s = e
    if not C: return Table(np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0, np.int32), z0)
    C, Z, U, P = map(np.concatenate, (C, Z, U, P)); Z = np.where(U, Z, Z - .01)                 # joints under 1 cm count as closed
    o = np.lexsort((U, Z, C)); C, Z, U, P = C[o], Z[o], U[o], P[o]; d = np.cumsum(np.where(U, -1, 1)); first = np.r_[True, C[1:] != C[:-1]]; at = np.maximum.accumulate(np.where(first, np.arange(len(C)), 0)); base = (d - np.where(U, -1, 1))[at]; d = d - base
    start = ~U & (d == 1); end = U & (d == 0); n = min(start.sum(), end.sum())                       # closed solids: every start has its end
    s, e = np.nonzero(start)[0], np.nonzero(end)[0]
    if len(s) != len(e) or (C[s] != C[e]).any(): keep = np.isin(C[s], C[e]); s = s[keep][:n]; e = e[:len(s)]; g = C[s] == C[e]; s, e = s[g], e[g]
    return Table(C[s], Z[s], Z[e], P[e], z0)


def _skin(parts, idx, G, gap=1.0, rung=.4):
    """thin things (railings, panes, door leaves) slip between the grid lines: every grid point near them counts, over the height they have there. Their outlines at every
    `rung` of height and all triangle edges are walked in small steps"""
    x0, y0, nx, ny, h, z0 = G; C, Z, P = [], [], []
    for k, p in zip(idx, parts):
        V, F = mesh(p.solid); V = np.asarray(V, float); F = np.asarray(F); E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0); a, b = [V[E[:, 0]]], [V[E[:, 1]]]
        T = V[F]; lo, hi = np.ceil(T[:, :, 2].min(1) / rung), np.floor(T[:, :, 2].max(1) / rung); m = np.maximum(hi - lo + 1, 0).astype(int); r = np.repeat(np.arange(len(T)), m)
        if len(r):
            z = (lo[r] + np.arange(len(r)) - np.repeat(np.cumsum(m) - m, m)) * rung; q = T[r]; cut = []
            for i in range(3):
                u, v = q[:, i], q[:, (i + 1) % 3]; d = v[:, 2] - u[:, 2]; t = (z - u[:, 2]) / np.where(np.abs(d) < 1e-9, 1e-9, d); w = u + (v - u) * t[:, None]; w[(t < 0) | (t > 1) | (np.abs(d) < 1e-9)] = np.nan; cut.append(w)
            w = np.stack(cut); f = np.isfinite(w[:, :, 0]).sum(0) >= 2; w = w[:, f]; s = np.nansum(w, 0) / np.isfinite(w[:, :, 0]).sum(0)[:, None]      # the two ends of each cut
            far = np.take_along_axis(w, np.nanargmax(np.linalg.norm(w - s, axis=2), axis=0)[None, :, None], 0)[0]; a.append(far); b.append(2 * s - far)
        a, b = np.vstack(a), np.vstack(b); n = np.ceil(np.linalg.norm(b - a, axis=1) / (h / 2)).astype(int) + 1
        r = np.repeat(np.arange(len(n)), n); t = (np.arange(len(r)) - np.repeat(np.cumsum(n) - n, n)) / np.maximum(n[r] - 1, 1); q = a[r] + (b - a)[r] * t[:, None]
        i, j = np.rint((q[:, 0] - x0) / h).astype(int), np.rint((q[:, 1] - y0) / h).astype(int); f = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); C.append(i[f].astype(np.int64) * ny + j[f]); Z.append(q[f, 2]); P.append(np.full(f.sum(), k, np.int32))
    if not C: return Table(np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0, np.int32), z0)
    C, Z, P = map(np.concatenate, (C, Z, P)); o = np.lexsort((Z, C)); C, Z, P = C[o], Z[o], P[o]; s = np.r_[True, (C[1:] != C[:-1]) | (Z[1:] - Z[:-1] > gap)]; i = np.nonzero(s)[0]; e = np.r_[i[1:], len(C)] - 1
    return Table(C[i], Z[i], Z[e], P[i], z0)


def walk(world, cell=.1, box=None, skip=("plant", "water", "furniture"), open_=("door",), glass=("glass",), frames=("frame",)):
    """-> dict(rooms=[...], terraces=[...], glass=[...], drops=[...]): floors under a ceiling that nobody can reach, the same in the open air, floors reached only through glass,
    edges where one falls deeper than 60 cm. Every entry: (part, place, area in m2) or (part, place, length, depth)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    P = [p for p in world.parts if p.kind not in skip]; b = np.array([p.solid.bounding_box() for p in P]); lo, hi = b[:, :3].min(0), b[:, 3:].max(0)
    if box: lo[:2], hi[:2] = np.maximum(lo[:2], box[:2]), np.minimum(hi[:2], box[2:])
    G = (lo[0] + .0137, lo[1] + .0171, int((hi[0] - lo[0]) / cell), int((hi[1] - lo[1]) / cell), cell, lo[2] - 1); nx, ny = G[2:4]
    way = lambda p: p.kind in open_ or p.kind not in FLOORS + ("wall",) and re.search(r"\b(gate|door)", p.name) is not None          # garden gates and glass doors open too
    slim = lambda p: p.kind not in FLOORS and 2 * p.solid.volume() / max(p.solid.surface_area(), 1e-9) < .06
    idx = lambda f: ([p for p in P if f(p)], [k for k, p in enumerate(P) if f(p)])
    S = _cut(*idx(lambda p: p.kind not in glass + frames and not way(p)), G); thin = _skin(*idx(lambda p: p.kind not in glass + frames and not way(p) and slim(p)), G); D = _skin(*idx(way), G); W = _skin(*idx(lambda p: p.kind in glass and not way(p)), G); R = _skin(*idx(lambda p: p.kind in frames), G)
    c, z = S.col, S.hi; stand = ~S.blocks(c, z, .02, HEAD); near = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if i * i + j * j <= 4]
    I, J = c // ny, c % ny; c, z, I, J = c[stand], z[stand], I[stand], J[stand]; who = S.part[stand]; N = len(c)

    def shift(i, j):
        a, b = I + i, J + j; return a * ny + b, (a >= 0) & (a < nx) & (b >= 0) & (b < ny)

    def free(tables):
        f = np.ones(N, bool)
        for i, j in near:
            q, ok = shift(i, j)
            for t in tables: f &= ~(ok & t.blocks(q, z, KNEE, HEAD - .1))
        return f

    key = c * 1000.0 + (z - G[5]); solid = free([S, thin]); shut = solid & free([W]); links = []

    def groups(good):
        a, b = [], []
        for i, j in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)):
            q, ok = shift(i, j); k = np.searchsorted(key, q * 1000.0 + (z - STEP - G[5])); g = ok & good & (k < N); g[g] = (c[k[g]] == q[g]) & (np.abs(z[k[g]] - z[g]) <= STEP) & good[k[g]]; a.append(np.nonzero(g)[0]); b.append(k[g])
        a, b = np.concatenate(a), np.concatenate(b); return connected_components(coo_matrix((np.ones(len(a), bool), (a, b)), shape=(N, N)), directed=False)[1]

    site = np.array([p.group == "site" and p.kind in ("ground", "paving") for p in P]); area = cell * cell; name = [p.full for p in P]; kind = np.array([p.kind for p in P])

    def out(lab, good):
        n = np.bincount(lab[good & site[who]], minlength=lab.max() + 1); return lab == n.argmax()

    A = groups(solid); reach = out(A, solid) & solid; B = groups(shut); closed = out(B, shut) & shut; rooms, terraces, only = [], [], []
    roofed = S.above(c, z + .02)[1]; floor = np.isin(kind[who], FLOORS)
    for lab, todo, lists in ((A, solid & ~reach & floor, (rooms, terraces)), (B, shut & reach & ~closed & floor, (only, only))):
        n = np.bincount(lab[todo], minlength=lab.max() + 1)
        for g in np.argsort(-n)[:400]:
            if n[g] * area < .5: break
            m = np.nonzero(todo & (lab == g))[0]; s = set(zip(I[m], J[m])); wide = [t for t in m if all((I[t] + a, J[t] + b_) in s for a, b_ in ((-2, 0), (2, 0), (0, -2), (0, 2)))]
            if not wide: continue
            t = np.array(wide); cen = np.array([I[t].mean(), J[t].mean()]); t = t[np.hypot(I[t] - cen[0], J[t] - cen[1]).argmin()]; under = roofed[m].mean() > .5
            if not under and n[g] * area < 2: continue
            lists[0 if under else 1].append((name[np.bincount(who[m]).argmax()], tuple(np.round((G[0] + I[t] * cell, G[1] + J[t] * cell, z[t]), 2).tolist()), round(n[g] * area, 1)))
    gate = np.nonzero(reach & solid & ~shut)[0]; pane = {}                                       # where the pane stands: the blocked place nearest to a floor reached without it
    if only and len(gate) and closed.any():
        from scipy.spatial import cKDTree
        dg = cKDTree(np.c_[I[closed] * cell, J[closed] * cell, z[closed]]).query(np.c_[I[gate] * cell, J[gate] * cell, z[gate]])[0]; near_g = gate[dg < .35]
        for n_, (nm, at, ar) in enumerate(only):
            if len(near_g): k = near_g[np.hypot(np.hypot(G[0] + I[near_g] * cell - at[0], G[1] + J[near_g] * cell - at[1]), 3 * (z[near_g] - at[2])).argmin()]; only[n_] = (nm, at, ar, tuple(np.round((G[0] + I[k] * cell, G[1] + J[k] * cell, z[k]), 2).tolist()))
    # edges: standing here one step to the side is a fall, and nothing (rail, wall, glass, closed door) holds back
    e = np.zeros(N, bool); deep = np.zeros(N); T = [S, thin, D, W, R]; full = reach & free([D, W])
    for u in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        held = np.zeros(N, bool); fall = np.zeros(N)
        for k in range(1, 6):
            q, ok = shift(k * u[0], k * u[1])
            for t in T: held |= ok & t.blocks(q, z, .3, 1.2)
            if k <= 3: i, h = S.below(q, z + .3); d = np.where(ok & h & ~thin.blocks(q, z, -.3, .25), z - S.hi[i], 0); fall = np.maximum(fall, np.where(held, 0, d))
        g = full & ~held & (fall > FALL); e |= g; deep = np.maximum(deep, np.where(g, fall, 0))
    m = np.nonzero(e)[0]; drops = []
    if len(m):
        from scipy.spatial import cKDTree
        t = cKDTree(np.c_[I[m] * cell, J[m] * cell, z[m]]); pr = t.query_pairs(.32, output_type="ndarray"); lab = connected_components(coo_matrix((np.ones(len(pr), bool), (pr[:, 0], pr[:, 1])), shape=(len(m), len(m))), directed=False)[1]
        for g in range(lab.max() + 1):
            q = m[lab == g]; cells = set(zip(I[q], J[q])); long = max(np.ptp(I[q]), np.ptp(J[q])) * cell + cell
            if long < .25: continue
            k = q[len(q) // 2]; drops.append((name[np.bincount(who[q]).argmax()], tuple(np.round((G[0] + I[k] * cell, G[1] + J[k] * cell, z[k]), 2).tolist()), round(long, 1), round(float(np.median(deep[q])), 2)))
    drops.sort(key=lambda t: -t[2] * min(t[3], 3)); state = np.where(closed, 1, np.where(reach, 2, np.where(solid, 3, 4))); state[e] = 5
    return dict(map=(G, c, z, state, (S, thin, W, D)), rooms=rooms, terraces=terraces, glass=only, drops=drops, reached=round(reach.sum() * area), all=round(solid.sum() * area))


def plan(r, level, out, scale=5, up=1.1, band=(-.6, 1.2)):
    """the map of one level (see top); a stair shows the part that lies between level + band"""
    from PIL import Image
    G, c, z, state, (S, thin, W, D) = r["map"]; nx, ny = G[2:4]; A = np.full(nx * ny, 0, np.uint8); q = np.arange(nx * ny); lv = np.full(len(q), float(level)); g = (z > level + band[0]) & (z < level + band[1]); o = np.argsort(z[g], kind="stable"); A[c[g][o]] = state[g][o]
    for t, n in ((D, 6), (W, 7), (S, 8), (thin, 8)): A[t.blocks(q, lv, up - .05, up + .05)] = n
    pal = np.array([(255, 255, 255), (150, 205, 150), (240, 215, 110), (225, 90, 80), (205, 215, 205), (255, 0, 160), (150, 95, 40), (70, 130, 230), (25, 25, 25)], np.uint8)
    Image.fromarray(np.repeat(np.repeat(pal[A.reshape(nx, ny).T[::-1]], scale, 0), scale, 1)).save(out)


def say(world, most=14, **o):
    r = walk(world, **o); print(f"== walk: {r['reached']} of {r['all']} m2 can be reached from the street")
    for k, t in (("rooms", "! nobody can get to: %s at %s, %s m2"), ("terraces", "+ in the open air, no way there (roofs, ledges, terraces): %s at %s, %s m2"), ("glass", "+ reached only through glass, is there a door: %s at %s, %s m2"), ("drops", "! open edge: %s at %s, %s m long, %s m deep")):
        L, more = [], {}
        for x in r[k]:                                                                                  # the same place on many storeys once
            q = (round(x[1][0]), round(x[1][1]), round(x[2])); more[q] = more.get(q, 0) + 1
            if more[q] == 1: L.append(x)
        for x in L[:most]: print("   " + t % (x if k == "drops" else x[:3]) + (f" (pane at {x[3]})" if k == "glass" and len(x) > 3 else "") + (f"  [{n} times, one over the other]" if (n := more[(round(x[1][0]), round(x[1][1]), round(x[2]))]) > 1 else ""))
        if len(L) > most: print(f"     .. and {len(L) - most} more")
    return r
