"""The furniture as the architect drew it: lines of the furniture layers grouped into pieces. The project says what a piece is, the drawing says where it is and how big."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

FACE = {"-y": 0.0, "+x": 90.0, "+y": 180.0, "-x": 270.0}       # models look to -y; turn in degrees so that the front looks this way


@dataclass
class Item:
    kind: str               # sofa3, sofa2, armchair, bed2, basin ..
    room: str
    x: float                # middle of the drawn piece, frame of the building
    y: float
    w: float                # along its front
    d: float                # front to back
    face: float             # degrees, see FACE
    z: float = 0.0          # floor
    opt: dict = field(default_factory=dict)


def pieces(ents, pts, near=.025):
    """groups of drawn lines that touch -> [(box, [entities])], biggest first"""
    P = [pts(e) for e in ents]; B = np.array([np.r_[p.min(0) - near / 2, p.max(0) + near / 2] for p in P]); n = len(P); up = list(range(n))
    def root(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    from shapely.geometry import LineString, Point
    G = [LineString(p) if len(p) > 1 else Point(p[0]) for p in P]
    for i in range(n):
        for j in np.nonzero((B[i + 1:, 0] < B[i, 2]) & (B[i + 1:, 2] > B[i, 0]) & (B[i + 1:, 1] < B[i, 3]) & (B[i + 1:, 3] > B[i, 1]))[0] + i + 1:
            a, b = root(i), root(j)
            if a != b and G[i].distance(G[j]) < near: up[b] = a
    out = {}
    for i in range(n): out.setdefault(root(i), []).append(i)
    r = []
    for ids in out.values(): Q = np.vstack([P[i] for i in ids]); r.append((tuple(float(v) for v in np.r_[Q.min(0), Q.max(0)]), [ents[i] for i in ids]))
    return sorted(r, key=lambda q: -(q[0][2] - q[0][0]) * (q[0][3] - q[0][1]))


class Plan:
    """one floor: names given to drawn pieces. item("sofa3", "36F1", "+x") = the piece that holds this line is a sofa with its front to +x"""
    def __init__(self, sheet, layers, z, rooms, storey, box=None, skip=()):
        self.p = pieces([e for e in sheet.ents(layer=layers, box=box) if e.kind not in ("text", "hatch", "point") and e.handle not in skip], sheet.pts); self.z, self.items = z, []; self.rooms = [r for r in rooms if r.storey == storey]; self.sheet = sheet

    def show(self):
        for b, es in self.p: print(f"  {es[0].handle:7s} x {b[0]:6.2f} {b[2]:6.2f}  y {b[1]:6.2f} {b[3]:6.2f}  {b[2] - b[0]:.2f} x {b[3] - b[1]:.2f}  {len(es)} lines  {self.room((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)}")

    def room(self, x, y):
        from shapely.geometry import Point
        return min(self.rooms, key=lambda r: r.area.distance(Point(x, y))).key

    def box(self, handles):
        """what one or more drawn pieces cover"""
        B = [b for b, es in self.p if any(e.handle in handles for e in es)]
        if not B: raise KeyError(f"no drawn piece with {handles}")
        return min(b[0] for b in B), min(b[1] for b in B), max(b[2] for b in B), max(b[3] for b in B)

    def item(self, kind, at, face, room=None, **opt):
        """at: handle(s) of a drawn piece, or a box (x0, y0, x1, y1) taken from drawn lines"""
        b = at if isinstance(at, tuple) and not isinstance(at[0], str) else self.box((at,) if isinstance(at, str) else at); f = FACE[face] if isinstance(face, str) else face; w, d = b[2] - b[0], b[3] - b[1]; x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if round(f) % 180 == 90: w, d = d, w
        self.items.append(Item(kind, room or self.room(x, y), x, y, w, d, f, self.z, opt)); return self.items[-1]
