"""Pictures of the drawing: any region, any selection, one small picture per layer, entity numbers on request."""
from __future__ import annotations
import collections, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ACI = {1: (230, 0, 0), 2: (200, 160, 0), 3: (0, 150, 0), 4: (0, 160, 180), 5: (0, 0, 230), 6: (200, 0, 200), 7: (0, 0, 0),
       8: (110, 110, 110), 9: (160, 160, 160)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def aci(c):
    if c in ACI:
        return ACI[c]
    if c >= 250:
        return (min(200, 40 + (c - 250) * 30),) * 3
    if c < 10:
        return (0, 0, 0)
    try:
        from ezdxf.colors import aci2rgb
        r, g, b = aci2rgb(c)
        k = 0.75 if (r + g + b) > 480 else 1.0
        return int(r * k), int(g * k), int(b * k)
    except Exception:
        return (0, 0, 0)


def font(s):
    try:
        return ImageFont.truetype(FONT, max(6, int(s)))
    except Exception:
        return ImageFont.load_default()


class Canvas:
    """a picture of a box of the drawing; y up; draws with 1/16 pixel precision"""
    def __init__(self, box, px=1600, bg=255, margin=0.0):
        x0, y0, x1, y1 = box
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        self.box = (x0 - mx, y0 - my, x1 + mx, y1 + my)
        x0, y0, x1, y1 = self.box
        self.s = px / max(x1 - x0, y1 - y0)
        self.w, self.h = max(2, int(round((x1 - x0) * self.s))), max(2, int(round((y1 - y0) * self.s)))
        self.im = np.full((self.h, self.w, 3), bg, np.uint8)
        self.todo = []

    def P(self, pts):
        a = np.asarray(pts, float).reshape(-1, 2)
        return np.c_[(a[:, 0] - self.box[0]) * self.s, (self.box[3] - a[:, 1]) * self.s]

    def line(self, pts, col=(0, 0, 0), w=1, closed=False):
        q = np.clip(np.round(self.P(pts) * 16), -2**29, 2**29).astype(np.int32)
        cv2.polylines(self.im, [q.reshape(-1, 1, 2)], closed, tuple(int(c) for c in col), max(1, int(w)), cv2.LINE_AA, 4)

    def fill(self, loops, col, alpha=1.0):
        qs = [np.clip(np.round(self.P(l) * 16), -2**29, 2**29).astype(np.int32).reshape(-1, 1, 2) for l in loops if len(l) > 2]
        if not qs:
            return
        if alpha >= 1:
            cv2.fillPoly(self.im, qs, tuple(int(c) for c in col), cv2.LINE_AA, 4)
        else:
            o = self.im.copy()
            cv2.fillPoly(o, qs, tuple(int(c) for c in col), cv2.LINE_AA, 4)
            self.im[:] = cv2.addWeighted(o, alpha, self.im, 1 - alpha, 0)

    def dot(self, p, col=(255, 0, 0), r=3):
        x, y = self.P([p])[0]
        cv2.circle(self.im, (int(x * 16), int(y * 16)), int(r * 16), col, -1, cv2.LINE_AA, 4)

    def text(self, p, s, col=(0, 0, 0), size=12, rot=0, anchor="ls", world=False):
        self.todo.append((p, str(s), col, size * self.s if world else size, rot, anchor))

    def poly(self, g, col=(200, 200, 200), edge=None, w=1, alpha=1.0):
        """a shapely geometry"""
        if g is None or g.is_empty:
            return
        for q in getattr(g, "geoms", [g]):
            if q.geom_type == "Polygon":
                loops = [np.array(q.exterior.coords)] + [np.array(r.coords) for r in q.interiors]
                if col is not None:
                    self.fill(loops, col, alpha)
                if edge is not None:
                    for l in loops:
                        self.line(l, edge, w)
            elif q.geom_type in ("LineString", "LinearRing"):
                self.line(np.array(q.coords), edge or col, w)
            elif hasattr(q, "geoms"):
                self.poly(q, col, edge, w, alpha)

    def grid(self, step=None, col=(205, 215, 235)):
        x0, y0, x1, y1 = self.box
        if step is None:
            r = max(x1 - x0, y1 - y0) / 12
            b = 10 ** math.floor(math.log10(r)); step = min((b, 2 * b, 5 * b, 10 * b), key=lambda q: abs(q - r))
        for k in range(math.ceil(x0 / step), math.floor(x1 / step) + 1):
            self.line([(k * step, y0), (k * step, y1)], col); self.text((k * step, y0), f"{k*step:g}", (60, 80, 160), 11)
        for k in range(math.ceil(y0 / step), math.floor(y1 / step) + 1):
            self.line([(x0, k * step), (x1, k * step)], col); self.text((x0, k * step), f"{k*step:g}", (60, 80, 160), 11)

    def image(self):
        im = Image.fromarray(self.im)
        dr = ImageDraw.Draw(im)
        for p, s, col, size, rot, anchor in self.todo:
            x, y = self.P([p])[0]
            if not (-200 < x < self.w + 200 and -200 < y < self.h + 200) or size < 3.5:
                continue
            f = font(min(size, 200))
            if abs((rot + 45) % 180 - 45) < 3 and abs(rot % 360) < 90 or len(s) == 0:
                dr.multiline_text((x, y), s, fill=tuple(col), font=f, anchor=anchor if "\n" not in s else "la")
            else:
                b = dr.multiline_textbbox((0, 0), s, font=f)
                t = Image.new("RGBA", (int(b[2]) + 4, int(b[3]) + 4), (0, 0, 0, 0))
                ImageDraw.Draw(t).multiline_text((1, 1), s, fill=tuple(col) + (255,), font=f)
                r = t.rotate(rot, expand=True)
                # keep the lower left corner of the text at the insertion point
                a = math.radians(rot); W, H = t.size
                cs = [(cx * math.cos(a) - cy * math.sin(a), cx * math.sin(a) + cy * math.cos(a)) for cx, cy in ((0, 0), (W, 0), (0, H), (W, H))]
                ox, oy = -min(c[0] for c in cs), max(c[1] for c in cs)
                im.paste(r, (int(x - ox), int(y - oy)), r)
        return im

    def save(self, path):
        self.image().save(path)
        return path


def draw(c, ents, by="aci", texts=True, w=1, col=None, ids=False, hatch=True, idsize=11):
    pal = {}
    P = [(214, 39, 40), (31, 119, 180), (44, 160, 44), (255, 127, 14), (148, 103, 189), (140, 86, 75), (227, 119, 194), (23, 150, 170), (150, 150, 20), (90, 90, 90)]
    for e in ents:
        k = col or (aci(e.color) if by == "aci" else pal.setdefault(e.layer, P[len(pal) % len(P)]))
        if e.kind == "text":
            if texts and e.text:
                m = e.data.get("mtext")
                if m:
                    ap = e.data.get("ap", 7)
                    c.text(e.pts[0], e.text, k, e.height, e.rot, "lmr"[(ap - 1) % 3] + "ams"[(ap - 1) // 3] if "\n" not in e.text else "la", True)
                else:
                    c.text(e.pts[0], e.text, k, e.height, e.rot, {0: "l", 1: "m", 2: "r"}.get(e.data.get("h", 0), "l") + "s", True)
        elif e.kind == "hatch":
            if hatch:
                if e.data.get("solid"):
                    c.fill(e.data["loops"], k, 0.35)
                else:
                    c.fill(e.data["loops"], k, 0.12)
        elif e.kind == "solid":
            c.fill([e.pts], k)
        elif e.kind == "image":
            c.line(e.pts, (255, 180, 180), 1, True)
        elif e.kind == "point":
            c.dot(e.pts[0], k, 1.5)
        elif e.kind != "dim":
            c.line(e.pts, k, w)
        if ids and e.kind not in ("dim",):
            p = e.pts[len(e.pts) // 2] if len(e.pts) > 2 else e.pts.mean(0)
            c.text(p, e.i, (220, 0, 120), idsize)
    return pal


def view(d, box, out, px=1600, layers=None, skip=None, sel=None, by="aci", ids=False, grid=True, texts=True, w=1, hatch=True, margin=0.01):
    c = Canvas(box, px, margin=margin)
    if grid:
        c.grid(None if grid is True else grid)
    es = sel if sel is not None else d.inside(c.box)
    if layers is not None:
        es = [e for e in es if e.layer in layers]
    if skip:
        es = [e for e in es if e.layer not in skip]
    pal = draw(c, es, by, texts, w, ids=ids, hatch=hatch)
    if by != "aci":
        for k, (n, q) in enumerate(pal.items()):
            c.text((c.box[0] + 8 / c.s, c.box[3] - (18 + 16 * k) / c.s), n, q, 14)
    return c.save(out)


def contact(d, box, out, cols=4, px=520, key=lambda e: e.layer, min_n=1):
    """one small picture for every layer (or any other key) in a region: judge a layer by how it looks"""
    es = d.inside(box)
    g = collections.defaultdict(list)
    for e in es:
        g[key(e)].append(e)
    keys = [k for k in sorted(g, key=lambda k: -len(g[k])) if len(g[k]) >= min_n]
    ims = []
    for k in keys:
        c = Canvas(box, px)
        c.line([(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])], (190, 190, 190), 1, True)
        draw(c, g[k])
        im = c.image()
        t = Image.new("RGB", (im.width, im.height + 22), "white"); t.paste(im, (0, 22))
        kinds = collections.Counter(e.kind for e in g[k]).most_common(3)
        ImageDraw.Draw(t).text((3, 3), f"{k or '(blank)'}  n={len(g[k])} " + " ".join(f"{a}{b}" for a, b in kinds), fill=(180, 0, 0), font=font(13))
        ims.append(t)
    W, H = max(i.width for i in ims), max(i.height for i in ims)
    rows = (len(ims) + cols - 1) // cols
    S = Image.new("RGB", (cols * (W + 6), rows * (H + 6)), (120, 120, 120))
    for n, i in enumerate(ims):
        S.paste(i, ((n % cols) * (W + 6), (n // cols) * (H + 6)))
    S.save(out)
    return keys


def islands(d, share=0.5):
    """a file may hold drawings kilometres apart (areas in cm beside sheets in metres of paper, strays): cut at every empty strip wider than `share`
    of the whole extent -> [Drawing], most entities first. Each has a size of its own, so a gap for `clusters` can be found"""
    from .dwg import Drawing
    out = []; todo = [np.arange(len(d.ents))]
    while todo:
        k = todo.pop(); best = None
        for ax in (0, 1):
            o = k[np.argsort(d.lo[k, ax])]; top = np.maximum.accumulate(d.hi[o, ax])[:-1]; g = d.lo[o, ax][1:] - top; whole = d.hi[k, ax].max() - d.lo[k, ax].min()
            if len(g) and g.max() > share * whole and (best is None or g.max() / whole > best[0]): i = int(g.argmax()) + 1; best = (g.max() / whole, o[:i], o[i:])
        if best: todo += [np.sort(best[1]), np.sort(best[2])]
        else: out.append(Drawing([d.ents[i] for i in k], {}, d.layers, d.header))
    return sorted(out, key=lambda q: -len(q.ents))


def clusters(d, gap, min_n=30):
    """groups of entities separated by empty space: usually one per sheet"""
    lo, hi = d.lo, d.hi
    org = lo.min(0)
    a, b = np.floor((lo - org) / gap).astype(int), np.floor((hi - org) / gap).astype(int)
    n = b.max(0) + 2
    big = ((b - a) > n * 0.3).any(1)
    m = np.zeros((n[1], n[0]), np.uint8)
    for (x0, y0), (x1, y1), g in zip(a, b, big):
        if not g:
            m[y0:y1 + 1, x0:x1 + 1] = 1
    k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ids = lab[np.clip((a[:, 1] + b[:, 1]) // 2, 0, n[1] - 1), np.clip((a[:, 0] + b[:, 0]) // 2, 0, n[0] - 1)]
    out = []
    for q in range(1, k):
        s = np.nonzero((ids == q) & ~big)[0]
        if len(s) >= min_n:
            out.append((tuple(lo[s].min(0)) + tuple(hi[s].max(0)), len(s)))
    return sorted(out, key=lambda r: (r[0][0], r[0][1]))


def sheets(d, jobs, out, px=2300, at_once=4):
    """clean pictures of the final sheets, straight from the drawing: jobs = {name: box in drawing units}"""
    import os
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(at_once) as ex:
        list(ex.map(_sheet, [(d.inside(b), b, f"{out}/{n}.png", px) for n, b in jobs.items()]))
    print("  sheets:", ", ".join(jobs))


def _sheet(job):
    es, box, path, px = job
    c = Canvas(box, px); draw(c, es, w=2)
    return c.save(path)
