"""DWG -> a flat list of drawn entities with exact geometry, in model space units of the file.

Every entity keeps its handle, layer, colour, line type and the blocks it sits in, so that later code can select it.
Nothing disappears silently: whatever cannot be read is counted in Drawing.skipped.
"""
from __future__ import annotations
import collections, os, pickle, re, subprocess, sys
from dataclasses import dataclass, field
import numpy as np

LIBREDWG = os.path.expanduser("~/.cache/wenart/libredwg/bin/dwg2dxf")
DRAWINGS = os.environ.get("CLAY_DRAWINGS") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "drawings")          # one folder per project


@dataclass
class Ent:
    i: int                      # index in Drawing.ents (the selection id used in model programs)
    kind: str                   # line, poly, arc, circle, ellipse, spline, text, hatch, dim, solid, point, image
    layer: str
    color: int                  # resolved ACI colour
    ltype: str
    handle: str                 # handle of the entity (inside a block: of the block's entity)
    path: tuple                 # names of the blocks it sits in, outermost first
    top: str                    # handle of the outermost entity in model space
    pts: np.ndarray             # n x 2 polyline (flattened curves); text: insertion point
    closed: bool = False
    text: str = ""
    height: float = 0.0
    rot: float = 0.0
    data: dict = field(default_factory=dict)

    @property
    def bbox(self):
        lo, hi = self.pts.min(0), self.pts.max(0)
        return lo[0], lo[1], hi[0], hi[1]


class Drawing:
    def __init__(self, ents, skipped, layers, header):
        self.ents, self.skipped, self.layers, self.header = ents, skipped, layers, header
        self._index()

    def _index(self):
        self.lo = np.array([e.pts.min(0) for e in self.ents])
        self.hi = np.array([e.pts.max(0) for e in self.ents])

    def inside(self, box, mode="touch"):
        """entities in a box (x0,y0,x1,y1): touch = overlaps it, in = wholly inside, mid = its centre is inside"""
        x0, y0, x1, y1 = box
        lo, hi = self.lo, self.hi
        if mode == "touch":
            m = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
        elif mode == "in":
            m = (lo[:, 0] >= x0) & (hi[:, 0] <= x1) & (lo[:, 1] >= y0) & (hi[:, 1] <= y1)
        else:
            c = (lo + hi) / 2
            m = (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
        return [self.ents[k] for k in np.nonzero(m)[0]]

    def h(self, handle):
        """the drawn entity with this DWG handle: the way a model program names a line. For a block reference: its
        first outline; "2F890:3" = its entity number 3"""
        if not hasattr(self, "_h"):
            self._h = collections.defaultdict(list)
            for e in self.ents:
                self._h[(e.top or e.handle).upper()].append(e)
        k, _, n = handle.upper().partition(":")
        es = self._h.get(k)
        if not es:
            raise KeyError(f"no drawn entity with handle {handle}")
        return es[int(n)] if n else next((e for e in es if e.kind in ("poly", "line")), es[0])

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_h"}

    def texts(self, box=None, pattern=None):
        es = self.inside(box, "mid") if box else self.ents
        return [e for e in es if e.kind in ("text", "dim") and e.text and (not pattern or re.search(pattern, e.text, re.I))]


def decode(s):
    s = re.sub(r"\\[Uu]\+([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), s or "")
    s = re.sub(r"\\M\+\d([0-9A-Fa-f]{4})", "?", s)
    return (s.replace("%%c", "Ø").replace("%%C", "Ø").replace("%%d", "°").replace("%%D", "°")
            .replace("%%p", "±").replace("%%P", "±").replace("%%u", "").replace("%%U", "").strip())


def to_dxf(dwg, out):
    if dwg.lower().endswith(".dxf"):
        return dwg
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(dwg):
        r = subprocess.run([LIBREDWG, "-y", "-o", out, dwg], capture_output=True, text=True, errors="replace")
        if not os.path.exists(out):
            raise RuntimeError("dwg2dxf failed: " + r.stderr[-800:])
    return out


def _flat(e, sag):
    """points of a curve entity, flattened to a chord error of `sag` drawing units"""
    t = e.dxftype()
    if t == "LINE":
        return [(e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)], False
    if t in ("LWPOLYLINE", "POLYLINE"):
        from ezdxf import path
        if t == "POLYLINE" and not (e.is_2d_polyline or e.is_3d_polyline):
            raise ValueError("mesh polyline")
        p = path.make_path(e)
        return [(v.x, v.y) for v in p.flattening(sag, segments=4)], bool(e.is_closed)
    if t in ("ARC", "CIRCLE"):
        n = 8 if sag <= 0 else int(np.clip(np.pi / np.arccos(max(-1, 1 - min(sag / max(e.dxf.radius, 1e-9), 1))), 12, 180))
        a0, a1 = (0, 360) if t == "CIRCLE" else (e.dxf.start_angle, e.dxf.end_angle)
        if a1 <= a0:
            a1 += 360
        k = max(3, int(np.ceil(n * (a1 - a0) / 360)) + 1)
        w = np.radians(np.linspace(a0, a1, k))
        c = e.ocs().to_wcs(e.dxf.center)
        flip = -1 if e.dxf.extrusion.z < 0 else 1
        return [(c.x + flip * e.dxf.radius * np.cos(q), c.y + e.dxf.radius * np.sin(q)) for q in w], t == "CIRCLE"
    if t in ("ELLIPSE", "SPLINE"):
        return [(v.x, v.y) for v in e.flattening(sag, segments=6)], False
    raise ValueError(t)


_DOC = {}


def document(dwg, cache_dir):
    """the file as ezdxf reads it (kept, a big file takes a minute)"""
    import ezdxf
    from ezdxf import recover
    dxf = to_dxf(dwg, os.path.join(cache_dir, os.path.splitext(os.path.basename(dwg))[0] + ".dxf"))
    if dxf not in _DOC:
        try:
            _DOC[dxf] = ezdxf.readfile(dxf)
        except Exception:
            _DOC[dxf] = recover.readfile(dxf)[0]
    return _DOC[dxf]


def blocks(dwg, cache_dir, least=40):
    """big block definitions -> [(name, entities, how often model space shows it)]. A set may keep whole sheets in blocks that are drawn nowhere:
    the sheet in model space is then an exploded copy that lost its level numbers and room names. Read one with load(.., block=name)"""
    doc = document(dwg, cache_dir); seen = collections.Counter(); todo = [(e.dxf.name, 1) for e in doc.modelspace() if e.dxftype() == "INSERT"]
    inner = {b.name: collections.Counter(e.dxf.name for e in b if e.dxftype() == "INSERT") for b in doc.blocks}
    while todo:
        n, k = todo.pop(); seen[n] += k; todo += [(m, 1) for m in inner.get(n, {})] if seen[n] == k else []
    return sorted(((b.name, len(b), seen[b.name]) for b in doc.blocks if len(b) >= least and not b.name.startswith("*")), key=lambda t: -t[1])


def load(dwg, cache_dir, sag=None, max_depth=12, block=None):
    """read a DWG/DXF to a Drawing; the result is cached as a pickle beside the DXF. block: read this block definition instead of the model space
    ("*_survey" takes the one whose name ends so: names with plot numbers stay out of the code)"""
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(dwg))[0]
    pk = os.path.join(cache_dir, base + (".block " + re.sub(r"[^\w. -]", "_", block) if block else "") + ".pkl")
    if os.path.exists(pk) and os.path.getmtime(pk) > max(os.path.getmtime(dwg), os.path.getmtime(__file__)):
        with open(pk, "rb") as f:
            return pickle.load(f)
    doc = document(dwg, cache_dir)
    if block and "*" in block: import fnmatch; block = next(b.name for b in doc.blocks if fnmatch.fnmatch(b.name, block))
    msp = doc.blocks.get(block) if block else doc.modelspace()
    if sag is None:                         # chord error: relative to the median text height, the only size all files share
        hs = [e.dxf.height for e in msp if e.dxftype() == "TEXT" and e.dxf.height > 0]
        sag = (float(np.median(hs)) if hs else 1.0) * 0.02
    layers = {l.dxf.name: dict(color=l.color, on=l.is_on(), frozen=l.is_frozen(), ltype=l.dxf.linetype) for l in doc.layers}
    low = {k.lower(): k for k in layers}
    ents, skipped = [], collections.Counter()

    def add(kind, e, ctx, pts, closed=False, **kw):
        a = np.asarray(pts, float).reshape(-1, 2)
        if len(a) == 0 or not np.isfinite(a).all() or np.abs(a).max() > 1e12:
            skipped["bad geometry " + e.dxftype()] += 1
            return
        lay = e.dxf.get("layer", "0")
        lay = low.get(lay.lower(), lay)
        if lay == "0" and ctx["path"]:
            lay = ctx["layer"]
        col = e.dxf.get("color", 256)
        if col == 0:
            col = ctx["color"]
        elif col == 256:
            col = layers.get(lay, {}).get("color", 7)
        lt = e.dxf.get("linetype", "BYLAYER")
        if lt.upper() == "BYBLOCK":
            lt = ctx["ltype"]
        elif lt.upper() == "BYLAYER":
            lt = layers.get(lay, {}).get("ltype", "Continuous")
        ents.append(Ent(len(ents), kind, lay, int(abs(col)), lt, e.dxf.get("handle") or ctx.get("h", ""), ctx["path"],
                        ctx["top"] or (e.dxf.get("handle") or ""), a, closed, **kw))

    def walk(e, ctx, depth):
        t = e.dxftype()
        try:
            if t == "INSERT":
                if depth > max_depth:
                    skipped["too deep"] += 1
                    return
                lay = low.get(e.dxf.layer.lower(), e.dxf.layer)
                if lay == "0" and ctx["path"]:
                    lay = ctx["layer"]
                col = e.dxf.get("color", 256)
                col = ctx["color"] if col == 0 else layers.get(lay, {}).get("color", 7) if col == 256 else col
                lt = e.dxf.get("linetype", "BYLAYER")
                lt = ctx["ltype"] if lt.upper() == "BYBLOCK" else layers.get(lay, {}).get("ltype", "Continuous") if lt.upper() == "BYLAYER" else lt
                h = e.dxf.get("handle") or ctx.get("h", "")
                c2 = dict(path=ctx["path"] + (e.dxf.name,), layer=lay, color=col, ltype=lt, top=ctx["top"] or h, h=h)
                for a in e.attribs:
                    if not a.is_invisible and a.dxf.text:
                        p = a.dxf.insert
                        add("text", a, c2, [(p.x, p.y)], text=decode(a.dxf.text), height=a.dxf.height, rot=a.dxf.rotation)
                inserts = e.multi_insert() if e.mcount > 1 else [e]
                for ins in inserts:
                    for v in ins.virtual_entities(skipped_entity_callback=lambda s, why: skipped.update([f"{s.dxftype()}: {why}"])):
                        walk(v, c2, depth + 1)
            elif t in ("TEXT", "ATTDEF"):                    # a loose ATTDEF is left when a block is exploded: AutoCAD shows its tag (level marks!)
                if t == "ATTDEF" and ctx["path"]:            # inside a block it is only a template; the values come with the INSERT
                    return
                p = e.dxf.insert
                if (e.dxf.halign or e.dxf.valign) and e.dxf.hasattr("align_point"):
                    p = e.dxf.align_point
                p = e.ocs().to_wcs(p)
                add("text", e, ctx, [(p.x, p.y)], text=decode(e.dxf.tag if t == "ATTDEF" else e.dxf.text), height=e.dxf.height, rot=e.dxf.rotation,
                    data=dict(h=int(e.dxf.halign), v=int(e.dxf.valign)))
            elif t == "MTEXT":
                p = e.dxf.insert
                add("text", e, ctx, [(p.x, p.y)], text=decode(e.plain_text()), height=e.dxf.char_height,
                    rot=e.get_rotation(), data=dict(mtext=True, ap=int(e.dxf.attachment_point)))
            elif t in ("DIMENSION", "ARC_DIMENSION"):
                m = None
                try:
                    m = float(e.get_measurement())
                except Exception:
                    pass
                d = {k: tuple(e.dxf.get(k))[:2] for k in ("defpoint", "defpoint2", "defpoint3", "text_midpoint") if e.dxf.hasattr(k)}
                txt = decode(e.dxf.get("text", ""))
                q = [d[k] for k in ("defpoint2", "defpoint3") if k in d] or [d.get("defpoint", (0, 0))]
                add("dim", e, ctx, q, text=txt, data=dict(measure=m, **d))
                c2 = dict(ctx, path=ctx["path"] + ("*DIM",), top=ctx["top"] or e.dxf.get("handle", ""), h=e.dxf.get("handle", ""))
                for v in e.virtual_entities():
                    walk(v, c2, depth + 1)
            elif t in ("HATCH", "MPOLYGON"):
                from ezdxf import path as P
                loops = []
                for p in P.from_hatch(e):
                    q = np.array([(v.x, v.y) for v in p.flattening(sag, segments=4)])
                    if len(q) > 2:
                        loops.append(q)
                if loops:
                    add("hatch", e, ctx, np.vstack(loops), True, data=dict(loops=loops, pattern=e.dxf.get("pattern_name", ""), solid=bool(e.dxf.get("solid_fill", 0))))
                else:
                    skipped["empty hatch"] += 1
            elif t in ("SOLID", "TRACE", "3DFACE"):
                v = [e.dxf.get(k) for k in ("vtx0", "vtx1", "vtx3", "vtx2") if e.dxf.hasattr(k)]
                add("solid", e, ctx, [(p.x, p.y) for p in v], True)
            elif t == "POINT":
                add("point", e, ctx, [(e.dxf.location.x, e.dxf.location.y)])
            elif t in ("IMAGE", "OLE2FRAME", "WIPEOUT"):
                if t == "WIPEOUT" or t == "IMAGE":
                    add("image", e, ctx, [(p.x, p.y) for p in e.boundary_path_wcs()], True)
                else:
                    skipped[t] += 1
            elif t in ("LEADER", "MULTILEADER", "MLINE", "ACAD_TABLE"):
                n = 0
                if t == "LEADER":
                    add("line", e, ctx, [(p[0], p[1]) for p in e.vertices], data=dict(leader=True)); n = 1
                else:
                    for v in e.virtual_entities():
                        walk(v, dict(ctx, path=ctx["path"] + ("*" + t,)), depth + 1); n += 1
                if not n:
                    skipped[t] += 1
            else:
                pts, closed = _flat(e, sag)
                kind = {"LINE": "line", "LWPOLYLINE": "poly", "POLYLINE": "poly"}.get(t, t.lower())
                data = {}
                if t in ("ARC", "CIRCLE"):
                    c = e.ocs().to_wcs(e.dxf.center)
                    data = dict(c=(c.x, c.y), r=e.dxf.radius)
                if kind in ("line", "poly") and t != "LINE" and closed and len(pts) and np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 1e-9:
                    pts = pts + [pts[0]]
                add(kind, e, ctx, pts, closed, data=data)
        except Exception as x:
            skipped[f"{t}: {type(x).__name__} {str(x)[:60]}"] += 1

    root = dict(path=(), layer="0", color=7, ltype="Continuous", top="", h="")
    for e in msp:
        walk(e, root, 0)
    d = Drawing(ents, skipped, layers, dict(insunits=doc.header.get("$INSUNITS"), sag=sag, layouts=[l.name for l in doc.layouts]))
    with open(pk, "wb") as f:
        pickle.dump(d, f, protocol=5)
    return d


if __name__ == "__main__":
    from clay.dwg import load           # so that the cache is pickled under the module's own name
    d = load(sys.argv[1], sys.argv[2])
    print(len(d.ents), "entities; header", d.header)
    print("skipped:", dict(d.skipped))
    for k, n in collections.Counter(e.layer for e in d.ents).most_common():
        print(f"{n:7d}  {k}  on={d.layers.get(k, {}).get('on')} frozen={d.layers.get(k, {}).get('frozen')}")
