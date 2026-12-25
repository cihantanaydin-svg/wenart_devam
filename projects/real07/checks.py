"""real07: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, re, sys
import numpy as np
from shapely.geometry import LineString, Point, box as bx
from projects.real07 import model as M, villa as V
from clay import check as C, solid as S

L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
straight = lambda p: len(p) == 2 and np.abs(p[1] - p[0]).min() < 1e-3
SYMB = "drafting symbol (dimension, level mark, axis, cut line, text line)"
COMMON = [
    (dict(layer="OLÇÜ|ÖLÇÜ İZİ|AKS|TEXT|DEFPOINTS"), SYMB), (dict(layer="0", color=7), "dots of the dimension lines"),
    (dict(layer="TEFRIŞ|S-TEF"), "furniture, kitchen and bathroom fittings"), (dict(layer="AĞAÇ", color=9), "plant symbols"), (dict(layer="KOLTAR"), "hatch of the columns"),
]
PLAN = COMMON + [
    (dict(layer="SıVA"), "plaster, 4 cm: facades, roof plan and all written sizes follow the bare wall, so does the model"),
    (dict(layer="TARAMA"), "floor tile hatch"), (dict(layer="KİREMİT|ÇATI TARAMA"), "roof tile pattern"),
    (dict(layer="DOĞRAMA", kind="arc"), "door swing or sign of a round head"),
    (dict(layer="DOĞRAMA", test=lambda p: straight(p) and .69 < L(p) < .82), "sign: door leaf at 90 degrees; the leaf is built where it is drawn at 45 degrees"),
    (dict(layer="DOĞRAMA", test=lambda p: L(p) < .55), "leader of the written window size, middle tick"),
    (dict(layer="DOĞRAMA", box=(10.6, .1, 11.3, .8)), "leaf of the entrance door drawn open; outer doors are modelled closed"), (dict(layer="DOĞRAMA", box=(4.7, 5.9, 5.45, 6.6)), "leaf of the laundry door drawn open; outer doors are modelled closed"),
    (dict(layer="DOĞRAMA", box=(11.5, .5, 11.8, 1.7)), "plaster edge of the tall window, which goes down to the floor"),
    (dict(layer="MB", color=2, box=(6.8, 3.7, 9.8, 5.2)), "walking line of the stair"), (dict(layer="MB", test=lambda p: L(p) < 1.3 and not straight(p), box=(7.9, 4.3, 8.8, 5.5)), "break line of the stair"),
    (dict(layer="MB", test=lambda p: not straight(p), box=(-.1, -3.2, 12.3, -.7)), "slope arrow of ramp and steps"),
]
FACADE = COMMON + [
    (dict(layer="KİREMİT"), "roof tile pattern"), (dict(layer="SıVA", color=9), "palm tree"), (dict(layer="TARAMA"), "pattern of the garage shutter and of the ornament"),
    (dict(layer="DOĞRAMA", color=9), "sign how a window or door opens"), (dict(layer="DUVAR", color=4, test=lambda p: straight(p) and L(p) > 1.5 and np.abs(p[:, 1] + .05).max() < .002), "ground line drawn 5 cm under the written +-0.00; ramp, steps and walk end at 0.00"),
]
FOOT_OF_CHIMNEY = "foot of a chimney and its flashing drawn by eye; built where the shaft of the roof plan meets the roof plane"
OWN = dict(
    south=[(dict(layer="DOĞRAMA", box=(-5.6, .45, -4.4, 2.95)), "laundry door drawn 82 x 236, the size between the plaster; 90 x 240 on the plan and in section A-A"), (dict(handle=("587C6", "587C7")), "lines of the terrace step drawn through the feet of the piers")],
    north=[(dict(box=(-2.3, -.1, -.05, 3.3)), "the gazebo stands 1.40 m further out and 15 cm lower on this sheet; four other sheets agree with each other"),
           (dict(handle=("7B70F", "7B710", "7B711", "7B712", "7B713", "594B2", "5949A", "5949D", "7C45C", "7C458", "5952A", "7C459", "7C45A", "7C45B")), FOOT_OF_CHIMNEY),
           (dict(handle=("58755", "58756")), "side blocks of the porch steps: both plans, the west and the east facade have steps over the full width"),
           (dict(handle=("59D56",)), "arch over the porch drawn 5 cm out of its middle; built symmetrical"), (dict(handle=("596EC", "596EE", "596F0")), "joint between the frames of door and side panel")],
    west=[(dict(box=(-7.3, 4.2, -6.1, 6.1)), "bathroom window drawn 15 cm nearer to the entrance; built where the plan dimensions it"),
          (dict(handle=("7A194", "5971E", "5971F", "59720", "7A190"), ), "garage window 60 cm high here; 70 on its label, in section A-A and on the north facade"), (dict(layer="DOĞRAMA", box=(-4.7, 2.2, -1.9, 2.95)), "garage window 60 cm high here; 70 on its label, in section A-A and on the north facade"),
          (dict(handle=("59AD7",)), "ramp 3.10 m long here, 2.80 on both plans"), (dict(layer="Standard", color=100), "band of the porch roof 5 cm lower than on the north facade, which shows the whole gable"),
          (dict(handle=("7A19F",)), "surround of the shower window drawn too long on this side; the north facade gives it as built"), (dict(handle=("59744",)), "edge of the deck behind the steps at the laundry door"),
          (dict(handle=("59717",)), "foot of the garage corner: the side of the ramp lies in the same plane"), (dict(handle=("597DC",)), "front edge of the lean-to roof 5 cm here, 10 cm on the south facade and in section B-B")],
    east=[(dict(layer="Standard", color=100), "band of the porch roof 5 cm lower than on the north facade, which shows the whole gable"),
          (dict(handle=("7C673", "7C674", "7C675", "7C676", "7C677", "59A36", "59A39", "59A4E", "59A02", "59A1E", "59A21")), FOOT_OF_CHIMNEY), (dict(handle=("5994C", "5994D")), "corner of the gazebo base, 10 cm"), (dict(handle=("59969",)), "front edge of the lean-to roof 5 cm here, 10 cm on the south facade and in section B-B")],
)
TIMBER = "roof timber: built as drawn, except where the drawn frame would stick out of the roof plane"
SECTION = COMMON + [
    (dict(layer="KİREMİT"), "roof tiles on the roof plane"), (dict(layer="SıVA", color=9), "palm tree"), (dict(layer="SıVA"), "plaster and floor finish, 4 cm"), (dict(layer="TARAMA|TAŞ TARAMA"), "hatch of cut parts, stone fill"),
    (dict(layer="DOĞRAMA", color=9), "sign how a window or door opens"), FACADE[-1], (dict(layer="MB", color=9), "battens seen behind the roof timber"), (dict(layer="MB", kind="circle"), "bolts"),
]
OWN_S = dict(
    aa=[(dict(layer="DUVAR|MB", color=2, box=(3.2, 5.0, 6.2, 5.2)), "garage ridge drawn at the cut (+5.15); the cut stands 41 cm beside the ridge, the roof is at +5.01 there"), (dict(layer="DUVAR|MB", color=2, box=(-1.2, 3.55, 6.3, 5.2)), TIMBER), (dict(layer="DUVAR|MB", color=2, box=(5.0, 6.55, 17.2, 8.7)), TIMBER), (dict(handle=("58B94",)), "end of the stair rail, 14 cm"),
        (dict(box=(3.5, 5.2, 4.5, 6.2)), "garage chimney: it stands behind the viewer, drawn for information"), (dict(layer="DOĞRAMA|BLK-DOG|MB", box=(9.95, 3.5, 10.95, 5.65)), "bedroom door seen closed; inner doors are built half open as the plan draws them"),
        (dict(layer="DOĞRAMA", color=(2, 6), box=(4.5, .5, 5.5, 2.95)), "laundry door drawn 5 cm to the right of its place on the plan; handle"),
        (dict(handle=("58F1D", "58F1F", "58F20", "58F21")), "plaster of the eaves seen behind the cut"), (dict(handle=("58A5C",)), "wall under the landing 10 cm here, 25 written on the plan")],
    bb=[(dict(handle=("59048", "59D59", "59D62", "59D7D", "59D85", "59D8B", "59D93")), "underside of the 10 cm paving at the pool and of its overflow gutter: solid paving in the clay"), (dict(layer="DUVAR|MB", color=2, box=(-15.5, 6.55, 0, 8.8)), TIMBER), (dict(handle=("59057",)), "side parapet of the balcony 10 cm higher than on the west and east facade"), (dict(layer="DOĞRAMA", box=(-9.6, 1.3, -7.6, 6)), "dining and bedroom window: narrow sash on the other side; the east facade is taken"),
        (dict(handle=("59D86", "59DB2")), "water line, 4 cm of finish above the deck"), (dict(handle=("5944D", "76E04", "5944A")), "pool wall and rim: the plan has 5.00 m of water and 80 cm of deck")],
)
EXTRA = [("*surrounds*", "band and sill of the windows"), ("*porch columns*", "bases of the columns, on three facades"), ("*gutter", "gutter: sections and facades, not on the plans"), ("*roof", "the tiles run 17 cm past the outline of the plan (sections, facades)"),
         ("*pool overflow*", "overflow channel: section B-B"), ("*pool rim*", "channel: section B-B"), ("*pool shell", "rim and channel: section B-B; steps: ground floor plan"), ("*chimney*", "bands, plate, cap and flashing: facades"), ("*foundation*", "foundation walls: sections"), ("*timber", "roof timber: sections"),
         ("*doors", "door leaves and panels"), ("*door frames", "door frames of the plans"), ("*window frames", "window seen behind"), ("*glass", "window seen behind"), ("*steps at the laundry*", ""), ("*roof kerb", "kerb under the rafters: sections"), ("*eaves", "eaves box"), ("*walls, columns and beams", "wall or beam seen behind the cut"),
         ("*raised walk*", "deck"), ("*gazebo*", "gazebo"), ("*stair*", "parts of the stair seen behind the cut"), ("*slab*", "slab edge"), ("*terrace*", "arch or parapet seen behind the cut"), ("*balcony*", "arch or parapet seen behind the cut"), ("*lean-to*", "lean-to roof seen behind"), ("*flower beds", ""), ("*porch*", "porch seen behind"), ("*garage ramp", "ramp: ground floor plan"),
         ("*garden wall", "coping of the garden wall: wall detail"), ("site/land/*", "edge of the model, joints under the houses"), ("*drives and paths", "end of the paving at the house")]


def world():
    d, sh = M.load(); w = V.build(sh); w.parts = [p for p in w.parts if p.kind != "water"]
    return d, sh, w


def hidden(sh):
    """outlines of the model that lie under or over the drawn plane: roof edges above, walls and slabs under a roof"""
    main, garage = M.roofs(sh); f = V.FOOT; ring = lambda g: [LineString(q.exterior.coords) for q in S.polys(g)]
    return dict(main=[l for a, _ in main.faces for l in ring(a)], garage=[l for a, _ in garage.faces for l in ring(a)], ground=ring(f["ground"]) + ring(V.TERRACE), first=ring(f["first"]) + ring(V.BALCONY),
                porch=[LineString([(9.0, 0), (9.0, -2.1), (11.8, -2.1), (11.8, 0)])], porch_roof=ring(bx(8.6, -2.5, 12.2, 0)) + [LineString([(10.4, -2.5), (10.4, 0)])], gazebo=ring(bx(-.3, 20.6, 3.7, 24.6)),
                under=ring(bx(5.3, 11.7, 8.7, 14.9)) + ring(bx(12.8, 11.7, 16.2, 14.9)) + ring(bx(0, -2.8, 3.7, 0)) + [LineString([(16.8, .9), (16.8, 22.7)]), LineString([(4.2, 7.5), (4.2, 22.7)])],      # last bits that run under the edge of the tiles
                flues=ring(bx(12.9, 5.6, 13.3, 6.1)) + ring(bx(11.75, 1.95, 12.15, 2.15)) + ring(bx(3.8, 1.6, 4.2, 2.0)) + ring(bx(12.8, 5.5, 13.4, 6.2)) + ring(bx(11.65, 1.85, 12.25, 2.25)) + ring(bx(3.7, 1.5, 4.3, 2.1)))


SITE = [
    (dict(layer="ARAZİ", handle=("72E18", "72E34", "72E36")), "road edge that goes on beyond the edge of the model"), (dict(layer="ARAZİ", color=2), "last half metre of the path edge, under the porch steps"),
    (dict(layer="AĞAÇ"), "plant symbols (built from their middle points and widths)"), (dict(layer="YAKLASMA"), "setback line, a legal line"),
    (dict(layer="OLÇÜ|ÖLÇÜ İZİ|AKS|TEXT|DEFPOINTS"), SYMB), (dict(layer="0"), "dots of the dimension lines"), (dict(layer="KİREMİT|ÇATI TARAMA"), "roof tile pattern"),
    (dict(layer="DUVAR|DOĞRAMA|SıVA|MB|Standard", color=(3, 6), box=(-10, -40, 90, -3.6)), "small copy of the sections in a frame of their own"),
    (dict(layer="MB", color=6), "house corners of the setting out (dimension helper)"),
]


def site(sh, H, cmp, png):
    """the site plan: both villas at their places, plot, wall, drives, roads; then the written level marks"""
    from projects.real07 import ground as Gd
    from shapely.ops import unary_union
    w = M.build(); fr = M.places(sh); w.parts = [p for p in w.parts if p.kind not in ("plant", "water")]; off = []; known = []
    for n, f in fr.items():
        for k in H:
            known += [f.geom(l) for l in H[k]]
        known += [f.geom(l) for l in [LineString([(5.5, 11.7), (5.5, 14.7), (16, 14.7), (16, 11.7)])]]
        test = lambda p, f=f: (lambda q: q[:, 1].min() > 14.9 and q[:, 1].max() < 23 and 4 < q[:, 0].min() and q[:, 0].max() < 17)(f.into(p))
        off.append((dict(layer="TERTUVAR", test=test), "pool and deck edge stand 10 cm nearer to the house here than on the ground floor plan, where 2.20 m is written"))
    plot = Gd.plot_of(sh["site"]); gaps = unary_union([Gd.strip_gap(sh["site"], g[n], f) for g in (Gd.DRIVE, Gd.PATH) for n, f in fr.items()])
    known += [LineString(plot.exterior.coords), plot.buffer(-Gd.WALL, join_style=2).exterior.difference(gaps)]            # both faces of the garden wall, under its coping
    cmp("site plan", sh["site"], w.parts, C.View.plan(80), (-12, -13, 88, 66), off + SITE, known=known, joints=True, out=png("site_plan"))
    lv = levels(w, sh)
    print("  level marks:", sum(o for *_, o in lv), "of", len(lv), "agree within 4 cm"); [print("   level", *l[:-1], "<<<") for l in lv if not l[-1]]


def levels(w, sh):
    """every written level against the model: on plans the surface at the middle of the mark, on sections and facades the pointed line
    must lie on an edge of the model"""
    out = []; sym = lambda s, p: min(((s.pts(e).min(0) + s.pts(e).max(0)) / 2 for e in s.ents(layer="TEXT", kind="circle")), key=lambda q: np.hypot(*(q - p)), default=None)
    fr = M.places(sh); v = M.villa(sh); from clay.world import World
    vw = World(); vw.parts = [p for p in v.parts if p.kind != "water"]; cutw = {}
    for k in ("site", "ground", "first", "roof"):
        s = sh[k]
        for e in s.ents(kind="text"):
            m = re.fullmatch(r"[+±\-]\d+[.,]\d\d", e.text)
            if not m:
                continue
            want = float(e.text.replace("±", "").replace(",", ".")); c = sym(s, s.pts(e)[0])
            if c is None or np.hypot(*(c - s.pts(e)[0])) > (4 if k == "site" else 1.6):
                continue
            if k in ("ground", "first") and k not in cutw:
                from clay import shots
                cutw[k] = shots.cut(vw, (0, 0, 2.25 if k == "ground" else 5.25), (0, 0, 1))
            W = w if k == "site" else cutw.get(k, vw)
            zs = [C.height(W, *(c + r * np.array([np.cos(t), np.sin(t)])), skip=("plant", "guard", "door")) for r in ((0, .3) if k != "site" else np.arange(0, 2.5, .2 if want > 4 else .8)) for t in np.arange(0, 6.28, .2 if k == "site" and want > 4 else .8)] + ([0.0] if k == "ground" else [])      # outside the villa's own parts lies the garden, +-0.00
            z = min((z for z in zs if z is not None), key=lambda z: abs(z - want), default=None); out.append((k, e.text, None if z is None else round(z, 2), tuple(np.round(c, 1).tolist()), z is not None and abs(z - want) <= .04))
    for k, u in dict(south=(-1, 0, 0), north=(1, 0, 0), west=(0, -1, 0), east=(0, 1, 0)).items():
        s = sh[k]; P, *_ = C.edges(vw.parts, C.View(u, (0, 0, 1))); Z = np.unique(P[:, 1].round(3))
        for t in sorted({e.text for e in s.ents(kind="text") if re.fullmatch(r"[+±\-]\d+[.,]\d\d", e.text)}):
            want = float(t.replace("±", "")); d = float(np.abs(Z - want).min()); out.append((k, t, round(float(Z[np.abs(Z - want).argmin()]), 2), "", d <= .04))
    return out


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True); d, sh, w = world(); R = []; H = hidden(sh)
    png = lambda n: f"{out}/overlays/{n}.png"; want = lambda k: only in (None, k); cmp = lambda *a, **k: R.append(C.compare(*a, EXTRA, **{"joints": False, **k}))
    U = dict(south=(-1, 0, 0), north=(1, 0, 0), west=(0, -1, 0), east=(0, 1, 0)); Z = (0, 0, 1); B = (-1.4, -3.3, 17.4, 25.4)
    ten = lambda what: f"{what} stand 10 cm nearer to the house here than on the ground floor plan, where 2.20 m is written"
    if want("ground"):
        upper = [LineString([(x, 4.45), (x, 5.5)]) for x in 7.5 + .275 * np.arange(9)] + [LineString([(7.45, y), (9.75, y)]) for y in (4.45, 4.5)] + [LineString([(9.75, 4.3), (9.75, 4.5)])]
        off = [(dict(handle=("4997F",)), "edge between deck and gazebo floor, both at +0.15"), (dict(handle=("4410B",)), "sill of the garage window 5 cm deep here; section A-A has the usual band"), (dict(layer="AĞAÇ", color=2), "flower bed 10 cm further out than on the first floor and roof plan"), (dict(layer="MB|KOLON", box=(-1, 20, 15, 25.4)), "gazebo and palm beds 10 cm further out than on the site plan, the other plans and the facades; its posts 30 cm instead of 24")]
        cmp("ground floor plan", sh["ground"], w.parts, C.View.plan(2.25), B, PLAN + off, known=upper + H["garage"] + H["main"], out=png("ground_floor_plan"))
    if want("first"):
        off = [(dict(layer="MB", box=(4, 14.9, 17, 25.4)), ten("pool and deck")), (dict(handle=("49A02", "447A5")), "edge of the walk below drawn 10 cm further out"), (dict(layer="DOĞRAMA", box=(13.2, 5.6, 13.4, 6.1)), "small window to the air shaft, above the cut"), (dict(handle=("499F4",)), "end of the stair rail: a post 10 x 10 stands there (section A-A)")]
        cmp("first floor plan", sh["first"], w.parts, C.View.plan(5.25), B, PLAN + off, known=H["main"] + H["garage"] + H["ground"] + H["porch"] + H["gazebo"] + H["under"], out=png("first_floor_plan"))
    if want("roof"):
        off = [(dict(layer="MB", box=(4, 14.9, 17, 25.4)), ten("pool and deck")), (dict(handle=("504F2", "504F3")), "edge of the walk below drawn 10 cm further out")]
        cmp("roof plan", sh["roof"], w.parts, C.View.plan(30), B, PLAN + off, known=[l for k in H for l in H[k]] + [LineString([(5.5, 11.7), (5.5, 14.7), (16, 14.7), (16, 11.7)])], out=png("roof_plan"))
    for k, b in (("south", (-17.5, -.3, 2.2, 9.8)), ("north", (-3, -.3, 17.6, 9.8)), ("west", (-25.6, -.3, 3.4, 9.8)), ("east", (-3.4, -.3, 25.6, 9.8))):
        if want(k):
            cmp(f"{k} facade", sh[k], w.parts, C.View(U[k], Z), b, OWN[k] + FACADE, out=png(f"{k}_facade"))
    if want("site"):
        site(sh, H, cmp, png)
    if want("aa"):
        cmp("section A-A", sh["aa"], w.parts, C.View((1, 0, 0), Z, near=-M.CUT_AA), (-1.6, -.6, 17.6, 9.8), OWN_S["aa"] + SECTION, out=png("section_AA"))
    if want("bb"):
        xa, xb, yj = M.CUT_BB
        cmp("section B-B, terrace part", sh["bb"], w.parts, C.View((0, -1, 0), Z, near=-xa), (-23, -2, -yj, 9.8), OWN_S["bb"] + SECTION, out=png("section_BB_terrace"))
        cmp("section B-B, kitchen part", sh["bb"], w.parts, C.View((0, -1, 0), Z, near=-xb), (-yj, -2, .5, 9.8), OWN_S["bb"] + SECTION, out=png("section_BB_kitchen"))
    return R


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
