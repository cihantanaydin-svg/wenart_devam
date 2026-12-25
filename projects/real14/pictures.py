"""real14: the clay pictures. python -m projects.real14.pictures [name|all|all:01,05] [width] [samples]"""
import sys
import numpy as np
from shapely.geometry import box
from projects.real14 import block as B, model as M
from clay import shots, solid as S


def at(b, x, y, z):
    """a point of block A or B (its own frame) or of the shelter in the site frame"""
    from projects.real14 import shelter
    f = M.PLACE.get(b) or shelter.PLACE; return (*f.out([(x, y)])[0], z + f.dz)


def views():
    ring = [(-9, 0, 0), (35, 2, 0), (26, 95, 0), (-9, 90, 0), *[at("A", x, y, z) for x, y, z in ((-2, 20, 22), (22, 20, 22), (10, 19, 25.5), (-2, 8, 22), (22, 8, 22), (4, -2, 22))], *[at("B", x, y, z) for x, y, z in ((-2, 20, 22), (22, 20, 22), (4, -2, 22), (16, -2, 22), (22, 8, 22), (6, 9, 24.5))]]
    v = {f"0{i}_site_from_{n}": ("far", *shots.fit(ring, az, el, 30, ratio=r), 30, dict(ratio=r, sun=sun)) for i, (n, az, el, r, sun) in enumerate((("west_road", 188, 32, .62, (-.55, -.45, .75)), ("south_west", 236, 30, .74, (-.6, -.5, .75)), ("south_east", 305, 30, .74, (.55, -.55, .75)), ("north_east", 52, 30, .74, (.5, .45, .8)), ("north_west", 128, 30, .74, (-.6, .4, .8))), 1)}
    v["06_site_from_above"] = ("far", (11, 45, 150), (11, 45, 0), ("ortho", 104), dict(ratio=1.18))
    v["07_block_A_from_the_gate"] = ("site", at("A", -30, -6, 1.7), at("A", 8, 9, 11.5), 50, dict(ratio=1.05, sun=(-.6, -.5, .7))); v["08_block_A_south_side"] = ("site", at("A", 12, -40, 9), at("A", 10, 6, 12.0), 46, dict(ratio=.9)); v["09_block_A_north_side"] = ("site", at("A", 2, 62, 6), at("A", 10, 12, 12.5), 42, dict(ratio=.9, sun=(-.3, .8, .7))); v["10_block_A_east_side"] = ("site", at("A", 62, -6, 12), at("A", 12, 9, 12.0), 42, dict(ratio=.9, sun=(.7, -.4, .7)))
    v["11_block_B_from_the_gate"] = ("site", at("B", -28, -4, 1.7), at("B", 8, 8, 11.0), 50, dict(ratio=1.05, sun=(-.6, -.5, .7))); v["12_block_B_from_the_south_road"] = ("site", at("B", 26, -38, 3), at("B", 10, 6, 11.5), 48, dict(ratio=.95, sun=(.2, -.8, .7))); v["13_block_B_north_side_and_car_park"] = ("site", at("B", -6, 66, 24), at("B", 9, 24, 6.0), 50, dict(ratio=.8, sun=(-.3, .8, .7)))
    v["14_house_door_with_ramp"] = ("site", at("A", -8.5, 2.0, 2.6), at("A", 4.5, 8.4, 1.4), 58, dict(ratio=.66, sun=(-.6, -.6, .6))); v["15_fire_door_and_kitchen_terrace"] = ("site", at("A", 23, -4.5, 3.2), at("A", 14.5, 5.0, 1.2), 56, dict(ratio=.66, sun=(.6, -.6, .6))); v["16_stair_to_the_shelter"] = ("site", at("S", -9.5, -3.5, 5.0), at("S", -1.5, .4, -.6), 52, dict(ratio=.66)); v["17_driveway_and_gate"] = ("site", at("A", -17, 1.0, 5.5), at("A", 0.5, 7.0, 0.6), 52, dict(ratio=.6, sun=(-.6, -.2, .7)))
    v["18_roof_of_A_from_the_north_west"] = ("site", at("A", -16, 36, 38), at("A", 9, 12, 22.0), 42, dict(ratio=.7, sun=(-.6, .5, .7))); v["19_roof_of_A_from_the_south"] = ("site", at("A", 6, -20, 33), at("A", 10, 9, 21.8), 42, dict(ratio=.7)); v["20_roof_of_B"] = ("site", at("B", 30, 38, 38), at("B", 10, 9, 21.8), 40, dict(ratio=.7, sun=(.5, .5, .7))); v["21_balconies_and_window_strips"] = ("site", at("B", -14, -10, 13), at("B", 3, 6, 12.0), 46, dict(ratio=.8, sun=(-.6, -.5, .7)))
    cut = lambda r=.8, **k: dict(fill=1.0, ratio=r, **k); v["30_section_AA_block_A"] = ("aaA", at("A", 10, -44, 13), at("A", 10, 10, 12.2), 38, cut(.95)); v["31_section_BB_block_A"] = ("bbA", at("A", -42, 9, 13), at("A", 10, 9, 12.2), 38, cut(1.0)); v["32_section_AA_block_B"] = ("aaB", at("B", 10, -44, 13), at("B", 10, 10, 12.2), 38, cut(.95)); v["33_section_BB_block_B"] = ("bbB", at("B", -42, 9, 13), at("B", 10, 9, 12.2), 38, cut(1.0))
    v["34_attic_with_inner_stair"] = ("aaA", at("A", 6, -6, 24.5), at("A", 8, 10, 20.8), 60, cut(.62)); v["35_stair_hall"] = ("aaA", at("A", 10, -4, 9.5), at("A", 10, 10, 7.6), 56, cut(.7)); v["36_fire_stair"] = ("fire", at("A", 30, -8, 14), at("A", 16, 8, 11.5), 46, cut(1.0)); v["37_section_through_shelter_and_car_park"] = ("shelter", at("S", 2, -32, 5), at("S", 2, 0, -1.0), 48, cut(.42)); v["38_shelter_plan_cut"] = ("low", at("S", -2, -20, 16), at("S", 2, -4, -2.2), 48, cut(.72))
    q = [at("A", x, y, z) for x, y in ((-2, 20), (22.3, 20), (-2, 8), (22.3, 8), (4.3, -2), (16, -2)) for z in (0, 2.6)]
    for n, (k, z) in {40: ("ground_floor", 0), 41: ("typical_floor", 3), 42: ("floor_6_of_A", 18), 43: ("attic_of_A", 21)}.items(): v[f"{n}_{k}"] = (k, *shots.fit([(x, y, a + z) for x, y, a in q], 275, 56, 40, ratio=.86), 40, dict(ratio=.86))
    for n, (k, b) in {50: ("ground_floor", "A"), 51: ("typical_floor", "A"), 52: ("floor_6_of_A", "A"), 53: ("attic_of_A", "A"), 54: ("roof_storey_of_B", "B"), 55: ("roof_of_A", "A"), 56: ("roof_of_B", "B"), 57: ("shelter", "S")}.items():
        c = at(b, 10.15, 8.95, 0) if b != "S" else at("S", 2.0, -3.7, 0); f = M.PLACE.get(b) or M.PLACE["B"]; up = tuple(f.out([(0, 1)])[0] - f.o) + (0,)
        v[f"{n}_{k}_straight"] = ("low" if b == "S" else k, (c[0], c[1], 150), (c[0], c[1], 0), ("ortho", 26.5 if b != "S" else 25), dict(ratio=.94 if b != "S" else .62, up=up))
    for i, b in enumerate("AB"):
        for j, (n, d, w) in enumerate((("south", (0, -1), 10.15), ("west", (-1, 0), 8.95), ("north", (0, 1), 10.15), ("east", (1, 0), 8.95))):
            m = at(b, 10.15, 8.95, 12.9); e = at(b, 10.15 + 90 * d[0], 8.95 + 90 * d[1], 12.9); v[f"{60 + 4 * i + j}_{n}_facade_{b}_straight"] = ("only" + b, e, m, ("ortho", 28.5), dict(ratio=1.0, sun=(d[0] * .7 * .996 - d[1] * .5 + .1, d[1] * .7 + d[0] * .5, .7)))
        for j, (n, d) in enumerate((("AA", (0, -1)), ("BB", (-1, 0)))): v[f"{70 + 2 * i + j}_section_{n}_{b}_straight"] = (n.lower() + b, at(b, 10.15 + 90 * d[0], 8.95 + 90 * d[1], 12.2), at(b, 10.15, 8.95, 12.2), ("ortho", 28.5), cut(1.0))
    return v


Z = dict(ground_floor=1.9, typical_floor=4.9, floor_6_of_A=19.9, attic_of_A=22.9, roof_storey_of_B=22.9)


def world(kind):
    w = M.build(); blk = lambda b: [p for p in w.parts if p.group == f"block {b}"]; d = lambda b, x, y: (*(M.PLACE[b].out([(x, y)])[0] - M.PLACE[b].o), 0)
    if kind == "site": return w
    if kind == "far":                                           # from afar the 3 cm grooves of the parapets break up into dots: closed for these pictures
        from dataclasses import replace
        ring = B.OUT_ - B.TOPF.buffer(-.10, join_style=2); fill = {b: M.PLACE[b].solid(S.prism(ring - box(12.4, 5.9, 18.9, 8.7) if b == "A" else ring, B.ROOF - B.SLAB, B.ROOF + B.EDGE - B.CAP)) for b in "AB"}
        mend = lambda p: replace(p, solid=p.solid + (fill[p.group[-1]] if p.name == "parapet" else fill[p.group[-1]] ^ M.PLACE[p.group[-1]].solid(S.prism(box(-9, -9, 40, 40), 0, B.ROOF)))) if p.storey == "7 attic" and p.name in ("parapet", "roof slab", "floor slab") else p
        return shots.sub(w, [mend(p) for p in w.parts])
    if kind[:2] in ("aa", "bb"): b = kind[2]; return shots.cut(near(w, b), at(b, M.CUT_BB, M.CUT_AA, 0), d(b, 0, -1) if kind[0] == "a" else d(b, -1, 0))
    if kind.startswith("only"): return shots.sub(w, blk(kind[4]) + [p for p in near(w, kind[4], 3).parts if p.group == "site" and (p.storey == "land" or p.name.startswith(("kerbs", "covers")))])
    if kind == "fire": return shots.cut(shots.cut(near(w, "A"), at("A", 17.0, 0, 0), d("A", 1, 0)), at("A", 0, 7.0, 0), d("A", 0, -1))
    from projects.real14 import shelter; u = lambda x, y: (*(shelter.PLACE.out([(x, y)])[0] - shelter.PLACE.o), 0)
    if kind == "shelter": return shots.cut(shots.sub(w, [p for p in w.parts if p.group in ("site", "shelter") and p.storey != "plants"]), at("S", 0, .6, 0), u(0, -1))
    if kind == "low": return shots.cut(shots.sub(w, [p for p in w.parts if p.group == "shelter"]), (0, 0, -.9), (0, 0, 1))
    if kind.startswith("roof_of"): return shots.sub(w, [p for p in blk(kind[-1]) if p.storey[0] in "67"])
    b = "B" if kind.endswith("B") else "A"; return shots.cut(shots.sub(w, blk(b)), at(b, 0, 0, Z[kind]), (0, 0, 1))


def near(w, b, m=5):
    """one block with a strip of the plot round it"""
    from dataclasses import replace
    k = M.PLACE[b].solid(S.prism(box(-2 - m, -2 - m, 22.3 + m, 20 + m), -30, 30)); return shots.sub(w, [p for p in w.parts if p.group == f"block {b}"] + [q for q in (replace(p, solid=p.solid ^ k) for p in w.parts if p.group in ("site", "shelter") and p.storey != "plants") if not q.solid.is_empty()])


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real14.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), at_once=2, model=M)
