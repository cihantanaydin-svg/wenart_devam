"""real18: the clay pictures. python -m projects.real18.pictures [name|all|all:01,05] [width] [samples]"""
import os, sys
from shapely.geometry import box
from projects.real18 import model as M
from clay import shots


def views():
    """the road runs along the front (y < 0); left = entrance side (axis A), right = side of the ramp (axis F)"""
    ring = [(-3, -6, -.5), (12, -6, -2.5), (12, 25, -1), (-3, 25, 1.5), (-1.5, -2, 14), (10.5, -2, 14), (10.5, 14.4, 14), (-1.5, 15, 14), (4.5, 6, 15.2)]
    v = {f"0{i}_from_{n}": ("site", *shots.fit(ring, az, el, 30, ratio=r), 30, dict(ratio=r, sun=sun)) for i, (n, az, el, r, sun) in enumerate((("the_road_left", 238, 24, .92, (-.6, -.5, .7)), ("the_road_right", 302, 24, .92, (.35, -.7, .7)), ("the_garden_right", 52, 28, .92, (.5, .5, .75)), ("the_garden_left", 128, 28, .92, (-.6, .4, .75))), 1)}
    v["05_from_above"] = ("site", (4.5, 5, 90), (4.5, 5, 0), ("ortho", 44), dict(ratio=1.25)); v["06_from_the_road"] = ("site", (-7, -17, 1.9), (4.5, 3, 5.2), 52, dict(ratio=1.0, sun=(-.6, -.6, .6))); v["07_the_road_falls_to_the_ramp"] = ("site", (17, -16, -.6), (6.5, 2, 4.6), 54, dict(ratio=1.0, sun=(.4, -.7, .6)))
    v["08_steps_and_house_door"] = ("site", (-2.45, .2, 1.7), (-.2, 6.2, 1.55), 66, dict(ratio=.8, sun=(-.8, -.4, .6))); v["09_ramp_to_the_garage"] = ("site", (10.6, -13.5, 2.0), (10.2, 6, -2.2), 44, dict(ratio=1.0, sun=(.2, -.8, .6))); v["10_ramp_side"] = ("site", (21, -5, 5.5), (9.5, 6, .6), 46, dict(ratio=.72, sun=(.7, -.5, .6)))
    v["11_front_garden_and_basement_windows"] = ("site", (2.0, -9, 2.2), (5, 0, .4), 60, dict(ratio=.6, sun=(-.3, -.8, .5))); v["12_garden_behind_the_house"] = ("site", (1.0, 23.5, 3.2), (4.6, 12, 3.4), 62, dict(ratio=.85, sun=(-.3, .8, .6))); v["13_entrance_side"] = ("no5", (-17, 4, 7), (0, 6.4, 5.6), 52, dict(ratio=.85, sun=(-.8, -.3, .6)))
    v["14_roof_from_the_road"] = ("site", (-9, -14, 23), (4.5, 6, 13), 36, dict(ratio=.7, sun=(-.6, -.4, .7))); v["15_roof_from_behind"] = ("site", (17, 25, 23), (4.5, 6.4, 13), 34, dict(ratio=.7, sun=(.5, .5, .7))); v["16_balconies"] = ("site", (-9, -9, 9.5), (1.5, 2, 7.6), 44, dict(ratio=.9, sun=(-.6, -.5, .7)))
    cut = lambda r=.9, **k: dict(fill=1.0, ratio=r, **k); v["20_section_AA"] = ("aa", (5.5, -34, 7.5), (5, 6, 4.6), 36, cut(1.05)); v["21_section_BB"] = ("bb", (-34, 6, 7.5), (6, 6.5, 4.6), 38, cut(1.0)); v["22_stair_cut"] = ("stair", (-7, 2.2, 7.5), (5.6, 6.3, 5.0), 60, cut(1.25)); v["23_rooms_under_the_roof"] = ("side", (-9, 3, 17), (4.4, 6.2, 12.6), 50, cut(.7))
    v["24_garage_and_ramp_cut"] = ("ramp", (34, 5, 1.5), (9, 6.6, -1.9), 34, cut(.55)); v["25_inner_stair_floor_3"] = ("inner", (3.4, 14.5, 11.6), (5.0, 7.6, 10.6), 48, cut(.75)); v["26_dormers_and_rooms"] = ("dormers", (-9, 6.3, 14.6), (5.6, 6.3, 13.2), 46, cut(.45)); v["27_side_dormer_and_room"] = ("side dormer", (4.8, 15, 14.6), (2.8, 3.5, 13.1), 26, cut(.6))
    q = [(x, y, z) for x, y in ((-1, -1.5), (10, -1.5), (-1, 14.4), (10, 14.4)) for z in (0, 2.4)]; ql = [(x, y, z) for x, y in ((0, -5), (12, -5), (0, 19), (12, 19)) for z in (0, 2.4)]
    for n, (k, z, p) in {30: ("second_basement", -4.35, ql), 31: ("first_basement", -1.75, q), 32: ("ground_floor", 1.0, q), 33: ("floor_1", 3.75, q), 34: ("floor_3", 9.25, q), 35: ("attic", 12.0, q)}.items(): v[f"{n}_{k}"] = (k, *shots.fit([(x, y, a + z) for x, y, a in p], 262, 58, 38, ratio=1.0), 38, dict(ratio=1.0, fill=.35))
    for n, (k, c, w, r) in {40: ("second_basement", (6, 7), 26, 1.0), 41: ("first_basement", (4.5, 6.3), 18, .95), 42: ("ground_floor", (4.5, 5.8), 18, .95), 43: ("floor_1", (4.5, 6.4), 19, .95), 44: ("floor_3", (4.5, 6.4), 19, .95), 45: ("attic", (4.5, 6.4), 19, .95), 46: ("roof", (4.5, 6.4), 21, .95)}.items(): v[f"{n}_{k}_straight"] = (k, (*c, 80), (*c, 0), ("ortho", w), dict(ratio=r, fill=.35))
    for n, (k, d) in {50: ("front", (0, -1)), 51: ("right", (1, 0)), 52: ("rear", (0, 1)), 53: ("left", (-1, 0))}.items(): v[f"{n}_{k}_facade_straight"] = (f"house {k}" if k in ("front", "rear") else "house", (4.5 + 70 * d[0], 6.3 + 70 * d[1], 7.0), (4.5, 6.3, 7.0), ("ortho", 20), dict(ratio=1.0, sun=(d[0] * .7 - d[1] * .45 + .1, d[1] * .7 + d[0] * .45, .7)))
    v["54_section_AA_straight"] = ("aa", (5, -70, 4.8), (5, 6, 4.8), ("ortho", 22.5), cut(1.0)); v["55_section_BB_straight"] = ("bb", (-70, 7.2, 4.8), (6, 7.2, 4.8), ("ortho", 24.5), cut(1.0))
    return v


LEVEL = dict(second_basement=-4.35, first_basement=-1.75, ground_floor=1.0, floor_1=3.75, floor_3=9.25, attic=12.0)


def world(kind):
    from projects.real18 import block as B
    w = M.build(); far = lambda p: p.group == "site" and p.name in ("neighbour left", "neighbour right", "behind the plot", "other side of the road", "road", "pavement", "garden wall, neighbour left", "garden wall, neighbour right", "garden wall, rear")
    if kind == "site": return w
    if kind == "no5": return shots.sub(w, [p for p in w.parts if p.name not in ("neighbour left", "garden wall, neighbour left")])
    if kind == "aa": return shots.cut(w, (0, M.CUT_AA, 0), (0, -1, 0))
    if kind == "bb": return shots.cut(w, (M.CUT_BB, 0, 0), (-1, 0, 0))
    house = shots.sub(w, [p for p in w.parts if p.group == "block"])
    if kind == "house": return shots.sub(w, [p for p in w.parts if not far(p) and (p.storey != "garden" or p.name == "guard over the ramp") and p.name not in ("air shafts of the shelter",)])
    if kind in ("house front", "house rear"):                                  # the garden rises towards the border and would hide the basement windows: the ground is cut close to the wall
        c = shots.cut(shots.sub(w, [p for p in w.parts if p.group == "site" and not far(p) and (p.storey != "garden" or p.name == "guard over the ramp")]), *(((0, -.4, 0), (0, -1, 0)) if kind == "house front" else ((0, 13.45, 0), (0, 1, 0)))); c.parts += house.parts; return c
    if kind == "stair": return shots.cut(shots.cut(house, (3.32, 0, 0), (-1, 0, 0)), (0, 7.49, 0), (0, 1, 0))
    if kind == "side": return shots.cut(shots.cut(house, (3.6, 0, 0), (-1, 0, 0)), (0, 0, 11.5), (0, 0, -1))
    if kind in ("dormers", "side dormer"):
        h = shots.cut(shots.sub(w, [p for p in house.parts if "stair" not in p.name or p.storey == B.STOREY[B.ATTIC]]), (0, 0, 11.5), (0, 0, -1)); return shots.cut(h, (5.59, 0, 0), (-1, 0, 0)) if kind == "dormers" else shots.cut(h, (0, 3.5, 0), (0, 1, 0))
    if kind == "ramp": return shots.cut(shots.sub(w, [p for p in w.parts if p.name not in ("neighbour right",)]), (10.4, 0, 0), (1, 0, 0))
    if kind == "inner": return shots.cut(shots.cut(shots.cut(house, (0, 8.6, 0), (0, 1, 0)), (0, 0, 9.0), (0, 0, -1)), (0, 0, 14.0), (0, 0, 1))
    if kind == "roof": return shots.sub(w, [p for p in house.parts if p.storey in (B.STOREY[B.F3], B.STOREY[B.ATTIC])])
    z = LEVEL[kind]; ps = [p for p in w.parts if p.group == "block" and p.storey == B.STOREY[z]]
    if kind == "second_basement":                              # the ramp climbs out of the cut: shown whole
        out = [p for p in w.parts if p.group == "site" and ("ramp" in p.name or "garage door" in p.name or "shafts" in p.name) and p.name not in ("earth under the ramp", "wall over the garage door") and p.storey != "garden"]; c = shots.cut(shots.sub(w, ps), (0, 0, z + 1.35), (0, 0, 1)); c.parts += out; return c
    if kind == "attic": ps = [p for p in ps if p.name != "roof timbers"]; return shots.cut(shots.sub(w, ps), (0, 0, 13.05), (0, 0, 1))
    return shots.cut(shots.sub(w, ps), (0, 0, z + (1.95 if kind == "first_basement" else 1.35)), (0, 0, 1))


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real18.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), at_once=int(os.environ.get("CLAY_AT_ONCE", 2)), model=M)
