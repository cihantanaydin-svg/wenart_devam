"""real08: the clay pictures. python -m projects.real08.pictures [name|all|all:01,05] [width] [samples]"""
import sys
import numpy as np
from shapely.geometry import box
from projects.real08 import model as M
from clay import shots, solid as S


def views():
    ring = [(-10, -7, 0), (60, -7, 0), (68, 28, 0), (68, 62, 0), (28, 58, 0), (-9, 30, 0), (0, 0, 31.3), (38, 0, 31.3), (0, 18, 29), (40, 49, 31), (58, 36, 31), (58, 49, 29), (38, 18, 29)]
    v = {f"0{i}_site_from_{n}": ("site", *shots.fit(ring, az, el, 30, ratio=.72), 30, dict(ratio=.72, sun=sun)) for i, (n, az, el, sun) in enumerate((("24m_road_north_west", 232, 30, (-.55, -.65, .75)), ("24m_road_south_west", 312, 30, (.2, -.8, .75)), ("back_south_east", 48, 32, (.55, .5, .8)), ("10m_road_north_east", 128, 32, (-.6, .5, .8))), 1)}
    v["05_site_from_above"] = ("site", (29, 25, 150), (29, 25, 0), ("ortho", 92), dict(ratio=1.02))
    v["06_west_front_24m_road"] = ("site", (19.3, -58, 1.7), (19.3, 0, 13.5), 46, dict(ratio=.86)); v["07_north_front_10m_road"] = ("site", (-46, 9, 1.7), (0, 9, 14.0), 42, dict(ratio=1.05, sun=(-.8, -.3, .7))); v["08_east_back_of_A_and_B"] = ("site", (19.3, 70, 9), (19.3, 20, 14.5), 42, dict(ratio=.86, sun=(.3, .8, .7)))
    v["09_south_side_and_parking"] = ("site", (80, -8, 2.2), (38, 8, 13.0), 42, dict(ratio=.95, sun=(.7, -.5, .7))); v["10_block_C_entrance_side"] = ("site", (47, 8, 4.0), (49.5, 40, 12.5), 58, dict(ratio=1.0)); v["11_block_C_from_10m_road"] = ("site", (30, 84, 1.7), (49.5, 45, 12.0), 46, dict(ratio=1.0, sun=(-.2, .8, .7)))
    v["12_shop_fronts"] = ("site", (30, -16, 2.6), (17, 0, 3.4), 60, dict(ratio=.6)); v["13_ramp_to_car_park"] = ("site", (19.5, 26.5, 5.2), (38, 23.6, -2.0), 50, dict(ratio=.7)); v["14_wedding_hall_entrance"] = ("site", (19.3, 36, 2.0), (19.3, 20, 2.6), 60, dict(ratio=.6, sun=(.3, .8, .7), fill=.3)); v["15_pool_and_block_C"] = ("site", (70, 24, 9), (59, 40, 1), 56, dict(ratio=.7, sun=(.7, -.2, .7)))
    v["16_terrace_between_towers"] = ("site", (19.3, 40, 21), (19.3, 8, 6.5), 44, dict(ratio=.8, sun=(.1, .6, .8))); v["17_roof_of_tower_A"] = ("site", (-13, -10, 44), (4.5, 8.6, 29.0), 40, dict(ratio=.7)); v["18_balconies_and_railings"] = ("site", (-14, -13, 15), (0.5, 0, 13.2), 38, dict(ratio=.8)); v["19_lift_front_and_house_door"] = ("site", (-12, 9.2, 2.0), (0, 8.8, 4.4), 56, dict(ratio=.9, sun=(-.8, -.2, .7)))
    cut = lambda r=.8, **k: dict(fill=1.0, ratio=r, **k); v["20_section_AA"] = ("aa", (27, -75, 14), (27, 8, 12.5), 42, cut(.7)); v["21_section_BB"] = ("bb", (-65, 10, 14), (5.4, 10, 12.5), 34, cut(1.0)); v["22_section_through_block_C"] = ("cc", (49.6, -10, 13), (49.6, 45, 12.5), 44, cut(1.0)); v["23_main_stair_and_lift"] = ("aa", (6, -26, 16), (4.5, 8, 13.5), 40, cut(.9)); v["24_wedding_hall"] = ("hall", (19.3, -30, 14), (19.3, 11, -2.5), 50, cut(.6))
    low = [(x, y, z) for x, y in ((0, 0), (38.55, 0), (0, 20.4), (38.55, 20.4)) for z in (-4, 2)] + [(x, y, z) for x, y in ((41.9, 0), (53.4, 0), (40.3, 56.5), (59, 56.5)) for z in (-3, 2)]; high = [(x, y, 8.6) for x, y in ((-1.8, -1.8), (40.4, -1.8), (-1.8, 19), (40.4, 19), (38.5, 35.3), (59.4, 35.3), (38.5, 49.4), (59.4, 49.4))]
    for n, (k, q) in {30: ("basements_and_car_park", low), 31: ("ground_floor", low), 32: ("mezzanine", low), 33: ("technical_storey", low + high), 34: ("typical_floor", low + high)}.items(): v[f"{n}_{k}"] = (k, *shots.fit(q, 270, 56, 40, ratio=.80), 40, dict(ratio=.80))
    for n, (k, c, x, r) in {40: ("basements_and_car_park", (29.5, 24), 64, .82), 41: ("ground_floor", (19.3, 10), 42, .56), 42: ("mezzanine", (19.3, 10), 42, .56), 43: ("technical_storey", (19.3, 10), 42, .56), 44: ("typical_floor", (5.2, 8.65), 22.5, 1.42), 45: ("roof", (5.2, 8.65), 22.5, 1.42)}.items(): v[f"{n}_{k}_straight"] = (k, (*c, 150), (*c, 0), ("ortho", x), dict(ratio=r))
    e = lambda r, **k: dict(ratio=r, **k); v["50_west_facade_straight"] = ("e", (19.3, -90, 15), (19.3, 0, 15), ("ortho", 46), e(.76, sun=(-.5, -.7, .7))); v["51_east_facade_straight"] = ("e", (19.3, 110, 15), (19.3, 0, 15), ("ortho", 46), e(.76, sun=(.5, .7, .7)))
    v["52_north_facade_straight"] = ("e", (-90, 9.2, 15), (0, 9.2, 15), ("ortho", 34.5), e(1.35, sun=(-.7, -.5, .7))); v["53_south_facade_straight"] = ("e", (130, 9.2, 15), (0, 9.2, 15), ("ortho", 34.5), e(1.35, sun=(.7, -.5, .7)))
    v["54_section_AA_straight"] = ("aa", (29, -90, 12.5), (29, 0, 12.5), ("ortho", 66), e(.64, fill=1.0)); v["55_section_BB_straight"] = ("bb", (-90, 9.2, 12.8), (0, 9.2, 12.8), ("ortho", 40), e(1.35, fill=1.0)); v["56_faces_between_the_towers"] = ("gap", (110, 9.2, 15), (0, 9.2, 15), ("ortho", 34.5), e(1.35, sun=(.7, -.5, .7), fill=.6))
    return v


Z = dict(basements_and_car_park=-1.40, ground_floor=1.50, mezzanine=4.40, technical_storey=6.75, typical_floor=8.60)


def world(kind):
    w = M.build()
    if kind == "site": return w
    if kind == "e": return shots.sub(w, [p for p in w.parts if p.group in ("base A-B", "tower A", "tower B")] + strip(w))
    if kind == "gap": return shots.cut(shots.sub(w, [p for p in w.parts if p.group in ("base A-B", "tower A", "tower B")]), (19.3, 0, 0), (1, 0, 0))
    if kind == "aa": return shots.cut(w, (0, 8.09, 0), (0, -1, 0))
    if kind == "hall": return shots.cut(shots.sub(w, [p for p in w.parts if p.group == "base A-B"]), (0, 6.0, 0), (0, -1, 0))
    if kind == "bb": return shots.cut(w, (5.35, 0, 0), (-1, 0, 0))
    if kind == "cc": return shots.cut(w, (0, 41.0, 0), (0, -1, 0))
    if kind == "roof": return shots.sub(w, [p for p in w.parts if p.group == "tower A"])
    return shots.cut(shots.sub(w, [p for p in w.parts if p.group != "site"]), (0, 0, Z[kind]), (0, 0, 1))


def strip(w):
    """a narrow strip of ground round the building, so that a straight facade shows its ground line"""
    from dataclasses import replace
    keep = S.prism(box(-4, -4, 42.5, 22), -9, .3); return [q for q in (replace(p, solid=p.solid ^ keep) for p in w.parts if p.group == "site" and p.storey == "land") if not q.solid.is_empty()]


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real08.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), model=M)
