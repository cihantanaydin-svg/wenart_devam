"""real12: the clay pictures. python -m projects.real12.pictures [name|all|all:01,05] [width] [samples]"""
import sys
import numpy as np
from shapely.geometry import box
from projects.real12 import model as M
from clay import shots, solid as S


def views():
    ring = [(-6, -8, -1), (56, -8, -1), (56, 70, 0), (-6, 70, 0), (8, 17, 20.5), (42, 17, 20.5), (8, 54, 20.5), (42, 54, 20.5)]; e = lambda r, **k: dict(ratio=r, **k)
    v = {f"0{i}_site_from_{n}": ("site", *shots.fit(ring, az, el, 30, ratio=.72), 30, e(.72, sun=sun)) for i, (n, az, el, sun) in enumerate((("south_west", 235, 30, (-.75, -.45, .7)), ("south_east", 305, 30, (.35, -.8, .7)), ("north_east", 48, 32, (.7, .5, .8)), ("north_west", 132, 32, (-.55, .6, .8))), 1)}
    v["05_site_from_above"] = ("site", (25.1, 32.5, 160), (25.1, 32.5, 0), ("ortho", 74), e(1.24)); v["06_south_front_from_the_road"] = ("site", (25.1, -30, .6), (25.1, 17, 9.5), 48, e(.7)); v["07_north_front_from_the_road"] = ("site", (25.1, 96, 1.7), (25.1, 53, 9.0), 46, e(.7, sun=(-.4, .8, .7)))
    v["08_west_side"] = ("site", (-34, 34, 8), (8, 34, 8.6), 58, e(.55, sun=(-.8, -.2, .7))); v["09_east_side"] = ("site", (84, 34, 8), (42, 34, 8.6), 58, e(.55, sun=(.8, .2, .7)))
    v["10_entrance_court_between_the_towers"] = ("site", (25.1, .5, 1.2), (25.1, 21, 3.6), 62, e(.7, sun=(-.3, -.8, .7))); v["11_steps_and_ramp"] = ("site", (21.5, 6.5, 2.6), (27, 17, -.4), 58, e(.65)); v["12_court_from_above"] = ("site", (25.1, 2, 36), (25.1, 33, 8.5), 42, e(.9, sun=(.1, -.6, .9)))
    v["13_vaults_and_roof_terrace"] = ("site", (4, 78, 34), (22, 42, 16.5), 46, e(.7, sun=(-.7, .3, .7))); v["14_north_glass_and_gallery"] = ("site", (14, 66, 1.7), (24, 52, 3.2), 62, e(.62, sun=(-.4, .8, .7))); v["15_escape_house_and_light_well"] = ("site", (-1.2, 42, 4.2), (4.5, 51, .5), 58, e(.75, sun=(-.8, -.3, .8)))
    v["16_car_lift_and_garden"] = ("site", (48.6, -2, 5.5), (43.2, 13, -.8), 56, e(.75, sun=(.5, -.7, .7))); v["17_sun_breakers_and_windows"] = ("site", (-2.0, 12, 11), (8.4, 28, 11.2), 48, e(.8, sun=(-.8, -.4, .6)))
    cut = lambda r=.7, **k: dict(fill=1.0, ratio=r, **k); v["20_section_AA_looking_west"] = ("aa", (90, 30, 8), (19.4, 30, 5.2), 44, cut(.56)); v["21_section_BB_looking_north"] = ("bb", (25.1, -46, 8), (25.1, 18, 5.0), 46, cut(.7)); v["22_section_through_the_middle"] = ("mid", (25.1 + 72, 30, 9), (25.1, 30, 5.0), 44, cut(.56))
    v["23_stairs_in_the_middle"] = ("stairs", (31, 14, 14), (19.4, 35, 5.6), 46, cut(.9)); v["24_tower_with_fire_stair_and_lifts"] = ("bb", (14.4, -10, 9.5), (14.4, 18, 5.0), 56, cut(1.1)); v["25_store_two_storeys_high"] = ("store", (24, 6, 5), (25.1, 40, -5.0), 60, cut(.6))
    low = [(x, y, z) for x, y in ((1.5, 5), (47, 6), (1.5, 55), (49, 53)) for z in (-8, 0)]; mid = [(x, y, z) for x, y in ((8, 17), (42, 17), (8, 54.5), (42, 54.5)) for z in (0, 9)]
    for n, (k, q) in {30: ("second_basement", low), 31: ("first_basement", low), 32: ("ground_floor", low + mid), 33: ("mezzanine", mid), 34: ("technical_floor", mid), 35: ("office_floor", mid), 36: ("roof_storey", mid)}.items(): v[f"{n}_{k}"] = (k, *shots.fit(q, 262, 56, 40, ratio=.80), 40, dict(ratio=.80))
    for n, (k, c, x, r) in {40: ("second_basement", (25.1, 30), 52, 1.06), 41: ("first_basement", (25.1, 30), 52, 1.06), 42: ("ground_floor", (25.1, 30), 52, 1.06), 43: ("mezzanine", (25.1, 34.8), 37, 1.06), 44: ("technical_floor", (25.1, 34.8), 37, 1.06), 45: ("office_floor", (25.1, 35.7), 37, 1.08), 46: ("roof_storey", (25.1, 35.7), 37, 1.08), 47: ("roof", (25.1, 35.7), 37, 1.08)}.items(): v[f"{n}_{k}_straight"] = (k, (*c, 160), (*c, 0), ("ortho", x), dict(ratio=r))
    v["50_south_facade_straight"] = ("e", (25.1, -90, 9.5), (25.1, 17, 9.5), ("ortho", 46), e(.55, sun=(-.5, -.8, .7))); v["51_east_facade_straight"] = ("e", (140, 35.5, 9.5), (42, 35.5, 9.5), ("ortho", 46), e(.55, sun=(.8, -.5, .7))); v["52_north_facade_straight"] = ("en", (25.1, 170, 9.5), (25.1, 54, 9.5), ("ortho", 46), e(.55, sun=(.5, .8, .7))); v["53_west_facade_straight"] = ("e", (-90, 35.5, 9.5), (8, 35.5, 9.5), ("ortho", 46), e(.55, sun=(-.8, .5, .7)))
    v["54_section_AA_straight"] = ("aa", (140, 29.5, 5.0), (19.4, 29.5, 5.0), ("ortho", 56), e(.60, fill=1.0)); v["55_section_BB_straight"] = ("bb", (25.1, -90, 5.0), (25.1, 18, 5.0), ("ortho", 54), e(.62, fill=1.0))
    return v


Z = dict(second_basement=-6.2, first_basement=-2.2, ground_floor=1.40, mezzanine=4.40, technical_floor=6.60, office_floor=8.90, roof_storey=17.95)


def world(kind):
    w = M.build(); B = shots.sub(w, [p for p in w.parts if p.group != "site"])
    if kind == "site": return w
    if kind in ("e", "en"): return shots.sub(w, above_ground([p for p in w.parts if "escape" not in p.name and "light well" not in p.name and p.name not in ("garden walls", "neighbour plots", "roads", "pavements")], kind == "en"))          # as the facades: without the two small houses in front
    if kind == "aa": return shots.cut(w, (19.4, 0, 0), (1, 0, 0))
    if kind == "mid": return shots.cut(w, (25.1, 0, 0), (1, 0, 0))
    if kind == "bb": return shots.cut(w, (0, 18.05, 0), (0, -1, 0))
    if kind == "stairs": return shots.cut(shots.cut(B, (20.7, 0, 0), (1, 0, 0)), (0, 23, 0), (0, -1, 0))
    if kind == "store": return shots.cut(shots.cut(B, (0, 27.5, 0), (0, -1, 0)), (0, 0, -.33), (0, 0, 1))
    if kind == "roof": return B
    if kind in ("second_basement", "first_basement"): return shots.cut(B, (0, 0, Z[kind]), (0, 0, 1))
    if kind == "ground_floor": return shots.cut(w, (0, 0, Z[kind]), (0, 0, 1))
    return shots.cut(B, (0, 0, Z[kind]), (0, 0, 1))


def above_ground(parts, flat=False):
    """everything down to 25 cm under the finished level of the plot: a straight facade shows its ground line and nothing of the basements. flat: seen from the north, where the plot falls away behind"""
    from dataclasses import replace
    from projects.real12.ground import Z as level
    low = S.tin(box(-20, -20, 70, 85), lambda x, y: (0 if flat else level(x, y)) - .25, -20, step=1.6); return [q for q in (replace(p, solid=p.solid - low) for p in parts) if not q.solid.is_empty()]


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real12.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), at_once=2, model=M)
