"""real13: the clay pictures. python -m projects.real13.pictures [name|all|all:01,05] [width] [samples]"""
import sys
import numpy as np
from shapely.geometry import box
from projects.real13 import model as M
from clay import shots, solid as S


def views():
    ring = [(-8.6, 3, 0), (22, 3, 0), (23, -5.5, 0), (16, -16.1, -1.6), (-8.6, -12.8, -1.5), (-2.5, -3.2, 14.2), (.3, 0, 14.9), (16.9, 0, 14.2), (16.9, -9.8, 14.2), (-2.5, -9.8, 14.2), (7.2, -5, 16.4)]
    v = {f"0{i}_site_from_{n}": ("site", *shots.fit(ring, az, el, 30, ratio=.72), 30, dict(ratio=.72)) for i, (n, az, el) in enumerate((("road_corner_south_east", 312, 28), ("10m_road_south_west", 232, 30), ("neighbour_north_west", 130, 32), ("25m_road_north_east", 42, 30)), 1)}
    v["05_site_from_above"] = ("site", (7.5, -9.0, 120), (7.5, -9.0, 0), ("ortho", 42), dict(ratio=.86))
    v["06_east_front_25m_road"] = ("site", (45, -6.5, 1.7), (16.3, -4.8, 7.0), 40, dict(ratio=1.0, sun=(.7, -.4, .7))); v["07_south_front_10m_road"] = ("site", (7.5, -38, .3), (7.2, -9.2, 6.6), 42, dict(ratio=.86)); v["08_entrance_front_north"] = ("site", (9.0, 27, 1.6), (7.2, 0, 7.2), 46, dict(ratio=.86, sun=(.35, .75, .7), fill=.3))
    v["09_west_front_yard"] = ("site", (-30, -9, 1.0), (-1, -5.0, 5.6), 42, dict(ratio=1.0, sun=(-.7, -.4, .7))); v["10_corner_at_eye_level"] = ("site", (31, -24, 1.6), (10.5, -6.5, 6.8), 46, dict(ratio=.86))
    v["11_shop_front_and_steps"] = ("site", (22.8, -6.6, 2.0), (16.0, -3.6, .3), 66, dict(ratio=.62)); v["12_entrance_and_canopy"] = ("site", (14.6, 2.55, 1.15), (9.6, .1, 1.1), 76, dict(ratio=.7, sun=(.4, .7, .7), fill=.4)); v["13_ramp_and_car_lift"] = ("site", (-7.4, -19.0, 2.9), (-6.0, -4.0, -2.0), 58, dict(ratio=.8))
    v["14_roof_and_terraces_south"] = ("site", (14.5, -27, 27), (7.2, -5.2, 13.9), 34); v["15_roof_from_north_east"] = ("site", (28, 13, 27), (7.6, -4.6, 13.9), 34, dict(sun=(.5, .4, .8))); v["16_balconies_and_tall_frames"] = ("site", (-7.5, -23, 6.5), (4.0, -9, 7.4), 44, dict(ratio=.9))
    cut = dict(fill=1.0, ratio=.8); v["20_section_AA"] = ("aa", (6.4, -36, 7.5), (6.4, -1, 4.9), 46, dict(fill=1.0, ratio=.9)); v["21_section_BB"] = ("bb", (42, -5.0, 7.5), (5.3, -5.0, 4.8), 40, dict(fill=1.0, ratio=.95)); v["22_main_stair"] = ("stair", (17.5, -14.5, 8.5), (9, -1.6, 6.2), 44, cut)
    f = dict(ratio=.72)
    for n, (k, z, x) in {30: ("basement_3", B3_, 5.0), 31: ("basement_2", -3.0, 5.0), 32: ("shop_floor", -.5, 6.6), 33: ("ground_floor", 2.5, 7.2), 34: ("third_floor", 10.6, 7.2), 35: ("attic", 13.3, 7.2)}.items():
        v[f"{n}_{k}"] = (k, (x, -19.5, z + 21), (x, -5.4, z + .2), 52, f); v[f"{n + 10}_{k}_straight"] = (k, (x, -4.9, 80), (x, -4.9, 0), ("ortho", 25), dict(ratio=.6))
    v["46_roof_straight"] = ("roof", (7.2, -4.9, 80), (7.2, -4.9, 0), ("ortho", 25), dict(ratio=.6))
    e = lambda **k: dict(ratio=1.0, **k); zc = 6.6
    v["50_east_facade_straight"] = ("e", (80, -4.9, zc), (0, -4.9, zc), ("ortho", 20), e(sun=(.7, -.5, .7))); v["51_south_facade_straight"] = ("e", (7.2, -80, zc), (7.2, 0, zc), ("ortho", 22), e(sun=(-.5, -.7, .7)))
    v["52_north_facade_straight"] = ("e", (7.2, 80, zc), (7.2, 0, zc), ("ortho", 22), e(sun=(.5, .7, .7))); v["53_west_facade_straight"] = ("e", (-80, -4.9, zc), (0, -4.9, zc), ("ortho", 20), e(sun=(-.7, -.5, .7)))
    v["54_section_AA_straight"] = ("aa", (6.4, -80, 4.8), (6.4, 0, 4.8), ("ortho", 25), dict(ratio=.96, fill=1.0)); v["55_section_BB_straight"] = ("bb", (80, -5.6, 4.8), (0, -5.6, 4.8), ("ortho", 24), dict(ratio=.98, fill=1.0))
    return v


B3_ = -5.5


def world(kind):
    w = M.build()
    if kind == "site":
        return w
    if kind == "e":
        return shots.sub(w, [p for p in w.parts if p.group != "site"] + cut_ring(w))
    if kind == "aa":
        return shots.cut(w, (0, M.CUT_AA, 0), (0, -1, 0))
    if kind == "bb":
        return shots.cut(w, (M.CUT_BB, 0, 0), (1, 0, 0))
    if kind == "stair":
        return shots.cut(w, (0, -2.1, 0), (0, -1, 0))
    b = shots.sub(w, [p for p in w.parts if p.group != "site"])
    if kind == "roof":
        return b
    return shots.cut(b, (0, 0, {"basement_3": -4.2, "basement_2": -1.6, "shop_floor": 1.0, "ground_floor": 3.9, "third_floor": 12.0, "attic": 14.6}[kind]), (0, 0, 1))


def cut_ring(w):
    """a narrow strip of ground round the building, so that a straight facade shows its ground line"""
    from dataclasses import replace
    keep = S.prism(box(-5.7, -10.0, 17.5, .9), -9, 20); return [q for q in (replace(p, solid=p.solid ^ keep) for p in w.parts if p.group == "site") if not q.solid.is_empty()]


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real13.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), model=M)
