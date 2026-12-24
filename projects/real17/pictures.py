"""real17: the clay pictures. python -m projects.real17.pictures [name|all|all:01,05] [width] [samples]"""
import sys
import numpy as np
from shapely.geometry import box
from projects.real17 import model as M
from clay import shots, solid as S

C = np.array([5.6, -8.0])


def views():
    ring = [(x, y, z) for x, y, z in ((-5, .1, -1.3), (15.7, .1, .5), (16.3, -18, 0), (-2.5, -17.8, -1.8), (-5, -15.2, -1.8), (5.5, -3.1, 16), (9.4, -9.4, 16), (-1.5, 0, 13.6), (14.6, -14.4, 13), (-1.5, -14.3, 13.5), (6.4, 0, 15.7))]
    v = {f"0{i}_site_from_{n}": ("site", *shots.fit(ring, az, el, 30, ratio=.72), 30, dict(ratio=.72)) for i, (n, az, el) in enumerate((("street_corner", 228, 30), ("3023_sokak_back", 312, 30), ("back_garden", 48, 30), ("front_street_neighbour_side", 140, 30)), 1)}
    v["05_site_from_above"] = ("site", (4.2, -10.5, 120), (4.2, -10.5, 0), ("ortho", 38), dict(ratio=.86))
    v["06_front_halil_fahri_orman_cad"] = ("site", (-24, -7.2, .3), (0, -7.2, 5.9), 48, dict(ratio=.8, sun=(-.75, -.35, .75))); v["07_side_3023_sokak"] = ("site", (6.4, -40, .7), (6.4, -13, 6.0), 40, dict(ratio=.8)); v["08_back_garden_front"] = ("back", (36, -6.6, 2.0), (13, -6.8, 6.3), 44, dict(ratio=.8, fill=.5))
    v["09_street_corner_eye_level"] = ("site", (-15.5, -27, -.2), (4, -9, 5.6), 52, dict(ratio=.8)); v["10_shop_entrances"] = ("site", (-8.5, -9.6, .6), (0, -7.6, 1.2), 62, dict(ratio=.6))
    v["11_main_entrance_and_exits"] = ("back", (21.5, -6.0, 2.0), (12.8, -6.0, 1.6), 66, dict(ratio=.6, fill=.6)); v["12_terraces_and_dormers"] = ("site", (-11.5, -21.5, 24), (4.5, -7.5, 13.4), 38); v["13_corner_terrace"] = ("site", (-5.2, -20.6, 18.6), (2.0, -11.8, 13.4), 34)
    v["14_roof_from_back"] = ("site", (24, 6, 25), (7, -6.5, 13.6), 36, dict(fill=.3)); v["15_balconies_and_french_windows"] = ("site", (-10.5, -17.5, 7.0), (0, -9.8, 6.6), 52, dict(ratio=.8))
    cut = dict(fill=1.0, ratio=.8)
    v["20_section_AA"] = ("aa", (6.6, -40, 7.5), (6.6, -10, 6.0), 38, cut); v["21_section_BB"] = ("bb", (40, -7.0, 7.5), (8.3, -7.0, 6.0), 40, cut); v["22_stair_and_lift"] = ("stair", (22, -14.5, 9), (8, -7, 5.2), 42, cut)
    f = dict(ratio=.8)
    for n, k in ((30, "basement"), (31, "ground_floor"), (32, "first_floor"), (33, "third_floor"), (34, "attic")):
        z = dict(basement=-2.8, ground_floor=.2, first_floor=3.5, third_floor=9.5, attic=12.5)[k]; v[f"{n}_{k}"] = (k, (5.0, -21.0, z + 21), (6.5, -7.0, z + .2), 42, f); v[f"{n + 10}_{k}_straight"] = (k, (6.6, -7.0, 80), (6.6, -7.0, 0), ("ortho", 20 if n > 30 else 19), dict(ratio=.82))
    v["45_roof_straight"] = ("roof", (6.6, -7.0, 80), (6.6, -7.0, 0), ("ortho", 20), dict(ratio=.82))
    e = lambda **k: dict(ratio=1.0, **k)
    v["46_front_facade_straight"] = ("e", (-80, -7.0, 7.4), (0, -7.0, 7.4), ("ortho", 21), e(sun=(-.7, -.5, .7))); v["47_side_facade_straight"] = ("e", (6.6, -80, 7.4), (6.6, 0, 7.4), ("ortho", 21), e(sun=(-.5, -.7, .7))); v["48_back_facade_straight"] = ("e", (80, -7.0, 7.4), (0, -7.0, 7.4), ("ortho", 21), e(sun=(.7, .5, .7)))
    v["49_neighbour_side_straight"] = ("e", (6.6, 80, 7.4), (6.6, 0, 7.4), ("ortho", 21), e(sun=(.5, .7, .7)))
    v["50_section_AA_straight"] = ("aa", (6.6, -80, 6.2), (6.6, 0, 6.2), ("ortho", 22), e(fill=1.0)); v["51_section_BB_straight"] = ("bb", (80, -7.0, 6.2), (0, -7.0, 6.2), ("ortho", 22), e(fill=1.0))
    return v


def world(kind):
    w = M.build()
    if kind in ("site", "back"):
        return w
    if kind == "e":
        return shots.sub(w, [p for p in w.parts if p.group != "site"] + [p for p in cut_ring(w)])
    if kind == "aa":
        return shots.cut(w, (0, M.CUT_AA, 0), (0, -1, 0))
    if kind == "bb":
        return shots.cut(w, (M.CUT_BB, 0, 0), (1, 0, 0))
    if kind == "stair":
        return shots.cut(shots.cut(w, (9.19, 0, 0), (1, 0, 0)), (0, -9.21, 0), (0, -1, 0))
    b = shots.sub(w, [p for p in w.parts if p.group != "site"])
    if kind == "roof":
        return b
    return shots.cut(b, (0, 0, {"basement": -.80, "ground_floor": 2.35, "first_floor": 5.60, "third_floor": 11.60, "attic": 14.0}[kind]), (0, 0, 1))


def cut_ring(w):
    """a narrow strip of ground round the building, so that a straight facade shows its ground line"""
    from dataclasses import replace
    keep = S.prism(box(-1.6, -14.6, 14.8, .06), -9, 20); return [q for q in (replace(p, solid=p.solid ^ keep) for p in w.parts if p.group == "site") if not q.solid.is_empty()]


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real17.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), model=M)
