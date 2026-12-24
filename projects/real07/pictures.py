"""real07: the clay pictures. python -m projects.real07.pictures [name|all|all:01,05] [width] [samples]"""
import sys
import numpy as np
from shapely.geometry import box
from projects.real07 import model as M, villa as V
from clay import shots

_, SH = M.load(); FR = M.places(SH); A, B = FR["A block"], FR["B block"]


def views():
    at = lambda f, x, y, z: (*(float(v) for v in f.out([(x, y)])[0]), z)
    ring = [(*map(float, p), z) for p in M.plot_ring(SH["site"]) for z in (0,)] + [at(f, x, y, z) for f in (A, B) for x, y, z in ((11, 7, 8.7), (13, 6, 9.6), (-1, -1, 4), (17, 12.5, 6.7), (1.7, 22.6, 3.6))]
    v = {f"0{i}_site_from_{n}": ("site", *shots.fit(ring, az, el, 30), 30) for i, (n, az, el) in enumerate((("southwest", 238, 33), ("southeast", 312, 33), ("northeast", 58, 33), ("northwest", 132, 33)), 1)}
    v["05_site_from_above"] = ("site", (36.2, 28.1, 150), (36.2, 28.1, 0), ("ortho", 80), dict(ratio=.86))
    v["06_site_from_above_with_plants"] = ("plants", (36.2, 28.1, 150), (36.2, 28.1, 0), ("ortho", 80), dict(ratio=.86))
    v["07_site_from_southwest_with_plants"] = ("plants", *v["01_site_from_southwest"][1:4])
    v["08_entrance_front_A"] = ("site", at(A, 8.0, -14.5, 1.7), at(A, 8.2, 0, 3.6), 74); v["09_entrance_front_B"] = ("site", at(B, 8.0, -14.5, 1.7), at(B, 8.2, 0, 3.6), 74)
    v["10_garden_front_A"] = ("site", at(A, 9.6, 31, 1.7), at(A, 9.8, 12, 3.4), 58); v["11_garden_front_B"] = ("site", at(B, 9.6, 31, 1.7), at(B, 9.8, 12, 3.4), 58); [v.update({k: (*v[k], dict(fill=.6))}) for k in ("10_garden_front_A", "11_garden_front_B")]            # these fronts look north-east, away from the sun
    v["12_garage_side_A"] = ("site", at(A, -15, 3, 1.7), at(A, 0, 7.0, 3.2), 72); v["13_kitchen_side_B"] = ("site", at(B, 32, 5, 1.7), at(B, 16, 7.0, 3.6), 66)
    v["14_porch"] = ("site", at(A, 14.8, -8.2, 2.3), at(A, 10.4, 0, 2.3), 52)
    v["15_terrace_pool_gazebo"] = ("site", at(A, 24.5, 29.5, 7.0), at(A, 8.8, 15.2, 1.6), 52, dict(fill=.5))
    v["16_balcony"] = ("site", at(A, 18.8, 23.2, 6.4), at(A, 11.2, 13.2, 4.3), 42, dict(fill=.6))
    v["17_garage_roof_and_laundry_door"] = ("site", at(A, -6.0, 19.5, 6.5), at(A, 4.6, 6.0, 2.4), 48)
    v["18_eaves"] = ("site", at(A, 21.0, 19.0, 3.0), at(A, 16.0, 12.0, 5.9), 40, dict(fill=.6))
    cut = dict(fill=1.1)
    v["20_section_AA"] = ("aa", (8, -16, 5.0), (8, 6, 3.7), 52, cut); v["21_section_BB"] = ("bb", (-13, 9.5, 5.2), (12, 9.5, 2.6), 62, cut)
    v["22_stair"] = ("aa", (6.6, -4.6, 4.6), (9.2, 5, 2.9), 60, cut)
    v["30_ground_floor"] = ("f0", (8, -5.5, 24), (8, 6.6, .5), 46, dict(ratio=.8)); v["31_first_floor"] = ("f1", (10.6, -5.5, 25), (9.6, 6.6, 3.5), 40, dict(ratio=.8)); v["32_roofs"] = ("f2", (24, -12, 24), (8.6, 7.2, 5), 40, dict(ratio=.8))
    o = dict(ratio=.98)
    v["40_ground_floor_straight"] = ("f0", (8, 11, 60), (8, 11, 0), ("ortho", 30), o); v["41_first_floor_straight"] = ("f1", (8, 11, 60), (8, 11, 0), ("ortho", 30), o); v["42_roof_straight"] = ("f2", (8, 11, 60), (8, 11, 0), ("ortho", 30), o)
    v["43_south_facade_straight"] = ("e", (7.6, 70, 4.6), (7.6, 0, 4.6), ("ortho", 25), dict(ratio=.48, sun=(.55, .7, .7))); v["44_north_facade_straight"] = ("e", (7.6, -70, 4.6), (7.6, 0, 4.6), ("ortho", 25), dict(ratio=.48, sun=(-.55, -.7, .7)))
    v["45_west_facade_straight"] = ("e", (-70, 11, 4.4), (0, 11, 4.4), ("ortho", 32), dict(ratio=.38, sun=(-.7, .5, .7))); v["46_east_facade_straight"] = ("e", (80, 11, 4.4), (0, 11, 4.4), ("ortho", 32), dict(ratio=.38, sun=(.7, -.5, .7)))
    v["47_section_AA_straight"] = ("aa", (8, -70, 4.4), (8, 0, 4.4), ("ortho", 22), dict(ratio=.5, fill=1.1)); v["48_section_BB_straight"] = ("bb", (-70, 10.5, 3.6), (12, 10.5, 3.6), ("ortho", 28), dict(ratio=.44, fill=1.1))
    return v


def world(kind):
    """site: without plants and water (both are in the .blend and .glb): they hide the walls and the pool"""
    if kind in ("site", "plants"):
        w = M.build(); w.parts = [p for p in w.parts if p.kind not in (("water",) if kind == "plants" else ("water", "plant"))]; return w
    v = M.villa(SH); w = shots.sub(v, [p for p in v.parts if p.kind != "water"])
    from clay import solid as S
    if kind in ("e", "aa", "bb"):                              # the garden round the villa: ground line of the facades, earth of the sections
        low = S.union([p.solid for p in w.parts if p.solid.bounding_box()[2] < 0]); hole = S.prism(V.POOL.buffer(.20, join_style=2), -1.75, 1)
        w.add("earth", S.prism(box(-14, -14, 30, 34) - V.FOOT["ground"] - box(5.8, 11.7, 15.7, 14.4), M.BASE, 0) + S.prism(V.FOOT["ground"] | box(5.8, 11.7, 15.7, 14.4), M.BASE, -.001) - low - hole, kind="ground")
    if kind == "e":
        return w
    if kind[0] == "f":
        return shots.cut(w, (0, 0, (2.25, 5.25, 99)[int(kind[1])]), (0, 0, 1))
    if kind == "aa":
        return shots.cut(w, (0, M.CUT_AA, 0), (0, -1, 0))
    from dataclasses import replace
    xa, xb, y = M.CUT_BB; keep = S.prism(box(xa, y, 60, 60) | box(xb, -60, 60, y), -9, 30)
    w.parts = [replace(p, solid=p.solid ^ keep) for p in w.parts]; w.parts = [p for p in w.parts if not p.solid.is_empty() and p.name != "chimney main"]      # only a slice of its cap would be left, floating
    return w


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    shots.gallery(a[0], views(), world, "projects.real07.pictures", M.OUT + "/clay", *(a[1:] or (2400, 16)), model=M)
