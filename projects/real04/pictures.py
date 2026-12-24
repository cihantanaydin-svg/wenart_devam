"""real04: the clay pictures. python -m projects.real04.pictures [name|all] [width] [samples]"""
import sys, os
import numpy as np
from projects.real04 import model as M, house as H
from clay import shots

B = (0, 0, 38, 43, 37.5, 53)                                   # what the corner views look at
F = {k: None for k in ("lower block", "upper block")}


def views():
    d, site = M.load(); f = M.blocks(site)
    lo, up = f["lower block"], f["upper block"]
    L = lambda fr, x, y, z: (*fr.out([(x, y)])[0], z)          # a point in a block's own frame, absolute level
    c = H.L / 2
    v = {f"0{i}_site_from_{n}": ("site", *shots.corner(B, az, 30, 1.32, 34)[:2], 34) for i, (n, az) in
         enumerate((("southwest", 225), ("southeast", 135), ("northeast", 45), ("northwest", 315)), 1)}
    v["05_site_from_above"] = ("site", (21.6, 18.9, 150), (21.6, 18.9, 40), ("ortho", 47))
    v["06_garden_front_lower_block"] = ("site", L(lo, c, -15, 42.6), L(lo, c, 0, 44.2), 58)
    v["07_garden_front_upper_block_lower_block_hidden"] = ("no lower", L(up, c, -16, 44.7), L(up, c, 0, 47.0), 58)
    v["08_entrance_front_lower_block_upper_block_hidden"] = ("no upper", L(lo, c, 28, 44.7), L(lo, c, 12, 46.0), 58)
    v["09_entrance_front_upper_block"] = ("site", L(up, c, 27, 47.6), L(up, c, 12, 49.0), 62)
    v["10_street_front"] = ("site", (23.5, -9.0, 45.0), (21.8, 8.0, 47.2), 88)
    v["11_from_the_site_entrance"] = ("site", (45.5, 1.5, 48.2), (28.0, 14.0, 46.0), 66)
    v["12_garden_stairs_north_side"] = ("site", (6.0, 47.0, 45.5), (18.5, 28.0, 43.0), 66)
    v["13_court_and_pergola"] = ("site", (22.6, 11.6, 44.7), (15.6, 30.0, 43.9), 70)
    v["14_pool_and_deck"] = ("site", L(lo, 19.6, -7.0, 44.6), L(lo, 16.2, 6.5, 41.4), 60)
    v["15_attic_terrace"] = ("site", L(lo, 21.5, 15.5, 51.0), L(lo, 13.6, 7.5, 47.0), 42)
    n1 = lo.out([(0, 6.0), (0, 5.0)]); n = n1[0] - n1[1]
    v["16_cut_as_the_section_sheet"] = ("cut_a", L(lo, c, -17, 45.5), L(lo, c, 6, 44.4), 52)
    v["17_cut_along_the_slope"] = ("cut_b", L(lo, 42, 16.5, 49.0), L(lo, 6.2, 16.5, 44.8), 56)
    v["20_basement"] = ("f0", (c, -4.5, 20.5), (c, 5.6, 0), 46)
    v["21_ground_floor"] = ("f1", (c, -4.5, 23.5), (c, 5.6, 3), 46)
    v["22_attic"] = ("f2", (c, -4.5, 26.6), (c, 5.6, 6), 46)
    v["23_roof"] = ("f3", (c, -4.5, 29.8), (c, 5.6, 8), 46)
    return v, lo


def world(kind, lo):
    if kind.startswith("f"):
        h = H.build(M.load()[0]); z = (1.40, H.GF + 1.40, H.AF + 1.30, 99)[int(kind[1])]
        return shots.cut(h, (0, 0, z), (0, 0, 1))
    w = M.build()
    n = lo.out([(0, 1)])[0] - lo.out([(0, 0)])[0]; e = lo.out([(1, 0)])[0] - lo.out([(0, 0)])[0]
    skip = ("water",)                                          # basins stay empty so that the pools read as pools
    if kind == "cut_a":                                        # like the section sheet: across both villas, looking from the garden
        return shots.cut(w, (*lo.out([(0, 5.98)])[0], 0), (*(-n), 0), skip)
    if kind == "cut_b":                                        # along the slope through one villa of each block
        return shots.cut(w, (*lo.out([(6.2, 0)])[0], 0), (*e, 0), skip)
    if kind.startswith("no "):                                 # the blocks stand 6.6 m apart: the other one is taken away for a front view
        w.parts = [p for p in w.parts if not p.group.startswith(kind[3:])]
    w.parts = [p for p in w.parts if p.kind not in skip]
    return w


def main(name="all", width=2200, samples=40):
    out = M.OUT + "/clay"; os.makedirs(out, exist_ok=True); v, lo = views()
    if name == "all" or name.startswith("all:"):
        ks = [k for k in v if name == "all" or any(k.startswith(q) for q in name[4:].split(","))]
        return shots.run(ks, "projects.real04.pictures", (width, samples), at_once=3)
    kind, eye, target, fov = v[name]; width = int(width)
    o = fov[1] if isinstance(fov, tuple) else None
    ratio = 0.82 if o else 0.72 if kind.startswith("f") else 0.62
    shots.picture(world(kind, lo), f"{out}/{name}.png", eye, target, fov if not o else 30, o, (width, int(width * ratio)), int(samples))


if __name__ == "__main__":
    main(*sys.argv[1:])
