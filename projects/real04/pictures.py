"""real04: the clay pictures. python -m projects.real04.pictures [name|all] [width] [samples]"""
import sys, os
import numpy as np
from projects.real04 import model as M, house as H
from clay import shots



def views():
    d, site = M.load(); f = M.blocks(site)
    lo, up = f["lower block"], f["upper block"]
    L = lambda fr, x, y, z: (*fr.out([(x, y)])[0], z)          # a point in a block's own frame, absolute level
    c = H.L / 2
    p = [tuple(q) for q in site.pts("2F894")[:4]]; ring, on_edge, land = M.edge_levels(site)
    hold = [(*q, on_edge(*q)) for q in p] + [L(f, x, y, z + H.EAVES) for f, z in ((lo, M.LOW), (up, M.MID)) for x in (0, H.L) for y in (0, H.D)]
    hold += [L(f, x, y, z + H.BREAK) for f, z in ((lo, M.LOW), (up, M.MID)) for x in (1.5, H.L - 1.5) for y in (1.7, H.D - 1.7)]        # what the corner views must hold
    v = {f"0{i}_site_from_{n}": ("site", *shots.fit(hold, az, 30, 30), 30) for i, (n, az) in
         enumerate((("southwest", 225), ("southeast", 315), ("northeast", 45), ("northwest", 135)), 1)}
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
    for i, n in enumerate(("basement", "ground_floor", "attic", "roof")):                  # straight from above, to lay beside the plan sheets
        v[f"3{i}_{n}_straight_from_above"] = (f"f{i}", (c, 6, 60), (c, 6, 0), ("ortho", 18.5))
    v["34_section_straight"] = ("h_cut", (c, -30, 4.6), (c, 6, 4.6), ("ortho", 19))
    v["35_garden_front_straight"] = ("f3", (c, -30, 4.6), (c, 6, 4.6), ("ortho", 19))
    v["36_entrance_front_straight"] = ("f3", (c, 40, 4.6), (c, 6, 4.6), ("ortho", 19))
    v["37_pool_side_straight"] = ("f3", (45, 6, 4.6), (c, 6, 4.6), ("ortho", 19))
    return v, lo


def world(kind, lo):
    if kind.startswith("f"):
        h = H.build(M.load()[0]); z = (1.40, H.GF + 1.40, H.AF + 1.30, 99)[int(kind[1])]
        return shots.cut(h, (0, 0, z), (0, 0, 1))
    if kind == "h_cut":
        return shots.cut(H.build(M.load()[0]), (0, 5.98, 0), (0, -1, 0))
    w = M.build()
    n = lo.out([(0, 1)])[0] - lo.out([(0, 0)])[0]; e = lo.out([(1, 0)])[0] - lo.out([(0, 0)])[0]
    skip = ("water",)                                          # empty basins: with water 12 cm below the deck the pools vanish from above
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
    shots.picture(world(kind, lo), f"{out}/{name}.png", eye, target, fov if not o else 30, o, (width, int(width * ratio)), int(samples), fill=1.1 if "cut" in kind else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
