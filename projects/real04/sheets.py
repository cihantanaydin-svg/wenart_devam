"""real04: clean pictures of the final sheets, straight from the DWG. python -m projects.real04.sheets"""
import os
from projects.real04 import model as M, house as H
from clay import look


def main(px=3400):
    d, site = M.load(); out = M.OUT + "/drawing"; os.makedirs(out, exist_ok=True)
    s = (716200, 4488300)
    box = lambda x0, y0, x1, y1: (s[0] + 100 * x0, s[1] + 100 * y0, s[0] + 100 * x1, s[1] + 100 * y1)
    jobs = {"site_plan": box(-4, -6, 49, 42), "site_plan_NW": box(-3, 17, 23, 41), "site_plan_NE": box(20, 17, 46, 41),
            "site_plan_SW": box(-3, -4, 23, 20), "site_plan_SE": box(20, -4, 46, 20),
            "basement_plan": (725270, 4491400, 726960, 4492800), "ground_floor_plan": (723130, 4489820, 724820, 4491230),
            "attic_plan": (724070, 4487780, 725760, 4489190), "section": (723900, 4486300, 726260, 4487620)}
    for n, b in jobs.items():
        look.view(d, b, f"{out}/{n}.png", px=px if n == "site_plan" else 2200, grid=False, w=2, margin=0)
        print(" ", n)


if __name__ == "__main__":
    main()
