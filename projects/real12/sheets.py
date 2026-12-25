"""real12: clean pictures of the sheets, from the block drawings (they carry the numbers and names). python -m projects.real12.sheets"""
from projects.real12 import model as M
from clay import look

LOW, UP = (-1, -1, 52, 58), (6.5, 15.5, 43.5, 56)
CUTS = {"b2": ("second_basement_plan", LOW, dict(south=(0, 3, 50, 23), middle=(0, 21, 50, 41), north=(0, 38, 50, 57), stairs_and_lifts=(7, 16, 22, 23))),
        "b1": ("first_basement_plan", LOW, dict(south=(0, 3, 50, 23), middle=(0, 21, 50, 41), north=(0, 38, 50, 57), store_and_stairs=(14, 26, 36, 52))),
        "ground": ("ground_floor_plan_with_the_plot", (-4, -7, 55, 73), dict(south_garden=(-2, -5, 52, 19), entrance=(17, 9, 34, 24), middle=(6, 18, 44, 40), north=(-1, 36, 52, 57), north_forecourt=(-2, 50, 53, 71), escape_house=(-.5, 48, 6, 56), car_lift=(40, 3, 50, 15))),
        "mezz": ("mezzanine_plan", UP, dict(south=(7, 16, 43, 34), north=(7, 32, 43, 55), WC=(33, 27, 43, 41))), "tech": ("technical_floor_plan", UP, dict(south=(7, 16, 43, 34), north=(7, 32, 43, 55))),
        "f1": ("office_floor_plan", UP, dict(south=(7, 16, 43, 34), north=(7, 32, 43, 55), tower=(7, 16, 21.5, 23), north_corner=(7, 45, 21, 55))), "attic": ("roof_storey_plan", UP, dict(terraces=(7, 34, 43, 55))), "roof": ("roof_plan", UP, {}),
        "aa": ("section_A_A", (3, -11, 56, 21.5), dict(base=(4, -10.6, 40, 1.5), stairs=(28, -.5, 46, 17), top=(14, 13, 56, 21.5), north=(40, -9.5, 56, 9))), "bb": ("section_B_B", (1, -11, 49, 21.5), dict(west_tower=(1.5, -10.8, 21, 9), east_tower=(29, -10.8, 48, 9), top=(6, 8, 44, 21.5))),
        "south": ("south_facade", (5, -2, 45, 21.5), dict(entrance=(15, -1.5, 35, 9), tower=(7, -1.5, 21.5, 18.5), top=(6, 13, 44, 21.5))), "east": ("east_facade", (15, -1, 57, 21.5), dict(low=(15, -.5, 57, 8))), "north": ("north_facade", (-44, -1, -6, 21.5), dict(low=(-43, -.5, -7, 8), top=(-43, 14, -7, 21.5))), "west": ("west_facade", (-57, -1, -15, 21.5), dict(low=(-57, -.5, -15, 8), top=(-57, 14, -15, 21.5)))}


def jobs(bl):
    out = {}
    for k, (n, whole, more) in CUTS.items():
        for t, b in {"": whole, **more}.items(): p, q = bl[k].f.out([b[:2], b[2:]]); out.setdefault(k, {})[n + (t and "_" + t)] = (*[min(a, c) for a, c in zip(p, q)], *[max(a, c) for a, c in zip(p, q)])
    return out


def main():
    d, sh, bl = M.load()
    for k, j in jobs(bl).items(): look.sheets(bl[k].d, j, M.OUT + "/drawing", at_once=2)
    q = {}          # the plotted copy of the first floor sheet has more than its block: winding steps in both middle stairs and the ladders to the terrace (GEMICI MERD.)
    for n, b in (("", (6.5, 15.5, 43.5, 56)), ("_middle_stairs_and_ladders", (16.5, 28.5, 33.7, 43.5))): u, v = sh["f1"].f.out([b[:2], b[2:]]); q["office_floor_plan_as_plotted" + n] = (*u, *v)
    look.sheets(d, q, M.OUT + "/drawing", at_once=2)


if __name__ == "__main__":
    main()
