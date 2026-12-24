"""real13: clean pictures of the sheets. python -m projects.real13.sheets"""
from projects.real13 import model as M
from clay import look


def B(k, x0, y0, x1, y1):
    f = M.SHEETS[k][0]; a, b = f.out([(x0, y0), (x1, y1)]); return (a[0], a[1], b[0], b[1])


NAMES = dict(b3="basement3", b2="basement2", b1="basement1_shop", ground="ground_floor", first="first_floor", third="third_floor", attic="attic_floor")
JOBS = {"site_plan": B("site", -13.5, -28, 33, 7), "site_plan_layout": B("site2", -11, -28, 27, 7), "site_plan_west_yard": B("site2", -10, -18, 6, 4), "site_plan_east_end": B("site2", 10, -18, 27, 4), "garden_wall_detail": (45150, -24260, 45480, -23830),
        "basement3_plan": B("b3", -9, -17, 18.5, 4.5), "basement2_plan": B("b2", -9.5, -17.5, 26, 4), "basement1_shop_plan": B("b1", -9.6, -17.5, 27, 4), "ground_floor_plan": B("ground", -5, -12.5, 19.5, 4), "first_floor_plan": B("first", -5, -12.5, 19.5, 4),
        "third_floor_plan": B("third", -5, -12.5, 19.5, 4), "attic_floor_plan": B("attic", -5, -12, 20, 4), "roof_plan": B("roof", -5, -12, 20, 4),
        **{f"{n}_{p}": B(k, *b) for k, n in NAMES.items() if k != "first" for p, b in (("west_half", (-6.2, -11, 8, 2.2)), ("east_half", (4.5, -11, 19, 2.2)))}, "roof_west_half": B("roof", -4, -11, 8, 2.2), "roof_east_half": B("roof", 5, -11, 19.5, 2.2),
        "section_AA": B("aa", -12, -7.2, 23, 17), "section_AA_basements": B("aa", -7, -7.2, 18, 3), "section_AA_top": B("aa", -4.5, 9.5, 19.5, 17), "section_BB": B("bb", -18, -7.2, 6, 17), "section_BB_basements": B("bb", -15, -7.2, 5, 3), "section_BB_top": B("bb", -11.5, 9.5, 2, 17),
        **{f"{k}_facade": B(k, *b) for k, b in dict(east=(-14.5, -6, 4, 17), west=(-4, -6, 14, 17), south=(-9, -6, 23, 17), north=(-23.5, -6, 9, 17)).items()},
        "east_facade_low": B("east", -11, -1.5, 2, 6.5), "east_facade_top": B("east", -11, 9.5, 2, 17), "west_facade_low": B("west", -2, -1.5, 11, 6.5), "west_facade_top": B("west", -2, 9.5, 11, 17),
        "south_facade_low": B("south", -8.5, -3.5, 21, 6.5), "south_facade_west_half": B("south", -4, 2, 8, 17), "south_facade_east_half": B("south", 6, 2, 19, 17), "north_facade_low": B("north", -22, -3.5, 7, 6.5), "north_facade_left_half": B("north", -18.5, 1.5, -6, 17), "north_facade_right_half": B("north", -8, 1.5, 4, 17),
        "stair_details": (87530, -24290, 89450, -21450), "wet_room_details": (89350, -24290, 91300, -21450), "system_section": (91050, -24290, 92600, -21390)}


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing")


if __name__ == "__main__":
    main()
