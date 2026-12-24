"""real17: clean pictures of the sheets. python -m projects.real17.sheets"""
from projects.real17 import model as M
from clay import look

R = M.region; P = lambda k, x0, y0, x1, y1: R(M.STEP * M.PLANS[k] + x0, y0, M.STEP * M.PLANS[k] + x1, y1)
JOBS = {"site_plan": R(1290, 1080, 2150, 2110), "site_plan_back_garden": R(1850, 1270, 2130, 2110), "site_plan_front_garden": R(1290, 1100, 1700, 2110),
        **{f"{n}_plan": P(k, 2270, 760, 4750, 2920) for k, n in (("basement", "basement"), ("ground", "ground_floor"), ("typical", "first_and_second_floor"), ("third", "third_floor"), ("attic", "attic"), ("roof", "roof"))},
        **{f"{n}_{p}": P(k, *b) for k, n in (("basement", "basement"), ("ground", "ground_floor"), ("typical", "first_and_second_floor"), ("third", "third_floor"), ("attic", "attic"))
           for p, b in (("front_half", (2690, 1180, 3520, 2680)), ("back_half", (3350, 1180, 4340, 2680)))},
        "section_AA": R(17530, 850, 19580, 2850), "section_AA_attic": R(17690, 2330, 19480, 2810), "section_AA_low": R(17690, 850, 19480, 1560),
        "section_BB": R(19680, 850, 21740, 2850), "section_BB_attic": R(19950, 2330, 21540, 2810), "section_BB_low": R(19950, 850, 21540, 1560),
        "front_facade": R(21840, 850, 23900, 2850), "front_facade_attic": R(22080, 2330, 23700, 2810), "front_facade_low": R(21990, 1000, 23700, 1560),
        "side_facade_3023": R(23990, 850, 26050, 2850), "side_facade_3023_attic": R(24190, 2330, 25760, 2810), "side_facade_3023_low": R(24150, 1000, 25860, 1560),
        "back_facade": R(26140, 850, 28200, 2850), "back_facade_attic": R(26300, 2330, 27900, 2810), "back_facade_low": R(26280, 1000, 27990, 1560),
        "window_and_door_details": R(28440, 1880, 30180, 3280), "stair_and_floor_details": R(28440, 560, 30180, 1900), "roof_details": R(30220, 560, 31200, 3280),
        "system_section": R(31260, 520, 32330, 3280), "lift_detail": R(32400, 860, 33560, 3280), "stair_detail": R(33700, 870, 35480, 2620), "sewer_site_plan": R(39480, 1080, 40400, 2110)}


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing")


if __name__ == "__main__":
    main()
