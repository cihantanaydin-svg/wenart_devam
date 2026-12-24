"""real07: clean pictures of the sheets. python -m projects.real07.sheets"""
from projects.real07 import model as M
from clay import look

R = M.region
JOBS = {"site_plan": R(43, 91, 91.4, 127.6), "site_plan_west": R(43, 98, 68, 122), "site_plan_east": R(60, 91, 86, 117), "site_wall_detail_and_setting_out": R(48, 62.5, 74, 90.5),
        "ground_floor_house": R(98, 66, 138, 99), "ground_floor_garden": R(98, 90, 138, 123), "ground_floor_west_half": R(100, 68, 120, 88), "ground_floor_east_half": R(116, 66, 136, 86),
        "ground_floor_north_half": R(112, 84, 136, 103),
        "first_floor": R(146, 66, 184, 104), "first_floor_west_half": R(158, 70, 174, 88), "first_floor_east_half": R(168, 70, 184, 88), "first_floor_north_half": R(160, 84, 184, 104),
        "roof_plan": R(190, 66, 230, 123), "section_AA": R(234, 104, 277, 127), "section_BB": R(234, 63, 285, 88),
        "south_facade": R(289, 104, 336, 127), "north_facade": R(289, 66, 336, 90), "west_facade": R(339, 104, 410, 127), "east_facade": R(339, 66, 410, 90),
        "west_facade_house": R(364, 105, 404, 126), "east_facade_house": R(344, 67, 384, 88),
        "eaves_and_wall_detail": R(410, 98, 453, 128), "stair_detail": R(410, 63, 453, 90)}


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing")


if __name__ == "__main__":
    main()
