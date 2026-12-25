"""real18: clean pictures of the sheets. python -m projects.real18.sheets"""
from projects.real18 import model as M
from clay import look


def B(k, x0, y0, x1, y1):
    f = M.SHEETS[k][0]; a, b = f.out([(x0, y0), (x1, y1)]); return (a[0], a[1], b[0], b[1])


JOBS = {"site_plan": B("site", -10, -16.5, 17, 27), "site_plan_front": B("site", -6, -12, 15, 2.5), "second_basement": B("low", -3.2, -6, 15, 22), "first_basement": B("base", -3.5, -3.2, 12.5, 16), "ground_floor": B("ground", -4.5, -4.5, 13.5, 16),
        "floor_1": B("floor1", -4.5, -4.5, 13.5, 17.5), "floor_2": B("floor2", -4.5, -4.5, 13.5, 17.5), "floor_3": B("floor3", -4.5, -4.5, 13.5, 17.5), "attic_and_roof": B("attic", -3, -4, 12.5, 17), "section_AA": B("aa", -3.5, -5.8, 14, 15.8), "section_BB": B("bb", -17, -5.8, 3, 15.8),
        "front_facade": B("front", -3.8, -5, 12, 15.8), "right_facade": B("right", -3.2, -5, 15.6, 15.8), "rear_facade": B("rear", -11.2, -5, 3.4, 15.8), "left_facade": B("left", -15.6, -5, 3, 15.8),
        "ground_floor_entrance": B("ground", -1.6, 2.5, 7.5, 9.6), "ground_floor_front": B("ground", -1.4, -2, 10.6, 5), "ground_floor_rear": B("ground", -1.4, 7, 10.6, 13.4), "floor_1_front": B("floor1", -1.4, -2, 10.6, 6.6), "floor_1_rear": B("floor1", -1.4, 6, 10.6, 14.9), "floor_3_stairs": B("floor3", 3, 3.6, 9.4, 9),
        "attic_rooms": B("attic", 1.4, 1, 8, 12), "second_basement_front": B("low", -.8, -1.4, 9.6, 9.4), "ramp_and_garage": B("low", -.8, 7, 13, 19.6), "section_AA_stair": B("aa", 2.6, -4.7, 7.6, 4.2), "section_AA_roof": B("aa", -2, 8.8, 11, 15.6), "section_BB_roof": B("bb", -15.5, 8.8, 2.5, 15.6),
        "front_facade_below": B("front", -3.8, -2, 11.8, 4.2), "rear_facade_below": B("rear", -11.2, -2, 2.8, 4.2), "left_facade_below": B("left", -15.4, -2, 2.8, 4.2), "right_facade_below": B("right", -2.6, -2, 15.2, 4.2), "front_facade_roof": B("front", -2, 9, 11, 15.6), "left_facade_roof": B("left", -15.4, 9, 2.4, 15.6)}


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing", at_once=2)


if __name__ == "__main__":
    main()
