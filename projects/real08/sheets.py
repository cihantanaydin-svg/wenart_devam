"""real08: clean pictures of the sheets. python -m projects.real08.sheets"""
from projects.real08 import model as M
from clay import look


def B(k, x0, y0, x1, y1):
    f = M.SHEETS[k][0]; a, b = f.out([(x0, y0), (x1, y1)]); return (a[0], a[1], b[0], b[1])


JOBS = {"site_plan": B("site", -14, -10, 72, 72), "site_plan_north_west": B("site", -10, -9, 24, 32), "site_plan_south_part": B("site", 22, -9, 62, 32), "site_plan_block_C_and_pool": B("site", 28, 26, 72, 66), "garden_wall_detail": B("site", 63, -12, 75, 4),
        "basement_AB_plan": B("basement", -2.5, -2.5, 41, 23), "basement_AB_north": B("basement", -1.5, -1.5, 13.5, 21.5), "basement_AB_middle": B("basement", 9.5, -1.5, 29, 21.5), "basement_AB_south": B("basement", 25, -1.5, 40, 21.5),
        "ground_floor_plan": B("ground", -2.5, -3, 41, 23), "ground_floor_north": B("ground", -1.5, -2, 13.5, 21.5), "ground_floor_middle": B("ground", 9.5, -2, 29, 21.5), "ground_floor_south": B("ground", 25, -2, 40, 21.5),
        "mezzanine_plan": B("mezzanine", -2.5, -3, 41, 23), "mezzanine_north": B("mezzanine", -1.5, -2, 13.5, 21.5), "mezzanine_middle": B("mezzanine", 9.5, -2, 29, 21.5), "service_floor_A": B("serviceA", -3, -3, 14, 20.5), "service_floor_B": B("serviceB", 24.5, -3, 42, 20.5),
        "typical_floor_A": B("floorA", -4, -4, 14.5, 21.5), "typical_floor_A_north_east": B("floorA", -2.5, 8, 6, 20), "typical_floor_A_south_east": B("floorA", 4, 8, 13, 20), "typical_floor_A_middle": B("floorA", -2.5, 4, 13, 13.5), "typical_floor_A_west_part": B("floorA", -2.5, -2.6, 13, 8), "typical_floor_B": B("floorB", 24, -4, 42.5, 21.5),
        "terrace_storey_A": B("terraceA", -3, -3, 14, 20.5), "terrace_storey_A_core": B("terraceA", -1, 3.5, 11, 12.5), "terrace_storey_B": B("terraceB", 24.5, -3, 42, 20.5),
        "block_C_basement": B("low", 37, 33.5, 63, 50.5), "block_C_basement_north": B("low", 38, 34, 50, 50), "block_C_basement_south": B("low", 48, 34, 62, 50), "car_park_plan": B("low", 25, -3, 57, 38), "car_park_north_and_ramp": B("low", 26, 17, 56, 38), "car_park_south": B("low", 39, -2.5, 57, 20),
        "section_AA": B("aa", -5, -6.5, 56, 32.5), "section_AA_base": B("aa", -3, -6.5, 42, 8.5), "section_AA_tower_A": B("aa", -3, 4, 14, 32), "section_AA_tower_B": B("aa", 25, 4, 42, 32), "section_AA_tower_A_top": B("aa", -3, 24, 14, 32), "section_AA_car_park": B("aa", 37, -6.5, 57, 2),
        "section_BB": B("bb", -24, -6.5, 6, 32), "section_BB_base": B("bb", -23, -6.5, 4, 8.5), "section_BB_top": B("bb", -21, 24, 4, 32),
        "west_facade": B("west", -4, -.6, 42, 32), "west_facade_base": B("west", -2, -.5, 41, 7.8), "west_facade_tower_A_low": B("west", -2.5, 6.4, 14, 17), "east_facade": B("east", -42, -.6, 4, 32), "east_facade_base": B("east", -41, -.5, 2, 7.8),
        "north_facade": B("north", -20, -.6, 3, 32), "north_facade_base": B("north", -22, -.5, 3, 7.5), "north_facade_low_floors": B("north", -20, 6.5, 3, 16.5), "south_facade": B("south", -3, -.6, 20, 32), "south_facade_top": B("south", -3, 24, 20, 32), "stair_detail": M.region(4.92, -.21, 5.64, .22), "system_detail": M.region(5.7, -.2, 6.14, .33)}


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing")


if __name__ == "__main__":
    main()
