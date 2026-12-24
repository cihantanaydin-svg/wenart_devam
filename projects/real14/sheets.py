"""real14: clean pictures of the sheets. python -m projects.real14.sheets"""
from projects.real14 import model as M
from clay import look


def B(k, x0, y0, x1, y1):
    f = M.SHEETS[k][0]; a, b = f.out([(x0, y0), (x1, y1)]); return (a[0], a[1], b[0], b[1])


JOBS = {"site_plan": B("site", -26, -18, 48, 99), "site_plan_block_A": B("site", -12, 62, 32, 97), "site_plan_car_park": B("site", -10, 38, 32, 66), "site_plan_block_B": B("site", -6, -3, 38, 32), "plot_plan_with_corner_levels": (3650, 9250, 5250, 11950), "garden_wall_detail": (5800, 10380, 6460, 10950), "land_section": (2960, 9420, 3680, 11780), "system_detail_walls": (66450, 9500, 67350, 11250), "system_detail_eaves": (67120, 10780, 67560, 11380)}
for b in "AB":
    JOBS.update({f"{b}_ground_floor": B(b + "_ground", -4, -4, 24, 21.5), f"{b}_typical_floor": B(b + "_floor1", -4, -4, 24, 21.5), f"{b}_floor_6": B(b + "_floor6", -4, -4, 24, 21.5), f"{b}_roof_storey": B(b + "_roof", -4, -4, 24, 21.5), f"{b}_roof_plan": B(b + "_top", -4, -4, 24, 21.5),
                 f"{b}_section_AA": B(b + "_aa", -4, -2, 24, 27.5), f"{b}_section_BB": B(b + "_bb", -22, -2.2, 5, 27.5), f"{b}_south_facade": B(b + "_south", -4, -.6, 24, 27), f"{b}_west_facade": B(b + "_west", -22, -.6, 4, 27), f"{b}_north_facade": B(b + "_north", -24, -.6, 4, 27), f"{b}_east_facade": B(b + "_east", -4, -.6, 22, 27)})
JOBS.update({"A_ground_floor_north_west": B("A_ground", -3, 7, 10, 20.5), "A_ground_floor_north_east": B("A_ground", 9.5, 7, 23, 20.5), "A_ground_floor_south": B("A_ground", 4, -3, 20, 10), "A_typical_floor_north_west": B("A_floor1", -3, 7, 10.5, 20.5), "A_typical_floor_north_east": B("A_floor1", 9.5, 7, 23, 20.5), "A_typical_floor_south": B("A_floor1", 3.5, -3, 20, 10),
             "A_attic_west": B("A_roof", -3, 7, 13, 20.5), "A_attic_east": B("A_roof", 11, 5, 23, 20.5), "A_floor_6_inner_stair": B("A_floor6", 2, 7, 13.5, 15), "A_section_AA_top": B("A_aa", -3, 17.5, 23.5, 27), "A_section_BB_top": B("A_bb", -21, 17.5, 3, 27), "A_section_AA_stair": B("A_aa", 5, -.5, 15, 7.5), "shelter_plan": B("shelter", -10.5, -11.5, 15, 4)})


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing", at_once=2)


if __name__ == "__main__":
    main()
