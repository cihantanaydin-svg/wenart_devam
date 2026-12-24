"""real04: clean pictures of the final sheets, straight from the DWG. python -m projects.real04.sheets"""
from projects.real04 import model as M
from clay import look

S = (716200, 4488300)
box = lambda x0, y0, x1, y1: (S[0] + 100 * x0, S[1] + 100 * y0, S[0] + 100 * x1, S[1] + 100 * y1)
JOBS = {"site_plan": box(-4, -6, 49, 42), "site_plan_NW": box(-3, 17, 23, 41), "site_plan_NE": box(20, 17, 46, 41), "site_plan_SW": box(-3, -4, 23, 20), "site_plan_SE": box(20, -4, 46, 20),
        "basement_plan": (725270, 4491400, 726960, 4492800), "ground_floor_plan": (723130, 4489820, 724820, 4491230), "attic_plan": (724070, 4487780, 725760, 4489190), "section": (723900, 4486300, 726260, 4487620)}


def main():
    look.sheets(M.load()[0], JOBS, M.OUT + "/drawing")


if __name__ == "__main__":
    main()
