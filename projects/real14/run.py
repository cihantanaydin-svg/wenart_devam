"""real14: everything in one go. python -m projects.real14.run  |  python -m projects.real14.run files"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real14", [["ground", "groundB", "floor1"], ["floorB", "floor6", "attic"], ["roofB", "topA", "topB"], ["southA", "westA", "northA"], ["eastA", "southB", "westB"], ["northB", "eastB", "aaA"], ["bbA", "aaB", "bbB"], ["shelter", "site", "levels"]])
