"""real08: everything in one go. python -m projects.real08.run  |  python -m projects.real08.run files"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real08", [["basement", "ground"], ["mezzanine", "low"], ["serviceA", "serviceB", "terraceA"], ["terraceB", "floorA", "floorB"], ["site", "aa"], ["bb", "north"], ["west"], ["east"], ["south", "levels"]])
