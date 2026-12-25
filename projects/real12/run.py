"""real12: everything in one go. python -m projects.real12.run  |  python -m projects.real12.run files"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real12", [["b2", "b1"], ["ground", "mezz"], ["tech", "f1"], ["f3", "attic"], ["roof", "aa"], ["bb", "south"], ["east", "north"], ["west", "f2"], ["levels", "doors"]])
