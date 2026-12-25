"""real18: everything in one go. python -m projects.real18.run  |  python -m projects.real18.run files"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real18", [["low", "base"], ["ground", "floor1"], ["floor2", "floor3"], ["attic", "site"], ["aa", "bb"], ["front", "right"], ["rear", "left"], ["levels", "doors"]])
