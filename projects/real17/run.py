"""real17 from the DWG to the clay, one command: python -m projects.real17.run [width] [samples]"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real17", [["basement", "ground", "typical"], ["third", "attic", "roof"], ["front", "side", "back"], ["aa", "bb"], ["site", "levels"]])
