"""real07 from the DWG to the clay, one command: python -m projects.real07.run [width] [samples]"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real07", [["ground", "first", "roof"], ["south", "north", "west"], ["east", "aa", "bb"], ["site"]])
