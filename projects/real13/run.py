"""real13 from the DWG to the clay, one command: python -m projects.real13.run [width] [samples]"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real13", [["b3", "b2", "b1"], ["ground", "first", "third"], ["attic", "roof"], ["north", "south"], ["east", "west"], ["aa", "bb"], ["site", "site2", "levels"]])
