"""real04 from the DWG to the clay, one command: python -m projects.real04.run [width] [samples]"""
from clay import run

if __name__ == "__main__":
    run.main("projects.real04", [["bas", "zem", "cat"], ["roof", "sec", "site"]])
