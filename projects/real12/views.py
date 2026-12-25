"""real12: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building"""
from projects.real12.scene import at, on

VIEWS = {
    "street": dict(eye=on(-7.0, -13.5), to=at(20.0, 22.0, 0), lens=24, shift=.27, day=100, hour=14.8, ev=.35, bright=-.35, lamps=True),
    "entrance": dict(eye=on(25.09, -14.0), to=at(25.09, 21.0, 0), lens=24, shift=.29, day=100, hour=13.6, ev=.35, bright=-.35, lamps=True),
    "north": dict(eye=on(1.0, 81.5), to=at(23.0, 52.0, 0), lens=24, shift=.265, hour=17.3, ev=.35, bright=-.35, lamps=True),
    "hall": dict(eye=at(23.9, 24.4, 1.6), to=at(30.7, 33.0, 1.6), lens=20, shift=-.05, hour=7.3, ev=4.2, white=5000, bright=-.25, lamps=True, room="ground/office2"),
    "office": dict(eye=at(23.9, 50.4, 1.65), to=at(36.0, 48.2, 1.65), lens=20, shift=.06, hour=7.6, ev=4.2, white=5200, bright=-.25, lamps=True, room="ground/office2"),
    "meeting": dict(eye=at(31.3, 53.3, 8.9), to=at(27.0, 49.6, 8.9), lens=20, shift=-.06, day=100, hour=12.6, ev=4.2, white=5200, bright=-.15, lamps=True, room="first/meeting"),
}
