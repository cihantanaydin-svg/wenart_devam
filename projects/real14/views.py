"""real14: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in block A or B"""
from projects.real14.scene import at, on

ground = lambda x, y, g="block A": on(*at(x, y, 0, g)[:2])

VIEWS = {
    "gate": dict(eye=ground(-25.0, -11.0), to=at(11.5, 6.0, 0), lens=21, shift=.29, hour=15.4, ev=.35, bright=-.5, lamps=True),
    "south": dict(eye=ground(27.0, -30.0, "block B"), to=at(10.5, 4.0, 0, "block B"), lens=22, shift=.29, day=110, hour=9.6, ev=.35, bright=-.5, lamps=True),
    "garden": dict(eye=on(-1.8, 36.5), to=at(6.5, 6.0, 0), lens=21, shift=.29, day=110, hour=14.3, ev=.35, bright=-.5, lamps=True),
    "living": dict(eye=at(14.55, 13.35, 14.1), to=at(18.6, 10.2, 14.1), lens=20, shift=-.08, hour=7.4, ev=4.3, white=4900, lamps=True, dim=.45, room="floor4/east_salon"),
    "kitchen": dict(eye=at(19.42, 13.98, 14.1), to=at(20.95, 17.4, 14.1), lens=20, shift=-.11, hour=8.0, ev=4.6, white=4900, lamps=True, dim=.45, room="floor4/east_kitchen"),
    "bath": dict(eye=at(12.08, 15.0, 14.05), to=at(10.85, 13.75, 14.05), lens=17, shift=-.30, hour=10.0, ev=6.0, white=4500, lamps=True, more=2, room="floor4/east_bath"),
}
