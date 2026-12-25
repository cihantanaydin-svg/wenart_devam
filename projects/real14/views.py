"""real14: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in block A or B"""
from projects.real14.scene import at, on

ground = lambda x, y, g="block A", up=1.65: on(*at(x, y, 0, g)[:2], up)

VIEWS = {
    "gate": dict(eye=ground(-23.0, -10.5, up=3.3), to=at(10.5, 6.0, 0), lens=20, shift=.245, hour=15.4, ev=.35, bright=-.5, lamps=True),
    "south": dict(eye=ground(27.0, -30.0, "block B", 2.2), to=at(10.5, 4.0, 0, "block B"), lens=22, shift=.29, day=110, hour=9.6, ev=.35, bright=-.5, lamps=True),
    "garden": dict(eye=on(-.7, 38.0, 1.9), to=at(8.0, 6.0, 0), lens=20.5, shift=.30, day=110, hour=14.3, ev=.35, bright=-.5, lamps=True),
    "living": dict(eye=at(14.28, 13.42, 14.05), to=at(18.38, 10.42, 14.05), lens=20, shift=-.08, hour=7.4, ev=4.3, white=4900, lamps=True, dim=.45, room="floor4/east_salon"),
    "kitchen": dict(eye=at(19.62, 13.95, 14.05), to=at(20.72, 17.4, 14.05), lens=20, shift=-.09, hour=8.0, ev=4.6, white=4900, lamps=True, dim=.45, room="floor4/east_kitchen"),
    "bath": dict(eye=at(11.62, 15.08, 14.05), to=at(10.90, 13.21, 14.05), lens=20, shift=-0.21, hour=10.0, ev=6.0, white=4500, lamps=True, more=2, room="floor4/east_bath"),
}
