"""real17: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building"""
from projects.real17.scene import at, on

VIEWS = {
    "corner": dict(eye=on(-18.6, -30.5), to=at(4.5, -8.5, 0), lens=25.5, shift=.29, hour=14.6, ev=.35, bright=-.25, lamps=True),
    "front": dict(eye=on(-24.2, -11.8), to=at(0, -7.6, 0), lens=24, shift=.28, hour=16.6, ev=.35, bright=-.25, lamps=True),
    "back": dict(eye=on(29.0, -26.5), to=at(9.0, -9.0, 0), lens=24, shift=.25, hour=9.2, ev=.35, bright=-.25, lamps=True),
    "living": dict(eye=at(4.45, -10.20, 7.9), to=at(.9, -8.36, 7.9), lens=24, shift=-.06, hour=17.2, ev=5.6, white=5000, lamps=True, dim=.45, room="second/salon2"),
    "bed": dict(eye=at(11.0, -13.66, 8.03), to=at(11.00, -11.66, 8.03), lens=20, shift=-0.145, hour=10.5, ev=4.3, white=4900, lamps=True, dim=.45, room="second/oda"),
    "bath": dict(eye=at(7.45, -12.25, 8.0), to=at(5.96, -13.59, 8.0), lens=20, shift=-0.20, hour=12.0, ev=6.0, white=4500, lamps=True, more=2, room="second/banyo"),
}
