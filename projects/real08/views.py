"""real08: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building (tower A)"""
from projects.real08.scene import at, on

VIEWS = {
    "street": dict(eye=on(70.0, -30.5), to=at(32.0, 18.0, 0), lens=21, shift=.30, day=100, hour=15.0, ev=.35, bright=-.25, lamps=True),
    "corner": dict(eye=on(-27.0, -33.0), to=at(11.0, 8.0, 0), lens=21, shift=.30, hour=17.0, ev=.35, bright=-.25, lamps=True),
    "shops": dict(eye=on(-14.5, -9.0), to=at(14.0, 2.0, 0), lens=22, shift=.24, hour=17.0, ev=.35, bright=-.25, lamps=True),
    "yard": dict(eye=on(48.4, -3.2), to=at(46.5, 40.0, 0), lens=22, shift=.30, day=100, hour=15.0, ev=.35, bright=-.25, lamps=True),
    "living": dict(eye=at(3.9, 3.35, 14.9), to=at(1.3, -.6, 14.9), lens=20, shift=-.09, hour=17.0, ev=4.3, white=4900, lamps=True, dim=.45, room="floor3/west_salon"),
    "kitchen": dict(eye=at(2.2, 4.98, 14.9), to=at(-.75, 6.75, 14.9), lens=20, shift=-.06, hour=18.0, ev=4.3, white=4900, lamps=True, dim=.45, room="floor3/west_mutfak"),
    "bath": dict(eye=at(5.80, 5.07, 14.85), to=at(6.60, 5.67, 14.85), lens=18, shift=-.24, hour=15.0, ev=6.0, white=4500, lamps=True, more=2, room="floor3/west_banyo"),
}
