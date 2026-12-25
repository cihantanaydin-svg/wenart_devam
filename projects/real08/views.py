"""real08: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building (tower A)"""
from projects.real08.scene import at, on

VIEWS = {
    "street": dict(eye=on(70.0, -30.5), to=at(32.0, 18.0, 0), lens=21, shift=.30, day=100, hour=15.0, ev=.35, bright=-.25, lamps=True),          # from the pavement across the 24 m road: all three towers
    "shops": dict(eye=on(-14.8, -11.0), to=at(7.0, 3.5, 0), lens=21, shift=.26, hour=17.0, ev=.35, bright=-.25, lamps=True),          # from the crossing of the two roads: shops, lift front and house door of tower A
    "yard": dict(eye=on(48.4, -4.2), to=at(46.8, 40.0, 0), lens=21, shift=.30, day=100, hour=15.0, ev=.35, bright=-.25, lamps=True),          # in the gate to the 24 m road: tower C behind the car park
    "living": dict(eye=at(3.9, 3.35, 14.9), to=at(1.3, -.6, 14.9), lens=20, shift=-.09, hour=17.0, ev=4.3, white=4900, lamps=True, dim=.45, room="floor3/west_salon"),
    "kitchen": dict(eye=at(2.2, 4.98, 14.9), to=at(-.62, 6.83, 14.9), lens=20, shift=-.06, hour=18.0, ev=4.3, white=4900, lamps=True, dim=.45, room="floor3/west_mutfak"),
    "bath": dict(eye=at(5.79, 5.07, 14.75), to=at(6.57, 5.69, 14.75), lens=17.5, ratio=1.2, shift=-.10, hour=15.0, ev=6.0, white=4500, lamps=True, more=2, room="floor3/west_banyo"),
}
