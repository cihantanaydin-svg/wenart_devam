"""real08: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building (tower A)"""
from projects.real08.scene import at, on

VIEWS = {
    "street": dict(eye=on(70.0, -30.5), to=at(32.0, 18.0, 0), lens=21, shift=.30, day=100, hour=15.0, ev=.35, bright=-.25, lamps=True),          # from the pavement across the 24 m road: all three towers
    "shops": dict(eye=on(-19.3, -28.2), to=at(9.0, 6.0, 0), lens=20, shift=.40, hour=17.0, ev=.35, bright=-.25, lamps=True),          # from the far corner of the crossing: the shops along the 24 m road and both towers over them up to the edge of the roof
    "yard": dict(eye=on(48.4, -4.2), to=at(46.8, 40.0, 0), lens=21, shift=.30, day=100, hour=15.0, ev=.35, bright=-.25, lamps=True),          # in the gate to the 24 m road: tower C behind the car park
    "living": dict(eye=at(2.75, 3.64, 14.9), to=at(2.33, 1.68, 14.9), lens=20, shift=-.09, hour=17.0, ev=4.3, white=4900, lamps=True, dim=.45, room="floor3/west_salon"),
    "kitchen": dict(eye=at(2.2, 4.98, 14.9), to=at(-.62, 6.83, 14.9), lens=20, shift=-.06, hour=18.0, ev=4.3, white=4900, lamps=True, dim=.45, room="floor3/west_mutfak"),
    "bath": dict(eye=at(5.8, 5.0, 14.75), to=at(7.20, 6.43, 14.75), lens=20, shift=-0.15, hour=15.0, ev=6.0, white=4500, lamps=True, more=2, room="floor3/west_banyo"),
}
