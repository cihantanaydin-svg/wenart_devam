"""real18: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building"""
from projects.real18.scene import at, on

VIEWS = {
    "street": dict(eye=on(20.5, -20.5), to=at(5.6, 1.0, 0), lens=23, shift=.29, hour=17.7, ev=1.9, bright=-.22, lamps=True),
    "entrance": dict(eye=on(-10.5, -17.5), to=at(3.0, 2.0, 0), lens=25, shift=.27, hour=6.9, ev=1.9, bright=-.22, lamps=True),
    "garden": dict(eye=on(-4.5, 35.0), to=at(4.8, 13.0, 0), lens=27, shift=.27, hour=9.3, ev=1.9, bright=-.22, lamps=True),
    "living": dict(eye=at(3.90, 9.80, 10.85), to=at(1.05, 14.0, 10.85), lens=20, shift=-.08, hour=7.9, ev=4.6, white=4900, bright=-.3, lamps=True, dim=.45, room="third/living"),
    "bed": dict(eye=at(2.98, 9.25, 10.85), to=at(1.25, 6.4, 10.85), lens=20, shift=-.12, hour=7.4, ev=4.6, white=4900, bright=-.2, lamps=True, dim=.45, room="third/bed"),
    "bath": dict(eye=at(6.97, 8.02, 10.75), to=at(8.29, 7.32, 10.75), lens=18, shift=-.25, hour=16.0, ev=6.0, white=4500, lamps=True, more=2, room="third/bath"),
}
