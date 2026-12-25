"""real18: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building"""
from projects.real18.scene import at, on

VIEWS = {
    "street": dict(eye=on(18.6, -17.2, 1.9), to=at(6.0, 2.0, 0), lens=20.5, shift=.335, hour=17.7, ev=1.9, bright=-.22, lamps=True),
    "entrance": dict(eye=on(-10.5, -17.5), to=at(3.0, 2.0, 0), lens=25, shift=.27, hour=6.9, ev=1.9, bright=-.22, lamps=True),
    "garden": dict(eye=on(-4.5, 35.0), to=at(4.8, 13.0, 0), lens=27, shift=.27, hour=9.3, ev=1.9, bright=-.22, lamps=True),
    "living": dict(eye=at(3.22, 9.68, 10.8), to=at(1.05, 13.45, 10.8), lens=20, ratio=.75, shift=-.065, hour=7.9, ev=4.6, white=4900, bright=-.3, lamps=True, dim=.45, room="third/living"),
    "bed": dict(eye=at(3.04, 9.36, 10.8), to=at(.93, 6.89, 10.8), lens=18, ratio=.75, shift=-.09, hour=7.4, ev=4.6, white=4900, bright=-.2, lamps=True, dim=.45, room="third/bed"),
    "bath": dict(eye=at(6.97, 8.02, 10.75), to=at(8.29, 7.32, 10.75), lens=18, shift=-.25, hour=16.0, ev=6.0, white=4500, lamps=True, more=2, room="third/bath"),
}
