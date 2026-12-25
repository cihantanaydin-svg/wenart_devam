"""real13: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building"""
from projects.real13.scene import at, on

VIEWS = {
    "corner": dict(eye=on(33.6, -20.6), to=at(10.6, -6.0, 0), lens=22.5, shift=.28, hour=8.2, ev=.35, bright=-.35, lamps=True),          # from the crossing of the two roads: shop, east arch, south balconies
    "entrance": dict(eye=on(-10.0, 15.0, 4.6), to=at(6.0, -2.5, 0), lens=22, shift=.19, hour=16.8, ev=.35, bright=-.35, lamps=True),          # from the plot in the north-west: entrance side and west arch
    "shop": dict(eye=on(36.2, 2.7, 1.8), to=at(13.0, -4.5, 0), lens=24, shift=.31, hour=8.2, ev=.35, bright=-.35, lamps=True),               # from the other side of the 25 m road
    "living": dict(eye=at(1.72, -7.72, 9.35), to=at(-.80, -4.6, 9.35), lens=19.2, shift=-.09, hour=16.0, ev=4.3, white=4900, lamps=True, dim=.45, room="second/west_salon"),
    "bed": dict(eye=at(3.36, -.72, 9.45), to=at(1.47, -2.96, 9.45), lens=23, shift=-.13, hour=16.5, ev=4.3, white=4900, bright=-.15, lamps=True, dim=.45, room="second/west_yatak"),
    "bath": dict(eye=at(5.52, -3.25, 9.25), to=at(4.35, -1.05, 9.25), lens=19, ratio=1.2, shift=-.10, hour=15.5, ev=6.0, white=4500, lamps=True, more=2, room="second/west_banyo"),
}
