"""real04: the cameras, the same in every style. at(x, y, z): place in the frame of a block, x along the garden front, y from the garden front to the entrance front, z over its garden floor; the first camera stands on the meadow
(site plan, absolute level). hour: sun time on 21 June; ev, white: used when the light meter finds no wall; bright: stops added to the meter, which reads walls in the shade on two pictures; room: what has to be furnished"""
from projects.real04.scene import at

VIEWS = {
    "garden": dict(eye=(-2.0, .2, 40.50), to=(12.4, 16.4, 40.50), lens=23, shift=.21, hour=16.8, ev=1.1, lamps=True),
    "pool": dict(eye=at(17.35, -.4, 2.15), to=at(17.75, 8.0, 2.15), lens=22, shift=-.06, hour=13.7, ev=1.9, bright=-.5, lamps=True),
    "court": dict(eye=at(7.4, 17.2, 4.57), to=at(-4.6, 15.9, 4.57), lens=21, shift=.12, hour=16.0, ev=1.8, bright=-.95, lamps=True),
    "living": dict(eye=at(14.02, 6.45, 1.6), to=at(9.6, .5, 1.6), lens=21, shift=-.005, hour=16.2, ev=4.3, white=4300, lamps=True, dim=.45, room="basement/salon2"),
    "bed": dict(eye=at(11.0, 5.55, 4.6), to=at(8.4, 2.4, 4.6), lens=20, shift=-.06, hour=16.2, ev=4.7, white=4300, lamps=True, dim=.45, room="ground/e_yatak2"),
    "bath": dict(eye=at(9.30, 11.77, 4.35), to=at(9.38, 9.94, 4.35), lens=21, ratio=1.2, shift=-.08, hour=15.0, ev=7.4, white=3000, lamps=True, room="ground/banyo2,ground/koridor2"),
}
