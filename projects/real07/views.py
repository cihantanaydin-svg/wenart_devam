"""real07: the cameras, the same in every style. hour: sun time on 21 June"""
from projects.real07.scene import at

VIEWS = {
    "garden": dict(eye=at(17.6, 26.0, 1.65), to=at(9.2, 10.0, 1.65), lens=23, shift=.10, hour=7.5, ev=.35),
    "garden_front": dict(eye=at(10.4, 29.8, 1.65), to=at(10.4, 12.0, 1.65), lens=24, shift=.10, hour=7.5, ev=.35),
    "living": dict(eye=at(8.9, 6.02, 1.88), to=at(8.35, 11.4, 1.88), lens=20, shift=-.06, hour=6.7, ev=3.5, white=5300, room="ground/yasam_alani"),
    "bath": dict(eye=at(8.32, 3.10, 5.0), to=at(7.50, .60, 5.0), lens=18, shift=-.10, hour=9.0, ev=5.6, white=5400, lamps=True, room="first/banyo2"),
}
