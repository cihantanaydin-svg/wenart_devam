"""real07: the cameras, the same in every style. hour: sun time on 21 June; ev, white: exposure and white balance as a photographer sets them; room: what has to be furnished"""
from projects.real07.scene import at

VIEWS = {
    "garden": dict(eye=at(17.6, 26.0, 1.65), to=at(9.2, 10.0, 1.65), lens=23, shift=.10, hour=7.5, ev=.5, lamps=True),
    "living": dict(eye=at(8.9, 6.02, 1.80), to=at(8.35, 11.4, 1.80), lens=20, shift=-.05, hour=6.7, ev=4.1, white=4700, room="ground/yasam_alani,ground/yemek_bolumu"),
    "bath": dict(eye=at(8.44, 3.10, 5.0), to=at(6.95, 1.42, 5.0), lens=18, shift=-.10, hour=9.0, ev=5.8, white=4700, lamps=True, room="first/banyo2"),
    "dining": dict(eye=at(11.95, 6.95, 2.0), to=at(14.0, 10.4, 2.0), lens=20, shift=-.06, hour=7.6, ev=4.0, white=4800, room="ground/yemek_bolumu,ground/yasam_alani"),
    "kitchen": dict(eye=at(15.45, 6.0, 2.05), to=at(12.9, 2.9, 2.05), lens=19, shift=-.07, hour=10.0, ev=4.7, white=5500, room="ground/mutfak"),
    "bed": dict(eye=at(10.78, 7.98, 4.95), to=at(8.55, 10.5, 4.95), lens=19, shift=-.08, hour=6.9, ev=4.2, white=4800, room="first/yatak_od"),
    "close_table": dict(eye=at(9.75, 6.75, 1.55), to=at(8.25, 8.55, .98), lens=62, hour=6.7, ev=4.0, white=4800, level=False, stop=3.2, room="ground/yasam_alani"),
    "close_bed": dict(eye=at(9.75, 8.75, 4.75), to=at(8.0, 10.15, 4.18), lens=58, hour=6.9, ev=4.2, white=4800, level=False, stop=4.0, room="first/yatak_od"),
    "close_basin": dict(eye=at(8.25, 2.05, 5.05), to=at(6.75, 2.62, 4.50), lens=52, hour=9.0, ev=5.9, white=4700, level=False, stop=4.0, lamps=True, room="first/banyo2"),
    "dusk": dict(eye=at(17.6, 26.0, 1.65), to=at(9.2, 10.0, 1.65), lens=23, shift=.10, hour=19.68, ev=7.6, white=6200, lamps=True, clouds=.5),
    "front": dict(eye=at(5.2, -15.2, 1.65), to=at(7.6, .0, 1.65), lens=24, shift=.10, hour=16.3, ev=.4, lamps=True),
    "side": dict(eye=at(27.5, 19.5, 1.65), to=at(12.5, 6.5, 1.65), lens=26, shift=.08, hour=9.4, ev=.4, lamps=True),
    "pool": dict(eye=at(9.6, 27.6, 1.5), to=at(9.6, 12.0, 1.5), lens=22, shift=.06, hour=7.9, ev=.5, lamps=True),
}
