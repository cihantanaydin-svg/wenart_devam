"""real07: the cameras, the same in every style. hour: sun time on 21 June; ev, white: exposure and white balance as a photographer sets them; room: what has to be furnished;
more: how many times the usual samples (evening pictures with many small lamps)"""
from projects.real07.scene import at

VIEWS = {
    "garden": dict(eye=at(18.9, 24.4, 1.65), to=at(9.4, 10.4, 1.65), lens=24, shift=.10, hour=7.5, ev=.4, lamps=True),
    "dusk": dict(eye=at(18.9, 24.4, 1.65), to=at(9.4, 10.4, 1.65), lens=24, shift=.10, hour=19.62, ev=7.2, white=5600, lamps=True, more=4),
    "pool": dict(eye=at(10.0, 24.0, 1.55), to=at(10.4, 12.0, 1.55), lens=20, shift=.09, hour=7.9, ev=.4, lamps=True),
    "front": dict(eye=at(11.2, -14.6, 1.65), to=at(8.6, .0, 1.65), lens=24, shift=.12, hour=16.3, ev=.35, lamps=True),
    "side": dict(eye=at(25.2, 19.6, 1.65), to=at(12.2, 7.4, 1.65), lens=26, shift=.08, hour=9.4, ev=.35, lamps=True),
    "living": dict(eye=at(8.75, 6.0, 1.75), to=at(8.25, 11.4, 1.75), lens=21, shift=-.05, hour=6.7, ev=4.2, white=4800, room="ground/yasam_alani,ground/yemek_bolumu"),
    "dining": dict(eye=at(11.95, 6.95, 1.95), to=at(14.0, 10.4, 1.95), lens=21, shift=-.06, hour=7.6, ev=4.1, white=4900, room="ground/yemek_bolumu,ground/yasam_alani"),
    "kitchen": dict(eye=at(15.35, 5.45, 1.95), to=at(12.35, 2.55, 1.95), lens=20, shift=-.07, hour=10.0, ev=4.7, white=5300, room="ground/mutfak"),
    "bed": dict(eye=at(10.75, 8.05, 4.9), to=at(8.75, 10.6, 4.9), lens=20, shift=-.07, hour=6.9, ev=4.3, white=4900, room="first/yatak_od"),
    "bed_two": dict(eye=at(12.42, 10.62, 4.95), to=at(14.6, 8.05, 4.95), lens=20, shift=-.08, hour=8.4, ev=4.4, white=5000, room="first/yatak_od3"),
    "bed_twin": dict(eye=at(12.55, 2.12, 4.95), to=at(14.5, 4.6, 4.95), lens=20, shift=-.08, hour=9.6, ev=4.5, white=5000, room="first/yatak_od2"),
    "hall": dict(eye=at(11.2, .62, 2.05), to=at(9.75, 5.2, 2.05), lens=19, shift=-.05, hour=15.8, ev=5.0, white=4700, lamps=True, room="ground/hol,ground/yasam_alani"),
    "bath": dict(eye=at(8.52, 2.98, 4.95), to=at(6.6, 2.02, 4.95), lens=21, shift=-.08, hour=9.0, ev=6.0, white=4300, lamps=True, more=2, room="first/banyo2"),
    "close_table": dict(eye=at(9.55, 6.95, 1.42), to=at(8.32, 8.62, 1.08), lens=60, hour=6.7, ev=4.2, white=4900, level=False, stop=3.5, room="ground/yasam_alani"),
    "close_bed": dict(eye=at(9.85, 9.15, 4.75), to=at(7.98, 10.12, 4.22), lens=55, hour=6.9, ev=4.6, white=4900, level=False, stop=5.0, room="first/yatak_od"),
    "close_basin": dict(eye=at(8.30, 2.72, 4.86), to=at(6.75, 2.62, 4.62), lens=38, hour=9.0, ev=6.2, white=4300, level=False, stop=5.6, lamps=True, more=2, room="first/banyo2"),
}
