"""real07: the cameras, the same in every style. hour: sun time on 21 June (or on day `day` of the year); ev, white: exposure and white balance as a photographer sets them; room: what has to be furnished;
more: how many times the usual samples (evening pictures with many small lamps); by day the light meter of dress/shot.py sets exposure and white itself: bright = stops more or less than it says, dim = lamps weaker by day"""
from projects.real07.scene import at

VIEWS = {
    "garden": dict(eye=at(19.8, 24.0, 1.65), to=at(9.9, 10.4, 1.65), lens=24, shift=.17, day=130, hour=7.5, ev=1.35, white=5700, bright=-.2, lamps=True, dim=.12),
    "dusk": dict(eye=at(19.8, 24.0, 1.65), to=at(9.9, 10.4, 1.65), lens=24, shift=.17, hour=19.62, ev=7.5, white=5600, lamps=True, more=4),
    "pool": dict(eye=at(10.6, 25.2, 1.6), to=at(10.5, 12.0, 1.6), lens=20, shift=.14, day=130, hour=7.5, ev=1.25, white=5700, bright=-.2, lamps=True, dim=.12),
    "front": dict(eye=at(4.4, -15.0, 1.65), to=at(6.6, .0, 1.65), lens=25, shift=.20, hour=16.3, ev=0.85, white=5700, bright=-.2, lamps=True, dim=.12),
    "side": dict(eye=at(24.9, 18.4, 1.65), to=at(12.4, 7.2, 1.65), lens=24, shift=.19, day=110, hour=9.3, ev=0.95, white=5700, bright=-.2, lamps=True, dim=.12),
    "living": dict(eye=at(8.75, 6.0, 1.75), to=at(8.25, 11.4, 1.75), lens=21, shift=-.05, hour=6.7, ev=4.2, white=4800, lamps=True, dim=0.4, room="ground/yasam_alani,ground/yemek_bolumu"),
    "dining": dict(eye=at(11.95, 6.95, 1.95), to=at(14.0, 10.4, 1.95), lens=21, shift=-.06, hour=7.6, ev=4.1, white=4900, lamps=True, dim=0.4, room="ground/yemek_bolumu,ground/yasam_alani"),
    "kitchen": dict(eye=at(15.45, 3.75, 1.75), to=at(12.35, 2.55, 1.75), lens=20, shift=-.05, hour=10.0, ev=4.7, white=5600, lamps=True, dim=0.5, room="ground/mutfak"),
    "bed": dict(eye=at(10.75, 8.05, 4.9), to=at(8.75, 10.6, 4.9), lens=20, shift=-.07, hour=6.9, ev=4.3, white=4900, lamps=True, dim=0.5, room="first/yatak_od"),
    "bed_two": dict(eye=at(12.35, 10.45, 4.75), to=at(15.0, 8.35, 4.75), lens=20, shift=-.08, hour=8.4, ev=4.5, white=5500, lamps=True, dim=0.6, room="first/yatak_od3"),
    "bed_twin": dict(eye=at(12.6, 2.05, 4.75), to=at(14.05, 4.75, 4.75), lens=20, shift=-.06, hour=8.2, ev=4.7, white=6200, lamps=True, dim=0.6, room="first/yatak_od2"),
    "hall": dict(eye=at(10.8, .95, 1.85), to=at(10.25, 5.2, 1.85), lens=22, shift=-.05, hour=15.8, ev=5.2, white=5700, lamps=True, dim=.35, room="ground/hol,ground/yasam_alani"),
    "bath": dict(eye=at(8.52, 2.98, 4.95), to=at(6.6, 2.02, 4.95), lens=21, shift=-.08, hour=9.0, ev=6.0, white=4500, lamps=True, more=2, room="first/banyo2"),
    "close_table": dict(eye=at(9.25, 6.75, 1.36), to=at(8.3, 8.65, 1.06), lens=60, hour=6.7, ev=4.2, white=4900, level=False, stop=3.5, lamps=True, dim=0.4, room="ground/yasam_alani"),
    "close_bed": dict(eye=at(9.85, 9.15, 4.75), to=at(7.98, 10.12, 4.22), lens=55, hour=6.9, ev=4.6, white=4900, level=False, stop=5.0, lamps=True, dim=0.5, room="first/yatak_od"),
    "close_basin": dict(eye=at(8.30, 2.72, 4.86), to=at(6.75, 2.62, 4.62), lens=38, hour=9.0, ev=6.2, white=4300, level=False, stop=5.6, lamps=True, more=2, room="first/banyo2"),
}
