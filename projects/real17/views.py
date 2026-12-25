"""real17: the cameras, the same in every style (keys as in real07/views.py). `on` = a place on the ground by eye height, `at` = a place in the building"""
from projects.real17.scene import at, on

VIEWS = {
    "corner": dict(eye=on(-18.6, -30.5), to=at(4.5, -8.5, 0), lens=25.5, shift=.29, hour=14.6, ev=.35, lamps=True),
    "front": dict(eye=on(-24.2, -11.8), to=at(0, -7.6, 0), lens=24, shift=.28, hour=16.6, ev=.35, lamps=True),
    "back": dict(eye=on(29.0, -26.5), to=at(9.0, -9.0, 0), lens=24, shift=.25, hour=9.2, ev=.35, lamps=True),
    "living": dict(eye=at(5.25, -10.3, 8.1), to=at(.6, -8.75, 8.1), lens=21, shift=-.07, hour=17.2, ev=5.6, white=5000, meter=False, nd=.32, room="second/salon2"),          # meter off: it holds the view through the window down to dusk
    "bed": dict(eye=at(9.27, -12.62, 8.1), to=at(12.9, -12.5, 8.1), lens=20, shift=-.18, hour=10.5, ev=4.3, white=4900, room="second/oda"),
    "bath": dict(eye=at(5.88, -12.29, 8.05), to=at(6.92, -13.28, 8.05), lens=18, shift=-.27, hour=12.0, ev=6.0, white=4500, lamps=True, more=2, room="second/banyo"),
}
