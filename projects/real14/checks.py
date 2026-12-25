"""real14: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, re, sys
import numpy as np
from shapely.geometry import box as bx
from projects.real14 import model as M
from clay import check as C

L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
flat = lambda p: np.ptp(p[:, 1]) < .004
up = lambda p: np.ptp(p[:, 0]) < .004
slant = lambda p: not flat(p) and not up(p)
Z = (0, 0, 1)
SYMB = "dimensions, levels, texts, axes, section marks"
COMMON = [(dict(layer="OLCU|ÖLÇÜ|Defpoints|OLCULENDIRME|M-OLCU|KOTLAR|YAZI|AKS|akslar|0\\.3|PAFTA ADI|SEMBOL|POZ|PASEMCON|MEKAN ADI|NOKTA|c05|FRAME 050"), SYMB), (dict(kind=["hatch", "text", "point"]), SYMB)]
FURN = (dict(layer="tefriş.*|TEFRIS|M-TEFRIS|bacas|DOĞRAMA|araba|ağaç|YESIL"), "furniture, kitchen and bathroom fittings, cars, plants")
PLASTER = (dict(layer="SıVA|SIVA"), "plaster line 2 cm outside the wall")
SWING = (dict(layer="kapı"), "door leaf drawn open and its swing; built closed in the same opening")
OUTLINE = (dict(layer="SıVA|SIVA", kind=["poly", "circle"]), PLASTER[1])      # on the plans plaster is always an outline; single lines on its layer are hatch and iron ladder
PLAN = COMMON + [FURN, OUTLINE, SWING, (dict(layer="0", kind=["poly", "circle"]), "sign of a floor drain")]
SECT = COMMON + [PLASTER]
AREA = (dict(layer="balkon"), "area lines of the permit 20 and 40 cm inside the outer edge (MOTIF, GUNESKIRAN: not counted as floor area); section A-A and the facades show one wall of 10 cm on the outer line")
HEATER = (dict(layer="duvar", block="90|ae"), "electric water heaters and boilers (furniture)")
COUNTER = (dict(layer="duvar|0|pencere", test=lambda p: L(p) < 1.6 and any(np.abs(p.mean(0) - c).max() < .5 for c in ((.72, 17.55), (.78, 14.07), (19.6, 17.55), (19.65, 14.07), (10.35, .77), (13.8, .74), (-.95, 14.16), (13.46, 17.1), (13.8, -.9)))), "end of the kitchen counter")
WALK = (dict(layer="merdiven|duvar", test=lambda p: slant(p) and len(p) < 4 or (15.5 < p[:, 0].min() and p[:, 0].max() < 18.1 and 6.6 < p[:, 1].min() and p[:, 1].max() < 8.2)), "walking line, break line and arrows of the stairs")
CIRC = (dict(layer="duvar|merdiven|0", kind="circle"), "start sign of a stair")
RAILIN = (dict(layer="merdiven", test=lambda p: L(p) < 5.3 and 9.9 < p[:, 1].min() and p[:, 1].max() < 10.3), "inner line of the stair guard: its core")
def one(why, *h): return (dict(handle=h), why)
NEVER = "a door with its swing stands here; the wall lines were never cut"
NEV2 = one(NEVER, "C8A81", "165F82", "165F7D")
PUMP = one("a door into the pump room stands here, mine", "16621D")
ONES = [(dict(layer="duvar", test=lambda p: len(p) == 5 and abs(L(p) - 1.5) < .02), "flue inside a chimney, under its cap"), one("chimney of the common terrace: 33 cm further south on the attic plan; built over its flue, as on both roof plans", "C470D"), one("living room door of floor 6: the plan draws it behind the upper steps of the inner stair, section A-A free beside them; built as in the section", "132CED", "132CF1"),
        PUMP, one("edge of the slab +24.00 where a chimney goes through it", "FD206", "FD188"), one("end of the gable wall in the gutter", "18548A", "C96A6"),
        one(NEVER, "16A6A9", "16A6A8", "16C301", "16A9EA", "16A9E9", "18207D", "181CB2", "181CB1", "181FE1", "181FE0", "132D3E", "132CE3"),
        one("walking line of the stair", "16A90C", "181F0E", "134D19", "134D1A", "134D27", "12E692", "12E6B9", "C94EC", "C94EB"),
        (dict(layer="merdiven", test=lambda p: up(p) and abs(L(p) - 1.4) < .01), "end of a riser under the stair guard"), (dict(layer="duvar", test=lambda p: L(p) < .21 and abs(p[0, 0] - 10.15) < .01), "joint in a wall"),
        one("front line of the wall drawn on across the window strips: the edge of the first floor below; facades and sections leave the strips open from floor to floor", *"1795E4 1795EB 1795EA 1795EC 1795E9 1795E5 1795E6 1792DE 17928D 13310F 133116 133115 133117 133114 133111 133110 132E08 132DB7".split()),
        one("guard of the inner stair drawn on to the wall; on the attic plan it ends at the turn, the upper steps pass over it", "134D34", "134D2C"),
        one("gable wall at the eaves: it ends under the roof, below the cut", "C96A9", "C45CF"), one("inner line of the parapet beside the fire stair", "C4656"),
        one("column and opening at the head of the fire stair, whose walls end at +22.40, below the cut", "189E30", "18541D", "185431", "185430", "1853FD", "18542F"),
        one("shaft of the lift under the platform of its machine", "FD3AB", "FD3AD"), one("column 5 cm out of the wall, taken flush", "FD313", "FD317"), (dict(layer="baca"), "flues inside the chimney, under its cap"),
        one("handrail 9 cm wide on the guard between the two runs of the inner stair; the guard is built 15 cm wide as drawn", "C4700", "C948A"), one("outer line of the roof storey, 2 cm inside the band of the parapet", "10263C"),
        NEV2, one("left edge of the hatch, drawn 28 cm further south than its two ends", "C4740"), one("door leaf drawn open and its swing", "16A908", "16A909", "181F0A", "181F0B"), one("end of the kitchen counter", "16A858", "16A859", "181E5A", "181E5B")]
EAST_ROW = (dict(layer="pencere", test=lambda p: p[:, 0].min() > 18 and 11.2 < p[:, 1].min() and p[:, 1].max() < 13.4), "solar collectors of the eastern row: set 60 cm further in, on the plan they hang over the gutter")
GR = [AREA, HEATER, COUNTER, WALK, CIRC, RAILIN, *ONES]
FLUE = (dict(layer="baca"), "flues inside the chimney, under its cap")
TOPS = [one("wall under the roof; its drawn end looks out at the edge of the roof or of a chimney", "C4542", "C969A", "C9693", "C96A7", "C969B", "C4524", "136A32", "C44D0", "C969C", "135574"), (dict(layer="duvar|pencere|merdiven", test=lambda p: 5.9 < p[:, 0].min() and p[:, 0].max() < 15.6 and 8.6 < p[:, 1].min() and p[:, 1].max() < 14.0 and L(p) > .9 and up(p) or flat(p) and abs(p[0, 1] - 8.795) < .01), "end of a wall line under the slab of the stair hall, behind a chimney; middle line of a window"), (dict(layer="ROL_CEPHE"), "lines of the roof tiles"), FLUE, (dict(layer="duvar", test=lambda p: L(p) < .85), "inside of an air shaft, under its cap"), (dict(layer="0", test=lambda p: L(p) < .7), "chimney and smoke flue below the slab"), (dict(layer="pencere", test=lambda p: L(p) > .4 and (p[:, 0].max() < 4.1 or p[:, 0].min() > 16)), "solar collectors: 13 to 60 cm beside their place on the other roof plan"), (dict(layer="duvar", test=lambda p: up(p) and abs(p[0, 0] - 14.33) < .01 or flat(p) and abs(p[0, 1] - 11.875) < .01 or flat(p) and abs(p[0, 1] - 6.045) < .01 or up(p) and abs(p[0, 0] - 18.7) < .01), "plaster line; inner line of the wall round the fire stair, 20 cm thick on the attic plan"), (dict(layer="duvar", test=lambda p: abs(p.mean(0)[1] - 15.092) < .01 or abs(p.mean(0)[0] - 13.105) < .02), "walls of the stair hall 15 cm nearer than on the attic plan")]
SITE = [(dict(layer="ROL_CEPHE"), "lines of the roof tiles"), PLASTER, FURN, FLUE, (dict(layer="TARAMA|0", test=lambda p: p[:, 0].max() < -20 or p[:, 0].min() > 34.5), "land section and sections beside the plan"), (dict(layer="pencere|balkon|merdiven|duvar", test=lambda p: L(p) < .25), "short lines"), (dict(layer="arsa"), "septic tanks (FOSEPTIK) below the ground; the clay shows their covers"), (dict(layer="duvar", test=lambda p: p[:, 1].max() < 1.4 and 11 < p[:, 0].mean() < 13), "sign of a hand cart or bin at the south wall"), (dict(layer="duvar", test=lambda p: 50.8 < p[:, 1].mean() < 52.8 and 4 < p[:, 0].min() and p[:, 0].max() < 10.8), "walking line and break line of the shelter stair"), (dict(layer="duvar", test=lambda p: p[:, 0].min() > 20.8 and 49.5 < p[:, 1].mean() < 52.5), "inner line of the light well under its grating"),
        (dict(layer="duvar|balkon|pencere|merdiven|0|kolon", test=lambda p: any(np.all((np.abs(q - [10.15, 8.95]) < [12.6, 11.2])) for f in M.PLACE.values() for q in [f.into(p)])), "roofs of the blocks at 1:200, an older state in places; compared line by line on their own roof plans 1:50")]
SHEL = [(dict(layer="duvar", handle=("C8AA0", "C8AC4", "1661C9", "1661E7", "166349", "1661CF")), "edge of the compacted earth round the shelter"), (dict(layer="0", test=slant), "break line and arrow of the stair"), (dict(layer="0", kind="line"), "walking line, door leaves, partition in the double WC")]
IRON = one("hatch and iron ladder: 13 cm further south than on the attic plan, where they stand clear of the smoke flue", *"C9542 C9543 C9544 C9545 C9546 C9547 C9549 C954A C954B C954C".split())
OWN = dict(shelter=[(dict(layer="SıVA|SIVA"), "dimension lines, door leaves and their swings: this sheet has them on the plaster layer; looked at one by one")] + SHEL + [NEV2, PUMP], A_ground=GR, B_ground=GR, A_floor1=GR, B_floor3=GR, A_floor6=GR, A_roof=[(dict(layer="ROL_CEPHE"), "lines of the roof tiles"), EAST_ROW] + GR, A_top=[IRON] + TOPS + GR, B_roof=GR, B_top=TOPS + GR)
EXTRA = [("*railing*", "railing"), ("*guard*", "guard"), ("*stair*", "stair"), ("site/*", "ground: site plan"), ("*glass*", "glass"), ("*frames", "frames"), ("*door*", "door frames and fields")]
EXTRA += [("*chimneys", "place and size from the roof plans, one cap 5 cm out as on the facades; the facades draw only some of them"), ("*air shafts", "place and size from the roof plans; top as on section A-A"), ("*balcony walls", "inner face of the 10 cm wall (section A-A); south end as on the plans"), ("*lift head", "platform +22.50 of section B-B"), ("*ladder*", "rungs"), ("*hatch", "yellow sign with the ladder on the roof plan"), ("*smoke flue", "10 cm partition of the attic plan")]
ON_FACADE = [("*walls and columns", "corners, openings and strips where the plans draw them; this facade keeps older places"), ("*window sills", "with their window, at its place on the plan"), ("*parapet", "corners of the parapet: outline of the roof plan"), ("*gable roof", "ends of the roof and the two terraces cut into it: roof plan"), ("*attic/walls", "walls of the attic seen over the parapet: attic plan"), ("*slab", "front edge of the floors: corners of the plan, lower end of the strips as in section B-B")]
ON_SECTION = [("*walls and columns", "corners, columns and openings behind the cut; the section draws only some of them"), ("*attic/walls", "attic walls and gable behind the cut"), ("*slab", "slab edges at the lift doors and behind the cut; earth fill"), ("*lift pit", "pit seen behind the cut"), ("*gable roof", "end of the roof behind the cut"), ("*parapet", "corners of the parapet behind the cut"), ("*skylight", "roof plan")]
ON_SITE = [("block*", "fire stair 1:50; the site plan draws it 30 cm shorter on A and leaves it out on B"), ("*light well", "rim of the light well")]
ON_ROOF = [("*gable roof", "ridge, eaves 60 cm behind the parapet (section A-A) and the edges of the cut"), ("*slab", "front edge below the parapet"), ("*parapet", "groove under the ribs")]
EARTH = (dict(layer="TARAMA", test=lambda p: p[:, 1].max() < .75 and (np.ptp(p[:, 0]) > 1.4 or p[:, 1].min() > .4)), "natural ground (arazi kesiti), ground line and floor line; the land section says that +-0.00 of each block lies on the natural ground")
OPENS = (dict(layer="TARAMA", test=lambda p: slant(p) and L(p) < 2.4), "sign how a sash opens, arrows of the levels")
MARKS = (dict(layer="TARAMA", test=lambda p: flat(p) and L(p) < .7 and (p[0, 1] > 25.45 or p[0, 1] < 1.45)), "marks of the levels, leader of the word yagmur olugu")
PLINTH = (dict(layer="TARAMA|0", test=lambda p: up(p) and p[:, 1].max() < 3.55 and p[:, 1].min() < .1), "ends of the downpipes and corners below the terrace")
NICHES = (dict(layer="TARAMA", test=lambda p: up(p) and p[:, 1].max() > 18 and p[:, 1].min() < 3.3 or up(p) and (2.7 < L(p) < 3.45 or 3.1 < p[:, 1].min() < 3.3)), "side lines of the window strips: drawn on over the edge of the first floor slab; section B-B closes the strips there")
def spot(u, z0, z1, why, tol=.03, layer="TARAMA|0|duvar"): return (dict(layer=layer, test=lambda p: any(abs(p[:, 0].mean() - a) < tol for a in np.atleast_1d(u)) and p[:, 1].min() > z0 - .05 and p[:, 1].max() < z1 + .05), why)
def area(u0, z0, u1, z1, why, layer=".*"): return (dict(layer=layer, test=lambda p: p[:, 0].min() > u0 and p[:, 0].max() < u1 and p[:, 1].min() > z0 and p[:, 1].max() < z1), why)
GHOST = "opening of an older ground floor; the plan has none here"
CHIM = "chimneys: drawn up to +22.90, written +22.70 on all roof plans; the air shafts end at +25.78 on section A-A and the south facade, 26 cm higher on the others"
def chim(*u): return (dict(layer="TARAMA|duvar", test=lambda p: L(p) < 1.25 and p[:, 1].min() > 22.35 and any(a - .06 < p[:, 0].min() and p[:, 0].max() < b + .06 for a, b in u)), CHIM)
SOFFIT = "lower edge of the first floor; the wall runs straight through here, floor and wall lie in one plane"
OLD = "side line of a window strip at its older place (this facade draws the windows 20 to 33 cm beside the plan)"
OWN_F = dict(
    south=[chim((-1.5, -.7), (9.37, 10.52), (21.0, 21.8), (13.75, 14.55), (8.5, 9.3), (11.0, 11.8)), area(15.9, 3.15, 20.5, 3.25, SOFFIT), area(4.8, 22.3, 6.2, 23.7, "attic window 5 cm beside its place on the plan"), area(14.1, 22.3, 15.6, 23.7, "attic window: lower edge hidden behind the parapet"), spot(18.0, 22.3, 23.3, "edge of the attic flat: its wall goes on in one plane as gable of the roof"),area(5.0, .9, 6.0, 3.0, GHOST), area(14.3, .9, 15.25, 3.0, GHOST), spot(17.65, 3.1, 22.5, "east edge of the fire stair on an older plan; built 1.15 m further east", .02), spot([18.6, 19.9], 3.1, 21.3, "side lines of a window strip that the plan does not have: the wall is flat here"), spot([6.21, 14.16], 22.3, 24, "edges of the stair hall: its wall lies in one plane with the gable wall")],
    west=[chim((-15.9, -15.05), (.65, 1.55), (-17.95, -17.3), (-4.85, -4.2), (-13.85, -12.95), (-12.35, -11.45)), area(-20, 25.4, -13, 25.6, "ends of the ridge line and of the level mark"), spot(-8.445, 21.1, 22.5, "corner line of the parapet"), spot(-15.09, 22.3, 24.0, "edge of the stair hall, drawn through the roof"), spot(-8.445, 3.1, 21.3, "south end of the long balconies: 20 cm further south on all floor plans"), area(-11.0, 22.3, -10.7, 25.6, "wall between roof and small terrace, 60 cm north of its place on the plans and up to the ridge"), area(-15.6, 23.85, -8.3, 24.05, "slab over the stair hall, drawn through the roof"), spot([-15.29, -8.84, -19.795], 22.3, 25.6, "edges of the stair hall and end of the roof, drawn through the roof")],
    east=[chim((15.05, 15.95), (-1.55, -.65), (17.3, 17.95), (4.2, 4.85), (12.95, 13.85), (11.45, 12.35), (9.9, 10.8)), area(13, 25.4, 20, 25.6, "ends of the ridge line and of the level mark"), spot(8.84, 19.3, 21.3, "short line on the balcony"), area(11.4, 22.3, 12.3, 24.6, "air shaft beside the stair hall as on the roof of block B, drawn through the roof"), area(5.9, 3.15, 8.3, 3.25, SOFFIT), spot([5.6, 1.75, 3.05, 4.3], 3.1, 21.3, OLD), spot(-.1, 3.1, 21.3, "north end of the south-eastern balcony; on all plans it runs on to y = 0.80"), spot([8.44, 15.09], 21.1, 24.0, "corner line of the parapet; edge of the stair hall, drawn through the roof"), spot(8.445, 3.1, 21.3, "south end of the long balconies: 20 cm further south on all floor plans"), area(10.7, 22.3, 11.0, 25.6, "wall between roof and small terrace; it stands on the west side only"), area(8.3, 23.85, 15.6, 24.05, "slab over the stair hall, drawn through the roof"), spot([15.29, 8.84, 8.645, 19.795], 22.3, 25.6, "edges of the stair hall and end of the roof, drawn through the roof"), area(1.6, .9, 3.1, 3.0, "window 1.30 wide here, 1.18 on the plan")],
    north=[chim((-21.8, -21.0), (.7, 1.5), (-7.05, -5.75), (-13.8, -13.25), (-11.85, -11.0), (-9.3, -8.5)), area(-17.5, 22.3, -17.1, 23.6, "side wall of the north terrace on an older plan"), area(-14.3, 22.3, -13.8, 24.5, "side wall of the north terrace on an older plan"), area(-16.5, 22.3, -14.6, 23.7, "door and window of the north terrace: mirrored here, the attic plan has them elsewhere"), area(-14.0, 23.85, -5.5, 24.05, "slab over the stair hall, drawn through the roof"), spot([-7.2, -6.5], 22.3, 25.0, "edge of the stair hall at an older place"), area(-14.4, 23.85, -13.2, 24.05, "slab over the stair hall behind the air shaft")])
LIFTS = "lift shaft 20 to 30 cm further south on this section than on all plans"
AXES = (dict(layer="TARAMA|0", test=lambda p: up(p) and L(p) > 20), "axes")
LEVEL = (dict(layer="TARAMA|0|duvar", test=lambda p: flat(p) and L(p) < 2.0 and (p[:, 1].min() < 1.45 or p[:, 1].max() > 25.45 or p[:, 0].max() < -18.6 or 22.8 > p[0, 1] > 22.38)), "marks of the levels, words with a leader")
SMALL = (dict(layer="TARAMA|0|duvar", test=lambda p: L(p) < .36), "small strokes: plaster joints, hatches, leaders")
AXC = (dict(layer="TARAMA|0", kind="circle"), "axes")
def dims(*u): return (dict(layer="TARAMA|0", test=lambda p: up(p) and any(abs(p[0, 0] - a) < .025 for a in u) or flat(p) and L(p) < .42 and any(p[:, 0].min() < a < p[:, 0].max() for a in u)), "dimension lines")
def comb(*b): return [area(*q, "list of the floor and roof layers beside the section") for q in b]
def doorsign(*u): return (dict(layer="TARAMA", test=lambda p: any(a - .02 < p[:, 0].min() and p[:, 0].max() < a + .83 for a in u) and .3 < L(p) < 6.6 and .45 < p[:, 1].min()), "room door drawn 20 to 45 cm beside its place, with the sign of a balcony door and 2.40 high; plan 90/210")
OWN_S = dict(
    aa=[one("roof where the smoke flue goes through it", "C976F"), (dict(layer="TARAMA", test=lambda p: abs(L(p) - 9.55) < .03), "edge of the landing behind the flight; the solid guard covers it"), (dict(layer="TARAMA", test=lambda p: abs(L(p) - 10.83) < .02), "underside of the flight, 2 cm beside its place where it meets the landing"), one("list of the wall layers beside the section", "C887F", "10055A"), AXES, AXC, LEVEL, SMALL, dims(.96, 2.19, 13.05), *comb((1.3, 21.2, 1.8, 23.6), (17.1, 22.6, 17.45, 26.2), (2.4, 3.3, 2.8, 5.3), (3.3, .4, 3.7, 1.95), (15.9, 12.2, 16.3, 14.4), (.4, 12.4, .8, 13.3), (-1.0, 10.8, -.1, 12.0)), chim((-1.5, -.6), (21.0, 21.85), (13.7, 14.6), (20.5, 22.3), (8.4, 9.4), (10.9, 11.9)), comb((18.1, 21.3, 18.3, 23.6))[0], EARTH, PLINTH, OPENS,
        doorsign(5.02, 14.47, 3.38), area(4.2, 18.45, 6.25, 21.55, "inner stair of the flat: 18 risers on this section, 19 riser lines on the plan"), area(7.5, .4, 13.2, 4.7, "first flight: 19 risers from x = 7.60 on this section; 18 from x = 7.93 on the ground floor plan"), (dict(layer="TARAMA", test=lambda p: flat(p) and 7.4 < p[:, 0].min() and p[:, 0].max() < 9.8 and L(p) < 2.4), "edge of the landing behind the flight; the solid guard covers it"),
        (dict(layer="TARAMA", test=lambda p: up(p) and min(abs(p[0, 0] + 1.8), abs(p[0, 0] + 1.77), abs(p[0, 0] - 22.1), abs(p[0, 0] - 22.07)) < .012), "edge of the kitchen wall: its foot stands behind the end of the balcony wall"), (dict(layer="TARAMA", test=lambda p: L(p) > 4.5 and np.ptp(p[:, 1]) < 2.75 and (p[:, 0].max() < 0 or p[:, 0].min() > 20.3)), "plaster line 3 cm inside the balcony"), spot([-.2, 20.5], -.05, 3.3, "downpipe seen beside the wall"), (dict(layer="TARAMA", test=lambda p: up(p) and L(p) < 1.0 and 7 < p[0, 0] < 13), "posts of the rail 5 cm beside their place in the model"), (dict(layer="TARAMA", test=lambda p: L(p) < .35 and p[:, 1].min() > 21.4), "small strokes of the roof"), (dict(layer="TARAMA", test=lambda p: slant(p) and 7 < p[:, 0].min() and p[:, 0].max() < 13.3), "plaster under the flight")],
    bb=[(dict(layer="TARAMA", test=lambda p: abs(L(p) - 14.54) < .03), "guard between landing and flight: 30 cm thick here, 20 cm on the plans; it runs down to the lower flight as a cladding"), one("end of the slab at an air shaft", "1383F6", "13EF7C"), one("dimension line", "C7339", "13EF7A"), AXES, AXC, LEVEL, SMALL, dims(-18.84, -18.44, -14.49, -10.84, -9.42, -7.95, .45, .95, -17.24, -16.49, -.51, -10.39), *comb((-16.3, 12.4 - .1, -15.85, 14.4), (-19.1, 10.8, -18.5, 11.8), (-20.3, 9.4, -19.7, 10.4), (-6.0, 3.3, -5.6, 5.3), (-16.0, 23.7, -15.6, 27.3), (-1.2, 21.2, -.8, 23.5)), chim((-14.0, -13.15), (-12.55, -11.65), (-5.05, -4.4), (.45, 1.35), (-18.15, -17.45), (-16.15, -15.45)), EARTH, PLINTH, OPENS,
        (dict(layer="TARAMA", test=lambda p: up(p) and any(abs(p[0, 0] - a) < .02 for a in (1.25, .55, -4.94, -4.49, -15.59, -16.04, -18.04, -17.59)) and p[:, 1].min() > 21.4), CHIM), area(-20, 25.35, -8.5, 25.55, "ridge of the roof: it lies 44 cm behind the cut and 13 cm higher"), (dict(layer="TARAMA", test=lambda p: any(abs(p[0, 0] - a) < .06 for a in (-15.29, -15.09, -1.07)) and up(p) and p[:, 1].min() > 21.4), "north wall of the stair hall 15 cm nearer on this section"), area(-15.6, 23.85, -8.2, 24.05, "edge of the slab over the stair hall"),
        (dict(layer="TARAMA|0", test=lambda p: up(p) and min(abs(p[0, 0] + a) for a in (13.44, 13.24, 11.64, 11.44)) < .03 or p[:, 1].max() < -.05), LIFTS + "; its foundation, beams of 25 x 60 cm below -1.10"), (dict(layer="TARAMA|0", test=lambda p: -11.75 < p[:, 0].min() and p[:, 0].max() < -11.2 and L(p) < .6), LIFTS), (dict(layer="TARAMA|0", test=lambda p: -13.8 < p[:, 0].min() and p[:, 0].max() < -13.0 and L(p) < .6), LIFTS),
        (dict(layer="TARAMA", test=lambda p: -10.35 < p[:, 0].min() and p[:, 0].max() < -9.9), "guard between landing and flight: 30 cm thick here, 20 cm on the plans; it runs down to the lower flight as a cladding"), (dict(layer="TARAMA", test=lambda p: L(p) > 2.5 and -10.4 < p[:, 0].max() < -9.8), "guard and plaster of the landing"), (dict(layer="TARAMA", test=lambda p: flat(p) and -10.1 < p[:, 0].min() and p[:, 0].max() < -8.5 and L(p) < 1.6), "front edges of the steps behind the cut: 16.6 cm apart here, the flight has 15.5 on section A-A"),
        (dict(layer="0", test=lambda p: -7.98 < p[:, 0].min() and p[:, 0].max() < -7.4 and L(p) < 2.7), "pane in the bathroom door"), (dict(layer="TARAMA", test=lambda p: flat(p) and abs(p[0, 1] - 21.53) < .02), "finish of the terrace, 3 cm over the slab"), area(-4.4, .45, -3.4, 2.65, "door to the kitchen 10 cm beside its place on the ground floor plan"), spot([-18.1, .2, -18.05], -.1, 3.3, "downpipe seen beside the wall")])
FACADE = [one("roof of the south facade repeated here without turning it round: the two slopes differ by 3 to 8 cm", "C99E5", "C99E6"), one("edge of the fire stair drawn on the inner face of its wall", "136E3E", "136E40"), one("second frame drawn 5 cm outside two of the windows", "C7915", "C78D5"), EARTH, OPENS, MARKS, PLINTH, NICHES, one(SOFFIT, "C7A3F", "10215D"), one("ridge of the roof behind an air shaft", "C9A21", "C99DB"), one("edge of the slab over the stair hall, behind an air shaft", "EC5A0", "EC5A1"), one("floor line drawn on the balcony", "101FD9"), one("second frame drawn 5 cm outside a ground floor window", "136E5B", "102175")]
# ---- heights: storeys are drawn 2.95 and written 3.00 (model.ZT puts the 5 cm into the lintel zone); steps and rails spread them evenly
_d, _t = np.array(M.ZT).T
even = lambda q: np.c_[q[:, 0], np.where(q[:, 1] > 21.5, q[:, 1], .5 + (np.interp(q[:, 1], _t, _d) - .5) * 3 / 2.95)]
STEPS = "the 5 cm that every storey is drawn too low, spread evenly over the steps"
def carry(a, b): return lambda q: np.c_[b[0] + (q[:, 0] - a[0]) * (b[1] - b[0]) / (a[1] - a[0]), q[:, 1]]
PLACE = "openings stand where the plans draw them; this facade keeps an older place"
def moves(side, first=1, last=6):
    """openings whose place differs between plan and facade: (from, to on the facade; from, to in the plan), first the floors 1 to 6, then the ground floor"""
    up_ = dict(south=[((18.60, 19.90), (18.80, 20.10))], east=[((1.7475, 3.0475), (2.075, 3.375)), ((4.305, 5.605), (4.503, 5.803)), ((8.945, 9.745), (9.20, 10.0)), ((10.095, 11.395), (10.345, 11.645))]).get(side, [])
    low = dict(south=[((10.345, 11.145), (9.17, 9.97)), ((17.43, 18.73), (18.845, 20.145))], west=[((-12.845, -11.545), (-11.395, -10.095)), ((-16.443, -15.143), (-16.193, -14.893))], east=[((5.295, 6.595), (4.60, 5.90)), ((8.945, 9.745), (9.20, 10.0)), ((11.55, 12.85), (10.095, 11.395)), ((15.143, 16.443), (15.393, 16.693))], north=[((-9.175, -7.875), (-9.063, -7.763))]).get(side, [])
    return [((a[0] - .06, 3.55, a[1] + .06, 21.6), carry(a, b), PLACE) for a, b in up_] + ([((16.40, 4.3, 17.30, 21.0), lambda q: q + [1.15, 0], "openings of the fire stair: 1.15 m further east on all plans")] if side == "south" else []) + [((a[0] - .06, .4, a[1] + .06, 3.15), carry(a, b), PLACE) for a, b in low]


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True); d, sh = M.load(); w = M.build(); R = []
    G = {b: [p for p in M.block_parts(b)] for b in "AB"}; want = lambda k: only in (None, k); st = lambda ps, *s: [p for p in ps if any(re.match(q, p.storey) for q in s)]
    png = lambda n: f"{out}/overlays/{n}.png"
    cmp = lambda n, k, parts, view, box, rules, **q: R.append(C.compare(n, sh[k], parts, view, box, OWN.get(k, []) + rules, EXTRA + (ON_FACADE if k[2:] in OWN_F else ON_SECTION if k[2:] in OWN_S else ON_SITE if k == "site" else ON_ROOF if k[2:] in ("roof", "top") else []), **{"joints": False, **q}, out=png(n.replace(" ", "_"))))
    P = lambda ps, *names, z=99: ([p for p in ps if any(re.search(n, p.name) for n in names)], C.View.plan(z)); big = (-2.3, -2.3, 22.6, 20.2); gr = (-1.9, -1.9, 22.2, 19.8)
    seen = ("stair", "railing", "sills", "guard", "ladder", "steps", "ramp", "terraces", "collectors", "hatch"); floor = lambda n, k, b, s_, z, box=big, *more, **q: cmp(n, k, st(G[b], s_), C.View.plan(z), box, PLAN, also=[P(st(G[b], s_), *seen)] + list(more), **q)
    if want("ground"): floor("ground floor plan", "A_ground", "A", "0", 2.0, gr)
    if want("groundB"): floor("ground floor plan block B", "B_ground", "B", "0", 2.0, gr)
    if want("floor1"): floor("typical floor plan", "A_floor1", "A", "1", 5.0)
    if want("floorB"): floor("typical floor plan block B", "B_floor3", "B", "3", 11.0)
    if want("floor6"): floor("floor 6 plan block A", "A_floor6", "A", "6", 20.0)
    if want("attic"): floor("attic plan block A", "A_roof", "A", "7", 22.7, big, P(st(G["A"], "6"), "stair"), P(st(G["A"], "7"), "slab over", "ladder"), P(st(G["A"], "7"), "chimneys", "^parapet", "walls of the fire", z=22.3))
    if want("roofB"): floor("roof storey plan block B", "B_roof", "B", "7", 22.7, big, P(st(G["B"], "6"), "stair"), P(st(G["B"], "7"), "slab over", "ladder"), P(st(G["B"], "7"), "chimneys", "^parapet", z=22.3))
    if want("topA"): cmp("roof plan block A", "A_top", st(G["A"], "7"), C.View.plan(99), big, PLAN, also=[P(st(G["A"], "7"), "slab over", "ladder"), P(st(G["A"], "7"), "walls$", "gable$"), P(st(G["A"], "7"), "skylight", "guard"), P(st(G["A"], "7"), "chimneys", "air shafts", "^parapet", "walls of the fire", z=22.3)])
    if want("topB"): cmp("roof plan block B", "B_top", st(G["B"], "7"), C.View.plan(99), big, PLAN, also=[P(st(G["B"], "7"), "slab over", "ladder", "rim"), P(st(G["B"], "7"), "walls"), P(st(G["B"], "7"), "skylight"), P(st(G["B"], "7"), "chimneys", "air shafts", "^parapet", z=22.3)])
    for b in "AB":
        for k, u, x0, x1 in (("south", (1, 0, 0), -2.3, 22.6), ("west", (0, -1, 0), -20.2, 2.3), ("north", (-1, 0, 0), -22.6, 2.3), ("east", (0, 1, 0), -2.3, 20.2)):
            if want(k + b): cmp(f"{k} facade block {b}", f"{b}_{k}", G[b], C.View(u, Z), (x0, .03, x1, 26.2), OWN_F[k] + FACADE + COMMON, moved=moves(k))
        if want("aa" + b): cmp(f"section AA block {b}", f"{b}_aa", G[b], C.View((1, 0, 0), Z, near=-M.CUT_AA), (-2.3, -1.4, 22.6, 26.2), OWN_S["aa"] + SECT, tol=.036, moved=[((4, .5, 15, 23.2), even, STEPS)])
        if want("bb" + b): cmp(f"section BB block {b}", f"{b}_bb", G[b], C.View((0, -1, 0), Z, near=-M.CUT_BB), (-20.2, -1.9, 2.3, 26.2), OWN_S["bb"] + SECT, tol=.036, moved=[((-11.8, .5, -8.6, 23.2), even, STEPS), ((-13.5, -1.3, -13.2, 21.6), lambda q: q + [-.302, 0], LIFTS), ((-11.7, -1.3, -11.4, 21.6), lambda q: q + [-.205, 0], LIFTS)])
    from projects.real14 import ground as G, shelter as H; site = [p for p in w.parts if p.group in ("site", "shelter")]
    if want("shelter"):
        f = H.PLACE; loc = w.home(f, "shelter"); cmp("shelter plan", "shelter", loc, C.View.plan(-1.05), (-9.7, -11.2, 13.2, 3.2), PLAN, also=[P(loc, "stair", "light well", "grating", "glass", "frames")])
    if want("site"): cmp("site plan", "site", w.parts, C.View.plan(99), (-24, -21, 37, 98), SITE + COMMON, joints=True, px=3000, known=[H.PLACE.geom(H.OUT), G.INNER, G.OUTER, G.CAR, G.DRIVE], also=[P(w.parts, "^stair$", "covers"), P([p for p in w.parts if p.storey == "7 attic"], "slab over", "skylight", "walls", "hatch"), P([p for p in w.parts if p.storey == "7 attic"], "^parapet")])
    if want("levels"): levels(sh, w, G)
    return R


def levels(sh, w, G):
    """every written level against the model"""
    from clay import shots; r = []
    for b in "AB":
        B = [p for p in M.block_parts(b)]; V = dict(south=C.View((1, 0, 0), Z), west=C.View((0, -1, 0), Z), north=C.View((-1, 0, 0), Z), east=C.View((0, 1, 0), Z), aa=C.View((1, 0, 0), Z, near=-M.CUT_AA), bb=C.View((0, -1, 0), Z, near=-M.CUT_BB))
        for k, v in V.items(): r += C.marks_side(sh[f"{b}_{k}"], B, v)
        for k, z in dict(ground=2.0, floor1=5.0, floor2=8.0, floor3=11.0, floor4=14.0, floor5=17.0, floor6=20.0, roof=22.95, top=99).items(): s = sh[f"{b}_{k}"]; r += C.marks_plan(s, shots.cut(M_(B), (0, 0, z), (0, 0, 1)).parts, s.ents(kind="circle", layer="KOTLAR"), reach=1.2, near=(0, .15, .3, .5, .9))
    ok = [x for x in r if x[3]]; print(f"  level marks: {len(ok)} of {len(r)} agree within 4 cm"); [print("   level", *x[:3], "<<<") for x in r if not x[3]]
    for n, (x, y, z) in G.CORNER.items(): print(f"   level corner {n}: written {z:+.2f}, model {G.level(x, y):+.2f}")


def M_(parts):
    from clay.world import World
    q = World(); q.parts = list(parts); return q


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
