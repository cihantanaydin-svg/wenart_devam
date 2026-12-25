"""real18: the model laid over every sheet, both ways, with a written reason for every drawn line that is not in the model"""
import os, re, sys
import numpy as np
from dataclasses import replace
from projects.real18 import model as M, block as B
from clay import check as C, shots

L = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
flat = lambda p: np.ptp(p[:, 1]) < .004
up = lambda p: np.ptp(p[:, 0]) < .004
slant = lambda p: not flat(p) and not up(p)
Z = (0, 0, 1); HARD = r"07|Kolon"                     # layer 07 holds walls, slabs and beams, layer Kolon the columns
COMMON = [(dict(layer="Ölçü|OLC|Defpoints|RAK|05"), "dimensions, levels, section marks"), (dict(kind=["hatch", "text", "point"]), "texts, hatches")]
def one(why, *h): return (dict(handle=h), why)
def area(u0, z0, u1, z1, why, layer=".*", kind=None): return (dict(layer=layer, test=lambda p: p[:, 0].min() > u0 and p[:, 0].max() < u1 and p[:, 1].min() > z0 and p[:, 1].max() < z1), why)
PLAN = COMMON + [(dict(layer="Aks&Tefriş|M-TEF|TEF|KANAL"), "axes, bathroom and kitchen fittings, cars"), (dict(layer="0"), "tiles of the floors, ducts"), (dict(layer="Lay_X"), "area polygon of the room"),
                 (dict(layer="02", test=lambda p: len(p) > 5), "swing of a door, built closed"), (dict(layer="03_Yazı", kind="circle"), "number of the flat"), (dict(layer="02", test=lambda p: abs(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) - L(p)) < .02 and .55 < L(p) < 1.05), "door leaf drawn open")]
SECT = COMMON; FACADE = COMMON
inw = lambda x0, y0, x1, y1: (lambda p: p[:, 0].min() > x0 and p[:, 0].max() < x1 and p[:, 1].min() > y0 and p[:, 1].max() < y1)
INSTAIR = inw(4.1, 4.9, 6.9, 7.6)
STAIRS = [(dict(layer="02", test=lambda p: INSTAIR(p) and L(p) > 1.0), "face of the riser 3 cm behind the nosing; section A-A draws plain steps"),
          (dict(layer="Merd&Balkon", test=lambda p: INSTAIR(p) and (abs(p[0, 1] - 5.575) < .13 or flat(p) and abs(p[0, 1] - 6.925) < .01 or up(p) and abs(p[0, 0] - 6.45) < .01 or slant(p) and p[:, 1].max() < 6.2 and p[:, 0].min() < 5.85 or L(p) < .2)), "walking line with its arrow and start sign, break line")]
STEPS = (dict(layer="Merd&Balkon", test=lambda p: inw(-.6, 4.3, -.3, 5.6)(p)), "walking line of the steps")
RIM = (dict(layer="Merd&Balkon", test=lambda p: any(abs(p[:, 0] - a).max() < .01 for a in (-.95, 9.95, .05)) or p[:, 1].max() < -1.44 or p[:, 1].min() > 12.4 or len(p) == 3 and p[:, 0].max() < .01), "inner line of the balcony wall, drawn 5 cm thick; section A-A hatches 10 cm")
LABEL = (dict(layer="02", test=lambda p: len(p) == 2 and L(p) < .75 and (p[:, 0].min() < -.15 or p[:, 0].max() > 9.15 or p[:, 1].min() < -.2 or p[:, 1].max() > 12.7)), "leader of the window size"); LEAF = (dict(layer="02", block="K_X_.*", test=lambda p: L(p) < 1.05), "door leaf drawn open")
SIDELEAF = (dict(layer="02", test=lambda p: inw(.1, 5.7, .5, 6.1)(p)), "side leaf of the house door drawn open")
INNER = (dict(layer="Merd&Balkon", test=lambda p: (inw(3.5, 7.6, 5.9, 8.5)(p) or inw(3.5, 4.0, 5.9, 4.9)(p)) and (abs(p[:, 1] - 8.0).max() < .13 or abs(p[:, 1] - 4.5).max() < .13 or L(p) < .5)), "walking line of the inner stair")
P0 = STAIRS + [LABEL, LEAF, RIM, STEPS, SIDELEAF, INNER]
OWN = dict(low=P0, base=P0, ground=P0, floor1=P0, floor2=P0, floor3=P0, attic=P0)
E0 = [("*last piece of the ramp", "where the ramp meets the floor: 15 % from the road"), ("*stair", "corner of a column beside the steps"), ("*inner stair*", "end of a step"), ("*floor slab", "edge under the wall"), ("*beams", "edge under the wall"), ("*balcony walls", "inner face of the 10 cm wall (section A-A)"), ("*window sills", "sills of the facades"), ("*doors*", "leaf and fields, built closed"), ("*door", "leaf, built closed"), ("*door", "leaf"), ("*panes*", "panes"), ("*frames*", "frame of the closed balcony door"), ("*glass*", "panes of the closed balcony door"), ("*railing*", "railing")]
EXTRA = dict(low=E0, base=E0, ground=E0, floor1=E0, floor2=E0, floor3=E0, attic=E0)
EF = [("*balcony doors", "doors where the plans draw them"), ("*walls and columns", "openings and corners where the plans draw them"), ("*frames*", "windows where the plans draw them"), ("*glass*", "windows where the plans draw them"), ("*sills*", "sills where the plans draw the windows"), ("*house door", "at its place on the plan"), ("*railing*", "steps at their place on the plan"), ("*steps*", "steps at their place on the plan, foot in the ground"), ("*roof", "hips and ridge of the roof plan"),
      ("*dormer*", "dormers: see page.md"), ("*chimney*", "chimneys at their place on the plan"), ("*stair hall", "stair hall at its place on the plan"), ("*rafter ends", "1.5 cm proud"), ("*eaves slab", "rear corner of the entrance side"), ("*beams", "corner of beam and slab, one plane"), ("*balcony walls", "one plane with the wall below"), ("*floor slab", "one plane with the wall"), ("*vent*", "vent at its place on the plan")]
ES = [("*walls of the rooms", "room under the roof behind the cut"), ("*stair", "corner of a column beside the steps"), ("site/*", "ground, neighbours and garden walls behind the cut: ground.py"), ("*water tanks", "tanks"), ("*foundation*", "foundation: runs on behind the cut"), ("*inner doors", "doors behind the cut"), ("*doors*", "doors behind the cut"), ("*timbers", "posts and purlins at the places that A-A draws"), ("*inner stair*", "inner stair of floor 3 behind the cut"), ("*wet rooms", "lowered floors behind the cut"), ("*stair", "steps behind the cut"), ("*guard*", "guard behind the cut")] + EF
EXTRA.update(front=EF, rear=EF, right=EF, left=EF, aa=ES, bb=ES)

# ---- places that a section or facade draws beside the plan: (drawn, built) along the sheet
def shift(a, b, dz=0.0, sign=1): return lambda q: np.c_[sign * np.interp(sign * q[:, 0], a, b), q[:, 1] + dz]
PLACE = "stands where the plans draw it; this sheet draws it beside that place"
YB = [-2.1, -.45, 1.036, 2.236, 3.136, 3.236, 4.236, 4.486, 5.336, 5.586, 6.661, 6.811, 7.886, 8.136, 8.986, 9.236, 10.236, 10.336, 11.236, 12.436, 12.736, 12.986, 13.432, 14.232, 14.332, 14.482, 14.982]          # section B-B is stretched by up to 79 cm
YM = [-2.1, -.45, .70, 1.90, 2.95, 3.05, 4.05, 4.30, 4.75, 5.00, 6.17, 6.32, 7.50, 7.75, 8.20, 8.45, 9.45, 9.55, 10.625, 11.825, 12.296, 12.546, 12.96, 13.76, 13.898, 14.048, 14.56]
YB2, YM2 = [4.236, 4.336, 5.34, 5.49, 6.69, 6.84, 7.99, 8.14, 9.136, 9.236, 12.84, 12.99, 16.0, 16.15], [4.05, 4.15, 4.85, 5.0, 6.15, 6.30, 7.5, 7.65, 8.35, 8.45, 12.396, 12.546, 18.63, 18.83]
YB3, YM3 = [4.236, 4.336, 4.486, 8.986, 9.136, 9.236], [3.95, 4.05, 4.20, 8.30, 8.45, 8.55]
BATH = ([3.47, 3.97, 4.70, 5.20, 8.27, 8.77, 9.48, 9.98], [3.30, 3.80, 4.512, 5.012, 7.487, 7.987, 8.70, 9.20]); ALL = (-17, -6, 2.5, 16)
STRIPS = ([0, 1, 3.921, 5.867, 7.685, 9.708, 11.986, 12.986, 15.15, 16.15], [0, 1, 3.64, 5.28, 7.30, 9.02, 11.546, 12.546, 17.83, 18.83]); LONG = "section B-B is drawn from the long side of the house (12.90 at axis A), the cut lies near the short one (12.55 at x = 8.02): compared at the place of the plans"
BB = [((-17, -5.5, .2, -4.3), shift(*STRIPS, sign=-1), LONG), (ALL, shift(YB, YM, sign=-1), LONG), (ALL, shift(YB2, YM2, sign=-1), LONG), (ALL, shift(YB3, YM3, sign=-1), LONG), ((-10.2, -.3, -3.3, 11.6), shift(*BATH, sign=-1), LONG), ((-10.2, -.3, -3.3, 11.6), shift(BATH[0], BATH[1], dz=-.0, sign=-1), LONG)]
FR = [((1.0, 12.4, 8.5, 15.2), shift([-2, 11], [-2, 11], .10), "the front and rear facade draw the whole roof 10 cm lower than its written levels (+1250, +1458) and than section A-A"), ((4.9, 13.4, 6.2, 14.5), shift([4.9, 6.2], [4.951, 6.251]), "dormer 5 cm beside its place on the plan"),
      ((-2, 12.4, 11, 14.7), shift([-2, 11], [-2, 11], .10), "the front and rear facade draw the whole roof 10 cm lower than its written levels (+1250, +1458) and than section A-A"), ((5.15, -.8, 6.1, 3.4), shift([5.189, 5.989], [5.199, 6.099]), "kitchen window 80 cm wide on this facade, 90 cm with dimension on the plans"), ((7.3, -.9, 8.3, 3.4), shift([7.4, 8.2], [7.0, 8.2]), "window 80 cm wide on this facade, 120 cm with dimension on the plans")]
RE = [((-8.5, 12.4, -.9, 15.2), shift([-11, 2], [-11, 2], .10), FR[0][2]), ((-11, 12.4, 2, 14.7), shift([-11, 2], [-11, 2], .10), FR[0][2]), ((-6.3, 13.3, -4.9, 14.4), shift([-7, 0], [-7.064, -.064], .11), "dormer 11 cm lower than on the front facade"), ((-6.0, -.1, -4.5, 3.4), shift([-5.89, -4.69], [-6.175, -5.175]), "window 120 cm wide and 29 cm beside its place, 100 cm with dimension on the plans")]
RI = [((2.8, -.1, 9.8, 11.6), shift([3.01, 3.51, 4.21, 4.71, 7.79, 8.29, 8.99, 9.49], [3.30, 3.80, 4.512, 5.012, 7.487, 7.987, 8.70, 9.20]), PLACE), ((5.7, .4, 6.9, 12.5), shift([5.95, 6.60], [5.66, 6.82]), "wall between the balconies 65 cm wide on the facades, 115 cm with dimension on the plans"), ((12.9, 3.6, 14.2, 11.6), shift([13.05, 13.85], [12.96, 13.76]), PLACE),
      ((5.0, 14.0, 8.0, 15.3), shift([5.108, 7.908], [4.85, 7.65]), PLACE), ((-2, 14.9, 14, 15.2), shift([.5, 1.25, 11.5, 12.25], [.508, 1.258, 11.504, 12.254]), PLACE)]
_yl = ([-1.25, -.45, .70, 1.90, 3.578, 4.778, 4.828, 5.828, 6.028, 7.228, 7.428, 8.028, 7.93], [-1.25, -.45, .70, 1.90, 3.25, 4.45, 4.50, 5.50, 5.70, 6.90, 7.10, 7.70, 7.64])
LEF = [((-.7, 3.6, 1.5, 12.6), shift([-1.35, -.55], [-1.25, -.45], sign=-1), PLACE), ((-15.4, .3, -7.4, 12.6), shift([7.93, 9.13, 9.93, 10.73, 11.93, 13.00], [7.641, 8.841, 9.825, 10.625, 11.825, 12.90], sign=-1), PLACE), ((-15.4, 3.2, -5, 12.6), shift([5.95, 6.4, 7.05, 13.0, 13.55, 14.35, 14.50], [5.66, 5.66, 6.82, 12.9, 13.345, 14.145, 14.446], sign=-1), PLACE), ((-6.0, 3.6, -4.2, 11.6), shift([4.355, 5.555], [4.162, 5.362], sign=-1), PLACE),
       ((-8.1, -.2, -3.4, 3.4), shift([3.578, 4.778, 4.828, 5.828, 6.028, 7.228, 7.428, 8.028], [3.25, 4.45, 4.50, 5.50, 5.70, 6.90, 7.12, 7.72], sign=-1), "entrance with its steps 33 cm beside the plans, as on section B-B"), ((-10.0, 13.2, -3.4, 14.5), lambda q: np.c_[np.where(q[:, 0] < -6, q[:, 0] - .181, q[:, 0] + .667), q[:, 1] + .256], "dormers 26 cm lower than on the front facade; built in the middle of their windows on the plan"),
       ((-15.4, -.2, -7.4, .6), shift([7.93, 9.13, 10.73, 11.93], [7.641, 8.841, 10.625, 11.825], sign=-1), PLACE), ((-13, 12.6, 0, 15.3), shift([.752, 1.502, 4.908, 7.708, 11.75, 12.5], [.508, 1.258, 4.85, 7.65, 11.504, 12.254], sign=-1), PLACE)]
RI += [((12.95, -.8, 14.7, 12.6), shift([13.0, 14.60], [12.90, 14.446]), "rear corner of the entrance side, 10 to 15 cm beside the plans")]
AA = [((8.9, -3.8, 12.1, -3.5), lambda q: q - (0, .0425), "ramp floor 4 cm higher than 15 % from the written corner 6.02 give"), ((3.3, -1.76, 4.45, 12), shift([3.368, 4.368], [3.44, 4.34]), "doors 90 cm wide as their openings on the plans, drawn 1.00"), ((3.3, -4.4, 4.45, -2), shift([3.441, 4.347], [3.447, 4.347]), "door")]
# ---- signs on the facades and sections, and what they draw otherwise
SIGN = (dict(layer="0|1", test=lambda p: slant(p) and L(p) < 1.6), "strokes on the glass, sign how a sash opens"); KNOB = (dict(layer="0|1|02", kind="circle"), "door knob")
FLOORS = [F - d for F in (-1.75, 1.0, 3.75, 6.5, 9.25, 12.0) for d in (0, .10)]
SLABMARK = (dict(layer="0", test=lambda p: flat(p) and L(p) < .9 and min(abs(p[0, 1] - z) for z in FLOORS) < .012), "mark of a floor slab")
KAZI = (dict(layer="02", test=lambda p: flat(p) and 1.28 < p[0, 1] < 1.42), "natural ground that is dug away (KAZI)")
EARTH = (dict(layer="0|07", color=7, test=lambda p: L(p) < 1.0 and p[:, 1].max() < .02 or p[:, 1].max() < .02 and not up(p)), "lower line and ends of the ground sign")
JOINT = (dict(layer="0", test=lambda p: flat(p) and abs(p[0, 1] - 12.5) < .01), "joint between the edge of the eaves slab and the roof, in one plane")
HIPS = "roof drawn with a ridge of 2.37 m and hip ends of 28 %; the roof plan has a ridge of 4.75 m, hips at 45 degrees, and 33 % is written on all sides"
DORM = (dict(layer="02", test=lambda p: p[:, 1].min() > 13.55 and p[:, 1].max() < 14.40), "front and rear dormer from the side, drawn in the wall of the room; they stand further out, where their sill lies on the roof")
FAC = [SIGN, KNOB, SLABMARK, KAZI, EARTH, JOINT]
RAILF = (dict(layer="02|Merd&Balkon", test=lambda p: p[:, 0].min() > -1.02 and p[:, 0].max() < .01 and p[:, 1].min() > .85 and p[:, 1].max() < 1.90), "railing across the end of the landing; the plan has a wall over the full height there")
SIDEHIP = (dict(layer="0|07", test=lambda p: p[:, 1].max() > 12.55 and L(p) > .25), HIPS)
COLLAR = (dict(layer="0", test=lambda p: inw(3.9, 13.1, 4.6, 13.4)(np.c_[np.abs(p[:, 0]), p[:, 1]])), "collar of the chimney 15 cm lower than the roof there")
TOPLINE = (dict(layer="07", test=lambda p: flat(p) and min(abs(p[0, 1] - z) for z in (6.03, 8.78)) < .01), "upper edge of the balcony openings 3 cm higher than on the other three facades")
REDWIN = (dict(layer="1", test=lambda p: L(p) < 1.7), "windows of ground floor and first basement drawn again in red: middle and bars of the sash some cm beside; width from the plans")
FAC = [REDWIN] + FAC
CORNER = (dict(layer="02", test=lambda p: up(p) and abs(abs(p[0, 0]) - 1.72) < .02 and p[:, 1].min() > 13.5), "face of the side dormers from the side: 3 cm beside its place"); STUB = (dict(layer="07", test=lambda p: flat(p) and p[0, 1] > 14.5), "level mark")
OWN.update(front=[RAILF, COLLAR, CORNER, STUB, (dict(layer="Merd&Balkon", test=lambda p: p[:, 1].max() < .2), "foot of the steps under the ground"), one("foot of the railing post", "3AB97")] + FAC, rear=[COLLAR, CORNER, (dict(layer="0|02", test=lambda p: up(p) and L(p) < 1.5), "glass bead"), one("edge of the dormer roof, 11 cm wide", "4ED2D")] + FAC,
           right=[DORM, SIDEHIP, (dict(handle=("3BDB5", "3C927", "3C928", "3C934", "8F5DD", "3C9DC", "3C9DA")), "rear edges of slab and wall, one plane with the balcony wall")] + FAC,
           left=[DORM, SIDEHIP, TOPLINE, (dict(layer="02", test=lambda p: p[:, 1].min() > 13.2), "sill and post of the side dormers, 26 cm lower on this facade than on the others"), (dict(layer="02|07", test=lambda p: inw(-7.5, .15, -4.8, 1.9)(p)), "bars of the railing: 22 cm apart, not at the drawn places; wall at the end of the landing"),
                 (dict(layer="0", test=lambda p: up(p) and p[:, 1].max() < .02), "corner of the house under the ground"), one("end of the wall beside the landing, 72 cm long on this facade, 60 on the plan", "8F71C")] + FAC)
HATCH = (dict(layer="0", test=lambda p: slant(p) and L(p) < 1.45), "hatch of the cut concrete"); RED = (dict(layer="03_Yazı", kind=["line", "poly", "arc", "circle"]), "timber and outline of the roof, drawn through the ridge although the cut lies at x = 8.02; " + HIPS)
SILLS = (dict(layer="02|07", test=lambda p: flat(p) and .2 < L(p) < 1.4), "sills and lower edges of the windows on the ramp side: 50 cm high in the first basement (facade and plan 110), sills 5 cm lower than on the facades")
OWN["attic"] = P0 + [(dict(layer="02", test=lambda p: (p[:, 0].min() > 2.4 and p[:, 0].max() < 3.5 or p[:, 1].max() < 3.0 or p[:, 1].min() > 9.7)), "roof of the dormers, drawn from the room wall inwards; in the clay the dormers stand further out, their tips end 0.2 to 0.6 m beside the drawn ones"),
                  (dict(layer="03_Yazı", test=lambda p: up(p)), "ridge drawn across the stair hall, which rises through the roof")]
EXTRA["attic"] = [("*roof", "underside and cut edges of the roof"), ("*eaves slab", "edge beam under the roof, section A-A"), ("*timbers", "roof timbers of the sections"), ("*guard*", "guard"), ("*floor slab", "edge of the stair, 5 cm beside the wall"), ("*beams", "beams under the floor"), ("*dormer*", "dormers"), ("*rafter ends", "rafter ends of the facades"), ("*chimney*", "caps and collars of the facades")] + E0
OWN["site"] = [(dict(layer="0", kind="circle"), "signs: numbers of the plots, bends of the pipe"), (dict(layer="R"), "marks of the surveyed points"), (dict(layer="0", test=lambda p: inw(.5, -.2, 4.5, 12.6)(p)), "rain pipe and sewer under the house"), (dict(layer="0", test=lambda p: inw(2.7, -10.2, 12.1, .1)(p) and slant(p) and p[:, 0].min() > 4.6), "sewer to the main in the road; slope sign of the ramp"),
               (dict(layer="0", test=lambda p: slant(p) and p[:, 0].min() > 8.9 and p[:, 0].max() < 12.1), "slope sign of the ramp (its tip lies at y = 11.1, the 15 % end at 10.25)"), (dict(layer="0", test=lambda p: abs(p[:, 0] - 10.5).max() < .05), "middle line of the ramp"), (dict(layer="0", test=lambda p: inw(2.7, -1.1, 4.8, .1)(p)), "sign of the manhole (rogar), 1.93 x 1.02 m; built 70 x 70 as written"),
               (dict(layer="0", test=lambda p: L(p) < 5.2 and (flat(p) or up(p) or p[:, 0].min() > 11.9 or p[:, 0].max() < -2.9)), "dimension lines, leaders"), (dict(layer="0", kind="arc"), "angle of the sewer"), (dict(layer="0", test=lambda p: up(p) and L(p) > 18), "borders of the neighbour plots going on"), (dict(layer="03_Yazı", test=lambda p: L(p) < 11), "line of the rear facade, continued"), (dict(layer="03_Yazı", test=lambda p: abs(p[:, 1].mean() + 10.1) < .2), "axis of the road with the main sewer")]
EXTRA["site"] = [("block/*", "roof, balconies: the site plan draws only the outline of the ground floor"), ("site/*", "levels, walls and areas: ground.py")]
OWN.update(bb=[one("outer face of the garage wall: joint with the earth", "7FBE9"), one("foundation strip behind the garage, 2.70 m beside its wall on the plan", "7FBE5", "7FBE7"), KNOB, HATCH, KAZI, RED, SILLS, one("front wall of the second basement 25 cm thick, 20 with dimension on the plan", "7FBD3"), (dict(layer="07", test=lambda p: up(p) and L(p) < .5), "end of the lowered floor under bath and WC: at the walls of the plans"), (dict(layer="02", test=lambda p: slant(p)), "strokes on the glass"), EARTH],
           aa=[HATCH, KNOB, KAZI, RAILF, one("underside of the ramp: joint with the earth in the cut", "7F610"), one("wall beside the ramp drawn level with the ground of the neighbour; built 10 cm higher as a clean edge", "7F80C", "80A05", "80A04"), (dict(layer="07", color=7, test=flat), "lower line of the ground sign"), one("wall between vestibule and stair drawn through; the plan opens the passage", "7F7A7", "7F7AA", "7F7A8", "7F7A9"), one("partition of the vestibule, 5 cm beside the plan", "7F7E8", "7F7E9", "7F7E7", "7F7E6"),
               (dict(layer="Merd&Balkon", test=lambda p: p[:, 0].max() < .01), "steps to the house door: they lie before the cut"), (dict(layer="02", test=lambda p: p[:, 0].max() < .01), "steps to the house door: they lie before the cut"), (dict(layer="0", test=lambda p: up(p) and p[:, 0].max() < 0), "end wall of the balcony, before the cut"),
               (dict(layer="07", test=lambda p: flat(p) and L(p) < 1.05 and (p[:, 0].max() < .01 or p[:, 0].min() > 8.99)), "balcony wall of the other flat: behind the wall between the balconies"), (dict(layer="02", test=lambda p: flat(p) and L(p) < 1.05 and (p[:, 0].max() < .01 or p[:, 0].min() > 8.99)), "beam of the other flat: behind the wall between the balconies"),
               (dict(layer="03_Yazı"), "roof drawn through the stair hall, numbers of the details"), one("tie beam, drawn through the room under the roof", "7F976", "7F978"), (dict(layer="02", test=lambda p: flat(p) and p[:, 0].min() > 9.2), "sign of the ramp"), (dict(layer="07", test=lambda p: up(p) and abs(abs(p[0, 0] - 4.5) - 3.022) < .02), "strut nailed to the posts of the roof"),
               (dict(layer="02|0|P|1", test=lambda p: inw(3.3, -4.4, 4.45, 11.6)(p) and L(p) < 5), "fields, mouldings and handle of the doors: seen 1 cm to 5 cm beside their place in the 90 cm wide openings"), (dict(layer="02|Merd&Balkon", test=lambda p: inw(4.1, -4.4, 6.95, 13)(p)), "railing and riser lines within a step width at the turn: the plans end the well at x = 5.90, the section 15 cm further"),
               (dict(layer="07", test=lambda p: inw(3.0, -4.45, 7.1, 12.1)(p) and L(p) < 2.4), "underside of the lowest flight, cut lines of beams at the stair hall (beam stands 10 cm towards the flat)")])
MOVED = dict(bb=BB, front=FR, rear=RE, right=RI, left=LEF, aa=AA)


def run(only=None, out=None):
    out = out or M.OUT; os.makedirs(out + "/overlays", exist_ok=True); d, sh = M.load(); w = M.build(); R = []; want = lambda k: only in (None, k); png = lambda n: f"{out}/overlays/{n}.png"
    house = [p for p in w.parts if p.group == "block"]; st = lambda F: [p for p in house if p.storey == B.STOREY[F]]; site = [p for p in w.parts if p.group == "site"]
    cmp = lambda n, k, parts, view, box, rules, **q: R.append(C.compare(n, sh[k], parts, view, box, OWN.get(k, []) + rules, EXTRA.get(k, []), hard=HARD, **{"joints": False, "moved": MOVED.get(k, ()), **q}, out=png(n.replace(" ", "_"))))
    pick = lambda ps, *names: [p for p in ps if any(re.search(n, p.name) for n in names)]; seen = ("stair", "railing", "sills", "steps", "tanks", "guard")
    for F, n, box in ((B.LOW, "second basement plan", (-.2, -5.1, 12.2, 19.3)), (B.BASE, "first basement plan", (-.2, -.2, 9.2, 13.1)), (B.GROUND, "ground floor plan", (-1.1, -1.6, 10.1, 13.1)), (B.F1, "floor 1 plan", (-1.1, -1.6, 10.1, 14.6)), (B.F2, "floor 2 plan", (-1.1, -1.6, 10.1, 14.6)), (B.F3, "floor 3 plan", (-1.1, -1.6, 10.1, 14.6))):
        k = B.PLAN[F]
        if want(k):
            ps = st(F) + (site if F == B.LOW else []); cmp(n, k, ps, C.View.plan(F + (1.3 if F != B.LOW else 1.2)), box, PLAN, also=[(pick(ps, *seen), C.View.plan(99))] + ([(pick(site, "wall beside", "ramp$", "garage door", "shafts"), C.View.plan(99))] if F == B.LOW else []))
    if want("attic"): cmp("attic plan", "attic", st(B.ATTIC), C.View.plan(12.9), (-1.6, -2.1, 10.6, 15.2), PLAN, also=[(pick(st(B.ATTIC), "^roof$", "dormer", "chimneys"), C.View.plan(99)), (pick(st(B.ATTIC), "walls", "frames", "dormers$"), C.View.plan(13.6)), (pick(house, "inner stair", "^stair"), C.View.plan(99))])
    strips = pick(w.parts, "foundation", "footing")                # seen on their own: the joint with the earth is no edge of the whole
    if want("aa"):
        mir = [replace(p, solid=p.solid.mirror((0, 1, 0)).translate((0, 12.5, 0))) for p in pick(house, "^stair")]                    # the section draws the flights mirrored about the middle of the stair
        cmp("section AA", "aa", w.parts, C.View((1, 0, 0), Z, near=-M.CUT_AA), (-3.2, -5.45, 13.6, 15.4), SECT, also=[(mir, C.View((1, 0, 0), Z, near=-M.CUT_AA)), (strips, C.View((1, 0, 0), Z, near=-M.CUT_AA))])
    if want("bb"): cmp("section BB", "bb", w.parts, C.View((0, -1, 0), Z, near=-M.CUT_BB), (-19.3, -5.45, 2.2, 15.4), SECT, also=[(strips, C.View((0, -1, 0), Z, near=-M.CUT_BB))])
    for k, u, x0, x1 in (("front", (1, 0, 0), -3.6, 11.0), ("right", (0, 1, 0), -2.2, 15.3), ("rear", (-1, 0, 0), -10.8, 3.0), ("left", (0, -1, 0), -15.3, 2.3)):
        if want(k): cmp(f"{k} facade", k, house, C.View(u, Z), (x0, -1.2, x1, 15.4), FACADE, known=[GROUND[k]])
    if want("site"): cmp("site plan", "site", w.parts, C.View.plan(99), (-6, -15.6, 15.5, 25.5), COMMON, joints=True, moved=[((-.1, -.3, 9.1, 13.0), lambda q: np.c_[q[:, 0], np.where(q[:, 1] < 6, q[:, 1] + (9 - q[:, 0]) * .0265, q[:, 1] + (9 - q[:, 0]) * .0157)], "outline of the house 1:200: 24 cm out of square at the front corner, 1:50 plans square")], known=[B.HOUSE])
    if want("levels"): levels(sh, w, house)
    if want("doors"):
        for F, k in list(B.PLAN.items()) + [(B.ATTIC, "attic")]:
            q = dict(layer="02", box=(-1.2, -1.6, 12, 19)); miss = C.swings(sh[k], st(F), F, **q); print(f"== doors on {k}: {len(C.swings(sh[k], [], F, **q))} swings drawn, {len(miss)} without a leaf in the model", *[f"\n   ! {h} at {c}, {r} m" for h, c, r in miss])
    return R


from shapely.geometry import LineString
GROUND = dict(front=LineString([(-3.5, 0), (0, 0), (9, -.85), (11.4, -.85)]), rear=LineString([(-10.7, -.69), (-9, -.69), (0, 0), (2.5, 0)]), left=LineString([(-14.7, 0), (2.3, 0)]), right=LineString([(-1.6, -.85), (0, -.85), (12.5, -.69), (14.6, -.69)]))          # ground.py: house(), yard(), right()


def levels(sh, w, house):
    """every written level against the model"""
    r = []; V = dict(front=C.View((1, 0, 0), Z), right=C.View((0, 1, 0), Z), rear=C.View((-1, 0, 0), Z), left=C.View((0, -1, 0), Z), aa=C.View((1, 0, 0), Z, near=-M.CUT_AA), bb=C.View((0, -1, 0), Z, near=-M.CUT_BB))
    for k, v in V.items():
        P, _, seg, E = C.edges(w.parts, v); zs = np.unique(np.round([(a[1] + b[1]) / 2 for a, b, _ in E if abs(a[1] - b[1]) < 1e-3], 3))
        for t in sorted({e.text.strip() for e in sh[k].ents(kind="text") if re.fullmatch(r"[±+\-]?\.?\d[\d.]*(\(\d+\.\d+\))?", e.text.strip()) and re.match(r"[±+\-]", e.text.strip())}):
            z = number(t); m = float(zs[np.abs(zs - z).argmin()]); r.append((k, t, z, round(m, 2), abs(m - z) < .04))
    ok = [x for x in r if x[4]]; print(f"  level marks: {len(ok)} of {len(r)} agree within 4 cm"); [print("   level", *x[:4], "<<<") for x in r if not x[4]]
    from projects.real18 import ground as G
    for n, (x, y, z, f) in {"corner 8.96": (-3, G.f1(-3), .87, G.left), "corner 10.00": (-3, 24.8, 1.91, G.left), "corner 6.02": (12, G.f1(12), -2.07, G.right), "corner 6.45": (12, 25.05, -1.64, G.right)}.items(): print(f"   {n}: written {z:+.2f}, model {f(y):+.2f}")
    for n, x in (("road 8.47", -3), ("road 7.94", .06), ("road 6.78", 9.15), ("road 6.07", 11.88)): print(f"   {n}: written {float(n[5:]) - 8.09:+.2f}, model {C.height(w, x, G.f1(x) - G.HALFROAD, skip=('plant',)):+.2f}")
    for n, x, side in (("8.96", -3, 1), ("6.02", 12, -1)): z = float(n) - 8.09; print(f"   front corner {n}: written {z:+.2f}, pavement {C.height(w, x, G.f1(x) - .03):+.2f}, garden behind it {C.height(w, x + side * (.3 if side > 0 else .5), G.f1(x) + .03):+.2f}, neighbour {C.height(w, x - side * .05, G.f1(x) + .03):+.2f}")
    for n, x, side in (("10.00", -3, 1), ("6.45", 12, -1)): z = float(n) - 8.09; y = G.f2(x) - .25; print(f"   rear corner {n}: written {z:+.2f}, garden inside {C.height(w, x + side * .25, y):+.2f}, outside {C.height(w, x, G.f2(x) + .05):+.2f}")


def number(t):
    """+375, +1200, -85(7.24): centimetres; +1.00, -4.35: metres"""
    t = re.sub(r"\(.*\)", "", t).replace("±", ""); v = float(t); return v if "." in t else v / 100


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
