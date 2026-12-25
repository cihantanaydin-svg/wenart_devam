"""real12: roof storey. Walls from the attic plan (CK), the barrel vault from its circle on section A-A and the facades: centre y = 35.529, z = -27.66, top of the slab 47.96, side walls 48.16"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from clay import parts as P, solid as S
from projects.real12 import floors as F
from projects.real12.floors import BAND, FL, FOUT, MX, ROOF, SHAFT, SLAB, ST, THIN, TOWER, VOID3, both, floor_plate, join, mg, mm, twog

YC, ZC, R_TOP, R_WALL, T_ = 35.529, -27.66, 47.96, 48.16, .15
arc = lambda r, y: ZC + np.sqrt(r * r - (np.asarray(y) - YC) ** 2)
ys = np.linspace(16.0, 55.0, 157)


def under(r, x0=0, x1=60, flat=None):
    """everything below a circle in (y, z), at least up to the levels flat(y)"""
    z = arc(r, ys); z = np.maximum(z, [flat(y) for y in ys]) if flat else z; return S.upright(Polygon([(16.0, 10)] + list(zip(ys, z)) + [(55.0, 10)]), (0, 1), x0, x1)


def build(w, bl, X):
    st = ST[ROOF]; s = bl["attic"]; add = lambda n, m, k, why="": w.add(n, m, "building", st, k, why)
    # ---- roof slab with sun breaker and parapets
    plate = floor_plate(ROOF) - twog(F.PASS); add("roof slab", S.prism(plate, ROOF - SLAB, ROOF) + S.prism(twog(F.PASS | F.CORE), ROOF - THIN, ROOF), "slab"); add("sun breaker", S.prism(F.BREAK, ROOF - SLAB, ROOF), "slab")
    br = [[(x, y0), (x, y1)] for x, y0, y1 in ((8.394, 32, 36), (8.594, 32, 36), (8.394, 43, 46), (8.594, 43, 46), (16.444, 43, 46), (16.644, 43, 46), (20.744, 32, 36), (20.994, 32, 36))]; br += [[(2 * MX - x, y) for x, y in l] for l in br]          # the break lines of the plan interrupt these wall lines
    W = [f for f in s.faces(s.ents(layer="duv_sgh|gor-1_sgh", kind=["line", "poly"]), extra=br, tol=.006, cap=.45, min_area=.004, say=False) if 2 * f.area / f.length < .30]; X.attic = W; west = join(*W) & box(0, 0, MX, 60)
    # low parapets 1.00 high (facades: +17.30): the ring over the sun breaker and the edge of the court
    c = [(8.194, 21.054), (8.194, 51.404), (8.794, 51.404), (8.794, 54.504)]; o = Polygon(c + [(2 * MX - x, y) for x, y in c[::-1]]); c = [(8.394, 21.054), (8.394, 51.204), (8.994, 51.204), (8.994, 54.304)]; i = Polygon(c + [(2 * MX - x, y) for x, y in c[::-1]])
    low = o - i - box(9, 0, 41, 40); edge = twog(box(18.144, 42.204, 18.344, 49.154)) | box(18.144, 48.954, 32.044, 49.154); pw = join(low, edge) - twog(west); add("parapets", S.prism(pw, ROOF, 17.30), "wall")
    # ---- walls under and beside the vaults
    lift = box(17.844, 16.954, 20.244, 21.254); lw = (lift - box(18.044, 16.954, 20.044, 21.054)); inner = unary_union([box(18.144, 30.71, 18.344, 41.954), box(12.594, 39.854, 18.144, 40.054), box(12.594, 41.954, 16.440, 42.154)]); back = box(12.394, 40.054, 12.594, 41.954)
    tall = join(west - lw - inner - box(17.0, 16, 20.3, 17.16), back) - box(8.594, 16, 17.9, 17.7); tall = S.clean(tall); area = unary_union([box(8.594, 17.754, 18.144, 51.004) - box(16.444, 42.0, 19, 60), box(9.194, 51.0, 16.444, 53.704), box(16.4, 30.704, 20.744, 41.954)]) - box(8, 39.854, 12.594, 42.154) - lift - tall; area = area.buffer(-.01, join_style=2).buffer(.01, join_style=2)
    flat = lambda y: 17.40 if y < 21.3 else 17.30; hd = lambda q: F.up; D = X_doors(s); door = [box(16.744, 41.954, 17.644, 42.204), box(18.144, 40.994, 18.344, 41.814)]; door = [door[0], door[1].buffer(.03, join_style=2) & inner]
    body = P.openings(tall | door[0], ROOF, 21.0, [(door[0], ROOF, ROOF + 2.20), (back & box(12.3, 40.05, 12.7, 41.96), ROOF, ROOF + 2.40)]) ^ under(R_WALL, flat=flat); add("side walls of the vaults", both(body) + X.fascia, "wall")
    vault = (S.prism(area, ROOF, 21) ^ under(R_TOP)) - under(R_TOP - T_); add("vaults", both(vault), "roof")
    add("walls under the vaults", both(P.openings(inner | door[1], ROOF, 21, [(door[1], ROOF, ROOF + 2.20)]) ^ under(R_TOP - T_)), "wall")
    ends = unary_union([box(8.594, 17.754, 17.844, 17.854), box(9.194, 53.604, 16.444, 53.704)]) - tall; add("upstands at the ends of the vaults", both(S.prism(ends, ROOF, 20) ^ under(R_TOP - T_)), "wall", "closes the gap of 30 to 45 cm between vault and roof slab beside the gutter; not drawn")
    f, t = P.leaves(0, 1.90, ROOF, ROOF + 2.40, 2); f, t = P.set_in((12.494, 41.954), (12.494, 40.054), f, t); add("sliding glass doors of the small terraces", both(f), "door"); add("glass in the sliding doors", both(t), "glass"); add("doors", both(P.doors([(d, max(d.bounds[2] - d.bounds[0], d.bounds[3] - d.bounds[1])) for d in door], ROOF, 2.20, fields=((.10, .95), (1.08, 2.02)))), "door")
    # ---- south front of the towers: parapet with coping +17.50 (facades), lift heads with 20 cm walls to +18.34 (sections)
    fr = box(8.394, 16.954, 17.844, 17.154); add("parapet of the towers", both(S.prism(fr, ROOF, 17.40)), "wall"); cp = TOWER.buffer(.05, join_style=2) - TOWER.buffer(-.20, join_style=2); cp = cp - box(8.7, 20.9, 20.0, 22) - box(17.844, 17.154, 20.044, 21.3) ; add("coping of the towers", both(S.prism(cp & box(8.3, 16.8, 20.3, 17.154) | box(8.344, 16.904, 8.394, 21.304) | box(20.244, 16.904, 20.294, 21.304), 17.40, 17.50) + (S.prism(box(8.394, 17.154, 8.644, 21.304), 17.40, 17.50) - under(R_WALL))), "wall")          # beside the gable it lies over the whole wall as long as the gable is lower
    add("lift heads", both(S.prism(lift - SHAFT, ROOF, 17.30) + S.prism(lift, 17.30, 17.40) + S.prism(lift - box(17.8, 16.9, 20.3, 17.154), 17.40, 17.50) + S.prism(lift - box(18.044, 17.154, 20.044, 21.054), 17.50, 18.336)), "wall", "both sections and the roof plan draw the lift head with its 20 cm walls; the four facades leave it out")


def X_doors(s): return None
