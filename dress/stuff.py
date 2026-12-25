"""Materials. Every surface carries a map in real metres (uv layer "m": x along the board or the wall, y across or up), so sizes here are sizes in the building.
A style names a material with a small dictionary, for example  {kind: boards, wood: oak_veneer_01, wide: .18, long: 2.2, tint: [1, .96, .9], gloss: .35}."""
from __future__ import annotations
import colorsys, json, os
import bpy
from . import assets as A


def rgb(c):
    """'#EDE8DF' (as on a paint card) -> linear colour"""
    if isinstance(c, str): c = [int(c.lstrip("#")[k:k + 2], 16) / 255 for k in (0, 2, 4)]; c = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c]
    return (*c[:3], 1.0)


class Net:
    """a node tree written like sums: n.mul(a, b), n.add(..), sockets or numbers"""
    def __init__(self, tree):
        self.t = tree; tree.nodes.clear()

    def node(self, kind, out=0, at=None, **inputs):
        n = self.t.nodes.new(kind)
        for k, v in (at or {}).items(): setattr(n, k, v)
        for k, v in inputs.items(): self.put(n, k.replace("_", " ") if k.replace("_", " ") in n.inputs else k, v)
        return n if out is None else n.outputs[out]

    def put(self, n, key, v):
        s = n.inputs[key]
        if isinstance(v, bpy.types.NodeSocket): self.t.links.new(v, s)
        elif v is not None: s.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.t.nodes.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for k, v in enumerate((a, b, c)): self.put(n, k, v)
        return n.outputs[0]

    add = lambda s, a, b: s.math("ADD", a, b)
    sub = lambda s, a, b: s.math("SUBTRACT", a, b)
    mul = lambda s, a, b: s.math("MULTIPLY", a, b)
    div = lambda s, a, b: s.math("DIVIDE", a, b)
    floor = lambda s, a: s.math("FLOOR", a)
    frac = lambda s, a: s.math("FRACT", a)
    low = lambda s, a, b: s.math("MINIMUM", a, b)

    def step(self, v, a, b, c=0.0, d=1.0):
        """from c to d while v goes from a to b, soft"""
        n = self.t.nodes.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP"
        for k, q in enumerate((v, a, b, c, d)): self.put(n, k, q)
        return n.outputs[0]

    def xy(self, x, y, z=0.0): return self.node("ShaderNodeCombineXYZ", X=x, Y=y, Z=z)

    def split(self, v):
        n = self.node("ShaderNodeSeparateXYZ", None); self.put(n, 0, v); return n.outputs

    def uv(self, name="m"): return self.split(self.node("ShaderNodeUVMap", at=dict(uv_map=name)))[:2]

    def rand(self, x, y, seed=0.0):
        """three random numbers that belong to a board or tile"""
        n = self.t.nodes.new("ShaderNodeTexWhiteNoise"); n.noise_dimensions = "3D"; self.put(n, "Vector", self.xy(x, y, seed)); return self.split(n.outputs["Color"])

    def noise(self, v, scale, detail=3.0, rough=.5):
        n = self.t.nodes.new("ShaderNodeTexNoise"); self.put(n, "Vector", v); self.put(n, "Scale", scale); self.put(n, "Detail", detail); self.put(n, "Roughness", rough); return n.outputs[0]

    def image(self, path, v, data=False, box=False):
        n = self.t.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(path, check_existing=True); n.interpolation = "Cubic" if data else "Linear"
        if data: n.image.colorspace_settings.name = "Non-Color"
        self.put(n, "Vector", v); return n.outputs[0]

    def mix(self, f, a, b, how="MIX"):
        n = self.t.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = how; c = [s for s in n.inputs if s.type == "RGBA"]; self.put(n, 0, f)
        for s, v in zip(c, (a, b)):
            if isinstance(v, bpy.types.NodeSocket): self.t.links.new(v, s)
            else: s.default_value = rgb(v)
        return next(s for s in n.outputs if s.type == "RGBA")

    def tone(self, c, sat=1.0, val=1.0, hue=.5):
        n = self.node("ShaderNodeHueSaturation", None); self.put(n, "Hue", hue); self.put(n, "Saturation", sat); self.put(n, "Value", val); self.put(n, "Color", c); return n.outputs[0]

    def bump(self, h, strength=1.0, dist=1.0, normal=None):
        n = self.t.nodes.new("ShaderNodeBump"); self.put(n, "Height", h); self.put(n, "Strength", strength); self.put(n, "Distance", dist)
        if normal is not None: self.put(n, "Normal", normal)
        return n.outputs[0]

    def bevel(self, r=.002): return self.node("ShaderNodeBevel", at=dict(samples=4), Radius=r)

    def end(self, **k):
        """the last node: a principled surface"""
        n = self.t.nodes.new("ShaderNodeBsdfPrincipled")
        for a, v in k.items():
            a = a.replace("_", " ")
            if a in ("Base Color", "Emission Color", "Sheen Tint", "Coat Tint", "Specular Tint") and not isinstance(v, bpy.types.NodeSocket): v = rgb(v)
            self.put(n, a, v)
        self.close(n.outputs[0]); return n

    def close(self, s):
        o = self.t.nodes.new("ShaderNodeOutputMaterial"); self.t.links.new(s, o.inputs[0])


# ------------------------------------------------------------------ helpers
UPRIGHT = {"oak_veneer_01", "walnut_veneer", "white_oak_veneer", "wood_floor", "kitchen_wood", "synthetic_wood", "plank_flooring_04", "wood_planks_grey", "wood_table_001", "laminate_floor_03", "japanese_cedar_planks", "sapele_veneer"}     # photos in which the grain runs upwards; in all others it runs to the right


def _maps(n, tex, u, v, turn=False, res="2k", scale=1.0):
    """a photographed surface at its real size -> colour, roughness, normal map (sockets)"""
    m = A.haven(tex, res); su, sv = (s * scale for s in m["size"]); q = n.xy(n.div(v, sv), n.div(u, su)) if turn else n.xy(n.div(u, su), n.div(v, sv)); out = {k: n.image(m[k], q, data=k != "color") for k in ("color", "rough", "normal", "height", "metal") if k in m}; return out


def photo_of(src):
    """the picture behind a socket, through mixes and tints"""
    seen = [src]
    while seen:
        q = seen.pop(0)
        if q.node.type == "TEX_IMAGE" and q.name == "Color": return q
        seen += [l.from_socket for i in q.node.inputs for l in i.links]
    return src


def mean(src, sat=None, grey=None):
    """middle brightness of the picture behind a socket; sat / grey: only of its coloured or its colourless parts"""
    import numpy as np
    q = photo_of(src).node
    if q.type != "TEX_IMAGE" or q.image is None: return float(np.mean(src.default_value[:3])) if hasattr(src, "default_value") and hasattr(src.default_value, "__len__") else .5
    key = f"mean {sat} {grey}"
    if key not in q.image:
        a = q.image.copy(); a.scale(32, 32); p = np.array(a.pixels[:]).reshape(-1, 4); bpy.data.images.remove(a); p = p[p[:, 3] > .5][:, :3] if (p[:, 3] > .5).any() else p[:, :3]; p = np.where(p <= .04045, p / 12.92, ((p + .055) / 1.055) ** 2.4); s_ = (p.max(1) - p.min(1)) / np.maximum(p.max(1), 1e-3); f = (s_ > sat) if sat is not None else (s_ < grey) if grey is not None else s_ >= 0; p = p[f] if f.sum() > 5 else p; l = p @ [.2126, .7152, .0722]; q.image[key] = float(np.median(l[l > .004]) if (l > .004).any() else .3)
    return q.image[key]


def _dyed(n, c, colour, depth=.9):
    """the photo keeps its weave and shadows, its colour becomes `colour`"""
    m = mean(c); g = n.t.nodes.new("ShaderNodeRGBToBW"); n.t.links.new(c, g.inputs[0]); k = n.math("POWER", n.math("MAXIMUM", n.div(g.outputs[0], max(m, .01)), .02), depth); q = n.t.nodes.new("ShaderNodeCombineColor"); [n.put(q, i, n.mul(k, rgb(colour)[i])) for i in range(3)]; return q.outputs[0]


def _tint(n, c, k):
    if k.get("dye"): return _dyed(n, c, k["dye"], k.get("depth", .9))
    if k.get("tint"): c = n.mix(1.0, c, k["tint"], "MULTIPLY")
    if k.get("to"): c = n.mix(k.get("much", .5), c, k["to"])
    return n.tone(c, k.get("sat", 1.0), k.get("val", 1.0)) if ("sat" in k or "val" in k) else c


def _gloss(n, r, k):
    """roughness from the photo, moved to the wanted middle; `vary` keeps its small differences"""
    g = k.get("gloss"); base = .5 if g is None else 1 - g
    return base if r is None else n.math("ADD", base, n.mul(n.sub(r, .5), k.get("vary", .35)), clamp=True)


def _normal(n, m, k, before=None):
    if "normal" not in m: return before
    q = n.node("ShaderNodeNormalMap", at=dict(uv_map="m"), Strength=k.get("relief", .6), Color=m["normal"]); return q


def grid(n, u, v, w, h, shift=0.0, loose=False):
    """rows of boards or tiles: which one this is (3 random numbers), the place on it, the distance to its edge. shift: how far each row starts behind the last (0 = stack, .5 = half bond); loose: random"""
    row = n.floor(n.div(v, h)); s = n.mul(n.rand(row, 3.0, 7.0)[0], w) if loose else n.mul(n.mul(row, shift), w); x = n.add(u, s); col = n.floor(n.div(x, w))
    lx, ly = n.sub(x, n.mul(col, w)), n.sub(v, n.mul(row, h)); edge = n.low(n.low(lx, n.sub(w, lx)), n.low(ly, n.sub(h, ly))); return n.rand(row, col), lx, ly, edge


# ------------------------------------------------------------------ kinds
def paint(n, k):
    """painted plaster: one even colour, the fine grain of a roller, no clouds"""
    p = n.node("ShaderNodeTexCoord", 3); g = n.noise(p, k.get("grain", 420.0), 2.0); h = n.add(n.mul(g, .00012 * k.get("relief", 1.0)), n.mul(n.noise(p, 1.3, 2.0), .0006 * k.get("wave", 1.0)))
    n.end(Base_Color=k["colour"], Roughness=n.add(1 - k.get("gloss", .12) - .03, n.mul(g, .06)), Specular_IOR_Level=.4, Normal=n.bump(h, 1.0, 1.0, n.bevel(k.get("edge", .003))))


def render(n, k):
    """outside render: mineral grain one can see from near; the weather where it really works: a darker foot, thin runs below edges, an uneven coat"""
    p = n.node("ShaderNodeTexCoord", 3); w = k.get("weather", 1.0); g = n.noise(p, k.get("grain", 160.0), 4.0, .65); far = n.noise(p, .35, 3.0); fine = n.noise(p, 2.2, 4.0); u, v = n.uv(); z = n.split(n.node("ShaderNodeNewGeometry", 0))[2]
    runs = n.noise(n.xy(n.mul(u, 9.0), n.mul(v, .35)), 1.0, 3.0, .6); foot = n.mul(n.step(n.add(z, n.mul(n.sub(fine, .5), .5)), .05, .55, 1.0, 0.0), .13 * w)
    val = n.sub(n.sub(n.add(1 - .06 * w, n.mul(n.add(n.mul(far, .55), n.mul(fine, .45)), .12 * w)), foot), n.mul(n.step(runs, .60, .82), .045 * w)); q = n.node("ShaderNodeRGB"); q.default_value = rgb(k["colour"]); c = n.tone(q, n.add(1.0, n.mul(foot, 1.5)), val)
    n.end(Base_Color=c, Roughness=.92, Specular_IOR_Level=.25, Normal=n.bump(n.add(n.mul(g, .0011 * k.get("relief", 1.0)), n.mul(fine, .0016 * k.get("relief", 1.0))), 1.0, 1.0, n.bevel(k.get("edge", .0025))))


def boards(n, k):
    """a floor of real planks: each board shows its own piece of the wood"""
    u, v = n.uv(); w, l = k.get("wide", .18), k.get("long", 2.2); r, lx, ly, e = grid(n, u, v, l, w, loose=True); m = A.haven(k["wood"], k.get("res", "2k"))["size"]
    M = _maps(n, k["wood"], n.add(lx, n.mul(r[0], 7.0)), n.add(ly, n.mul(r[1], 5.0)), turn=k.get("turn", k["wood"] in UPRIGHT), res=k.get("res", "2k"))
    c = n.tone(_tint(n, M["color"], k), k.get("sat", 1.0), n.add(k.get("val", 1.0) * (1 - k.get("differ", .22) / 2), n.mul(r[2], k.get("differ", .22)))) ; j = n.step(e, 0.0, k.get("joint", .0012)); c = n.mix(j, k.get("gap", "#3a2f25"), c)
    if k.get("screw"):                                         # two screws over every joist
        q = n.math("ABSOLUTE", n.sub(n.mul(n.frac(n.div(n.add(lx, .03), k["screw"])), k["screw"]), .03)); y_ = n.low(n.math("ABSOLUTE", n.sub(ly, .025)), n.math("ABSOLUTE", n.sub(ly, w - .025))); d_ = n.math("SQRT", n.add(n.mul(q, q), n.mul(y_, y_))); c = n.mix(n.step(d_, .0028, .0042), "#4c4843", c)
    h = n.add(n.mul(n.step(e, 0.0, .003), k.get("bevel", .0009)), n.mul(n.add(n.mul(n.sub(r[0], .5), lx), n.mul(n.sub(r[1], .5), n.mul(ly, 4.0))), .0011))
    n.end(Base_Color=c, Roughness=_gloss(n, M.get("rough"), dict(k, gloss=k.get("gloss", .45))), Specular_IOR_Level=.45, Coat_Weight=k.get("oil", .0), Coat_Roughness=.25, Normal=n.bump(h, 1.0, 1.0, _normal(n, M, dict(relief=k.get("relief", .35)))))


def tiles(n, k):
    """tiles with joints. size: [wide, high]; stone: a photographed surface, each tile its own piece; or one colour"""
    u, v = n.uv(); v = n.sub(v, k.get("start", 0.0)); w, h = k["size"]; r, lx, ly, e = grid(n, u, v, w, h, k.get("shift", 0.0)); jw = k.get("joint", .002); flat = n.step(e, jw / 2, jw / 2 + .0006); differ = k.get("differ", .05)
    if k.get("stone"):
        M = _maps(n, k["stone"], n.add(lx, n.mul(r[0], 9.0)), n.add(ly, n.mul(r[1], 9.0)), res=k.get("res", "2k"), scale=k.get("scale", 1.0)); c = _tint(n, M["color"], k); g = _gloss(n, M.get("rough"), dict(k, gloss=k.get("gloss", .6))); nm = _normal(n, M, dict(relief=k.get("relief", .3)))
    else:
        c = n.node("ShaderNodeRGB"); c.default_value = rgb(k["colour"]); g = n.add(1 - k.get("gloss", .85), n.mul(r[1], .04)); nm = None
    c = n.tone(c, k.get("sat", 1.0), n.add(k.get("val", 1.0) * (1 - differ / 2), n.mul(r[2], differ))); c = n.mix(flat, k.get("grout", "#b9b4ab"), c); g = n.add(n.mul(g, flat), n.mul(n.sub(1.0, flat), .9))
    b = n.add(n.mul(n.step(e, jw / 2, jw / 2 + .0022), k.get("depth", .0012)), n.mul(n.add(n.mul(n.sub(r[0], .5), lx), n.mul(n.sub(r[1], .5), ly)), k.get("tilt", .003)))
    if k.get("hand"): b = n.add(b, n.mul(n.noise(n.xy(n.add(lx, n.mul(r[0], 50)), n.add(ly, n.mul(r[1], 50))), 14.0, 2.0), .004 * k["hand"]))          # hand made: every tile waves a little
    n.end(Base_Color=c, Roughness=g, Specular_IOR_Level=.5, Normal=n.bump(b, 1.0, 1.0, nm))


def photo(n, k):
    """a photographed surface in its real size: fabric, stone, wood, gravel, roof tiles"""
    u, v = n.uv(k.get("map", "m"))
    M = _maps(n, k["tex"], u, v, turn=k.get("turn", False), res=k.get("res", "2k"), scale=k.get("scale", 1.0)); c = _tint(n, M["color"], k); nm = _normal(n, M, k)
    if k.get("crease"):                                        # linen that has been slept in: fine ridges that run into each other
        q = n.node("ShaderNodeTexCoord", 3); w_ = n.t.nodes.new("ShaderNodeVectorMath"); w_.operation = "ADD"; n.put(w_, 0, q); d_ = n.t.nodes.new("ShaderNodeTexNoise"); n.put(d_, "Vector", q); n.put(d_, "Scale", 2.6); sc = n.t.nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"; n.put(sc, 0, d_.outputs["Color"]); sc.inputs["Scale"].default_value = .9; n.t.links.new(sc.outputs[0], w_.inputs[1])
        a_ = n.noise(w_.outputs[0], 2.6, 2.0, .4); b_ = n.math("ABSOLUTE", n.sub(n.noise(w_.outputs[0], 5.5, 2.0, .4), .5)); nm = n.bump(n.add(n.mul(a_, .030), n.mul(n.step(b_, -.02, .22), .0045)), k["crease"], 1.0, nm)
    if k.get("deep") and "height" in M: nm = n.bump(M["height"], 1.0, k["deep"], nm)
    n.end(Base_Color=c, Roughness=_gloss(n, M.get("rough"), k) if ("gloss" in k or "rough" not in M) else M["rough"], Metallic=M.get("metal", 0.0) if k.get("metal") else 0.0, Specular_IOR_Level=k.get("shine", .5), Sheen_Weight=k.get("sheen", 0.0), Sheen_Roughness=.4,
          Coat_Weight=k.get("coat", 0.0), Coat_Roughness=k.get("coat_rough", .1), Normal=nm)


def wood(n, k):
    """wood of furniture and doors: grain along x of the map; oiled or lacquered"""
    u, v = n.uv(); o = n.node("ShaderNodeObjectInfo", "Random"); q = n.node("ShaderNodeUVMap", at=dict(uv_map="piece")); s = n.split(q)
    M = _maps(n, k["wood"], n.add(u, n.mul(s[0], 3.7)), n.add(v, n.mul(s[1], 2.9)), turn=k.get("turn", k["wood"] in UPRIGHT), res=k.get("res", "2k"), scale=k.get("scale", 1.0)); c = n.tone(_tint(n, M["color"], k), k.get("sat", 1.0), n.add(.95 * k.get("val", 1.0), n.mul(s[0], .1)))
    nm = _normal(n, M, dict(relief=k.get("relief", .25))); e = n.bevel(k.get("edge", .0015))
    n.end(Base_Color=c, Roughness=_gloss(n, M.get("rough"), dict(k, gloss=k.get("gloss", .45))), Specular_IOR_Level=.45, Coat_Weight=k.get("coat", 0.0), Coat_Roughness=.15, Normal=n.bump(M["height"], .4, .0004, e) if "height" in M else e)


def cloth(n, k):
    """woven fabric: colour and weave from the photo, soft light at the edges"""
    k = dict(dict(sheen=.35, relief=.9, shine=.2), **k); photo(n, k)


def lacquer(n, k):
    p = n.node("ShaderNodeTexCoord", 3); n.end(Base_Color=k["colour"], Roughness=n.add(1 - k.get("gloss", .55), n.mul(n.noise(p, 9.0), .05)), Specular_IOR_Level=.5, Coat_Weight=k.get("coat", 0.0), Coat_Roughness=.08, Normal=n.bump(n.noise(p, 55.0, 2.0), .3, .00015, n.bevel(k.get("edge", .0015))))


def metal(n, k):
    p = n.node("ShaderNodeTexCoord", 3); r = 1 - k.get("gloss", .7)
    n.end(Base_Color=k["colour"], Metallic=k.get("metal", 1.0), Roughness=n.add(r * .85, n.mul(n.noise(p, 30.0, 4.0), r * .3)), Normal=n.bevel(k.get("edge", .001)))


def ceramic(n, k): n.end(Base_Color=k.get("colour", "#f4f2ee"), Roughness=1 - k.get("gloss", .93), Specular_IOR_Level=.55, Coat_Weight=.5, Coat_Roughness=.03, Normal=n.bevel(.002))


def glass(n, k):
    """window glass: light and shadow go straight through, the pane mirrors like a real one (two faces, 4 % each at right angles)"""
    back = n.node("ShaderNodeNewGeometry", None).outputs["Backfacing"]; f = n.node("ShaderNodeFresnel", IOR=n.add(n.mul(back, 1 / 1.5 - 1.5), 1.5)); lp = n.node("ShaderNodeLightPath", None)          # from behind too: the light is not bent here, so it must not be trapped in the pane
    q = n.node("ShaderNodeRGB"); q.default_value = rgb(k.get("colour", "#f3f7f5")); nd = n.node("ShaderNodeValue"); nd.default_value = 1.0; nd.node.name = "still" if k.get("still") else "view"          # set per view in dress/shot.py: only what the camera sees through the pane, not the light that comes in
    t = n.node("ShaderNodeBsdfTransparent", Color=n.tone(q, 1.0, n.add(1.0, n.mul(lp.outputs["Is Camera Ray"], n.sub(nd, 1.0))))); g = n.node("ShaderNodeBsdfGlossy", Color=(1, 1, 1, 1), Roughness=k.get("rough", 0.0))
    see = n.math("MAXIMUM", lp.outputs["Is Shadow Ray"], lp.outputs["Is Diffuse Ray"]); m = n.node("ShaderNodeMixShader", None); n.put(m, 0, n.mul(f, n.sub(1.0, see))); n.put(m, 1, t); n.put(m, 2, g); n.close(m.outputs[0])


def frosted(n, k): n.end(Base_Color="#ffffff", Roughness=k.get("rough", .35), Transmission_Weight=1.0, IOR=1.3)


def clear(n, k): n.end(Base_Color=k.get("colour", "#ffffff"), Roughness=0.0, Transmission_Weight=1.0, IOR=k.get("ior", 1.45))


def mirror(n, k): n.end(Base_Color="#eef1f0", Metallic=1.0, Roughness=.01)


def glow(n, k):
    """a lamp shade or bulb that gives light: colour temperature and strength (W/m2)"""
    b = n.node("ShaderNodeBlackbody", Temperature=k.get("kelvin", 2700)); e = n.node("ShaderNodeEmission", Color=b, Strength=k.get("strength", 8.0)); n.close(e)


def water(n, k):
    """pool water: small waves, clear, light goes in and comes back coloured by the depth"""
    p = n.node("ShaderNodeTexCoord", 3); h = n.add(n.mul(n.noise(p, 2.1, 2.0), .016), n.mul(n.noise(p, 7.5, 2.0), .0035)); nm = n.bump(h, 1.0, k.get("waves", .55)); lp = n.node("ShaderNodeLightPath", None)
    r = n.node("ShaderNodeBsdfRefraction", Color=rgb(k.get("colour", "#e4f7f7")), Roughness=0.0, IOR=1.33, Normal=nm); g = n.node("ShaderNodeBsdfGlossy", Color=(1, 1, 1, 1), Roughness=0.0, Normal=nm); f = n.node("ShaderNodeFresnel", IOR=1.33, Normal=nm)
    q = n.node("ShaderNodeBsdfDiffuse", Color=rgb(k.get("body", "#58b7b6"))); d = n.node("ShaderNodeMixShader", None); n.put(d, 0, k.get("milk", .16)); n.put(d, 1, r); n.put(d, 2, q)          # light scattered in the water: without it the shaded part of a pool is black
    a = n.node("ShaderNodeMixShader", None); n.put(a, 0, f); n.put(a, 1, d.outputs[0]); n.put(a, 2, g); t = n.node("ShaderNodeBsdfTransparent", Color=rgb(k.get("through", "#cdeef0"))); b = n.node("ShaderNodeMixShader", None); n.put(b, 0, lp.outputs["Is Shadow Ray"]); n.put(b, 1, a.outputs[0]); n.put(b, 2, t); n.close(b.outputs[0])


def unseen(n, k): n.close(n.node("ShaderNodeBsdfTransparent", Color=(1, 1, 1, 1)))


def flat(n, k): n.close(n.node("ShaderNodeEmission", Color=rgb(k["colour"]), Strength=1.0))


KINDS = {f.__name__: f for f in (paint, render, boards, tiles, photo, wood, cloth, lacquer, metal, ceramic, glass, frosted, clear, mirror, glow, water, unseen, flat)}


def make(spec):
    """the material of a style entry; the same entry gives the same material"""
    name = json.dumps(spec, sort_keys=True); short = spec["kind"] + "_" + format(abs(hash(name)) % 16 ** 8, "08x"); m = next((m for m in bpy.data.materials if m.get("spec") == name), None)
    if m: return m
    m = bpy.data.materials.new(short); m["spec"] = name; m.use_nodes = True; KINDS[spec["kind"]](Net(m.node_tree), spec); return m
