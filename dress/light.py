"""Sky, sun and camera. The sun stands where it really stands at a place, day and hour; the picture is exposed like a photograph: from what it shows."""
from __future__ import annotations
import math
import numpy as np
import bpy, mathutils


def sun_at(lat, day, hour):
    """compass direction and height of the sun (degrees) at sun time `hour` on day `day` of the year"""
    d = math.radians(23.45 * math.sin(math.radians(360 * (284 + day) / 365))); h = math.radians(15 * (hour - 12)); p = math.radians(lat)
    el = math.asin(math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(h)); az = math.atan2(-math.cos(d) * math.sin(h), math.sin(d) * math.cos(p) - math.cos(d) * math.sin(p) * math.cos(h)); return math.degrees(az) % 360, math.degrees(el)


def sky(az, el, north=0.0, strength=.04, haze=1.0, clouds=None, soft=.6, back=None):
    """a physical sky with its sun. north: compass angle of the world's y axis. clouds: strength of thin high clouds 0..1 (only seen and mirrored; the light stays that of the clear sky). back: a photographed landscape that is seen and mirrored in its place, turned so that its sun stands where ours does"""
    from .stuff import Net
    sc = bpy.context.scene; w = bpy.data.worlds.new("sky"); w.use_nodes = True; sc.world = w; n = Net(w.node_tree); a = math.radians(az - north); t = n.t.nodes.new("ShaderNodeTexSky")
    t.sky_type = "MULTIPLE_SCATTERING"; t.sun_disc = False; t.sun_elevation = math.radians(max(el, -4)); t.sun_rotation = a; t.altitude = 60; t.air_density = 1.0; t.aerosol_density = haze; t.ozone_density = 1.0
    c = t.outputs[0]
    if clouds:
        d = n.split(n.node("ShaderNodeTexCoord", 0)); k = n.math("MAXIMUM", d[2], .03); q = n.xy(n.div(d[0], n.add(k, .12)), n.div(d[1], n.add(k, .12)), 3.7); f = n.add(n.mul(n.noise(q, .55, 7.0, .58), .75), n.mul(n.noise(q, .16, 2.0), .35)); f = n.mul(n.step(f, .50, .80) if el > 3 else n.step(f, .50, .68), n.mul(n.step(d[2], .02, .20), clouds))
        n_ = n.t.nodes.new("ShaderNodeMix"); n_.data_type = "RGBA"; s = [i for i in n_.inputs if i.type == "RGBA"]; n.put(n_, 0, f); n.t.links.new(c, s[0]); wb = n.tone(c, .25, 2.1) if el > 3 else n.mix(1.0, n.tone(c, .8, 1.0), "#cbb6c2", "MULTIPLY");          # after sunset: thin mauve bands, darker than the sky behind them
        n.t.links.new(wb, s[1]); c = next(o for o in n_.outputs if o.type == "RGBA")
    if el <= 3: c = n.mix(1.0, c, (.92, 1.04, .98), "MULTIPLY")          # after sunset the computed sky is lilac, white walls in it too: the blue hour is blue
    if back and el > 5:
        from . import assets as A
        path = A.haven(back, "8k"); turn, lum = _sun_of(back); m = n.node("ShaderNodeMapping", None); n.put(m, "Vector", n.node("ShaderNodeTexCoord", 0)); m.inputs["Rotation"].default_value = (0, 0, a - turn); e = n.t.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(path, check_existing=True); n.t.links.new(m.outputs[0], e.inputs[0])
        q = n.t.nodes.new("ShaderNodeVectorMath"); q.operation = "SCALE"; n.t.links.new(e.outputs[0], q.inputs[0]); q.inputs["Scale"].default_value = 1 / lum; g = n.t.nodes.new("ShaderNodeGamma"); n.t.links.new(q.outputs[0], g.inputs[0]); g.inputs[1].default_value = .90          # a photographer's sky: the blue lighter than on the measured photo, pale towards the horizon
        low = n.step(n.split(n.node("ShaderNodeTexCoord", 0))[2], .0, .30, .34, .13) if "puresky" in back else 0.0; air = n.t.nodes.new("ShaderNodeRGB"); air.outputs[0].default_value = (6.0, 7.4, 9.2, 1); p_ = n.split(g.outputs[0]); hi, lo = n.math("MAXIMUM", p_[0], n.math("MAXIMUM", p_[1], p_[2])), n.low(p_[0], n.low(p_[1], p_[2])); lit = n.mul(n.step(n.div(lo, n.math("MAXIMUM", hi, .001)), .50, .80), n.step(hi, 1.2, 2.2)); q = n.mix(low, n.tone(g.outputs[0], 1.0 if "puresky" in back else 1.06, n.mul(SKY * (1.12 if "puresky" in back else 1.0), n.add(1.0, n.mul(lit, CLOUD))), .472 if "puresky" in back else .487), air.outputs[0]).node; lp = n.node("ShaderNodeLightPath", None); f = n.math("MAXIMUM", lp.outputs["Is Camera Ray"], n.math("MAXIMUM", lp.outputs["Is Glossy Ray"], lp.outputs["Is Singular Ray"])); x = n.t.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; i = [k for k in x.inputs if k.type == "RGBA"]; n.put(x, 0, f); n.t.links.new(c, i[0]); n.t.links.new(next(k for k in q.outputs if k.type == "RGBA"), i[1]); c = next(k for k in x.outputs if k.type == "RGBA")
    b = n.t.nodes.new("ShaderNodeBackground"); n.t.links.new(c, b.inputs[0]); b.inputs[1].default_value = strength; o = n.t.nodes.new("ShaderNodeOutputWorld"); n.t.links.new(b.outputs[0], o.inputs[0])
    w.cycles.sampling_method = "MANUAL"; w.cycles.sample_map_resolution = 1024
    if el > .5:
        # the direct sun: 1.0 = a clear midday; lower, it comes through more air and is warmer
        m = 1 / (math.sin(math.radians(el)) + .50572 * (el + 6.07995) ** -1.6364); T = [math.exp(-k * m * (.55 + .45 * haze)) for k in (.115, .165, .285)]; l = bpy.data.lights.new("sun", "SUN"); l.energy = SUN * max(T) * strength; l.color = [v / max(T) for v in T]; l.angle = math.radians(soft)
        s = bpy.data.objects.new("sun", l); sc.collection.objects.link(s); e = math.radians(el); s.rotation_euler = mathutils.Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler()
    return w


def _sun_of(id):
    """where the sun stands in a photographed sky (radians from +y, clockwise) and how bright its blue is"""
    import os
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    import cv2
    from . import assets as A
    im = cv2.imread(A.haven(id, "1k"), cv2.IMREAD_UNCHANGED)[..., :3].astype(float); l = im @ [.0722, .7152, .2126]; h, w = l.shape; b = cv2.GaussianBlur(l, (0, 0), 3); y, x = np.unravel_index(b.argmax(), b.shape); u = x / w; phi = math.pi - 2 * math.pi * u           # Blender: the middle of the picture looks to +x, angles grow against the clock
    return math.pi / 2 - (phi - math.pi) - math.pi if False else math.pi / 2 - _angle(u), float(np.median(l[int(h * .22):int(h * .42)]))


def _angle(u): return math.pi - 2 * math.pi * u + 0.0


SKY = 5.3        # brightness of the photographed blue in the same measure
CLOUD = .85      # so much brighter are the sunlit sides of the clouds than on the measured photo: as white as white plaster in the sun, or the sky looks heavy
SUN = 118.0      # measured against this sky (irradiance about 12 with the sun at 32 degrees): direct sun about 8 times the sky, as on a clear day


def camera(eye, target, lens=24, shift=0.0, level=True, stop=None, focus=None, ratio=9 / 16):
    """an architect's camera: level, so that upright lines stay upright; `shift` moves the picture up or down like a shift lens (part of the picture height)"""
    sc = bpy.context.scene; c = bpy.data.cameras.new("cam"); o = bpy.data.objects.new("cam", c); sc.collection.objects.link(o); e, t = mathutils.Vector(eye), mathutils.Vector(target)
    if level: t = mathutils.Vector((t.x, t.y, e.z))
    o.location = e; o.rotation_euler = (t - e).to_track_quat("-Z", "Y").to_euler(); c.lens = lens; c.sensor_width = 36; c.shift_y = shift * ratio; c.clip_start = .03; c.clip_end = 3000
    if stop: c.dof.use_dof = True; c.dof.aperture_fstop = stop; c.dof.focus_distance = focus or (mathutils.Vector(target) - e).length
    sc.camera = o; return o


def look(sc, exposure=0.0, view="AgX", contrast="AgX - Medium High Contrast", white=None):
    v = sc.view_settings; v.view_transform = view; v.look = contrast; v.exposure = exposure; v.gamma = 1.0
    if white: v.use_white_balance = True; v.white_balance_temperature = white
