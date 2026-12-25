"""What a lens and a sensor add to every photograph: light that spills a little from bright places, darker corners, fine grain. The same for all pictures; nothing is drawn, no edge moves.
    python3 -m dress.finish <in.png> <out.png | out.jpg> [strength]"""
from __future__ import annotations
import sys
import numpy as np


def finish(im, k=1.0, seed=1):
    import cv2
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255; h, w = a.shape[:2]; lin = a ** 2.2; l = lin @ np.array([.2126, .7152, .0722], np.float32)
    hot = lin * np.clip((l - .84) / .16, 0, 1)[..., None]; far = cv2.resize(hot, (w // 8, h // 8), interpolation=cv2.INTER_AREA); glow = cv2.GaussianBlur(hot, (0, 0), w * .003) * .45 + cv2.resize(sum(cv2.GaussianBlur(far, (0, 0), w * s / 8) * g for s, g in ((.012, .33), (.045, .22))), (w, h)); lin = lin + glow * .085 * k          # halation round windows and lamps
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); r = np.hypot((x - w / 2) / w, (y - h / 2) / w) / .574; lin *= (1 - .11 * k * r ** 2.4)[..., None]; a = np.clip(lin, 0, 1) ** (1 / 2.2)
    g = np.random.default_rng(seed); n = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .75 * w / 2560 + .15); n /= n.std(); c = g.normal(0, 1, (h // 2 + 1, w // 2 + 1, 3)).astype(np.float32); c = cv2.resize(cv2.GaussianBlur(c, (0, 0), .8), (w, h)); c /= c.std(); m = a.mean(2); amp = .0062 * k * (1.25 - .75 * m); a = a + (n * amp)[..., None] + c * (amp * .35)[..., None]
    from PIL import Image
    return Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))


if __name__ == "__main__":
    from PIL import Image
    im = finish(Image.open(sys.argv[1]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.0); im.save(sys.argv[2], **(dict(quality=95, subsampling=0) if sys.argv[2].endswith("jpg") else {}))
