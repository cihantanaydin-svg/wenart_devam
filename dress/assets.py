"""Where every borrowed thing comes from: Poly Haven (CC0) and Amazon Berkeley Objects (CC-BY 4.0), fetched once into the asset folder (never into git).
What a scene uses gets a line in dress/assets.csv: id, source, author, licence, safe for commercial use.
    python3 -m dress.assets haven sofa_02 oak_veneer_01 ..   |   abo B0718WYQ8D ..   |   list"""
from __future__ import annotations
import csv, json, os, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get("DRESS_ASSETS", "/home/user/work/assets")
LIST = os.path.join(HERE, "assets.csv")
UA = {"User-Agent": "dress-kit/1.0"}
API = "https://api.polyhaven.com"
ABO = "https://amazon-berkeley-objects.s3.amazonaws.com"


def get(url, path=None, tries=4):
    """a small file as bytes, or a file on disk (kept when it is there)"""
    if path and os.path.exists(path) and os.path.getsize(path): return path
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r: b = r.read()
            break
        except Exception as e:
            if k == tries - 1: raise RuntimeError(f"{url}: {e}")
    if not path: return b
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f: f.write(b)
    os.replace(path + ".part", path); return path


LOCK, BROWSE = threading.Lock(), False        # BROWSE: only looking around, nothing goes on the list


def note(id, source, author, licence, safe=True):
    if BROWSE: return
    with LOCK: _note(id, source, author, licence, safe)


def _note(id, source, author, licence, safe):
    rows = {}
    if os.path.exists(LIST):
        with open(LIST, newline="") as f: rows = {r["id"]: r for r in csv.DictReader(f)}
    if id in rows: return
    rows[id] = dict(id=id, source=source, author=author, licence=licence, commercial="yes" if safe else "no")
    with open(LIST, "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "source", "author", "licence", "commercial"]); w.writeheader(); w.writerows(rows[k] for k in sorted(rows))


def info(id):
    p = f"{STORE}/haven/{id}/info.json"
    if not os.path.exists(p):
        d = json.loads(get(f"{API}/info/{id}")); d["files"] = json.loads(get(f"{API}/files/{id}")); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f: json.dump(d, f)
    return json.load(open(p))


def haven(id, res="2k"):
    """a texture set -> {map: path, 'size': metres}; a model -> path of its .gltf; a sky -> path of its .hdr / .exr"""
    d = info(id); F = d["files"]; at = f"{STORE}/haven/{id}"
    note(id, f"https://polyhaven.com/a/{id}", ", ".join(d.get("authors", {})), "CC0")
    if d["type"] == 0:
        r = res if res in F["hdri"] else sorted(F["hdri"], key=lambda k: int(k[:-1]))[-1]; q = F["hdri"][r]; q = q.get("hdr") or q["exr"]
        return get(q["url"], f"{at}/{os.path.basename(q['url'])}")
    if d["type"] == 2:
        g = F["gltf"]; r = res if res in g else sorted(g, key=lambda k: int(k[:-1]))[0]; q = g[r]["gltf"]
        for n, v in q.get("include", {}).items(): get(v["url"], f"{at}/{r}/{n}")
        return get(q["url"], f"{at}/{r}/{id}.gltf")
    out = {"size": tuple(v / 1000 for v in d["dimensions"][:2])}
    for want, names in dict(color=("Diffuse", "diff", "col_1", "coll1", "col_01", "Color"), rough=("Rough", "rough"), normal=("nor_gl",), height=("Displacement", "disp"), ao=("AO",), metal=("Metal",)).items():
        k = next((n for n in names if n in F), None)
        if k is None: k = next((n for n in F if n.lower().startswith(want[:3]) and isinstance(F[n], dict) and "1k" in F[n]), None) if want == "color" else None
        if k is None: continue
        r = res if res in F[k] else sorted(F[k], key=lambda q: int(q[:-1]))[-1]; q = F[k][r].get("jpg") or F[k][r].get("png") or next(iter(F[k][r].values()))
        out[want] = get(q["url"], f"{at}/{os.path.basename(q['url'])}")
    return out


def abo(id):
    """one product of Amazon Berkeley Objects as .glb"""
    p = f"{STORE}/abo/{id}_2k.glb"
    if not os.path.exists(p): f = get(f"{ABO}/3dmodels/original/{id[-1]}/{id}.glb", f"{STORE}/abo/{id}.glb"); p = slim(f); os.remove(f) if p != f else None          # only the slim copy is kept: the originals fill the disk
    note(id, "https://amazon-berkeley-objects.s3.amazonaws.com", "Amazon.com, Matthieu Guillaumin (Amazon Berkeley Objects)", "CC-BY 4.0"); return p


def slim(path, most=2048):
    """the same .glb with its pictures at 2k: nobody sees more of a chair, and it loads and travels four times as fast"""
    import io, struct
    from PIL import Image
    out = path[:-4] + "_2k.glb"
    if os.path.exists(out): return out
    b = open(path, "rb").read(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); k = 20 + n; m = struct.unpack("<I", b[k:k + 4])[0]; bin_ = b[k + 8:k + 8 + m]; views = j["bufferViews"]; pic = {i["bufferView"]: i for i in j.get("images", []) if "bufferView" in i}; new = bytearray()
    for i, v in enumerate(views):
        d = bin_[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
        if i in pic:
            im = Image.open(io.BytesIO(d))
            if max(im.size) > most: im = im.resize([max(1, round(s * most / max(im.size))) for s in im.size], Image.LANCZOS); q = io.BytesIO(); a = "A" in im.getbands() and im.getchannel("A").getextrema()[0] < 250; im.save(q, "PNG") if a else im.convert("RGB").save(q, "JPEG", quality=93, subsampling=0); d = q.getvalue(); pic[i]["mimeType"] = "image/png" if a else "image/jpeg"
        while len(new) % 4: new.append(0)
        v["byteOffset"] = len(new); v["byteLength"] = len(d); new += d
    while len(new) % 4: new.append(0)
    j["buffers"][0]["byteLength"] = len(new); t = json.dumps(j, separators=(",", ":")).encode(); t += b" " * (-len(t) % 4)
    with open(out + ".part", "wb") as f: f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(new)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(new), 0x004E4942) + bytes(new))
    os.replace(out + ".part", out); return out


def many(kind, ids, at_once=8, **k):
    """fetch side by side, to look around: what a scene really uses is noted when the scene is built"""
    global BROWSE; BROWSE = True; f = dict(haven=haven, abo=abo)[kind]
    def one(i):
        try: return i, f(i, **k)
        except Exception as e: return i, f"!! {e}"
    with ThreadPoolExecutor(at_once) as ex: return dict(ex.map(one, ids))


if __name__ == "__main__":
    if sys.argv[1] == "list": print(open(LIST).read())
    else:
        r = many(sys.argv[1], sys.argv[2:])
        for i, p in r.items(): print(i, p if isinstance(p, str) else {k: (os.path.basename(v) if isinstance(v, str) else v) for k, v in p.items()})
