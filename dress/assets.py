"""Where every borrowed thing comes from: Poly Haven (CC0), Amazon Berkeley Objects (CC-BY 4.0) and the free models of BlenderKit (CC0 or royalty free), fetched once into the asset folder (never into git).
What a scene uses gets a line in dress/assets.csv: id, source, author, licence, safe for commercial use.
    python3 -m dress.assets haven sofa_02 oak_veneer_01 ..   |   abo B0718WYQ8D ..   |   list
    python3 -m dress.assets find "linen armchair" sheet.jpg [how many]          the free BlenderKit models for these words, with id (bk:..), size and licence"""
from __future__ import annotations
import csv, json, os, sys, threading, urllib.parse, urllib.request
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


def met(id):
    """an old painting of The Metropolitan Museum of Art, from its open collection of works without copyright"""
    p = f"{STORE}/met/{id}.jpg"
    if not os.path.exists(p): os.makedirs(os.path.dirname(p), exist_ok=True); get(f"https://storage.googleapis.com/gcs-public-data--met/{id}/0.jpg", p)
    note(f"met:{id}", f"https://www.metmuseum.org/art/collection/search/{id}", "The Metropolitan Museum of Art, Open Access", "CC0"); return p


def abo(id):
    """one product of Amazon Berkeley Objects as .glb"""
    p = f"{STORE}/abo/{id}_2k.glb"
    if not os.path.exists(p): f = get(f"{ABO}/3dmodels/original/{id[-1]}/{id}.glb", f"{STORE}/abo/{id}.glb"); p = slim(f); os.remove(f) if p != f else None          # only the slim copy is kept: the originals fill the disk
    note(id, "https://amazon-berkeley-objects.s3.amazonaws.com", "Amazon.com, Matthieu Guillaumin (Amazon Berkeley Objects)", "CC-BY 4.0"); return p


BKIT = "https://www.blenderkit.com/api/v1"


def _bk(query, n=1): return json.loads(get(f"{BKIT}/search/?query={urllib.parse.quote(query)}&page_size={n}"))["results"]


def bkit(id):
    """one free model of BlenderKit as .blend with pictures of 2k (its .glb loses materials). id: 'bk:' and the number that stays the same through all versions. The licence is checked, not trusted: only CC0 and royalty free"""
    import uuid
    k = id[3:]; at = f"{STORE}/bkit/{k}"
    if not os.path.exists(at + ".json"):
        d = _bk(f"asset_base_id:{k}")[0]; assert d["isFree"] and d["license"] in ("cc_zero", "royalty_free"), f"{id}: {d['license']}"
        os.makedirs(os.path.dirname(at), exist_ok=True); json.dump(dict(name=d["name"], author=(d["author"].get("fullName") or "").strip(), licence="CC0" if d["license"] == "cc_zero" else "BlenderKit royalty free", url=f"https://www.blenderkit.com/asset-gallery-detail/{d['id']}/", file=next(f["downloadUrl"] for t in ("resolution_2K", "resolution_1K", "blend") for f in d["files"] if f["fileType"] == t)), open(at + ".json", "w"))
    q = json.load(open(at + ".json"))
    if not os.path.exists(at + ".blend"): get(json.loads(get(f"{q['file']}?scene_uuid={uuid.uuid4()}"))["filePath"], at + ".blend")
    note(id, q["url"], q["author"], q["licence"]); return at + ".blend"


def find(words, out, n=24):
    """a sheet of the free models for these words, best rated first; the designs of named makers are left out"""
    import io
    from PIL import Image, ImageDraw
    R = [d for d in _bk(f"{words} asset_type:model is_free:true order:-score", min(100, n * 3)) if d["license"] in ("cc_zero", "royalty_free") and not d["dictParameters"].get("manufacturer")][:n]
    im = Image.new("RGB", (6 * 260, max(1, -(-len(R) // 6)) * 312), "white"); g = ImageDraw.Draw(im)
    for i, d in enumerate(R):
        x, y = i % 6 * 260, i // 6 * 312; q = d["dictParameters"]
        try: t = Image.open(io.BytesIO(get(d.get("thumbnailMiddleUrl") or d["thumbnailSmallUrl"]))).convert("RGB"); t.thumbnail((256, 256)); im.paste(t, (x, y))
        except Exception as e: g.text((x + 4, y + 100), str(e)[:40], fill="red")
        s = " x ".join(f"{q.get('dimension' + a, 0):.2f}" for a in "XYZ"); g.text((x + 3, y + 258), f"{i} {d['name'][:36]}\n{s} m  {d['license'][:7]}  {q.get('faceCount', 0) // 1000}k", fill="black"); print(f"{i:3d} bk:{d['assetBaseId']}  {d['name'][:46]:46s} {s} m  {d['license']}  {q.get('faceCount', 0) // 1000}k faces")
    im.save(out, quality=90)


def path(id, res="2k"):
    """a model of any of the three sources by its id"""
    return bkit(id) if id.startswith("bk:") else abo(id) if id[0] == "B" and id[1:3].isalnum() and id.isupper() else haven(id, res)


def bring(path):
    """opens a model file in the running Blender -> its new objects; what a .blend makes with modifiers and curves comes as plain meshes"""
    import bpy
    old = set(bpy.data.objects)
    if not path.endswith(".blend"): bpy.ops.import_scene.gltf(filepath=path); bpy.context.view_layer.update(); return [o for o in bpy.data.objects if o not in old]
    with bpy.data.libraries.load(path) as (a, b): b.objects = a.objects
    new = [o for o in b.objects if o is not None]; col = bpy.context.scene.collection
    for o in new:
        if not o.users_collection: col.objects.link(o)
    bpy.context.view_layer.update(); d = bpy.context.evaluated_depsgraph_get(); out = []
    for o in new:
        if o.type in ("MESH", "CURVE", "FONT", "SURFACE") and not o.hide_render and (m := bpy.data.meshes.new_from_object(o.evaluated_get(d), preserve_all_data_layers=True, depsgraph=d)) and len(m.polygons): q = bpy.data.objects.new(o.name, m); q.matrix_world = o.matrix_world; col.objects.link(q); out.append(q)
    for o in new: bpy.data.objects.remove(o)
    for t in list(bpy.data.node_groups):
        if t.name.startswith("glTF"): t.name = "old " + t.name          # an old one from the file would be taken for the importer's own, and the next .glb would fail
    bpy.context.view_layer.update(); return out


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
    global BROWSE; BROWSE = True; f = dict(haven=haven, abo=abo, bkit=bkit)[kind]
    def one(i):
        try: return i, f(i, **k)
        except Exception as e: return i, f"!! {e}"
    with ThreadPoolExecutor(at_once) as ex: return dict(ex.map(one, ids))


if __name__ == "__main__":
    if sys.argv[1] == "list": print(open(LIST).read())
    elif sys.argv[1] == "find": find(sys.argv[2], sys.argv[3], int((sys.argv + [24])[4]))
    else:
        r = many(sys.argv[1], sys.argv[2:])
        for i, p in r.items(): print(i, p if isinstance(p, str) else {k: (os.path.basename(v) if isinstance(v, str) else v) for k, v in p.items()})
