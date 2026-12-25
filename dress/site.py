"""One project ready to be dressed: the locked clay, its rooms, what each is and what lies on its floor."""
from __future__ import annotations
import os
from clay.world import kept
from . import tags


def assemble(model, frames, storeys, rules=(), kinds=None, along=None, same=True):
    """frames: {group: frame of the building}; storeys: the list for all buildings or {group: list}; same: the buildings are copies of one type, rooms are looked for once"""
    w = kept(model.OUT + "/model.pkl"); rooms, hull = {}, {}; K, C = dict(kinds or {}), {}
    for g, f in frames.items():
        S = storeys[g] if isinstance(storeys, dict) else storeys
        k = next(iter(rooms), None); rooms[g], hull[g] = (rooms[k], hull[k]) if same and rooms and not isinstance(storeys, dict) else tags.spaces(w.home(f, g) if f is not None else [p for p in w.parts if p.group == g], S)
        for r in rooms[g]: K.setdefault(r.key, tags.kind_of(r.texts)); C.setdefault(r.key, tags.cover_of(r.texts, K[r.key]))
    return dict(world=w, frames=frames, rooms=rooms, hull=hull, kinds=K, cover=C, rules=list(rules), along=along or {}, cache=model.OUT + "/tags.pkl", out=model.OUT)


def report(s):
    for g, R in s["rooms"].items():
        for r in R: print(f"  {g:12s} {r.key:24s} {s['kinds'][r.key]:9s} {s['cover'][r.key]:8s} {r.area.area:6.1f} m2  {', '.join(r.texts)[:60]}")
        break


if __name__ == "__main__":
    import importlib, sys
    from . import furnish, layout
    S = importlib.import_module(f"projects.{sys.argv[1]}.scene"); s = S.site(); report(s); g = getattr(S, "MAIN", next(iter(s["frames"]))); P = s["world"].home(s["frames"][g], g)
    for r in s["rooms"][g]: print(f"  {r.key:26s} z {r.z0:.2f} to {r.z1:.2f}  box {[round(v, 2) for v in r.area.bounds]}  " + "; ".join(f"{'window' if q.glass else 'door'} {q.w:.2f} wide at ({q.mid[0]:.2f}, {q.mid[1]:.2f}), {q.z0:.2f} to {q.z1:.2f}" for q in furnish.gaps(r, P)))
