"""One project ready to be dressed: the locked clay, its rooms, what each is and what lies on its floor."""
from __future__ import annotations
import os
from clay.world import kept
from . import tags


def assemble(model, frames, storeys, rules=(), kinds=None, along=None, same=True):
    """frames: {group: frame of the building}; storeys: the list for all buildings or {group: list}; same: the buildings are copies of one type, rooms are looked for once"""
    w = kept(model.OUT + "/model.pkl"); rooms = {}; K, C = dict(kinds or {}), {}
    for g, f in frames.items():
        S = storeys[g] if isinstance(storeys, dict) else storeys
        rooms[g] = rooms[next(iter(rooms))] if same and rooms and not isinstance(storeys, dict) else tags.spaces(w.home(f, g) if f is not None else [p for p in w.parts if p.group == g], S)[0]
        for r in rooms[g]: K.setdefault(r.key, tags.kind_of(r.texts)); C.setdefault(r.key, tags.cover_of(r.texts, K[r.key]))
    return dict(world=w, frames=frames, rooms=rooms, kinds=K, cover=C, rules=list(rules), along=along or {}, cache=model.OUT + "/tags.pkl", out=model.OUT)


def report(s):
    for g, R in s["rooms"].items():
        for r in R: print(f"  {g:12s} {r.key:24s} {s['kinds'][r.key]:9s} {s['cover'][r.key]:8s} {r.area.area:6.1f} m2  {', '.join(r.texts)[:60]}")
        break
