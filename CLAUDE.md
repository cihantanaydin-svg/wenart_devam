# WenArt: from an architect's DWG to a clay model of the whole site

**Goal.** Input: a Turkish permit set as DWG. Output: an accurate 3D clay of everything on the plot: every building at its real
place, rotation and level, on the real ground, with walls, stairs, ramps, pools, garden structures. Only the clay counts. It must
work on drawings never seen before. The user reads short, simple English and wants pictures first.

**Method** (one folder per project, `projects/<p>/`)
1. *Understand first.* Look at every sheet (`clay/look.py`: `view`, `contact` = one picture per layer, `clusters`). Write
   `understanding.md`: buildings and copies, final sheets, levels, how plans stack, ground, conflicts and what I take. Then a
   block model compared with site plan and section.
2. *I say what a line is, the DWG says where it is.* Never type a coordinate read from a picture; name the entity (handle) and take
   its points. `clay/sheet.py` turns lines into closed faces, closes open ends, finds door gaps and rooms.
3. *The reader builds.* `model.py` / `house.py` / `ground.py` are plain programs on the kit. One world in metres, absolute levels;
   a building type is built once and placed many times. Code moves to `clay/` when a second project needs it.
4. *Ground = areas with levels.* Walls, steps or ramps where areas meet at different levels; buildings cut into it.
5. *Check both ways* (`clay/check.py`): every drawn line is in the model or has a written reason; every model edge is drawn or
   inferred. Plus written numbers: areas, risers, level marks.
6. *Fresh eyes.* Agents that see only the sheets and the clay get: "You are the architect of this project. What is wrong?" Fix,
   repeat. A score never overrules a picture that looks wrong.
7. *Silent or contradicting sheets:* decide like an architect, set `inferred=` on the part, list it in `page.md`. Do not stop to ask.
   When something goes wrong, first ask which picture or measuring tool would have shown it.

**Run.** `python3 -m projects.real04.run` does everything: checks, sheet pictures, overlays, clay, .blend, .glb. Single steps:
`projects.real04.checks [bas|zem|cat|roof|sec|site]`, `projects.real04.pictures [name | all:01,16] [width] [samples]`. The results
land in the work folder (`OUT` in `model.py`). `./setup.sh` installs the tools once per machine
(Python packages, LibreDWG with one fix). Set `CLAY_DRAWINGS` to the folder that holds `real04/deneme1.dwg` and so on.

**Client drawings, overlays, renders, .blend and .glb never go into git: this repository is public.**

**Order.** real04, then wait for the user. Then real07, real17, real13, real08. Then real12, real14, real18, not opened before that.

**Traps hit so far**
- DWG units lie; take the scale from a dimension text. Move to a local origin before any geometry, then set tolerances.
- Text has `\U+0130` codes; some entities are broken: load one by one and print how many were skipped.
- Wall lines stop 1 to 50 cm short of each other: close them and print each closing. A door can sit on a wall that was never cut.
- Columns a few mm off the wall face give hairline steps: outlines are joined, simplified and snapped before they are raised.
- Faces that share a plane flicker in the render: cut one solid out of the other (`check.shared` lists such parts). Long sloping strips: cut across the slope (`ribbon`).
- Level marks may stand on the top of one slab and on the underside of another: measure from slab top to slab top.
- Old schemes stay in the file next to the final one: choose by title, frame and fit to the site outline (cm).
- Rendering: light at half size, edge lines by rays at double size. The embree default lets rays slip between triangles: use `clay/rays.py`.
