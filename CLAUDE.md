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
   Roofs: the drawn hips, valleys and ridges close into faces (`clay/roof.py`). Windows and doors: place and width from the plan, heights and bars
   from the facade (`parts.joinery`), shapes on a facade are raised with `solid.upright`.
5. *Check both ways* (`clay/check.py`): every drawn line is in the model or has a written reason; every model edge is drawn or
   inferred. Plus written numbers: areas, risers, level marks.
6. *Fresh eyes.* Agents that see only the sheets and the clay get: "You are the architect of this project. What is wrong?" Fix,
   repeat. A score never overrules a picture that looks wrong.
7. *Silent or contradicting sheets:* decide like an architect, set `inferred=` on the part, list it in `page.md`. Do not stop to ask.
   When something goes wrong, first ask which picture or measuring tool would have shown it.

**Run.** `python3 -m projects.<p>.run` does everything (about 10 min): checks, sheet pictures, overlays, clay, .blend, .glb (`clay/run.py`). Single
steps: `projects.<p>.checks [name]`, `projects.<p>.pictures [name | all:01,16] [width] [samples]`, `projects.<p>.run files`. The results
land in the work folder (`OUT` in `model.py`). Done: real04, real07. `./setup.sh` installs the tools once per machine
(Python packages, LibreDWG with one fix). Set `CLAY_DRAWINGS` to the folder that holds `real04/deneme1.dwg` and so on.

**Client drawings, overlays, renders, .blend and .glb never go into git: this repository is public.**

**Order.** real04 and real07 done; next real17, real13, real08 (no waiting in between). Then real12, real14, real18, not opened before that.

**Traps hit so far**
- DWG units lie; take the scale from a dimension text. Move to a local origin before any geometry, then set tolerances.
- A file may be drawn in metres of paper (1:50, 1:200, 1:20 side by side): one frame per sheet, scale from its title and a dimension.
- Exploded blocks leave loose attributes: the level numbers are in their tags (`dwg.py` reads them). Marks without numbers mean: look again.
- Text has `\U+0130` codes; some entities are broken: load one by one and print how many were skipped.
- Wall lines stop 1 to 50 cm short of each other: close them and print each closing. A door can sit on a wall that was never cut.
- Columns a few mm off the wall face give hairline steps: outlines are joined, simplified and snapped before they are raised.
- Faces that share a plane flicker in the render: cut one solid out of the other (`check.shared` lists such parts). Long sloping strips: cut across the slope (`ribbon`).
- Level marks may stand on the top of one slab and on the underside of another: measure from slab top to slab top.
- Old schemes stay in the file next to the final one: choose by title, frame and fit to the site outline (cm).
- A written reason can hide a fault: a window passed the check although its panes stood 15 cm beside the opening, because the whole box was excused. Excuse
  single lines, and look at every excused spot in the clay. Place and size of a thing must come from the same sheet.
- Rendering: light at half size, edge lines by rays at double size. The embree default lets rays slip between triangles: use `clay/rays.py`.
