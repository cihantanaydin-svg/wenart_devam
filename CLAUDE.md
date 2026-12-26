# WenArt: from the finished clay of a site to photorealistic pictures, in several styles

**Goal now.** Input: a drawing (DWG), or the finished clay of a building (`projects/<p>/`). Output: one zip with photorealistic pictures of it: one of every different room, five outside, five of the clay, every different floor from straight above,
all in six styles (Scandinavian, Japandi, Modern minimal, Mediterranean, Classic, Industrial) unless the user names one; for every picture a plan that shows where it was taken from and which way it looks; the finished building per style as .blend and .glb.
Between two styles only furniture, decor and materials change. **The building never changes.** The user reads short, simple English and wants pictures first. Command: `/wenart <p> [style]` (`.claude/commands/wenart.md`, all steps in order).

**Rules of the render stage** (code in `dress/`, one file per style in `styles/`, per project only `scene.py` and `views.py`, command `/render <p> <style>`)
1. *The building is locked.* `clay/` and the model programs stay as they are. A fault found in a clay goes into the project's `page.md` under "found while rendering"; the picture shows the building as it is. Before
   every final render a test compares each building part with `model.pkl` (0.1 mm); a difference stops the render. Also the same in every style: cameras, sun and sky, ground, garden plants, cars, places of kitchens, baths, toilets, basins.
2. *A style may change* finishes, colour and material of frames, doors and railings (never the shape), furniture, fronts, taps, lamps, curtains, rugs, art, pots, outdoor furniture. *May be added* as separate objects: skirting, door
   trims, handles, switches, sockets, wall panels up to 3 cm. No new openings, niches, beams, ceilings, canopies. A material named on a sheet keeps its type; the style may choose its colour.
3. *The plans draw the furniture:* the checks leave those layers out (`FURN`, `TEFRIŞ` ..). Read them: same place in all styles, other model. Doors open freely, walkways 80 cm, nothing cuts into anything.
4. *Cycles renders the real model.* No image model draws the building or the furniture. A fix goes into the kit or the style file, never into one picture.
5. *Fresh eyes after each stage:* same building? real between photos? which style? would an architect show it? One table: `dress/scores.md`.
6. *RunPod:* the pod gets only the packed scene, one pod at a time, stops itself, 5 USD per GPU hour, 30 USD a day, 4 h per pod, 100 USD for this task; ask before passing one. Never delete on the volume, never print a key.
7. Drawings, renders and models of this stage never go into git. Every set of pictures says: safe for commercial use, yes or no, and because of which assets.

**How a package is made.** `python3 -m dress.package <p> [styles | all] [plans | scenes | pictures | models | sheets | zip]`; without a step all of them; it goes on where it broke off. Its parts: `dress/whole.py` (different rooms and floors, a use and furniture for every room: drawn furniture first, then rules),
`dress/cams.py` (finds all cameras with rays, kept in `<work>/cams.json`, the same in every style; draws the direction plans; an entry of the same name in `views.py` wins), `dress/floors.py` (floors cut open, from above), `dress/export.py` (.blend, .glb). `scenes` first, then the pod: it costs money while it waits.
Order matters: `whole` before `cams` before `plans`; pictures before `models` (they carry the light the meter found). Tested end to end on real17 only.

**How a set for chosen views is made.** `python3 -m dress.finals <p> <style | all>`: scene, lock test, pod, lens finish, one sheet per view (`sheets`). It uses finished scenes again when only the light changed. Styles were set against free reference photos (`styles/references.md`);
models come from BlenderKit (`dress.assets find "<words>" sheet.jpg`), Amazon Berkeley Objects and Poly Haven; no brands. Rounds of the judges: `dress/scores.md`.

**Traps of the render stage**
- Light: by day the meter of `dress/shot.py` sets exposure and white balance, never a hand value per picture. Outside the exposure is the same in every style; inside dark walls stay darker. A lamp beside daylight turns pink or orange: its colour is set
  after the white balance. The noise limit must follow the exposure, or the denoiser paints patterns.
- Rooms behind windows look black or brown from outside by day: lamps in there four times as strong and paler. In the evening dark styles need more light inside (`decor.dusk`).
- What gives a picture away: many equal things in a row, prints or still lifes twice, leaves of one size, cushions that stand like boards, a lamp that hangs on nothing, an empty car park. Cut-off chairs and doors at the edge of the picture: move the camera, for all styles.
- A clay solid can be more than one thing: leaf and frame of a door, wall inside and outside. What hangs on it (handle, tile, picture) asks the solid itself where its bar, leaf or flat face is (`Furnish.stile`, `levers`, `flat`), never the middle of the opening.
- The reach of a room ends at the outer face of its walls: a project that adds openings from the plan can carry a room finish to the facade; one sees it only in styles with different colours inside and outside.
- Photographed land in the sky brings blurred giant trees and a dead straight end of the lawn. Pure sky, own fields, tree belts and hills instead; streets go on to the horizon; grass keeps 15 cm off everything built.
- Several agents in one tree: only small exact replacements, each its own lock for builds, a build waits for 6 GB of free memory. Final pictures start when the kit rests.
- Objects cost more than triangles: rings, hooks and blades go into one object (`Group.one`), equal models share one mesh. No update of the whole scene inside a loop.
- A scene needs 4 to 9 GB to build: two at once are the limit of this machine; the originals of library models fill the disk, only slim copies stay.
- What the kit adds outside (pavement, kerb, gravel, wheel tracks) lies at the level of the clay, at most 1 cm over it: a pavement 5 cm too high swallowed the lowest step of a stair and the foot of a wall. `slope.covered` prints every such place at each pack.
- A small windowless room: its white balance goes to the lamps almost completely, or white tiles look orange. A glass railing counts as glass only once, or it turns into a dark mirror behind the window.
- Glass down to the floor is not always a door: a pull only where a floor or a railing stands outside (`Furnish.leads`). A clay door with its own knob gets no second handle.
- Old paintings come from the open collection of The Metropolitan Museum of Art (`met:<number>` in a style file, CC0): filtered photos in a gold frame look false.
- Library models change their height with their width: what stands on them asks the model for its top (`comfort.desk_height`), never the drawn item. A lamp that is made smaller takes its bulbs with it (`wide`).
- A floor in full sun is fifty times as bright as the wall beside it: the meter holds the sun of that view back (`veil` in `dress/shot.py`), never the exposure.
- A change in `dress/` while the finals run can stop a row. A repaired kit is tried on one whole scene (`dress.render <p> <style> pack`) first, not only on the new function.
- Terms of use are read before a data set is used: the Unsplash data set may only train models, single photos are free.

# How the clays were made (this method stays as it is)

**Goal of the clay.** Input: a Turkish permit set as DWG. Output: an accurate 3D clay of everything on the plot: every building at its real
place, rotation and level, on the real ground, with walls, stairs, ramps, pools, garden structures. Only the clay counts there. It must
work on drawings never seen before.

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
   inferred. Plus written numbers: areas, risers, level marks. `shared`, `skins`, `buried`, `slots`, `swings` find parts in one another, skins of no
   thickness, windows against earth, gaps over doors, drawn door leaves without a door. `clay/walk.py` walks through the model: rooms nobody can reach, holes in front of stairs, open edges. Walls that are only excused are violet on the overlay: look at each.
6. *Fresh eyes.* Agents that see only the sheets and the clay get: "You are the architect of this project. What is wrong?" Fix,
   repeat. A score never overrules a picture that looks wrong.
7. *Silent or contradicting sheets:* decide like an architect, set `inferred=` on the part, list it in `page.md`. Do not stop to ask.
   When something goes wrong, first ask which picture or measuring tool would have shown it.

**Run.** New project: `/clay <p>` (`.claude/commands/clay.md`: the steps in order). Finished project: `python3 -m projects.<p>.run` does everything (20 to 60 min; its last line names the sheets with open lines): checks, sheet pictures, overlays, clay, .blend, .glb (`clay/run.py`). Single
steps: `projects.<p>.checks [name]`, `projects.<p>.pictures [name | all:01,16] [width] [samples]`, `projects.<p>.run files`. The results
land in the work folder (`OUT` in `model.py`). Done: real04, real07, real17, real13, real08, and the honest test real12, real14, real18. While working: `python3 -m clay.desk` (survey, test pictures, single spots, checks, delivery). `./setup.sh` installs the tools once per machine
(Python packages, LibreDWG with one fix). Drawings: `drawings/<p>/<p>.dwg` (another folder: `CLAY_DRAWINGS`). Delivered files: `results/<p>/`, written by `python3 -m clay.desk publish <p>`, only after a delivery.

**What may be in git.** The repository is public. The user allowed the drawings and results of the eight projects above (`.gitignore` names them). Before the drawing of any other project goes in: tell the user. Names and addresses stay out of code, pages and commit
messages.

**Order.** All eight projects are built. The honest test (real12, real14, real18, fresh sessions, no hints) gave: the buildings, their places and storeys were right at the first go, but every builder left 5 to 13 real faults in the parts that only strangers saw (missing doors,
holes at stairs, floating chimneys, beams). Two rounds of strangers cleared them, so step 6 is never skipped. A gap is fixed in the method or the kit, never only in the project. After a change in `clay/`: `projects.<p>.run checks` for all projects.

**Traps hit so far**
*Reading*
- DWG units lie; take the scale from a dimension text. Move to a local origin before any geometry, then set tolerances.
- A file may be drawn in metres of paper (1:50, 1:200, 1:20 side by side): one frame per sheet, scale from its title and a dimension.
- Exploded blocks leave loose attributes: the level numbers are in their tags (`dwg.py` reads them). Text has `\U+0130` codes. Broken entities: load one by one, print how many were skipped.
- Old schemes stay in the file next to the final one: choose by title, frame and fit to the site outline (cm). Titles can be swapped (north / south facade): fit the sheet to the plan.
- Heights can be drawn at another size than they are written (2.95 drawn, 3.00 typed over the dimension). Compare both for every storey; `solid.Warp` is the frame for such sections and facades.
- Level marks may stand on slab top or underside; the structure in a section may lie 3 cm under the written finish level. Section lines jump: cut where the plan says.
- Place and size of a thing come from the same sheet. Sections show things behind the viewer; plans decide.
*Lines to solids*
- Wall lines stop short of each other, or stay open at a door frame: close them (`faces(cap=)`) and print each closing. Not every gap is a door: small ones between frame piers are walls.
- A door beside a cross wall leaves no gap in the lines: `sheet.swings` finds it from its arc.
- Columns a few mm off the wall face give hairline steps: outlines are joined, simplified and snapped before they are raised.
- Stairs: walking lines and dimension texts cut or misnumber steps. `parts.stair` reports every piece without a number: look at each one.
- Faces that share a plane flicker, skins render black: cut one solid out of the other. Long sloping strips: cut across the slope (`ribbon`).
*Checking*
- A written reason can hide a fault. So can a guess about a small leftover: 0.5 m of "kerb" was the end of a roof 24 cm too low. Excuse single lines by handle, never a layer or a box (both hid real faults), and look at every excused spot in the clay.
- `CLAY_SPOTS=1` prints the place of every open line. A rule for a kind of line ("slanted = window sign") needs a length limit, or it swallows a roof slope.
- A line check does not see earth inside a light well, a slab missing over a room, a slot at a window: only eyes and `buried` do. Two outlines that miss each other by a hair leave a wall 2 to 10 mm thick, as high as the real one: `check.fins` finds it, `solid.clean` removes it.
- Checks and pictures take the finished model from a file: ask only `World` for things (`w.home(frame, group)` = a placed building in its own frame, `w.notes` = plot and painted lines), never a variable that `build()` leaves behind.
- Light at half size, edge lines by rays at double size (`clay/rays.py`; the embree default slips between triangles). Three pictures at once is the limit of 15 GB.
- Model space may hold exploded copies of the sheets, all level numbers gone; the originals lie in blocks that are drawn nowhere (`survey` lists them, `dwg.load(.., block=)` reads one). Draw lines from one, numbers from the other. The plotted copy of a sheet can show things the original does not have (a ladder): lay them over each other.
