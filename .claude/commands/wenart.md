---
description: From a drawing (DWG) to the whole package: every different room, five outside views, five clay views, every different floor from above, direction plans, finished Blender and 3D files, one zip
argument-hint: <project folder in drawings/ or the DWG file> [style, for example japandi; without one all six]
---
Make the package of **$ARGUMENTS**. `CLAUDE.md` holds the rules and the traps: read it first. Work alone to the end; decide, write it down, go on. Send pictures at every stage. If no style is named, everything is made in all six styles.

**1. The clay** (only if `projects/<p>/model.py` is missing). A DWG file goes into its own folder `$CLAY_DRAWINGS/<p>/<p>.dwg` (never into git without the word of the user). Then all steps of `/clay <p>` (`.claude/commands/clay.md`), strangers included: the clay is the truth for everything after
   it. A finished project: `python3 -m projects.<p>.run files` writes `model.pkl`, `.blend`, `.glb` into the work folder.

**2. The scene** (only if `projects/<p>/scene.py` is missing). After the pattern of `projects/real17/scene.py` (streets, slope) or `real07` (villa, garden): storeys with their levels and the texts of the plan that name the rooms, `RULES` (which part has which finish), `LAT`, `NORTH`, `garden()`, ground.
   `python3 -m dress.site <p>` prints rooms and windows: every room of the sheets must be there, with its use. `python3 -m dress.layout <p>` draws the plan with the drawn furniture and its handles. In `layout(site)` name every drawn piece by its handle (what is it, where is its front), for each really
   different flat; a room without drawn furniture stays empty there: the kit furnishes it by its use. Never type a coordinate read from a picture. `views.py` may stay an empty `VIEWS = {}`.

**3. The plan of the pictures.** `python3 -m dress.whole <p>` prints the different rooms and floors and draws each floor with its furniture: look at every plan like an architect; a wrong use or a bad place is corrected in the rule (`dress/whole.py`) or, when the drawing says so, in `layout`.
   `python3 -m dress.package <p> plans` finds all cameras once (the same in every style) and draws the direction plans. Look at them. A camera that must be another one gets an entry of the same name in `views.py`.

**4. A look before the money.** `python3 -m dress.package <p> <one style> scenes` first (about 6 minutes a style; it needs no pod). Then `python3 -m dress.pod start --minutes 60 --cards 1 --why "<p>"` (limits in `CLAUDE.md`, rule 6) and `python3 -m dress.package <p> <one style> pictures --width 1280 --samples 60`:
   look at every picture, whole and enlarged. Lines with "!" in the log name things right before a lens or cut by the frame. Fix causes in the kit, not in one picture. Delete the test pictures, or use `--again`.

**5. The package.** `scenes` for the first two or three styles (5 GB of disk each), then a pod with `--cards 2 --minutes 120`, then `python3 -m dress.package <p> [style | all]`. It does the rest: pictures (2560 x 1440), models, sheets, index page, zip. It goes on where it stopped. At the end `python3 -m dress.pod stop`; `status` must show no pod.

**6. Fresh eyes.** Workflow `judges` on neutral copies: same building? which style? would an architect show it? Fix, render the pictures concerned again, a line in `dress/scores.md`.

**7. Deliver.** The zip `<work>/<p>/package/<p>_package.zip`, the sheets as pictures in the chat, and a short page in simple English: what is good, what is still not real, what to decide, safe for commercial use and why, minutes and cost. Faults of the clay go into `projects/<p>/page.md`. Code is committed, pictures, models and new drawings are not.
