---
description: Make the accurate 3D clay of one project from its DWG, from the first look to the delivery
argument-hint: <project folder in CLAY_DRAWINGS, for example real12>
---
Make the clay of **$ARGUMENTS**. `CLAUDE.md` holds the goal, the method and the traps: read it first. Work alone to the end; decide, write it down, go on.

1. `./setup.sh` if a tool is missing. The DWG lies in `$CLAY_DRAWINGS/<p>/` (see `DWG` in `projects/real08/model.py` for the default place). A `brief.yaml` beside it holds words of the user: they count.
2. `python3 -m clay.desk survey <file.dwg> <work>/<p>/survey` and look at every picture. Then read every sheet close up (`clay/look.py`). If you can start agents, let three or four read different sheets
   independently and compare; else read twice. Find the conflicts now: levels, stacking of the plans, old schemes, swapped titles.
3. Write `projects/<p>/understanding.md`. Make `model.py` with one frame per sheet and a block model; compare it with the site plan and a section before any detail.
4. Read one finished project as an example: `projects/real08` (several buildings, basements, car park), `real07` (hip roofs, pools), `real17` (sloping street, walls that are not square, dormers),
   `real13` (roads at different levels, vault). Its files are the pattern: `model, sheets, ground, checks, pictures, run` and one file per building type. Take parts from `clay/`, not from the other project.
5. Build storey by storey. After each: `python3 -m clay.desk checks <p> <sheet>` until nothing is unexplained (then look at the violet lines: walls that are only excused), and
   `python3 -m clay.desk pics <p> <view>`: open the picture and look for what is wrong. Before you call a building finished: `python3 -m clay.desk walk <p> <level> ..` (rooms without a door, holes at
   stairs, open edges; look at the maps).
6. Everything built: `python3 -m projects.<p>.run`, then fresh eyes: agents that know only sheets and clay (`clay/review.js` holds the words; run it as a workflow or give the text to agents).
   Your own look does not replace them: both builders of the honest test had looked themselves, and four strangers still found holes in stairs, floating chimneys and missing doors. Fix, run again, repeat until
   nothing visible is found.
7. `page.md`: first what is still wrong, then conflicts and what was taken, then what was inferred. `python3 -m clay.desk pack <p> 01 05 ..`, send pictures first, short simple English. Commit code, never drawings.

If something is missing in the kit, add it to `clay/` and write one line about the trap in `CLAUDE.md` (keep it one page).
