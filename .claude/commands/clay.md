---
description: Make the accurate 3D clay of one project from its DWG, from the first look to the delivery
argument-hint: <project folder in drawings/, for example real12>
---
Make the clay of **$ARGUMENTS**. `CLAUDE.md` holds the goal, the method and the traps: read it first. Work alone to the end; decide, write it down, go on.

1. `./setup.sh` if a tool is missing. The DWG lies in `drawings/<p>/` (or in `$CLAY_DRAWINGS/<p>/`). A `brief.yaml` beside it holds words of the user: they count.
2. `python3 -m clay.desk survey <file.dwg> <work>/<p>/survey` and look at every picture. Then read every sheet close up (`clay/look.py`). If you can start agents, let three or four read different sheets
   independently and compare; else read twice. Find the conflicts now: levels, stacking of the plans, old schemes, swapped titles.
3. Write `projects/<p>/understanding.md`. Make `model.py` with one frame per sheet and a block model; compare it with the site plan and a section before any detail.
4. Read one finished project as an example: `projects/real08` (several buildings, basements, car park), `real07` (hip roofs, pools), `real17` (sloping street, walls that are not square, dormers),
   `real13` (roads at different levels, vault). Its files are the pattern: `model, sheets, ground, checks, pictures, run` and one file per building type. Take parts from `clay/`, not from the other project.
5. Build storey by storey. After each: `python3 -m clay.desk checks <p> <sheet>` until nothing is unexplained (then look at the violet lines: walls that are only excused), and
   `python3 -m clay.desk pics <p> <view>`: open the picture and look for what is wrong. Before you call a building finished: `python3 -m clay.desk walk <p> <level> ..` (rooms without a door, holes at
   stairs, open edges; look at the maps).
6. Everything built: `python3 -m projects.<p>.run` (`run checks` = all but the pictures). Then fresh eyes that know only sheets and clay: copy `drawing` and `clay` of the work folder to `<work>/<p>/review`
   and run the workflow `strangers` (`.claude/workflows/strangers.js`; without workflows give its text to agents) with four of them: storeys and stairs, facades and sections, roof, site and ground.
   Your own look does not replace them: all three builders of the honest test had looked themselves, and strangers still found holes in stairs, floating chimneys, missing doors and beams. Look at each point
   on the sheet yourself (mostly they are right), fix, run, repeat until none is `wrong`. Last round: `last: true`, two strangers who also get `page.md` and name only what it does not say.
7. `page.md`: first what is still wrong, then conflicts and what was taken, then what was inferred. `python3 -m clay.desk pack <p> 01 05 ..`, send pictures first, short simple English. Commit the code. Drawing and results (`desk publish`) go into git only if the user has allowed it for this project.

If something is missing in the kit, add it to `clay/` and write one line about the trap in `CLAUDE.md` (keep it one page).
