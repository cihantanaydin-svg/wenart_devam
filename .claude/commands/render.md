---
description: Photorealistic pictures of one finished project in one style, from the packed scene to the reviewed final pictures
argument-hint: <project, for example real07> <style, for example scandinavian>
---
Render **$ARGUMENTS** (first word: project, second word: style). `CLAUDE.md` holds the rules of the render stage: read it first. Work alone to the end; decide, write it down, go on.

1. The clay: `<work>/<p>/model.pkl` must be there (`python3 -m projects.<p>.run files`, drawings from `CLAY_DRAWINGS`). The style: `styles/<style>.yaml`; a new style is only a new file with the same keys (copy one, change it, look at
   `styles/references.md` first). Models: `python3 -m dress.assets find "linen armchair" sheet.jpg` shows the free ones of BlenderKit; Amazon Berkeley Objects and Poly Haven by id.
2. The project: `projects/<p>/scene.py` (rooms from walls and plan texts, layout: which drawn piece is what, garden, `outside`) and `views.py` (cameras). If they are missing, write them after the pattern of `projects/real07`:
   `python3 -m dress.site <p>` prints rooms and windows, `python3 -m dress.layout <p>` draws the plan with the drawn furniture and its handles. Name a piece by its handle, never type a coordinate read from a picture.
3. `python3 -m dress.render <p> <style> <view> 720 24` = one small picture here. `python3 -m dress.render <p> <style> pack` = the whole scene in one file, after the lock test (every building part has the surface of the clay, 0.1 mm) and the
   clash test (nothing cuts into anything, doors and ways free). Fix every line they print.
4. The pod: `python3 -m dress.pod start --minutes 120 --idle 20 --why "<p> <style>"` (one at a time; it stops itself; limits inside; `dress/pods.md` keeps minutes and cost). While it runs, every small picture made here goes there by itself. Look at small
   pictures of all views (`python3 dress/shot.py <blend> <folder> 1280 140 <views>`), then `python3 -m dress.finals <p> <style>` makes the final ones: scene, lock test, 2560 x 1440, lens finish; `python3 -m dress.finals <p> sheets` puts all styles of a view side by
   side. By day a light meter sets exposure and white balance (`bright` in `views.py` = stops more or less). At the end `python3 -m dress.pod stop`, then `status`: no pod may be left.
5. Look at every picture yourself, whole and enlarged. Then fresh eyes: neutral copies (same size, no telling names, real photos mixed in) and the workflow `judges` (`.claude/workflows/judges.js`). Fix the cause in the kit or in the style
   file, render again, repeat. One line per round in `dress/scores.md`.
6. Send the pictures first, then a short page in short simple English: what is good, what is still not real, what the user should decide, safe for commercial use yes or no and because of which assets (`dress/assets.csv`). A fault of the clay found on the way goes
   into `projects/<p>/page.md` under "found while rendering". Pictures and models never go into git; code after every stage does.
