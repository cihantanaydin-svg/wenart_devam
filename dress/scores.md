# Reviews by fresh eyes

Four questions to agents that never saw the scene: same building? real between photos? which style? would an architect show it? (`.claude/workflows/judges.js`). "Real" = how sure the judge was that the picture is made by a
computer (1 = sure); the real photos beside it got 0.02 to 0.12, one 0.93.

| project | style | round | same building | real (mean of my pictures) | faults the architect named | GPU minutes | USD | what was done |
|---|---|---|---|---|---|---|---|---|
| real07 | Scandinavian | 1 | outside no difference; inside not compared (my clay pictures were black) | 0.95 | 16 must, 34 should, 18 small | 39 | 0.59 | photographed horizon, filled pillows, handles, joints, sink, hood, grain along the boards, finished neighbours, pavement |
| real07 | Scandinavian | 2 | no difference, outside and inside (only pool rim finish, paving 15 px high at the street wall, one open door leaf not recognised) | 0.76; basin close-up 0.04 and bath 0.10 = taken for photos, rooms and garden 0.85 to 0.95 | 25 must, 86 should, 22 small | 11 | 0.17 | light meter (walls were at 160 of 255), beds and cushions new, garden sky, palms and neighbours new, kitchen corner, tap, cords, sockets, curtains before beams, one oak tone, Berber rug, plants in plain pots |
| real07 | Scandinavian | 3 | no difference in the building (only the width of the pool's stone band, a finish) | 0.89 (0.80 to 0.95); the photos beside it 0.02 to 0.12. Reasons now: too clean and even, garden behind the glass, equal chairs | 8 must (3 of them drawn furniture, 4 the sheer that hung on nothing), 49 should, 35 small | 38 | 0.57 | second curtain rod, sheer partly open, neutral oak frames, shorter twigs, matt picture glass, oven, cameras, a little less light |
| real07 | all six, first test | 3 | lock test in every style: no difference | not asked | which style? 24 of 24 pictures named right (0.80 to 0.98 sure) | 25 | 0.37 | desks and night tables that fit their drawn place, sun patches softer |
| real07 | Scandinavian, 16 final pictures of 2560 px | 4 | no difference in the building | 0.75 (basin) to 0.95 (garden, seen from outside); photos beside them 0.02 to 0.12. Reasons: even clean walls, equal chairs, garden made of parts, twigs like plastic | 4 must (3 fixed: loungers in the way, lamp shades, prints; the palm before the facade is drawn on the site plan and stays), 45 should, 31 small | 41 | 0.60 | loungers along the pool, pool lights, oven of 60 x 60 cm, three bedrooms with their own prints, glowing shades, smaller leaves on shrubs, sheers closed, lamps less orange by day |

The judges can read the project notes, so "real" is not a fully blind answer; two of them said so themselves.
