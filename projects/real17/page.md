# real17: apartment house with two shops on a sloping corner plot

## Still wrong or open
1. **Ground at the street corner: please check.** Every sheet writes "160.64" and "+0.54" for the building corner at the crossing. Both cannot be right:
   161.18 - 0.54 = 160.64. I built **+0.54**, because two facades, section A-A, the levels at the shop doors (-0.35 and +0.20) and the three steps follow it. But the
   streets and plot corners around (-1.31, -1.77) speak for -0.54. If -0.54 is true, this corner of the ground is 1.08 m too high and shop 7 needs five steps.
2. **Steep bank.** With +0.54 the ground falls about 2.2 m on 5 m from that corner to the crossing. I built a level strip of 1.20 m along the walls, so that every door has a place to stand, then a bank with
   steps up to the two shop doors, and low walls where a parking place cuts into it (up to 1 m). No sheet shows how it should be.
3. **Raised roof over the door of terrace 5.** Two facades show only its outline (pointed door, slope from +14.10 to +14.70, then a level line back). The roof plan and section A-A leave it out. How it runs into the big roof is my design; it stops just before the line of section A-A.
4. **Shop windows below the pavement.** At shop 7 the pavement stands up to 34 cm above the shop floor. The facades let the glass run into the ground. I put a low wall there.
5. **Kerb.** Every level written on the road is 18 cm lower than the plot border beside it. That looks like a kerb, but none is drawn; the clay has a smooth fall.
6. **Basement WC windows** (50/50) lie fully below the ground. I added two light wells.

## Where the sheets disagree, and what I took
| what | sheets say | taken |
|---|---|---|
| flat box over the door of terrace 6 | front facade: yes, up to +14.70; roof plan: nothing | built, a 2.10 m door does not fit under the tiles |
| roof in section A-A | drawn through the ridge (+15.72); the cut goes through the side face, tiles at +14.24 | roof plan |
| roof in section B-B | drawn at ridge height, 1.86 m beside the ridge | roof plan |
| slope 40 % on all faces | with the written levels it is 40.3 to 41.7 % | levels +12.50 and +15.72 |
| second back window | back facade 19 cm nearer to the neighbour | plan (85-150-85-150) |
| French windows | label 180/210, front facade 240 high | 240 |
| front balcony doors | label 210, front facade 220 | 220 |
| emergency exits at the back | plan 100 wide, facade 80; they stand on the ground (+0.35, +0.40), the floor inside is +0.20 | 100 wide, sill at the ground |
| main entrance door | plan 1.50 wide, facade 1.34 | 1.50 |
| balcony parapets | back facade: one face down to the slab underside; front and side facade: slab edge 20 cm behind the parapet | front and side facade (two against one); a thin plate at floor level carries the parapet |
| railing of the French windows | front facade a panel with a rail above, detail sheet open bars | front facade; the panel is glass in the .blend |
| bathroom windows | section B-B 1.50 to 2.00 over the floor, facade 1.70 to 2.30 | facade (label 50/60) |
| shop front | section A-A glass up to the slab, facades up to +2.60 | +2.60 |
| length of section A-A | 13.09; the plan has 13.00 at the cut | plan |
| ground floor stair | plan 19 x 17.36, section copies the 17.64 cm steps | plan |
| entrance doors of the flats | missing in section B-B, on all plans | plans |
| dormer to the side street | facade 24 cm nearer to the street | plans |
| air shafts | north +16.22 or +16.00; south +15.13 or +14.76 | +16.00 and +14.76 (the facades that fit the plan) |
| water tank | ground floor plan 30 cm nearer to the border | site plan |
| shop stairs, inner stairs | text 27 cm treads, drawn 25 | drawn |

## What I had to infer (each part carries this note in the .blend)
Level strip along the walls, steps to the shops, low walls round the parking places, low wall in the shop windows, light wells, small roof over the door of terrace 5, how far the window bands stand out (3 cm), top and floor of the French window frames, platform of the lift machine room (thickness),
rails of the inner stairs and the shop stair, height of the pump box (90 cm), lid of the tank, level of the parking places (street level, 2 % up), ground of the two neighbour plots (level with the border; their houses are not drawn).

## Drawn but left out
Furniture, lift cabin, lines of tiles, building line of the zoning plan, sewer. Doors are built closed, as the plans draw the leaf in its frame. The detail sheets (stair, system section, lift, roof) are general
sheets of other buildings: their levels and sizes do not fit this house.

## Checks
| sheet | drawn lines not explained |
|---|---|
| basement, ground, 1st+2nd, 3rd, attic, roof plan | 0.0 m |
| front, the side street, back facade | 0.0 m |
| section A-A, section B-B | 0.0 m |
| site plan | 0.0 m |

3 cm tolerance, both directions. **All 63 written room areas agree** within 3 %, **all 94 written levels** within 4 cm. The 16 columns stand on each other to the millimetre.

## Found while rendering
Only noted here; the clay was not changed.
- **Balcony doors at the front.** The front facade draws them with the lines of a window (frame and empty pane), the plan with the block of a door. The clay has closed wooden leaves, so the kitchens get no daylight. Glass leaves would fit the facade better.
- **Film of earth on two low walls.** Behind parking places 2 and 4 the part `yard` keeps a sheet 0.05 mm thick in front of the low wall. In one colour nobody sees it; with real materials the wall looked like bare earth. In the pictures these faces get the finish of the wall; `ground.py` should cut the yard 1 mm wider there.
