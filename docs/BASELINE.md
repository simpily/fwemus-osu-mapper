# Baseline song: Utada Hikaru - One Last Kiss

Every version maps this song with the same settings, so the maps can be played and compared side by side. It is not in the training or test data.

- Audio: `data/baseline/One Last Kiss.mp3` (252 s, sha256 starts `510c6369daf493a0`; not committed: copyrighted)
- Settings: 4.5★ target, seed 0, timing detected (no manual fixes)
- Maps: `outputs/baseline/<version>/` (not committed; regenerate with the command below)

## v1 (rule-based)

    python scripts/generate.py --rhythm rules "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0

| | v1 |
|---|---|
| Timing | 224 BPM, offset 68 ms (detected; the song is ~112 BPM, v1 folds tempos into 120-240) |
| Objects | 747 (0.80 per beat at 224 BPM) |
| Sliders | 44% |
| 1/4 notes (of 224 BPM) | 7% |
| Stars | 4.58 (target 4.5) |
| Half-beat spacing | 75 px |
| Playfield / time overlaps / off grid | 0 / 0 / 0 |
| Close overlaps (non-consecutive stacks) | 6 |

No human map is available for this song, so there is no rhythm F1; it is judged by playing it.

Play-test (2026-12-05): the timing feels odd. The notes follow whatever sound is loudest (mostly the beat and synths), not the vocal line a player expects to click to.

## v1.2 (rhythm model, step 10)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0

The detected timing is still 224 BPM (double the song's ~112). As the baseline rule says, the official v1.2 map uses it; a second map with the true tempo is made for comparison (`--bpm 112 --offset 68 --diff-name "fwemu's Insane (112 BPM)"`).

| | v1 | v1.2 (224 BPM, detected) | v1.2 (112 BPM) |
|---|---|---|---|
| Objects | 747 | 525 | 533 |
| Sliders | 44% | 50% | 23% |
| 1/4 notes (of its BPM) | 7% | 0% | 13% |
| Stars (target 4.5) | 4.58 | 4.49 | 4.49 |
| Half-beat spacing | 75 px | 131 px | 210 px |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

v1.2 places about 30% fewer notes than v1 and spreads them further apart to reach the same stars. Play-test (2026-12-05): the 112 BPM map's timing feels more normal, but it is too boring to play. The official 224 BPM map is more fun, but some fast long sliders feel awkward.

The 112 BPM comparison map was deleted after the play-test.

## v1.2.1 (play-test fixes)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.2.1)"

Map: `outputs/baseline/v1.2.1/` (difficulty "fwemu's Insane (v1.2.1)", so it sits next to the v1.2 map in osu!). Same detected timing, 224 BPM.

| | v1.2 | v1.2.1 |
|---|---|---|
| Objects | 525 | 515 |
| Sliders | 50% | 51% |
| Slider speed | 612 px/s (SM 1.64) | 519 px/s (SM 1.39) |
| Longest slide | 2 beats | 1 beat (longer ones are repeat sliders) |
| Stars (target 4.5) | 4.49 | 4.46 |
| Half-beat spacing | 131 px | 143 px |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Play-test (2026-12-05): way more fun than v1.2. The sliders at the start of the song still feel a bit weird.

## v1.2.2 (slider repeats)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.2.2)"

Map: `outputs/baseline/v1.2.2/`. The odd start in v1.2.1 came from sliders the model wanted 1.5 beats long, which v1.2.1 split into two 0.75-beat slides: the bounce landed off the music's grid (at the song's real 112 BPM, 3/8 of a beat). Only 5% of ranked repeat sliders use 0.75-beat slides (47% use 1/4 beat, 23% use 1/2). Now a 2-beat slider becomes two 1-beat slides and 1.25-1.75 beats are cut to one beat.

| | v1.2.1 | v1.2.2 |
|---|---|---|
| Objects | 515 | 515 |
| Sliders (1/2 beat, 1 beat, 1 beat x2, 0.75 beat x2) | 91 / 128 / 13 / 30 | 91 / 158 / 13 / 0 |
| Stars (target 4.5) | 4.46 | 4.60 |
| Half-beat spacing | 143 px | 154 px |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Play-test (2026-12-05): the start feels better now.

## v1.3 (sliders)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.3)"

Map: `outputs/baseline/v1.3/`.

| | v1.2.2 | v1.3 |
|---|---|---|
| Objects | 515 | 515 |
| Sliders | 51% | 61% (the model alone: 83%, capped at the ranked 90th percentile) |
| Slider shapes (straight / arc / S-curve) | 91 / 171 / 0 | 113 / 164 / 37 |
| Stars (target 4.5) | 4.60 | 4.45 |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Play-test (2026-12-05): feels way better. GEMN "Fatal" (4.8★, 32% sliders, up from 10% in v1.2.2) too.

## v1.4 (placement model)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.4)"

Map: `outputs/baseline/v1.4/`. Same rhythm and sliders as v1.3; positions and slider directions from the placement model.

| | v1.3 | v1.4 |
|---|---|---|
| Objects / sliders | 515 / 61% | 515 / 61% |
| Slider shapes (straight / arc / S-curve) | 113 / 164 / 37 | 94 / 177 / 43 |
| Stars (target 4.5) | 4.45 | 4.41 (spacing x1.34) |
| Move at 1/2 beat / 1 beat (median px) | 155 / 193 | 143 / 187 |
| Turns over 120° / mean turn | 0.25 / 88° | 0.40 / 95° |
| Spacing consistency (human ~0.14) | 0.00 | 0.18 |
| Slider direction vs move (human ~66°) | 7° | 100° |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Play-test (2026-12-06), with GEMN "Fatal" 4.8★ and xi "FREEDOM DiVE↓" 7.2★ / 4.8★ (no vocals): feels better.

## v1.4.1 (star-aware placement)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.4.1)"

Map: `outputs/baseline/v1.4.1/`. Same rhythm as v1.4; the placement model reads the star rating through FiLM.

| | v1.4 | v1.4.1 |
|---|---|---|
| Stars (target 4.5) | 4.41 | 4.48 (spacing x1.34) |
| Move at 1/2 beat / 1 beat (median px) | 143 / 187 | 148 / 219 |
| Turns over 120° | 0.40 | 0.35 |
| Spacing consistency (human ~0.14) | 0.18 | 0.19 |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Also made: GEMN "Fatal" 4.8★ and xi "FREEDOM DiVE↓" 7.2★ / 4.8★ (no vocals; the 7.2★ map's 1-beat moves went from 83 to 195 px).

## v1.4.2 (even spacing for repeated rhythms)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.4.2)"

Map: `outputs/baseline/v1.4.2/`. (A different v1.4.2, keeping streams by cutting other notes, was play-tested on 2026-12-06 and rejected; it was never committed.)

| | v1.4.1 | v1.4.2 |
|---|---|---|
| Objects | 515 | 592 (even spacing aims easier, so the calibration kept more notes) |
| Stars (target 4.5) | 4.48 (spacing x1.34) | 4.51 (spacing x1.18) |
| Spacing consistency (human ~0.14) | 0.19 | 0.15 |
| Move at 1/2 beat / 1 beat (median px) | 148 / 219 | 113 / 164 |
| Turns over 120° | 0.35 | 0.26 |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Also made: GEMN "Fatal" 4.8★ (consistency 0.43 → 0.12) and xi "FREEDOM DiVE↓" 7.2★ (0.26 → 0.14, 1359 objects) / 4.8★ (0.30 → 0.11), no vocals.


## v1.4.3 (whole streams, turn after distance, slider bends)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.4.3)"

Map: `outputs/baseline/v1.4.3/`.

| | v1.4.2 | v1.4.3 |
|---|---|---|
| Objects | 592 | 503 (the new model's moves are a bit longer, so the calibration kept fewer notes) |
| Stars (target 4.5) | 4.51 (spacing x1.18) | 4.51 (spacing x1.34) |
| Spacing consistency (human ~0.14) | 0.15 | 0.07 |
| Move at 1/2 beat / 1 beat (median px) | 113 / 164 | 130 / 216 |
| Turns over 120° | 0.26 | 0.29 |
| Slider bend, median (human ~7°) | | 14° |
| Playfield / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 |

Also made: GEMN "Fatal" 4.8★ (343 objects, consistency 0.10, 28% of stream moves stacked) and xi "FREEDOM DiVE↓" 7.2★, no vocals (1359 objects, 7.32★; 73% single notes, 5% doubles, 10% in 3-4 note bursts, longest stream 23, 16% of stream moves stacked; v1.4.2: 29% / 31% / 25%, longest 11, 32% stacked).

New baseline song from v1.4.3: RADWIMPS "Zenzenzense (Movie Version)" 4.5★ (`outputs/baseline/v1.4.3/`, seed 0). Tempo detection finds 142.4 BPM, but the song is 190 (a 3:4 error, which v1.5's tempo work should fix): 452 objects with 40% on odd 1/4 ticks, 4.43★. With `--bpm 190`: 286 objects, 4% on odd 1/4 ticks, 4.48★. Both maps are kept.

From then on Zenzenzense is made at 5.5★ with `--bpm 190` (the user's play-test: 142.4 sounds off-beat, 190 right): 388 objects, 5% on odd 1/4 ticks, 5.45★. Both 190 BPM maps have no notes from about 0:43 to 1:03, where the song's beat drifts off the fixed grid (docs/ROADMAP.md, v1.5).

    python scripts/generate.py "RADWIMPS - Zenzenzense (Movie Version).mp3" --artist RADWIMPS --title "Zenzenzense (Movie Version)" --stars 5.5 --seed 0 --bpm 190 --diff-name "fwemu's 5.5* (v1.4.3, 190 BPM)"

## v1.4.4 (even streams, denser 4-5★ maps)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.4.4)"
    python scripts/generate.py "RADWIMPS - Zenzenzense (Movie Version).mp3" --artist RADWIMPS --title "Zenzenzense (Movie Version)" --stars 5.5 --seed 0 --bpm 190 --diff-name "fwemu's 5.5* (v1.4.4, 190 BPM)"

Maps: `outputs/baseline/v1.4.4/`.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.4.3 → v1.4.4) | 503 → 515 | 343 → 343 | 1359 → 1155 | 388 → 388 |
| Spacing scale | x1.34 → x1.10 | x0.83 | x0.80 → x0.90 | x0.91 → x0.97 |
| Stream spacing (0 = even) | (no streams) | 0.19 → 0.01 | 0.26 → 0.03 | 1.09 → 0.01 |
| 1-beat move (px) | 216 → 144 | 174 → 106 | 88 → 172 | 44 → 112 |
| Turns over 120° | 0.29 → 0.26 | 0.23 → 0.24 | 0.27 → 0.33 | 0.22 → 0.33 |

FREEDOM DiVE lost 15% of its notes again: even, unstacked streams cost more stars at x0.8 spacing, so the calibration cut notes (stacked stream moves 16% → 9%).

## v1.4.5 (narrower streams on fast songs, closest-try calibration)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.4.5.2)"
    python scripts/generate.py "RADWIMPS - Zenzenzense (Movie Version).mp3" --artist RADWIMPS --title "Zenzenzense (Movie Version)" --stars 5.5 --seed 0 --bpm 190 --diff-name "fwemu's 5.5* (v1.4.5.2, 190 BPM)"

Maps: `outputs/baseline/v1.4.5/` (the "v1.4.5.2" files). The play-test maps are named "v1.4.5.2": a first v1.4.5 set, imported before a fix (only circle-to-circle moves were narrowed), had uneven streams.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.4.4 → v1.4.5) | 515 → 515 | 343 → 403 | 1155 → 1359 | 388 → 388 |
| Stars | 4.46 → 4.35 | 4.88 → 4.90 | 7.29 → 7.31 | 5.41 → 5.49 |
| Spacing scale | x1.10 | x0.83 → x0.80 | x0.90 → x0.81 | x0.97 → x0.95 |
