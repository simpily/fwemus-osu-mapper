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

## v1.5-alpha (rhythm holes: the cut avoids holes, near-misses fill them)

    python scripts/generate.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0 --diff-name "fwemu's Insane (v1.5-alpha)"
    python scripts/generate.py "GEMN - Fatal.mp3" --artist GEMN --title Fatal --stars 4.8 --seed 0 --diff-name "fwemu's Insane (v1.5-alpha)"
    python scripts/generate.py "XI - Freedom Dive ↓.mp3" --artist xi --title "FREEDOM DiVE↓" --stars 7.2 --seed 0 --model no_vocals --diff-name "fwemu's 7.2* (v1.5-alpha, no vocals)"
    python scripts/generate.py "RADWIMPS - Zenzenzense (Movie Version).mp3" --artist RADWIMPS --title "Zenzenzense (Movie Version)" --stars 5.5 --seed 0 --bpm 190 --diff-name "fwemu's 5.5* (v1.5-alpha, 190 BPM)"

Maps: `outputs/baseline/v1.5-alpha/`. A development step of v1.5 (part 6 of the plan), before the retrain.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Pauses per minute (v1.4.5 → v1.5-alpha) | 0.5 → 0.0 | 4.8 → 2.1 | 12.5 → 0.5 | 1.1 → 0.4 |
| Ranked maps of its kind, median / top 10% | 0.5 / 1.9 | 0.7 / 3.3 | 0.5 / 4.3 | 0.8 / 2.8 |
| Objects | 515 → 518 | 403 → 408 | 1359 → 1157 | 388 → 394 |
| Stars | 4.35 → 4.40 | 4.90 → 4.89 | 7.31 → 7.18 | 5.49 → 5.55 |

Play-test: "feels better".

## v1.5-beta (learned tempo and beat phase)

The same commands as v1.5-alpha with "(v1.5-beta)" names and no `--bpm 190` for Zenzenzense: the timing now comes from `models/tempo/main.joblib`.

Maps: `outputs/baseline/v1.5-beta/`. A development step of v1.5 (parts 1-2), before the retrain.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Timing (v1.5-alpha → v1.5-beta) | 224 BPM, same | 156 BPM, same | 222.2 BPM, offset 60 → 196 ms (half a beat later) | `--bpm 190` → 189.92 found by itself |
| Objects | 518 → 602 | 408 → 411 | 1157 → 1133 | 394 → 465 |
| Stars | 4.58 | 4.90 | 7.10 | 5.39 |
| Pauses per minute | 0.0 → 0.2 | 2.1 → 2.1 | 0.5 → 0.2 | 0.4 → 0.4 |

Play-test: "feels better" on all four; FREEDOM DiVE only marginally.

Extra: Fatal at 7.2★ (`--stars 7.2 --diff-name "fwemu's 7.2* (v1.5-beta)"`): 474 objects (4.8★: 411), 18% on 1/4, 7.18★, spacing x1.31, pauses per minute 2.8. At 156 BPM the stars come mostly from wider jumps (1/2-beat spacing 259 px), not more notes.

## v1.5 (rhythm model retrained with 200 fast sets, up to 8★)

The v1.5-beta commands with "(v1.5)" names (the maps imported for the play-test were still named "(v1.5c)", before the rename); FREEDOM DiVE without `--model no_vocals` (no v1.5 no-vocals model). The rhythm model is now `models/rhythm/main` = `v1.5_plain`.

Maps: `outputs/baseline/v1.5/`.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.5-beta → v1.5) | 602 → 508 | 411 → 377 | 1133 → 1468 | 465 → 429 |
| Stars | 4.38 | 4.88 | 7.19 | 5.50 |
| On 1/4 ticks | 0% | 11% | 10% | 7% |
| Pauses per minute (metric) | 0.2 → 1.3 | 2.1 → 4.9 | 0.2 → 0.2 | 0.4 → 1.4 |

Play-test: "utterly amazed of the difference between v1.5 and all other preceding versions"; feels really good on all baseline maps; Fatal "doesn't feel like it has any holes really" despite the higher pause count.

## v1.5.1 (calmer easy maps, slider head nudges)

The v1.5 commands with "(v1.5.1)" names. All four maps are 4.5★ or more, so only the slider nudges change them (the turn penalty works below 4★).

Maps: `outputs/baseline/v1.5.1/`.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.5 → v1.5.1) | 508 → 579 | 377 → 377 | 1468 → 1229 | 429 → 429 |
| Stars | 4.40 | 4.82 | 7.29 | 5.57 |
| Slider vs move (v1.5 → v1.5.1) | 93° → 86° | 69° → 90° | 101° → 116° | 105° → 105° |

Play-test: "feels better".

## v1.5.2 (star-dependent new-combo cutoff)

The v1.5 commands with "(v1.5.2)" names. Only new combos change, but new combos feed placement, so the layout and the star calibration can move too (Zenzenzense: fewer notes at a wider spacing).

Maps: `outputs/baseline/v1.5.2/`.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.5.1 → v1.5.2) | 579 → 579 | 377 → 377 | 1229 → 1229 | 429 → 362 |
| Stars | 4.45 | 4.77 | 7.15 | 5.49 |
| New-combo share (v1.5.1 → v1.5.2) | 0.313 → 0.342 | 0.210 → 0.244 | 0.286 → 0.324 | 0.256 → 0.351 |

Health check (94 test difficulties): median F1 0.69, stars within 0.15 on 100%, no playability errors. New-combo share by band, generated vs human (v1.5.1 → v1.5.2): 3-4★ 0.211 → 0.218 (0.204), 4-5★ 0.220 → 0.244 (0.234), 5-6★ 0.214 → 0.262 (0.224, 16 maps). Val (341 maps) matched within 0.01 per band; the small test set says the 5★+ end may now be a little high.

Play-test: "feels better".

## v1.6-alpha (phrase planning)

The v1.5 commands with "(v1.6-alpha)" names. One Last Kiss and Fatal (under 5.5★) keep the phrase with the fewest redraws out of 8; FREEDOM DiVE and Zenzenzense the likeliest out of 4.

Maps: `outputs/baseline/v1.6-alpha/` (copied to Downloads, not imported).

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.5.2 → v1.6-alpha) | 579 → 666 | 377 → 377 | 1229 → 1742 | 362 → 429 |
| Stars | 4.42 | 4.85 | 7.25 | 5.53 |
| Slider vs move (v1.5.2 → v1.6-alpha) | 91° → 61° | 101° → 96° | 111° → 81° | 117° → 105° |
| Stream turns over 45° | – | 70% → 20% | 32% → 32% | 57% → 29% |

FREEDOM DiVE keeps far more notes: tighter placement lets the star calibration keep density instead of cutting it (v1.6 idea 5's problem, partly).

## v1.6-beta (Transformer placement, planning under 4★)

The v1.5 commands with "(v1.6-beta)" names; placement model `v1.6_tf`. Only maps under 4★ use phrase planning, so none of the four play-test maps do.

Maps: `outputs/baseline/v1.6-beta/` (imported). Play-test: "they feel better".

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.6-alpha → v1.6-beta) | 666 → 508 | 377 → 377 | 1742 → 1468 | 429 → 429 |
| Stars | | | 7.13 | 5.43 |
| Slider vs move (v1.6-alpha → v1.6-beta) | 61° → 108° | 96° → 77° | 81° → 73° | 105° → 76° |
| Stream turns over 45° | – | 20% → 37% | 32% → 34% | 29% → 50% |

## v1.6 (audio placement, density floor under 6★, high-star settings)

The v1.5 commands with "(v1.6)" names; placement model `v1.6_tf_audio`, 1/4-note threshold 0.5 from 6★, settings table to 7.75★, density floor (`FLOOR_FRAC` 0.5) under 6★.

Maps: `outputs/baseline/v1.6/`.

| | One Last Kiss 4.5★ | Fatal 4.8★ | FREEDOM DiVE 7.2★ | Zenzenzense 5.5★ |
|---|---|---|---|---|
| Objects (v1.6-beta → v1.6) | 508 → 599 | 377 → 378 | 1468 → 1365 | 429 → 466 |
| Stars | 4.57 | 4.83 | 7.21 | 5.49 |
| AR / OD | 8.7 / 7.8 | 9 / 8 | 9.6 / 9.2 | 9.1 / 8.5 |
| On 1/4 | 0% | 11% | 12% | 6% |
| Slider vs move (v1.6-beta → v1.6) | 108° → 90° | 77° → 92° | 73° → 86° | 76° → 99° |
| Stream turns over 45° | – | 37% → 40% | 34% → 35% | 50% → 50% |
| Dead share (v1.6-beta → v1.6; ranked val ~0.06) | 0.17 → 0.14 | 0.00 → 0.00 | 0.15 → 0.15 | 0.33 → 0.27 |
| Peak ratio (ranked val ~1.33) | 1.57 → 1.51 | 1.44 → 1.49 | 1.42 → 1.64 | 2.99 → 2.39 |

FREEDOM DiVE now gets AR 9.6 (was 9) and 12% of its notes on 1/4; it gets its stars from more speed, with spacing x0.80. Zenzenzense's empty stretches shrink but stay well above ranked.

Maps imported. Play-test: "they feel better"; FREEDOM DiVE "should be even faster, but it's good".

## v1.6.1 (FREEDOM DiVE only)

The v1.6 FREEDOM DiVE command with a "(v1.6.1)" name. Maps: `outputs/baseline/v1.6.1/` (imported).

| FREEDOM DiVE 7.2★ | v1.6 | v1.6.1 |
|---|---|---|
| Objects | 1365 | 983 |
| Stars | 7.21 | 7.14 |
| Spacing | x0.80 | x0.93 |
| 1/4-beat sliders | 52% | 10% |
| 1/2-beat jump | 127 px | 199 px |
| Aim / speed | 3.67 / 3.34 | 3.67 / 3.26 |

Play-test: "it feels better".

