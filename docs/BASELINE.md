# Baseline song: Utada Hikaru - One Last Kiss

Every version maps this song with the same settings, so the maps can be played and compared side by side. It is not in the training or test data.

- Audio: `data/baseline/One Last Kiss.mp3` (252 s, sha256 starts `510c6369daf493a0`; not committed: copyrighted)
- Settings: 4.5★ target, seed 0, timing detected (no manual fixes)
- Maps: `outputs/baseline/<version>/` (not committed; regenerate with the command below)

## v1 (rule-based)

    python scripts/generate_v1.py "data/baseline/One Last Kiss.mp3" --artist "Utada Hikaru" --title "One Last Kiss" --stars 4.5 --seed 0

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
