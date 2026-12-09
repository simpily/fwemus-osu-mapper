# Roadmap after v1: learned rhythm and placement

Versions built from this plan are numbered v1.x: v1.1 = step 7 (dataset), v1.2 = steps 8-10 (rhythm model in the generator), v1.2.1 and v1.2.2 = play-test fixes, v1.3 = sliders, v1.3.1 = circles in streams, v1.4 = step 11 (placement model), v1.4.1 = star-aware placement, v1.4.2 = even spacing for repeated rhythms, v1.4.3 = whole streams, turns drawn after the distance, slider bends from the model, v1.4.4 = even streams, denser 4-5★ maps, v1.4.5 = narrower streams on fast songs, calibration keeps its closest try (v1.4.x for further placement follow-ups), v1.5 = tempo and fast-song rhythm (v1.5-alpha pauses, v1.5-beta learned tempo, v1.5 retrained rhythm model), v1.5.1 = the parked v1.4.x placement fixes, v1.6 = placement that plans, listens and remembers (planned, after v1.5). (This plan was first called "v2".)

v1.x replaces the two weakest parts of v1, the hand-written **rhythm** rules and the **placement** random walk, with small models trained on ranked maps. Timing detection, settings, star calibration and .osz writing stay as they are in v1.

## Where v1 stands (step 6)

| | v1 | Target for v1.x |
|---|---|---|
| Rhythm F1 vs the human map (±20 ms) | 0.59 | **> 0.65** (a note on every 1/2 beat), aiming for **0.70+** (two human mappers agree at 0.75) |
| Star rating within 0.15 of target | 100% | stay at 100% |
| Playability errors (off field, overlaps in time, off grid) | 0 | stay at 0 |
| Spacing for notes 1/2 beat apart | 90 px (human 111 px) | within 10% of human, per star band |
| BPM right / on the beat | 100% / 76% | optional: 90%+ on the beat (step 13) |

Onset strength predicts where humans put notes with AUC 0.85 (0.5 = chance), so the signal is there; the rules just don't use it well. A model that sees a few bars of context should.

## Ground rules

- **Fixed test set.** The 43 songs evaluated in step 6 are frozen as the test set. No model trains or tunes on them. Every v1.x number is reported on them next to the v1 numbers, with `scripts/eval_v1.py`-style evaluation, so results stay comparable.
- **Split by song, not by difficulty.** Difficulties of the same song are near-duplicates in rhythm; mixing them across train and validation would inflate the scores.
- **Oracle timing for rhythm work.** Rhythm models are judged with the human map's own timing first, so timing errors don't hide rhythm progress. Detected timing is measured separately.
- **Small models, local training.** Everything trains on the M4 (MPS) in minutes to a few hours. If a model needs more, that's a sign the input or labels are wrong first.
- **Each step ends with a measured result** against the targets above, written into the README like steps 4–6.
- **Baseline song.** Every version also maps Utada Hikaru - One Last Kiss with the same settings for a play-test ([BASELINE.md](BASELINE.md)). v1's map follows the loudest sounds (drums, synths) instead of the vocals, which made its timing feel odd; that's the main reason for the vocal track in step 8.

## Steps

### Step 7: Bigger dataset

The 50 sets so far give 94 training-eligible difficulties; models need roughly 10x more.

- Download **500 more sets** in batches of 100 (about 1 hour and 1 GB each), skipping the 43 test songs. Stop at any batch to check disk use (about 20 GB free now).
- Strip videos and storyboard images after download (10 of the first 50 sets had a video). Keep only the audio and the .osu files.
- **Widen what counts as training data**: all osu!standard difficulties from 2 to 7 stars, not just 3-5.5, since the models are conditioned on the star rating. **Multi-BPM maps count too** (decided after batch 1): beat positions are measured per timing section, and the 105 multi-BPM training maps in batch 1 snap with 0.000% off-grid objects. That gives 3.5 training difficulties per set (2.6 if single-BPM only), against 1.9 under the step 6 rules. The *generator* stays single-BPM in v1.x.
- Spread the sets over ranked years (2015-2026) so the data isn't only this year's style; add a `--year` option to the downloader.
- Re-run `roundtrip_check.py` and `snap_stats.py` on the new data.

**Progress:** step 7 done (2026-12-05, 5 batches): 549 sets on disk (2.6 GB), 1,868 training difficulties from 506 songs (3.7 per set; 389 multi-BPM), 936k objects, all round-tripping, every year 2015-2026 represented (143-188 difficulties each), stars balanced 2-6★ (~420 per 1★ band, 174 at 6-7★). 1 of 500 sets failed on all mirrors. Year-spread bug fixed after batch 1 (it skipped 2026). Next: step 8.

**Done when:** about 1,800+ difficulties from 500+ songs, all round-tripping cleanly, and the step 4 snap table looks similar on the new data.

### Step 8: Training data pipeline

One cached file per song, so training never touches audio decoding.

- **Audio features per song:** log-mel spectrogram (80 bands, about 10 ms frames) plus the onset envelope, saved once per song (`data/processed/features/<set_id>.npz`).
- **Separated vocal track.** Split each song once with Demucs (`htdemucs`, runs on MPS) into vocals and the rest, and compute the mel and onset features for the vocal track too, as extra input channels. Mappers often follow the singing rather than the loudest sound; from the full mix alone the model can barely hear smooth vocals. Cache the separated vocals (`data/processed/stems/<set_id>_vocals.ogg`, a few GB for ~550 songs) so separation runs only once, about 1-2 hours for the whole dataset. Separate the test songs and the baseline song the same way. This is also the first step towards lyric-based mapping (parked).
- **Beat-synchronous view:** sample the features at each 1/12-beat tick of the human map's timing, per timing section. 1/12 holds 1/1, 1/2, 1/3, 1/4 and 1/6, which covers 99.7% of note starts in the training data (a 1/4 grid only 97.2%: batch 1 has far more triplets than the test songs, 1.6% of starts and 5% of slider ends in 111 of 379 maps) (a short window of frames around each tick). This makes every song look the same regardless of BPM, so the model learns "what happens on a half beat", not milliseconds.
- **Labels per tick** from each difficulty: nothing / circle / slider start / slider end / spinner; slider length in ticks; new combo.
- **Conditioning per difficulty:** star rating, BPM, CS/AR/OD.
- A PyTorch `Dataset` that serves windows of 32 beats (384 ticks) with labels, plus the song-level train/validation split (90/10 of the non-test songs).

**Done when:** a notebook can plot, for any difficulty, the spectrogram with the human notes on top, and the dataset loads a batch in milliseconds.

**Progress:** step 8 done (2026-12-05).
- Labels for 2,077 difficulties: 1,733 train / 135 val / 209 test (461 / 45 / 43 songs), 10.6M ticks, 1.05M objects, 0.28% not within 3 ms of a 1/12 tick (1/8, 1/16, unsnapped). About 1 tick in 10 holds an object. 45,483 training windows of 32 beats.
- Vocals separated for all 550 songs (Demucs `htdemucs` on MPS, ~16 s per song, 2.5 h in all, 554 MB). One mp3 with a damaged frame needed an ffmpeg fallback (`songs.load_audio`). Median song has audible vocals in 72% of frames; 44 songs are (nearly) instrumental.
- Features: 163 channels × ~10 ms, 3.2 GB for 550 songs (60-387 s each), no NaNs. Labels 207 MB.
- A batch of 32 windows loads in ~21 ms. Expanding each tick's 17-frame window on the GPU takes ~70 ms per batch; step 9's model should run its first convolution over the frames and then pick out the ticks, instead of expanding every tick's window.
- Notebook `03_training_data.ipynb`: notes over mix and vocal spectrograms (e.g. a mapper switching to the vocals when they come in), label counts, a sample batch, One Last Kiss mix vs vocals.

### Step 9: Rhythm model

Predict, for every 1/12 tick, whether a mapper puts an object there, given the music and the target stars.

- **Model:** a small 1D convolution over each tick's feature window, then a transformer encoder (4 layers, about 1-3 M parameters) across the 384 ticks so it sees several bars at once. Star rating and BPM enter as an added embedding.
- **Outputs per tick:** object start probability, and (head 2) circle vs slider start, and slider length class (1/4, 1/2, 3/4, 1, 1.5, 2 beats).
- **Training:** cross-entropy with class weighting (most ticks are empty), early stopping on validation F1.
- **Decoding:** pick ticks above a threshold chosen to hit the target density, then apply the v1 constraints (no overlapping sliders, gaps fill rules optional).
- **Ablations to run**, each on the test set: no context (single tick), no star conditioning, onset envelope only vs full mel, full mix only vs mix + vocal track. These say what the model actually uses. Also report rhythm F1 on vocal-led test songs separately, where the vocal track should help most.

**Done when:** test-set rhythm F1 > 0.65 with oracle timing, and the star calibration still lands within 0.15. Report per-snap recall (1/1, 1/2, 1/4) and density error per star band.

**Progress (2026-12-05): done.** Two models trained (1.8 M parameters, about 1.5 h each on the Mac's GPU): `main` (mix + vocal track) and `no_vocals` (mix only). Both stopped improving after 2-4 epochs; best validation F1 0.746 and 0.744. Test results (`scripts/eval_rhythm.py`, 94 step 6 difficulties, human timing, rhythm F1 at ±20 ms, median):

| | F1 |
|---|---|
| v1 rules | 0.592 |
| note on every half beat | 0.656 |
| main, human density | **0.738** |
| main, v1's note count | 0.728 |
| main, its own density (p > 0.5) | 0.725 |
| no_vocals, human density | 0.741 |
| another human mapper | 0.749 |

- Beats v1 in every star band (by 0.13-0.16) and is within 0.01 of a second human mapper. At p > 0.5 it places 1.5x the human's notes (the start loss weights notes 4x, which moves the probabilities up); p > 0.8 (= sigmoid(log 4)) matches human density (0.96x val, 0.99x test) and scores F1 0.743 on its own. Step 10 uses 0.8.
- Per-snap recall: 1/1 0.89, 1/2 0.62, 1/4 0.23, 1/3 almost never. The model is careful with 1/4 and misses triplets.
- Slider vs circle on the matched notes: 70% right.
- **Vocal track: no measurable gain.** main vs no_vocals mean difference −0.002 (main better on 45 of 94). By the songs' vocal share: <50% vocals −0.018, 50-80% +0.003, >80% (vocal-led, 16 difficulties) +0.006. Ranked maps mostly follow the instruments, and the mix already contains the vocals, so the model learns the same thing either way. v1's "notes on the loudest sound" problem is fixed by learning from maps, not by the vocal track. Keep `main` (no cost to keep the vocals, and the lyric idea later needs them).
- Not run yet: the no-context, no-stars and onset-only ablations (the flags exist in `train_rhythm.py`), and the star calibration check, which belongs to step 10.

### Step 10: Plug the rhythm model into the generator

- `generate.py` takes the rhythm (and slider decisions) from the model instead of `pick_rhythm` / `assign_sliders`, behind a `--rhythm model|rules` switch so v1 stays available.
- Star calibration adjusts the decoding threshold (density) and spacing, as in v1.
- Re-run the full evaluation with detected timing; generate the three sample maps again for playtesting.

**Done when:** the full evaluation beats v1 on rhythm F1 with detected timing, with zero playability errors, and you've played the samples.

**Progress (2026-12-05): done, waiting on play-testing.** `scripts/generate.py` (v1.2 by default, `--rhythm rules` for v1) runs Demucs, the rhythm model and the v1 placement and star calibration. Notes are the model's most likely 1/4-grid ticks above p 0.8 (human density, step 9), scaled by the star search; sliders where the model says slider and its most likely end fits before the next note (otherwise a circle: forcing a shorter end made a third of the notes 1/4-beat sliders); new combos from the model, at most 16 per combo. Full evaluation (`scripts/eval_v1.py --rhythm model`, 94 difficulties, detected timing):

| | v1 | v1.2 | human |
|---|---|---|---|
| Rhythm F1 ±20 ms, detected timing | 0.59 | **0.71** | 0.75 (other mapper) |
| Rhythm F1, oracle timing | 0.59 | 0.72 | |
| Better than v1 | | 93 of 94 | |
| Stars within 0.15 of target | | 100% (worst 0.10) | |
| Objects per beat | 1.26 | 1.18 | 1.16 |
| Slider share | 0.46 | 0.29 | 0.49 |
| 1/4 share | 0.10 | 0.02 | 0.08 |
| Out of field / time overlaps / off grid | 0 / 0 / 0 | 0 / 0 / 0 | |

- Too few sliders and 1/4 notes: the slider rule turns sliders that don't fit into circles, and at human density the model keeps mostly 1/1 and 1/2 notes. Fixes for later: let the slider head pick among ends that fit, and give 1/4 ticks their own threshold.
- Letting the model choose the BPM octave did not work: its confidence picked the right one on only 2-28 of 43 test songs, against 36 for the detected BPM as it is. Double or half BPM stays a timing problem (`--bpm`).
- Baseline: One Last Kiss maps in `outputs/baseline/v1.2/` (docs/BASELINE.md).

**v1.2.1 (2026-12-05): play-test fixes.** The One Last Kiss play-test found the 224 BPM map's long sliders awkward (612 px/s, faster than almost any ranked map) and the 112 BPM map boring (sparse rhythm made hard with x1.9 spacing). Changes: slider multiplier from BPM and stars (ranked fit: px/s = 20.2 + 1.066·BPM + 57.5·stars), slides over 1 beat become repeat sliders (ranked 3.5-5.5★ maps: 1-3% of slides are longer), a lower threshold for 1/4 ticks (0.65; 1/4 count 0.61x → about 1.0x of human on validation songs, same F1), and the star search may widen spacing only to x1.35 before adding notes. Full evaluation: F1 0.71 (unchanged), better than v1 on 94 of 94, stars all within 0.15; 1/4 share 0.02 → 0.06 (human 0.08), half-beat spacing 117 → 105 px (human 111). Sliders are still too few (0.27 vs 0.49).

**v1.2.2 (2026-12-05):** slides the model wants 1.25-1.75 beats long are cut to one beat instead of becoming 0.75-beat repeat sliders (their bounce landed off the music's grid; 5% of ranked repeats). Fixed the odd start of One Last Kiss in play-testing. The full evaluation was not re-run for this change.

**v1.3 (2026-12-05): sliders.** The model asks for a slider on 49% of notes (ranked maps: 49%), but v1.2 kept only half of them: a slider whose most likely end came after the next note became a circle. Now it takes the most likely end that fits (a 1/4-beat slider made that way needs end probability >= 0.2). Letting the slider absorb the next note instead was worse (F1 0.72 -> 0.61: those notes are real). Each map's slider share is kept within the 10th-90th percentile of ranked 3.5-5.5★ maps (0.32-0.61); the model alone gave One Last Kiss 0.83 and Fatal 0.17. Slider shapes: long sliders (120 px+) mix straight, gentle arcs, strong arcs (0.9-1.6 rad) and S-curves (cubic Bezier); 60-120 px straight or arc. v1 output is unchanged. Full evaluation: F1 0.71 (unchanged), better than v1 on 94 of 94, stars all within 0.15, no playability errors; slider share median 0.45 (p10-p90 0.32-0.61; human 0.49, 0.33-0.64; v1.2.1 0.27, 0.12-0.45).

**v1.3.1 (2026-12-05): streams stay circles.** Play-test of xi "FREEDOM DiVE↓" at 7.2★ (no-vocals model): the 81-note stream felt weird with sliders in it. A note whose previous note is 1/4 beat or less before it and whose next note is 1/2 beat or less after it now stays a circle. Sliders strictly inside streams (two 1/4-spaced circles on each side): ranked 6-7★ maps 2.2% of objects, v1.3 7.2%, v1.3.1 0.9% (the rest are 1/2-beat sliders bridging two streams). The full evaluation was not re-run (the test set has few long streams). Play-test: feels better.

### Step 11: Placement model

Predict where each object goes, given the rhythm and the previous objects.

- **Training data:** for each object, the movement from the previous object's end: distance and turn angle, plus context (time gap in beats, previous 4 movements, slider or circle, new combo, star rating, spacing so far).
- **Model:** a small autoregressive network (a GRU or small transformer over the object sequence) that outputs a distribution over distance and turn angle (binned, so sampling is easy).
- **Sampling with hard constraints:** the v1 rules stay as a filter (inside the playfield, no accidental stacks, slider path fits), resampling when a sample breaks them.
- **Measures:** distance-per-gap distribution vs human (per star band), turn-angle distribution, how consistent spacing is for equal rhythms (a v1.x design goal), playability checks, star error.

**Done when:** spacing and angle distributions are close to human per star band (half-beat spacing within 10%), zero playability errors, and the samples feel better than v1 to play.

**Progress (v1.4, 2026-12-06):** `slider_path.py` rebuilds every slider's path (linear, perfect circle, Bezier) so moves are measured from the slider's end; `build_placement.py` turns the 2,077 v1.2 difficulties into 1.05 M objects (26 inputs each: gaps, kind, snap, new combo, stars/CS/BPM/SV, last move, position, heading). The model (`placement_model.py`, 0.96 M parameters) is a 2-layer GRU over the object sequence with three heads: distance (stack, 16 px bins to 640), turn from the previous move (10° bins) and the slider's head direction from the move (10° bins); 30 epochs, 10 min on the M4, best val loss 6.12. Generation (`placement_infer.py`) samples one object at a time at temperature 0.85 and keeps v1's rules as a filter (playfield, overlaps, slider fit), with v1's walk as the fallback (2-3% of notes). Fixes found on the val split: stack-or-not is drawn once at the model's own odds (retrying let stacks win, and temperature turned likely stacks into near-certain ones); a drawn distance gets 6 directions before it is redrawn (long jumps hit the walls, so redrawing favoured short ones); with the placement model the star calibration may shrink spacing only to x0.8, then it lowers density (Freedom Dive 7.2★ went to x0.52 and overlapped).

`scripts/eval_placement.py` places the 135 val difficulties with their human rhythm (no star calibration) and compares medians:

| | human | v1.3 walk | v1.4 model |
|---|---|---|---|
| move, 1/2 beat (px) | 131 | 128 | 128 |
| move, 1 beat (px) | 139 | 157 | 151 |
| turns over 120° | 0.20 | 0.16 | 0.22 |
| turn mean (°) | 69 | 71 | 75 |
| spacing consistency (0 = equal rhythms get equal spacing) | 0.14 | 0.00 | 0.23 |
| slider direction vs move (°) | 66 | 6 | 78 |
| out of playfield | 3 | 0 | 0 |

By star band the 1/2-beat move is within 10% of human up to 4★ and above 6★, about 20% short at 4-6★ (star calibration widens it in real maps). Human maps stack a 1/4 circle double 55% of the time; the model learned it (Fatal). Play-test (One Last Kiss, Fatal, Freedom Dive 7.2★ and 4.8★): feels better. Still to improve in v1.4.x: spacing a bit less regular than human, slider directions turn a bit too much, 4-6★ jumps short, stream shapes, test-split run of the done-when check.

**v1.4.1 (2026-12-06): star-aware placement.** Play-test question: does a higher-star map play differently from a lower-star one? With the human map as context the v1.4 model's odds already matched humans per band (`scripts/placement_bands.py`: 4-5★ 1/2-beat move 171 vs 176 px, sharp turns 0.33 vs 0.32). But generating from its own placements it drifted to an average style: sharp turns (from the heading) 0.14-0.28 in every band, human 0.04 below 4★ to 0.45 at 4-6★. Two fixes tried, scored on generated val maps as the mean over 5 star bands of the gap to human:

| | 1/2-beat move (log ratio) | sharp turns | spacing consistency |
|---|---|---|---|
| v1.3 walk | 0.214 | 0.135 | 0.135 |
| v1.4 | 0.158 | 0.071 | 0.106 |
| option 1: v1.4 fine-tuned per band (<4, 4-5, 5-6, 6+) | 0.127 | 0.065 | 0.091 |
| **option 2: FiLM** (kept) | **0.099** | **0.056** | 0.106 |

Option 1 only changed the <4★ model: for the other bands no fine-tuned epoch beat v1.4 on that band's val maps (12-35 maps each). Option 2 (`--no-film` for v1.4's model) feeds stars, CS, BPM and SV into the GRU's start state and scales/shifts its input and output (FiLM); val loss 6.113 (v1.4 6.122), 13 min. Still off: 3-4★ turns too sharp (0.18 vs 0.06), 4-6★ jumps ~10-15% short, spacing less regular than human. The cause is drift on its own placements, so the next step is training on the model's own context (v1.4.x).

**Health check (2026-12-06, v1.4.1, before v1.4.2).** First full evaluation with the placement model (`scripts/eval_v1.py --rhythm model`, 94 test difficulties, detected timing): rhythm F1 0.70 (v1.3 0.71, v1 0.59; better than v1 on 94 of 94), objects per beat 1.12 (human 1.16, v1.3 1.23: the placement model's maps are harder per note, so the star calibration keeps fewer), stars within 0.15 on 100% (median error 0.06), no playfield, time-overlap or off-grid errors.

**v1.4.2 (2026-12-06): even spacing for repeated rhythms.** Human mappers keep equal rhythms at equal spacing; v1.4.1 drew each distance afresh (spacing consistency 0.25-0.28, human 0.14-0.15; Fatal 0.43). When a move has the same gap (1/2 beat or more) as the one before, the model's distance odds are multiplied by 1 + 2·k, k a bump around the previous distance (width 0.12 in log distance), and a draw in the previous distance's 16 px bin copies it exactly (`placement_infer.SAME_PULL`). The model can still break the pattern when it strongly prefers another distance. Pull strength chosen on val (0 / 2 / 5 / 15 → consistency 0.25 / 0.12 / 0.09 / 0.06). Checked once on the frozen test difficulties (human rhythm, no star calibration):

| | human | v1.3 walk | v1.4.1 | v1.4.2 |
|---|---|---|---|---|
| spacing consistency | 0.15 | 0.00 | 0.28 | 0.13 |
| turns over 120° | 0.20 | 0.16 | 0.22 | 0.20 |
| turn mean (°) | 70 | 71 | 76 | 73 |
| slider direction vs move (°) | 69 | 5 | 87 | 77 |
| 1/2-beat move by band <3 / 3-4 / 4-5 / 5-6 / 6+ (px) | 50 / 92 / 142 / 168 / 182 | 90 / 90 / 135 / 145 / 145 | 58 / 95 / 132 / 154 / 167 | 59 / 91 / 125 / 150 / 172 |

Step 11's "half-beat spacing within 10% of human per band" is met in 2 of 5 bands (under 3★ 17% wide, 4-6★ 11-12% short). Fatal over 5 seeds: consistency 0.30 → 0.09, close overlaps 59 → 55; its stacked 1/4 doubles vary 13-78% from seed to seed with or without the pull (human ~55%). The play-test maps keep more notes where even spacing is easier to aim (One Last Kiss 515 → 592, FREEDOM DiVE 7.2★ 1155 → 1359, longest run 8 → 11).

**v1.4.3 (2026-12-06): whole streams, turn after distance, slider bends.** Play-test of v1.4.2: FREEDOM DiVE 7.2★'s streams felt "too short and choppy". Three changes:

1. *Streams.* When the star calibration cuts notes it used to drop the least likely notes one by one, punching holes in streams: FREEDOM DiVE 7.2★ had 31% of its objects in doubles and 25% in 3-4 note bursts (ranked 7★ maps at 200-245 BPM: 2% and 9%), and stacked 32% of its stream moves (ranked 18%). `generate.thin_rhythm` now cuts whole patterns, like a mapper making an easier difficulty: a run of 3+ 1/4 notes is halved into 1/2-beat notes, a double loses its weaker note, a single goes; runs of 3+ may hold at most 25% of the notes (`MAX_RUN_SHARE`; ranked median 19%), past which the weakest run is halved first. Inside runs the stack chance is held near ranked maps by star rating (`placement_infer.STREAM_STACK_MAX`: under 4★ free, 4.75★ 45%, 6★ 25%, 7.25★ 18%; at least half that). `scripts/stream_runs.py` measures run lengths for any `.osu` or for ranked maps (`--human`).
2. *Turn after distance.* The turn head now sees the drawn distance bin (`PlacementConfig.turn_on_dist`): a short move can double back, a long one keeps going. Val turn loss 2.81 → 2.76.
3. *Slider bends.* A new head predicts each slider's bend (end direction minus head direction). Generation draws it at temperature 1 (0.85 favoured straight lines): under 0.1 rad a straight line or, if 120 px+, an S-curve; otherwise an arc that turns by that much (capped at 2.5 rad). v1.3's random shape mix is still used for models without the head.

| FREEDOM DiVE 7.2★, share of objects by run length | single | double | 3-4 | 5-8 | 9-16 | 17+ | stacked in runs |
|---|---|---|---|---|---|---|---|
| ranked 7★, 200-245 BPM | 67% | 2% | 9% | 6% | 4% | 0% | 18% |
| v1.4.2 | 29% | 31% | 25% | 13% | 2% | 0% | 32% |
| v1.4.3 | 73% | 5% | 10% | 6% | 4% | 3% | 16% |

Test difficulties (human rhythm, temperature 0.85, no star calibration):

| | human | v1.4.2 | v1.4.3 |
|---|---|---|---|
| spacing consistency | 0.15 | 0.13 | 0.14 |
| turns over 120° | 0.20 | 0.21 | 0.20 |
| turn mean (°) | 70 | 74 | 73 |
| slider direction vs move (°) | 69 | 82 | 78 |
| slider bend, median (°) | 7.6 | 0.8 | 8.6 |
| turn after a slider, mean (°) | 56 | 71 | 69 |
| 1/2-beat move by band <3 / 3-4 / 4-5 / 5-6 / 6+ (px) | 50 / 92 / 142 / 168 / 182 | 59 / 91 / 131 / 146 / 175 | 65 / 94 / 135 / 150 / 171 |

Health check (`scripts/eval_v1.py --rhythm model`, 94 test difficulties, detected timing): rhythm F1 0.69 (v1.4.1 0.70; better than v1 on 89 of 94, was 94: the cut now removes whole patterns rather than the least likely notes), objects per beat 1.10 (human 1.16), stars within 0.15 on 100% (median error 0.06), no playfield, time-overlap or off-grid errors.

Still open: with human context the model's slider directions and turns match humans exactly (median 65° both), but in generation 45% of moves are redrawn (walls, overlaps), and the survivors lean sideways. The overlap rule (no note within 1.6 radii of one from the last 2 s) is far stricter than ranked maps (about 6× fewer close overlaps); loosening it to 1 radius / 1 s brings slider directions and spacing closer but makes turns sharper (val mean 75° vs human 65°), so it is unchanged (`placement_infer.OVERLAP_MS`, `OVERLAP_R`). Fatal 4.8★ varies a lot by seed (consistency 0.10-0.37 over seeds 0-3); seeds 0-2 lose 60 of 403 notes because at the x0.8 spacing floor the map is a little over 4.8★.

**v1.4.4 (2026-12-06): even streams, denser 4-5★ maps.** Four ideas; two kept, two tried and dropped.

1. *Even spacing in streams (kept).* v1.4.2's same-distance pull now also works inside streams (a move 1/4 beat after a 1/4-beat move), ten times as strong (`placement_infer.STREAM_PULL`), for the patterns ranked maps keep even. Median change between consecutive quarter-beat moves (40 val maps): circle-circle-circle 2% in both; circle-circle-slider 2% ranked, 15% in v1.4.3; slider-circle-slider 3% vs 27%. Ranked maps keep slider-end to circle moves uneven (26-27%, kicksliders), so those get no pull. Play-test maps, stream spacing (0 = even): Fatal 0.19 → 0.01, FREEDOM DiVE 0.26 → 0.03, Zenzenzense 1.09 → 0.01.
2. *Stream shapes (partly).* Ranked circle streams mostly flow (70% of turns under 45°) with some real zig-zags (10% over 150°). The overlap rule stopped a note landing on the note half a beat back, so zig-zags became in-between turns: inside streams the notes of the last half beat no longer count as overlaps (`STREAM_OVERLAP_BEATS`), turns over 150° 3% → 8%. Still open: 35% of our stream turns are 45-120° against 11% (test: stream turns over 45° 0.47, ranked 0.25). With human context the model's stream turns match ranked maps bin for bin, so this is drift. A pull towards the previous turn (3-10) and a lower turn temperature in streams (0.6, 0.4) did not help: the first trades zig-zags for straight lines.
3. *Denser 4-5★ maps (kept).* The calibration may stretch spacing only x1.1 at 4-5★ (was x1.35; `generate.MAX_SCALE_BY_STARS`), so it adds notes first. Health check, 4-5★: objects per beat 1.15 → 1.17 (ranked 1.24), 1-beat moves 138 → 130 px (ranked 121). One Last Kiss: spacing x1.34 → x1.10, 1-beat moves 216 → 144 px, 503 → 515 objects.
4. *Training on the model's own placements (dropped).* `scripts/build_rollouts.py` replays the training maps with the model making half the moves and the human's next move as the target (`placement_rollout.py`, 0.86M objects). A model trained on human + rollout data (`models/placement/rollout1`) did not drift less on 40 val maps: slider direction 73° → 70° (ranked 62°), but stream turns unchanged and 1/2-beat moves 104 → 121 px (ranked 104), so `main` stays.

Test difficulties (human rhythm, temperature 0.85): v1.4.3 → v1.4.4, ranked in brackets: 1/4-beat move 59 → 53 px (39), 1/2-beat 130 → 133 (137), 1 beat 139 → 143 (120), turn mean 73 → 74° (70), spacing consistency 0.14 → 0.14 (0.15), slider direction 78 → 80° (69), stream spacing 0.07 (0.06). Health check (94 test difficulties): rhythm F1 0.69 (better than v1 on 91 of 94), objects per beat 1.10 (human 1.16), stars within 0.15 on 100% (median error 0.05), no playfield, time-overlap or off-grid errors.

Also found: `eval_placement` rebuilds each map's rhythm on one timing section, so on maps with several sections (14k of 72k val objects) the "snap" input differs from the training data on 26% of notes (1.4% on single-section maps). Generation itself uses one timing section and is not affected.

**v1.4.5 (2026-12-06): narrower streams on fast songs, closest-try calibration.** Started from FREEDOM DiVE 7.2★ losing 15% of its notes in v1.4.4, but measured and tuned on the population (val), checked on test.

1. *Stream width.* In generation the model draws stream moves (1/4 beat apart, unstacked) wider than ranked maps: test difficulties from 4★, 1.44-1.62x ranked in every star band (ranked 37-45 px); val, 1.36-1.52x in every BPM band from 140 to 210. With human context it matches them (40 px vs 40 px), so it is drift. Under 140 BPM 1/4 notes are spaced rhythms, not streams (ranked 84-105 px), and ours are a little narrower already. Every 1/4-beat move is now scaled by 0.7 from 160 BPM, eased in from 140 (`placement_infer.STREAM_SCALE`); the model keeps seeing its own unscaled distances, so the scale does not compound. Test, stream width vs ranked: 4-5★ 1.52 → 1.21x, 5-6★ 1.62 → 1.17x, 6★+ 1.44 → 1.03x. (Scaling only circle-to-circle moves first made circle → slider moves 1.4x longer than the stream before them; all 1/4 moves are scaled.)
2. *Calibration keeps its closest try.* Stars are noisy in the spacing: each spacing changes which draws are rejected, so the whole layout (Fatal's 403 notes gave 5.0-6.3★ over x0.8-1.1). The spacing search judged only its last try; it now keeps the closest (`generate.generate`). Fatal had thrown away a 343-note map at 4.67★ and cut to 291 notes.

Health check by band (v1.4.4 → v1.4.5, ranked in brackets): objects per beat 4-5★ 1.17 → 1.23 (1.24), 5-6★ 1.34 → 1.28 (1.28); 1/4-beat moves 4-5★ 25 → 21 px (21), 5-6★ 42 → 29 (35). Rhythm F1 0.70 (better than v1 on 91 of 94), stars within 0.15 on 100% (median error 0.06), no playfield, time-overlap or off-grid errors.

Play-test maps keep all their notes: FREEDOM DiVE 7.2★ 1155 → 1359, Fatal 4.8★ 343 → 403. Their circle streams stay even (0.02-0.04), but the map-level stream spacing is 0.08-0.22 (v1.4.4 0.01-0.03): the restored notes are mostly 1/4-beat slider patterns, which on these two maps are uneven (slider-circle-circle 0.74-0.89, ranked 0.27). Over 40 val maps those patterns match ranked maps already (0.27 vs 0.27, 0.07 vs 0.09, 0.13 vs 0.17), and stronger pulls make them more even than ranked, so they are left as they are.

### Step 12: Slider shapes and combos (small)

- Slider shapes stay rule-based in v1.x (straight and gentle arcs), but the slider's direction and bend come from the placement model's turn. *(v1.4: direction from the model; shape and bend still drawn by the v1.3 rules.)*
- New combo from the rhythm model's new-combo output instead of "every bar". *(done in v1.2)*

**Done when:** new-combo share and combo length per star band are close to human.

*Measured in v1.5.1 (generated val maps, 185): new combos come too often on easy maps and too rarely on hard ones: <3★ a new combo every 3.8 objects (ranked 4.8), 3-4★ 4.2 (4.3), 4-5★ 4.8 (4.2), 5-6★ 4.8 (3.9), 6★+ 4.4 (3.8). The model's new-combo cutoff is a fixed 0.5 at every star level. **Later (parked 2026-12-08):** a star-dependent cutoff, tuned on val per band like the turn penalty; cosmetic (new combos don't change stars or play).*

*Done in v1.5.2: the cutoff now depends on stars, fit per band on the same 185 val maps by replaying the combo rule on the model's saved new-combo chances: 0.65 at 2.5★, 0.5 at 3.5★, 0.4 at 4.5-5.5★, 0.45 at 6.5★ (flat outside). New-combo share, generated vs ranked: <3★ 0.206 vs 0.208 (was 0.265), 3-4★ 0.232 vs 0.235, 4-5★ 0.234 vs 0.236 (was 0.207), 5-6★ 0.252 vs 0.255 (was 0.210), 6-7★ 0.262 vs 0.256 (was 0.223). 7★+ had only 3 maps; rechecked on the new fast val songs.*

### Step 13 (optional): Learned beat vs off-beat choice

v1 puts the grid half a beat out on about 1 song in 9. Every ranked map is a labelled example of where the beat is, so a small classifier (beat-synchronous features at the two candidate phases, trained on the step 7 data) can make that call.

**Done when:** on the test songs, on-beat rate goes from 76% (38/43 songs) to 90%+.

## v1.5 (planned): tempo and fast-song rhythm

A long version, spread over several sessions. Planned 2026-12-06 after FREEDOM DiVE 7.2★ lost its streams (v1.4) and a stream-keeping note cut was play-tested and rejected ("feels worse": 834 notes, streams up to 15; patch kept in `outputs/rejected/v1.4.2.patch`, not committed).

What the checks found (`scripts/fit_quarter_threshold.py`, human-map timing, 859 val and fast train difficulties):
- With the right timing the rhythm model matches human maps at high BPM: 6-7★ at 180+ BPM puts 15.4% of notes on the in-between 1/4 ticks (human 14.7%), and 0.93-1.06x the human note count in every star band.
- The extra 1/4 notes in generated fast maps come from tempo detection, which folds every BPM into 120-240: about 15% of ranked songs are under 120 and 2% over 240. At 240 and 252 BPM (read as 120 and 126) the half-beat notes become "1/4" notes (27-34% against 1-2%) and real streams can't be placed; under 120 (One Last Kiss 112 → 224) the model's beat is half a real beat and slider speed is computed from the doubled BPM. On the timing test songs: right BPM 84% (36/43), right up to the octave 100%; beat phase right on 94% of 200-240 BPM songs, half a beat out on 6%.
- FREEDOM DiVE (222 BPM, read correctly) is not a timing problem: the model maps it at 568 notes/min with 37% on in-between 1/4 ticks at 7★ (ranked 7★ maps at 200-245 BPM: median 335/min). Its stream-heavy ranked maps are around 8★; 7.2★ with real jumps can't hold all its streams. 7★+ is also outside the rhythm model's training range (2-7★).

Parts:
1. **Tempo octave** (half / as is / double): a small classifier trained on the ~550 ranked songs' human BPM (onset density per beat, kick-drum periodicity at each candidate tempo). Goal: right BPM on 95% of held-out songs (now 84%). Letting the rhythm model's confidence choose was already rejected (step 10). Also consider 3:4 and 4:3 candidates: RADWIMPS "Zenzenzense" (190 BPM) is detected as 142.4 (grid sharpness 1.89), which puts 40% of its notes on odd 1/4 ticks; with `--bpm 190` it is 4%. Its beat also drifts: the best 190 BPM offset holds within about 20 ms for most of the song but slides about a quarter beat between 40 and 60 s, so on one fixed grid the rhythm model is never confident there (max 0.55 against a 0.8 threshold) and the map has a gap of 16-20 s from about 0:43 to 1:03. Fix with several timing points: follow the beat phase section by section (with step 13's beat phase).
2. **Beat phase** (step 13, merged here): on-beat vs half a beat out, same kind of classifier.

   **Progress on parts 1-2 (v1.5-beta, 2026-12-07): learned tempo and beat phase done; drift tracking tried and dropped.** `scripts/build_tempo.py` labels 567 ranked songs with the human BPM and offset (from the difficulty with the most objects) and caches their onset envelopes; `osu_mapper/tempo.py` scores candidates (the detected BPM × 2^k, × 3/2 and × 4/3, 55-340 BPM) on grid sharpness, kick-drum sharpness, onsets per beat and autocorrelation at the beat, half, double and bar. Tempo: gradient boosting, songs under 120 or over 240 BPM weighted 3x. Phase: logistic regression on the best offset vs half a beat later. Saved to `models/tempo/main.joblib` (`scripts/train_tempo.py`); `generate.py` uses it by default (`--timing v1` for the old rule).
   - Tempo, 5-fold CV over train + val (524 songs): 92.0% right vs 85.1% for the v1 rule. Test (43 songs, checked once): **91% (39/43) vs 84%**; beat within 10 ms 67% vs 60%; phase right 35/39 vs 31/36. Short of the 95% goal: the remaining misses are octave conventions where mappers disagree with each other.
   - Phase, CV: 96.9% vs 94.8% always on the beat.
   - Play-test songs: Zenzenzense now found as 189.92 BPM without `--bpm`; One Last Kiss stays 224 (the classifier prefers 224 at 0.38 over 112 at 0.25); FREEDOM DiVE's phase flips half a beat (p 0.80), which can't be checked against data (the ranked FD in the dataset is a remix): listen for it in the play-test.
   - *Drift (dropped):* following the beat phase section by section from onset phase found sections on 32% of songs and made timing worse on 92 vs better on 15; stricter settings were still worse. Removed; Zenzenzense's mid-song slide stays open.
   - Health check (94 test difficulties, `--timing learned`, `eval_v1.5-beta`): rhythm F1 0.69 (v1.5-alpha 0.69), better than v1 on 90 of 94, stars within 0.15 on 100%, no playability errors. The 10 songs whose BPM changed (22 difficulties) go from F1 0.65 to 0.67 (112 BPM song 0.61 → 0.69, 240 BPM 0.64 → 0.69, 106 BPM 0.76 → 0.82; one 168 BPM song now read as 84, F1 unchanged). Median 1/2-beat spacing 102 → 92 px (human 111): unchanged on half the maps, ~1 in 10 noticeably tighter, since a small timing shift re-lays out the whole map.
   - Play-test (v1.5-beta maps: One Last Kiss 602 notes, Fatal 411, FREEDOM DiVE 1133 with its beat half a beat later, Zenzenzense 465 at 189.92 BPM without `--bpm`): **feels better on all four**, FREEDOM DiVE only marginally.
3. **More fast maps (option D):** download ranked maps at 200+ BPM (now 95 training difficulties at 200-240 BPM, 30 over 240, none over 7★), run vocal separation (~15 s a song), rebuild the dataset.

   **Progress on part 3 (2026-12-07): done.** 200 ranked sets at 200+ BPM via `scripts/download_maps.py` (2 retried with `--retry-failed`), then `snap_stats.py` (old rows and the test set unchanged), `separate_vocals.py` and `build_dataset.py --follow` (~50 min, no failures; old data backed up in `data/processed/backup_v1.5-beta/`). Trainable difficulties: 1868 → 2853; 200-240 BPM 160 → 991, over 240 BPM 37 → 179, 7-8★ 0 → 119 (`TRAIN_STARS` now 2-8★). Index: 2627 train / 226 val / 209 test.
4. **Weight fast maps in training (option B):** sample 200+ BPM maps more often and widen the training range to 8★.

   **Done differently (2026-12-07):** the range is now 2-8★, but no extra weighting: with the new sets fast songs went from ~10% to ~40% of the training difficulties, and more weight would risk slower songs.
5. **Stronger conditioning (option C):** BPM and stars set the rhythm model's start state and scale its layers (FiLM), as the placement model does since v1.4.1.

   **Progress on part 5 (2026-12-07): code ready, not trained.** `RhythmConfig.film` / `train_rhythm.py --film`: the 7 condition values scale and shift the features before the transformer and after each layer; the last FiLM layer starts at zero, so training starts from the unconditioned model and old checkpoints load unchanged. Train it with parts 3-4 in the retrain (part 7).

   **Result (2026-12-07): dropped.** Trained on the same data with the same seed, with and without FiLM (`models/rhythm/v1.5_film`, `v1.5_plain`); both best val F1 0.752 (v1.4 model on the same val: 0.746). At the model's own density (p > 0.5), which the generator uses, without FiLM is better: 0.745 vs 0.736 (+0.009 ± 0.002, better on 174 of 226 val difficulties; FiLM vs v1.4 +0.001, noise), and it is closer to human density in every band. The gain comes from the fast data, not FiLM; `--film` stays in the code.
6. **Rhythm holes (from the v1.4.5 play-test):** short pauses (0.9-2.5 beats) in otherwise steady rhythm feel choppy. Measured as pauses per minute against ranked maps of the same population (median / top 10%):
   - *Awkward pauses* (Fatal-like, mid-high BPM, medium stars): 4.8 per minute vs 0.7 / 3.3. All 7 in Fatal come from the rhythm model, whose best score inside the gap is 0.91 of the threshold. Fix: fill holes in steady patterns with the near-threshold note.
   - *Rest pockets* (FREEDOM DiVE-like, high BPM, high stars): 12.0 per minute vs 0.5 / 4.3. 49 of FD's 51 are notes the model picked that `thin_rhythm` then cut. Fix: the cut must not make a gap longer than about twice its neighbours.
   - One Last Kiss (0.5 vs 0.5) and Zenzenzense (1.1 vs 0.8) are fine and must stay so. Tune on val, check on test.

   **Progress (v1.5-alpha, 2026-12-07): done; play-test "feels better".** `metrics.pause_stats` measures pauses; `scripts/eval_pauses.py` generates a split's difficulties with the human map's timing and full star calibration and compares them with the ranked maps, by BPM band. Two changes in `generate.py`:
   1. *The cut avoids holes.* `thin_rhythm` adds `HOLE_COST` to any choice that would leave a 1-2.5 beat start gap among steady, shorter gaps, so it simplifies elsewhere first; it may also turn a chain of 4+ notes 1/2 beat apart into 1-beat notes, as mappers do for easier difficulties (`CUT_CHAINS`).
   2. *Fill near-misses.* After sliders are made, `fill_holes` puts a circle into each remaining hole (measured from the object's end) at the best tick that keeps the local spacing, if the model scores it at least `FILL_MIN` = 0.85 of its threshold. Notes the calibration cut on purpose are never put back.

   Val (114 difficulties from 3★, plus 30 train difficulties at 200+ BPM and 6★+ since val has only 5), pauses per minute, median (ranked 0.60): v1.4.5 2.06, cut fix only 1.23, with the fill at 0.5 / 0.7 / 0.8 / 0.85: 0.22 / 0.38 / 0.59 / 0.70. 0.85 is closest to ranked in every BPM band (slow / mid-high / fast / very fast: 0.79 / 0.69 / 0.70 / 0.69, ranked 0.69 / 0.51 / 0.58 / 0.74). Test (163 difficulties from 3★), checked once: median 2.15 → 0.70 (ranked 0.30); maps above the ranked top 10%: 41% → 9%. The typical map keeps its notes (median change 0 to +1% in every band), but about 1 in 10 maps from 5★ loses ~15%: without the rests the map is harder per note, so the calibration simplifies more. Health check (94 test difficulties): rhythm F1 0.69 (v1.4.5 0.70; mean change −0.003, 16 better / 14 worse; oracle timing unchanged), better than v1 on 89 of 94, stars within 0.15 on 100%, objects per beat 1.11 (human 1.16), no playability errors.

   Play-test maps (pauses per minute, v1.4.5 → v1.5-alpha): One Last Kiss 0.5 → 0.0, Fatal 4.8 → 2.1 (408 notes), FREEDOM DiVE 7.2★ 12.5 → 0.5 but 1359 → 1157 notes, Zenzenzense 1.1 → 0.4.
7. Retrain the rhythm model (~1.5 h), re-run `scripts/eval_v1.py --rhythm model` (F1, stars, 1/4 share and streams per BPM band), remake the baseline maps and play-test (One Last Kiss will move to 112 BPM; its v1.2 112 BPM version felt "too boring", since then slider speed and spacing limits have changed).

   **Progress (v1.5, 2026-12-07): done; play-test "utterly amazed", "feels really good" on all baseline maps.** `v1.5_plain` (11 epochs, early stop, 3.7 h) is now `models/rhythm/main` (the v1.4 model is kept as `v1.4_main`). `scripts/compare_rhythm_val.py` compares models on val by BPM and star band.
   - Val, by band (F1 at the model's own density, v1.4 → v1.5): <160 BPM 0.717 → 0.719, 160-200 0.741 → 0.750, 200-240 0.737 → 0.750; 4-5.5★ 0.760 → 0.771, 5.5-7★ 0.784 → 0.798, 7★+ 0.725 → 0.771 (5 difficulties). Val has no songs over 240 BPM.
   - Generated val maps (`eval_pauses.py --split val`, 142 difficulties from 3★, human timing, v1.4 model → v1.5): pauses per minute median 0.70 → 0.57 (ranked 0.54), above the ranked top 10% 8% → 6%; notes vs human 0.99 → 0.95; 1/4 share 0.062 → 0.043 (ranked 0.072; at 6★+ 0.116 → 0.088, ranked 0.115). More cautious: a few percent fewer notes and fewer 1/4 notes.
   - Health check (94 test difficulties, `eval_v1.5`): rhythm F1 0.70 (v1.5-beta 0.69; per difficulty 37 better / 37 worse), better than v1 on 87 of 94, stars within 0.15 on 100%, objects per beat 1.01 (v1.5-beta 1.09, human 1.16), 1/2-beat spacing 102 px (v1.5-beta 92, human 111), no playability errors.
   - Play-test maps (notes v1.5-beta → v1.5): One Last Kiss 602 → 508, Fatal 411 → 377, FREEDOM DiVE 1133 → 1468 (now with the vocals model; no no-vocals v1.5 model was trained), Zenzenzense 465 → 429. `pause_stats` counts more pauses (Fatal 2.1 → 4.9 per minute, One Last Kiss 0.2 → 1.3, Zenzenzense 0.4 → 1.4), but in play Fatal "doesn't feel like it has any holes really": these gaps follow the music.

**Done when:** tempo right on 95% of held-out songs; 1/4 share and stream length per BPM and star band close to human with detected timing; F1 no worse than v1.4.1; pauses per minute within the ranked top 10% for every population; the play-test feels better.

**Status after v1.5 (2026-12-07):** tempo 91% on the test songs (goal 95%: missed; the rest are octave conventions where mappers disagree); 1/4 share close to human at 3-5.5★ (0.06 vs 0.08) but low at 6★+ on val (0.088 vs 0.115); F1 0.70, no worse; pauses on val within the ranked top 10% for 94% of maps (mid-high band 78%); play-test: much better on every baseline map. Open: songs over 240 BPM have no val or test data; FREEDOM DiVE's half-beat phase flip.

*Correction (2026-12-08): Zenzenzense's thin stretch at 0:43-1:03 is not beat drift any more. With v1.5's timing (189.92 BPM) its drum hits there sit as close to the grid as in the rest of the song (median 15 ms off, elsewhere 19-20 ms). The section is quieter and has no bright percussion (high bands −51 to −53 dB vs −41 to −45 after 1:03, loudness −9.3 vs −6.3 dB), and the rhythm model's confidence peaks at 0.60-0.93 there (1.00 elsewhere), below the 5.5★ threshold: it maps the calmer section lightly, as mappers do. The user hears it as a rest and finds it right.*

## v1.5.1: the parked v1.4.x placement fixes

1. **`eval_placement` only scores maps with one timing grid.** It rebuilt every map's rhythm on its main timing section; on maps with BPM changes or shifted sections that put 30% of notes on the wrong snap (one-grid maps: 0.9%). Val: 183 of 226 maps kept (`--all` for the old behaviour). Corrected val baseline (human rhythm, no calibration): <3★ 1/2-beat move 69 px (human 54), sharp turns 14% (2%); 3-4★ 109 px (92), 24% (8%); slider vs move 96° (68°).
2. **Calmer easy maps.** On generated maps (full star calibration, `eval_pauses.py --min-stars 0`, which now also records placement stats) the distance was already right under 3★ (48 px vs 54), only the turns were not: sharp turns 9% (ranked 2%) under 3★, 16% (8%) at 3-4★. A logit penalty on turns over 120° (`placement_infer.CALM_SHARP`), full up to 3★ and none from 4★: penalty 1 / 2 / 4 gave 4 / 2 / 1% under 3★ and 11 / 7 / 3% at 3-4★; **2** kept. From 4★ generated maps already turn less than ranked (24% vs 30%), so it ends there. Stars, notes and pauses unchanged.
3. **Slider direction.** A slider that doesn't fit tries nearby head angles (±0.3, ±0.6, ±0.9 rad, `HEAD_NUDGES`) before the move is redrawn. Per val map: slider vs move −5.1 ± 2.1° (small nudges ±0.2/0.4: −3.0 ± 1.8°); 5-6★ 103 → 96°, 6★+ 114 → 103° (ranked 87 / 84); 1/2-beat moves −0.8 ± 3.7 px (noise), stars and pauses unchanged.
4. **New combos:** already learned since v1.2; the per-band check found a fixed-cutoff bias, parked (step 12).

Health check (94 test difficulties, `eval_v1.5.1`): rhythm identical on 75 of 94 maps (the rest differ only through the star calibration; F1 mean change −0.0007), median F1 0.69, stars within 0.15 on 100%, no playability errors; 1/2-beat spacing per map −0.5 px on average. Play-test maps (all 4.5★+, so only the slider nudges apply): slider vs move One Last Kiss 93 → 86°, Fatal 69 → 90°, FREEDOM DiVE 101 → 116°, Zenzenzense 105° (single maps go both ways; the val population moved 5° towards ranked). **Play-test: "feels better".**

## v1.5.2: combo tuning and val songs over 240 BPM

1. **Held-out fast songs.** 40 ranked sets with a main BPM of 244-300 (median 268), 226 trainable difficulties across every star band (29 at 7-8★), listed in `data/val_extra_sets.tsv`: `build_dataset.split_of` always puts them in val, so no model trains on them. Val grows from 185 to 341 single-BPM maps (156 over 240 BPM).
2. **New combos** (step 12): the cutoff on the model's new-combo chance now depends on stars (`generate.NC_STARS` / `NC_CUTOFF`: 0.65 at 2.5★, 0.5 at 3.5★, 0.4 at 4.5-5.5★, 0.45 at 6.5★). Fit on the old 185 val maps; on generated maps (`pauses_val_v1.5.2.csv`) new-combo share vs ranked: <3★ 0.211/0.208, 3-4★ 0.232/0.235, 4-5★ 0.234/0.236, 5-6★ 0.252/0.255, 6-7★ 0.243/0.256. On the unseen fast songs: 0.267/0.258 overall, every band within 0.04.
3. **Rhythm on unseen fast songs** (`compare_rhythm_val.py`, val by main BPM, F1): 240+ BPM 0.751 for v1.5 vs 0.736 for v1.4, so the fast-song retrain carries over to songs it never saw; the gap is widest there (+0.015; <160 BPM 0.723 vs 0.724).
4. **What the fast val songs show (for v1.6, not fixed here)**, generated vs ranked, maps over 240 BPM: stars within 0.06 (median), but fewer notes (0.87 vs 0.96 objects per beat; 7★+ 1.10 vs 1.28) made up with bigger jumps (1/2-beat move 121 vs 99 px; 7★+ 186 vs 147), more sharp turns (26% vs 19%), more pauses (0.78 vs 0.25 a minute) and more sliders (60% vs 55%). Ranked fast maps get their difficulty from density and keep spacing tighter; ours trade density for spacing. That is star-aware placement (v1.6), plus a density floor for fast songs.

Health check (94 test difficulties, `eval_v1.5.2`): median F1 0.69, stars within 0.15 on 100%, no playability errors; new-combo share median 0.24 (human 0.22; v1.5.1 0.21): 4-5★ 0.244 vs 0.234, 5-6★ 0.262 vs 0.224 (16 maps), so the 5★+ end may be a touch high. **Play-test: "feels better".**

## v1.6 (done): placement that plans, listens and remembers

Planned 2026-12-06 after v1.4.4, from what v1.4.x measured. Suggested order: 1, then 3 as the core, then 2 on the new model; 4 and 5 where they fit.

1. **Plan a phrase, not a note.** Now each note is drawn alone and v1's rules reject bad ones: 45% of moves are redrawn, and the survivors lean sideways (slider direction vs move 78-80°, ranked 69°, though with human context the model matches humans exactly). Draw several whole candidates for a bar or two and keep the one the model rates likeliest that passes the rules (beam search or sampling with rescoring). Also aimed at the stream-turn drift (35% of stream turns 45-120°, ranked 11%). Medium effort, no retraining. Goal: slider direction and stream turns within 10% of ranked on the test difficulties.
2. **Placement hears the music.** Placement sees only rhythm. Add audio inputs per object (loudness, onset strength, vocals on/off, section changes) so jumps follow intensity: big on strong beats, calm in quiet parts. Groundwork for the parked climax-detection idea (not that idea itself). Large: new inputs, retraining.
3. **A model that looks back over the whole map.** The GRU squeezes the past into one state, so it can't notice "same music as the first chorus" and repeat or mirror that pattern. A Transformer over the objects so far (attention to every earlier note and its audio). Also the most likely fix for drift, which training on the model's own placements did not fix (v1.4.4). Large: new architecture, retraining. The core of v1.6.
4. **Learned slider shapes.** Sliders are straight / arc / S-curve with a learned bend (v1.4.3). Learn the control points, or pick from a library of human slider shapes by context (length, bend, music), for hooks, zig-zag sliders and shapes that fit the song. Medium. (Was "v3" in the out-of-scope list.)
5. **Aim at the star target during placement.** Now spacing is squeezed or notes cut afterwards to hit the stars: FREEDOM DiVE 7.2★ loses 15% of its notes, Fatal varies with the seed. Give the model the target aim/speed difficulty and let it choose moves that land there, so the calibration cuts less. Medium to large.

### v1.6-alpha: phrase planning (idea 1)

`placement_infer.place_with_model` places notes 2 bars (`PLAN_TICKS` 32) at a time. Each phrase is rolled out K times from the same state with the unchanged note-by-note sampler and rules, and one rollout is kept: **"tries"** keeps the one the rules redrew least (sampling from the model given that the whole phrase fits), **"lp"** the one the model rates likeliest. K = 1 is v1.5.2 bit for bit.

Sweep on val (341 maps, generated with full calibration; medians, ranked in the last column):

| | v1.5.2 | tries ×4 | tries ×8 | lp ×4 | lp ×8 | tries ×8, 1 bar | ranked |
|---|---|---|---|---|---|---|---|
| Slider vs move | 93° | 86° | 80° | 67° | 61° | 71° | 68° |
| Stream turns over 45° | 33% | 29% | 30% | 23% | 22% | 27% | 17% |
| Sharp turns (all moves) | 24% | 20% | 17% | 11% | 5% | 12% | 20% |
| 1/2-beat move | 119 px | 109 | 106 | 101 | 95 | 98 | 110 |
| Spacing consistency | 0.14 | 0.14 | 0.14 | 0.10 | 0.06 | 0.14 | 0.18 |
| Val run time | 13 min | 38 | 81 | 25 | 65 | 69 | |

"lp" picks the model's most common moves, so it also calms maps down: at 4-5.5★ sharp turns 12% (ranked 24%) and 1/2-beat moves 100 px (124). "tries" keeps the model's spread but fixes less. By band, the closest: tries ×8 below 5.5★, lp ×4 from 5.5★ (where it hits ranked on sharp turns 28% vs 30%, moves 162 vs 165 px, stream turns 22% vs 23%). Kept as `PLAN_BY_STARS`. Together on val: slider vs move 93 → 76° (ranked 68), stream turns over 45° 33 → 25% (17), sharp turns 24 → 15% (20), 1/2-beat move 119 → 107 px (110), objects per beat 0.95 → 1.01 (1.04; tighter maps let the star calibration keep more notes), stars unchanged (0.06). Goal (within 10% of ranked) met for slider direction at 5.5★+, not for stream turns overall: the drift is left for the Transformer (v1.6-beta). Under 4★ every setting turns less than ranked (sharp turns 1% vs 3%): the v1.5.1 calm penalty was tuned without planning and may now be too strong.

Health check (94 test difficulties, `eval_v1.6-alpha`; v1.5.2 → v1.6-alpha, human last): median F1 0.70, stars within 0.15 on 100%, no playability errors; slider vs move 84 → 68° (69), stream turns over 45° 33 → 33% (25), sharp turns 20 → 12% (20), 1/2-beat move 108 → 98 px (117), objects per beat 1.01 → 1.11 (1.16), close overlaps 2272 → 4363 (human 7049). On test, slider direction is fixed, streams are not, and maps come out calmer and tighter than ranked. Generation is slower (health check 29 min, was 12). Play-test: "the maps feel quite better". Friends' feedback on v1.5.2 ("some dead space and then suddenly a nightmare") is not addressed yet: density follows the rhythm model's confidence and the star target is global; a local difficulty target is parked for later in v1.6.

### v1.6-beta: Transformer placement (idea 3)

`PlacementTransformer` (`placement_model.py`): causal self-attention over the objects so far, rotary positions, a 512-object sliding window, FiLM from the map conditions, the same heads and call as the GRU. Its state is a fresh `{"pos", "kv"}` dict on every call, so phrase planning can branch from it. 3.68M parameters (hidden 256, 4 layers, 4 heads); `--arch transformer` in `train_placement.py`. Placement data rebuilt from 3,288 difficulties (1.76M objects). Val loss on the same 512-object windows: `main` (FiLM GRU) 7.425, the GRU retrained on the new data 7.296, the Transformer 7.122 (trained 32 min, still improving at epoch 20). One step costs 0.83 ms vs 0.13 ms for the GRU.

Val (341 maps; generated vs ranked, medians):

| | GRU | GRU + planning (alpha) | Transformer | Transformer + planning | Ranked |
|---|---|---|---|---|---|
| Slider vs move, all | 93° | 76° | 75° | 58° | 68° |
| Stream turns over 45°, all | 33% | 25% | 35% | 28% | 17% |
| <4★ slider vs move | 67° | 56° | 62° | 50° | 51° |
| <4★ stream turns over 45° | 33% | 11% | 23% | 5% | 0% |
| 4-5.5★ sharp turns | 27% | 19% | 25% | 13% | 24% |
| 4-5.5★ 1/2-beat move | 121 px | 109 px | 125 px | 101 px | 124 px |
| 5.5★+ sharp turns | 33% | 28% | 29% | 21% | 30% |
| 5.5★+ 1/2-beat move | 159 px | 162 px | 160 px | 135 px | 165 px |
| Spacing variety, all | 0.14 | 0.13 | 0.09 | 0.06 | 0.18 |

The Transformer alone fixes slider direction as well as planning did and keeps ranked's sharp turns and jump size in every band. It does not fix stream drift (35%, ranked 17%): the drift is not a memory problem but errors piling up on the model's own placements. With planning it is the closest to ranked under 4★, but above 4★ it calms maps far below ranked (sharp turns half, jumps 20% shorter): the Transformer is more confident, so picking the likeliest phrase flattens it. Chosen: the Transformer everywhere (`DEFAULT_PLACEMENT = "v1.6_tf"`), planning only under 4★ (`PLAN_BY_STARS = ((4.0, 8, "tries"), (99.0, 1, "lp"))`). Left for later: stream drift above 4★ (a stream-specific fix, not planning) and spacing variety (0.09 vs 0.18).

Health check (94 test difficulties, `eval_v1.6-beta`; v1.5.2 → v1.6-alpha → v1.6-beta, human last): median F1 0.70, stars within 0.15 on 100% (median 0.05), no playability errors; slider vs move 84 → 68 → 70° (69), stream turns over 45° 33 → 33 → 30% (25), sharp turns 20 → 12 → 15% (20), 1/2-beat move 95 → 90 → 97 px (111), objects per beat 1.01 → 1.11 → 1.01 (1.16), close overlaps 2272 → 4363 → 3171 (7049). Health check 18 min (alpha 29). The density the alpha gained came from planning tightening maps above 4★; without it, density is back at v1.5.2's level. Play-test: "they feel better".


### v1.6: high-star settings, 1/4 notes, audio and dead space (ideas 2, 5)

1. **Settings table to 8★.** It stopped at 5.25★, so every 6-8★ map got AR 9. Ranked single-BPM maps (median): AR 9.2 at 5.5-6★, 9.4 at 6-6.5, 9.5 at 6.5-7, 9.6 at 7-7.5, 9.8 at 7.5-8, 10 at 8+; OD 8.6 → 9.5. Rows added up to 7.75★ (AR, OD, slider multiplier, spacing and slider share from ranked). Shape on val 5.5★+ unchanged (stars within 0.06). AR doesn't change the star rating; it makes hard maps read like ranked ones (the user's idea: objects appear and disappear faster, with faster, longer jumps; their reference is crn's Extra of Ghost Rule).
2. **The star tuning was not the problem.** On val 6★+ (81 maps) the calibration kept full density and spacing x1.0 on almost every map. Notes were missing because the rhythm model placed half of ranked's 1/4 notes (3.2% vs 5.9%), so the maps got their stars from aim (3.60 vs 3.55) and fell short on speed (7★+: 3.08 vs 3.39).
3. **1/4-note threshold by stars** (`quarter_threshold`: 0.65 up to 5.5★, 0.5 from 6★). Sweep on val 6★+ (generated / ranked):

| 1/4 threshold | 1/4 share | Aim | Speed | 7★+ speed | 1/2-beat move |
|---|---|---|---|---|---|
| 0.65 (before) | 3.2% / 5.9% | 3.60 / 3.55 | 2.76 / 2.91 | 3.08 / 3.39 | 165 / 163 px |
| 0.5 (chosen) | 5.3% | 3.54 | 2.87 | 3.26 | 157 px |
| 0.4 | 7.8% | 3.48 | 2.97 | 3.40 | 155 px |
| 0.7 density + 0.5 | 4.3% | 3.53 | 2.90 | 3.20 | 138 px |

0.5 matches ranked's 1/4 share and aim/speed balance and keeps the jumps; lowering the main threshold too fills maps to ranked density but shrinks jumps by 15%, the opposite of the user's high-star idea.
4. **Placement hears the music (idea 2).** Seven audio inputs per object after the 26 placement features (`placement.audio_inputs`): loudness here, on the beat and over the section, onset strength, vocals (all against the song's own mean), and local density (objects per beat over ±4 beats, and against the song). Models before v1.6 read only the first 26 columns. In ranked maps, 1/2-beat jumps are 127 px in the quietest fifth of sections and 142 px in the loudest. Transformer retrained with them (`v1.6_tf_audio`): val loss 7.119 → 7.106, almost all of it in jump distance. On val (341 maps, medians, ranked last) the maps change little: 6★+ 1/2-beat move 157 → 160 px (163), 1-beat move 108 → 116 px (149), stream turns over 45° 42 → 34% (18); under 4★ 1/2-beat move 55 → 59 px (63). Made the default (`DEFAULT_PLACEMENT = "v1.6_tf_audio"`).
5. **Density floor for dead space** (friends' play-test of v1.5.2: "some dead space and then suddenly a nightmare"). New measure, `metrics.swing_stats`: rosu-pp aim + speed strain per 400 ms, averaged over 3.2 s; dead share is the time under 40% of the median, peak ratio the 90th percentile over the median. Ranked val: dead 0.06, peak 1.33. Of the play-test maps, Zenzenzense had dead 0.33-0.36 and peak 2.7-3.0. `generate.density_floor`: a 4-beat window with fewer than `FLOOR_FRAC` of the map's median note count gets the rhythm model's best 1/2-beat ticks (score at least half the threshold, no neighbours), except in sections clearly quieter than the song, which are the breaks ranked maps keep. Val, every second map, paired against no floor:

| | dead share <4★ / 4-6★ / 6★+ | maps over 0.2 dead, fixed | 1-beat move, 6★+ | objects |
|---|---|---|---|---|
| no floor | 0.080 / 0.065 / 0.077 | | | |
| floor 0.5 | 0.053 / 0.038 / 0.076 | 5 of 17 | -17 px (mean) | +2 to 4% |
| floor 0.35 | 0.060 / 0.048 / 0.075 | 5 of 17 | -20 px | +2 to 3% |
| ranked | 0.058 / 0.057 / 0.069 | | | |

Chosen: `FLOOR_FRAC` 0.5 below 6★ and off from 6★ (`FLOOR_MAX_STARS`): at 6★+ it barely changed the empty stretches but shortened jumps. Stars unchanged (within 0.15 on 99%).

Health check (94 test difficulties, `eval_v1.6`; v1.6-beta → v1.6, human last): median F1 0.70, stars within 0.15 on 100% (median 0.06), no playability errors; slider vs move 70 → 74° (69), stream turns over 45° 30 → 23% (25), sharp turns 15 → 15% (20), 1/2-beat move 97 → 95 px (111), objects per beat 1.01 → 1.07 (1.16), close overlaps 3171 → 2987 (7049). Health check 23 min. Play-test: "they feel better"; FREEDOM DiVE 7.2★ "should be even faster, but it's good" (left for later: more speed at 7★+).

### v1.6.1: FREEDOM DiVE faster, no 1/4-beat kick sliders

Play-test of v1.6: FREEDOM DiVE 7.2★ "should be even faster", and "weird fast and short sliders".

1. **Short sliders.** 52% of FREEDOM DiVE's sliders lasted 1/4 beat (67 ms at 222 BPM; ranked 6.9-7.5★ at 200-245 BPM: 21%). The model wanted few sliders there, so the slider share was raised to its 32% floor, and the only notes left to convert were 1/2 beat before the next one: 1/4-beat sliders. Filling to the floor now uses only sliders of 1/2 beat or more (`QUARTER_FILL_MIN`): 52 → 11%. On val, 1/4-beat sliders were already rare (generated 0-1% per band, ranked 5-10%) and nothing else changed. New stat `slider_quarter` in `map_stats`.
2. **Bigger, quicker jumps from 7★** (the user's choice of what "faster" means). FREEDOM DiVE's jumps were squeezed to x0.80 to hit 7.2★. From 7★ the spacing now stays at x0.9 or more and notes are cut instead (`MIN_SCALE_BY_STARS`), unless the map would then have under 60% of ranked's notes per beat for its stars and BPM (`MIN_SCALE_KEEP`); then x0.8 as before. Without that guard, two val 7★ maps with half of ranked's density lost 15% more notes. FREEDOM DiVE: 1159 → 983 objects, 1/2-beat jumps 146 → 199 px, aim / speed 3.77 / 3.35 → 3.67 / 3.26. Val 7★+ (29 maps): 2 changed, stars within 0.15 on all.

Play-test: "it feels better".

## Out of scope for v1.x

- Generating maps for variable-BPM songs (v3 or later; multi-BPM maps are still used as training data)
- A single end-to-end audio-to-map model (v3)
- Song structure / climax detection and lyric-based mapping (parked ideas, after the base versions)
- Hitsounding beyond the v1 rules

## Rough effort

| Step | Mostly | Time |
|---|---|---|
| 7 Dataset | waiting on downloads | 5-6 hours of downloading, spread over sessions |
| 8 Pipeline | code + one vocal-separation run | 1-2 sessions (separation runs in the background, 1-2 hours) |
| 9 Rhythm model | experiments | 2-4 sessions |
| 10 Integration | code + evaluation | 1 session |
| 11 Placement model | experiments | 2-4 sessions |
| 12 Shapes and combos | code | 1 session |
| 13 Beat phase (optional) | experiments | 1 session (now part of v1.5) |
| v1.5 Tempo + fast-song rhythm | downloads, experiments, retrain | several sessions |
