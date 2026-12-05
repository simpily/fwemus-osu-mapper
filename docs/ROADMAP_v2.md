# v2 roadmap: learned rhythm and placement

v2 replaces the two weakest parts of v1, the hand-written **rhythm** rules and the **placement** random walk, with small models trained on ranked maps. Timing detection, settings, star calibration and .osz writing stay as they are in v1.

## Where v1 stands (step 6)

| | v1 | Target for v2 |
|---|---|---|
| Rhythm F1 vs the human map (±20 ms) | 0.59 | **> 0.65** (a note on every 1/2 beat), aiming for **0.70+** (two human mappers agree at 0.75) |
| Star rating within 0.15 of target | 100% | stay at 100% |
| Playability errors (off field, overlaps in time, off grid) | 0 | stay at 0 |
| Spacing for notes 1/2 beat apart | 90 px (human 111 px) | within 10% of human, per star band |
| BPM right / on the beat | 100% / 76% | optional: 90%+ on the beat (step 13) |

Onset strength predicts where humans put notes with AUC 0.85 (0.5 = chance), so the signal is there; the rules just don't use it well. A model that sees a few bars of context should.

## Ground rules

- **Fixed test set.** The 43 songs evaluated in step 6 are frozen as the test set. No model trains or tunes on them. Every v2 number is reported on them next to the v1 numbers, with `scripts/eval_v1.py`-style evaluation, so results stay comparable.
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
- **Widen what counts as training data**: all osu!standard difficulties from 2 to 7 stars, not just 3-5.5, since the models are conditioned on the star rating. **Multi-BPM maps count too** (decided after batch 1): beat positions are measured per timing section, and the 105 multi-BPM training maps in batch 1 snap with 0.000% off-grid objects. That gives 3.5 training difficulties per set (2.6 if single-BPM only), against 1.9 under the step 6 rules. The *generator* stays single-BPM in v2.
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

### Step 10: Plug the rhythm model into the generator

- `generate.py` takes the rhythm (and slider decisions) from the model instead of `pick_rhythm` / `assign_sliders`, behind a `--rhythm model|rules` switch so v1 stays available.
- Star calibration adjusts the decoding threshold (density) and spacing, as in v1.
- Re-run the full evaluation with detected timing; generate the three sample maps again for playtesting.

**Done when:** the full evaluation beats v1 on rhythm F1 with detected timing, with zero playability errors, and you've played the samples.

### Step 11: Placement model

Predict where each object goes, given the rhythm and the previous objects.

- **Training data:** for each object, the movement from the previous object's end: distance and turn angle, plus context (time gap in beats, previous 4 movements, slider or circle, new combo, star rating, spacing so far).
- **Model:** a small autoregressive network (a GRU or small transformer over the object sequence) that outputs a distribution over distance and turn angle (binned, so sampling is easy).
- **Sampling with hard constraints:** the v1 rules stay as a filter (inside the playfield, no accidental stacks, slider path fits), resampling when a sample breaks them.
- **Measures:** distance-per-gap distribution vs human (per star band), turn-angle distribution, how consistent spacing is for equal rhythms (a v2 design goal), playability checks, star error.

**Done when:** spacing and angle distributions are close to human per star band (half-beat spacing within 10%), zero playability errors, and the samples feel better than v1 to play.

### Step 12: Slider shapes and combos (small)

- Slider shapes stay rule-based in v2 (straight and gentle arcs), but the slider's direction and bend come from the placement model's turn.
- New combo from the rhythm model's new-combo output instead of "every bar".

**Done when:** new-combo share and combo length per star band are close to human.

### Step 13 (optional): Learned beat vs off-beat choice

v1 puts the grid half a beat out on about 1 song in 9. Every ranked map is a labelled example of where the beat is, so a small classifier (beat-synchronous features at the two candidate phases, trained on the step 7 data) can make that call.

**Done when:** on the test songs, on-beat rate goes from 76% (38/43 songs) to 90%+.

## Out of scope for v2

- Generating maps for variable-BPM songs (v3 or later; multi-BPM maps are still used as training data)
- Learned slider control points (v3)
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
| 13 Beat phase (optional) | experiments | 1 session |
