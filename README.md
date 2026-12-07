# Osu! Mapper

Generate osu!standard beatmaps from audio.

## Setup

    /opt/anaconda3/bin/python3.13 -m venv .venv   # Python 3.10-3.13; Homebrew's 3.15 is too new for torch
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .                               # makes `import osu_mapper` work everywhere

## Get maps

1. osu! website -> Settings -> OAuth -> New OAuth Application (callback URL: http://localhost)
2. `cp .env.example .env` and fill in the client ID and secret
3. `python scripts/download_maps.py --count 100 --years 2015-2026`
   (`--query "bpm>=200"` filters the search; `--retry-failed <log>` retries sets a run's log marks FAILED)

Maps go to `data/raw/<set_id>.osz`, with a list in `data/raw/manifest.csv`. `--years` spreads the sets over those years and their months; each set is stripped to its `.osu` files and audio (`--keep-all` keeps videos and images). Songs in the frozen test set, `data/test_sets.tsv` (the 43 songs used in step 6), are never downloaded again, including re-uploads of the same song.

`python scripts/snap_stats.py` rebuilds `data/processed/difficulties.csv`, which marks each difficulty's `split` (train/test), `selected` (the test difficulties evaluated in step 6) and `trainable` (train split, 2–7★, any BPM: v1.2 training data). `--on train` summarises the training maps.

## Check the parser

    python -m pytest tests
    python scripts/roundtrip_check.py data/raw --quiet
    python scripts/roundtrip_check.py data/raw --dump outputs/roundtrip

`MISMATCH` means a line osu! reads changed. `WARN` lists things osu! ignores that we drop (`//` comments, a missing header, non-UTF-8 bytes) and doesn't fail the run.

## Timing

Use `bm.timing()` (a `TimingIndex`) for lookups: `beat_position(t)` gives (timing section, beats since that section's point), `slider_velocity_at(t)`, `end_time(obj)` (includes slider duration). Measure snaps per timing section, not from one BPM + offset: many single-BPM maps re-place timing points mid-song a few ms off the first grid. `bm.is_single_bpm()` treats half/double time (182 vs 91) as the same BPM.

The `--dump` files are re-written by our parser. Copy one into the matching song folder in osu!'s Songs directory (it replaces the original difficulty, so back that up first) and play it to confirm it's unchanged.

## Snap distribution (step 4)

    python scripts/snap_stats.py      # writes data/processed/{difficulties,objects}.csv
    jupyter lab notebooks/01_snap_distribution.ipynb

## Generate a map

    python scripts/generate.py song.mp3 --artist "Artist" --title "Title" --stars 4.5
    python scripts/generate.py --from-osz data/raw/2615007.osz --stars 4
    python scripts/generate.py song.mp3 --rhythm rules     # v1 (also scripts/generate_v1.py)

Writes `outputs/generated/<name>.osz` (double-click to import) plus the `.osu`. `--title-unicode`, `--artist-unicode` and `--source` fill in the original-script names (e.g. `--title Fatal --title-unicode ファタール`). Try `--seed N` for a different layout. If the notes sit on the off-beat, rerun with `--offset-shift 0.5`; `--bpm` / `--offset` set timing by hand (also when the detected BPM is double or half the song's).

How it works (`src/osu_mapper/audio.py`, `generate.py`): BPM + offset from the onset envelope. **v1.2** (default, needs a trained model in `models/rhythm/main/`): the vocals are separated with Demucs (~20 s), the rhythm model scores every 1/12 beat, and the notes are its most likely 1/4-grid ticks; sliders and new combos come from the model too. **v1** (`--rhythm rules`): notes picked on a 1/4 grid by onset strength, sliders where the sound is sustained. **v1.4** (default, needs `models/placement/main/`): the placement model picks each note's distance, turn and slider direction from the notes before it (`--placement rules` for v1.3's random walk, scaled to the time gap). Then spacing/density are searched until rosu-pp gives the target stars. Targets per star rating come from the ranked dataset.

    python scripts/eval_timing.py     # BPM/offset vs the ranked maps (writes data/processed/timing_eval.csv)

## Baseline metrics (step 6)

    python scripts/eval_v1.py         # ~10 min; data/processed/eval_v1.csv + outputs/eval_v1_summary.txt
    jupyter lab notebooks/02_eval_v1.ipynb

For each selected human difficulty, generates a v1 map at the same star rating (with detected and with the human map's timing) and compares: rhythm F1 at ±20/50 ms, star error, map shape and playability. Reference points: random beat/half-beat notes (F1 0.52), a note on every beat (0.61), on every half beat (0.65), another human mapper of the same song (0.75). v1 scores 0.59; a learned rhythm model should beat 0.65 and close in on 0.75.

    python scripts/eval_v1.py --rhythm model     # the same for v1.2 (step 10): F1 0.71 with detected timing, v1 0.59
    python scripts/eval_v1.py --rhythm model --timing learned --tag v1.5-beta   # current generator, ~15 min on 8 workers (--workers)

## Learned tempo and beat phase (v1.5)

    python scripts/build_tempo.py             # human BPM and offset per ranked song, onset envelopes
    python scripts/train_tempo.py             # models/tempo/main.joblib (--test: the frozen test songs, once)

## Training data (step 8)

    python scripts/separate_vocals.py         # Demucs vocals for every song, ~15 s each on the M4 GPU (~2.5 h)
    python scripts/build_dataset.py --follow  # labels, then features as vocals appear
    python scripts/watch.py                   # live progress bars for both (any terminal)
    jupyter lab notebooks/03_training_data.ipynb

Both scripts resume where they stopped. Output in `data/processed/`:

- `stems/<set_id>/<audio>.vocals.ogg`: separated vocals (mono 22 kHz)
- `features/<set_id>/<audio>.npy`: (163, frames) float16 at ~10 ms: 80-band log-mel + onset of the mix, the same for the vocals, loudness
- `ticks/<set_id>/<difficulty>.npz`: the map's 1/12-beat ticks (per timing section) with labels: circle / slider / spinner start, slider end, new combo, kiai, plus each object's position for the placement model
- `v2_index.csv`: one row per difficulty with its song, split (train / val / test; val is 10% of non-test songs by a fixed hash) and stars, BPM, CS/AR/OD/HP

`osu_mapper.dataset.RhythmDataset(split)` serves 32-beat windows (384 ticks) for PyTorch; `tick_audio()` expands each tick's −50 to +110 ms audio window on the GPU.

## Rhythm model (step 9)

    python scripts/train_rhythm.py --name main                    # ~1.5 h on an M-series GPU
    python scripts/train_rhythm.py --name no_vocals --no-vocals   # ablation
    python scripts/eval_rhythm.py main no_vocals                  # test songs

A 1.8 M-parameter model (convolution over the audio frames, transformer across 32 beats, conditioned on stars, BPM and difficulty settings) predicts for every 1/12-beat tick whether a mapper places a note there, and whether it is a circle or slider. On the frozen test songs it scores rhythm F1 0.74 (v1 0.59, another human mapper 0.75). Adding the separated vocal track made no measurable difference. Models are saved in `models/rhythm/<name>/` (not committed).

## Placement model (v1.4, step 11)

    python scripts/build_placement.py                 # data/processed/placement.npz, ~30 s
    python scripts/train_placement.py --name main     # ~10 min on an M-series GPU
    python scripts/watch_training.py                  # live progress and val-loss chart (any terminal)
    python scripts/eval_placement.py --split val      # human rhythm, model vs v1.3 walk vs human placement
    python scripts/placement_bands.py main            # per star band: the model's own odds vs human
    python scripts/build_rollouts.py                  # v1.4.4 experiment: training data from the model's own moves
    python scripts/stream_runs.py map.osu             # run lengths of 1/4-beat streams (--human for ranked maps)
    python scripts/eval_pauses.py --split val         # v1.5: pauses in steady rhythm, generated vs ranked, by BPM band

A GRU (~1 M parameters) reads the map object by object and predicts the next move's distance, its turn from the last move and, for sliders, which way the slider leaves its head and how much it bends. Since v1.4.3 the turn is drawn after the distance, and slider shapes (straight, arc, S-curve) follow the predicted bend. Since v1.4.1 the star rating, CS, BPM and SV also set its start state and scale its layers (FiLM), so higher-star maps keep a higher-star style (`--no-film` trains v1.4's model). Notes are sampled from it at temperature 0.85; v1's rules (playfield, overlaps, slider fit) reject bad samples. On the val maps its spacing and turns are close to human (docs/ROADMAP.md, step 11). Models are saved in `models/placement/<name>/` (not committed).

## Next

See [docs/ROADMAP.md](docs/ROADMAP.md): bigger dataset, learned rhythm model, learned placement model.

Every version also maps one fixed song with the same settings, to compare by playing: see [docs/BASELINE.md](docs/BASELINE.md).

## Layout

    src/osu_mapper/beatmap.py   .osu parser and writer, timing lookups
    src/osu_mapper/osz.py       read/write .osz archives, extract audio
    src/osu_mapper/snaps.py     beat-grid snap of every object (step 4)
    src/osu_mapper/audio.py     audio loading, BPM + offset detection
    src/osu_mapper/generate.py  v1 rule-based generator
    src/osu_mapper/songs.py     the v1.2 songs (one per audio file) and their file paths
    src/osu_mapper/features.py  v1.2 audio features, 1/12-beat ticks and labels
    src/osu_mapper/dataset.py   PyTorch dataset of 32-beat windows
    src/osu_mapper/progress.py  progress files for long jobs (scripts/watch.py shows them)
    src/osu_mapper/rhythm_model.py  v1.2 rhythm model and loss
    src/osu_mapper/rhythm_eval.py   whole-map prediction, note picking, scoring
    src/osu_mapper/rhythm_infer.py  run the rhythm model on any song (v1.2 generator)
    src/osu_mapper/vocals.py    Demucs vocal separation
    src/osu_mapper/slider_path.py   slider paths (linear, circle, Bezier) and end points
    src/osu_mapper/placement.py     v1.4 placement data: objects, moves, model inputs
    src/osu_mapper/placement_model.py  v1.4 placement GRU and loss
    src/osu_mapper/placement_infer.py  place a map's notes with the placement model
    scripts/                    download, round-trip, snap stats, timing eval, generate (v1/v2),
                                separate_vocals, build_dataset, watch (live progress),
                                train_rhythm, eval_rhythm, build/train/eval_placement,
                                watch_training (live training chart), stream_runs (stream lengths)
    notebooks/                  analysis notebooks
    tests/fixtures/             sample .osu files from the osu! (lazer) test suite
    data/raw/                   downloaded .osz files
