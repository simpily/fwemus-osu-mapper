"""Audio file -> playable .osz.

    python scripts/generate.py song.mp3 --artist "Artist" --title "Title"
    python scripts/generate.py song.mp3 --stars 5 --seed 3
    python scripts/generate.py --from-osz data/raw/2615007.osz    # dataset song
    python scripts/generate.py song.mp3 --rhythm rules            # v1 (no model)

--rhythm model (v1.2, the default) takes the notes, sliders and new combos
from the trained rhythm model (models/rhythm/<--model>/best.pt; the first
run separates the vocals with Demucs, ~20 s). --rhythm rules is the v1
generator (scripts/generate_v1.py does the same).

Timing fixes when the beat is wrong (check in the osu! editor):
    --offset-shift 0.5     move the grid by half a beat (beat on the off-beat)
    --bpm 180 --offset 1234    set timing by hand

Writes outputs/generated/<Artist - Title (osu-mapper) [v1 4.5*]>.osz (audio +
.osu; double-click to import) and the .osu next to it for inspection.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import zipfile
from pathlib import Path

from osu_mapper import Beatmap
from osu_mapper.audio import TimingEstimate, estimate_timing, load
from osu_mapper.generate import CREATOR, MAPPER_NAME, Settings, difficulty_name, generate
from osu_mapper.osz import extract_audio, write_osz

VERSION = {"model": "v1.6.1", "rules": "v1"}

ROOT = Path(__file__).resolve().parents[1]


def safe(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="?", type=Path, help="mp3 or ogg")
    ap.add_argument("--from-osz", type=Path, help="use the audio and names from a beatmapset")
    ap.add_argument("--title"); ap.add_argument("--artist")
    ap.add_argument("--title-unicode", help="title in its own script (osu! shows it when set to)")
    ap.add_argument("--artist-unicode", help="artist in its own script")
    ap.add_argument("--source", help="e.g. the anime or game the song is from")
    ap.add_argument("--rhythm", choices=("model", "rules"), default="model",
                    help="model = v1.2 rhythm model (default), rules = v1")
    ap.add_argument("--model", default="main", help="rhythm model name (models/rhythm/<name>)")
    ap.add_argument("--placement", choices=("model", "rules"), default="model",
                    help="model = placement model (v1.4, default with --rhythm model), rules = random walk")
    ap.add_argument("--placement-model", default=None, help="models/placement/<name> (default: v1.6_tf_audio)")
    ap.add_argument("--stars", type=float, default=4.5, help="target star rating (3-5.5 tuned)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--density", type=float, help="objects per beat (default from --stars)")
    ap.add_argument("--quarter-share", type=float, help="share of 1/4 notes (default 0.10)")
    ap.add_argument("--bpm", type=float); ap.add_argument("--offset", type=float, help="ms")
    ap.add_argument("--timing", choices=("learned", "v1"), default="learned",
                    help="BPM and beat phase: learned from ranked maps (v1.5, models/tempo/) or the "
                         "v1 rule (fold into 120-240 BPM)")
    ap.add_argument("--offset-shift", type=float, default=0.0, help="beats, e.g. 0.5")
    ap.add_argument("--creator", default=CREATOR, help=f'default "{CREATOR}"')
    ap.add_argument("--mapper-name", default=MAPPER_NAME,
                    help=f'difficulty names become "<name>\'s Insane" etc. (default "{MAPPER_NAME}")')
    ap.add_argument("--diff-name", help="set the difficulty name yourself")
    ap.add_argument("--no-calibrate", action="store_true", help="skip the star-rating search")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "generated")
    args = ap.parse_args()
    if not args.audio and not args.from_osz:
        ap.error("give an audio file or --from-osz")

    tmp = Path(tempfile.mkdtemp())
    title, artist = args.title, args.artist
    if args.from_osz:
        with zipfile.ZipFile(args.from_osz) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".osu"))
            src = Beatmap.parse(zf.read(name).decode("utf-8-sig", "replace"))
        audio_path = extract_audio(args.from_osz, src.audio_filename,
                                   tmp / f"audio{Path(src.audio_filename).suffix.lower()}")
        title, artist = title or src.title, artist or src.artist
    else:
        audio_path = args.audio
        title, artist = title or audio_path.stem, artist or "Unknown"
    ext = audio_path.suffix.lower()
    if ext not in (".mp3", ".ogg"):
        print(f"warning: osu! plays mp3 and ogg; {ext} may not load", file=sys.stderr)

    print(f"Loading {audio_path.name} ...")
    audio = load(audio_path)
    est = estimate_timing(audio)
    if args.timing == "learned" and (ROOT / "models" / "tempo" / "main.joblib").exists():
        from osu_mapper.tempo import learned_timing

        est = learned_timing(audio)
    bpm = args.bpm or est.bpm
    offset = args.offset if args.offset is not None else est.offset_ms
    timing = TimingEstimate(bpm=bpm, offset_ms=(offset + args.offset_shift * 60000.0 / bpm)
                            % (60000.0 / bpm), score=est.score)
    print(f"Timing: {timing.bpm:g} BPM, offset {timing.offset_ms:.0f} ms "
          f"(detected {est.bpm:g} BPM / {est.offset_ms:.0f} ms, grid sharpness {est.score:.2f})")

    overrides = {k: v for k, v in (("density", args.density),
                                   ("quarter_share", args.quarter_share)) if v is not None}
    st = Settings.for_stars(args.stars, bpm=timing.bpm, seed=args.seed,
                            sv_from_bpm=args.rhythm == "model", **overrides)
    probs = None
    if args.rhythm == "model":
        from osu_mapper.rhythm_infer import load_rhythm_model, predict_song, song_features

        model = load_rhythm_model(args.model)
        feats = song_features(audio_path, use_vocals=model.cfg.use_vocals)
        probs = predict_song(model, feats, timing, audio.duration_ms, st)
    pmodel = None
    if args.rhythm == "model" and args.placement == "model":
        from osu_mapper.placement_infer import load_placement_model

        pmodel = load_placement_model(args.placement_model)
    res = generate(audio, timing, st, audio_filename=f"audio{ext}", title=title,
                   artist=artist, calibrate=not args.no_calibrate, probs=probs, placement=pmodel)

    bm = res.beatmap
    # Name from the star rating the map actually got
    bm.kv["Metadata"]["Version"] = args.diff_name or difficulty_name(res.stars, args.mapper_name)
    bm.kv["Metadata"]["Creator"] = args.creator
    bm.kv["Metadata"]["Tags"] = f"osu-mapper generated {VERSION[args.rhythm]}"
    for key, value in (("TitleUnicode", args.title_unicode), ("ArtistUnicode", args.artist_unicode),
                       ("Source", args.source)):
        if value:
            bm.kv["Metadata"][key] = value
    objs = bm.hit_objects
    n_sl = sum(o.is_slider for o in objs)
    n_q = sum(n.tick % 2 == 1 for n in res.notes)
    print(f"{VERSION[args.rhythm]} map: {len(objs)} objects ({100 * n_sl / len(objs):.0f}% sliders, "
          f"{100 * n_q / len(objs):.0f}% on 1/4), "
          f"CS {st.cs:g} AR {st.ar:g} OD {st.od:g} HP {st.hp:g}, "
          f"{res.stars:.2f} stars (target {st.stars:g}, spacing x{res.spacing_scale:.2f})")

    base = safe(f"{artist} - {title} ({args.creator}) [{bm.version}]")
    args.out.mkdir(parents=True, exist_ok=True)
    osu_name = f"{base}.osu"
    bm.save(args.out / osu_name)
    osz = write_osz(args.out / f"{safe(f'{artist} - {title} ({args.creator}) [{bm.version}]')}.osz",
                    {osu_name: bm}, {f"audio{ext}": audio_path})
    print(f"Wrote {osz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
