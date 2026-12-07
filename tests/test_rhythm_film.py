"""v1.5: FiLM conditioning in the rhythm model."""
import torch

from osu_mapper.features import CHANNELS
from osu_mapper.rhythm_model import RhythmConfig, RhythmModel


def _batch(cfg, B=2, F=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    W, K = cfg.window, cfg.offsets
    return {"frames": torch.randn(B, CHANNELS, F, generator=g),
            "frame_idx": torch.randint(0, F, (B, W, K), generator=g),
            "audio_mask": torch.ones(B, W, K, dtype=torch.bool),
            "sub": torch.randint(0, 12, (B, W), generator=g),
            "beat_in_bar": torch.randint(0, 4, (B, W), generator=g),
            "cond": torch.rand(B, 7, generator=g),
            "valid": torch.ones(B, W, dtype=torch.bool)}


def _cfg(film):
    return RhythmConfig(frame_dim=16, d_model=32, layers=2, heads=4, ff=64, dropout=0.0, window=24, film=film)


def test_film_starts_as_the_additive_model():
    torch.manual_seed(0)
    plain = RhythmModel(_cfg(False)).eval()
    film = RhythmModel(_cfg(True)).eval()
    missing, unexpected = film.load_state_dict(plain.state_dict(), strict=False)
    assert all(k.startswith("film.") for k in missing) and not unexpected
    b = _batch(plain.cfg)
    with torch.no_grad():
        a, f = plain(b), film(b)
    for k in a:
        assert torch.allclose(a[k], f[k], atol=1e-5)


def test_film_conditions_scale_the_layers():
    torch.manual_seed(0)
    m = RhythmModel(_cfg(True)).eval()
    with torch.no_grad():
        m.film[-1].weight.normal_(0, 0.1)
    b = _batch(m.cfg)
    b2 = {**b, "cond": b["cond"] + 0.5}
    with torch.no_grad():
        assert not torch.allclose(m(b)["start"], m(b2)["start"])


def test_old_configs_load_without_film():
    cfg = RhythmConfig(**{k: v for k, v in _cfg(False).to_dict().items() if k != "film"})
    assert cfg.film is False
