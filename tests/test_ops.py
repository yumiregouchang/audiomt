import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from audiomt.ops import OPS, gain, noise, resample, shift
from audiomt.spec import operation_catalog, parse_llm_reply

SR = 22050
rng = np.random.default_rng(1)
T = np.arange(SR * 2) / SR
Y = (0.3 * np.sin(2 * np.pi * 440 * T) + 0.01 * rng.normal(size=SR * 2)).astype("float32")


def mid(p):
    return p.choices[0] if p.choices else (p.lo + p.hi) / 2


def test_every_op_keeps_length_and_is_finite():
    for name, d in OPS.items():
        out = d.fn(Y, SR, **{k: mid(p) for k, p in d.params.items()})
        assert out.shape == Y.shape, name
        assert np.isfinite(out).all(), name


@settings(max_examples=25, deadline=None)
@given(st.floats(10, 40))
def test_noise_hits_requested_snr(snr):
    out = noise(Y, SR, "pink", snr)
    measured = 10 * np.log10(np.mean(Y ** 2) / np.mean((out - Y) ** 2))
    assert abs(measured - snr) < 0.5


def test_identities():
    assert np.allclose(gain(Y, SR, 0.0), Y)
    assert np.allclose(shift(Y, SR, len(Y) / SR), Y)
    assert np.allclose(resample(Y, SR, SR), Y, atol=1e-6)


def valid_params(d):
    """Hypothesis strategy: any parameter values the op accepts."""
    return st.fixed_dictionaries(
        {k: st.sampled_from(p.choices) if p.choices else st.floats(p.lo, p.hi) for k, p in d.params.items()}
    )


FAST_OPS = [name for name in OPS if name != "mp3"]  # mp3 runs ffmpeg; tested on its own below


@pytest.mark.parametrize("name", FAST_OPS)
@settings(max_examples=10, deadline=None)
@given(data=st.data())
def test_any_valid_params_keep_length_and_finite(name, data):
    d = OPS[name]
    out = d.fn(Y, SR, **data.draw(valid_params(d)))
    assert out.shape == Y.shape
    assert np.isfinite(out).all()


# op: (parameters that should leave the signal unchanged, tolerance)
NO_CHANGE = {
    "gain": ({"db": 0}, 0),
    "reverb": ({"rt60_s": 0.5, "wet": 0}, 0),
    "pad_silence": ({"seconds": 0}, 0),
    "shift": ({"seconds": 0}, 0),
    "resample": ({"sr_hz": SR}, 1e-6),
    "lowpass": ({"cutoff_hz": 10000}, 0.02),
    "highpass": ({"cutoff_hz": 20}, 0.02),
    "time_stretch": ({"rate": 1.0}, 0.02),
    "pitch_shift": ({"semitones": 0}, 0.02),
}


@pytest.mark.parametrize("name", NO_CHANGE)
def test_no_change_params_return_the_input(name):
    params, tol = NO_CHANGE[name]
    out = OPS[name].fn(Y, SR, **params)
    edge = SR // 10  # zero-phase filters ring in the first and last few milliseconds; compare the rest
    assert np.allclose(out[edge:-edge], Y[edge:-edge], atol=tol)


def test_every_op_has_a_property_test():
    """A new op in OPS must also get a no-change test (or a dedicated one, like noise and mp3)."""
    assert set(OPS) == set(NO_CHANGE) | {"noise", "mp3"}


def test_llm_reply_is_validated_not_executed():
    reply = """```json
    [{"name": "distant_recording", "ops": [{"op": "lowpass", "cutoff_hz": 4000}, {"op": "gain", "db": -9}],
      "expected": "same_label", "applies_to": "all", "rationale": "farther away"},
     {"name": "chipmunk", "ops": [{"op": "pitch_shift", "semitones": 12}], "rationale": "x"},
     {"name": "evil", "ops": [{"op": "os.system", "cmd": "rm -rf /"}], "rationale": "x"}]
    ```"""
    valid, rejected = parse_llm_reply(reply)
    assert [m.name for m in valid] == ["distant_recording"]
    assert len(rejected) == 2
    out = valid[0].apply(Y, SR)
    assert out.shape == Y.shape and out.dtype == np.float32
    assert "pitch_shift" in operation_catalog()


def test_mp3_keeps_length_and_loudness():
    out = OPS["mp3"].fn(Y, SR, kbps=128)
    assert out.shape == Y.shape and np.isfinite(out).all()
    assert abs(10 * np.log10(np.mean(out ** 2) / np.mean(Y ** 2))) < 1
