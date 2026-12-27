"""configs/hand_mrs.yaml: 18 valid MRs, 6 families x 3 strengths, all runnable."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from audiomt.spec import MRSpec, load_mr_file

HAND_MRS = Path(__file__).resolve().parents[1] / "configs" / "hand_mrs.yaml"
SR = 44100  # ESC-50 sample rate


@pytest.fixture(scope="module")
def mrs() -> list[MRSpec]:
    return load_mr_file(HAND_MRS)


def test_six_families_with_three_levels_each(mrs):
    assert len(mrs) == 18
    levels = Counter(m.family for m in mrs)
    assert len(levels) == 6 and set(levels.values()) == {3}
    for family in levels:
        assert sorted(m.level for m in mrs if m.family == family) == [1, 2, 3]


def test_every_mr_keeps_length_and_stays_finite(mrs):
    t = np.arange(SR) / SR
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    for m in mrs:
        out = m.apply(y, SR)
        assert out.shape == y.shape, m.name
        assert np.isfinite(out).all(), m.name


def test_problems_are_reported_with_the_mr_name(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "- {name: too_loud, ops: [{op: gain, db: 30}], rationale: x}\n"
        "- {name: twice, ops: [{op: gain, db: -6}], rationale: x}\n"
        "- {name: twice, ops: [{op: gain, db: -3}], rationale: x}\n"
    )
    with pytest.raises(ValueError, match="too_loud") as e:
        load_mr_file(bad)
    assert "twice: duplicate name" in str(e.value)
