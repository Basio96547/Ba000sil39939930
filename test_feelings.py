"""المشاعر من حال الجسد: من المفاجأة، لا من جدول."""

import numpy as np

from awareness import AT, SENSES
from feelings import DAY, FATIGUE, Feelings
from nafs import EMOTIONS

GLAD, SAD, FEAR = EMOTIONS.index("سعادة"), EMOTIONS.index("حزن"), EMOTIONS.index("خوف")


def after(surprise, end=0.0, fatigue=0.0, beats=60):
    """جسد اعتاد مفاجآت صغيرة، ثم جاءته واحدة."""
    f, senses = Feelings(1), np.zeros((1, SENSES), np.float32)
    senses[:, FATIGUE] = fatigue
    small = np.random.default_rng(0).uniform(-0.05, 0.05, beats)
    for s in small:
        f.beat(np.array([s]), np.zeros(1), senses, np.zeros(1), 4)
    f.beat(np.array([surprise]), np.array([end]), senses, np.zeros(1), 4)
    return f


def test_the_usual_is_the_usual():
    assert np.abs(Feelings(3).state).max() == 0
    assert np.abs(after(0.0).state).max() < 0.05


def test_better_than_expected_gladdens_and_worse_saddens():
    good, bad = after(1.0).state[0], after(-1.0).state[0]
    assert good[GLAD] > bad[GLAD] and bad[SAD] > good[SAD]


def test_a_nearing_end_frightens():
    assert after(-1.0, end=0.9).state[0, FEAR] > after(-1.0, end=0.0).state[0, FEAR]


def test_the_same_news_weighs_more_on_a_tired_body():
    assert after(-1.0, fatigue=0.9).state[0, SAD] > after(-1.0, fatigue=0.0).state[0, SAD]


def test_feelings_fade_with_time():
    f = after(-1.0, end=0.9)
    felt = np.abs(f.state).sum()
    for _ in range(DAY // 4):
        f.beat(np.zeros(1), np.zeros(1), np.zeros((1, SENSES)), np.zeros(1), 4)
    assert np.abs(f.state).sum() < felt / 2


def test_a_new_body_starts_at_the_usual():
    f = after(-1.0, end=0.9)
    f.reborn(0)
    assert np.abs(f.state).max() == 0 and AT["body"].start <= FATIGUE < AT["body"].stop
