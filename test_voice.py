"""القول: تعلّم اسم الشيء من مواقف كثيرة، واختيار الزمن من مصدر الخبر."""

import numpy as np
import pytest

import train_voice as tv
import workspace as ws
from awareness import ACTIONS, AT, SENSES
from mind import Mind
from motor import KINDS
from sentence import Speaker
from voice import SEEN, SENSED, VOCABULARY, Voice, Words, scene

WATER, SHELTER = SEEN.index("ماء"), SEEN.index("بيت")


@pytest.fixture(scope="module")
def words():
    return Words.load()


@pytest.fixture
def voice(words):
    return Voice(Mind.load(1), words, Speaker.load())


def bare(text):
    return "".join(c for c in text if not "\u064b" <= c <= "\u0652")


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    w, b = rng.normal(0, 0.3, (len(SENSED), len(VOCABULARY))), rng.normal(0, 0.3, len(VOCABULARY))
    x, y = rng.random((6, len(SENSED))), rng.integers(0, len(VOCABULARY), 6)
    _, gw, gb = tv.grads(w, b, x, y, 1e-2)
    for v, g in ((w, gw), (b, gb)):
        for idx in list(np.ndindex(v.shape))[::7]:
            old = v[idx]
            v[idx] = old + 1e-5
            up = tv.grads(w, b, x, y, 1e-2)[0]
            v[idx] = old - 1e-5
            down = tv.grads(w, b, x, y, 1e-2)[0]
            v[idx] = old
            assert abs((up - down) / 2e-5 - g[idx]) < 1e-6 * max(1e-2, abs(g[idx]))


def test_a_name_is_learned_though_nobody_points():
    """كل مرة أمامه ثلاثة أشياء، والكلمة عن أحدها. لا موقف وحده يكشف أيها."""
    rng = np.random.default_rng(0)
    x, y = np.zeros((600, len(SENSED)), np.float32), np.zeros(600, np.int64)
    for i in range(600):
        shown = rng.choice(6, 3, replace=False)
        x[i, shown], y[i] = 1, shown[0]
    learned = tv.study(x, y, steps=1500)
    assert [learned.w[i].argmax() for i in range(6)] == list(range(6))


def test_every_word_he_knows_is_the_right_one(words):
    for i, sensed in enumerate(SENSED):
        name = words.name(i)
        assert name in (None, tv.SAYS[sensed.removeprefix("فعل: ")]), sensed


def test_an_unknown_thing_is_not_named(voice):
    blank = Voice(voice.mind, Words(np.zeros_like(voice.words.w), np.zeros_like(voice.words.b)), voice.speaker)
    assert blank.now((KINDS.index("شرب"), WATER)) is None


def test_the_tense_follows_the_source(voice):
    senses = np.zeros(SENSES, np.float32)
    senses[AT["taste"].start + 2] = 1
    event = voice.notice(senses, ACTIONS.index("شرب"))
    assert event == (KINDS.index("شرب"), WATER)
    assert bare(voice.now(event).sentence.text) == "أشرب ماء"
    voice.mind.now += 1
    assert bare(voice.remember().sentence.text) == "شربت ماء"
    voice.mind.places.what[0, ws.REACH, ws.REACH + 3, ws.WATER] = 1
    voice.mind.goal[0] = 3, 0
    assert bare(voice.intend().sentence.text) in ("سأذهب إلى الماء", "سوف أذهب إلى الماء")


def test_no_goal_and_no_memory_mean_silence(voice):
    assert voice.intend() is None and voice.remember() is None
    voice.mind.goal[0] = 5, 5  # مكان لم يره
    assert voice.intend() is None


def test_what_is_nearer_is_clearer():
    senses = np.zeros((1, SENSES), np.float32)
    senses[0, AT["vision"].start + ws.WATER * 25 + 12] = 1
    senses[0, AT["vision"].start + ws.SHELTER * 25] = 1
    x = scene(senses, np.array([0]))[0]
    assert x[WATER] == 1 and 0 < x[SHELTER] < 0.2
