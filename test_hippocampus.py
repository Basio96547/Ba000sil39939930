import inspect

import numpy as np
import pytest

import build_data
import train
import train_hippocampus as th
from hippocampus import AROUND, CITY, DECISION, LIFE, PARTS, Hippocampus

SEA, TOWERS = PARTS.index("بحر"), PARTS.index("أبراج")


def one_life(seed: int = 7) -> tuple[Hippocampus, np.ndarray, np.ndarray]:
    states, decisions, around, _ = (a[0] for a in build_data.lives(1, 10, np.random.default_rng(seed)))
    h = Hippocampus()
    for t in range(10):
        assert h.remember(states[t], decisions[t], around[t], states[t + 1]) == t
    return h, states, decisions


# ————— القدرات، على أناس لم يرهم التدريب ولا التقرير —————


@pytest.fixture(scope="module")
def exam():
    return th.exam_imagination(300, seed=2024)


@pytest.mark.parametrize("ability", ["future", "decision", "choice", "what_if"])
def test_imagination_reaches_90(exam, ability):
    assert np.mean(exam[ability]) >= 0.90


def test_imagined_range_mostly_contains_what_happens(exam):
    """المدى مقصود به 80%. بلا حظ متذكَّر كان يحوي الواقع في 25% فقط."""
    assert 0.6 <= exam["inside"] <= 0.9


def test_recall_reaches_90():
    assert th.exam_recall(np.random.default_rng(2024)) >= 0.90


def test_city_never_built_reaches_90_and_a_line_does_not():
    net = Hippocampus().nets["city"]
    scores = th.exam_city(2024, net)
    assert scores["net"].mean() >= 0.90 > scores["line"].mean()


def test_without_memory_imagination_suffers(exam):
    amnesia = th.exam_imagination(300, seed=2024, memory=False)
    for ability in ("future", "decision", "what_if"):
        assert np.mean(amnesia[ability]) < np.mean(exam[ability]) - 0.05


def test_the_unbuilt_city_is_absent_from_training():
    with np.load(train.DATA / "hippocampus.npz", allow_pickle=False) as f:
        x = f["city_x"]
    assert not ((x[:, SEA] > 0.5) & (x[:, TOWERS] > 0.5)).any()
    parts, _ = build_data.cities(100, np.random.default_rng(0), unbuilt=True)
    assert ((parts[:, SEA] > 0.5) & (parts[:, TOWERS] > 0.5)).all()


# ————— البنية: مناطق نمت بحسب الحاجة —————


@pytest.mark.parametrize(("name", "rule"), [("year", build_data.year), ("city", build_data.city)])
def test_each_region_kept_every_input_its_law_uses(name, rule):
    """المدخل الذي يغيّر المخرج في القانون يجب أن يبقى موصولًا، وأغلب ما لا يغيّره يجب أن يُقطع."""
    p = Hippocampus().nets[name].params
    assert (np.count_nonzero(p["w2"], axis=1) == 1).all(), "خلية تتبع أكثر من منطقة"
    kept = (p["skip"] != 0) | ((p["w1"] != 0) @ (p["w2"] != 0))
    x = np.random.default_rng(0).random((200, len(inspect.signature(rule).parameters)))
    matters = np.empty_like(kept)
    for i in range(x.shape[1]):
        moved = x.copy()
        moved[:, i] = 1 - moved[:, i]
        matters[i] = np.abs(np.stack(rule(*moved.T), 1) - np.stack(rule(*x.T), 1)).max(axis=0) > 1e-9
    assert kept[matters].all()
    assert kept[~matters].mean() < 0.25


def test_a_cut_link_stays_cut_while_the_rest_learns():
    rng = np.random.default_rng(0)
    x = rng.random((500, 3)).astype(np.float32)
    y = x[:, :1] * x[:, 1:2]
    p = train.fit(x, y, np.arange(500), 0.0, rng, hidden=4)
    smaller = th.cut(p)
    after = train.fit(x, y, np.arange(500), 0.0, rng, start=smaller)
    for k in ("skip", "w1"):
        assert (after[k][smaller[k] == 0] == 0).all()
    assert np.count_nonzero(smaller["w1"]) + np.count_nonzero(smaller["skip"]) < 15
    assert not np.array_equal(after["w1"], smaller["w1"])


# ————— السلوك —————


def test_one_lesson_is_enough_to_recall_it():
    h, _, _ = one_life()
    cue = h.before[4].copy()
    cue[: len(LIFE)] = np.nan  # نسي حاله يومها، وبقي القرار والظروف
    assert h.recall(cue) == 4


def test_the_same_decision_gives_back_the_life_he_lived():
    h, states, decisions = one_life()
    np.testing.assert_allclose(h.what_if(3, decisions[3]), states[4:], atol=1e-5)


def test_another_decision_changes_what_followed_only():
    h, states, decisions = one_life()
    other = h.what_if(3, 1 - decisions[3])
    assert other.shape == (7, len(LIFE)) and np.abs(other[0] - states[4]).max() > 0.02


def test_futures_are_many_and_come_from_his_own_memories():
    plan = np.full((10, len(DECISION)), 0.5)
    futures = []
    for illness in (0.0, 1.0):
        h = Hippocampus()
        for other in (0.2, 0.8):
            h.remember([0.5] * 5, [0.5] * 5, [other, 0.5, illness], [0.5] * 5)
        futures.append(h.imagine([0.5] * 5, plan))
    well, ill = futures
    assert well.shape == (30, 10, len(LIFE)) and well[:, -1].std(axis=0).max() > 0
    assert well[:, -1, 0].mean() > ill[:, -1, 0].mean() + 0.1


def test_care_beats_exhaustion():
    h, states, _ = one_life()
    tired, balanced = [0.5, 1, 0, 0, 0.5], [0.5, 0.6, 0.8, 0.9, 0.1]
    assert h.decide(states[-1], [[tired] * 10, [balanced] * 10]) == 1


def test_city_values_stay_in_range():
    h = Hippocampus()
    for corner in (np.zeros(len(PARTS)), np.ones(len(PARTS))):
        out = h.imagine_city(corner)
        assert out.shape == (len(CITY),) and ((out >= 0) & (out <= 1)).all()


def test_bad_input_is_refused():
    h, states, decisions = one_life()
    half = [0.5] * 5
    for call in (
        lambda: h.remember(half, half, [0.5] * 2, half),
        lambda: h.remember([np.nan] * 5, half, [0.5] * len(AROUND), half),
        lambda: h.imagine(half, [[2.0] * 5]),
        lambda: h.recall([np.nan] * 13),
        lambda: h.what_if(10, half),
        lambda: h.what_if(-1, half),
        lambda: h.imagine_city([0.5]),
        lambda: Hippocampus().recall([0.5] * 13),
    ):
        with pytest.raises(ValueError):
            call()
    h.remember(1 - states[-1], decisions[0], [0.5] * len(AROUND), half)  # لا تبدأ من حيث انتهت التي قبلها
    with pytest.raises(ValueError, match="غير متصلة"):
        h.what_if(3, half)
