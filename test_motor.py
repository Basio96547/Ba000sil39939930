import hashlib
from pathlib import Path

import numpy as np
import pytest

import train_motor as tm
from awareness import ACTIONS, AT, NEEDS, SENSES, Awareness
from motor import FROM_AWARENESS, X_NAMES, Motor, options
from train_awareness import _turns, load

ZUBAIR = Path(__file__).parent.parent / "zubair"
#: فوق هذا الحجم (بملايين العمليات) يقارب زمنُ الضرب على CPU كلفةَ الإرسال إلى مسرّع، وهي 1–4 ملّي ثانية في قياس زبير
ADRENO_FROM = 50
#: بصمة الوعي الذي تعوّدت عليه الحركة ومساحة العمل. تتغير بعد `train_motor.py adapt` وامتحانهما، لا قبلهما
ADAPTED_TO = "1dbc5d61c91b37de36b6c36b54a0135a71c3226c650a815848b06c5b4eeed19a"
needs_zubair = pytest.mark.skipif(
    not (ZUBAIR / "zubair" / "world").is_dir(), reason="يحتاج مستودع زبير بجوار هذا المستودع"
)


@pytest.fixture(scope="module")
def motor():
    return Motor.load()


@pytest.fixture(scope="module")
def senses():
    return load()["before"][:200].astype(np.float32)


def test_awareness_is_the_one_the_body_adapted_to():
    found = hashlib.sha256((tm.WEIGHTS / "awareness.npz").read_bytes()).hexdigest()
    assert found == ADAPTED_TO, "تغيّر الوعي: شغّل train_motor.py adapt وامتحن الجسد، ثم حدّث البصمة"


def check_gradients(p, loss, grads):
    eps = 1e-5
    for name, v in p.items():
        for idx in np.ndindex(v.shape):
            old = v[idx]
            v[idx] = old + eps
            up = loss()
            v[idx] = old - eps
            down = loss()
            v[idx] = old
            num, ana = (up - down) / (2 * eps), grads[name][idx]
            assert abs(num - ana) <= 1e-6 * max(1e-3, abs(num) + abs(ana)), f"{name}{idx}"


def small(rng):
    shapes = {"skip": (4, 3), "w1": (4, 6), "b1": 6, "w2": (6, 3), "b2": 3}
    return {k: rng.normal(0, 0.5, s) for k, s in shapes.items()}


def test_childhood_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    p, x = small(rng), rng.normal(size=(7, 4))
    y = tm.forward(p, x)[1] + rng.uniform(-0.9, 0.9, (7, 3))  # دون حد القصّ
    grads, error = tm.learn_step(p, np.ones((6, 3)), x, y)
    np.testing.assert_allclose(error, tm.forward(p, x)[1] - y)
    check_gradients(p, lambda: ((tm.forward(p, x)[1] - y) ** 2).sum() / 2 / len(x), grads)


def test_maturity_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    p, z, y = small(rng), rng.normal(size=(5, 9, 4)), rng.normal(size=(5, 9, 3))

    def loss():
        error = tm.forward(p, z.reshape(-1, 4))[1].reshape(y.shape) - y
        return ((error - error.mean(1, keepdims=True)) ** 2).sum() / 2 / 45

    check_gradients(p, loss, tm.choice_grads(p, z, y))


def test_new_cells_go_where_the_error_is():
    got = tm.shares(np.array([6.0, 3.0, 1.0, 0.0]), 24)
    assert got.sum() == 24 and got.tolist() == sorted(got, reverse=True) and got[3] == 0


def test_each_cell_serves_one_need(motor):
    assert ((motor.net.params["w2"] != 0).sum(1) == 1).all()


def test_turning_the_world_turns_the_options(senses):
    """ما يُعرف عن المشي شمالًا يصبح، بعد تدوير العالم، ما يُعرف عن الجهة التي صار إليها."""
    mind = Awareness.load()
    x = options(mind, senses)
    assert x.shape == (len(senses), len(ACTIONS), len(X_NAMES))
    for slots, actions in _turns():
        turned = options(mind, senses[:, slots])
        # أحكام الوعي متعلَّمة، فتماثلها تقريبي. والباقي متطابق
        np.testing.assert_allclose(turned[..., ~FROM_AWARENESS], x[:, actions][..., ~FROM_AWARENESS], atol=1e-5)


def test_bad_input_is_refused(motor):
    for bad in (np.zeros(SENSES), np.zeros((2, 9)), np.full((1, SENSES), np.nan)):
        with pytest.raises(ValueError):
            motor.decide(bad)


def test_cells_are_spread_by_need_not_equally(motor):
    cells = (motor.net.params["w2"] != 0).sum(0)
    assert len(cells) == len(NEEDS) and len(set(cells.tolist())) > 1


def test_no_file_is_read_while_living(motor, senses, monkeypatch):
    def refuse(*_, **__):
        raise AssertionError("قراءة من القرص داخل حلقة الحياة")

    monkeypatch.setattr("builtins.open", refuse)
    monkeypatch.setattr(np, "load", refuse)
    assert motor.decide(senses[:3]).shape == (3,)


def test_interrupted_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "w.npz"
    tm.save(path, a=np.ones(3))

    def killed(*_):
        raise OSError("أُغلق التطبيق")

    monkeypatch.setattr(tm.os, "replace", killed)
    with pytest.raises(OSError):
        tm.save(path, a=np.zeros(3))
    np.testing.assert_array_equal(tm.load(path)["a"], np.ones(3))


def test_matrices_are_still_small_enough_for_the_cpu(motor):
    assert tm.pace_size(motor) < ADRENO_FROM, "كبرت المصفوفات: قِس Adreno على الجوال وانقل الضرب الكبير إليه"


def test_hungry_body_smells_its_way_to_food(motor, senses):
    """جسد جائع في أرض خالية ورائحة الثمرة الحمراء من جهة واحدة: يمشي إليها، من أي جهة كانت."""
    s = np.zeros((4, SENSES), np.float32)
    s[:, AT["vision_mask"]], s[:, AT["brightness"]] = 1, 1
    s[:, AT["body"]] = (0.3, 0.9, 0.2, 0.5, 1.0, 0.0, 0.0)
    smell = s[:, AT["smell"]].reshape(4, 4, 5)
    smell[:, 0], smell[:, 3] = 0.3, 0.1
    smell[np.arange(4), 0, np.arange(1, 5)] = 0.4
    s[:, AT["smell"]] = smell.reshape(4, -1)
    assert motor.decide(s).tolist() == [1, 2, 3, 4]


@needs_zubair
def test_zubairs_cortex_is_copied_faithfully(senses, monkeypatch):
    monkeypatch.syspath_prepend(str(ZUBAIR))
    from zubair.brain.core.sensorimotor import SensorimotorCortex

    cortex = SensorimotorCortex(SENSES, seed=3)
    mine = tm.zubairs(tm.unpack(cortex))(None, senses[:50])
    assert mine.tolist() == [cortex.decide(s, epsilon=0) for s in senses[:50]]


@needs_zubair
def test_new_brain_keeps_zubairs_body_alive(motor, monkeypatch):
    monkeypatch.syspath_prepend(str(ZUBAIR))
    maps, rng = range(40_000, 40_008), np.random.default_rng(0)
    mine, _ = tm.live(lambda _, s: motor.decide(s), maps, 1500)
    chance, _ = tm.live(lambda ws, _: rng.integers(0, 9, len(ws)), maps, 1500)
    assert mine.mean() < chance.mean() / 2
