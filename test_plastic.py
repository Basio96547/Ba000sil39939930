"""التعلّم المستمر: التدرّج، والمفاجأة، والعودة إلى الأصل."""

import numpy as np
import pytest

import plastic as pl
from awareness import NEEDS


def born(rng, x=4, h=6):
    return {
        "skip": rng.normal(0, 0.3, (x, len(NEEDS))).astype(np.float32),
        "w1": rng.normal(0, 0.3, (x, h)).astype(np.float32),
        "b1": np.zeros(h, np.float32),
        "w2": rng.normal(0, 0.3, (h, len(NEEDS))).astype(np.float32),
        "b2": np.zeros(len(NEEDS), np.float32),
        "x_mean": np.zeros(x, np.float32),
        "x_std": np.ones(x, np.float32),
    }


def test_gradients_match_finite_differences_for_every_body():
    rng = np.random.default_rng(0)
    p = {k: rng.normal(0, 0.5, (2, *v.shape)) for k, v in born(rng).items() if k in pl.PARAMS}
    x = rng.normal(size=(2, 5, 4))
    y = pl.forward(p, x)[1] + rng.uniform(-0.9, 0.9, (2, 5, len(NEEDS)))
    grads, _ = pl.gradients(p, x, y)
    loss = lambda: ((pl.forward(p, x)[1] - y) ** 2).sum() / 2 / 5
    for name, v in p.items():
        for idx in list(np.ndindex(v.shape))[::3]:
            old = v[idx]
            v[idx] = old + 1e-5
            up = loss()
            v[idx] = old - 1e-5
            down = loss()
            v[idx] = old
            assert abs((up - down) / 2e-5 - grads[name][idx]) <= 1e-6 * max(1e-3, abs(grads[name][idx]))


def test_one_body_learning_does_not_touch_another():
    rng = np.random.default_rng(1)
    net, x = pl.Synapses(born(rng), 2), rng.normal(size=(2, 8, 4)).astype(np.float32)
    y = net.say(x)
    y[0] += 0.5  # الأول وحده خاب توقعه
    for _ in range(50):
        net.learn(x, y, np.full(2, 1e-3))
    moved = [np.abs(net.p["skip"][b] - net.born["skip"][b]).max() for b in range(2)]
    assert moved[0] > 0.01 and moved[1] < moved[0] / 5


def test_cut_connections_stay_cut():
    rng = np.random.default_rng(2)
    p = born(rng)
    p["skip"][0], p["w1"][1] = 0, 0
    net = pl.Synapses(p, 1)
    x = rng.normal(size=(1, 8, 4)).astype(np.float32)
    for _ in range(20):
        net.learn(x, rng.normal(size=(1, 8, len(NEEDS))).astype(np.float32), np.full(1, 1e-2))
    assert not net.p["skip"][0, 0].any() and not net.p["w1"][0, 1].any()


def test_surprising_moments_are_replayed_more():
    """لحظة من ثلاثمئة خالفت التوقع كثيرًا. بعد مراجعة كل شيء تبقى أولويتها فوق غيرها."""
    rng = np.random.default_rng(3)
    net = pl.Synapses(born(rng), 1)
    memory = pl.Memory(1, 2, 4, keep=400, ahead=3, gamma=0.9)
    for t in range(300):
        memory.put(np.zeros((1, 2, 4)), np.ones((1, 2), bool), np.zeros(1, np.int64))
        memory.feel(np.full((1, len(NEEDS)), 3.0 if t == 100 else 0.0), np.zeros(1, bool))
    for _ in range(100):
        memory.review(net, rng, np.zeros(1))
    assert memory.surprise[98:101, 0].min() > 3 * np.median(memory.surprise[:290, 0])


def test_a_new_effect_is_learned_from_a_few_experiences():
    """فعل كان لا ينفع صار ينفع. يتعلم ذلك من تجربته، ويبقى توقعه للفعل الآخر قريبًا مما كان."""
    rng = np.random.default_rng(4)
    p = born(rng)
    p["skip"][:], p["w2"][:] = 0, 0
    net, memory = pl.Synapses(p, 1), pl.Memory(1, 2, 4, keep=1000, ahead=3, gamma=0.9)
    p["skip"][:2] = 1e-3  # موصول لكن بلا أثر
    net = pl.Synapses(p, 1)
    x = np.eye(4, dtype=np.float32)[None, :2]
    for _ in range(600):
        did = np.array([int(rng.random() < 0.1)])
        memory.put(x, np.ones((1, 2), bool), did)
        memory.feel(np.eye(len(NEEDS))[[0]] * (did[0] * 0.5), np.zeros(1, bool))
        memory.review(net, rng, np.full(1, 3e-3))
    said = net.say(x)[0].sum(1)
    assert said[1] > said[0] + 0.1


def lived(bodies: int = 2) -> pl.PlasticMind:
    """مخ عاش قليلًا وتغيّرت أوزان كل جسد فيه تغيّرًا مختلفًا."""
    mind, rng = pl.PlasticMind.load(bodies), np.random.default_rng(5)
    senses = rng.random((bodies, 273)).astype(np.float32)
    for _ in range(9):
        mind.decide(senses)
        mind.feel(np.zeros((bodies, len(NEEDS))), np.zeros(bodies, bool))
    for net in (mind.motor.synapses, mind.ideas):
        net.p = {k: v + rng.normal(0, 0.1, v.shape).astype(np.float32) * net.live[k] for k, v in net.p.items()}
    mind.usual[:], mind.lately[:] = [0.2, 0.3], [0.1, 0.9]
    return mind


def test_what_was_learned_survives_being_switched_off(tmp_path):
    mind = lived()
    mind.save(tmp_path / "life.npz", body=1)
    woke, x = (pl.PlasticMind.wake(tmp_path / "life.npz"), np.random.default_rng(6).random((1, 3, 36), np.float32))
    assert np.array_equal(woke.ideas.say(x)[0], mind.ideas.say(np.repeat(x, 2, 0))[1])
    for k, v in woke.motor.synapses.p.items():
        assert np.array_equal(v[0], mind.motor.synapses.p[k][1])
        assert np.array_equal(woke.motor.synapses.born[k][0], mind.motor.synapses.born[k][1])
    assert np.array_equal(woke.places.when[0], mind.places.when[1]) and (woke.places.when >= 0).any()
    assert (woke.usual[0], woke.lately[0], woke.beats) == (0.3, 0.9, mind.beats)
    assert woke.now % pl.BEAT == 0 and woke.now >= mind.now
    assert [f.name for f in tmp_path.iterdir()] == ["life.npz"]


def test_a_life_from_another_brain_is_refused(tmp_path):
    lived().save(tmp_path / "life.npz")
    with np.load(tmp_path / "life.npz") as f:
        life = dict(f)
    np.savez(tmp_path / "other.npz", **life | {"workspace_w1": life["workspace_w1"][:, :-1]})
    with pytest.raises(ValueError, match="workspace"):
        pl.PlasticMind.wake(tmp_path / "other.npz")
