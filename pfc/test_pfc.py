"""فحص الطبقات والعالم والأوزان المدرَّبة. التشغيل: python -m pytest -q pfc"""

import numpy as np
import pytest

from pfc import net, world


def grad_check(loss, params, grads, rng, eps=1e-5, tol=1e-6, samples=20):
    """loss() يعيد قيمة float64. params وgrads قاموسان بالمفاتيح نفسها."""
    for name, p in params.items():
        assert p.dtype == np.float64, f"{name}: استخدم float64 في الفحص"
        for i in rng.choice(p.size, min(samples, p.size), replace=False):
            idx = np.unravel_index(i, p.shape)
            old = p[idx]
            p[idx] = old + eps
            up = loss()
            p[idx] = old - eps
            down = loss()
            p[idx] = old
            num, ana = (up - down) / (2 * eps), grads[name][idx]
            err = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
            assert err < tol, f"{name}{idx}: عددي={num:.6g} تحليلي={ana:.6g} خطأ={err:.2g}"


def test_gradients_flow_from_the_plan_back_to_the_first_cue():
    rng = np.random.default_rng(1)
    p = net.init(rng, np.float64)
    p["plan_q"] *= 10  # البداية الصغيرة تجعل التدرّج أصغر من دقة الفرق العددي
    x = world.make(2, rng, 5).seen().astype(np.float64)
    cues = rng.normal(size=(4, 6, net.CUE))
    aim = [rng.normal(size=x.shape[:3] + (4,)) for _ in range(5)]
    used = (1, 4)  # الخسارة على خطوتين من خمس

    def run():
        m, tape = net.memory_forward(p, cues)
        qs, cache = net.plan_forward(p, x, m, 5)
        return sum(0.5 * ((qs[k] - aim[k]) ** 2).sum() for k in used), tape, qs, cache

    _, tape, qs, cache = run()
    grads, dm = net.plan_backward(p, cache, [qs[k] - aim[k] if k in used else None for k in range(5)])
    grads |= net.memory_backward(p, tape, dm)
    names = [k for k in p if k.startswith(("mem", "plan"))]
    assert set(names) == set(grads)
    grad_check(lambda: run()[0], {k: p[k] for k in names}, grads, rng)


@pytest.mark.parametrize(("name", "width"), [("habit", net.FEATURES * 25), ("meta", net.PLAN + net.SIGNALS)])
def test_gradients_of_the_small_nets(name, width):
    rng = np.random.default_rng(2)
    p = net.init(rng, np.float64)
    x = rng.normal(size=(7, width))
    loss = lambda: 0.5 * (net.mlp_forward(p, name, x)[0] ** 2).sum()
    out, cache = net.mlp_forward(p, name, x)
    grads = net.mlp_backward(p, name, cache, out)
    grad_check(loss, {k: p[k] for k in grads}, grads, rng)


def corridor() -> world.Worlds:
    """ممر: مفتاح، بداية، فراغ، صندوق."""
    grid = np.zeros((1, 1, 4, world.FEATURES), np.float32)
    grid[0, 0, 0, world.KEY] = grid[0, 0, 3, world.BOX] = 1
    return world.build(grid, np.array([0]))


def test_best_value_goes_back_for_the_key_first():
    q = world.solve(corridor())[0]
    # من الخانة 1 بلا مفتاح: يسار للمفتاح، ثم ثلاث خطوات للصندوق = 4 خطوات
    assert q[1].argmax() == 2 and np.isclose(q[1, 2], world.GAMMA**3)
    assert np.isclose(q[1, 3], world.GAMMA**5)
    assert q[4 + 2].argmax() == 3 and np.isclose(q[4 + 2, 3], 1)  # المفتاح معه


def test_solver_matches_what_really_happens():
    rng = np.random.default_rng(3)
    w = world.make(40, rng)
    q = world.solve(w)
    b = np.repeat(np.arange(40), 400)
    many = world.Worlds(*(getattr(w, f)[b] for f in w.__slots__))
    start = np.repeat([rng.choice(np.flatnonzero(v[:49])) for v in w.valid], 400)
    state, total, alive, factor = start.copy(), np.zeros(len(b)), np.ones(len(b), bool), 1.0
    for _ in range(80):
        action = q.argmax(-1)[b, state]
        state, reward, done = world.step(many, state, action, rng)
        total += factor * reward * alive
        alive &= ~done
        factor *= world.GAMMA
    lived = total.reshape(40, 400).mean(1)
    assert np.abs(lived - q.max(-1)[np.arange(40), start[::400]]).max() < 0.1


def test_a_small_batch_can_be_memorised():
    from pfc import train

    rng = np.random.default_rng(4)
    w = world.make(2, rng, 5)
    w = world.Worlds(*(getattr(w, f) if f != "survive" else np.ones_like(w.survive) for f in w.__slots__))
    heard = world.cues(w.goal, 4, rng)
    p = net.init(rng)
    shapes = {k: v.shape for k, v in p.items()}
    flat = train.Flat(shapes, np.concatenate([v.ravel() for v in p.values()]))
    grads = train.Flat(shapes, np.zeros_like(flat.buffer))
    adam, best = train.Adam(flat.buffer.size), world.solve(w)
    for _ in range(600):
        _, got = train.learn(flat.view, w, heard, 14, rng)
        for k, v in got.items():
            grads.view[k][...] = v
        adam.step(flat.buffer, grads.buffer, 3e-3)
    q = train.act_values(flat.view, w, heard, 14)
    assert np.abs(q - best)[w.valid].max() < 0.05  # وصل إلى الحل الأمثل من التجربة وحدها


@pytest.mark.parametrize("region", ["mem", "plan", "habit", "meta"])
def test_removing_a_silent_neuron_changes_nothing(region):
    from pfc import anatomy
    from pfc.cortex import confidence, thoughts

    rng = np.random.default_rng(5)
    p, w = net.init(rng, np.float64), world.make(3, rng)
    before = anatomy.neurons(p)
    for k in {"mem": ["plan_m", "mem_h"], "plan": ["plan_h", "plan_q"]}.get(region, [f"{region}_w2"]):
        rows = [2 + d * before["plan"] for d in range(5)] if k == "plan_h" else [2]
        p[k][rows] = 0  # لا أحد يسمع الخلية 2
    cut = anatomy.without(p, region, 2, np.full(before[region], 0.7))
    assert anatomy.neurons(cut) == before | {region: before[region] - 1}

    def outcome(p):
        m, _ = net.memory_forward(p, world.cues(w.goal, 5, np.random.default_rng(6)).astype(np.float64))
        for k, (q, inner) in enumerate(thoughts(p, w.seen(), np.repeat(m, 2, 0))):
            if k == 4:
                fast = net.mlp_forward(p, "habit", net.look_around(w.seen()))[0]
                sure = [] if region == "plan" else confidence(p, inner).ravel()  # تُدرَّب من جديد بعد تقليم المخطِّط
                return np.concatenate([q.ravel(), fast.ravel(), sure])

    np.testing.assert_allclose(outcome(p), outcome(cut), atol=1e-12)


def test_deciding_live_equals_the_exam_shortcut():
    """الامتحان يحسب كل الخانات دفعة واحدة، فيجب أن يطابق decide خانةً خانة."""
    from pfc.cortex import Prefrontal

    rng = np.random.default_rng(7)
    p, w = net.init(rng), world.make(30, rng)
    p["meta_b2"][:] = 2.8  # ثقة أولية قرب الحد، فيتوقف بعضهم مبكرًا
    p["meta_w2"] *= 20
    heard, cell = world.cues(w.goal, 6, rng), np.array([np.flatnonzero(v[:49])[0] for v in w.valid])
    both, alone = Prefrontal(p), []
    for t in range(6):
        both.hear(heard[:, t])
    together = both.decide(w.grid, np.zeros(30), cell)
    for i in range(30):
        c = Prefrontal(p)
        for t in range(6):
            c.hear(heard[i : i + 1, t])
        alone.append(c.decide(w.grid[i : i + 1], np.zeros(1), cell[i : i + 1]))
    assert len(set(together.thoughts)) > 1
    np.testing.assert_array_equal(together.thoughts, [d.thoughts[0] for d in alone])
    np.testing.assert_allclose(together.values, [d.values[0] for d in alone], atol=1e-4)


def test_new_neurons_are_born_silent():
    from pfc import anatomy

    rng = np.random.default_rng(8)
    p, w = net.init(rng, np.float64), world.make(3, rng)
    bigger, heard = anatomy.grow(p, 5, rng), world.cues(w.goal, 4, rng)
    assert anatomy.neurons(bigger)["plan"] == net.PLAN + 5
    np.testing.assert_allclose(anatomy.slow(bigger, w, heard)[0], anatomy.slow(p, w, heard)[0], atol=1e-12)
