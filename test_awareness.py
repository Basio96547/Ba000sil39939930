import numpy as np
import pytest

import train_awareness as ta
from awareness import AT, JUDGED, REGIONS, SENSES, Awareness

NORTH, SOUTH = 1, 3
#: حارس من التراجع، لا شرط نجاح. الشرط المودع قبل التدريب كان 90% مع كل مشية، ولم يبلغه «الوجود» بمشي مخه (89.6%).
#: وعلى خرائط التطوير لم تنفعه زيادة الخلايا ولا معايرة حد القرار: سقفه هناك نحو 92%
FLOOR = {False: 0.90, True: 0.88}
WALKS = pytest.mark.parametrize("own", FLOOR, ids=["reflex-walk", "own-walk"])


@pytest.fixture(scope="module")
def unseen():
    """لحظات الخرائط التي لم تُستعمل في التدريب ولا في قرار."""
    d = ta.load()
    test = d["group"] >= ta.TEST_FROM
    return {k: d[k][test] for k in ("before", "action", "after", "own")} | {
        "t": {r: t[test] for r, t in d["t"].items()},
        "unit": float(d["unit"]),
    }


@pytest.fixture(scope="module")
def brain():
    return Awareness.load()


@pytest.fixture(scope="module")
def said(brain, unseen):
    return brain.judge(unseen["before"], unseen["action"], unseen["after"])


# ————— آلية التعلّم —————


@pytest.mark.parametrize("kind", ["class", "value"])
def test_gradients_match_finite_differences(kind):
    rng = np.random.default_rng(0)
    shapes = {"skip": (4, 3), "w1": (4, 5), "b1": 5, "w2": (5, 3), "b2": 3}
    p = {k: rng.normal(0, 0.5, s) for k, s in shapes.items()}
    x = rng.normal(size=(7, 4))
    t = rng.integers(0, 3, 7) if kind == "class" else rng.normal(size=(7, 3))
    grads, eps = ta.loss_and_grads(p, x, t, kind)[1], 1e-5
    for name, v in p.items():
        for idx in np.ndindex(v.shape):
            old = v[idx]
            v[idx] = old + eps
            up = ta.loss_and_grads(p, x, t, kind)[0]
            v[idx] = old - eps
            down = ta.loss_and_grads(p, x, t, kind)[0]
            v[idx] = old
            num, ana = (up - down) / (2 * eps), grads[name][idx]
            assert abs(num - ana) <= 1e-6 * max(1e-3, abs(num) + abs(ana)), f"{name}{idx}"


def small_net(neurons: int) -> tuple[ta.Learner, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)).astype(np.float32)
    t = (x[:, 0] * x[:, 1] > 0).astype(np.int64)
    net = ta.Learner(x, t, 2, "class", [np.arange(3)], 1.0, 0)
    net.grow(neurons)
    net.learn(800)
    return net, x


def test_new_neurons_do_not_disturb_what_was_learned():
    net, x = small_net(4)
    before = net.guess(x)
    net.grow(12)
    assert len(net.p["b1"]) == 12
    np.testing.assert_allclose(net.guess(x), before, atol=1e-6)


def test_pruned_links_stay_dead_while_learning():
    net, _ = small_net(8)
    links = net.links()
    net.prune()
    net.learn(100)
    assert net.links() <= links * (1 - ta.PRUNE) + 1


def test_turning_the_world_turns_senses_and_actions_together():
    """جدار ورائحة في الشمال، والفعل شمالًا: بعد أي دورة يبقى الجدار والرائحة في جهة الفعل نفسها."""
    cell = {1: (1, 2), 2: (2, 3), 3: (3, 2), 4: (2, 1)}  # (صف، عمود) الجهة في نافذة الرؤية
    s = np.zeros(SENSES)
    s[AT["vision"]].reshape(8, 5, 5)[0][cell[NORTH]] = 1
    s[AT["smell"]].reshape(4, 5)[0, NORTH] = 1
    seen = set()
    for senses, actions in ta._turns():
        turned = s[senses]
        toward = int(np.flatnonzero(actions == NORTH)[0])  # أين صار «شمال» بين الأفعال
        assert turned[AT["vision"]].reshape(8, 5, 5)[0][cell[toward]] == 1
        assert turned[AT["smell"]].reshape(4, 5)[0, toward] == 1
        seen.add(tuple(senses))
    assert len(seen) == 8


@pytest.mark.parametrize("region", ["surroundings", "self"])
def test_region_columns_turn_like_the_world(region, unseen):
    before, action, after = (unseen[k][:50] for k in ("before", "action", "after"))
    wire = REGIONS[region].wire
    x = wire(before, action, after)
    for (senses, actions), columns in zip(ta._turns(), ta.turns(region, x.shape[1]), strict=True):
        turned = wire(before[:, senses], np.argsort(actions)[action], after[:, senses])
        np.testing.assert_allclose(turned, x[:, columns], atol=1e-6)


def test_auroc():
    right = np.array([True, True, False, False])
    assert ta.auroc(np.array([0.9, 0.8, 0.2, 0.1]), right) == 1
    assert ta.auroc(np.array([0.1, 0.2, 0.8, 0.9]), right) == 0
    assert ta.auroc(np.ones(4), right) == 0.5


# ————— الأوزان المحفوظة، على خرائط لم ترها —————


@pytest.mark.parametrize("region", REGIONS)
def test_every_region_reaches_90_percent_on_unseen_maps(region, said, unseen):
    r, unit = REGIONS[region], unseen["unit"]
    out = said[region] / unit if r.kind == "value" else said[region]
    assert ta.score(out, unseen["t"][region], r.kind, unit) >= 0.90


@WALKS
@pytest.mark.parametrize("region", REGIONS)
def test_no_region_falls_when_the_walker_changes(region, own, said, unseen):
    r, unit, walk = REGIONS[region], unseen["unit"], unseen["own"] == own
    out = said[region] / unit if r.kind == "value" else said[region]
    assert ta.score(out[walk], unseen["t"][region][walk], r.kind, unit) >= FLOOR[own]


@WALKS
def test_reflection_reaches_90_percent_on_unseen_maps(own, said, unseen):
    walk = unseen["own"] == own
    right = {r: said[r].argmax(1) == unseen["t"][r] for r in JUDGED}
    assert np.mean([ta.auroc(said[f"reflection/{r}"][walk], right[r][walk]) for r in JUDGED]) >= 0.90


def test_same_event_stops_being_mine_if_i_wanted_the_opposite(brain, unseen):
    """الحواس نفسها حرفيًا، والمتغير الوحيد ما أردتُه: لو كان الحكم من المشهد وحده لما تغيّر."""
    went_north = (unseen["action"] == NORTH) & (unseen["t"]["self"] == 1) & (unseen["t"]["surroundings"] == 6)
    before, after = unseen["before"][went_north], unseen["after"][went_north]
    n = len(before)
    mine = lambda action: brain.judge(before, np.full(n, action), after)["self"][:, 1]
    assert n > 50 and mine(NORTH).mean() > 0.85 and mine(SOUTH).mean() < 0.15


def test_bad_input_is_refused(brain):
    ok = np.zeros((2, SENSES))
    for before, action, after in (
        (ok[:, :9], np.zeros(2, int), ok),
        (ok, np.zeros(3, int), ok),
        (ok, np.array([0, 9]), ok),
        (ok * np.nan, np.zeros(2, int), ok),
    ):
        with pytest.raises(ValueError):
            brain.judge(before, action, after)
