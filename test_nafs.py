import numpy as np
import pytest

import build_data
import train
from nafs import AXES, EMOTIONS, WEIGHTS, Event, Nafs, Net, Person

SAD, FEAR, TENSE = (EMOTIONS.index(e) for e in ("حزن", "خوف", "توتر"))


def after(event: Event, person: Person | None = None) -> tuple[dict, np.ndarray]:
    n = Nafs(person or Person())
    return n.live(event), n.state - n.baseline


# ————— آلية التعلّم —————


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    p = {k: v + rng.normal(0, 0.3, v.shape) for k, v in train.init(4, 3, rng, np.float64, cells=6).items()}
    x, y = rng.normal(size=(7, 4)), rng.normal(size=(7, 3))
    grads, eps = train.loss_and_grads(p, x, y, 0.03)[1], 1e-5
    for name, v in p.items():
        for i in rng.choice(v.size, min(20, v.size), replace=False):
            idx = np.unravel_index(i, v.shape)
            old = v[idx]
            v[idx] = old + eps
            up = train.loss_and_grads(p, x, y, 0.03)[0]
            v[idx] = old - eps
            down = train.loss_and_grads(p, x, y, 0.03)[0]
            v[idx] = old
            num, ana = (up - down) / (2 * eps), grads[name][idx]
            assert abs(num - ana) <= 1e-6 * max(1e-3, abs(num) + abs(ana)), f"{name}{idx}"


def test_a_group_never_splits_between_folds():
    group = np.repeat(np.arange(23), 5)
    fold = train.held_out(group, 5, np.random.default_rng(0))
    assert all(len(set(fold[group == g])) == 1 for g in range(23))
    assert set(fold) == set(range(5))


def test_fit_learns_a_curve_a_line_cannot():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (1500, 2)).astype(np.float32)
    y = x[:, :1] * x[:, 1:]
    names = {"x_names": np.array(["a", "b"]), "y_names": np.array(["c"]), "source": np.array("اختبار")}
    net = Net(train.fit(x[:1200], y[:1200], np.arange(1200), 0.0, rng) | names)
    assert train.r2(y[1200:], net.predict(x[1200:])).mean() > 0.95
    assert train.r2(y[1200:], train.linear(x[:1200], y[:1200], x[1200:])).mean() < 0.1


def test_growing_and_pruning_keep_what_was_learned():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 4))
    p = {k: v + rng.normal(0, 1, v.shape) for k, v in train.init(4, 3, rng, np.float64, cells=5).items()}
    out = train.forward(p, x)[1]
    np.testing.assert_allclose(train.forward(train.grow(p, 9, rng), x)[1], out)

    p["w1"][:, 0], p["w2"][1] = 0, 0  # خلية بلا مدخل، وخلية بلا مخرج: لا تفيدان
    p["skip"][0, 0] = 1e-9
    before, train.CUT = train.CUT, 1e-6  # يقطع أضعف وصلة وحدها
    try:
        smaller = train.prune(p)
    finally:
        train.CUT = before
    assert len(smaller["b1"]) == 3 and smaller["skip"][0, 0] == 0
    np.testing.assert_allclose(train.forward(smaller, x)[1], train.forward(p, x)[1], atol=1e-7)


def test_cells_grow_only_where_needed():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (1500, 2)).astype(np.float32)
    noise = rng.normal(0, 0.5, (1500, 1)).astype(np.float32)
    cells = lambda y: len(train.fit(x, y, np.arange(1500), 0.0, np.random.default_rng(0))["b1"])
    assert cells(x[:, :1] + noise) == 0, "علاقة خطية: لا تحتاج خلايا"
    assert cells(x[:, :1] * x[:, 1:]) >= 2, "علاقة منحنية: تحتاجها"


def test_average_r2_rewards_the_mean_not_the_individual():
    rng = np.random.default_rng(0)
    known = rng.normal(size=(5000, 1))
    y = known + rng.normal(0, 1.5, (5000, 1))  # ما يخص كل فرد ولا يعرفه النموذج
    assert train.r2(y, known)[0] < 0.4 and train.average_r2(y, known)[0] > 0.95
    assert train.average_r2(y, rng.normal(size=(5000, 1)))[0] < 0, "تخمين عشوائي لا يرتفع بالجمع"
    assert train.average_r2(y, 3 * known)[0] < 0.5, "الاتجاه وحده لا يكفي، والمقدار يُحاسَب"


# ————— الملفات —————


@pytest.mark.parametrize("axis", AXES)
def test_weights_match_their_data(axis):
    net = Net.load(WEIGHTS / f"{axis}.npz")
    with np.load(train.DATA / f"{axis}.npz", allow_pickle=False) as f:
        assert net.x_names == tuple(f["x_names"]) and net.y_names == tuple(f["y_names"])
        assert net.source == str(f["source"])
        assert np.isfinite(net.predict(f["x"])).all()
    assert net.source.startswith("قواعد" if axis in build_data.RULES else "بشر")


@pytest.mark.parametrize("axis", build_data.RULES)
def test_rule_targets_stay_in_unit_range(axis):
    with np.load(train.DATA / f"{axis}.npz", allow_pickle=False) as f:
        assert f["y"].min() >= 0 and f["y"].max() <= 1


# ————— مراكز المشاعر: المشترك بين الإنسان والحيوان —————


def test_brain_net_finds_the_centre_in_unseen_humans_and_animals():
    with np.load(WEIGHTS / "brain.npz", allow_pickle=False) as f:
        for kind in ("human", "animal"):
            hits = f[f"hits_{kind}"]
            assert np.trace(hits) / hits.sum() >= 0.9, f"{kind}: {hits.tolist()}"


def test_brain_data_keeps_species_and_centres_straight():
    with np.load(train.DATA / "brain.npz", allow_pickle=False) as f:
        x, y, group, animal = f["x"], f["y"], f["group"], f["animal"]
        genes, centres = list(f["x_names"]), [n.split(":")[0] for n in f["y_names"]]
    assert (y.sum(1) == 1).all() and all(build_data.EMOTION_GENES.fullmatch(g) for g in genes)
    assert not set(group[animal]) & set(group[~animal])
    # حقائق تشريحية معروفة لم تُستعمل في البناء: الأوكسيتوسين والأوركسين يُصنعان في الوطاء
    for gene in ("OXT", "HCRT"):
        for kind in (animal, ~animal):
            level = [x[kind & (y[:, c] == 1), genes.index(gene)].mean() for c in range(len(centres))]
            assert centres[int(np.argmax(level))] == "الوطاء", gene


# ————— النفس كاملة: اتجاهات من الدراسة —————


def test_loss_hurts_and_joy_lifts():
    assert after(Event(loss=1))[1][SAD] > 0.3
    assert after(Event(pleasant=1))[1][0] > 0.2
    assert after(Event(threat=1))[1][TENSE] > 0.2


def test_rigid_belief_makes_the_same_criticism_hurt_more():
    e = Event(criticism=0.8)
    assert (
        after(e, Person(negative_belief=0.9))[1][SAD] > after(e, Person(negative_belief=0.0))[1][SAD] + 0.05
    )


def test_past_pain_reads_threat_into_ambiguity_only_when_reminded():
    hurt = Person(past_pain=0.9)
    threat = lambda reminder: after(Event(ambiguity=0.8, reminder=reminder, support=0.1), hurt)[0]
    assert threat(0.9)["تهديد مُدرَك"] > threat(0.0)["تهديد مُدرَك"] + 0.2


def test_support_softens_and_lost_sleep_undoes_it():
    sad = lambda **k: after(Event(loss=1, **k))[1][SAD]
    assert sad(support=1.0, reappraisal=1.0) < sad(support=0.0, reappraisal=0.0)
    assert sad(support=1.0, reappraisal=1.0) < sad(support=1.0, reappraisal=1.0, sleep_loss=1.0)


def test_suppression_hides_without_removing():
    open_, hidden = (after(Event(loss=1, suppression=s)) for s in (0.0, 1.0))
    assert hidden[0]["الظاهر للناس"] < 0.1 < open_[0]["الظاهر للناس"]
    assert hidden[1][SAD] == pytest.approx(open_[1][SAD], abs=0.05)


def test_rigid_defence_costs_tension_later():
    def later(rigidity):
        n = Nafs(Person(defence_rigidity=rigidity))
        n.live(Event(criticism=0.9))
        n.rest(2)
        return n.state[TENSE]

    assert later(1.0) > later(0.0) + 0.1


def test_neuroticism_raises_usual_anxiety_and_low_mood():
    high, low = Nafs(Person(neuroticism=1.5)).baseline, Nafs(Person(neuroticism=-1.5)).baseline
    assert high[FEAR] > low[FEAR] + 0.5 and high[SAD] > low[SAD] + 0.5


def test_time_heals_back_to_usual_even_after_a_long_ordeal():
    n = Nafs(Person(neuroticism=1.0))
    for _ in range(50):
        n.live(Event(loss=1, threat=1, criticism=1, sleep_loss=1, support=0, reappraisal=0))
    assert np.abs(n.state).max() < 4, "الحال لا تنفجر مهما تكرر الحدث"
    worst = np.abs(n.state - n.baseline).max()
    for _ in range(20):
        n.rest(3)
    assert np.abs(n.state - n.baseline).max() < 0.05 < worst


def test_usual_state_is_a_fixed_point():
    n = Nafs(Person(neuroticism=1.0))
    n.rest(2)
    np.testing.assert_allclose(n.state, n.baseline, atol=1e-5)


def test_output_is_numbers_only():
    n = Nafs()
    for out in (n.live(Event(loss=0.5)), n.rest(1)):
        assert all(type(v) is float for v in out.values())


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        Nafs(Person(past_pain=2))
    n = Nafs()
    with pytest.raises(ValueError):
        n.live(Event(loss=float("nan")))
    with pytest.raises(ValueError):
        n.rest(24)
    with pytest.raises(ValueError):
        n.nets["defence"].predict(np.zeros((1, 9)))
