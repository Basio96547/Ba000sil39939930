"""مساحة العمل والمخ الواحد: الذاكرة، والاقتراحات، والطريق، والقرار."""

from pathlib import Path

import numpy as np
import pytest

import train_motor as tm
import train_workspace as tw
import workspace as ws
from awareness import AT, SENSES
from mind import NOWHERE, Mind
from nafs import PARAMS
from pfc.cortex import Prefrontal

ZUBAIR = Path(__file__).parent.parent / "zubair"
needs_zubair = pytest.mark.skipif(
    not (ZUBAIR / "zubair" / "world").is_dir(), reason="يحتاج مستودع زبير بجوار هذا المستودع"
)


def look(channel=None, y=2, x=2, value=1.0, mask=1.0):
    """حواس جسد واحد يرى أرضًا خالية، وفي خانة منها شيء."""
    senses = np.zeros((1, SENSES), np.float32)
    senses[:, AT["vision_mask"]] = mask
    if channel is not None:
        for c in np.atleast_1d(channel):
            senses[0, AT["vision"].start + c * 25 + y * 5 + x] = value
    return senses


def offers(places, here, last=NOWHERE):
    here = np.array([here])
    return ws.offers(places, look(), here, 10, np.ones((1, 7)), np.zeros(1), np.array([last]), np.ones(1))


def test_a_place_is_remembered_from_one_look():
    places = ws.Places(1)
    assert places.see(look(ws.WATER, y=0, x=4), np.array([[3, 1]]), 5)[0]  # أرض جديدة
    assert places.what[0, ws.REACH - 1, ws.REACH + 5, ws.WATER] == 1  # شرقًا 3+2، وجنوبًا 1−2
    assert places.when[0].max() == 5 and (places.when[0] >= 0).sum() == 25
    assert not places.see(look(), np.array([[3, 1]]), 6)[0]


def test_what_is_not_seen_is_not_written():
    places = ws.Places(1)
    places.see(look(mask=0), np.array([[0, 0]]), 1)
    assert (places.when == -1).all()


def test_darkness_does_not_erase_a_known_colour():
    places, here = ws.Places(1), np.array([[0, 0]])
    at = (0, ws.REACH, ws.REACH)
    places.see(look([ws.BUSH, ws.RED]), here, 1)
    places.see(look([ws.BUSH, ws.RED, ws.PURPLE], value=0.5), here, 2)
    np.testing.assert_array_equal(places.what[at][[ws.RED, ws.PURPLE]], [1, 0])
    # ومن لم يره في الضوء لا يخمّن لونه
    fresh = ws.Places(1)
    fresh.see(look([ws.BUSH, ws.RED, ws.PURPLE], value=0.5), here, 2)
    np.testing.assert_array_equal(fresh.colour[at], [0, 0])


def test_every_remembered_thing_and_the_edge_of_the_known_compete():
    places = ws.Places(1)
    places.see(look(ws.WATER, y=0, x=4), np.array([[0, 0]]), 1)
    x, cell, there = offers(places, [0, 0])
    assert there[0, 0] and x[0, 0, 0] == 1  # العادة دائمًا
    water = [i for i in np.flatnonzero(there[0]) if tuple(cell[0, i]) == (2, -2)]
    assert len(water) == 1 and x[0, water[0], ws.COL["فيه"].start] == 1
    edge = x[0, there[0], ws.COL["النوع"].start + 1] == 1
    assert edge.sum() == 20 - 2  # محيط 5×5 كله، إلا خانتين لا يجاورهما مما رآه غير الماء
    assert not x[0, ~there[0]].any()


def test_what_is_reached_no_longer_competes():
    places = ws.Places(1)
    places.see(look(ws.WATER, y=2, x=3), np.array([[0, 0]]), 1)
    cells = lambda here: {tuple(c) for c in offers(places, here)[1][0][offers(places, here)[2][0]]}
    assert (1, 0) not in cells([0, 0])  # الماء بجانبه
    assert (1, 0) in cells([-1, 0])


def test_the_prefrontal_cortex_walks_around_a_remembered_wall():
    places = ws.Places(1)
    for y in range(-1, 2):  # جدار طوله ثلاث خانات بينه وبين الهدف
        places.what[0, ws.REACH + y, ws.REACH + 1, ws.WALL] = 1
    places.when[0, ws.REACH - 3 : ws.REACH + 4, ws.REACH - 3 : ws.REACH + 5] = 1
    route, here, goal = ws.Route(Prefrontal.load(), 1), np.array([[0, 0]]), np.array([[3, 0]])
    route.plan(places, np.array([0]), here, goal)
    moves = {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}
    for step in range(12):
        if (here == goal).all():
            break
        here = here + np.array(moves[int(route.step(np.array([0]), here)[0][0])])
        assert places.what[0, here[0, 1] + ws.REACH, here[0, 0] + ws.REACH, ws.WALL] == 0
    assert (here == goal).all() and step == 7  # أقصر طريق حوله


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    shapes = {"skip": (4, 3), "w1": (4, 6), "b1": 6, "w2": (6, 3), "b2": 3}
    p, x = {k: rng.normal(0, 0.5, s) for k, s in shapes.items()}, rng.normal(size=(5, 4))
    y = tm.forward(p, x)[1] + rng.uniform(-0.9, 0.9, (5, 3))
    grads = tw.learn_step(p, x, y)
    loss = lambda: ((tm.forward(p, x)[1] - y) ** 2).sum() / 2 / len(x)
    for name, v in p.items():
        for idx in np.ndindex(v.shape):
            old = v[idx]
            v[idx] = old + 1e-5
            up = loss()
            v[idx] = old - 1e-5
            down = loss()
            v[idx] = old
            assert abs((up - down) / 2e-5 - grads[name][idx]) <= 1e-6 * max(1e-3, abs(grads[name][idx]))


def test_competition_learns_which_offer_brings_relief():
    """يومية مصنوعة: اقتراح من اثنين يريح دائمًا. بعد التعلم يفوز هو."""
    rng = np.random.default_rng(0)
    p = tw.born_weights(rng)
    diary, adam = tw.Diary(2, keep=200), tw.Adam({k: p[k] for k in PARAMS})
    x, there = np.zeros((2, ws.ROWS, len(ws.X_NAMES))), np.zeros((2, ws.ROWS), bool)
    x[:, 0, 0], x[:, 1, 2], there[:, :2] = 1, 1, True
    for _ in range(200):
        won = rng.integers(0, 2, 2)
        diary.open(x, there, won)
        diary.feel((won * 0.5)[:, None] * np.eye(7)[[1, 1]], np.zeros(2, bool), 0)
    for _ in range(400):
        p = adam.step(p, tw.learn_step(p, *diary.lesson(p, p, rng)), 1e-3)
    assert (ws.compete(p, x.astype(np.float32), there) == 1).all()


@needs_zubair
def test_the_whole_mind_lives_better_than_its_habit_alone():
    import sys

    sys.path.insert(0, str(ZUBAIR.resolve()))
    p, maps = tm.load(tw.WEIGHTS / "workspace.npz"), range(120_000, 120_012)
    whole, alone = (tw.live(p, maps, 1200, decide)[0].mean() for decide in (None, tw.habit_only))
    assert whole < alone


@needs_zubair
def test_the_body_always_knows_where_home_is():
    import sys

    sys.path.insert(0, str(ZUBAIR.resolve()))
    from zubair.world import World

    worlds, mind = [World(seed=s) for s in range(120_100, 120_104)], Mind.load(4)
    for _ in range(200):
        act = mind.decide(tm.sense(worlds))
        for w, h in zip(worlds, mind.here, strict=True):
            y, x = np.nonzero(w.terrain == 4)
            assert list(h) == [w.pos[0] - x.min(), w.pos[1] - y.min()]
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
