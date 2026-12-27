"""يبني data/awareness.npz: لحظات عاشها جسد زبير في عالمه. يحتاج نسخة محلية من مستودع زبير.

    python build_awareness.py ../zubair

كل حياة على خريطة لم تتكرر. في نصف الحيوات يمشي الجسد بمنعكس بسيط، وفي نصفها بمخه هو (`motor.py`)، ومع
الاثنين قدر من العشوائية. وفي لحظات متفرقة نسأل الأسئلة. وفي نصف هذه اللحظات تتدخل يد خارجية، فيقع فعل غير
الذي أراده.

في الملف: before وafter بشكل (N, 273)، وaction (N,)، وy (N, 6) بأسماء y_names، وown هل مشى بمخه، وgroup رقم
الحياة: لكل رقم حياتان، واحدة من كل نوع، وتبقيان معًا في التدريب أو في الاختبار.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable
from functools import cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from awareness import ACTIONS, HORIZON, SENSES
from motor import Motor

DATA = Path(__file__).parent / "data"
MAPS, TICKS = 1400, 1500
OWN_FROM = 50_000  # أول خريطة يمشي فيها بمخه. لم تُستعمل في تعلّم الحركة ولا في امتحانها
ASK, ASK_WEAK = 0.015, 0.045  # نسأل أكثر حين يضعف الجسد: لحظات قرب النهاية نادرة
Y_NAMES = ("event", "east", "south", "need", "mine", "end")


def branch(world):
    """نسخة من العالم لنرى ماذا كان سيحدث لو. الأرض ثابتة فلا تُنسخ."""
    w = copy.copy(world)
    w.pos, w.body, w.stats = list(world.pos), dict(world.body), dict(world.stats)
    w.poison_timers, w.bush_timer = list(world.poison_timers), world.bush_timer.copy()
    w.novel, w.rng = copy.deepcopy(world.novel), copy.deepcopy(world.rng)
    w.events, w.voice_out, w.pending_sounds = [], [], []
    w._reset_caches()
    return w


def event_of(obs: dict) -> int:
    taste, touch = obs["taste"], obs["touch"]
    happened = (
        taste["sweet"],
        taste["bitter"],
        taste["water"],
        touch["prick"],
        touch["bump"],
        obs["proprio"]["moved"],
    )
    return next((i for i, h in enumerate(happened, 1) if h), 0)  # بترتيب awareness.EVENTS


def life(seed: int, walker: Callable[[dict], int] | None = None) -> tuple[np.ndarray, ...]:
    """حياة واحدة. `walker` من يختار الخطوات: من الحواس إلى رقم الفعل، والأصل منعكس بسيط."""
    from zubair.tools.world_probe import make_reflex
    from zubair.world import BODY_KEYS, World, body_deviations, to_vector
    from zubair.world.senses import DRIVE_WEIGHTS
    from zubair.world.world import SHELTER

    rng = np.random.default_rng(10**6 + seed)
    world, reflex = World(seed=seed), walker or make_reflex(seed)
    home = [int(v.min()) for v in np.nonzero(world.terrain == SHELTER)][::-1]  # (x, y)
    obs, chance = world.observe(), rng.choice([0.1, 0.3, 0.6, 1.0])
    seen, before, after, actions, ys, asked, ends = np.ones(7), [], [], [], [], [], []
    for t in range(TICKS + HORIZON):
        faints = world.stats["faints"]
        want = done = reflex(obs) if rng.random() > chance else int(rng.integers(len(ACTIONS)))
        ask = ASK_WEAK if world.body["integrity"] < 0.5 else ASK
        if t < TICKS and not world.collapsed and rng.random() < ask:
            could = [branch(world).step(a) for a in range(len(ACTIONS))]
            events, felt = np.array([event_of(o) for o in could]), [to_vector(o) for o in could]
            # نفضّل ما قلّ من الأحداث، وإلا امتلأت البيانات بـ«لا شيء»
            kinds = np.unique(events)
            kind = kinds[np.argmin(seen[kinds])] if rng.random() < 0.7 else rng.choice(kinds)
            seen[kind] += 1
            want = done = int(rng.choice(np.flatnonzero(events == kind)))
            # فعلٌ لا يُحسّ فرقُه عمّا أراده لا يمكن تمييزه، فلا يُسأل عنه
            other = [a for a in range(len(ACTIONS)) if np.abs(felt[a] - felt[want]).max() > 1e-3]
            if other and rng.random() < 0.5:
                done = int(rng.choice(other))
            before.append(to_vector(obs))
            obs = world.step(done)
            off = body_deviations(world.body)
            need = int(np.argmax([DRIVE_WEIGHTS[k] * off[k] ** 2 for k in BODY_KEYS]))
            after.append(to_vector(obs))
            actions.append(want)
            ys.append((kind, world.pos[0] - home[0], world.pos[1] - home[1], need, done == want))
            asked.append(t)
        else:
            obs = world.step(done)
        if world.stats["faints"] > faints:
            ends.append(t)
    ends = np.array(ends)
    end = [bool(((ends > t) & (ends <= t + HORIZON)).any()) for t in asked]
    n = len(asked)
    return (
        np.array(before, np.float16).reshape(n, SENSES),
        np.array(actions, np.int8),
        np.array(after, np.float16).reshape(n, SENSES),
        np.column_stack([np.array(ys).reshape(n, 5), end]).astype(np.int8),
        np.full(n, seed, np.int32),
    )


@cache
def own_walk() -> Callable[[dict], int]:
    from zubair.world import to_vector

    motor = Motor.load()
    return lambda obs: int(motor.decide(to_vector(obs)[None])[0])


def lesson(job: tuple[bool, int]) -> tuple[np.ndarray, ...]:
    own, i = job
    *moments, seeds = life(OWN_FROM + i, own_walk()) if own else life(i)
    return *moments, np.full_like(seeds, i), np.full(len(seeds), own)


def main() -> None:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python build_awareness.py <مجلد مستودع زبير>")
    sys.path.insert(0, sys.argv[1])
    with Pool() as pool:
        lives = pool.map(lesson, product((False, True), range(MAPS)), chunksize=4)
    before, action, after, y, group, own = (np.concatenate(v) for v in zip(*lives, strict=True))
    np.savez_compressed(
        DATA / "awareness.npz",
        before=before,
        action=action,
        after=after,
        y=y,
        y_names=np.array(Y_NAMES),
        group=group,
        own=own,
        source=np.array(
            f"عالم زبير: {len(y)} لحظة من {2 * MAPS} حياة، كل حياة على خريطة مختلفة، ونصفها يمشي فيه بمخه"
        ),
    )
    print(f"{len(y)} لحظة")
    for name, col in zip(Y_NAMES, y.T, strict=True):
        print(name, dict(zip(*(v.tolist() for v in np.unique(col, return_counts=True)), strict=True)))


if __name__ == "__main__":
    main()
