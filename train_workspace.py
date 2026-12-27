"""يعلّم مساحة العمل (workspace.py) أي اقتراح يستحق أن يفوز، ثم يمتحن المخ كله. يحتاج نسخة محلية من مستودع زبير.

    python train_workspace.py ../zubair childhood   أربعة أطفال معًا، نحو ربع ساعة. يحفظ weights/workspace.npz
    python train_workspace.py ../zubair exam        الامتحان، ويكتب weights/workspace.md

الجسد وعالمه ومقياسه من `train_motor.py`: لا مكافأة، بل راحة الجسد وحدها. والوعي والحركة والقشرة الجبهية محفوظة لا
تتغير هنا. المتعلَّم هو المنافسة: كم يريح كل حاجةٍ أن يفوز هذا الاقتراح الآن؟
"""

from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import train_motor as tm
import workspace as ws
from awareness import ACTIONS, NEEDS
from mind import BEAT, NOWHERE, Mind
from nafs import PARAMS, WEIGHTS, forward
from train import init

NURSERY = tm.NURSERY / "workspace"
CHILDREN, STEPS, BODIES, LIFE = 4, 12_000, 16, 3000
CELLS = 32
SPAN = 3  # العائد يُحسب على ثلاث منافسات ثم يُقدَّر الباقي
KEEP, BATCH, UPDATES, SYNC, LR = 1000, 64, 8, 400, 1e-3
HOLD = 10  # أطول ما يتمسك المستكشف بهدف واحد، بالمنافسات
DEV_MAPS = range(80_000, 80_048)

Params = dict[str, np.ndarray]


def learn_step(p: Params, x: np.ndarray, y: np.ndarray) -> Params:
    """تدرّج نصف مربع الخطأ، والخطأ مقصوص عند 1. x (B, X) معايَرة، وy (B, 7)."""
    h, out = forward(p, x)
    d = np.clip(out - y, -1, 1) / len(x)
    dh = (d @ p["w2"].T) * (1 - h * h)
    return {"skip": x.T @ d, "w1": x.T @ dh, "b1": dh.sum(0), "w2": h.T @ d, "b2": d.sum(0)}


class Adam:
    def __init__(self, p: Params) -> None:
        self.m, self.s = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
        self.t = 0

    def step(self, p: Params, grads: Params, rate: float) -> Params:
        self.t += 1
        out = dict(p)
        for k, g in grads.items():
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.s[k] = 0.999 * self.s[k] + 0.001 * g * g
            move = (self.m[k] / (1 - 0.9**self.t)) / (np.sqrt(self.s[k] / (1 - 0.999**self.t)) + 1e-8)
            out[k] = (p[k] - rate * move).astype(p[k].dtype)
        return out


class Diary:
    """ما عاشته الأجساد أخيرًا، ومنه تتعلم المنافسة."""

    def __init__(self, bodies: int, keep: int = KEEP) -> None:
        shape = (keep, bodies)
        self.x = np.zeros((*shape, ws.ROWS, len(ws.X_NAMES)), np.float16)
        self.there = np.zeros((*shape, ws.ROWS), bool)
        self.won = np.zeros(shape, np.int64)
        self.felt = np.zeros((*shape, len(NEEDS)), np.float32)  # مجموع الراحة حتى اللحظة المحفوظة التالية
        self.ended = np.zeros(shape, bool)
        self.count = 0

    def open(self, offers: np.ndarray, there: np.ndarray, won: np.ndarray) -> None:
        i = self.count % len(self.x)
        self.x[i], self.there[i], self.won[i], self.felt[i], self.ended[i] = offers, there, won, 0, False
        self.count += 1

    def feel(self, relief: np.ndarray, ended: np.ndarray, age: int) -> None:
        i = (self.count - 1) % len(self.x)
        self.felt[i] += tm.GAMMA**age * relief * ~self.ended[i][:, None]
        self.ended[i] |= ended

    def lesson(self, p: Params, slow: Params, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """دفعة: الفائز في لحظة، وما ناله الجسد بعدها ← (x معايَرة، y)."""
        keep, bodies = self.won.shape
        have = min(self.count, keep)
        k = (self.count - have + rng.integers(0, have - SPAN - 1, BATCH)) % keep
        b, rows = rng.integers(0, bodies, BATCH), np.arange(BATCH)
        span = (k[:, None] + np.arange(SPAN)) % keep
        alive = np.cumprod(np.column_stack([np.ones(BATCH), ~self.ended[span, b[:, None]]]), 1).astype(np.float32)
        fade = (tm.GAMMA ** (BEAT * np.arange(SPAN))).astype(np.float32)
        y = (self.felt[span, b[:, None]] * (fade * alive[:, :-1])[..., None]).sum(1)
        after = (k + SPAN) % keep
        x, there = self.x[after, b].astype(np.float32), self.there[after, b]
        # الشبكة تختار ونسختها الأبطأ تقدّر، حتى لا تصدّق تفاؤلها
        best = ws.compete(p, x, there)
        y = y + tm.GAMMA ** (BEAT * SPAN) * alive[:, -1:] * ws.worth(slow, x[rows, best])
        x = self.x[k, b, self.won[k, b]].astype(np.float32)
        return (x - p["x_mean"]) / p["x_std"], y.astype(np.float32)


class Curious:
    """المستكشف: يختار اقتراحًا بالحظ ويتمسك به حتى يبلغه، فتُعرف نهاية الطريق لا أوله فقط."""

    def __init__(self, bodies: int, rng: np.random.Generator) -> None:
        self.rng, self.left = rng, np.zeros(bodies, np.int64)
        self.goal = np.tile(NOWHERE, (bodies, 1))

    def pick(self, m, wise: np.ndarray, chance: float) -> np.ndarray:
        out = wise.copy()
        for b in range(len(wise)):
            if self.left[b] <= 0 and self.rng.random() < chance / 3:
                row = 0 if self.rng.random() < 0.3 else self.rng.choice(np.flatnonzero(m.there[b]))
                self.goal[b] = m.cell[b, row] if row else NOWHERE
                self.left[b] = HOLD if row else HOLD // 3
            if self.left[b] > 0:
                self.left[b] -= 1
                same = np.flatnonzero((m.cell[b] == self.goal[b]).all(1) & m.there[b])
                if (self.goal[b] == NOWHERE).all():
                    out[b] = 0
                elif len(same):
                    out[b] = same[-1]
                else:  # بلغه، أو لم يعد هناك
                    self.left[b] = 0
        return out


def born_weights(rng: np.random.Generator) -> Params:
    n = len(ws.X_NAMES)
    p = init(n, len(NEEDS), rng, cells=CELLS)
    return p | {"x_mean": np.zeros(n, np.float32), "x_std": np.ones(n, np.float32)}


def child(seed: int) -> tuple[float, str]:
    from zubair.world import World

    rng = np.random.default_rng(1000 + seed)
    p, next_map = born_weights(rng), 10_000_000 * (seed + 1)
    slow, adam, diary, curious = p, Adam({k: p[k] for k in PARAMS}), Diary(BODIES), Curious(BODIES, rng)
    worlds = [World(seed=next_map + b) for b in range(BODIES)]
    next_map, age = next_map + BODIES, np.arange(BODIES) * LIFE // BODIES
    mind, now, best, path = Mind(p, BODIES), tm.discomfort(worlds), np.inf, NURSERY / f"child{seed}.npz"
    for t in range(STEPS):
        senses = tm.sense(worlds)
        mind.sense(senses)
        if t % BEAT == 0:
            m = mind.gather(senses)
            won = curious.pick(m, ws.compete(p, m.offers, m.there), max(0.05, 1 - 2 * t / STEPS))
            diary.open(m.offers, m.there, won)
            mind.ignite(m, won)
        act = mind.act()
        slip = rng.random(BODIES) < tm.SLIP
        act = np.where(slip, rng.integers(0, len(ACTIONS), BODIES), act)
        before = tm.faints(worlds)
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
        then, now, age = now, tm.discomfort(worlds), age + 1
        fell = tm.faints(worlds) > before  # الصحو بعد الإغماء ليس من فعله
        for b in np.flatnonzero(age >= LIFE):
            worlds[b], age[b] = World(seed=next_map), 0
            next_map += 1
            mind.reborn(b)
        ended = fell | (age == 0)
        relief = np.where(ended[:, None], 0, then - now) * 10
        diary.feel(relief, ended, t % BEAT)
        mind.feel(relief, ended)
        now = tm.discomfort(worlds)
        if t == 400:
            rows = diary.x[: diary.count][diary.there[: diary.count]].astype(np.float32)
            p = p | {"x_mean": rows.mean(0), "x_std": rows.std(0) + 0.1}
            slow = p
        if t < 500 or t % BEAT:
            continue
        rate = LR * min(1, 2 * (1 - t / STEPS) + 0.02)
        for _ in range(UPDATES):
            p = adam.step(p, learn_step(p, *diary.lesson(p, slow, rng)), rate)
            if adam.t % SYNC == 0:
                slow = p
        mind.p = p
        if (t + BEAT) % (STEPS // 6) == 0 and t > STEPS // 2:
            if not all(np.isfinite(v).all() for v in p.values()):
                raise FloatingPointError("أوزان غير منتهية")
            d = live(p, DEV_MAPS, 1500)[0].mean()
            print(f"طفل {seed}، نبضة {t}: D {d:.3f}", flush=True)
            if d < best:
                best = d
                tm.save(path, **p, dev=np.float32(d))
    return float(best), path.name


def live(p: Params, maps, ticks: int, decide=None, slip: float = tm.SLIP) -> tuple[np.ndarray, list]:
    """المخ كله على كل خريطة. `decide` يبدّل طريقة القرار، لقياس مخ ناقص."""
    mind, last = Mind(p, len(maps)), None

    def walk(worlds, senses):
        nonlocal last
        now, faints = tm.discomfort(worlds), tm.faints(worlds)
        if last is not None:
            fell = faints > last[1]
            mind.feel(np.where(fell[:, None], 0, last[0] - now) * 10, fell)
        last = now, faints
        return (decide or Mind.decide)(mind, senses)

    return tm.live(walk, maps, ticks, slip)


# ————— الامتحان —————


def no_memory(mind: Mind, senses: np.ndarray) -> np.ndarray:
    """يُمحى الحُصين قبل كل منافسة: لا يتنافس إلا ما يراه الآن."""
    if mind.now % BEAT == 0:
        for b in range(len(senses)):
            mind.places.forget(b)
    return mind.decide(senses)


def straight(mind: Mind, senses: np.ndarray) -> np.ndarray:
    """بلا قشرة جبهية: يمشي نحو الهدف مباشرة، ولو كان أمامه جدار."""
    act = mind.decide(senses)
    off = mind.goal - mind.here
    east = np.abs(off[:, 0]) > np.abs(off[:, 1])
    toward = np.where(east, np.where(off[:, 0] > 0, 2, 4), np.where(off[:, 1] > 0, 3, 1))
    return np.where(mind.value != 0, toward, act)


def no_contest(mind: Mind, senses: np.ndarray) -> np.ndarray:
    """بلا منافسة: يفوز اقتراح بالحظ."""
    senses = np.asarray(senses, np.float32)
    mind.sense(senses)
    if mind.now % BEAT == 0:
        m = mind.gather(senses)
        luck = np.random.default_rng(mind.now).random(m.there.shape)
        mind.ignite(m, np.where(m.there, luck, -1).argmax(1))
    return mind.act()


def habit_only(mind: Mind, senses: np.ndarray) -> np.ndarray:
    """الحركة وحدها، كما كانت قبل هذا الوصل."""
    return mind.motor.decide(senses)


WHOLE, REFLEX = "المخ الواحد", "المنعكس المكتوب باليد"
EXAM_MAPS = range(110_000, 110_096)  # لم تُستعمل في تعلّم ولا في اختيار
MINDS = {
    WHOLE: None,
    "الحركة وحدها، قبل الوصل": habit_only,
    "المخ الواحد بلا ذاكرة مكان": no_memory,
    "المخ الواحد بلا قشرة جبهية": straight,
    "المخ الواحد بلا منافسة": no_contest,
}


def sit(job: tuple) -> dict[str, tuple[np.ndarray, list]]:
    from zubair.tools.world_probe import make_reflex

    maps, p = job
    reflex = [make_reflex(s) for s in maps]
    by_hand = lambda ws_, _: np.array([r(w.observe()) for r, w in zip(reflex, ws_, strict=True)])
    lives = {name: live(p, maps, LIFE, decide) for name, decide in MINDS.items()}
    return lives | {REFLEX: tm.live(by_hand, maps, LIFE, 0.0)}


def exam(pool, p: Params, maps) -> tuple[dict, dict]:
    halls = pool.map(sit, [(maps[i::12], p) for i in range(12)], 1)
    order = np.argsort([m for i in range(12) for m in maps[i::12]])
    d = {n: np.concatenate([h[n][0] for h in halls])[order] for n in halls[0]}
    return d, {n: [s for h in halls for s in h[n][1]] for n in d}


def table(d: dict, stats: dict) -> str:
    """الشرط المودع قبل الامتحان: كل نقص يضرّ الجسد، أي أن مجال 95% للفرق كله فوق الصفر."""

    def rate(name: str, key: str) -> float:
        return sum(s[key] for s in stats[name]) * 1e4 / sum(s["ticks"] for s in stats[name])

    lines = [
        "| من يحرّك الجسد | D | الوسيط | أسوأ عُشر | إغماء | أكل نافع | أكل سام | شرب | كم يزيد D، ومجال 95% | |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, v in d.items():
        cells = " | ".join(f"{rate(n, k):.1f}" for k in ("faints", "eats_red", "eats_purple", "drinks"))
        low, high = tm.spread(v - d[WHOLE])
        gap = f"{(v - d[WHOLE]).mean():+.3f} ({low:+.3f} إلى {high:+.3f}) | {'تحقق' if low > 0 else '**لم يتحقق**'}"
        shown = f"**{v.mean():.3f}** | {np.median(v):.3f} | {np.quantile(v, 0.9):.2f}"
        lines.append(f"| {n} | {shown} | {cells} | {' | ' if n == WHOLE else gap} |")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) != 3 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python train_workspace.py <مجلد مستودع زبير> childhood|exam")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    NURSERY.mkdir(parents=True, exist_ok=True)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        if sys.argv[2] == "childhood":
            grown = pool.map(child, range(CHILDREN), 1)
            d, name = min(grown)
            print(grown)
            p = tm.load(NURSERY / name)
            tm.save(
                WEIGHTS / "workspace.npz",
                **{k: p[k] for k in (*PARAMS, "x_mean", "x_std")},
                x_names=np.array(ws.X_NAMES),
                y_names=np.array([f"راحة: {n}" for n in NEEDS]),
                source=np.array(f"جسد زبير في عالمه: أفضل {CHILDREN} أطفال، عاش كل منهم {STEPS * BODIES} نبضة"),
            )
        else:
            p = tm.load(WEIGHTS / "workspace.npz")
            text = table(*exam(pool, {k: p[k] for k in (*PARAMS, "x_mean", "x_std")}, EXAM_MAPS))
            (WEIGHTS / "workspace.md").write_text(text + "\n", encoding="utf-8")
            print(text)


if __name__ == "__main__":
    main()
