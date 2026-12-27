"""تدريب القشرة الجبهية من نتائج أفعالها: python -m pfc.train

1. النمو: تولد بخلايا أكثر من الحاجة. من كل مكان في كل متاهة تُجرَّب الأفعال الأربعة، ثم تُكمل الشبكة
   بسياستها هي بضع خطوات، وتتعلم مما حدث فعلًا. لا يُعطى لها الحل الأمثل أبدًا.
2. التقليم: تُزال كل خلية لا يتغير السلوك بغيابها (`pfc/anatomy.py`). وإن لم يستغنِ المخطِّط عن شيء
   تولد فيه خلايا جديدة ويُعاد التدريب. ثم تقليم أخير وتدريب قصير ليثبت.
3. المراقبة: تُجمَّد الشبكة الأولى، وتتعلم الثانية أن تتنبأ من نشاطها وحده: لو أطلتُ التفكير، هل كنت
   سأبقى على هذا الاختيار؟ وهل كان تقديري للعواقب سيتغير؟ ثم تُقلَّم بالقانون نفسه.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # التوازي بين العمليات، لا داخل المصفوفة

import numpy as np

from pfc import anatomy, net, world
from pfc.cortex import WEIGHTS, confidence, thoughts

WORKERS, WORLDS = 4, 16  # 64 متاهة في كل تحديث
STEPS, LR = 8000, 2e-3
GROWTH, GROW_STEPS, GROW_LR = 24, 5000, 1.5e-3  # خلايا تُضاف إلى المخطِّط إن لم يستغنِ عن شيء
SETTLE_STEPS, SETTLE_LR = 2500, 5e-4  # بعد التقليم الأخير
ALLOWED = 0.02  # أكبر انحراف متوسط يُسمح للتقليم أن يُحدثه في تقديراته
LIVED, LIVES = 10, 4  # كم خطوة يعيشها فعلًا قبل أن يعتمد على تقديره، وكم مرة يعيد كل تجربة
THOUGHTS = (14, 41)
MEMORY_SPAN = 20  # أطول انتظار في التدريب
HABIT_GAMMA = 0.5  # قصر نظر المسار الاندفاعي
SEED = 1000  # بذور التطوير ≥ 100، وبذور الامتحان 0–4 لا تُستعمل هنا
META_BATCHES, META_STEPS, META_LR, LONG_THOUGHT = 160, 6000, 3e-3, 40
SETTLED = 0.05  # تقدير «مستقر»: لا يبتعد أي فعل عن قيمته النهائية أكثر من هذا، والهدف = 1


class Flat:
    """كل المعاملات في متجه واحد، وكل معامل نافذة عليه، فتتشاركها العمليات بلا نسخ."""

    def __init__(self, shapes: dict[str, tuple[int, ...]], buffer: np.ndarray) -> None:
        self.buffer, self.view, i = buffer, {}, 0
        for k, shape in shapes.items():
            size = int(np.prod(shape))
            self.view[k] = buffer[i : i + size].reshape(shape)
            i += size
        assert i == buffer.size


class Adam:
    def __init__(self, size: int) -> None:
        self.m, self.s, self.t = np.zeros(size, np.float32), np.zeros(size, np.float32), 0

    def step(self, p: np.ndarray, g: np.ndarray, lr: float) -> None:
        self.t += 1
        self.m += 0.1 * (g - self.m)
        self.s += 0.001 * (g * g - self.s)
        p -= lr * (self.m / (1 - 0.9**self.t)) / (np.sqrt(self.s / (1 - 0.999**self.t)) + 1e-8)
        if not np.isfinite(p).all():
            raise FloatingPointError(f"وزن غير منتهٍ عند الخطوة {self.t}")


def live(w: world.Worlds, q: np.ndarray, steps: int, rng: np.random.Generator):
    """من كل حالة وبكل فعل: جرّب، ثم أكمل بسياستك ← (العائد، أول مكافأة، الحالة بعدها، هل انتهت)."""
    b, s, _ = q.shape
    best, choice = np.clip(q.max(-1), 0, 1), q.argmax(-1)
    state = np.broadcast_to(np.arange(s)[None, :, None], q.shape)
    action = np.broadcast_to(np.arange(4), q.shape)
    row = np.arange(b)[:, None, None]
    total, alive, factor, first = np.zeros(q.shape, np.float32), np.ones(q.shape, bool), 1.0, None
    for _ in range(steps):
        state, reward, done = world.step(w, state, action, rng)
        total += factor * reward * alive
        first = first or (reward, state, done)
        alive = alive & ~done
        factor *= world.GAMMA
        action = choice[row, state]
    return total + factor * alive * best[row, state], first


def gradients(p: net.Params, rng: np.random.Generator, thoughts: int, worlds: int = WORLDS):
    """دفعة واحدة من التجربة ← (الخسارة، التدرّجات)."""
    w = world.make(worlds, rng)
    heard = world.cues(w.goal, int(rng.integers(1, MEMORY_SPAN + 1)), rng)
    return learn(p, w, heard, thoughts, rng)


def learn(p: net.Params, w: world.Worlds, heard: np.ndarray, thoughts: int, rng: np.random.Generator):
    x, n = w.seen(), len(w.goal)
    m, tape = net.memory_forward(p, heard)
    qs, cache = net.plan_forward(p, x, np.repeat(m, 2, 0), thoughts)
    flat = (n, -1, 4)  # بلا مفتاح ثم به = الحالات S
    lives = [live(w, qs[-1].reshape(flat), LIVED, rng) for _ in range(LIVES)]
    target, (reward, after, done) = np.mean([t for t, _ in lives], 0), lives[0][1]
    # ضجيج العائد يكبر مع القيمة، فالخطأ يُقاس نسبةً إليها: وإلا ضاعت الفروق الصغيرة في الأهداف البعيدة
    mask = w.valid / (0.2 + np.clip(qs[-1].reshape(flat).max(-1), 0, 1)) ** 2
    mask = (mask / (4 * mask.sum())).astype(np.float32)[..., None]

    share = np.arange(1, thoughts + 1, dtype=np.float32) ** 2  # آخر التفكير أهم من أوله
    share /= share.sum()
    dqs = [c * mask * (q.reshape(flat) - target) for c, q in zip(share, qs, strict=True)]
    loss = float((mask * (qs[-1].reshape(flat) - target) ** 2).sum())
    grads, dm = net.plan_backward(p, cache, [d.reshape(qs[0].shape) for d in dqs])
    grads |= net.memory_backward(p, tape, dm[::2] + dm[1::2])

    h, saved = net.mlp_forward(p, "habit", net.look_around(x))
    h = h.reshape(flat)
    soon = h.max(-1)[np.arange(n)[:, None, None], after]
    d = mask * (h - reward - HABIT_GAMMA * ~done * soon)
    return loss, grads | net.mlp_backward(p, "habit", saved, d.reshape(-1, 4))


def worker(rank: int, seed: int, shapes, shared, grads, losses, thoughts, start, finish) -> None:
    p = Flat(shapes, np.frombuffer(shared, np.float32)).view
    size = sum(v.size for v in p.values())
    g = Flat(shapes, np.frombuffer(grads, np.float32)[rank * size : (rank + 1) * size]).view
    rng = np.random.default_rng([seed, rank])
    while True:
        start.wait()
        if thoughts.value == 0:
            return
        losses[rank], got = gradients(p, rng, thoughts.value)
        for k, v in got.items():
            g[k][...] = v
        finish.wait()


def act_values(p: net.Params, w: world.Worlds, heard: np.ndarray, thoughts: int) -> np.ndarray:
    m, _ = net.memory_forward(p, heard)
    e = net.plan_input(p, w.seen(), np.repeat(m, 2, 0))
    h = np.zeros(e.shape[:3] + (p["plan_q"].shape[0],), np.float32)
    for _ in range(thoughts):
        h, _ = net.think(p, e, h)
    return net.values(p, h).reshape(len(w.goal), -1, 4)


def train_planner(begin: net.Params, steps: int, lr: float, seed: int = SEED) -> net.Params:
    shapes = {k: v.shape for k, v in begin.items()}
    size = sum(v.size for v in begin.values())
    ctx = mp.get_context("fork")
    shared, grads = ctx.RawArray("f", size), ctx.RawArray("f", size * WORKERS)
    losses, thoughts = ctx.RawArray("d", WORKERS), ctx.RawValue("i", 0)
    start, finish = ctx.Barrier(WORKERS + 1), ctx.Barrier(WORKERS + 1)
    flat = np.frombuffer(shared, np.float32)
    for k, v in Flat(shapes, flat).view.items():
        v[...] = begin[k]
    args = (shapes, shared, grads, losses, thoughts, start, finish)
    team = [ctx.Process(target=worker, args=(r, seed, *args), daemon=True) for r in range(WORKERS)]
    for t in team:
        t.start()

    rng = np.random.default_rng(seed + 1)
    dev = world.make(200, np.random.default_rng(100))
    dev_heard, dev_best = world.cues(dev.goal, MEMORY_SPAN, rng), world.solve(dev)
    every = np.frombuffer(grads, np.float32).reshape(WORKERS, size)
    adam, smooth, clock, seen = Adam(size), flat.copy(), time.time(), []
    for t in range(1, steps + 1):
        thoughts.value = int(rng.integers(*THOUGHTS))
        start.wait(120)
        finish.wait(120)
        g = every.mean(0)
        g *= min(1.0, 1.0 / (np.linalg.norm(g) + 1e-9))
        adam.step(flat, g, lr * 0.5 * (1 + np.cos(np.pi * t / steps)) * min(1, t / 200) + 1e-5)
        smooth += (1 - min(0.999, t / (t + 10))) * (flat - smooth)  # متوسط متحرك: أهدأ من آخر وزن
        seen.append(np.mean(losses))
        if t % 500 == 0 or t == steps:
            q = act_values(Flat(shapes, smooth).view, dev, dev_heard, 30)
            right = dev_best.max(-1) - np.take_along_axis(dev_best, q.argmax(-1)[..., None], 2)[..., 0] < 0.01
            print(
                f"{t:6d}  خسارة {np.mean(seen):.5f}  صواب {right[dev.valid].mean():.3f}"
                f"  {time.time() - clock:.0f} ث",
                flush=True,
            )
            seen = []
    thoughts.value = 0
    start.wait(120)
    for t in team:
        t.join()
    return {k: v.copy() for k, v in Flat(shapes, smooth).view.items()}


def inner_life(job: tuple[int, net.Params]) -> tuple[np.ndarray, np.ndarray]:
    """يفكر طويلًا في متاهات جديدة ← (نشاطه في لحظات مختلفة، (هل بقي على اختياره، هل استقر تقديره))."""
    rank, p = job
    rng = np.random.default_rng([SEED + 2, rank])
    w = world.make(32, rng)
    m, _ = net.memory_forward(p, world.cues(w.goal, int(rng.integers(1, MEMORY_SPAN + 1)), rng))
    keep = {0, *rng.choice(np.arange(1, 31), 9, replace=False)}
    seen, guess = [], []
    for k, (q, inner) in enumerate(thoughts(p, w.seen(), np.repeat(m, 2, 0))):
        if k in keep:
            seen.append(inner.reshape(-1, inner.shape[-1])[w.valid.ravel()])
            guess.append(q.reshape(-1, 4)[w.valid.ravel()])
        if k == LONG_THOUGHT:
            break
    last = q.reshape(-1, 4)[w.valid.ravel()]
    alive = last.max(1) > 0.02  # حيث لا يتوقع شيئًا، الأفعال سواء ولا معنى للصواب
    stays = [last.max(1) - last[np.arange(len(g)), g.argmax(1)] < 0.01 for g in guess]
    settled = [np.abs(g - last).max(1) < SETTLED for g in guess]
    some = np.flatnonzero(np.tile(alive, len(seen)))
    some = rng.choice(some, min(4000, len(some)), replace=False)
    return np.concatenate(seen)[some], np.stack([np.concatenate(stays), np.concatenate(settled)], 1)[some]


def train_monitor(p: net.Params) -> net.Params:
    with mp.get_context("fork").Pool(WORKERS) as pool:
        x, y = map(np.concatenate, zip(*pool.map(inner_life, [(i, p) for i in range(META_BATCHES)]), strict=True))
    rng, held = np.random.default_rng(SEED + 3), len(x) // 10
    fresh = net.init_mlp("meta", x.shape[1], net.META, 2, rng)
    shapes = {k: v.shape for k, v in fresh.items()}
    flat = Flat(shapes, np.concatenate([v.ravel() for v in fresh.values()]))
    grads, adam = Flat(shapes, np.zeros_like(flat.buffer)), Adam(flat.buffer.size)
    for t in range(1, META_STEPS + 1):
        i = rng.integers(held, len(x), 512)
        out, cache = net.mlp_forward(flat.view, "meta", x[i])
        d = (net.sigmoid(out) - y[i]) / len(i)  # تدرّج الإنتروبيا المتقاطعة
        for k, v in net.mlp_backward(flat.view, "meta", cache, d.astype(np.float32)).items():
            grads.view[k][...] = v
        adam.step(flat.buffer, grads.buffer, META_LR * 0.5 * (1 + np.cos(np.pi * t / META_STEPS)))
    p = p | {k: v.copy() for k, v in flat.view.items()}
    p = anatomy.prune(p, "meta", lambda t: anatomy.small(t, "meta", x[held : held + 4000]), ALLOWED)
    said = confidence(p, x[:held]) > 0.5
    print(f"المراقبة: {len(x)} لحظة، صدق التنبؤ {(said == y[:held]).mean(0)}، النسبة الأصلية {y.mean(0)}", flush=True)
    return p


def shrink(p: net.Params) -> net.Params:
    rng = np.random.default_rng(SEED + 4)
    w = world.make(24, rng)
    p = anatomy.prune_by_need(p, w, world.cues(w.goal, MEMORY_SPAN, rng), ALLOWED)
    print("بعد التقليم:", anatomy.neurons(p), flush=True)
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=STEPS)
    steps = parser.parse_args().steps
    p = train_planner(net.init(np.random.default_rng(SEED)), steps, LR)
    born = anatomy.neurons(p)["plan"]
    p = shrink(p)
    if anatomy.neurons(p)["plan"] == born:
        p = anatomy.grow(p, GROWTH, np.random.default_rng(SEED + 6))
        p = shrink(train_planner(p, GROW_STEPS, GROW_LR, SEED + 10))
    p = train_planner(p, SETTLE_STEPS, SETTLE_LR, SEED + 20)
    p = train_monitor(p)
    WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez_compressed(WEIGHTS, **p)
    print(f"حُفظ {WEIGHTS} — {sum(v.size for v in p.values())} وزنًا")


if __name__ == "__main__":
    main()
