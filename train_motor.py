"""يعلّم منطقة الحركة (motor.py) أن تعيش في جسد زبير، ثم يمتحنها. يحتاج نسخة محلية من مستودع زبير.

    python train_motor.py ../zubair childhood   الطفولة: نحو ثماني دقائق
    python train_motor.py ../zubair mature      النضج، ويحفظ weights/motor.npz: نحو أربع دقائق
    python train_motor.py ../zubair adapt <awareness.npz القديم>   بعد أي تغيير في الوعي: نحو نصف دقيقة
    python train_motor.py ../zubair exam        الامتحان، ويكتب weights/motor.md: نحو ربع ساعة

المأخوذ من زبير: عالمه وجسده وحواسه، ومبدأ قشرته الحركية (`sensorimotor.py`): يتعلّم من راحة جسده وحدها، بلا مكافأة.

1) الطفولة: يعيش على خرائط كثيرة، ولكل حاجة خلاياها. تبدأ كل حاجة بخليتين، ثم تُزاد الخلايا أثناء الحياة للحاجات
   بقدر خطئها. يبقى أفضل الأطفال على خرائط التطوير.
2) النضج: يُقصّ أضعف الاتصالات خُمسًا بعد خُمس (`train.prune`)، ويُحكم على كل قصّة بحياة الجسد نفسه.
3) التكييف: إذا تغيّر الوعي تغيّرت أحكامه التي اعتادتها الحركة. فتتعلّم أن تقول بالوعي الجديد ما كانت تقوله بالقديم.
4) الامتحان: خرائط لم تُستعمل في تعلّم ولا في اختيار. شروط النجاح في `CLAIMS`، وتُودع في git قبل التشغيل.

الحفظ في ملف مؤقت ثم إعادة تسميته، حتى لا يتلف إن انقطع التشغيل. ولا يُقرأ ملف داخل حلقة الحياة.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from awareness import ACTIONS, JUDGED, NEEDS, REGIONS, Awareness
from motor import FROM_AWARENESS, X_NAMES, Motor, options
from nafs import PARAMS, WEIGHTS, Net, forward
from train import WIRES, connections, grow, init, prune

NURSERY = Path(__file__).parent / "childhood"  # مؤقت، خارج git
CHILDREN, TICKS, LIFE = 4, 240_000, 3000
BODIES = 16  # أجساد تعيش معًا
START, GROW, GROW_AT = 2, 24, (0.1, 0.2, 0.3, 0.4)  # خلايا كل حاجة عند الولادة، ثم كم خلية تُزاد للكل، ومتى
GAMMA, AHEAD = 0.97, 9  # من قشرة زبير: كم يهمّ القادم، وكم نبضة تُحسب قبل التقدير (السم يظهر بعد ثمانٍ)
REPLAY, BATCH, UPDATES, SYNC, LR = 6000, 64, 4, 300, 2e-3
SLIP = 0.03  # من قياس زبير: خطوة عشوائية من كل 33، فلا يعلق خلف جدار
SLACK = 0.02  # أكبر زيادة في D يُسمح بها في التقليم كله
SLEEP = ACTIONS.index("نوم")
# خرائط كل مرحلة منفصلة. وما دون 1400 تعلّم منه الوعي فلا يُستعمل هنا
MATURE_MAPS, DEV_MAPS = range(18_000, 18_064), range(20_000, 20_024)
TRIM_MAPS = range(22_000, 22_096)  # كثيرة، لأن D على 24 خريطة يتأرجح أكثر مما يغيّره القصّ
# الامتحان الأول، قبل أن يتعلّم الوعي من مشي مخه، استهلك 30000–32000. فهذه خرائط الثاني
EXAM_MAPS, AWARE_MAPS = range(34_000, 34_144), range(33_000, 33_120)
HOME_MAPS = EXAM_MAPS[:48]  # قشرة زبير تتعلّم من الصفر على كل خريطة، نحو دقيقة لكل منها، فيكفيها بعضها
ONE_MAP, ONE_LIFE = 35_000, 30_000  # جسد واحد يعيش متصلًا عشرة أضعاف ما عاشه أي جسد في الطفولة
#: شروط النجاح: الفرق في D بين اثنين على الخرائط نفسها، ومجال 95% كله تحت الحد
CLAIMS = {
    "يعيش أفضل من قشرة زبير": ("المخ الجديد", "قشرة زبير", 0.0),
    "يعيش أفضل منها ولو تعلّمت على خريطة الامتحان": ("المخ الجديد", "قشرة زبير على خريطة تعرفها", 0.0),
    "يعيش أفضل من المنعكس المكتوب باليد": ("المخ الجديد", "المنعكس", 0.0),
    "الوعي نافع: إسكاته يضرّ": ("المخ الجديد", "المخ الجديد بلا وعي", 0.0),
    "تعلّم الوعي من مشي مخه لم يضرّ الجسد": ("المخ الجديد", "المخ قبل هذا التعلّم", 0.05),
}

Params = dict[str, np.ndarray]
Walker = Callable[[list, np.ndarray], np.ndarray]  # (العوالم، الحواس) ← فعل لكل جسد


def save(path: Path, /, **arrays: np.ndarray) -> None:
    path.parent.mkdir(exist_ok=True)
    draft = path.with_suffix(".draft.npz")
    np.savez_compressed(draft, **arrays)
    os.replace(draft, path)


def load(path: Path) -> Params:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


# ————— الجسد —————


def discomfort(worlds: list) -> np.ndarray:
    """كم تبتعد كل حاجة عن توازنها (N, 7)، ومجموعها هو D في زبير."""
    from zubair.world import BODY_KEYS, body_deviations
    from zubair.world.senses import DRIVE_WEIGHTS

    off = [body_deviations(w.body) for w in worlds]
    return np.array([[DRIVE_WEIGHTS[k] * d[k] ** 2 for k in BODY_KEYS] for d in off])


def sense(worlds: list) -> np.ndarray:
    from zubair.world import to_vector

    return np.stack([to_vector(w.observe()) for w in worlds])


def faints(worlds: list) -> np.ndarray:
    return np.array([w.stats["faints"] for w in worlds])


# ————— الطفولة —————


def learn_step(p: Params, own: np.ndarray, z: np.ndarray, y: np.ndarray) -> tuple[Params, np.ndarray]:
    """تدرّج نصف مربع الخطأ، والخطأ مقصوص عند 1. `own` (H, 7): كل خلية تخدم حاجة واحدة.

    ويعيد الخطأ قبل القصّ أيضًا (B, 7)، ليُعرف أي حاجة تحتاج خلايا.
    """
    h, out = forward(p, z)
    error = out - y
    d = np.clip(error, -1, 1) / len(z)
    dh = (d @ p["w2"].T) * (1 - h * h)
    return {"skip": z.T @ d, "w1": z.T @ dh, "b1": dh.sum(0), "w2": (h.T @ d) * own, "b2": d.sum(0)}, error


def shares(error: np.ndarray, cells: int) -> np.ndarray:
    """يوزّع خلايا جديدة على الحاجات بقدر خطأ كل منها، والمجموع مضبوط."""
    exact = cells * error / error.sum()
    out = np.floor(exact).astype(int)
    out[np.argsort(out - exact)[: cells - out.sum()]] += 1
    return out


def widen(old: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(shape, old.dtype)
    out[tuple(slice(n) for n in old.shape)] = old
    return out


def child(job: tuple[int, bool]) -> tuple[float, str]:
    """طفل واحد. يُحفظ أفضل ما وصل إليه على خرائط التطوير كلما مرّ خُمس طفولته."""
    from zubair.world import World

    seed, aware = job
    rng, mind, f = np.random.default_rng(seed), Awareness.load(), np.float32
    n_x, n_y = len(X_NAMES), len(NEEDS)
    own = np.repeat(np.eye(n_y, dtype=f), START, 0)
    p = init(n_x, n_y, rng, cells=len(own))
    wrong, stages = np.zeros(n_y), [own.sum(0)]
    slow, m, s = p, *({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
    next_map = 100_000 * (seed + 1)

    def born() -> World:
        nonlocal next_map
        next_map += 1
        return World(seed=next_map)

    def look() -> np.ndarray:
        x = options(mind, sense(worlds))
        return x if aware else np.where(FROM_AWARENESS, 0, x)

    worlds, age = [born() for _ in range(BODIES)], np.arange(BODIES) * LIFE // BODIES
    # الذكريات الأخيرة في الرام: 66 ميغابايت بنصف الدقة
    seen = np.zeros((REPLAY, BODIES, len(ACTIONS), n_x), np.float16)
    did, felt = np.zeros((REPLAY, BODIES), np.int64), np.zeros((REPLAY, BODIES, n_y), f)
    ended = np.zeros((REPLAY, BODIES), bool)
    x, now, mean, std = look(), discomfort(worlds), np.zeros(n_x, f), np.ones(n_x, f)
    steps, updates, best = TICKS // BODIES, 0, np.inf
    fade, path = (GAMMA ** np.arange(AHEAD)).astype(f), NURSERY / f"{'aware' if aware else 'blind'}{seed}.npz"
    for t in range(steps):
        explore = rng.random(BODIES) < max(0.05, 1 - 2 * t / steps)
        wise = forward(p, (x - mean) / std)[1].sum(2).argmax(1)
        act = np.where(explore, rng.integers(0, len(ACTIONS), BODIES), wise)
        act = np.where([w.collapsed for w in worlds], SLEEP, act)
        i, before = t % REPLAY, faints(worlds)
        for w, a in zip(worlds, act, strict=True):
            w.step(int(a))
        then, now, age = now, discomfort(worlds), age + 1
        # الصحو بعد الإغماء يعيد للجسد قوته، وليس هذا من فعله: فلا يُحسب راحة، ولا شيء بعده
        fell = faints(worlds) > before
        seen[i], did[i], felt[i] = x, act, np.where(fell[:, None], 0, then - now) * 10
        for b in np.flatnonzero(age >= LIFE):
            worlds[b], age[b] = born(), 0
        ended[i] = fell | (age == 0)
        x, now = look(), discomfort(worlds)
        if t == 300:
            rows = seen[:t].reshape(-1, n_x).astype(f)
            mean, std = rows.mean(0), rows.std(0) + 0.1
        if t < 320:
            continue
        kept, rate = min(t + 1, REPLAY), LR * min(1, 2 * (1 - t / steps) + 0.02)
        for _ in range(UPDATES):
            k = (t + 1 - kept + rng.integers(0, kept - AHEAD, BATCH)) % REPLAY
            b, rows = rng.integers(0, BODIES, BATCH), np.arange(BATCH)
            span = (k[:, None] + np.arange(AHEAD)) % REPLAY
            alive = np.cumprod(np.column_stack([np.ones(BATCH), ~ended[span, b[:, None]]]), 1).astype(f)
            y = (felt[span, b[:, None]] * (fade * alive[:, :-1])[..., None]).sum(1)
            later = (seen[(k + AHEAD) % REPLAY, b] - mean) / std
            # الشبكة تختار ونسختها الأبطأ تقدّر، حتى لا تصدّق تفاؤلها
            choice = forward(p, later)[1].sum(2).argmax(1)
            y = y + GAMMA**AHEAD * alive[:, -1:] * forward(slow, later[rows, choice])[1]
            updates += 1
            grads, error = learn_step(p, own, (seen[k, b, did[k, b]] - mean) / std, y.astype(f))
            wrong += (error**2).mean(0)
            for n, g in grads.items():
                m[n] = 0.9 * m[n] + 0.1 * g
                s[n] = 0.999 * s[n] + 0.001 * g * g
                move = (m[n] / (1 - 0.9**updates)) / (np.sqrt(s[n] / (1 - 0.999**updates)) + 1e-8)
                p = p | {n: (p[n] - rate * move).astype(f)}
            if updates % SYNC == 0:
                slow = p
        if t in [int(at * steps) for at in GROW_AT]:
            own = np.vstack([own, np.repeat(np.eye(n_y, dtype=f), shares(wrong, GROW), 0)])
            # الخلية الجديدة صامتة أول الأمر، فلا يضيع ما تعلّمته القديمة
            p, slow = (grow(q, len(own), rng) for q in (p, slow))
            m, s = ({n: widen(v, p[n].shape) for n, v in q.items()} for q in (m, s))
            wrong = np.zeros(n_y)
            stages.append(own.sum(0))
        if (t + 1) % (steps // 5) == 0 and t > steps // 2:
            if not all(np.isfinite(v).all() for v in p.values()):
                raise FloatingPointError("أوزان غير منتهية")
            grown = p | {"x_mean": mean, "x_std": std}
            d = live(childish(grown, mind, aware), DEV_MAPS, 1500)[0].mean()
            if d < best:
                best = d
                save(path, **grown, stages=np.array(stages, np.int32), dev=np.float32(d))
    return float(best), path.name


def childish(p: Params, mind: Awareness, aware: bool = True) -> Walker:
    def walk(worlds, senses):
        x = options(mind, senses)
        x = x if aware else np.where(FROM_AWARENESS, 0, x)
        return forward(p, (x - p["x_mean"]) / p["x_std"])[1].sum(2).argmax(1)

    return walk


def cortex(seed: int) -> tuple[float, str]:
    """قشرة زبير الحالية كما هي، بعدد النبضات نفسه وعلى خرائط بالعدد نفسه، ليكون القياس عادلًا."""
    from zubair.brain.core.sensorimotor import SensorimotorCortex
    from zubair.world import VECTOR_SIZE, World, to_vector

    net, path = SensorimotorCortex(VECTOR_SIZE, seed=seed), NURSERY / f"cortex{seed}.npz"
    for t in range(TICKS):
        if t % LIFE == 0:
            world = World(seed=100_000 * (seed + 1) + t // LIFE)
            obs, before = world.observe(), discomfort([world]).sum()
        obs = world.step(net.decide(to_vector(obs)))
        after = discomfort([world]).sum()
        net.feel(before - after)
        before = after
    layers = unpack(net)
    d = live(zubairs(layers), DEV_MAPS, 1500)[0].mean()
    save(path, **layers, dev=np.float32(d))
    return float(d), path.name


def unpack(cortex) -> Params:
    layers = list(enumerate(cortex.net.layers))
    return {f"w{i}": v.w.reshape(v.in_dim, v.out_dim) for i, v in layers} | {f"b{i}": v.b for i, v in layers}


def at_home(seed: int) -> tuple[np.ndarray, list[dict]]:
    """قشرة زبير على طريقتها: تتعلّم على الخريطة وحدها، ثم تُمتحن عليها هي نفسها. فهي تعرفها، والمخ الجديد لا يعرفها."""
    from zubair.tools.world_probe import train_cortex

    return live(zubairs(unpack(train_cortex(seed, TICKS)[1])), [seed], LIFE)


def zubairs(p: Params) -> Walker:
    def walk(worlds, senses):
        h = np.maximum(senses @ p["w0"] + p["b0"], 0)
        return (np.maximum(h @ p["w1"] + p["b1"], 0) @ p["w2"] + p["b2"]).argmax(1)

    return walk


def best_child(kind: str) -> Params:
    grown = [load(p) for p in sorted(NURSERY.glob(f"{kind}[0-9].npz"))]
    if len(grown) != CHILDREN:
        raise SystemExit(f"{len(grown)} من {CHILDREN} في {NURSERY}/{kind}*. شغّل childhood أولًا")
    return min(grown, key=lambda p: p["dev"])


# ————— الحياة بلا تعلّم —————


def live(walk: Walker, maps, ticks: int, slip: float = SLIP, record: list | None = None):
    """يعيش على كل خريطة `ticks` نبضة. يعيد متوسط D لكل خريطة، وإحصاءات العالم."""
    from zubair.world import World

    rng, worlds, total = np.random.default_rng(maps[0]), [World(seed=s) for s in maps], 0.0
    for _ in range(ticks):
        senses = sense(worlds)
        act, rand = walk(worlds, senses), rng.integers(0, len(ACTIONS), len(worlds))
        if record is not None:
            record.append(senses)
        for w, a in zip(worlds, np.where(rng.random(len(worlds)) < slip, rand, act), strict=True):
            w.step(int(a))
        total = total + discomfort(worlds).sum(1)
    return total / ticks, [w.stats for w in worlds]


# ————— النضج —————


def moments(maps) -> np.ndarray:
    """لحظات من حياة الطفل الأفضل، بما يُعرف فيها عن كل فعل: (S, 9, عدد المدخلات)."""
    mind, seen = Awareness.load(), []
    live(childish(best_child("aware"), mind), maps, 1500, slip=0.1, record=seen)
    senses = np.stack(seen)[5::10]  # لحظات متتالية متشابهة، فتكفي واحدة من كل عشر
    return options(mind, senses.reshape(-1, senses.shape[-1]))


def choice_grads(p: Params, z: np.ndarray, y: np.ndarray) -> Params:
    """z (S, 9, X) وy (S, 9, 7). نصف مربع الخطأ بعد طرح متوسطه بين أفعال اللحظة: الفرق بينها وحده يغيّر القرار."""
    rows = z.reshape(-1, z.shape[-1])
    h, out = forward(p, rows)
    error = out.reshape(y.shape) - y
    d = (error - error.mean(1, keepdims=True)).reshape(out.shape) / len(rows)
    dh = (d @ p["w2"].T) * (1 - h * h)
    return {"skip": rows.T @ d, "w1": rows.T @ dh, "b1": dh.sum(0), "w2": h.T @ d, "b2": d.sum(0)}


def settle(p: Params, z: np.ndarray, y: np.ndarray, rng, steps: int = 6000) -> Params:
    """بعد القصّ يستعيد الباقي من الاتصالات أحكام الطفل (y). والمقطوع لا يعود."""
    keep = {k: p[k] != 0 if k in WIRES else np.True_ for k in p}
    m, s = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
    for t in range(1, steps + 1):
        i, rate = rng.integers(0, len(z), 32), 1e-3 * min(1, 2 * (1 - t / steps) + 0.02)
        for k, g in choice_grads(p, z[i], y[i]).items():
            g = g * keep[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            s[k] = 0.999 * s[k] + 0.001 * g * g
            p = p | {k: p[k] - rate * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)}
    return {k: v.astype(np.float32) for k, v in p.items()}


def before_change() -> Motor:
    """المخ كما كان قبل آخر تغيير في الوعي: الوعي القديم والحركة التي اعتادته."""
    old, mind = load(NURSERY / "before_awareness.npz"), Awareness.load()
    mind.nets = {r: {k: old[f"{r}/{k}"] for k in net} for r, net in mind.nets.items()}
    # منطقة زادت حواسها في آخر القائمة: كانت لا تلتفت إليها، فأوزانها صفر
    extra = len(Awareness.load().nets["end"]["x_mean"]) - len(mind.nets["end"]["x_mean"])
    for k in ("skip", "w1", "x_mean", "x_std"):
        v = mind.nets["end"][k]
        pad = np.full((extra, *v.shape[1:]), k == "x_std", v.dtype)
        mind.nets["end"][k] = np.concatenate([v, pad])
    return Motor(Net.load(NURSERY / "before_motor.npz"), mind)


def both_minds(maps) -> tuple[np.ndarray, np.ndarray]:
    """لحظات من حياة المخ القديم، بما يعرفه فيها عن كل فعل بالوعي القديم ثم بالجديد."""
    motor, seen = before_change(), []
    live(lambda _, s: motor.decide(s), maps, 1500, slip=0.1, record=seen)
    senses = np.stack(seen)[5::10]
    senses = senses.reshape(-1, senses.shape[-1])
    return options(motor.mind, senses), options(Awareness.load(), senses)


def adapt(pool, old: Path) -> None:
    save(NURSERY / "before_awareness.npz", **load(old))
    motor = load(WEIGHTS / "motor.npz")
    save(NURSERY / "before_motor.npz", **motor)
    parts = pool.map(both_minds, [MATURE_MAPS[i::8] for i in range(8)], 1)
    was, now = (np.concatenate(v) for v in zip(*parts, strict=True))
    p, flat = {k: motor[k] for k in PARAMS}, (-1, was.shape[-1])
    was, now = (((x - motor["x_mean"]) / motor["x_std"]).astype(np.float32) for x in (was, now))
    y = forward(p, was.reshape(flat))[1].reshape(*was.shape[:2], -1)
    p = settle(p, now, y, np.random.default_rng(0))
    save(WEIGHTS / "motor.npz", **(motor | p))
    scale = {k: motor[k] for k in ("x_mean", "x_std")}
    d = np.concatenate(pool.map(body_says, [(p | scale, TRIM_MAPS[i::8]) for i in range(8)], 1)).mean()
    print(f"بعد التكييف: {connections(p)} وصلة، D {d:.3f}")


def body_says(job: tuple) -> np.ndarray:
    p, maps = job
    return live(childish(p, Awareness.load()), maps, LIFE)[0]


def mature(pool) -> None:
    child, rng = best_child("aware"), np.random.default_rng(0)
    scale = {"x_mean": child["x_mean"], "x_std": child["x_std"]}
    z = np.concatenate(pool.map(moments, [MATURE_MAPS[i::8] for i in range(8)], 1))
    z = ((z - scale["x_mean"]) / scale["x_std"]).astype(np.float32)
    p = {k: child[k] for k in PARAMS}
    y = forward(p, z.reshape(-1, z.shape[-1]))[1].reshape(*z.shape[:2], -1)
    path = []
    while True:
        d = np.concatenate(pool.map(body_says, [(p | scale, TRIM_MAPS[i::8]) for i in range(8)], 1)).mean()
        path.append((d, p))
        print(f"{connections(p)} وصلة، {len(p['b1'])} خلية: D {d:.3f}", flush=True)
        if d > 2 * min(d for d, _ in path):  # تضرّر الجسد، فلا نفع في قصّ أكثر
            break
        p = settle(prune(p), z, y, rng)
    limit = min(d for d, _ in path) + SLACK
    p = next(p for d, p in reversed(path) if d <= limit)  # أصغر شبكة لا يخسر بها الجسد
    save(
        WEIGHTS / "motor.npz",
        **(p | scale),
        y_mean=np.zeros(len(NEEDS), np.float32),
        y_std=np.ones(len(NEEDS), np.float32),
        x_names=np.array(X_NAMES),
        y_names=np.array([f"راحة: {need}" for need in NEEDS]),
        source=np.array(f"جسد زبير في عالمه: أفضل {CHILDREN} أطفال، عاش كل منهم {TICKS} نبضة"),
        stages=child["stages"],
        path=np.array([(connections(q), len(q["b1"]), d) for d, q in path], np.float32),
    )
    print(f"المختارة: {connections(p)} وصلة، {len(p['b1'])} خلية")


# ————— الامتحان —————


def deaf(motor: Motor) -> Walker:
    """المخ نفسه بعد إسكات الوعي: كل حكم من أحكامه يصبح متوسطه، فلا يخبر بشيء عن هذه اللحظة."""
    usual = motor.net.x_mean

    def walk(worlds, senses):
        x = np.where(FROM_AWARENESS, usual, options(motor.mind, senses))
        return motor.relief(x).sum(2).argmax(1)

    return walk


def walkers(maps) -> dict[str, tuple[Walker, float]]:
    from zubair.tools.world_probe import make_reflex

    motor, before = Motor.load(), before_change()
    rng, reflexes = np.random.default_rng(maps[0]), [make_reflex(s) for s in maps]
    return {
        "عشوائي": (lambda ws, _: rng.integers(0, len(ACTIONS), len(ws)), 0.0),
        "قشرة زبير": (zubairs(best_child("cortex")), SLIP),
        "المنعكس": (lambda ws, _: np.array([r(w.observe()) for r, w in zip(reflexes, ws, strict=True)]), 0.0),
        "المخ الجديد": (lambda _, s: motor.decide(s), SLIP),
        "المخ الجديد بلا وعي": (deaf(motor), SLIP),
        "المخ قبل هذا التعلّم": (lambda _, s: before.decide(s), SLIP),
        "طفولة بلا وعي": (childish(best_child("blind"), motor.mind, aware=False), SLIP),
    }


def sit(job: tuple) -> dict:
    maps, names = job
    all_of = walkers(maps)
    return {n: live(all_of[n][0], maps, LIFE, all_of[n][1]) for n in names or all_of}


def one_life(_=None) -> tuple[np.ndarray, dict]:
    """جسد واحد وحياة واحدة متصلة: D في كل عُشر منها، وإحصاءات العالم."""
    from zubair.world import World

    motor, world, rng = Motor.load(), World(seed=ONE_MAP), np.random.default_rng(ONE_MAP)
    d = np.zeros(ONE_LIFE)
    for t in range(ONE_LIFE):
        act = motor.decide(sense([world]))[0] if rng.random() >= SLIP else rng.integers(len(ACTIONS))
        world.step(int(act))
        d[t] = discomfort([world]).sum()
    return d.reshape(10, -1).mean(1), world.stats


def lived(maps, own: bool) -> tuple[np.ndarray, ...]:
    """لحظات فيها أسئلة الوعي وأجوبتها. own: يمشي بمخه الجديد، وإلا بالمنعكس الذي تعلّم الوعي من مشيه."""
    from build_awareness import life, own_walk

    walk = own_walk() if own else None
    return tuple(np.concatenate(v) for v in zip(*(life(s, walk) for s in maps), strict=True))


def awareness_scores(parts: list[tuple]) -> dict[str, float]:
    from train_awareness import auroc, score

    before, action, after, y, _ = (np.concatenate(v) for v in zip(*parts, strict=True))
    said, y = Awareness.load().judge(before, action, after), y.astype(np.int64)
    truth = {"surroundings": y[:, 0], "need": y[:, 3], "self": y[:, 4], "end": y[:, 5]}
    out = {REGIONS[r].label: score(said[r], truth[r], "class") for r in JUDGED}
    out[REGIONS["place"].label] = score(said["place"], y[:, 1:3].astype(np.float32), "value")
    trust = [auroc(said[f"reflection/{r}"], said[r].argmax(1) == truth[r]) for r in JUDGED]
    return out | {"التأمل: هل حكمي صائب؟": float(np.mean(trust))}


def spread(diff: np.ndarray) -> tuple[float, float]:
    """مجال 95% لمتوسط الفرق، بإعادة سحب الخرائط."""
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (5000, len(diff)))].mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def pace_size(motor: Motor) -> float:
    """أكبر ضرب مصفوفات في القرار الواحد، بملايين العمليات."""
    shapes = motor.mind.nets["surroundings"]["w1"].shape, motor.net.params["w1"].shape
    return max(len(ACTIONS) * a * b for a, b in shapes) / 1e6


def pace(motor: Motor) -> float:
    """زمن القرار الواحد بالملّي ثانية (الوسيط)."""
    from zubair.world import World

    senses, times = sense([World(seed=1)]), []
    for _ in range(500):
        t = time.perf_counter()
        motor.decide(senses)
        times.append(time.perf_counter() - t)
    return float(np.median(times)) * 1e3


def exam(pool) -> None:
    halls = pool.map(sit, [(EXAM_MAPS[i : i + 6], None) for i in range(0, len(EXAM_MAPS), 6)], 1)
    d = {n: np.concatenate([h[n][0] for h in halls]) for n in halls[0]}
    stats = {n: [s for h in halls for s in h[n][1]] for n in d}
    homes = pool.map(at_home, HOME_MAPS, 1)
    name = "قشرة زبير على خريطة تعرفها"
    d[name], stats[name] = np.concatenate([h[0] for h in homes]), [h[1][0] for h in homes]
    walks = {
        own: awareness_scores(pool.starmap(lived, [(AWARE_MAPS[i::12], own) for i in range(12)], 1))
        for own in (False, True)
    }
    text = report(d, stats, walks, Motor.load(), pool.apply(one_life))
    (WEIGHTS / "motor.md").write_text(text, encoding="utf-8")
    print(text)


def report(d: dict, stats: dict, walks: dict, motor: Motor, one: tuple[np.ndarray, dict]) -> str:
    def rate(name: str, *keys: str) -> float:
        return sum(s[k] for s in stats[name] for k in keys) * 1e4 / sum(s["ticks"] for s in stats[name])

    lines = [
        "# المخ الجديد في جسد زبير",
        "",
        f"{len(EXAM_MAPS)} خريطة لم تُستعمل في تعلّم ولا في اختيار، و{LIFE} نبضة على كل منها، وهي نفسها للجميع.",
        f"إلا قشرة زبير على خريطة تعرفها، فهي على أول {len(HOME_MAPS)} منها.",
        "**D** مقياس زبير: كم يبتعد الجسد عن توازنه، والأقل أفضل. وبقية الأعمدة لكل 10 آلاف نبضة.",
        "",
        "| من يحرّك الجسد | D | إغماء | أكل نافع | أكل سام | شرب | وخز شوك |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, v in d.items():
        cells = (rate(n, k) for k in ("faints", "eats_red", "eats_purple", "drinks", "pricks"))
        lines.append(f"| {n} | **{v.mean():.2f}** | " + " | ".join(f"{c:.1f}" for c in cells) + " |")
    lines += [
        "",
        "## الشروط المودعة قبل الامتحان",
        "",
        "| الشرط | فرق D | مجال 95% | الحد | النتيجة |",
        "|---|---|---|---|---|",
    ]
    for claim, (a, b, limit) in CLAIMS.items():
        diff = d[a][: len(d[b])] - d[b]  # الخريطة نفسها أمام نفسها
        low, high = spread(diff)
        verdict = "تحقق" if high < limit else "**لم يتحقق**"
        lines.append(f"| {claim} | {diff.mean():+.2f} | {low:+.2f} إلى {high:+.2f} | {limit:.2f} | {verdict} |")
    lines += [
        "",
        "## جسد واحد، حياة واحدة",
        "",
        f"جسد واحد على خريطة جديدة، {ONE_LIFE} نبضة متصلة، أي عشرة أضعاف أطول حياة في طفولته.",
        f"D {one[0].mean():.2f}، وفي أسوأ عُشر من حياته {one[0].max():.2f}. أُغمي عليه {one[1]['faints']} مرة،",
        f"وأكل {one[1]['eats_red']} ثمرة نافعة و{one[1]['eats_purple']} سامة، وشرب {one[1]['drinks']} مرة.",
        "",
        "## هل يبقى الوعي صائبًا حين يعيش بمخه؟",
        "",
        f"تعلّم الوعي من المشيتين. هنا {len(AWARE_MAPS)} خريطة جديدة، مرة بالمنعكس ومرة بالمخ الجديد:",
        "",
        "| القدرة | يمشي بالمنعكس | يمشي بمخه |",
        "|---|---|---|",
        *(f"| {r} | {walks[False][r]:.1%} | {walks[True][r]:.1%} |" for r in walks[True]),
        "",
        "## البنية",
        "",
        "بدأت كل حاجة بخليتين، ونمت أثناء الحياة بقدر خطئها، ثم قُصّ ما لا يضرّ الجسدَ قصُّه.",
        "",
        "| الحاجة | عند الولادة | بعد النمو | بعد القصّ | وصلات |",
        "|---|---|---|---|---|",
    ]
    stages, p = load(WEIGHTS / "motor.npz")["stages"], motor.net.params
    for k, need in enumerate(NEEDS):
        mine = p["w2"][:, k] != 0
        wires = sum(np.count_nonzero(v) for v in (p["skip"][:, k], p["w1"][:, mine], p["w2"][:, k]))
        lines.append(f"| {need} | {stages[0][k]} | {stages[-1][k]} | {mine.sum()} | {wires} |")
    young = best_child("aware")
    old = best_child("cortex")
    used = (p["skip"] != 0).any(1) | (p["w1"] != 0).any(1)
    lines += [
        f"| المجموع | {stages[0].sum()} | {stages[-1].sum()} | {len(p['b1'])} | {connections(p)} |",
        "",
        f"- قبل القصّ: {connections(young)} وصلة. وبعد تغيّر الوعي كُيّفت الأوزان الباقية، ولم تُزد وصلة.",
        f"- قشرة زبير للمقارنة: {len(old['b0']) + len(old['b1'])} خلية و{sum(old[f'w{i}'].size for i in range(3))} وصلة.",
        f"- ما بقي موصولًا من أحكام الوعي: {int(used[FROM_AWARENESS].sum())} من {int(FROM_AWARENESS.sum())}.",
        f"- القرار الواحد: {pace(motor):.2f} ملّي ثانية على CPU بخيط واحد، ومعه أحكام الوعي.",
        f"- أكبر ضرب مصفوفات في القرار: {pace_size(motor):.2f} مليون عملية.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    words = {"childhood": 3, "mature": 3, "adapt": 4, "exam": 3}
    ready = len(sys.argv) > 2 and len(sys.argv) == words.get(sys.argv[2])
    if not ready or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python train_motor.py <مجلد مستودع زبير> childhood|mature|adapt <ملف>|exam")
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        if sys.argv[2] == "childhood":
            young = [pool.apply_async(child, ((s, aware),)) for aware in (True, False) for s in range(CHILDREN)]
            young += [pool.apply_async(cortex, (s,)) for s in range(CHILDREN)]
            for one in young:
                d, name = one.get()
                print(f"{name}: D على خرائط التطوير {d:.3f}", flush=True)
        elif sys.argv[2] == "mature":
            mature(pool)
        elif sys.argv[2] == "adapt":
            adapt(pool, Path(sys.argv[3]))
        else:
            exam(pool)


if __name__ == "__main__":
    main()
