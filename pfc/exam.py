"""امتحان الوظائف السبع على متاهات لم ترها الشبكة: python -m pfc.exam

المقاييس ثُبّتت قبل التدريب. «صائب» = الفعل الذي لا يخسر أكثر من 0.01 عن الحل الأمثل. والبذور 0–4
للامتحان وحده. وأمام كل وظيفة نتيجتها بعد تعطيل الجزء المسؤول عنها، كما تُدرس إصابات الدماغ.
"""

from __future__ import annotations

import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from pfc import world
from pfc.cortex import ENOUGH, PATIENCE, Prefrontal, confidence, thoughts

SEEDS, WORLDS, MARGIN = range(5), 400, 0.01
WAIT, DEADLINE = (20, 61), 60  # الانتظار قبل البدء، وأقصى خطوات المحاولة
RESULTS = Path(__file__).parent / "weights" / "results.md"
NAMES = (
    ("التفكير قبل التصرف", "أصاب بعد التفكير حين كان اندفاعه الأول خطأ", "خطوة تفكير واحدة"),
    ("وضع الخطط المستقبلية", "الطريق كله أمثل، مرسوم مسبقًا ومنفَّذ بلا مراجعة", "بلا مخطِّط"),
    ("تقييم النتائج المحتملة", "ما يفسره توقعه من العائد الحقيقي (R²)", "خطوة تفكير واحدة"),
    ("التحكم بالاندفاعات", "يرفض الإغراء الملاصق حين يضرّ، ويقبله حين يكون الأفضل", "بلا مخطِّط"),
    ("اتخاذ القرارات المعقدة", "الفعل صائب والخياران متقاربا القيمة", "بلا مخطِّط"),
    ("التفكير في الأفكار", "ثقته تميّز صوابه من خطئه (AUROC)", "فرق القيمتين بدل المراقبة"),
    ("الأهداف طويلة الأمد", "بلغ الهدف بعد 20–60 لحظة تشتيت من سماعه", "بلا ذاكرة"),
)


def auroc(score: np.ndarray, right: np.ndarray) -> float:
    """احتمال أن تكون درجة صواب عشوائي أعلى من درجة خطأ عشوائي، والتعادل نصف."""
    _, inverse, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    good, bad = right.sum(), (~right).sum()
    return float((rank[right].sum() - good * (good + 1) / 2) / (good * bad))


def route_value(w: world.Worlds, q: np.ndarray, start: np.ndarray) -> np.ndarray:
    """العائد المتوقع بدقة لطريق يتبع أعلى القيم من البداية إلى النهاية."""
    row, state = np.arange(len(start)), start.copy()
    total, chance, choice = np.zeros(len(start)), np.ones(len(start)), q.argmax(-1)
    for _ in range(4 * q.shape[1]):
        a = choice[row, state]
        chance = chance * w.survive[row, state, a]
        total += chance * w.reward[row, state, a]
        chance = chance * world.GAMMA * ~w.done[row, state, a]
        state = w.next[row, state, a]
    return total


def only(w: world.Worlds, sweet: bool) -> np.ndarray:
    """أفضل عائد لو لم يوجد إلا الإغراء، أو إلا الهدف."""
    keep = (w.reward < 1) if sweet else (w.reward >= 1)
    return world.solve(dataclasses.replace(w, reward=w.reward * keep)).max(-1)


def journeys(c: Prefrontal, w: world.Worlds, start: np.ndarray, rng, forget: bool) -> np.ndarray:
    """محاولات كاملة: تسمع، تنتظر، ثم تمشي والتشتيت مستمر ← 1 بلغ، 0 لم يبلغ، −1 انكسر الجليد."""
    n, cells = len(start), w.next.shape[1] // 2
    wait = int(rng.integers(*WAIT))
    heard = world.cues(w.goal, wait + DEADLINE, rng, switch=0)
    c = Prefrontal(c.p)
    for t in range(wait):
        c.hear(heard[:, t])
        if forget:
            c.memory = np.zeros_like(c.memory)
    state, result, row = start.copy(), np.full(n, 0), np.arange(n)
    alive = np.ones(n, bool)
    for t in range(wait, wait + DEADLINE):
        c.hear(heard[:, t])
        if forget:
            c.memory = np.zeros_like(c.memory)
        go = np.flatnonzero(alive)
        if not len(go):
            break
        part = Prefrontal(c.p)
        part.memory = c.memory[go]
        a = part.decide(w.grid[go], state[go] >= cells, state[go] % cells).action
        gain, end = w.reward[go, state[go], a], w.done[go, state[go], a]
        broke = rng.random(len(go)) >= w.survive[go, state[go], a]
        result[go[broke]] = -1
        result[go[~broke & (gain >= 1)]] = 1
        state[go] = w.next[go, state[go], a]
        alive[go[broke | end]] = False
    return result


def everywhere(c: Prefrontal, w: world.Worlds) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """يقرر من كل خانة دفعة واحدة ← (القيم بعد كل خطوة تفكير، ثقته بعد كل خطوة، متى توقف)."""
    n, q, sure = len(w.goal), [], []
    for k, (now, inner) in enumerate(thoughts(c.p, w.seen(), np.repeat(c.memory, 2, 0))):
        q.append(now.reshape(n, -1, 4))
        sure.append(confidence(c.p, inner).reshape(n, -1, 2))
        if k == PATIENCE:
            break
    q, sure = np.stack(q), np.stack(sure)  # (K+1, N, S, 4) و(K+1, N, S, 2)
    enough = sure.min(-1) >= ENOUGH
    enough[-1] = True
    return q, sure[..., 0], enough.argmax(0)


def sit(seed: int, params=None) -> dict[str, np.ndarray]:
    """امتحان واحد ← السليم والمصاب لكل وظيفة، ومعهما وصف التفكير."""
    c = Prefrontal(params) if params else Prefrontal.load()
    rng = np.random.default_rng(seed)
    w = world.make(WORLDS, rng)
    truth, n = world.solve(w), WORLDS
    best = truth.max(-1)
    ok = w.valid & (best > 0)  # حيث لا شيء يُبلغ كل الأفعال سواء، فلا تُحسب

    heard = world.cues(w.goal, 20, rng)
    for t in range(heard.shape[1]):
        c.hear(heard[:, t])
    q, sure, stop = everywhere(c, w)
    final = np.take_along_axis(q, stop[None, ..., None], 0)[0]
    right_at = lambda v: best - np.take_along_axis(truth, v.argmax(-1)[..., None], -1)[..., 0] <= MARGIN
    right, impulse, brief = right_at(final), right_at(q[0]), right_at(q[1])

    wrong_first = ok & ~impulse
    begin = ok[:, : ok.shape[1] // 2]  # بلا مفتاح
    some = begin.any(1)  # في متاهات نادرة لا يُبلغ شيء من أي مكان، فلا بداية لها
    start = np.where(begin, rng.random(begin.shape), -1).argmax(1)
    row = np.arange(n)
    planned = lambda v: (best[row, start] - route_value(w, v, start) <= MARGIN)[some].mean()
    explained = lambda v: 1 - ((v - truth)[w.valid] ** 2).sum() / ((truth[w.valid] - truth[w.valid].mean()) ** 2).sum()

    sweet = np.isclose(w.reward, world.SWEET)  # (N, S, 4)
    loss = best[..., None] - truth
    harmful = ok & sweet.any(-1) & np.where(sweet, loss > MARGIN, True).all(-1)
    wise = ok & np.where(sweet, True, loss > MARGIN).all(-1)
    takes = lambda v: np.take_along_axis(sweet, v.argmax(-1)[..., None], -1)[..., 0]
    resist, accept = lambda v: (~takes(v))[harmful].mean(), lambda v: takes(v)[wise].mean()

    far, near = only(w, sweet=False), only(w, sweet=True)
    rival = ok & (far > 0) & (near > 0) & (far < 2 * near) & (near < 2 * far)

    moment = rng.integers(0, 31, ok.shape)[None]  # لحظة تفكير عشوائية لكل موقف
    q_then = np.take_along_axis(q, moment[..., None], 0)[0]
    sure_then, right_then = np.take_along_axis(sure, moment, 0)[0][ok], right_at(q_then)[ok]
    two = np.sort(q_then, -1)
    gap = (two[..., -1] - two[..., -2])[ok]

    worth = some & (far[row, start] > near[row, start] + MARGIN)
    trip = world.Worlds(*(getattr(w, f)[worth] for f in w.__slots__))
    runs = [journeys(c, trip, start[worth], np.random.default_rng(seed + 50), f) for f in (False, True)]
    arrived = [(r[r >= 0] == 1).mean() for r in runs]

    steps = np.log(np.where(ok, best, 1)) / np.log(world.GAMMA)  # بُعد أفضل نهاية بوحدة الخطوات
    bins = [(steps < 5), (steps >= 5) & (steps < 12), (steps >= 12)]
    return {
        "whole": np.array(
            [
                right[wrong_first].mean(),
                planned(q[-1]),
                explained(final),
                (resist(final) + accept(final)) / 2,
                right[rival].mean(),
                auroc(sure_then, right_then),
                arrived[0],
            ]
        ),
        "lesion": np.array(
            [
                brief[wrong_first].mean(),
                planned(q[0]),
                explained(q[1]),
                (resist(q[0]) + accept(q[0])) / 2,
                impulse[rival].mean(),
                auroc(gap, right_then),
                arrived[1],
            ]
        ),
        "impulse": np.array([resist(final), accept(final), resist(q[0]), accept(q[0])]),
        "all": np.array([right[ok].mean(), impulse[ok].mean(), stop[ok].mean(), right_at(q[-1])[ok].mean()]),
        "depth": np.array([[stop[ok & b].mean(), right[ok & b].mean(), impulse[ok & b].mean()] for b in bins]),
        "said": np.array(
            [[sure_then[s].sum(), right_then[s].sum(), s.sum()] for s in bands(sure_then)]
        ),
    }


def bands(sure: np.ndarray) -> list[np.ndarray]:
    return [(sure >= a) & (sure < b) for a, b in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.95), (0.95, 1.01))]


def report(rows: list[dict[str, np.ndarray]]) -> str:
    mean = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}
    low = np.min([r["whole"] for r in rows], 0)
    pct = lambda v: f"{100 * v:.1f}%"
    lines = [
        "# نتائج الامتحان",
        "",
        f"{len(rows)} امتحانات، في كل منها {WORLDS} متاهة لم ترها الشبكة. الأرقام متوسطها، و«الأدنى» أسوأ امتحان.",
        "",
        "| الوظيفة | ما يُقاس | النتيجة | الأدنى | بعد التعطيل | ما عُطّل |",
        "|---|---|---|---|---|---|",
    ]
    for (name, what, cut), a, b, c in zip(NAMES, mean["whole"], low, mean["lesion"], strict=True):
        lines.append(f"| {name} | {what} | **{pct(a)}** | {pct(b)} | {pct(c)} | {cut} |")
    a, b, steps, longest = mean["all"]
    r1, r2, r3, r4 = mean["impulse"]
    lines += [
        "",
        f"كل المواقف معًا: يصيب في {pct(a)}، واندفاعه وحده في {pct(b)}.",
        f"ويكتفي بـ{steps:.1f} خطوة تفكير في المتوسط. ولو أُجبر على {PATIENCE} خطوة دائمًا لأصاب في {pct(longest)}.",
        f"الإغراء الملاصق: يرفضه حين يضرّ في {pct(r1)} ويقبله حين يكون الأفضل في {pct(r2)}. "
        f"والاندفاع وحده {pct(r3)} و{pct(r4)}.",
        "",
        "## يطيل التفكير حين تبعد النهاية",
        "",
        "| بُعد أفضل نهاية | خطوات التفكير | الصواب | الاندفاع وحده |",
        "|---|---|---|---|",
    ]
    for label, (k, good, first) in zip(("أقل من 5 خطوات", "5 إلى 12", "12 فأكثر"), mean["depth"], strict=True):
        lines.append(f"| {label} | {k:.1f} | {pct(good)} | {pct(first)} |")
    lines += ["", "## هل ثقته صادقة؟", "", "| قال إنه واثق بنسبة | أصاب فعلًا في | حصة المواقف |", "|---|---|---|"]
    moments = mean["said"][:, 2].sum()
    lines += [f"| {pct(s / n)} | {pct(g / n)} | {pct(n / moments)} |" for s, g, n in mean["said"] if n]
    return "\n".join(lines) + "\n"


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        text = report(list(pool.map(sit, SEEDS)))
    RESULTS.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
