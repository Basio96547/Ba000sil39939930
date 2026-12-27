"""تشريح القشرة: كم خلية وكم اتصالًا، وأين، وبأي كلفة. والتقليم بحسب الحاجة.

قانون واحد بوجهين. الخلية التي لا يتغير السلوك بغيابها تُزال، وما كانت تقوله في المتوسط يُضاف إلى عتبة
من يسمعها. والمخطِّط إن لم يجد ما يستغني عنه فهو أصغر من حاجته، فينمو.

التقرير: python -m pfc.anatomy
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from pfc import net, world

REGIONS = {
    "mem": "الذاكرة العاملة",
    "plan": "المخطِّط",
    "habit": "المسار الاندفاعي",
    "meta": "المراقبة",
}
THINK = 30  # خطوات التفكير عند قياس الحاجة
ALLOWED = 0.02  # أكبر انحراف متوسط يُسمح للتقليم أن يُحدثه في تقديراته
GROWTH = 24  # خلايا تُضاف إلى المخطِّط إن لم يستغنِ عن شيء


def neurons(p: net.Params) -> dict[str, int]:
    """المخطِّط نسخة واحدة تتكرر في كل خانة، فتُعدّ خلاياه مرة."""
    return {
        "mem": p["mem_h"].shape[0],
        "plan": p["plan_q"].shape[0],
        "habit": p["habit_b1"].size,
        "meta": p["meta_b1"].size,
    }


def connections(p: net.Params) -> dict[str, int]:
    return {r: sum(v.size for k, v in p.items() if k.startswith(r) and v.ndim == 2) for r in REGIONS}


def work(p: net.Params, thoughts: float, cells: int = world.SIZE**2) -> float:
    """عمليات الضرب والجمع في قرار واحد كما ينفذه cortex: الاندفاع والتخطيط في كل خانة، والمراقبة في خانته."""
    each = connections(p)
    once = each["mem"] + p["plan_m"].size + cells * (each["habit"] + p["plan_x"].size)
    return once + thoughts * cells * (p["plan_h"].size + p["plan_q"].size) + (thoughts + 1) * each["meta"]


def without(p: net.Params, region: str, i: int, usual: np.ndarray) -> net.Params:
    """الشبكة بعد إزالة الخلية i. usual: متوسط نشاط كل خلية في المنطقة."""
    q, n = dict(p), neurons(p)[region]
    if region == "mem":
        # خرج الخلية يصل بوابات الذاكرة نفسها، والمخطِّط
        q["mem_b"] = p["mem_b"] + usual[i] * p["mem_h"][i]
        q["plan_b"] = p["plan_b"] + usual[i] * p["plan_m"][i]
        inputs = [i, n + i, 2 * n + i]
        q["mem_x"] = np.delete(p["mem_x"], inputs, 1)
        q["mem_h"] = np.delete(np.delete(p["mem_h"], i, 0), inputs, 1)
        q["mem_b"] = np.delete(q["mem_b"], inputs)
        q["plan_m"] = np.delete(p["plan_m"], i, 0)
    elif region == "plan":
        rows, inputs = [d * n + i for d in range(5)], [i, n + i]
        q["plan_b"] = np.delete(p["plan_b"] + usual[i] * p["plan_h"][rows].sum(0), inputs)
        q["plan_qb"] = p["plan_qb"] + usual[i] * p["plan_q"][i]
        q["plan_h"] = np.delete(np.delete(p["plan_h"], rows, 0), inputs, 1)
        q["plan_x"], q["plan_m"] = np.delete(p["plan_x"], inputs, 1), np.delete(p["plan_m"], inputs, 1)
        q["plan_q"] = np.delete(p["plan_q"], i, 0)
    else:
        w1, b1, w2, b2 = (f"{region}_{k}" for k in ("w1", "b1", "w2", "b2"))
        q[b2] = p[b2] + usual[i] * p[w2][i]
        q[w1], q[b1], q[w2] = np.delete(p[w1], i, 1), np.delete(p[b1], i), np.delete(p[w2], i, 0)
    return {k: v.astype(p[k].dtype) for k, v in q.items()}


def grow(p: net.Params, extra: int, rng: np.random.Generator) -> net.Params:
    """خلايا جديدة في المخطِّط. تولد مستمعة وصامتة: لا يتغير السلوك حتى تتعلم أن تقول شيئًا."""
    q, old = dict(p), neurons(p)["plan"]
    new = old + extra
    slot = np.r_[np.arange(old), new + np.arange(old)]  # مكان القديم بين مداخل 2·new
    for k in ("plan_x", "plan_m", "plan_b", "plan_h", "plan_q"):
        v = p[k]
        if k == "plan_h":
            v = v.reshape(5, old, 2 * old)
            wide = np.zeros((5, new, 2 * new), v.dtype)
            wide[:, :old] = rng.normal(0, (5 * new) ** -0.5, (5, old, 2 * new))
            wide[:, :old, slot] = v
            q[k] = wide.reshape(5 * new, 2 * new)
        elif k == "plan_q":
            q[k] = np.concatenate([v, np.zeros((extra, 4), v.dtype)])
        elif k == "plan_b":
            q[k] = np.zeros(2 * new, v.dtype)
            q[k][slot] = v
        else:
            q[k] = rng.normal(0, len(v) ** -0.5, (len(v), 2 * new)).astype(v.dtype)
            q[k][:, slot] = v
    return q


def slow(p: net.Params, w: world.Worlds, heard: np.ndarray):
    """بعد التفكير ← (تقديره في كل حالة ممكنة (الحالات, 4)، متوسط نشاط خلايا الذاكرة والمخطِّط)."""
    m, _ = net.memory_forward(p, heard)
    e = net.plan_input(p, w.seen(), np.repeat(m, 2, 0))
    h = np.zeros(e.shape[:3] + (p["plan_q"].shape[0],), e.dtype)
    for _ in range(THINK):
        h, _ = net.think(p, e, h)
    h = h.reshape(-1, h.shape[3])[w.valid.ravel()]
    return net.values(p, h), {"mem": m.mean(0), "plan": h.mean(0)}


def small(p: net.Params, region: str, x: np.ndarray):
    """خرج المسار الاندفاعي أو المراقبة على مدخلات محفوظة، ومتوسط نشاط خلاياها."""
    out, (_, h) = net.mlp_forward(p, region, x)
    return net.sigmoid(out) if region == "meta" else out, {region: h.mean(0)}


def prune(p: net.Params, region: str, outcome: Callable, allowed: float) -> net.Params:
    """يزيل أقل خلايا المنطقة أثرًا، واحدة بعد واحدة، ما دام outcome(p) لا ينحرف أكثر من allowed.

    المرجع هو تقديره هو قبل التقليم، فلا حاجة إلى الحل الأمثل هنا.
    """
    before, usual = outcome(p)
    while neurons(p)[region] > 1:
        tries = [without(p, region, i, usual[region]) for i in range(neurons(p)[region])]
        harm = [float(np.sqrt(((outcome(t)[0] - before) ** 2).mean())) for t in tries]
        best = int(np.argmin(harm))
        if harm[best] > allowed:
            break
        p = tries[best]
        usual = outcome(p)[1]
    return p


def prune_by_need(p: net.Params, w: world.Worlds, heard: np.ndarray, allowed: float = ALLOWED) -> net.Params:
    """الذاكرة والمخطِّط والمسار الاندفاعي، بالقانون نفسه والحد نفسه."""
    around = net.look_around(w.seen())[w.valid.ravel()]
    for region in ("mem", "plan"):
        p = prune(p, region, lambda t: slow(t, w, heard), allowed)
    return prune(p, "habit", lambda t: small(t, "habit", around), allowed)


def needs(p: net.Params, seed: int) -> dict[str, dict[str, int]]:
    """الدماغ نفسه يُقلَّم في عوالم مختلفة الحاجات ← كم خلية بقيت في كل منطقة."""
    rng = np.random.default_rng(seed)
    full, narrow = world.make(24, rng), world.make(72, rng, 4)
    same = world.build(full.grid, np.zeros(24, int))
    lives = {
        "العالم الكامل": (full, world.cues(full.goal, 20, rng)),
        "الهدف لا يتغير أبدًا": (same, world.cues(same.goal, 20, rng, switch=0)),
        "عالم صغير، كل شيء فيه قريب": (narrow, world.cues(narrow.goal, 20, rng)),
    }
    return {name: neurons(prune_by_need(p, w, heard)) for name, (w, heard) in lives.items()}


def report(p: net.Params, lives: list[dict[str, dict[str, int]]], thoughts: float, patience: int) -> str:
    now, wires = neurons(p), connections(p)
    rng = np.random.default_rng(0)
    peak = grow(net.init(rng), GROWTH, rng)  # أكبر ما بلغته قبل التقليم الأخير
    lines = [
        "# تشريح القشرة",
        "",
        "| المنطقة | الخلايا عند ذروة النمو | بعد التقليم | حصتها | الاتصالات |",
        "|---|---|---|---|---|",
    ]
    for r, name in REGIONS.items():
        share = now[r] / sum(now.values())
        lines.append(f"| {name} | {neurons(peak)[r]} | {now[r]} | {share:.0%} | {wires[r]:,} |")
    before, after, most = sum(neurons(peak).values()), sum(now.values()), sum(connections(peak).values())
    lines += [
        f"| **المجموع** | {before} | {after} | 100% | {sum(wires.values()):,} (كانت {most:,}) |",
        "",
        "## كفاءة المعالجة",
        "",
        "| ضربة وجمعة لكل قرار، بالمليون | |",
        "|---|---|",
        f"| قبل التقليم، وتفكير ثابت {patience} خطوة | {work(peak, patience) / 1e6:.1f} |",
        f"| بعد التقليم، وتفكير ثابت {patience} خطوة | {work(p, patience) / 1e6:.1f} |",
        f"| بعد التقليم، ويتوقف حين يكتفي ({thoughts:.1f} خطوة في المتوسط) | {work(p, thoughts) / 1e6:.1f} |",
        "",
        "## الحاجة تحدد الحجم",
        "",
        "الدماغ المدرَّب نفسه يُقلَّم بالقانون نفسه والحد نفسه في عوالم مختلفة. الأرقام خلايا باقية، متوسط "
        f"{len(lives)} تجارب.",
        "",
        "| العالم | " + " | ".join(REGIONS[r] for r in ("mem", "plan", "habit")) + " |",
        "|---|---|---|---|",
    ]
    for name in lives[0]:
        left = [f"{np.mean([v[name][r] for v in lives]):.0f}" for r in ("mem", "plan", "habit")]
        lines.append(f"| {name} | " + " | ".join(left) + " |")
    lines += ["", "التقليم يُبقي خلية واحدة على الأقل، فالرقم 1 يعني أن المنطقة لا حاجة إليها."]
    return "\n".join(lines) + "\n"


def main() -> None:
    from pfc import exam  # هنا لا في الأعلى: التدريب يستورد هذا الملف ولا يحتاج الامتحان
    from pfc.cortex import PATIENCE, WEIGHTS, Prefrontal

    c, rng = Prefrontal.load(), np.random.default_rng(200)
    w = world.make(100, rng)
    for cue in world.cues(w.goal, 20, rng).transpose(1, 0, 2):
        c.hear(cue)
    thoughts = exam.everywhere(c, w)[2][w.valid].mean()
    with ProcessPoolExecutor(3) as pool:
        lives = list(pool.map(needs, [c.p] * 3, (200, 201, 202)))
    text = report(c.p, lives, thoughts, PATIENCE)
    WEIGHTS.with_name("anatomy.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
