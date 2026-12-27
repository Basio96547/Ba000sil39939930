"""يدرّب شبكتي الحُصين ويحفظهما في weights/hippocampus.npz، ثم يمتحنه ويكتب weights/hippocampus.md.

    python train_hippocampus.py

البنية لا تُكتب باليد: لكل مخرج منطقة مستقلة، تأخذ من الخلايا ما تحتاجه مهمتها، ثم تُقطع كل وصلة لا
تنفعها. الحَكَم في الحالين حيوات لم تتدرب عليها المنطقة، والقاعدة: الأصغر ما دام لا يخسر بوضوح.

الامتحان على الأوزان المحفوظة نفسها، بحيوات جديدة ومدن لم يقع مثلها في التدريب. ويُعاد للمقارنة
بالقانون الحقيقي للعالم بدل الشبكة (السقف: ما بعده حظ لا يُتوقع)، وبذاكرة ممحوّة، وبشبكة من كتلة
واحدة بلا مناطق.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from itertools import repeat

import numpy as np

import build_data
from hippocampus import CITY, DECISION, LIFE, NETS, Hippocampus
from nafs import Net
from train import DATA, DECAY_RULES, WEIGHTS, Params, fit, held_out, linear, r2

PEOPLE, PAST, FUTURE = 1000, 10, 10
MEMORIES, KNOWN, BLUR = 1000, 7, 0.05  # الاستدعاء: 7 تفاصيل من 13، وكل تفصيل بخطأ 0.05
CONTENT = LIFE.index("رضا")
CELLS = (0, 2, 4, 8, 16)  # ما يُجرَّب لكل منطقة. بلا خلايا تعني علاقة خطية تكفيها
CUT = 0.25


class TrueLaw:
    """القانون الذي صنع العالم، مكان الشبكة. لا يعرف الحظ ولا ظروف المستقبل."""

    def __init__(self, rule: Callable, x_mean: np.ndarray) -> None:
        self.rule, self.x_mean = rule, x_mean

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.stack(self.rule(*x.T), 1)


def leanest(tried: list[tuple[Params, np.ndarray]]) -> tuple[Params, np.ndarray]:
    """أول شبكة، والترتيب من الأصغر، لا يزيد خطؤها عن الأفضل بأكثر من خطأ معياري واحد."""
    best = min((err for _, err in tried), key=np.mean)
    return next(t for t in tried if (t[1] - best).mean() <= (t[1] - best).std() / len(best) ** 0.5)


def cut(p: Params) -> Params:
    """يقطع أضعف رُبع الوصلات الباقية. قوة الوصلة أثرها في المخرج: المارّة بخلية تُضرب في وزن خروجها."""
    power = {"skip": np.abs(p["skip"]), "w1": np.abs(p["w1"] * p["w2"].T)}
    alive = np.concatenate([v[v > 0] for v in power.values()])
    p = p | {k: np.where(v > np.quantile(alive, CUT), p[k], 0) for k, v in power.items()}
    cells = p["w1"].any(axis=0)  # خلية بلا مدخل تموت
    return p | {"w1": p["w1"][:, cells], "b1": p["b1"][cells], "w2": p["w2"][cells]}


def grow(x: np.ndarray, y: np.ndarray, group: np.ndarray, seed: int) -> Params:
    """منطقة واحدة لمخرج واحد، y بشكل (N, 1): تنمو بقدر حاجتها، ثم تُقلَّم، ثم تتدرب على الكل."""
    rng = np.random.default_rng(seed)
    judge = held_out(group, 5, rng) == 0
    names = {"x_names": np.arange(x.shape[1]), "y_names": np.arange(1), "source": np.array("")}

    def trial(**how) -> tuple[Params, np.ndarray]:
        p = fit(x[~judge], y[~judge], group[~judge], DECAY_RULES, rng, **how)
        return p, ((Net(p | names).predict(x[judge]) - y[judge]) ** 2)[:, 0]

    tried = [leanest([trial(hidden=c) for c in CELLS])]
    while tried[-1][0]["skip"].any() or len(tried[-1][0]["w2"]):  # حتى آخر وصلة، ثم يُختار من كل المسار
        tried.append(trial(start=cut(tried[-1][0])))
    # بذرة واحدة لكل المناطق: تقسيم واحد، فمعايرة مدخلات واحدة، فتجتمع في شبكة واحدة
    return fit(x, y, group, DECAY_RULES, np.random.default_rng(0), start=leanest(tried[::-1])[0])


def join(regions: list[Params]) -> Params:
    """المناطق جنبًا إلى جنب في شبكة واحدة: خلية كل منطقة تصل إلى مخرجها وحده."""
    first = regions[0]
    assert all(np.array_equal(r[k], first[k]) for r in regions for k in ("x_mean", "x_std"))
    w2 = np.zeros((sum(len(r["w2"]) for r in regions), len(regions)), np.float32)
    row = 0
    for j, r in enumerate(regions):
        w2[row : row + len(r["w2"]), j] = r["w2"][:, 0]
        row += len(r["w2"])
    side = {
        k: np.concatenate([r[k] for r in regions], -1) for k in ("skip", "w1", "b1", "b2", "y_mean", "y_std")
    }
    return side | {"w2": w2, "x_mean": first["x_mean"], "x_std": first["x_std"]}


def train(pool: Executor) -> dict[str, Net]:
    """يحفظ الشبكتين، ويعيد للمقارنة نظيرتيهما من كتلة واحدة."""
    with np.load(DATA / "hippocampus.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    out, block = {}, {}
    for n in NETS:
        x, y, group = (d[f"{n}_{k}"] for k in ("x", "y", "group"))
        meta = {k: d[f"{n}_{k}"] for k in ("x_names", "y_names", "source")}
        columns = np.split(y, y.shape[1], axis=1)
        net = join(list(pool.map(grow, repeat(x), columns, repeat(group), range(len(columns)))))
        out |= {f"{n}_{k}": v for k, v in (net | meta).items()}
        block[n] = Net(fit(x, y, group, DECAY_RULES, np.random.default_rng(0)) | meta)
    WEIGHTS.mkdir(exist_ok=True)
    np.savez_compressed(WEIGHTS / "hippocampus.npz", **out)
    return block


def size(net: Net) -> tuple[int, int]:
    """عدد الخلايا، وعدد الوصلات الحية، وهو عدد عمليات الضرب التي يحتاجها كل توقع."""
    return len(net.params["b1"]), sum(np.count_nonzero(net.params[k]) for k in ("skip", "w1", "w2"))


def exam_recall(rng: np.random.Generator) -> float:
    states, decisions, around, _ = build_data.lives(MEMORIES // PAST, PAST, rng)
    h = Hippocampus()
    for person in range(len(states)):
        for t in range(PAST):
            h.remember(states[person, t], decisions[person, t], around[person, t], states[person, t + 1])
    right = 0
    for i, memory in enumerate(h.before):
        cue = np.clip(memory + rng.normal(0, BLUR, len(memory)), 0, 1)
        cue[rng.choice(len(cue), len(cue) - KNOWN, replace=False)] = np.nan
        right += h.recall(cue) == i
    return right / MEMORIES


def exam_imagination(people: int, seed: int, year: Net | TrueLaw | None = None, memory: bool = True) -> dict:
    """كل شخص عاش 10 سنوات يتذكرها، ويُسأل عن 10 قادمة، وعن قرار آخر فيها، وعن قرار آخر في ماضيه.
    `year` يحل محل الشبكة المحفوظة.

    يعيد لكل قدرة R² لكل جانب من الحياة (5,)، و`choice` نسبة الاختيار الصحيح بين خطتين، و`inside` كم مرة
    وقع الواقع داخل المدى الذي تتخيله 80% من المستقبلات.
    """
    rng = np.random.default_rng(seed)
    states, decisions, around, luck = build_data.lives(people, PAST + FUTURE, rng)
    others = build_data.lives(people, FUTURE, rng)[1]  # خطط أناس آخرين: القرار البديل
    when = rng.integers(0, PAST, people)
    instead = rng.random((people, len(DECISION)))

    # ما يقع فعلًا في العالم، بالظروف والحظ أنفسهما وقرار مختلف
    other_end = states[:, PAST]
    for t in range(FUTURE):
        other_end = build_data.live(other_end, others[:, t], around[:, PAST + t], luck[:, PAST + t])
    other_now = states[:, 0]
    for t in range(PAST):
        chosen = np.where((when == t)[:, None], instead, decisions[:, t])
        other_now = build_data.live(other_now, chosen, around[:, t], luck[:, t])

    said = {k: np.zeros((people, len(LIFE))) for k in ("future", "decision", "what_if")}
    chose, inside = np.zeros(people, bool), np.zeros((people, len(LIFE)), bool)
    for i in range(people):
        h = Hippocampus()
        if year is not None:
            h.nets["year"] = year
        if memory:
            for t in range(PAST):
                h.remember(states[i, t], decisions[i, t], around[i, t], states[i, t + 1])
        now, plan, k = states[i, PAST], decisions[i, PAST:], when[i]
        ends = h.imagine(now, plan)[:, -1]
        said["future"][i] = end = ends.mean(0)
        low, high = np.quantile(ends, (0.1, 0.9), axis=0)
        inside[i] = (low <= states[i, -1]) & (states[i, -1] <= high)
        said["decision"][i] = h.imagine(now, others[i])[:, -1].mean(0) - end
        chose[i] = h.decide(now, [plan, others[i]])
        if memory:
            said["what_if"][i] = h.what_if(k, instead[i])[-1] - states[i, PAST]
        else:  # يعرف قراراته من غير ذاكرة، ولا يعرف ظروفه ولا حظه
            past = decisions[i, k:PAST].copy()
            real = h.imagine(states[i, k], past)[:, -1].mean(0)
            past[0] = instead[i]
            said["what_if"][i] = h.imagine(states[i, k], past)[:, -1].mean(0) - real

    # القرار و«ماذا لو» يُقاسان على الفرق الذي أحدثه القرار، لا على الحال كلها: الحال يصيبها من يقول «لا فرق»
    true = {
        "future": states[:, -1],
        "decision": other_end - states[:, -1],
        "what_if": other_now - states[:, PAST],
    }
    scores = {k: r2(true[k], said[k]) for k in said}
    return scores | {
        "choice": np.mean(chose == (true["decision"][:, CONTENT] > 0)),
        "no_change": r2(states[:, -1], states[:, PAST]),
        "inside": inside.mean(),
    }


def exam_city(seed: int, block: Net) -> dict[str, np.ndarray]:
    parts, true = build_data.cities(PEOPLE, np.random.default_rng(seed), unbuilt=True)
    h = Hippocampus()
    with np.load(DATA / "hippocampus.npz", allow_pickle=False) as f:
        line = linear(f["city_x"], f["city_y"], parts)
    law = TrueLaw(build_data.city, h.nets["city"].x_mean)
    return {
        "net": r2(true, np.stack([h.imagine_city(p) for p in parts])),
        "law": r2(true, law.predict(parts)),
        "block": r2(true, np.clip(block.predict(parts), 0, 1)),
        "line": r2(true, line),
    }


def report(block: dict[str, Net], pool: Executor) -> str:
    recall, nets = exam_recall(np.random.default_rng(0)), Hippocampus().nets
    # البذرة نفسها: الناس أنفسهم في الامتحانات الأربعة
    law_net = TrueLaw(build_data.year, nets["year"].x_mean)
    exams = [{}, {"year": law_net}, {"memory": False}, {"year": block["year"]}]
    net, law, amnesia, lump = (
        e.result() for e in [pool.submit(exam_imagination, PEOPLE, 1, **k) for k in exams]
    )
    town = exam_city(2, block["city"])

    def row(ask: str, key: str, how: str) -> str:
        others = " | ".join(f"{np.mean(e[key]):.1%}" for e in (law, amnesia, lump))
        return f"| {ask} | **{np.mean(net[key]):.1%}** | {others} | {how} |"

    def regions(name: str) -> list[str]:
        out, p = [], nets[name].params
        for j, y in enumerate(nets[name].y_names):
            cells = p["w2"][:, j] != 0
            w1, skip = p["w1"][:, cells] != 0, p["skip"][:, j] != 0
            used = np.array(nets[name].x_names)[skip | w1.any(axis=1)]
            out.append(f"| {y} | {cells.sum()} | {skip.sum() + w1.sum() + cells.sum()} | {'، '.join(used)} |")
        return out

    def sizes(name: str, title: str) -> str:
        (c, w), (block_c, block_w) = size(nets[name]), size(block[name])
        return f"- {title}: {c} خلية و{w} وصلة. والكتلة الواحدة: {block_c} خلية و{block_w} وصلة."

    def each(names, values) -> str:
        return "، ".join(f"{n} {v:.0%}" for n, v in zip(names, values, strict=True))

    return (
        "\n".join(
            [
                "# نتائج الحُصين",
                "",
                f"على {PEOPLE} شخص جديد و{PEOPLE} مدينة لم يقع مثلها في التدريب. العالم مصنوع من قواعد معلنة في",
                "`build_data.py`، فهذه النسب تقيس القدرة على التذكر والتخيل فيه، **لا** دقة التنبؤ بحياة إنسان حقيقي.",
                "",
                "- **السقف**: نتيجة القانون الذي صنع العالم نفسه. ما بعده حظ وظروف لم تقع بعد.",
                "- **بلا ذاكرة**: الشبكة نفسها بعد محو الذكريات.",
                "- **كتلة واحدة**: شبكة بلا مناطق ولا تقليم، من 16 خلية مشتركة.",
                "",
                "| السؤال | الحُصين | السقف | بلا ذاكرة | كتلة واحدة | المقياس |",
                "|---|---|---|---|---|---|",
                f"| أي ذكرى هذه؟ | **{recall:.1%}** | — | — | — | الصحيح من {MEMORIES} ذكرى، والتلميح {KNOWN}"
                f" تفاصيل من 13 وبخطأ {BLUR} |",
                row("كيف ستكون حياته بعد 10 سنوات؟", "future", "R² لحاله في السنة العاشرة"),
                row("ماذا سيحدث إذا اتخذ قرارًا آخر؟", "decision", "R² للفرق الذي يصنعه القرار بعد 10 سنوات"),
                row("أي القرارين أرضى له؟", "choice", "نسبة الاختيار الصحيح، والتخمين 50%"),
                row("ماذا لو كان قراره مختلفًا؟", "what_if", "R² للفرق في حاله اليوم"),
                f"| كيف ستكون مدينة لم تُبنَ؟ | **{town['net'].mean():.1%}** | {town['law'].mean():.1%} | — |"
                f" {town['block'].mean():.1%} | R² لأبراج على البحر، ولم يرَ اجتماعهما |",
                "",
                f"خط أساس للسؤال الثاني: من يقول «لن يتغير شيء» يصل إلى {net['no_change'].mean():.1%}. وللمدينة:"
                f" نموذج خطي يصل إلى {town['line'].mean():.1%}.",
                "",
                f"المدى الذي يتخيله لـ80% من المستقبلات يحوي الواقع في {net['inside']:.0%} من المرات: ما زال أوثق مما يجب.",
                "",
                "## كل جانب",
                "",
                f"- بعد 10 سنوات: {each(LIFE, net['future'])}",
                f"- أثر القرار: {each(LIFE, net['decision'])}",
                f"- ماذا لو: {each(LIFE, net['what_if'])}",
                f"- المدينة: {each(CITY, town['net'])}",
                "",
                "## البنية التي نمت",
                "",
                sizes("year", "شبكة السنة"),
                sizes("city", "شبكة المدينة"),
                "",
                "| المنطقة | الخلايا | الوصلات | ما تتصل به |",
                "|---|---|---|---|",
                *regions("year"),
                *regions("city"),
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        text = report(train(pool), pool)
    (WEIGHTS / "hippocampus.md").write_text(text, encoding="utf-8")
    print(text)
