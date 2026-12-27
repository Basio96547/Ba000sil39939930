"""يدرّب مناطق الجملة ويحفظ weights/sentence.npz، ويكتب النتائج في weights/sentence.md.

    python train_sentence.py                 التدريب والقياس: نحو ثلاث دقائق
    python train_sentence.py --exam <ملف>    امتحان الأوزان المحفوظة على بنك جمل آخر بصيغة conllu، ولا يحفظ شيئًا

كل منطقة تولد صغيرة، وتنمو ما دام خطؤها ينخفض، ثم تُقلَّم. وقرار النمو والتقليم على ثُمن الجمل.
القياس بتحقق متقاطع من 5 طيّات: كل جملة تُقال بشبكات لم ترَ الجملة التي أُخذت منها، وكل فعل يُصرَّف
بشبكة لم ترَ جذره. ولا تُدرَّب شبكة على نص مولَّد: كل الترتيب من جمل كتبها بشر.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import train_language as tl
from language import END as NO_LETTER
from language import recall, softmax
from nafs import forward
from sentence import (
    AGREE,
    CHOICES,
    END,
    INFLECT,
    MOODS,
    PAST,
    PERSON_OF,
    TOKENS,
    C,
    Speaker,
    T,
    Verb,
    arrange,
    asked,
    features,
    to_inflect,
)
from train import DATA, FOLDS, WEIGHTS, held_out

BATCH, DECAY = 64, 3e-4
#: التصريف أطول المناطق تدريبًا وأكثرها أمثلة. يُقاس بطيّتين من خمس، ومن نصف الصيغ، والمحفوظ يتعلّم منها كلها
SHARE, INFLECT_FOLDS = 2, 2
BORN, MOST = 2, 64  # خلايا المنطقة عند ولادتها، وسقف الأمان
NEED = 0.01  # تنمو ما دام النمو السابق خفّض الخطأ 1% على الأقل
PRUNE, HARM = 0.3, 0.03  # يُقطع أضعف 30% من الاتصالات كل مرة، حتى يرتفع الخطأ 3%
GROW, SETTLE = 1500, 5000  # خطوات
FAST, SLOW = 3e-3, 1e-3
LINKS = ("skip", "w1", "w2")
ACCENTS = re.compile("[\u064b-\u0652\u0670]")

AREAS = ("inflect", *CHOICES)

Rows = dict[str, np.ndarray]


# ————— المناطق الثلاث التي تختار: order وmood وagree —————


def loss_and_grads(p: Rows, x: np.ndarray, t: np.ndarray, decay: float) -> tuple[float, Rows]:
    """الإنتروبيا المتقاطعة + تقليص الأوزان. t أرقام الأجوبة (N,)."""
    n, (h, out) = len(x), forward(p, x)
    prob = softmax(out)
    loss = -np.log(prob[np.arange(n), t] + 1e-12).mean()
    d = prob.copy()
    d[np.arange(n), t] -= 1
    d /= n
    dh = (d @ p["w2"].T) * (1 - h * h)
    grads = {"skip": x.T @ d, "w1": x.T @ dh, "b1": dh.sum(0), "w2": h.T @ d, "b2": d.sum(0)}
    for k in LINKS:
        loss += decay / 2 * (p[k] ** 2).sum()
        grads[k] = grads[k] + decay * p[k]
    return float(loss), grads


class Chooser:
    """منطقة واحدة أثناء تعلّمها."""

    def __init__(self, n_x: int, n_y: int, rng: np.random.Generator) -> None:
        shapes = {"skip": (n_x, n_y), "w1": (n_x, 0), "b1": 0, "w2": (0, n_y), "b2": n_y}
        self.p = {k: np.zeros(s, np.float32) for k, s in shapes.items()}
        self.live = {k: np.ones_like(self.p[k]) for k in LINKS}
        self.rng = rng
        self.grow(BORN)

    def grow(self, new: int) -> None:
        """الخلايا الجديدة بلا أثر في البداية (خرجها صفر)، فلا يضيع ما تعلّمته المنطقة."""
        n_x, n_y = self.p["skip"].shape
        born = {
            "w1": self.rng.normal(0, 0.3, (n_x, new)).astype(np.float32),
            "b1": np.zeros(new, np.float32),
            "w2": np.zeros((new, n_y), np.float32),
        }
        for k, v in born.items():
            axis = 1 if k == "w1" else 0
            self.p[k] = np.concatenate([self.p[k], v], axis)
            if k in self.live:
                self.live[k] = np.concatenate([self.live[k], np.ones_like(v)], axis)

    def learn(self, x: np.ndarray, t: np.ndarray, steps: int, start: float, end: float) -> None:
        """Adam، والسرعة تنزل خطيًا من start إلى end. الاتصال المقطوع لا يعود."""
        m, s = ({k: np.zeros_like(v) for k, v in self.p.items()} for _ in range(2))
        for i in range(1, steps + 1):
            pick = self.rng.integers(0, len(x), BATCH)
            loss, grads = loss_and_grads(self.p, x[pick], t[pick], DECAY)
            if not np.isfinite(loss):
                raise FloatingPointError(f"خسارة غير منتهية عند الخطوة {i}")
            rate = start + (end - start) * i / steps
            for k, g in grads.items():
                live = self.live.get(k, 1)
                g = g * live
                m[k] = 0.9 * m[k] + 0.1 * g
                s[k] = 0.999 * s[k] + 0.001 * g * g
                step = (m[k] / (1 - 0.9**i)) / (np.sqrt(s[k] / (1 - 0.999**i)) + 1e-8)
                self.p[k] = ((self.p[k] - rate * step) * live).astype(np.float32)

    def prune(self) -> None:
        size = np.concatenate([np.abs(self.p[k][self.live[k] > 0]) for k in LINKS])
        cut = np.quantile(size, PRUNE)
        for k in LINKS:
            self.live[k] = self.live[k] * (np.abs(self.p[k]) > cut)
            self.p[k] = self.p[k] * self.live[k]

    def error(self, x: np.ndarray, t: np.ndarray) -> float:
        return loss_and_grads(self.p, x, t, 0.0)[0]

    @property
    def connections(self) -> int:
        return int(sum(v.sum() for v in self.live.values()))


def develop(x, t, group, n_y: int, rng: np.random.Generator) -> tuple[Rows, dict[str, int]]:
    """ولادة ← نمو بحسب الحاجة ← تقليم ← تثبيت على كل الجمل."""
    aside = held_out(group, 8, rng) == 0
    seen, check = (x[~aside], t[~aside]), (x[aside], t[aside])
    net, before = Chooser(x.shape[1], n_y, rng), np.inf
    while True:
        net.learn(*seen, GROW, FAST, SLOW)
        now = net.error(*check)
        if now > before * (1 - NEED) or len(net.p["b1"]) >= MOST:
            break
        before = now
        net.grow(len(net.p["b1"]))
    grown, best, harmed = net.connections, net.error(*check), 0
    kept = dict(net.p), dict(net.live)
    while harmed < 2 and net.connections > n_y:
        net.prune()
        net.learn(*seen, GROW, SLOW, SLOW)
        now = net.error(*check)
        harmed = harmed + 1 if now > best * (1 + HARM) else 0
        if not harmed:
            kept, best = (dict(net.p), dict(net.live)), min(best, now)
    net.p, net.live = kept
    net.learn(x, t, SETTLE, SLOW, 0.0)
    # خلية لا تصل بين شيئين لا تعمل، فلا تُحسب
    p, fed = net.p, (net.p["w1"] != 0).any(0)
    p["b2"] = p["b2"] + np.tanh(p["b1"][~fed]) @ p["w2"][~fed]
    works = fed & (p["w2"] != 0).any(1)
    p.update(w1=p["w1"][:, works], b1=p["b1"][works], w2=p["w2"][works])
    return p, {"neurons": int(works.sum()), "grown": grown, "connections": connections(p)}


def connections(p: Rows) -> int:
    return sum(int(np.count_nonzero(p[k])) for k in LINKS if k in p)


# ————— البيانات —————


def moments(d: Rows) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """لكل منطقة: المدخل، والجواب، ورقم الجملة المصدر. كل كلمة في كل جملة لحظة اختيار."""
    meaning, order = d["meaning"], d["order"]
    n, longest = order.shape
    said, last = np.zeros((longest + 1, n, len(TOKENS)), bool), np.full((longest + 1, n), -1)
    for i in range(longest):
        real = order[:, i] >= 0
        said[i + 1], last[i + 1] = said[i], last[i]
        said[i + 1][real, order[real, i]], last[i + 1][real] = True, order[real, i]
    length = (order >= 0).sum(1)
    clause, at = np.nonzero(np.arange(longest + 1) <= length[:, None])
    answer = np.where(at < length[clause], order[clause, np.minimum(at, longest - 1)], END)
    out = {
        "order": (
            features(meaning[clause], said[at, clause], last[at, clause]),
            answer.astype(int),
            d["group"][clause],
        )
    }
    clause, at, mood, person = d["form"].T
    x = features(to_inflect(meaning[clause], order[clause, at]), said[at, clause], last[at, clause])
    known = mood >= 0
    out["mood"] = x[known], mood[known].astype(int), d["group"][clause][known]

    k, who = len(d["phrase"]), np.arange(len(TOKENS)) == T["who"]
    pairs = features(d["phrase"], np.tile(who, (k, 1)), np.full(k, T["who"]))
    x = np.vstack([x[person >= 0], pairs])
    agreed = np.array(PERSON_OF)[np.concatenate([person[person >= 0], d["phrase_person"]])]
    group = np.concatenate([d["group"][clause][person >= 0], d["phrase_group"]])
    for i, name in enumerate(AGREE):
        out[name] = x, agreed[:, i], group
    return out


def verb_rows(d: Rows) -> Rows:
    """جداول التصريف صفوفًا، كما تنتظرها `train_language.Area`."""
    verb, mood, person = np.nonzero(d["inflected"][:, :, :, 0, 0] != -2)
    said, present = d["inflected"][verb, mood, person], d["present"][verb]
    return {
        "word": np.where((mood == PAST)[:, None, None], d["past"][verb], present),
        "asked": asked(present, mood, person),
        "letters": said[:, :, 0],
        "choices": said[:, :, 1],
        "group": d["family"][verb],
        "mood": mood,
        "person": person,
    }


def load() -> Rows:
    with np.load(DATA / "sentence.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def fold_of(group: np.ndarray) -> np.ndarray:
    return held_out(group, FOLDS, np.random.default_rng(0))


def fold_groups(d: Rows, fold: int | None) -> np.ndarray:
    """أرقام الجمل المصدر في الطيّة. الجملة كلها في طيّة واحدة: ترتيبها وصيغها وصفاتها."""
    every = np.unique(np.concatenate([d["group"], d["phrase_group"]]))
    return every[fold_of(every) == fold]


def run(job: tuple[str, int | None]):
    """يطوّر منطقة بلا الطيّة المطلوبة ويمتحنها بها. وبلا طيّة: على كل الصفوف، للحفظ."""
    name, fold = job
    d, rng = load(), np.random.default_rng([AREAS.index(name), FOLDS if fold is None else fold])
    if name == "inflect":
        rows = verb_rows(d)
        out = fold_of(rows["group"]) == fold
        rows = {k: rows[k] for k in ("word", "asked", "letters", "choices", "group")}
        seen = np.flatnonzero(~out)
        if fold is not None:
            seen = rng.choice(seen, len(seen) // SHARE, replace=False)
        # المحفوظ يرى ضعف الصيغ، فيثبت بنصف الدورات: عدد الخطوات نفسه
        settle = tl.SETTLE_EPOCHS // (1 if fold is not None else SHARE)
        p, size = tl.develop(INFLECT, tl.take(rows, seen), rng, settle)
        if fold is None:
            return p, size
        letters, vowels, _ = recall(INFLECT, p, rows["word"][out], rows["asked"][out])
        right = (letters == rows["letters"][out]).all(1)
        right &= (np.where(letters == NO_LETTER, -1, vowels) == rows["choices"][out]).all(1)
        return out, right
    x, t, group = moments(d)[name]
    test = np.isin(group, fold_groups(d, fold))
    p, size = develop(x[~test], t[~test], group[~test], CHOICES[name], rng)
    if fold is None:
        return p, size
    if name != "order":
        return test, forward(p, x[test])[1].argmax(1) == t[test]
    out = np.isin(d["group"], fold_groups(d, fold))
    return out, [[arrange(p, m, guard)[0] for guard in (True, False)] for m in d["meaning"][out]]


# ————— القياس —————


def parts_of(meaning: np.ndarray) -> tuple:
    """المكوّنات الحاضرة في المعنى، بلا تفاصيلها: ما يكفي جدولًا يحفظ أشيع ترتيب لكل حالة."""
    m = {k: int(meaning[i]) for k, i in C.items()}
    present = tuple(m[k] > 0 for k in ("whom_kind", "place_kind", "when", "negative"))
    joined = m["inside"], m["clause"] > 0, m["side"]
    return (m["who_kind"] == 1, m["what"] == 1, m["what"] > 0, *present, m["tense"], *joined)


def paths(d: Rows) -> list[list[int]]:
    return [row[row >= 0].tolist() for row in d["order"]]


class Habit:
    """خط الأساس: جدول بلا تعلّم، يعيد أكثر ترتيب تكرر مع المكوّنات نفسها.

    وإن لم يرَ مكوّنات الجملة المركّبة، يعود إلى أشيع ترتيب بلا نوع رابطها، حتى لا يُظلم في المقارنة.
    """

    def __init__(self, meanings: np.ndarray, orders: list[list[int]]) -> None:
        seen: dict[tuple, Counter] = defaultdict(Counter)
        for m, path in zip(meanings, orders, strict=True):
            for key in self._keys(m):
                seen[key][tuple(path)] += 1
        self.best = {k: c.most_common(1)[0][0] for k, c in seen.items()}

    @staticmethod
    def _keys(m: np.ndarray) -> tuple[tuple, ...]:
        *alone, inside, clause, side = parts_of(m)
        pieces = clause, side > 0  # ما يلزم أن يُقال
        return parts_of(m), (*alone, inside, *pieces), (*alone, *pieces)

    def get(self, m: np.ndarray) -> tuple[int, ...] | None:
        return next((self.best[k] for k in self._keys(m) if k in self.best), None)


def grade(meanings, truth, said, table, human) -> dict[str, float]:
    """human: كل ترتيب قاله بشر مع المكوّنات نفسها، فالعربية تقبل أكثر من ترتيب للمعنى."""
    pairs = list(zip(meanings, truth, said, strict=True))
    return {
        "words": np.mean([sorted(s) == sorted(t) for _, t, s in pairs]),
        "human": np.mean([tuple(s) in human[parts_of(m)] for m, _, s in pairs]),
        "exact": np.mean([s == t for _, t, s in pairs]),
        "table": np.mean([table.get(m) == tuple(t) for m, t, _ in pairs]),
    }


def joined(meanings: np.ndarray) -> np.ndarray:
    """أيّها جملة مركّبة، أو جزء من جملة مركّبة؟"""
    return (meanings[:, [C["inside"], C["clause"], C["side"]]] > 0).any(1)


def interval(gain: np.ndarray, group: np.ndarray, times: int = 10_000) -> tuple[float, float]:
    """مجال 95% لمتوسط gain. يُعاد السحب بالجملة المصدر كاملة، فالجمل القصيرة من مصدر واحد ليست مستقلة."""
    _, at = np.unique(group, return_inverse=True)
    total, size = np.bincount(at, gain), np.bincount(at)
    drawn = np.random.default_rng(0).integers(0, len(size), (times, len(size)))
    low, high = np.percentile(total[drawn].sum(1) / size[drawn].sum(1), [2.5, 97.5])
    return float(low), float(high)


def orders_heard(*sources) -> dict[tuple, set[tuple[int, ...]]]:
    out: dict[tuple, set] = defaultdict(set)
    for meanings, orders in sources:
        for m, path in zip(meanings, orders, strict=True):
            out[parts_of(m)].add(tuple(path))
    return out


def given(rows: Rows) -> np.ndarray:
    """«أَكَلَ» و«يَأْكُلُ» هما المدخل نفسه، فلا تُحسبان في الدرجة."""
    return (rows["person"] == PERSON_OF.index((3, 0, 0))) & (rows["mood"] < 2)


def measure(d: Rows, done: dict) -> tuple[dict[str, float], dict[str, float]]:
    truth, said, alone = paths(d), {}, {}
    table_hits = np.zeros(len(truth), bool)
    for k in range(FOLDS):
        out, guesses = done["order", k]
        for i, g in zip(np.flatnonzero(out), guesses, strict=True):
            said[i], alone[i] = g
        rest = np.flatnonzero(~out)
        table = Habit(d["meaning"][rest], [truth[i] for i in rest])
        for i in np.flatnonzero(out):
            table_hits[i] = table.get(d["meaning"][i]) == tuple(truth[i])
    human, every = orders_heard((d["meaning"], truth)), range(len(truth))
    none = Habit([], [])
    scores = grade(d["meaning"], truth, [said[i] for i in every], none, human)
    scores["table"] = table_hits.mean()
    exact = np.array([said[i] == truth[i] for i in every])
    scores["gain_low"], scores["gain_high"] = interval(exact.astype(float) - table_hits, d["group"])
    was = [i for i in every if T["كان"] in truth[i]]
    of_was = grade(d["meaning"][was], [truth[i] for i in was], [said[i] for i in was], none, human)
    scores |= {f"was_{k}": of_was[k] for k in ("words", "exact")} | {"was_table": table_hits[was].mean()}
    long = np.flatnonzero(joined(d["meaning"]))
    of_long = grade(d["meaning"][long], [truth[i] for i in long], [said[i] for i in long], none, human)
    scores |= {f"long_{k}": of_long[k] for k in ("words", "human", "exact")}
    scores["long_table"] = table_hits[long].mean()
    scores["unguarded"] = grade(d["meaning"], truth, [alone[i] for i in every], none, human)["words"]
    scores["mood"] = np.concatenate([done["mood", k][1] for k in range(FOLDS)]).mean()
    hits = [np.all([done[a, k][1] for a in AGREE], 0) for k in range(FOLDS)]
    scores["agree"] = np.concatenate(hits).mean()

    rows = verb_rows(d)
    right = np.zeros(len(rows["word"]), bool)
    asked_for = np.zeros(len(right), bool)
    for k in range(INFLECT_FOLDS):
        out, hits = done["inflect", k]
        right[out], asked_for[out] = hits, True
    asked_for &= ~given(rows)
    scores["inflect"], scores["inflect_count"] = right[asked_for].mean(), asked_for.sum()
    by_mood = {name: right[asked_for & (rows["mood"] == i)].mean() for i, name in enumerate(MOODS)}
    return {k: float(v) for k, v in scores.items()}, by_mood


def gap(mean: float, low: float, high: float) -> str:
    return f"{100 * mean:+.1f} (من {100 * low:+.1f} إلى {100 * high:+.1f})"


def report(d: Rows, s: dict[str, float], by_mood: dict[str, float], sizes: dict[str, dict[str, int]]) -> str:
    pct = lambda v: f"{100 * v:.1f}%"
    n, forms, was = len(d["meaning"]), d["form"], int((d["order"] == T["كان"]).any(1).sum())
    long = int(joined(d["meaning"]).sum())
    lines = [
        "# نتائج الجملة",
        "",
        f"{str(d['source']).removeprefix('بشر: ')}. كل جملة قيلت بشبكات لم ترَ مصدرها، وكل فعل صُرّف بشبكة لم ترَ جذره.",
        "",
        "| السؤال | الصواب | عدد الأسئلة |",
        "|---|---|---|",
        f"| هل قالت كل المعنى بأدواته الصحيحة، بلا زيادة ولا نقص؟ | **{pct(s['words'])}** | {n} |",
        f"| والسؤال نفسه بلا الحارس الذي يمنعها أن تنتهي قبل إكمال المعنى | {pct(s['unguarded'])} | {n} |",
        f"| هل رتّبته ترتيبًا يقوله بشر مع المكوّنات نفسها؟ | **{pct(s['human'])}** | {n} |",
        f"| هل طابقت ترتيب الكاتب نفسه تمامًا؟ | {pct(s['exact'])} | {n} |",
        f"| للمقارنة: جدول يعيد أشيع ترتيب للمكوّنات نفسها، بلا تعلّم | {pct(s['table'])} | {n} |",
        f"| الفرق عن الجدول بالنقاط، ومجاله 95% | {gap(s['exact'] - s['table'], s['gain_low'], s['gain_high'])} | {n} |",
        f"| جمل «كان» وحدها: المعنى كاملًا بأدواته | {pct(s['was_words'])} | {was} |",
        f"| جمل «كان» وحدها: ترتيب الكاتب نفسه، والجدول {pct(s['was_table'])} | {pct(s['was_exact'])} | {was} |",
        f"| الجمل المركّبة وأجزاؤها: المعنى كاملًا بأدواته | {pct(s['long_words'])} | {long} |",
        f"| الجمل المركّبة وأجزاؤها: ترتيب يقوله بشر | {pct(s['long_human'])} | {long} |",
        f"| الجمل المركّبة وأجزاؤها: ترتيب الكاتب نفسه، والجدول {pct(s['long_table'])} | {pct(s['long_exact'])} | {long} |",
        f"| هل اختارت صيغة الفعل الصحيحة؟ | **{pct(s['mood'])}** | {(forms[:, 2] >= 0).sum()} |",
        f"| هل وافق الفعل أو الصفة صاحبه؟ | **{pct(s['agree'])}** | {(forms[:, 3] >= 0).sum() + len(d['phrase'])} |",
        f"| هل صرّفت الفعل صوتًا صوتًا بلا خطأ؟ | **{pct(s['inflect'])}** | {s['inflect_count']:.0f} |",
        "",
        "المطابقة التامة لها سقف: الكاتب يقدّم المكان أو الفاعل حين يريد، ولا شيء في المعنى يقول ذلك.",
        "",
        "التصريف بحسب الصيغة: " + "، ".join(f"{k} {pct(v)}" for k, v in by_mood.items()) + ".",
        "",
        "## الخلايا والاتصالات",
        "",
        "| المنطقة | الخلايا | الاتصالات بعد النمو | بعد التقليم |",
        "|---|---|---|---|",
        *(f"| `{a}` | {z['neurons']} | {z['grown']} | {z['connections']} |" for a, z in sizes.items()),
    ]
    return "\n".join(lines) + "\n"


# ————— امتحان خارجي —————

#: شروط النجاح، كُتبت قبل أول تشغيل للامتحان. وفوقها: الترتيب التام أفضل من الجدول
CLAIMS = {"words": 0.9, "human": 0.9, "mood": 0.9, "agree": 0.9, "verb": 0.85}
#: وللجمل المركّبة وحدها، كُتبت بعد قياسها على PUD وقبل أول امتحان لها هنا
LONG_CLAIMS = {"words": 0.9, "human": 0.85}


def exam(path: Path) -> str:
    """بنك جمل من كتّاب آخرين حلّله لغويون آخرون. يُقرأ هنا فقط ولا يُنسخ منه شيء إلى المستودع."""
    from build_sentence import UNIMORPH, UNIMORPH_SHA, clauses, download, principal, sentences, tables

    speaker, d = Speaker.load(), load()
    verbs = {k: principal(v) for k, v in tables(download(UNIMORPH, UNIMORPH_SHA)).items()}
    trees = enumerate(sentences(path.read_text(encoding="utf-8")))
    source, found = zip(*((number, c) for number, words in trees for c in clauses(words)), strict=True)
    meanings, truth = [c[0] for c in found], [c[1] for c in found]
    said = [arrange(speaker.nets["order"], m)[0] for m in meanings]
    human = orders_heard((d["meaning"], paths(d)), (meanings, truth))
    table = Habit(d["meaning"], paths(d))
    s = grade(meanings, truth, said, table, human)
    rows = zip(meanings, truth, said, strict=True)
    gain = np.array([(g == t) - (table.get(m) == tuple(t)) for m, t, g in rows], float)

    hits: dict[str, list[bool]] = {"mood": [], "agree": [], "verb": []}
    for m, order, forms, words in found:
        for at, mood, person in forms:
            guess = speaker.form(m, order[:at], order[at])
            hits["mood"] += [guess[0] == mood] if mood >= 0 else []
            hits["agree"] += [guess[1] == person] if person >= 0 else []
            pair = verbs.get(words[at].lemma)
            if (
                order[at] == T["what"]
                and words[at].has.get("Voice") == "Act"
                and pair
                and mood >= 0 <= person
            ):
                word = speaker.inflect(Verb(*pair), *guess[:2])[0]  # الصيغة والشخص من الشبكة، لا من الجواب
                hits["verb"].append(bare(word) == bare(words[at].text))
    names = {
        "words": "المعنى كاملًا بأدواته",
        "human": "ترتيب يقوله بشر",
        "exact": "ترتيب الكاتب نفسه",
        "table": "الجدول بلا تعلّم",
    }
    lines = [f"{names[k]}: {v:.1%} من {len(found)}" for k, v in s.items()]
    lines.append(f"الفرق عن الجدول، ومجاله 95%: {gap(gain.mean(), *interval(gain, np.array(source)))}")
    was = [i for i, t in enumerate(truth) if T["كان"] in t]
    of_was = grade(*([seq[i] for i in was] for seq in (meanings, truth, said)), table, human)
    lines.append(
        f"جمل «كان» وحدها، {len(was)}: المعنى {of_was['words']:.1%}، والترتيب {of_was['exact']:.1%}، والجدول {of_was['table']:.1%}"
    )
    long = np.flatnonzero(joined(np.array(meanings)))
    of_long = grade(*([seq[i] for i in long] for seq in (meanings, truth, said)), table, human)
    lines.append(
        f"المركّبة وأجزاؤها، {len(long)}: المعنى {of_long['words']:.1%}، وترتيب بشر {of_long['human']:.1%}، والترتيب {of_long['exact']:.1%}، والجدول {of_long['table']:.1%}"
    )
    titles = {"mood": "صيغة الفعل", "agree": "الموافقة", "verb": "الفعل مكتوبًا كما كتبه الكاتب"}
    return "\n".join(lines + [f"{titles[k]}: {np.mean(v):.1%} من {len(v)}" for k, v in hits.items()])


def bare(word: str) -> str:
    """بلا تشكيل، وبهمزات موحّدة: الجرائد تكتب «ان» و«أن» سواء."""
    return ACCENTS.sub("", word).translate(str.maketrans("أإآٱى", "ااااي"))


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--exam":
        print(exam(Path(sys.argv[2])))
        return
    if len(sys.argv) > 1:
        raise SystemExit("الاستعمال: python train_sentence.py [--exam ملف.conllu]")
    d = load()
    folds = {a: INFLECT_FOLDS if a == "inflect" else FOLDS for a in AREAS}
    jobs = [(a, k) for a in AREAS for k in (None, *range(folds[a]))]
    with ProcessPoolExecutor() as pool:
        done = dict(zip(jobs, pool.map(run, jobs), strict=True))
    scores, by_mood = measure(d, done)
    final = {a: done[a, None] for a in AREAS}
    np.savez_compressed(
        WEIGHTS / "sentence.npz",
        **{f"{a}_{k}": v for a in AREAS for k, v in final[a][0].items()},
        **{f"score_{k}": np.float32(v) for k, v in scores.items()},
        source=d["source"],
    )
    text = report(d, scores, by_mood, {a: final[a][1] for a in AREAS})
    (WEIGHTS / "sentence.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
