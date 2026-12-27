"""يدرّب فص اللغة ويحفظ weights/language.npz، ويكتب النتائج في weights/language.md.

كل منطقة تمر بما يمر به الدماغ: تولد صغيرة، وتنمو خلاياها ما دام خطؤها ينخفض، ثم تُقلَّم اتصالاتها
الضعيفة، ثم تثبت. فعدد الخلايا والاتصالات ونصيب كل منطقة نتائج للحاجة، وليست أرقامًا مكتوبة.

القياس بتحقق متقاطع من 5 طيّات على الجذور: كل كلمة تُختبر مرة بشبكة لم ترَ جذرها، ولم ترها حتى في
قرارات النمو والتقليم. والدرجة للكلمة كاملة: حرف واحد خطأ أو حركة واحدة تُسقطها.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from language import AREAS, CONCEPTS, END, LETTERS, PARAMS, SLOTS, Shape, features, forward, recall, softmax
from train import DATA, FOLDS, WEIGHTS, held_out

BATCH, DECAY = 64, 1e-5
BORN, MOST = 16, 512  # خلايا كل منطقة عند ولادتها، وسقف الأمان
NEED = 0.01  # تنمو المنطقة ما دام النمو السابق خفّض خطأها 1% على الأقل
PRUNE, HARM = 0.3, 0.03  # يُقطع أضعف 30% من الاتصالات كل مرة، حتى يرتفع الخطأ 3%
GROW_EPOCHS, PRUNE_EPOCHS, SETTLE_EPOCHS = 3, 2, 20
FAST, SLOW = 3e-3, 1.5e-3
SURE = 0.9  # ثقة يُعتمد عليها، للتقرير وحده
#: حروف لا يغيّرها الصرف ولا تُزاد في وزن. تبديلها في التدريب يعلّم الشبكة أن حرف الجذر رمز متغيّر.
FREE = np.array([LETTERS.index(c) for c in "بجحخرشعغفقكهل"])

Rows = dict[str, np.ndarray]


def swap_letters(d: Rows, rng: np.random.Generator) -> Rows:
    """يبدّل حروف FREE تبديلًا واحدًا في المسموع والجواب معًا، في نصف الصفوف."""
    n = len(d["word"])
    table = np.tile(np.arange(END + 1, dtype=np.int8), (n, 1))
    on = np.flatnonzero(rng.random(n) < 0.5)
    table[on[:, None], FREE] = FREE[rng.permuted(np.tile(np.arange(len(FREE)), (len(on), 1)), axis=1)]
    row, word = np.arange(n)[:, None], d["word"].copy()
    word[:, :, 0] = table[row, word[:, :, 0]]
    return d | {"word": word, "letters": table[row, d["letters"]]}


def loss_and_grads(shape: Shape, p: Rows, d: Rows, decay: float) -> tuple[float, Rows]:
    """متوسط -log لاحتمال الجواب + تقليص الأوزان. للحرف طريقان، نسخ أو إضافة، ويُحسب مجموعهما."""
    word, n = d["word"], len(d["word"])
    x = features(shape, word, d["asked"], p["w1"].dtype)
    h, letters, choices = forward(shape, p, word, x)

    right = np.zeros(letters.shape, bool)  # كل طريق يعطي الحرف الصحيح
    right[:, :, :SLOTS] = (word[:, None, :, 0] == d["letters"][:, :, None]) & (word[:, None, :, 0] != END)
    right |= np.arange(SLOTS + END + 1) == SLOTS + d["letters"].astype(int)[:, :, None]
    prob = softmax(letters)
    credit = softmax(np.where(right, letters, -1e9))
    loss = -np.log((prob * right).sum(-1)).sum() / n

    row, slot = np.nonzero(d["choices"] >= 0)  # ما بعد نهاية الكلمة لا جواب له
    guess, target = softmax(choices), d["choices"][row, slot]
    loss -= np.log(guess[row, slot, target]).sum() / n
    d_choices = np.zeros_like(choices)
    d_choices[row, slot] = guess[row, slot]
    d_choices[row, slot, target] -= 1

    d_out = np.hstack([(prob - credit).reshape(n, -1), d_choices.reshape(n, -1)]) / n  # (N, Y)
    d_h = (d_out @ p["w2"].T) * (1 - h * h)
    grads = {"w1": x.T @ d_h, "b1": d_h.sum(0), "w2": h.T @ d_out, "b2": d_out.sum(0)}
    for k in ("w1", "w2"):
        loss += decay * (p[k] ** 2).sum()
        grads[k] = grads[k] + 2 * decay * p[k]
    return float(loss), grads


class Area:
    """منطقة واحدة تنمو وتُقلَّم وتتعلم."""

    def __init__(self, shape: Shape, neurons: int, rng: np.random.Generator) -> None:
        self.shape, self.rng = shape, rng
        self.p = {"b2": np.zeros(shape.outputs, np.float32)} | self._cells(neurons)
        self.live = {k: np.ones_like(self.p[k]) for k in ("w1", "w2")}
        self._forget_momentum()

    def _cells(self, n: int) -> Rows:
        return {
            "w1": self.rng.normal(0, 0.3, (self.shape.inputs, n)).astype(np.float32),
            "b1": np.zeros(n, np.float32),
            "w2": np.zeros((n, self.shape.outputs), np.float32),  # الوليدة لا تغيّر ما تعلّمته المنطقة
        }

    def _forget_momentum(self) -> None:
        self.m, self.s = ({k: np.zeros_like(v) for k, v in self.p.items()} for _ in range(2))
        self.t = 0

    @property
    def neurons(self) -> int:
        return len(self.p["b1"])

    @property
    def connections(self) -> int:
        return int(sum(v.sum() for v in self.live.values()))

    def grow(self, n: int) -> None:
        axis = {"w1": 1, "b1": 0, "w2": 0}
        for k, new in self._cells(n).items():
            self.p[k] = np.concatenate([self.p[k], new], axis[k])
            for store in (self.m, self.s):
                store[k] = np.concatenate([store[k], np.zeros_like(new)], axis[k])
            if k in self.live:
                self.live[k] = np.concatenate([self.live[k], np.ones_like(new)], axis[k])

    def prune(self) -> None:
        for k, live in self.live.items():
            size = np.abs(self.p[k])
            self.live[k] = live * (size > np.quantile(size[live > 0], PRUNE))
            self.p[k] = self.p[k] * self.live[k]

    def loss(self, d: Rows) -> float:
        return loss_and_grads(self.shape, self.p, d, 0.0)[0]

    def learn(self, d: Rows, epochs: int, start: float, end: float) -> None:
        """Adam، والسرعة تنزل خطيًا من start إلى end. الاتصال المقطوع لا يعود."""
        n = len(d["word"])
        size = min(BATCH, n)
        steps = epochs * (n // size)
        order = np.concatenate([self.rng.permutation(n)[: n // size * size] for _ in range(epochs)])
        for i, pick in enumerate(order.reshape(steps, size)):
            batch = swap_letters(take(d, pick), self.rng)
            loss, grads = loss_and_grads(self.shape, self.p, batch, DECAY)
            if not np.isfinite(loss):
                raise FloatingPointError(f"خسارة غير منتهية عند الخطوة {i}")
            self.t += 1
            rate = start + (end - start) * i / steps
            for k, g in grads.items():
                live = self.live.get(k, 1)
                self.m[k] = 0.9 * self.m[k] + 0.1 * g * live
                self.s[k] = 0.999 * self.s[k] + 0.001 * (g * live) ** 2
                step = (self.m[k] / (1 - 0.9**self.t)) / (np.sqrt(self.s[k] / (1 - 0.999**self.t)) + 1e-8)
                self.p[k] = ((self.p[k] - rate * step) * live).astype(np.float32)


def take(d: Rows, pick: np.ndarray) -> Rows:
    return {k: None if v is None else v[pick] for k, v in d.items()}


def develop(
    shape: Shape, d: Rows, rng: np.random.Generator, settle: int = SETTLE_EPOCHS
) -> tuple[Rows, dict[str, int]]:
    """ولادة ← نمو بحسب الحاجة ← تقليم ← تثبيت. الحاجة تُقاس على ثُمن الجذور."""
    aside = held_out(d["group"], 8, rng) == 0
    seen, check = take(d, ~aside), take(d, aside)
    area, before = Area(shape, BORN, rng), np.inf
    while True:
        area.learn(seen, GROW_EPOCHS, FAST, FAST)
        now = area.loss(check)
        if now > before * (1 - NEED) or area.neurons >= MOST:
            break
        before = now
        area.grow(area.neurons // 2)
    area.learn(seen, GROW_EPOCHS, FAST, SLOW)

    grown, best, harmed = area.connections, area.loss(check), 0
    kept = dict(area.p), dict(area.live)
    while harmed < 2:  # القياس يتذبذب، فضرر واحد لا يكفي للحكم
        area.prune()
        area.learn(seen, PRUNE_EPOCHS, SLOW, SLOW)
        now = area.loss(check)
        harmed = harmed + 1 if now > best * (1 + HARM) else 0
        if not harmed:
            kept, best = (dict(area.p), dict(area.live)), min(best, now)
    area.p, area.live = kept  # ما قُطع بعد آخر حال سليمة كان يُحتاج إليه، فيُستعاد
    area._forget_momentum()
    area.learn(d, settle, SLOW, 0.0)
    return area.p, {"neurons": area.neurons, "grown": grown, "connections": area.connections}


def load() -> dict[str, Rows]:
    with np.load(DATA / "language.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    said = d["said"]
    return {
        "wernicke": {
            "word": d["heard"],
            "asked": None,
            "letters": d["root"],
            "choices": d["concept"][:, None],
            "group": d["heard_group"],
        },
        "broca": {
            "word": d["verb"],
            "asked": d["wanted"],
            "letters": said[:, :, 0],
            "choices": said[:, :, 1],
            "group": d["verb_group"],
        },
    }


def folds(data: dict[str, Rows]) -> dict[str, np.ndarray]:
    """طيّة كل صف. الجدول واحد للمنطقتين، فالجذر المحجوب عن واحدة محجوب عن الأخرى."""
    groups = 1 + max(d["group"].max() for d in data.values())
    table = held_out(np.arange(groups), FOLDS, np.random.default_rng(0))
    return {a: table[d["group"]] for a, d in data.items()}


def run(job: tuple[str, int | None]):
    """يطوّر منطقة بلا الطيّة المطلوبة ويتنبأ بها. وبلا طيّة: على كل الصفوف، للحفظ."""
    name, fold = job
    data = load()
    d, out = data[name], folds(data)[name] == fold
    rng = np.random.default_rng([list(AREAS).index(name), FOLDS if fold is None else fold])
    p, size = develop(AREAS[name], take(d, ~out), rng)
    if fold is None:
        return p, size
    return out, *recall(AREAS[name], p, d["word"][out], None if d["asked"] is None else d["asked"][out])


def questions(d: Rows) -> tuple[np.ndarray, list[list[int]]]:
    """الأسئلة بلا تكرار، وصفوف كل سؤال: القاموس يقبل أحيانًا أكثر من جواب للسؤال نفسه."""
    n = len(d["word"])
    asked = np.zeros((n, 1), np.int8) if d["asked"] is None else d["asked"][:, None]
    _, first, which = np.unique(
        np.hstack([d["word"].reshape(n, -1), asked]), axis=0, return_index=True, return_inverse=True
    )
    rows: list[list[int]] = [[] for _ in first]
    for i, q in enumerate(which.ravel()):
        rows[q].append(i)
    return first, rows


def grade(data: dict[str, Rows], letters: Rows, choices: Rows, certainty: Rows) -> dict[str, np.ndarray]:
    """صواب كل سؤال (0 أو 1)، على شبكات لم ترَ جذره."""
    w, b = data["wernicke"], data["broca"]
    out: dict[str, np.ndarray] = {}

    first, rows = questions(w)
    guess, concept = letters["wernicke"][first], choices["wernicke"][first, 0]
    any_of = lambda test: np.array([any(test(q, r) for r in rs) for q, rs in enumerate(rows)])
    root = lambda q, r: (guess[q] == w["letters"][r]).all()
    kind = lambda q, r: concept[q] == w["choices"][r, 0]
    out["root"], out["concept"] = any_of(root), any_of(kind)
    out["understand"] = any_of(lambda q, r: root(q, r) and kind(q, r))
    waw, ya = LETTERS.index("و"), LETTERS.index("ي")
    same = lambda a: np.where(a == waw, ya, a)
    out["but_for_waw_ya"] = any_of(
        lambda q, r: kind(q, r) and (same(guess[q]) == same(w["letters"][r])).all()
    )
    out["weak"] = np.isin(w["letters"][first], (waw, ya)).any(1)
    clear = np.array([len({w["choices"][r, 0] for r in rs}) == 1 for rs in rows])

    fold = folds(data)
    first_b, rows_b = questions(b)
    vowels = np.where(letters["broca"] == END, -1, choices["broca"])
    match = lambda q, r: (
        (letters["broca"][q] == b["letters"][r]).all() and (vowels[q] == b["choices"][r]).all()
    )
    out["say"] = np.array([any(match(q, r) for r in rs) for q, rs in zip(first_b, rows_b, strict=True)])
    out["wanted"] = b["asked"][first_b]
    out["sure_understand"], out["sure_say"] = (
        certainty["wernicke"][first] > SURE,
        certainty["broca"][first_b] > SURE,
    )

    # القياس: المفهوم لا يُعطى، بل يُستخرج من كلمة مثال من جذر آخر لم يُرَ أيضًا
    rng, understood = np.random.default_rng(0), np.zeros(len(first_b), bool)
    for f in range(FOLDS):
        for c in range(len(CONCEPTS)):
            mine = np.flatnonzero((fold["broca"][first_b] == f) & (out["wanted"] == c))
            examples = np.flatnonzero((fold["wernicke"][first] == f) & clear & (w["choices"][first, 0] == c))
            understood[mine] = concept[rng.choice(examples, len(mine))] == c
    out["like"] = out["say"] & understood
    return out


def report(g: dict[str, np.ndarray], sizes: dict[str, dict[str, int]], source: str) -> str:
    pct = lambda v: f"{100 * v.mean():.1f}%"
    wrong = ~g["understand"]
    lines = [
        "# نتائج فص اللغة",
        "",
        f"المصدر: {source.removeprefix('بشر: ')}. نسبة الأجوبة الصحيحة تمامًا، على جذور لم ترها الشبكة.",
        "",
        "| القدرة | السؤال | الصواب | عدد الأسئلة |",
        "|---|---|---|---|",
        f"| الفهم (فيرنيكه) | كلمة ← مفهومها | {pct(g['concept'])} | {len(wrong)} |",
        f"| | كلمة ← جذرها | {pct(g['root'])} | {len(wrong)} |",
        f"| | كلمة ← الاثنان معًا | **{pct(g['understand'])}** | {len(wrong)} |",
        f"| الإنتاج (بروكا) | فعل ومفهوم ← كلمة | **{pct(g['say'])}** | {len(g['say'])} |",
        f"| الرمز (القياس) | مثال وفعل ← كلمة على مثاله | **{pct(g['like'])}** | {len(g['like'])} |",
        "",
        "## أين الخطأ",
        "",
        f"- الفهم في الجذور السالمة {pct(g['understand'][~g['weak']])}، وفي ما فيه واو أو ياء "
        f"{pct(g['understand'][g['weak']])}.",
        f"- {100 * (g['but_for_waw_ya'] & wrong).sum() / wrong.sum():.0f}% من أخطاء الفهم تبديل واو بياء فقط: "
        "«بَاتَ» من بيت و«فَاتَ» من فوت، ولا شيء في الصوت يفرّق بينهما.",
        "- الإنتاج: "
        + "، ".join(f"{CONCEPTS[c]} {pct(g['say'][g['wanted'] == c])}" for c in np.unique(g["wanted"]))
        + ".",
        "",
        f"## حين تتجاوز ثقة الشبكة {SURE}",
        "",
        "| القدرة | الصواب | كم من الأسئلة |",
        "|---|---|---|",
        *(
            f"| {title} | {pct(g[k][g[f'sure_{k}']])} | {pct(g[f'sure_{k}'])} |"
            for k, title in (("understand", "الفهم"), ("say", "الإنتاج"))
        ),
        "",
        "## الخلايا والاتصالات",
        "",
        "| المنطقة | الخلايا | نصيبها | الاتصالات بعد النمو | بعد التقليم | الباقي |",
        "|---|---|---|---|---|---|",
    ]
    total = sum(s["neurons"] for s in sizes.values())
    for name, s in sizes.items():
        lines.append(
            f"| `{name}` | {s['neurons']} | {100 * s['neurons'] / total:.0f}% | {s['grown']} | "
            f"{s['connections']} | {100 * s['connections'] / s['grown']:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    data = load()
    with np.load(DATA / "language.npz", allow_pickle=False) as f:
        source = f["source"]
    jobs = [(a, k) for k in (None, *range(FOLDS)) for a in AREAS]
    with ProcessPoolExecutor() as pool:
        done = dict(zip(jobs, pool.map(run, jobs), strict=True))
    letters = {a: np.zeros_like(d["letters"]) for a, d in data.items()}
    choices = {a: np.zeros_like(d["choices"]) for a, d in data.items()}
    certainty = {a: np.zeros(len(d["word"])) for a, d in data.items()}
    for (a, fold), result in done.items():
        if fold is not None:
            out, letters[a][out], choices[a][out], certainty[a][out] = result
    final = {a: done[a, None] for a in AREAS}
    g = grade(data, letters, choices, certainty)
    np.savez_compressed(
        WEIGHTS / "language.npz",
        **{f"{a}_{k}": final[a][0][k] for a in AREAS for k in PARAMS},
        **{f"score_{k}": np.float32(g[k].mean()) for k in ("understand", "say", "like")},
        source=source,
    )
    text = report(g, {a: final[a][1] for a in AREAS}, str(source))
    (WEIGHTS / "language.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
