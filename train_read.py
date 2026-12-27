"""يدرّب منطقة القراءة. لا يُدرَّب على جملة ولا على كلمة من امتحان الصحف (`exam_read.py`).

    python train_read.py learn <new|all>    new: يحجب عُشر الأصول وإخوتها ليُمتحن بها. all: الأوزان التي تُحفظ

التعلّم: كل كلمة تُقرأ خطوة خطوة، وفي كل خطوة يُقاس احتمال الصوت الصحيح. ونصف الكلمات تُلصق بها في التدريب لواصق
الكتابة (وَ، بِ، لِ، سَ، والضمائر)، فتتعلّم أن تتركها. الانتشار الخلفي مكتوب باليد، والاتصالات الضعيفة تُقصّ أثناء التعلّم.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

import read as rd
from build_read import AFTER, BEFORE, encode, group_of
from read import BLANK, END, INPUTS, KINDS, OUTPUTS, ROUTES, SEEN, SPOKEN, TOOL, VERB, WRITTEN, Params, State

HERE = Path(__file__).parent
CELLS, EPOCHS, BATCH, LR = (768, 256), 14, 512, 2e-3
CUT, CUT_FROM, CUT_TO = 0.7, 0.35, 0.7  # يُقصّ 70% من الاتصالات تدريجيًا بين ثلث التعلّم وثلثيه
GLUE = 0.5
Rows = dict[str, np.ndarray]
_NUM = {c: i for i, c in enumerate(SEEN)}
_LAM, _ALEF, _HA, _TA, _YA = (_NUM[c] for c in "لاهتي")


def load() -> Rows:
    with np.load(HERE / "data" / "read.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files if k != "source"}


def held_out(d: Rows, part: int = 10) -> np.ndarray:
    """عُشر المجموعات، ثابت."""
    order = np.random.default_rng(0).permutation(d["group"].max() + 1)
    return (order[d["group"]] % part == 0) & (d["group"] >= 0)


def glue(seen: np.ndarray, kind: np.ndarray, flags: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """يلصق ما يلصقه الناس في الكتابة. إملاء فقط: لِ + البيت = للبيت، ومدرسة + ها = مدرستها."""
    out = seen.copy()
    for i in np.flatnonzero((rng.random(len(seen)) < GLUE) & (flags & 8 == 0)):
        word = [int(c) for c in seen[i] if c != BLANK]
        side = rng.random()
        if side < 0.65:
            can = BEFORE[group_of(kind[i], flags[i])]
            pre = [_NUM[c] for c in can[rng.integers(len(can))]]
            if flags[i] & 1 and pre[-1] == _LAM:
                word = word[1:]
            word = pre + word
        if side > 0.45 and flags[i] & 4 and not flags[i] & 1:
            if kind[i] != VERB and word[-1] == _HA:
                word[-1] = _TA
            elif word[-1] == _YA and rng.random() < 0.5:
                word[-1] = _ALEF
            suf = AFTER[rng.integers(len(AFTER))]
            word += [_NUM[c] for c in suf if suf != "ني" or kind[i] == VERB]
        if len(word) <= WRITTEN:
            out[i] = BLANK
            out[i, : len(word)] = word
    return out


def lessons(d: Rows, seen: np.ndarray) -> Rows:
    """كل خطوات كل الكلمات: المدخلات المشتعلة، والطرق المتاحة، والجواب."""
    s = State.start(seen)
    parts = [(rd.active(s), np.full((len(seen), ROUTES), -2, np.int16), d["kind"].astype(np.int16), np.full(len(seen), -1, np.int16))]
    size = np.where(d["kind"] == TOOL, -1, (d["letters"] != END).sum(1))
    s.kind = d["kind"].astype(np.int16)
    for t in range(1, SPOKEN + 2):
        s.step = t
        go = np.flatnonzero(size >= t - 1)
        now = s.take(go)
        letter = d["letters"][go, t - 1].astype(np.int16) if t <= SPOKEN else np.full(len(go), END, np.int16)
        vowel = d["vowels"][go, t - 1].astype(np.int16) if t <= SPOKEN else np.full(len(go), -1, np.int16)
        parts.append((rd.active(now), rd.routes(now), letter, vowel))
        if t <= SPOKEN:
            s.say(d["letters"][:, t - 1].astype(np.int16), d["vowels"][:, t - 1].astype(np.int16))
    width = max(p[0].shape[1] for p in parts)
    pad = [np.pad(p[0], ((0, 0), (0, width - p[0].shape[1])), constant_values=INPUTS) for p in parts]
    return {
        "on": np.concatenate(pad).astype(np.int16),
        "way": np.concatenate([p[1] for p in parts]),
        "letter": np.concatenate([p[2] for p in parts]),
        "vowel": np.concatenate([p[3] for p in parts]),
    }


def loss_and_grads(p: Params, b: Rows) -> tuple[float, Params]:
    x, n, k = rd.dense(b["on"].astype(np.int32)).astype(p["e"].dtype), len(b["on"]), len(KINDS)
    h1, h2, out = rd.forward(p, x)
    d_out, loss = np.zeros_like(out), 0.0
    first = b["way"][:, 0] == -2  # خطوة النوع
    f = np.flatnonzero(first)
    prob = rd.softmax(out[f, :k])
    loss -= np.log(prob[np.arange(len(f)), b["letter"][f]] + 1e-12).sum()
    prob[np.arange(len(f)), b["letter"][f]] -= 1
    d_out[f, :k] = prob
    r = np.flatnonzero(~first)
    way, want = b["way"][r], b["letter"][r]
    scores = np.where(way >= 0, out[r, k : k + ROUTES], -1e9)
    prob, right = rd.softmax(scores), way == want[:, None]
    loss -= np.log((prob * right).sum(1) + 1e-12).sum()
    d_out[r, k : k + ROUTES] = prob - rd.softmax(np.where(right, scores, -1e9))
    v = np.flatnonzero(b["vowel"] >= 0)
    prob = rd.softmax(out[v, k + ROUTES :])
    loss -= np.log(prob[np.arange(len(v)), b["vowel"][v]] + 1e-12).sum()
    prob[np.arange(len(v)), b["vowel"][v]] -= 1
    d_out[v, k + ROUTES :] = prob
    d_out /= n
    d2 = (d_out @ p["w3"].T) * (h2 > 0)
    d1 = (d2 @ p["w2"].T) * (h1 > 0)
    return loss / n, {"e": x.T @ d1, "b1": d1.sum(0), "w2": h1.T @ d2, "b2": d2.sum(0), "w3": h2.T @ d_out, "b3": d_out.sum(0)}


def born(rng: np.random.Generator, cells=CELLS) -> Params:
    he = lambda a, b, on: rng.normal(0, np.sqrt(2 / on), (a, b)).astype(np.float32)
    zero = lambda n: np.zeros(n, np.float32)
    a, b = cells
    return {"e": he(INPUTS, a, 60), "b1": zero(a), "w2": he(a, b, a), "b2": zero(b), "w3": he(b, OUTPUTS, 4 * b), "b3": zero(OUTPUTS)}


def learn(d: Rows, seed: int = 0, epochs: int = EPOCHS, cells=CELLS, say=print) -> Params:
    rng = np.random.default_rng(seed)
    p = born(rng, cells)
    m, s = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
    keep = {k: np.ones_like(p[k]) for k in ("e", "w2", "w3")}
    t, total = 0, None
    for epoch in range(epochs):
        start, seen_loss = time.time(), 0.0
        pick = np.repeat(np.arange(len(d["kind"])), np.floor(d["weight"] + rng.random(len(d["kind"]))).astype(int))
        words = {k: v[pick] for k, v in d.items()}
        rows = lessons(words, glue(words["seen"], words["kind"], words["flags"], rng))
        order, steps = rng.permutation(len(rows["letter"])), len(rows["letter"]) // BATCH
        total = total or steps * epochs
        for i in range(steps):
            b = {k: v[order[i * BATCH : (i + 1) * BATCH]] for k, v in rows.items()}
            loss, grads = loss_and_grads(p, b)
            if not np.isfinite(loss):
                raise FloatingPointError(f"خسارة غير منتهية في الدورة {epoch}")
            seen_loss, t = seen_loss + loss, t + 1
            done = min(t / total, 1)
            rate = LR * min(1, t / 500) * max(0.01, min(1, 1.6 * (1 - done)))
            for k, g in grads.items():
                live = keep.get(k, 1)
                m[k] += 0.1 * (g - m[k])
                s[k] += 0.001 * (g * g - s[k])
                p[k] -= rate * live * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
            if t % 400 == 0 and CUT_FROM < done <= CUT_TO + 0.02:
                share = CUT * min(1, (done - CUT_FROM) / (CUT_TO - CUT_FROM))
                for k in keep:
                    size = np.abs(p[k])
                    keep[k] = (size > np.quantile(size, share)).astype(np.float32)
                    p[k] *= keep[k]
        say(f"دورة {epoch + 1}: خسارة {seen_loss / steps:.4f}، {time.time() - start:.0f} ث", flush=True)
    return {k: v * keep.get(k, 1) for k, v in p.items()}


def save(path: Path, p: Params, d: Rows) -> None:
    with np.load(HERE / "data" / "read.npz", allow_pickle=False) as f:
        source = f["source"]
    np.savez_compressed(path, **{k: v.astype(np.float16) for k, v in p.items()}, known=np.unique(d["known"]), source=source)


def quick(p: Params, d: Rows, known: np.ndarray, n: int = 2000, seed: int = 1) -> dict[str, float]:
    """أول قراءة، ثم أي الثلاث الأولى، على كلمات مكتوبة مختلفة. والكلمة التي لها أصول كثيرة يُقبل أيٌّ منها."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(d["kind"]), n, p=d["weight"] / d["weight"].sum())
    answers: dict[bytes, set] = {}
    for i in range(len(d["kind"])):
        answers.setdefault(d["seen"][i].tobytes(), set()).add((int(d["kind"][i]), d["letters"][i].tobytes(), d["vowels"][i].tobytes()))
    got = rd.Reader(p, known).readings(d["seen"][pick])
    code = lambda r: (r[0], *(v.tobytes() for v in encode(r[1])))
    ok = [[code(r) in answers[d["seen"][i].tobytes()] for r in rs[:3]] for i, rs in zip(pick, got, strict=True)]
    return {"أول قراءة": np.mean([o[0] for o in ok if o]), "في أول ثلاث": np.mean([any(o) for o in ok])}


if __name__ == "__main__":
    d = load()
    if sys.argv[1] == "learn":
        out = held_out(d)
        train = d if sys.argv[2] == "all" else {k: v[~out] for k, v in d.items()}
        p = learn(train)
        (HERE / "weights").mkdir(exist_ok=True)
        path = HERE / "weights" / ("read.npz" if sys.argv[2] == "all" else "read_new.npz")
        save(path, p, train)
        print("كلمات درسها", quick(p, train, train["known"]))
        if sys.argv[2] == "new":
            print("أصول لم يرها", quick(p, {k: v[out] for k, v in d.items()}, train["known"]))
