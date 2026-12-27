"""يدرّب شبكة لكل ملف في data/ ويحفظ أوزانها في weights/، ويكتب النتائج في weights/results.md.

numpy وحده، بانتشار خلفي مكتوب باليد. القياس بتحقق متقاطع من 5 طيّات: كل صف يُتنبأ به مرة
واحدة بشبكة لم تره ولم ترَ مجموعته (الشخص أو اليوم). ثم تُدرَّب الشبكة المحفوظة على الكل.

R² = 1 تنبؤ تام، و0 لا أفضل من تخمين المتوسط.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nafs import AXES, PARAMS, Net, forward

ROOT = Path(__file__).parent
DATA, WEIGHTS = ROOT / "data", ROOT / "weights"
HIDDEN, BATCH, LR, FOLDS = 16, 64, 3e-3, 5
MAX_STEPS, EVAL_EVERY, PATIENCE = 6000, 50, 20
#: تقليص الأوزان: بيانات البشر قليلة وفيها ضجيج، والقواعد كثيرة وبلا ضجيج
DECAY_HUMAN, DECAY_RULES = 0.03, 0.0

Params = dict[str, np.ndarray]


def init(n_x: int, n_y: int, rng: np.random.Generator, dtype=np.float32) -> Params:
    return {
        "skip": np.zeros((n_x, n_y), dtype),
        "w1": rng.normal(0, n_x**-0.5, (n_x, HIDDEN)).astype(dtype),
        "b1": np.zeros(HIDDEN, dtype),
        "w2": np.zeros((HIDDEN, n_y), dtype),  # يبدأ خطيًا، فلا ينحني إلا إذا أفاده ذلك
        "b2": np.zeros(n_y, dtype),
    }


def loss_and_grads(p: Params, x: np.ndarray, y: np.ndarray, decay: float) -> tuple[float, Params]:
    """متوسط مربع الخطأ + تقليص الأوزان، مع تدرّج كل معامل."""
    h, out = forward(p, x)
    err = out - y  # (B, Y)
    loss = (err**2).mean() + decay * sum((p[k] ** 2).sum() for k in ("skip", "w1", "w2"))
    d = 2 * err / err.size
    dh = (d @ p["w2"].T) * (1 - h * h)  # (B, H)
    grads = {"skip": x.T @ d, "w1": x.T @ dh, "b1": dh.sum(0), "w2": h.T @ d, "b2": d.sum(0)}
    for k in ("skip", "w1", "w2"):
        grads[k] = grads[k] + 2 * decay * p[k]
    return float(loss), grads


def held_out(group: np.ndarray, share: int, rng: np.random.Generator) -> np.ndarray:
    """رقم طيّة من 0 إلى share-1 لكل صف، والمجموعة الواحدة كلها في طيّة واحدة."""
    ids, inverse = np.unique(group, return_inverse=True)
    if len(ids) < share:
        raise ValueError(f"{len(ids)} مجموعات لا تكفي لـ{share} طيّات")
    return (rng.permutation(len(ids)) % share)[inverse]


def fit(x: np.ndarray, y: np.ndarray, group: np.ndarray, decay: float, rng) -> Params:
    """Adam مع توقف مبكر على خُمس المجموعات، ويعيد الأوزان ومعايرتها."""
    val = held_out(group, 5, rng) == 0
    scale = {
        "x_mean": x[~val].mean(0),
        "x_std": x[~val].std(0) + 1e-6,
        "y_mean": y[~val].mean(0),
        "y_std": y[~val].std(0) + 1e-6,
    }
    xs, ys = (x - scale["x_mean"]) / scale["x_std"], (y - scale["y_mean"]) / scale["y_std"]
    tx, ty = xs[~val], ys[~val]
    p = init(x.shape[1], y.shape[1], rng)
    m, s = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
    best, best_loss, waited = p, np.inf, 0
    for t in range(1, MAX_STEPS + 1):
        i = rng.integers(0, len(tx), BATCH)
        for k, g in loss_and_grads(p, tx[i], ty[i], decay)[1].items():
            m[k] = 0.9 * m[k] + 0.1 * g
            s[k] = 0.999 * s[k] + 0.001 * g * g
            p[k] = p[k] - LR * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
        if t % EVAL_EVERY == 0:
            loss = float(((forward(p, xs[val])[1] - ys[val]) ** 2).mean())
            if not np.isfinite(loss):
                raise FloatingPointError(f"خسارة غير منتهية عند الخطوة {t}")
            if loss < best_loss:
                best, best_loss, waited = dict(p), loss, 0
            else:
                waited += 1
                if waited == PATIENCE:
                    break
    return {k: v.astype(np.float32) for k, v in (best | scale).items()}


def r2(y: np.ndarray, guess: np.ndarray) -> np.ndarray:
    return 1 - ((y - guess) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def linear(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> np.ndarray:
    add_one = lambda a: np.column_stack([a, np.ones(len(a))])
    return add_one(new) @ np.linalg.lstsq(add_one(x), y, rcond=None)[0]


def train_axis(axis: str) -> dict:
    with np.load(DATA / f"{axis}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    x, y, group, meta = d["x"], d["y"], d["group"], {k: d[k] for k in ("x_names", "y_names", "source")}
    human = str(d["source"]).startswith("بشر")
    decay = DECAY_HUMAN if human else DECAY_RULES
    rng = np.random.default_rng(0)

    fold = held_out(group, FOLDS, rng)
    net_guess, line_guess = np.zeros_like(y), np.zeros_like(y)
    for k in range(FOLDS):
        out = fold == k
        net = Net(fit(x[~out], y[~out], group[~out], decay, rng) | meta)
        net_guess[out] = net.predict(x[out])
        line_guess[out] = linear(x[~out], y[~out], x[out])

    params = fit(x, y, group, decay, rng)
    assert set(params) >= set(PARAMS)
    score = r2(y, net_guess)
    WEIGHTS.mkdir(exist_ok=True)
    np.savez_compressed(WEIGHTS / f"{axis}.npz", **params, **meta, r2=score.astype(np.float32))
    # «لا تغيير»: الشعور بعد الحدث يساوي ما قبله. متاح فقط حيث تحمل المدخلات الحال السابقة.
    prior = [i for i, n in enumerate(d["x_names"]) if str(n).endswith(" قبل")]
    return {
        "axis": axis,
        "source": str(d["source"]),
        "human": human,
        "each": dict(zip(map(str, d["y_names"]), score, strict=True)),
        "net": score.mean(),
        "line": r2(y, line_guess).mean(),
        "same": r2(y, x[:, prior]).mean() if prior else None,
    }


def report(rows: list[dict]) -> str:
    lines = [
        "# نتائج التدريب",
        "",
        "R² على صفوف لم ترها الشبكة: 1 تنبؤ تام، و0 لا أفضل من تخمين المتوسط.",
        "",
        "## محاور تعلّمت من بشر",
        "",
        "| المحور | المصدر | الشبكة | نموذج خطي | «لا تغيير» |",
        "|---|---|---|---|---|",
    ]
    for r in (r for r in rows if r["human"]):
        same = "—" if r["same"] is None else f"{r['same']:.2f}"
        lines.append(f"| `{r['axis']}` | {r['source']} | {r['net']:.2f} | {r['line']:.2f} | {same} |")
    lines += ["", "تفصيل كل مخرج:", ""]
    for r in (r for r in rows if r["human"]):
        lines.append(f"- `{r['axis']}`: " + "، ".join(f"{n} {v:.2f}" for n, v in r["each"].items()))
    lines += [
        "",
        "## محاور تعلّمت من قواعد الدراسة",
        "",
        "الرقم هنا يقيس إتقان الشبكة للقاعدة، ولا يقول شيئًا عن دقتها على البشر.",
        "",
        "| المحور | الشبكة | نموذج خطي |",
        "|---|---|---|",
    ]
    lines += [f"| `{r['axis']}` | {r['net']:.3f} | {r['line']:.3f} |" for r in rows if not r["human"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(train_axis, AXES))
    text = report(rows)
    (WEIGHTS / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
