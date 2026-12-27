"""يدرّب شبكة لكل ملف في data/ ويحفظ أوزانها في weights/، ويكتب النتائج في weights/results.md.

    python train.py               كل المحاور، واحدًا واحدًا
    python train.py personality   محور واحد

numpy وحده، بانتشار خلفي مكتوب باليد. القياس بتحقق متقاطع من 5 طيّات (وفي brain بعدد دراسات الحيوان): كل صف يُتنبأ به مرة
واحدة بشبكة لم تره ولم ترَ مجموعته (الشخص أو اليوم أو الدراسة). ثم تُدرَّب الشبكة المحفوظة على الكل.

بنية كل شبكة لا تُكتب باليد، بل تُبنى أثناء التدريب كما يُبنى الدماغ:
- النمو بحسب الحاجة: يبدأ المحور بلا خلايا (نموذج خطي)، وتُضاف له خلايا ما دامت تنفعه فعلًا.
- التقليم: تُقطع أضعف الوصلات وتُزال الخلية التي لا تصل بين شيئين، ما دامت الدقة ثابتة.
فيختلف عدد الخلايا والوصلات من محور إلى آخر. والقرار كله على بيانات التوقف المبكر، لا على
الصفوف التي تُقاس بها الدقة.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from build_data import RULES
from nafs import AXES, Net, forward

ROOT = Path(__file__).parent
DATA, WEIGHTS = ROOT / "data", ROOT / "weights"
BATCH, LR, FOLDS = 64, 3e-3, 5
MAX_STEPS, EVAL_EVERY, PATIENCE = 6000, 50, 20
#: تقليص الأوزان: بيانات البشر قليلة وفيها ضجيج، والقواعد كثيرة وبلا ضجيج
DECAY_HUMAN, DECAY_RULES = 0.03, 0.0
#: أحجام النمو، ونصيب ما يُقطع من الوصلات في كل جولة تقليم
SIZES, CUT = (2, 4, 8, 16, 32), 0.2
#: عُشر نقطة مئوية من R²: أقل نفع يستحق خلايا جديدة، وأكثر خسارة يُسمح بها في التقليم كله
WORTH = 1e-3
WIRES = ("skip", "w1", "w2")

Params = dict[str, np.ndarray]


def init(n_x: int, n_y: int, rng: np.random.Generator, dtype=np.float32, cells: int = 0) -> Params:
    line = {k: np.zeros(s, dtype) for k, s in {"skip": (n_x, n_y), "w1": (n_x, 0), "b1": 0}.items()}
    return grow(line | {"w2": np.zeros((0, n_y), dtype), "b2": np.zeros(n_y, dtype)}, cells, rng)


def grow(p: Params, cells: int, rng: np.random.Generator) -> Params:
    """يضيف خلايا حتى العدد المطلوب. الجديدة بلا أثر في المخرج أولًا، فلا يضيع ما تعلّمته القديمة."""
    n_x, n_y = p["skip"].shape
    new, dtype = cells - len(p["b1"]), p["b1"].dtype
    return p | {
        "w1": np.hstack([p["w1"], rng.normal(0, n_x**-0.5, (n_x, new)).astype(dtype)]),
        "b1": np.append(p["b1"], np.zeros(new, dtype)),
        "w2": np.vstack([p["w2"], np.zeros((new, n_y), dtype)]),
    }


def prune(p: Params) -> Params:
    """يقطع أضعف الوصلات، ثم يزيل كل خلية فقدت مدخلاتها كلها أو مخرجاتها كلها."""
    sizes = np.sort(np.concatenate([np.abs(p[k][p[k] != 0]) for k in WIRES]))
    weakest = sizes[int(np.ceil(CUT * len(sizes))) - 1]
    p = p | {k: np.where(np.abs(p[k]) <= weakest, 0, p[k]) for k in WIRES}
    fed, heard = p["w1"].any(0), p["w2"].any(1)
    # خلية بلا مدخلات تعطي رقمًا ثابتًا، فينتقل إلى الانحياز
    p["b2"] = p["b2"] + np.tanh(p["b1"][~fed]) @ p["w2"][~fed]
    live = fed & heard
    return p | {"w1": p["w1"][:, live], "b1": p["b1"][live], "w2": p["w2"][live]}


def connections(p: Params) -> int:
    return sum(int(np.count_nonzero(p[k])) for k in WIRES)


def loss_and_grads(p: Params, x: np.ndarray, y: np.ndarray, decay: float) -> tuple[float, Params]:
    """متوسط مربع الخطأ + تقليص الأوزان، مع تدرّج كل معامل."""
    h, out = forward(p, x)
    err = out - y  # (B, Y)
    loss = (err**2).mean() + decay * sum((p[k] ** 2).sum() for k in WIRES)
    d = 2 * err / err.size
    dh = (d @ p["w2"].T) * (1 - h * h)  # (B, H)
    grads = {"skip": x.T @ d, "w1": x.T @ dh, "b1": dh.sum(0), "w2": h.T @ d, "b2": d.sum(0)}
    for k in WIRES:
        grads[k] = grads[k] + 2 * decay * p[k]
    return float(loss), grads


def held_out(group: np.ndarray, share: int, rng: np.random.Generator) -> np.ndarray:
    """رقم طيّة من 0 إلى share-1 لكل صف، والمجموعة الواحدة كلها في طيّة واحدة."""
    ids, inverse = np.unique(group, return_inverse=True)
    if len(ids) < share:
        raise ValueError(f"{len(ids)} مجموعات لا تكفي لـ{share} طيّات")
    return (rng.permutation(len(ids)) % share)[inverse]


def descend(
    p: Params, tx, ty, vx, vy, decay: float, rng, *, pruned: bool = False
) -> tuple[Params, np.ndarray]:
    """Adam مع توقف مبكر. يعيد أفضل الأوزان وخطأ كل صف في بيانات التوقف."""

    def errors(q: Params) -> np.ndarray:
        return ((forward(q, vx)[1] - vy) ** 2).mean(1)

    # الوصلة المقطوعة لا تعود
    keep = {k: p[k] != 0 if pruned and k in WIRES else np.True_ for k in p}
    m, s = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
    best, best_errors, waited = p, errors(p), 0
    for t in range(1, MAX_STEPS + 1):
        i = rng.integers(0, len(tx), BATCH)
        for k, g in loss_and_grads(p, tx[i], ty[i], decay)[1].items():
            g = g * keep[k]
            m[k] = 0.9 * m[k] + 0.1 * g
            s[k] = 0.999 * s[k] + 0.001 * g * g
            p = p | {k: p[k] - LR * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)}
        if t % EVAL_EVERY == 0:
            now = errors(p)
            if not np.isfinite(now).all():
                raise FloatingPointError(f"خسارة غير منتهية عند الخطوة {t}")
            if now.mean() < best_errors.mean():
                best, best_errors, waited = p, now, 0
            else:
                waited += 1
                if waited == PATIENCE:
                    break
    return best, best_errors


def needed(before: np.ndarray, after: np.ndarray, group: np.ndarray) -> bool:
    """هل نفعت الخلايا الجديدة؟ النفع يستحقها، ويزيد على ثلاثة أضعاف خطئه المعياري بين المجموعات.

    ثلاثة لا اثنان: عدة أحجام تُجرَّب، ولكل منها أفضل لحظة توقف، فيظهر نفع كاذب أكثر من المعتاد.
    """
    ids = np.unique(group, return_inverse=True)[1]
    gain = np.bincount(ids, before - after) / np.bincount(ids)
    return gain.mean() > max(WORTH, 3 * gain.std(ddof=1) / len(gain) ** 0.5)


def fit(x: np.ndarray, y: np.ndarray, group: np.ndarray, decay: float, rng) -> Params:
    """ينمو ثم يُقلَّم، والحكم في الاثنين لخُمس المجموعات. يعيد الأوزان ومعايرتها."""
    val = held_out(group, 5, rng) == 0
    scale = {
        "x_mean": x[~val].mean(0),
        "x_std": x[~val].std(0) + 1e-6,
        "y_mean": y[~val].mean(0),
        "y_std": y[~val].std(0) + 1e-6,
    }
    xs, ys = (x - scale["x_mean"]) / scale["x_std"], (y - scale["y_mean"]) / scale["y_std"]
    data = (xs[~val], ys[~val], xs[val], ys[val], decay, rng)

    p, errors = descend(init(x.shape[1], y.shape[1], rng), *data)
    waited = 0
    for cells in SIZES:
        bigger, bigger_errors = descend(grow(p, cells, rng), *data)
        if needed(errors, bigger_errors, group[val]):
            p, errors, waited = bigger, bigger_errors, 0
        else:  # حجم واحد لم ينفع قد يكون بداية سيئة، واثنان متتاليان اكتفاء
            waited += 1
            if waited == 2:
                break

    allowed = errors.mean() + WORTH
    while connections(p) > 1:
        smaller, errors = descend(prune(p), *data, pruned=True)
        if errors.mean() > allowed:
            break
        p = smaller
    return {k: v.astype(np.float32) for k, v in (p | scale).items()}


def r2(y: np.ndarray, guess: np.ndarray) -> np.ndarray:
    return 1 - ((y - guess) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def average_r2(y: np.ndarray, guess: np.ndarray, bins: int = 10) -> np.ndarray:
    """R² لمتوسط الناس: تُرتَّب الصفوف بالتنبؤ في 10 مجموعات متساوية، ويُقارن متوسط كل مجموعة.

    يقيس هل يصيب النموذج متوسط من يشبهون بعضهم، بعد أن يتلاشى بالجمع ما يخص كل فرد وحده.
    """
    out = []
    for true, said in zip(y.T, guess.T, strict=True):
        groups = np.array_split(np.argsort(said), bins)
        means = np.array([(true[g].mean(), said[g].mean()) for g in groups])
        out.append(r2(means[:, :1], means[:, 1:])[0])
    return np.array(out)


def confusion(y: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """(K, K): الصف هو المركز الصحيح، والعمود ما قالته الشبكة."""
    out = np.zeros((y.shape[1],) * 2, np.int32)
    np.add.at(out, (y.argmax(1), guess.argmax(1)), 1)
    return out


def linear(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> np.ndarray:
    def add_one(a: np.ndarray) -> np.ndarray:
        return np.column_stack([a, np.ones(len(a))])

    return add_one(new) @ np.linalg.lstsq(add_one(x), y, rcond=None)[0]


def train_axis(axis: str) -> None:
    with np.load(DATA / f"{axis}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    x, y, group, meta = d["x"], d["y"], d["group"], {k: d[k] for k in ("x_names", "y_names", "source")}
    decay = DECAY_RULES if axis in RULES else DECAY_HUMAN
    rng = np.random.default_rng(0)

    if "animal" in d:  # دراسات الحيوان قليلة، فتُخفى واحدة كاملة كل مرة، ومعها نصيبها من البشر
        folds, fold = len(np.unique(group[d["animal"]])), np.zeros(len(x), int)
        for part in (d["animal"], ~d["animal"]):
            fold[part] = held_out(group[part], folds, rng)
    else:
        folds, fold = FOLDS, held_out(group, FOLDS, rng)
    net_guess, line_guess = np.zeros_like(y), np.zeros_like(y)
    for k in range(folds):
        out = fold == k
        net = Net(fit(x[~out], y[~out], group[~out], decay, rng) | meta)
        net_guess[out] = net.predict(x[out])
        line_guess[out] = linear(x[~out], y[~out], x[out])

    scores = {
        "average": average_r2(y, net_guess),
        "single": r2(y, net_guess),
        "line": r2(y, line_guess),
    }
    hits = {}
    if "animal" in d:  # الهدف مركز واحد من عدة، فيُحسب الصواب والخطأ لكل نوع وحده
        hits = {
            k: confusion(y[i], net_guess[i]) for k, i in (("human", ~d["animal"]), ("animal", d["animal"]))
        }
    WEIGHTS.mkdir(exist_ok=True)
    np.savez_compressed(
        WEIGHTS / f"{axis}.npz",
        **fit(x, y, group, decay, rng),
        **meta,
        **{f"r2_{k}": v.astype(np.float32) for k, v in scores.items()},
        **{f"hits_{k}": v for k, v in hits.items()},
    )
    shown = [f"{k} {v.mean():.1%}" for k, v in scores.items()]
    shown += [f"إصابة {k} {np.trace(v) / v.sum():.1%}" for k, v in hits.items()]
    print(f"{axis}: " + "، ".join(shown), flush=True)


def structure(built: dict[str, tuple[int, int, int, int, float]]) -> list[str]:
    all_cells = sum(row[0] for row in built.values())
    lines = []
    for axis, (cells, wires, n_x, n_y, score) in built.items():
        possible = n_x * n_y + cells * (n_x + n_y)
        lines.append(
            f"| `{axis}` | {cells} | {cells / max(all_cells, 1):.0%} | {wires} | {wires / possible:.0%} "
            f"| {100 * score / wires:.1f} |"
        )
    return [*lines, f"| المجموع | {all_cells} | | {sum(row[1] for row in built.values())} | | |"]


def centres_report() -> list[str]:
    """كم مرة أصابت شبكة brain المركز الصحيح، عند الإنسان وعند الحيوان."""
    with np.load(WEIGHTS / "brain.npz", allow_pickle=False) as f:
        human, animal, names = f["hits_human"], f["hits_animal"], f["y_names"]

    def cell(right: int, total: int) -> str:
        return f"{right / total:.1%} ({right} من {total})"

    def common(hits: np.ndarray) -> str:
        return f"{hits.sum(1).max() / hits.sum():.0%}"

    rows = [(n, human[i, i], human[i].sum(), animal[i, i], animal[i].sum()) for i, n in enumerate(names)]
    rows.append(("**الكل**", np.trace(human), human.sum(), np.trace(animal), animal.sum()))
    return [
        "## `brain`: هل عرفت الشبكة المركز الصحيح؟",
        "",
        "شبكة واحدة للنوعين، ولا يُقال لها أيهما أمامها. كل عينة من متبرع لم تره، أو من دراسة فئران لم ترها.",
        f"للمقارنة: من يقول المركز الأكثر عددًا دائمًا يصيب {common(human)} عند الإنسان و{common(animal)} عند الحيوان.",
        "",
        "| المركز | الإنسان | الحيوان (فأر) |",
        "|---|---|---|",
        *(f"| {n} | {cell(a, b)} | {cell(c, d)} |" for n, a, b, c, d in rows),
    ]


def report() -> str:
    """يُبنى من الأوزان المحفوظة، فيبقى كاملًا ولو دُرّب محور واحد."""
    lines = [
        "# نتائج التدريب",
        "",
        "كل الأرقام R² على صفوف لم ترها الشبكة: 100% تنبؤ تام، و0% لا أفضل من تخمين المتوسط.",
        "",
        "- **متوسط الناس**: هل يصيب متوسط مجموعة من الناس المتشابهين؟",
        "- **فرد بعينه**: هل يصيب شخصًا واحدًا، أو لحظة واحدة؟ البشر المتشابهون يختلفون، فله سقف.",
        "",
        "| المحور | تعلّم من | متوسط الناس | فرد بعينه | خط الأساس: نموذج خطي للفرد |",
        "|---|---|---|---|---|",
    ]
    details, built = [], {}
    for axis in AXES:
        with np.load(WEIGHTS / f"{axis}.npz", allow_pickle=False) as f:
            average, single, line = (f[f"r2_{k}"] for k in ("average", "single", "line"))
            names, source = f["y_names"], str(f["source"])
            built[axis] = (len(f["b1"]), connections(f), f["w1"].shape[0], len(names), single.mean())
        cells = " | ".join(f"{v.mean():.1%}" for v in (average, single, line))
        lines.append(f"| `{axis}` | {source} | {cells} |")
        each = "، ".join(f"{n} {a:.0%} ({s:.0%})" for n, a, s in zip(names, average, single, strict=True))
        details.append(f"- `{axis}`: {each}")
    lines += [
        "",
        "نسب محاور القواعد تقيس إتقان الشبكة للقاعدة، ولا تقول شيئًا عن دقتها على البشر.",
        "",
        *centres_report(),
        "",
        "## البنية",
        "",
        "لم تُكتب باليد. كل محور بدأ بلا خلايا ونما ما دام النمو ينفعه، ثم قُطعت وصلاته الزائدة.",
        "الكثافة: الوصلات الباقية من كل الممكن بين خلاياه. الكفاءة: نقاط دقة الفرد لكل وصلة.",
        "",
        "| المحور | خلايا | نصيبه من الخلايا | وصلات | الكثافة | الكفاءة |",
        "|---|---|---|---|---|---|",
        *structure(built),
        "",
        "## كل مخرج: متوسط الناس (فرد بعينه)",
        "",
        *details,
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    chosen = sys.argv[1:] or AXES
    if unknown := set(chosen) - set(AXES):
        raise SystemExit(f"محاور غير معروفة: {sorted(unknown)}. المتاح: {', '.join(AXES)}")
    for axis in chosen:
        train_axis(axis)
    (WEIGHTS / "results.md").write_text(report(), encoding="utf-8")


if __name__ == "__main__":
    main()
