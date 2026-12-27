"""يدرّب مناطق الوعي (awareness.py) ويحفظها في weights/awareness.npz، ونتائجها في weights/awareness.md.

    python train_awareness.py            تدريب كامل ثم الاختبار النهائي على خرائط لم تُستعمل
    python train_awareness.py --dev      القياس على خرائط التطوير وحدها، ولا يحفظ شيئًا

عوامل قوة الدماغ هنا قيود تُطبَّق وتُقاس:
- عدد الخلايا وتوزيعها: كل منطقة تبدأ بخليتين، وتتضاعف خلاياها ما دام النمو يقلّل خطأها.
- الاتصالات والكفاءة: يُقصّ أضعف الاتصالات، ويُحفظ أقلّها عددًا قبل أن يزيد الخطأ.
- التنظيم: كل منطقة موصولة بحواس سؤالها، ويُقارن ذلك بكتلة واحدة بلا تنظيم.
"""

from __future__ import annotations

import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from awareness import AT, HORIZON, JUDGED, REGIONS, SENSES, Awareness, scale, softmax, thoughts
from nafs import PARAMS, WEIGHTS, forward
from train import held_out

DATA = Path(__file__).parent / "data" / "awareness.npz"
DEV_FROM, TEST_FROM = 1000, 1200  # الحيوات من 1200 فما فوق للاختبار النهائي وحده
START, LIMIT, GAIN = 2, 64, 0.03  # خلايا البداية والحد، وأقل انخفاض في الخطأ (نسبةً) يستحق مضاعفتها
STEPS, BATCH, LR, DECAY = 2500, 256, 3e-3, 0.03
PRUNE = 0.4  # يُقصّ 40% من الباقي كل مرة
TOLERANCE, COLLAPSE = 0.01, 1.5  # زيادة الخطأ المقبولة (نسبةً)، وحدّ الانهيار الذي يوقف القصّ
LINKS = ("skip", "w1", "w2")

Params = dict[str, np.ndarray]


# ————— التماثل: العالم نفسه لو أدرناه أو عكسناه —————


def _turns() -> list[tuple[np.ndarray, np.ndarray]]:
    """ثمانية أوضاع للعالم (4 دورات × انعكاس): ترتيب خانات الحواس، وترتيب الأفعال، في كل وضع."""
    slots, out = np.arange(SENSES), []
    compass = np.array([[-1, 1, -1], [4, 0, 2], [-1, 3, -1]])  # هنا 0، شمال 1، شرق 2، جنوب 3، غرب 4
    for flip in (False, True):
        for r in range(4):

            def turn(a, r=r, flip=flip):
                return np.rot90(a[..., ::-1] if flip else a, r, axes=(-2, -1))

            c = turn(compass)
            order = np.array([c[1, 1], c[0, 1], c[1, 2], c[2, 1], c[1, 0]])
            senses, actions = slots.copy(), np.arange(9)
            for part, shape in (("vision", (8, 5, 5)), ("vision_mask", (5, 5))):
                senses[AT[part]] = turn(slots[AT[part]].reshape(shape)).ravel()
            senses[AT["smell"]] = slots[AT["smell"]].reshape(4, 5)[:, order].ravel()
            actions[1:5] = order[1:]
            out.append((senses, actions))
    return out


def turns(region: str, n_x: int) -> list[np.ndarray]:
    """ترتيب أعمدة مدخل المنطقة في كل وضع. ما لا اتجاه في مدخله له وضع واحد."""
    if region not in ("surroundings", "self"):
        return [np.arange(n_x)]
    out = []
    for senses, actions in _turns():
        parts = [senses, SENSES + actions]
        if region == "self":
            smell = senses[AT["smell"]] - AT["smell"].start
            parts += [SENSES + 9 + senses, 2 * SENSES + 9 + smell]
        out.append(np.concatenate(parts))
    return out


# ————— التعلّم —————


def loss_and_grads(p: Params, x: np.ndarray, t: np.ndarray, kind: str) -> tuple[float, Params]:
    """class: الإنتروبيا المتقاطعة وt أرقام الأصناف (B,). value: متوسط مربع الخطأ وt بشكل (B, Y)."""
    h, out = forward(p, x)
    if kind == "class":
        q, rows = softmax(out), np.arange(len(x))
        loss = -np.log(q[rows, t] + 1e-12).mean()
        d = q.copy()
        d[rows, t] -= 1
        d /= len(x)
    else:
        loss, d = ((out - t) ** 2).mean(), 2 * (out - t) / t.size
    dh = (d @ p["w2"].T) * (1 - h * h)
    return float(loss), {"skip": x.T @ d, "w1": x.T @ dh, "b1": dh.sum(0), "w2": h.T @ d, "b2": d.sum(0)}


def score(out: np.ndarray, t: np.ndarray, kind: str, unit: float = 1.0) -> float:
    """class: متوسط الإصابة في كل صنف، فلا يرفعها صنف كثير التكرار. value: نسبة الإصابة في الخلية نفسها."""
    if kind == "value":
        return float((np.rint(out * unit) == np.rint(t * unit)).all(1).mean())
    hit = out.argmax(1) == t
    return float(np.mean([hit[t == k].mean() for k in np.unique(t)]))


class Learner:
    """منطقة واحدة أثناء تعلّمها: أوزانها، وقناع اتصالاتها، ومعايرة مدخلها."""

    def __init__(self, x, t, n_y: int, kind: str, perms, unit: float, seed: int) -> None:
        self.kind, self.perms, self.unit = kind, perms, unit
        self.rng = np.random.default_rng(seed)
        # المعايرة متماثلة مثل العالم، وإلا أفسدها تدوير الأعمدة
        self.mean = np.mean([x.mean(0)[q] for q in perms], 0).astype(np.float32)
        self.std = (np.mean([x.std(0)[q] for q in perms], 0) + 1e-2).astype(np.float32)
        self.x, self.t = scale(x, self.mean, self.std), t
        self.pools = [np.flatnonzero(t == k) for k in range(n_y)] if kind == "class" else [np.arange(len(t))]
        self.pools = [p for p in self.pools if len(p)]
        n_x, f = x.shape[1], np.float32
        self.p = {
            "skip": np.zeros((n_x, n_y), f),
            "w1": np.zeros((n_x, 0), f),
            "b1": np.zeros(0, f),
            "w2": np.zeros((0, n_y), f),
            "b2": np.zeros(n_y, f),
        }
        self.mask: Params = {}

    def grow(self, neurons: int) -> None:
        """خلايا جديدة بلا أثر في البداية (خرجها صفر)، فلا يضيع ما تعلّمته المنطقة."""
        new, n_x = neurons - len(self.p["b1"]), len(self.p["w1"])
        w1 = self.rng.normal(0, n_x**-0.5, (n_x, new)).astype(np.float32)
        b1 = self.rng.normal(0, 0.5, new).astype(np.float32)
        self.p["w1"] = np.hstack([self.p["w1"], w1])
        self.p["b1"] = np.concatenate([self.p["b1"], b1])
        self.p["w2"] = np.vstack([self.p["w2"], np.zeros((new, self.p["w2"].shape[1]), np.float32)])

    def learn(self, steps: int, lr: float = LR, cool: bool = False) -> None:
        """Adam. cool: يهبط معدل التعلّم إلى الصفر، للتثبيت الأخير."""
        m, s = ({k: np.zeros_like(v) for k, v in self.p.items()} for _ in range(2))
        for i in range(1, steps + 1):
            # دفعة متوازنة: كل صنف بنصيب متساوٍ مهما ندر
            pool = self.rng.integers(0, len(self.pools), BATCH)
            pick = np.array([self.pools[k][self.rng.integers(len(self.pools[k]))] for k in pool])
            x = self.x[pick][:, self.perms[self.rng.integers(len(self.perms))]]
            rate = lr * min(1.0, 2 * (1 - i / steps) + 0.01) if cool else lr
            for k, g in loss_and_grads(self.p, x, self.t[pick], self.kind)[1].items():
                m[k] = 0.9 * m[k] + 0.1 * g
                s[k] = 0.999 * s[k] + 0.001 * g * g
                step = (m[k] / (1 - 0.9**i)) / (np.sqrt(s[k] / (1 - 0.999**i)) + 1e-8)
                if k in LINKS and self.kind == "class":
                    step = step + DECAY * self.p[k]
                self.p[k] = (self.p[k] - rate * step).astype(np.float32)
                if k in self.mask:
                    self.p[k] *= self.mask[k]
        if not all(np.isfinite(v).all() for v in self.p.values()):
            raise FloatingPointError("أوزان غير منتهية")

    def guess(self, x: np.ndarray) -> np.ndarray:
        return forward(self.p, scale(x, self.mean, self.std))[1]

    def error(self, x: np.ndarray, t: np.ndarray) -> float:
        """ما تُبنى عليه القرارات. الإنتروبيا لا الدقة: الصنف النادر قليل اللحظات، فدقته تتذبذب وتخفي التدهور."""
        out = self.guess(x)
        if self.kind == "value":
            return 1 - score(out, t, self.kind, self.unit)
        surprise = -np.log(softmax(out)[np.arange(len(t)), t] + 1e-12)
        return float(np.mean([surprise[t == k].mean() for k in np.unique(t)]))

    def links(self) -> int:
        return sum(int(np.count_nonzero(self.p[k])) for k in LINKS)

    def prune(self) -> None:
        """يقصّ أضعف الاتصالات. المدخلات مُعايَرة، فحجم الوزن يدل على أثره."""
        size = np.concatenate([np.abs(self.p[k][self.p[k] != 0]) for k in LINKS])
        cut = np.quantile(size, PRUNE)
        for k in LINKS:
            self.mask[k] = (np.abs(self.p[k]) > cut).astype(np.float32)
            self.p[k] = self.p[k] * self.mask[k]

    def arrays(self) -> Params:
        return {**{k: self.p[k] for k in PARAMS}, "x_mean": self.mean, "x_std": self.std}


def decision_maps(group: np.ndarray) -> np.ndarray:
    """خُمس الخرائط: عليه تُتخذ قرارات النمو والقصّ، ومنه يتعلّم التأمل. وهو نفسه لكل المناطق."""
    return held_out(group, 5, np.random.default_rng(0)) == 0


def develop(x, t, group, n_y, kind, perms, unit=1.0, seed=0) -> tuple[Learner, dict]:
    """نموّ ثم تثبيت ثم قصّ. خرائط القرار لا تدخل في تعلّم الأوزان."""
    val = decision_maps(group)
    net = Learner(x[~val], t[~val], n_y, kind, perms, unit, seed)
    size, best, stages = START, np.inf, []
    while True:
        net.grow(size)
        net.learn(STEPS)
        now = net.error(x[val], t[val])
        stages.append((size, score(net.guess(x[val]), t[val], kind, unit)))
        if now >= best * (1 - GAIN) or size == LIMIT:
            break
        best, size = now, size * 2
    net.learn(2 * STEPS, cool=True)
    dense, path = net.links(), [(net.error(x[val], t[val]), dict(net.p))]
    # الخطأ لا يرتفع بانتظام مع القصّ، وقد ينخفض أولًا. فنكمل حتى ينهار بوضوح ثم نختار من المسار كله
    while path[-1][0] <= COLLAPSE * min(e for e, _ in path) and net.links() > 5:
        net.prune()
        net.learn(STEPS, LR / 3, cool=True)
        path.append((net.error(x[val], t[val]), dict(net.p)))
    limit = min(e for e, _ in path) * (1 + TOLERANCE)
    net.p = next(p for e, p in reversed(path) if e <= limit)
    # خلية بلا اتصال داخل أو خارج لا تعمل، فلا تُحسب
    live = (net.p["w1"] != 0).any(0) & (net.p["w2"] != 0).any(1)
    net.p["b2"] = net.p["b2"] + (np.tanh(net.p["b1"]) * ~((net.p["w1"] != 0).any(0))) @ net.p["w2"]
    net.p.update(w1=net.p["w1"][:, live], b1=net.p["b1"][live], w2=net.p["w2"][live])
    return net, {"stages": stages, "neurons": int(live.sum()), "links": net.links(), "dense_links": dense}


# ————— الدماغ كله —————


def load() -> dict[str, np.ndarray]:
    with np.load(DATA, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    y = dict(zip(d["y_names"].tolist(), d["y"].T.astype(np.int64), strict=True))
    d["unit"] = np.float32(np.abs([y["east"], y["south"]]).max())
    d["t"] = {
        "surroundings": y["event"],
        "place": np.stack([y["east"], y["south"]], 1).astype(np.float32) / d["unit"],
        "need": y["need"],
        "self": y["mine"],
        "end": y["end"],
    }
    return d


def train_region(d: dict, rows: np.ndarray, region: str) -> tuple[Params, dict, np.ndarray]:
    r = REGIONS[region]
    x, t = r.wire(d["before"], d["action"], d["after"]), d["t"][region]
    net, info = develop(
        x[rows], t[rows], d["group"][rows], len(r.names), r.kind, turns(region, x.shape[1]), float(d["unit"])
    )
    return net.arrays(), info, net.guess(x)


def train_flat(d: dict, rows: np.ndarray, neurons: int, region: str) -> np.ndarray:
    """كتلة بلا تنظيم: كل الحواس خامًا لكل سؤال، وبعدد خلايا الدماغ كله، وبلا تماثل."""
    r = REGIONS[region]
    parts = [d["before"], np.eye(9)[d["action"]]] + ([] if region == "surroundings" else [d["after"]])
    x = np.hstack(parts).astype(np.float32)
    net = Learner(x[rows], d["t"][region][rows], len(r.names), r.kind, [np.arange(x.shape[1])], 1.0, 0)
    net.grow(neurons)
    net.learn(3 * STEPS, cool=True)
    return net.guess(x)


def auroc(trust: np.ndarray, right: np.ndarray) -> float:
    """احتمال أن يثق بحكم صائب أكثر من ثقته بحكم خاطئ. الصدفة 50%."""
    _, inverse, count = np.unique(trust, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    n = int(right.sum())
    return float((rank[right].sum() - n * (n + 1) / 2) / (n * (len(right) - n)))


def main() -> None:
    dev = "--dev" in sys.argv[1:]
    d = load()
    group = d["group"]
    # في التطوير تُحجب خرائط الاختبار النهائي
    train_to, test_to = (DEV_FROM, TEST_FROM) if dev else (TEST_FROM, np.inf)
    rows, test = group < train_to, (group >= train_to) & (group < test_to)

    with Pool() as pool:
        whole = dict(zip(REGIONS, pool.map(partial(train_region, d, rows), REGIONS, 1), strict=True))
        neurons = sum(info["neurons"] for _, info, _ in whole.values())
        flat = dict(zip(REGIONS, pool.map(partial(train_flat, d, rows, neurons), REGIONS, 1), strict=True))

    # التأمل يتعلّم من أحكام على خرائط لم تتعلّم منها المناطق، وإلا رآها مصيبة دائمًا
    new = np.flatnonzero(rows)[decision_maps(group[rows])]
    said = {r: softmax(whole[r][2][new]) for r in JUDGED}
    x = np.vstack([thoughts(said, r) for r in JUDGED])
    right = np.concatenate([said[r].argmax(1) == d["t"][r][new] for r in JUDGED]).astype(np.int64)
    net, info = develop(x, right, np.tile(group[new], len(JUDGED)), 2, "class", [np.arange(x.shape[1])])

    arrays = {f"{r}/{k}": v for r, (a, _, _) in whole.items() for k, v in a.items()}
    arrays |= {f"reflection/{k}": v for k, v in net.arrays().items()}
    arrays["place_scale"] = d["unit"]
    result = measure(Awareness(arrays), d, test, flat)
    infos = {r: i for r, (_, i, _) in whole.items()} | {"reflection": info}
    text = report(result, infos, d, rows, test)
    print(text)
    if dev:
        return
    extra = {f"{r}/{k}": np.array(i[k]) for r, i in infos.items() for k in ("neurons", "links", "dense_links")}
    extra |= {f"{r}/accuracy": np.float32(v["score"]) for r, v in result.items()}
    np.savez_compressed(WEIGHTS / "awareness.npz", **arrays, **extra, source=d["source"])
    (WEIGHTS / "awareness.md").write_text(text, encoding="utf-8")


def measure(brain: Awareness, d: dict, test: np.ndarray, flat: dict) -> dict[str, dict]:
    """كل الأرقام من الأوزان المحفوظة نفسها، على خرائط لم ترها أي منطقة."""
    said = brain.judge(d["before"][test], d["action"][test], d["after"][test])
    _, map_of = np.unique(d["group"][test], return_inverse=True)
    rng, out = np.random.default_rng(0), {}
    # إعادة سحب الخرائط لا اللحظات: لحظات الحياة الواحدة متشابهة، فليست أدلة مستقلة
    n, unit, own = map_of.max() + 1, float(d["unit"]), d["own"][test]
    draws = (np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(300))
    samples = [np.repeat(np.arange(len(map_of)), times[map_of]) for times in draws]

    def spread(f) -> tuple[float, float]:
        low, high = np.quantile([f(i) for i in samples], [0.025, 0.975])
        return float(low), float(high)

    for r, region in REGIONS.items():
        t = d["t"][r][test]
        mine = said[r] / unit if region.kind == "value" else said[r]
        out[r] = {
            "score": score(mine, t, region.kind, unit),
            "walks": [score(mine[own == w], t[own == w], region.kind, unit) for w in (False, True)],
            "range": spread(lambda i, m=mine, t=t, k=region.kind: score(m[i], t[i], k, unit)),
            "flat": score(flat[r][test], t, region.kind, unit),
            "chance": 1 / len(np.unique(t)) if region.kind == "class" else 1 / len(np.unique(t, axis=0)),
        }
        if region.kind == "class":
            hit = said[r].argmax(1) == t
            trust = said[f"reflection/{r}"]
            sure = trust > 0.5
            out[r] |= {
                "each": {region.names[k]: hit[t == k].mean() for k in np.unique(t)},
                "auroc": auroc(trust, hit),
                "pair": (trust, hit),
                "auroc_plain": auroc(said[r].max(1), hit),
                "balanced": (sure[hit].mean() + (~sure[~hit]).mean()) / 2,
            }
    # النائم مغمض العينين، فلا يعرف ما حوله إلا بالشم. خطؤه حينها نقص رؤية لا نقص تعلّم
    awake = d["before"][test][:, AT["vision_mask"]].any(1)
    t = d["t"]["surroundings"][test]
    out["surroundings"]["awake"] = [
        score(said["surroundings"][m], t[m], "class") for m in (awake & ~own, awake & own)
    ]
    out["reflection"] = {
        "score": np.mean([out[r]["auroc"] for r in JUDGED]),
        "walks": [np.mean([auroc(*(v[own == w] for v in out[r]["pair"])) for r in JUDGED]) for w in (False, True)],
        "range": spread(lambda i: np.mean([auroc(*(v[i] for v in out[r]["pair"])) for r in JUDGED])),
        "plain": np.mean([out[r]["auroc_plain"] for r in JUDGED]),
        "balanced": np.mean([out[r]["balanced"] for r in JUDGED]),
        "chance": 0.5,
    }
    return out


def report(result: dict, infos: dict, d: dict, rows: np.ndarray, test: np.ndarray) -> str:
    total = {k: sum(i[k] for i in infos.values()) for k in ("neurons", "links", "dense_links")}
    maps = [len(np.unique(np.stack([d["group"][m], d["own"][m]]), axis=1).T) for m in (rows, test)]
    lines = [
        "# نتائج مناطق الوعي",
        "",
        f"{d['source']}.",
        f"تعلّمت من {maps[0]} خريطة، والأرقام على {maps[1]} خريطة أخرى لم ترها ({int(test.sum())} لحظة).",
        "",
        "| المنطقة | الدقة | مجال 95% | يمشي بمنعكس | يمشي بمخه | الصدفة | كتلة بلا تنظيم | خلايا | وصلات | قبل القصّ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    labels = {r: v.label for r, v in REGIONS.items()} | {"reflection": "التأمل: هل حكمي صائب؟"}
    for r, label in labels.items():
        i, v = infos[r], result[r]
        flat = f"{v['flat']:.1%}" if "flat" in v else "—"
        lines.append(
            f"| {label} | **{v['score']:.1%}** | {v['range'][0]:.1%} – {v['range'][1]:.1%} "
            f"| {v['walks'][0]:.1%} | {v['walks'][1]:.1%} | {v['chance']:.0%} | {flat} "
            f"| {i['neurons']} | {i['links']} | {i['dense_links']} |"
        )
    ref = result["reflection"]
    lines += [
        f"| المجموع | | | | | | | {total['neurons']} | {total['links']} | {total['dense_links']} |",
        "",
        "## كيف تُحسب الدقة",
        "",
        "- المحيط والحاجة والذات والوجود: متوسط الإصابة في كل صنف، فلا يرفعها الصنف الكثير.",
        "- المحيط أصعب على جسد يمشي بمخه، لأنه ينام أكثر، والنائم مغمض العينين. وحين تكون عيناه مفتوحتين:",
        "  {:.1%} بالمنعكس، و{:.1%} بمخه.".format(*result["surroundings"]["awake"]),
        "- الموقع: نسبة إصابة الخلية نفسها على الخريطة.",
        f"- الوجود: هل تبلغ سلامة الجسد الصفر خلال {HORIZON} نبضة؟",
        "- التأمل (AUROC): احتمال أن يثق بحكم صائب أكثر من ثقته بحكم خاطئ.",
        f"  ولو طُلب منه جواب قاطع «صائب أو خاطئ» لأصاب {ref['balanced']:.1%}.",
        f"  والاكتفاء بثقة المنطقة في نفسها بلا تأمل يعطي {ref['plain']:.1%}.",
        "",
        "## النمو بحسب الحاجة",
        "",
        "دقة كل منطقة على خرائط التطوير كلما تضاعفت خلاياها:",
        "",
        *(
            f"- {label}: " + "، ".join(f"{n} خلية {s:.1%}" for n, s in infos[r]["stages"])
            for r, label in labels.items()
        ),
        "",
        "## كل صنف",
        "",
        *(
            f"- {REGIONS[r].label} " + "، ".join(f"{n} {s:.0%}" for n, s in result[r]["each"].items())
            for r in JUDGED
        ),
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
