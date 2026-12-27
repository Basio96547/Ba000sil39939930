"""يقارن أجزاء هذا المخ بفصوص زبير على الأسئلة نفسها، ويكتب weights/compare.md. يحتاج نسخة محلية من مستودع زبير.

    python compare_zubair.py ../zubair        نحو ثلاث دقائق على 4 أنوية

كل مقارنة تعطي الطرفين المواد نفسها. وحيث لا سؤال مشترك يُكتب ذلك ولا يُخترع رقم. كود زبير يُقرأ ولا يُغيَّر.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import build_data
import train_motor as tm
from hippocampus import Hippocampus
from language import CONCEPTS, Language, decode, write
from motor import Motor
from nafs import AXES, PARAMS, WEIGHTS
from pfc import world as maze
from pfc.cortex import Prefrontal
from train_hippocampus import BLUR, KNOWN, PAST

MAPS = range(61_000, 61_048)  # لم تُستعمل في تعلّم ولا في اختيار
MAZES, MEMORIES = 200, 1000


def psyche(zubair: Path) -> str:
    """أكبر فرق بين أوزان المحاور الثمانية هنا وأوزانها داخل زبير."""
    gap = 0.0
    for axis in AXES[:-1]:
        with np.load(WEIGHTS / f"{axis}.npz") as a, np.load(zubair / f"zubair/brain/data/nafs/{axis}.npz") as b:
            gap = max(gap, *(float(np.abs(a[k] - b[k]).max(initial=0)) for k in PARAMS))
    return f"{gap:.0e}"


def memory(rng: np.random.Generator) -> dict[str, float]:
    """1000 ذكرى أرقام. زبير لا يعرف «منسيًا»: يتلقاه صفرًا، ثم نعيد السؤال بعد طرح المتوسط ليصير الصفر حيادًا."""
    from zubair.brain.core.npu import CpuCompute
    from zubair.brain.core.types import DIMS
    from zubair.brain.lobes.hippocampus import Hippocampus as Lobe

    states, decisions, around, _ = build_data.lives(MEMORIES // PAST, PAST, rng)
    ours = Hippocampus()
    for person in range(len(states)):
        for t in range(PAST):
            ours.remember(states[person, t], decisions[person, t], around[person, t], states[person, t + 1])
    rows, out = ours.before, {}
    for forgotten in (0, len(rows[0]) - KNOWN):
        cues = np.clip(rows + rng.normal(0, BLUR, rows.shape), 0, 1)
        for cue in cues:
            cue[rng.choice(len(cue), forgotten, replace=False)] = np.nan
        out[f"هنا، والمنسي {forgotten}"] = np.mean([ours.recall(c) == i for i, c in enumerate(cues)])
        for how, mean, std in (("كما هو", 0, 1), ("بعد طرح المتوسط", rows.mean(0), rows.std(0))):
            lobe = Lobe()
            pad = lambda v, m=mean, s=std: np.pad(np.nan_to_num((v - m) / s), (0, DIMS.meaning - len(v)))
            for row in rows:
                lobe.store(said="", tokens=(), meaning=pad(row), intent=None, subject=None, object=None)
            best = [lobe.recall(pad(c).astype(np.float32), 1, CpuCompute()).best for c in cues]
            hit = [b is not None and b.id == lobe.all[i].id for i, b in enumerate(best)]
            out[f"زبير {how}، والمنسي {forgotten}"] = np.mean(hit)
    return out


def planning(seed: int) -> np.ndarray:
    """متاهات القشرة الجبهية: هل أول فعل أمثل؟ مخطِّط زبير يُعطى قوانين المتاهة كاملة، وقشرتنا تعلّمتها."""
    from zubair.brain.agent.planner import Planner
    from zubair.brain.agent.spec import DriveSpec, PlannerSpec

    rng = np.random.default_rng(seed)
    w = maze.make(MAZES // 4, rng)
    truth = maze.solve(w)
    best, cells = truth.max(-1), w.next.shape[1] // 2
    rows = np.arange(len(w.goal))
    ok = w.valid & (best > 0)
    ok[:, cells:] = False
    rows = rows[ok.any(1)]
    start = np.array([rng.choice(np.flatnonzero(ok[r])) for r in rows])
    ours = Prefrontal.load()
    for cue in maze.cues(w.goal[rows], 20, rng, switch=0).transpose(1, 0, 2):
        ours.hear(cue)
    act = [ours.decide(w.grid[rows], np.zeros(len(rows)), start).action]
    # جوعه 1 يهبط بقدر ما يناله، فمكافأته هي مكافأة المتاهة نفسها
    one = np.ones(1)
    drive = DriveSpec(np.zeros(1), one, one, np.zeros(1), one)
    spec = PlannerSpec(32, 8, 0.0, 0.0, 1, 16, 0.25, 1.0, 1.0, "cem", 4, 0.25, 0.5, 0.05)
    for long in (8, 24):  # أفقه كما هو، ثم أفق يكفي أبعد هدف
        chosen = []
        for r, s in zip(rows, start, strict=True):

            def step(sense, dev, a, r=r):
                state, alive = np.rint(sense[:, 0] * 2 * cells).astype(int), sense[:, 1]
                chance = alive * w.survive[r, state, a]
                need = np.sqrt(np.maximum(dev[:, 0] ** 2 - chance * w.reward[r, state, a], 0))
                after = np.stack([w.next[r, state, a] / (2 * cells), chance * ~w.done[r, state, a]], 1)
                return after.astype(np.float32), need[:, None].astype(np.float32)

            method = PlannerSpec(**{f: getattr(spec, f) for f in spec.__slots__} | {"horizon": long})
            plan = Planner(method, maze.GAMMA, drive, step, lambda a, b: np.zeros(len(a)), 4, seed)
            chosen.append(plan.plan(np.array([s / (2 * cells), 1.0]), np.ones(1)))
        act.append(np.array(chosen))
    return np.stack([best[rows, start] - truth[rows, start, a] <= 1e-3 for a in act], 1)


def words() -> tuple[float, float, float, int]:
    """فعل أم اسم؟ فصنا يسمع الكلمة بحركاتها، وشبكة صرف زبير تقرأ حروفها. والسقف لمن يقرأ بلا حركات."""
    from zubair.brain.core.morphology import classes

    lobe = Language.load()
    with np.load(tm.WEIGHTS.parent / "data" / "language.npz") as f:
        heard, concept = f["heard"], f["concept"]
    pick = np.random.default_rng(0).choice(len(heard), 6000, replace=False)
    heard, verb = heard[pick], concept[pick] == CONCEPTS.index("فعل")
    said = [lobe.understand(write(decode(h[:, 0], h[:, 1]))).concept == "فعل" for h in heard]
    bare = ["".join(c for c in write(decode(h[:, 0], h[:, 1])) if not "\u064b" <= c <= "\u0652") for h in heard]
    read = np.array([np.argmax(classes(b)) == 2 for b in bare])
    both: dict[str, list[bool]] = {}
    for b, v in zip(bare, verb, strict=True):
        both.setdefault(b, []).append(bool(v))
    most = sum(max(sum(v), len(v) - sum(v)) for v in both.values())
    fair = lambda got: (np.mean(got[verb]) + np.mean(~got[~verb])) / 2  # الصنفان بوزن واحد
    return fair(np.array(said)), fair(read), most / len(verb), len(verb)


def walking(pool) -> dict[str, tuple[np.ndarray, list]]:
    pool.map(tm.cortex, range(4), 1)
    halls = pool.map(_walk, [MAPS[i::8] for i in range(8)], 1)
    order = np.argsort([m for i in range(8) for m in MAPS[i::8]])
    return {n: np.concatenate([h[n] for h in halls])[order] for n in halls[0]}


def _walk(maps) -> dict[str, np.ndarray]:
    from zubair.tools.world_probe import make_reflex

    motor, reflex = Motor.load(), [make_reflex(s) for s in maps]
    who = {
        "motor": (lambda _, s: motor.decide(s), tm.SLIP),
        "cortex": (tm.zubairs(tm.best_child("cortex")), tm.SLIP),
        "reflex": (lambda ws, _: np.array([r(w.observe()) for r, w in zip(reflex, ws, strict=True)]), 0.0),
    }
    return {n: tm.live(walk, maps, tm.LIFE, slip)[0] for n, (walk, slip) in who.items()}


def main() -> None:
    if len(sys.argv) != 2 or not (Path(sys.argv[1]) / "zubair" / "world").is_dir():
        raise SystemExit("الاستعمال: python compare_zubair.py <مجلد مستودع زبير>")
    zubair = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(zubair))
    lines = [
        "# أجزاء هذا المخ أمام فصوص زبير",
        "",
        "الطرفان على المواد نفسها. وما لا سؤال مشترك فيه كُتب في README بلا رقم.",
        "",
        "| السؤال | هنا | زبير |",
        "|---|---|---|",
        f"| محاور النفس الثمانية: أكبر فرق بين وزنين | {psyche(zubair)} | الملفات نفسها |",
    ]
    got = memory(np.random.default_rng(0))
    for n in (0, 6):
        theirs = " ثم ".join(f"{got[f'زبير {how}، والمنسي {n}']:.1%}" for how in ("كما هو", "بعد طرح المتوسط"))
        lines.append(f"| أي ذكرى أرقام هذه؟ والمنسي {n} من 13 | {got[f'هنا، والمنسي {n}']:.1%} | {theirs} |")
    ours, theirs, limit, count = words()
    lines.append(
        f"| فعل أم اسم؟ {count} كلمة | {ours:.1%} بالحركات | {theirs:.1%} بلا حركات، وسقف القراءة بلا حركات {limit:.1%} |"
    )
    with Pool(4) as pool:
        plans = np.concatenate(pool.map(planning, range(900, 904), 1))
        o, short, long = plans.mean(0)
        lines.append(f"| أول خطوة مثلى في {len(plans)} متاهة | {o:.1%} | {short:.1%}، وبأفق 24 {long:.1%} |")
        d = walking(pool)
    low, high = tm.spread(d["motor"] - d["cortex"])
    lines.append(
        f"| بُعد الجسد عن توازنه D على {len(MAPS)} خريطة، والأقل أفضل | {d['motor'].mean():.2f}"
        f" | {d['cortex'].mean():.2f}، والفرق من {low:+.2f} إلى {high:+.2f} |"
    )
    lines += ["", "مخطِّط زبير أُعطي قوانين المتاهة كاملة، والقشرة الجبهية هنا تعلّمتها بالتجربة."]
    text = "\n".join(lines) + "\n"
    (WEIGHTS / "compare.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
