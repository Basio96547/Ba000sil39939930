"""التعلّم المستمر: الحركة ومساحة العمل تتغير أوزانهما أثناء الحياة، من راحة الجسد نفسه.

    PlasticMind   مخ يولد بالأوزان المحفوظة، ثم يعدّلها كل جسد بتجربته وحده

ثلاث آليات، ولا قاعدة تقول ماذا تغيّر في العالم:

- **يعيد ما فاجأه**: يتذكر اللحظات الأخيرة، ويعيد منها أكثرَ ما خالف توقعه.
- **يعود إلى ما وُلد به**: كل وزن يُشدّ قليلًا نحو قيمته الأولى، فلا يُمحى القديم بتجربة قصيرة.
- **يتعلم بقدر ما يخيب توقعه**: المفاجأة نفسها التي تصل المشاعر تفتح التعلّم. ما دامت كالمعتاد فالأوزان ثابتة، وإذا
  زادت على ثلاثة أضعاف المعتاد في عمره تغيّرت، ثم تثبت من جديد حين يعود توقعه صائبًا.

والاتصالات المقطوعة في التقليم لا تعود. كل شيء دفعات: لكل جسد أوزانه.

    mind.save("حياتي.npz")              ما تعلّمه، وخريطة مكانه، وما يعتاده من مفاجأة
    mind = PlasticMind.wake("حياتي.npz")   يستيقظ به. اللحظات التي كان يعيدها لا تُحفظ
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import workspace as ws
from awareness import ACTIONS, NEEDS
from mind import BEAT, GAMMA, Mind, Moment
from motor import Motor
from nafs import PARAMS

AHEAD = 9  # السم يظهر بعد ثماني نبضات
KEEP, BATCH, SYNC = 4000, 32, 200
RATE, HOME = 1e-3, 3.0  # خطوة التعلّم، وكم يُشدّ الوزن نحو قيمته الأولى
SLIP = 0.03  # خطوة عشوائية من كل 33، كما في train_motor.py: منها يجرّب ما لم يعتده
LATELY, LIFELONG = 50, 5000  # منافسات: المفاجأة «أخيرًا»، والمعتادة في عمره
WIRES = ("skip", "w1", "w2")

Params = dict[str, np.ndarray]


def forward(p: Params, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """كما في nafs، ولكل جسد أوزانه: x (N, K, X) ← (N, K, H) و(N, K, Y)."""
    h = np.tanh(x @ p["w1"] + p["b1"][:, None])
    return h, x @ p["skip"] + h @ p["w2"] + p["b2"][:, None]


def gradients(p: Params, x: np.ndarray, y: np.ndarray) -> tuple[Params, np.ndarray]:
    """تدرّج نصف مربع الخطأ لكل جسد، والخطأ مقصوص عند 1. ويعيد الخطأ قبل القصّ (N, K, Y)."""
    h, out = forward(p, x)
    error = out - y
    d = np.clip(error, -1, 1) / x.shape[1]
    dh = (d @ p["w2"].swapaxes(1, 2)) * (1 - h * h)
    turned = x.swapaxes(1, 2)
    return {
        "skip": turned @ d,
        "w1": turned @ dh,
        "b1": dh.sum(1),
        "w2": h.swapaxes(1, 2) @ d,
        "b2": d.sum(1),
    }, error


class Synapses:
    """أوزان شبكة واحدة، نسخة لكل جسد، تتغير بالتجربة."""

    def __init__(self, born: Params, bodies: int) -> None:
        self.mean, self.std = born["x_mean"], born["x_std"]
        self.born = {k: np.broadcast_to(born[k], (bodies, *born[k].shape)) for k in PARAMS}
        self.p = {k: v.copy() for k, v in self.born.items()}
        self.slow = self.p
        self.live = {k: self.born[k] != 0 if k in WIRES else np.True_ for k in PARAMS}
        self.m, self.s = ({k: np.zeros_like(v) for k, v in self.p.items()} for _ in range(2))
        self.t = 0

    def say(self, x: np.ndarray, slow: bool = False) -> np.ndarray:
        """x (N, K, X) بلا معايرة ← (N, K, 7)."""
        return forward(self.slow if slow else self.p, (x - self.mean) / self.std)[1]

    def learn(self, x: np.ndarray, y: np.ndarray, rate: np.ndarray) -> np.ndarray:
        """rate (N,): خطوة التعلّم لكل جسد، و0 لمن لا يتعلم الآن."""
        grads, error = gradients(self.p, (x - self.mean) / self.std, y)
        self.t += 1
        out = {}
        for k, g in grads.items():
            g = g * self.live[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.s[k] = 0.999 * self.s[k] + 0.001 * g * g
            move = (self.m[k] / (1 - 0.9**self.t)) / (np.sqrt(self.s[k] / (1 - 0.999**self.t)) + 1e-8)
            step = np.reshape(rate, (-1, *[1] * (g.ndim - 1)))
            out[k] = self.p[k] - step * (move + HOME * (self.p[k] - self.born[k]))
        self.p = {k: v.astype(np.float32) for k, v in out.items()}
        if self.t % SYNC == 0:
            self.slow = self.p
        return error


class Memory:
    """آخر ما عاشه كل جسد: ما كان أمامه من خيارات، وما اختار، وما ناله. والأولوية بقدر المفاجأة."""

    def __init__(self, bodies: int, rows: int, width: int, keep: int, ahead: int, gamma: float) -> None:
        shape = (keep, bodies)
        self.x = np.zeros((*shape, rows, width), np.float16)
        self.there = np.zeros((*shape, rows), bool)
        self.did = np.zeros(shape, np.int64)
        self.felt = np.zeros((*shape, len(NEEDS)), np.float32)
        self.ended = np.zeros(shape, bool)
        self.surprise = np.zeros(shape, np.float32)
        self.count, self.ahead, self.gamma = 0, ahead, gamma

    def put(self, x: np.ndarray, there: np.ndarray, did: np.ndarray) -> None:
        i = self.count % len(self.x)
        self.x[i], self.there[i], self.did[i], self.felt[i], self.ended[i] = x, there, did, 0, False
        # ما لم يُراجَع بعد يُعامل كأكثر ما فاجأه، فيُراجَع كل شيء مرة على الأقل
        self.surprise[i] = self.surprise.max(0).clip(0.1, None)
        self.count += 1

    def feel(self, relief: np.ndarray, ended: np.ndarray, weight: float = 1.0) -> None:
        i = (self.count - 1) % len(self.x)
        self.felt[i] += weight * relief * ~self.ended[i][:, None]
        self.ended[i] |= ended

    def review(self, net: Synapses, rng: np.random.Generator, rate: np.ndarray) -> None:
        """يعيد دفعة لكل جسد ويتعلم منها. rate (N,)."""
        keep, bodies = self.did.shape
        have = min(self.count, keep)
        if have < 200:
            return
        # ما اكتمل ما بعده فقط: من الأقدم حتى ما قبل الأخير بـahead
        ok = (self.count - have + np.arange(have - self.ahead)) % keep
        chance = np.cumsum(self.surprise[ok] ** 0.6 + 1e-3, 0)
        u = rng.random((BATCH, bodies)) * chance[-1]
        k = ok[np.stack([np.searchsorted(chance[:, b], u[:, b]) for b in range(bodies)], 1).clip(0, len(ok) - 1)]
        b = np.broadcast_to(np.arange(bodies), k.shape)
        span = (k[..., None] + np.arange(self.ahead)) % keep  # (BATCH, N, ahead)
        going = ~self.ended[span, b[..., None]]
        alive = np.cumprod(np.concatenate([np.ones((*k.shape, 1)), going], 2), 2).astype(np.float32)
        fade = (self.gamma ** np.arange(self.ahead)).astype(np.float32)
        y = (self.felt[span, b[..., None]] * (fade * alive[..., :-1])[..., None]).sum(2)
        after = (k + self.ahead) % keep
        later, there = self.x[after, b].astype(np.float32), self.there[after, b]  # (BATCH, N, rows, X)
        flat = later.transpose(1, 0, 2, 3).reshape(bodies, -1, later.shape[-1])
        total = net.say(flat).sum(2).reshape(bodies, BATCH, -1).transpose(1, 0, 2)
        best = np.where(there, total, -np.inf).argmax(2)
        i = np.arange(BATCH)[:, None]
        tail = net.say(later[i, b, best].transpose(1, 0, 2), slow=True).transpose(1, 0, 2)
        y = y + self.gamma**self.ahead * alive[..., -1:] * tail
        x = self.x[k, b, self.did[k, b]].astype(np.float32).transpose(1, 0, 2)
        error = net.learn(x, y.transpose(1, 0, 2).astype(np.float32), rate)
        self.surprise[k, b] = np.abs(error).sum(2).T


class PlasticMotor(Motor):
    def __init__(self, motor: Motor, bodies: int) -> None:
        super().__init__(motor.net, motor.mind)
        born = motor.net.params | {"x_mean": motor.net.x_mean, "x_std": motor.net.x_std}
        self.synapses = Synapses(born, bodies)
        self.seen = np.zeros(0)

    def relief(self, x: np.ndarray) -> np.ndarray:
        self.seen = x
        return self.synapses.say(x)


class PlasticMind(Mind):
    def __init__(self, params: Params, bodies: int, seed: int = 0, rate: float = RATE) -> None:
        super().__init__(params, bodies, PlasticMotor(Motor.load(), bodies))
        self.rng, self.rate = np.random.default_rng(seed), rate
        self.ideas = Synapses(params, bodies)
        self.steps = Memory(bodies, len(ACTIONS), len(self.motor.net.x_mean), KEEP, AHEAD, GAMMA)
        self.wins = Memory(bodies, ws.ROWS, len(ws.X_NAMES), KEEP // BEAT, 3, GAMMA**BEAT)
        self.usual, self.lately, self.beats = np.zeros(bodies), np.zeros(bodies), 0

    def save(self, path: str | Path, body: int = 0) -> None:
        """يحفظ حياة جسد واحد في npz. يُكتب جانبًا ثم يُبدَّل، فلا يتلف القديم إن انقطع الحفظ."""
        path, spots = Path(path), self.places
        life = {f"motor_{k}": v[body] for k, v in self.motor.synapses.p.items()}
        life |= {f"workspace_{k}": v[body] for k, v in self.ideas.p.items()}
        life |= {"what": spots.what[body], "colour": spots.colour[body], "when": spots.when[body]}
        life |= {"usual": self.usual[body], "lately": self.lately[body], "beats": self.beats, "now": self.now}
        aside = path.with_name(path.name + ".tmp")
        with open(aside, "wb") as f:
            np.savez_compressed(f, **life)
        os.replace(aside, path)

    @classmethod
    def wake(cls, path: str | Path) -> PlasticMind:
        """جسد واحد يستيقظ بما حفظه `save`. وما وُلد به يبقى أصله الذي يُشدّ إليه."""
        mind = cls.load(1)
        with np.load(path, allow_pickle=False) as f:
            for name, net in (("motor", mind.motor.synapses), ("workspace", mind.ideas)):
                got = {k: f[f"{name}_{k}"][None] for k in PARAMS}
                if any(got[k].shape != net.p[k].shape for k in PARAMS):
                    raise ValueError(f"{path}: أوزان {name} من نسخة أخرى من المخ")
                net.p = net.slow = got
            mind.places.what[0], mind.places.colour[0], mind.places.when[0] = (f["what"], f["colour"], f["when"])
            mind.usual[0], mind.lately[0], mind.beats = (f["usual"], f["lately"], int(f["beats"]))
            mind.now = -(-int(f["now"]) // BEAT) * BEAT  # يبدأ يقظته بمنافسة جديدة
        return mind

    @property
    def openness(self) -> np.ndarray:
        """كم ينفتح التعلّم عند كل جسد (N,): 0 ما دامت المفاجأة دون ثلاثة أضعاف المعتاد، و1 حين تبلغ ستة."""
        if self.beats < 2 * LATELY:  # لم يعش ما يكفي ليعرف المعتاد
            return np.zeros(len(self.usual))
        return np.clip(self.lately / (3 * self.usual + 1e-9) - 1, 0, 1)

    def score(self, m: Moment) -> np.ndarray:
        return np.where(m.there, self.ideas.say(m.offers).sum(2), -np.inf)

    def decide(self, senses: np.ndarray) -> np.ndarray:
        beat = self.now % BEAT == 0
        senses = np.asarray(senses, np.float32)
        self.sense(senses)
        if beat:
            m = self.gather(senses)
            won = self.score(m).argmax(1)
            self.wins.put(m.offers, m.there, won)
            self.ignite(m, won)
            size = np.abs(self.feelings.surprise)
            self.beats += 1
            self.lately += (size - self.lately) / min(self.beats, LATELY)
            calm = self.openness == 0  # ما يجري والتعلّم مفتوح ليس من المعتاد
            self.usual += calm * (size - self.usual) / min(self.beats, LIFELONG)
        act = self.act()
        loose = self.rng.random(len(act)) < SLIP
        act = np.where(loose, self.rng.integers(0, len(ACTIONS), len(act)), act)
        self.steps.put(self.motor.seen, np.ones((len(act), len(ACTIONS)), bool), act)
        return act

    def feel(self, relief: np.ndarray, ended: np.ndarray) -> None:
        """ما ناله الجسد من فعله الأخير (N, 7)، وهل انقطعت حياته بإغماء. ثم يتعلم إن خاب توقعه."""
        super().feel(relief, ended)
        self.steps.feel(relief, ended)
        since = (self.now - 1) % BEAT
        self.wins.feel(relief, ended, GAMMA**since)
        rate = self.rate * self.openness
        if rate.any():
            self.steps.review(self.motor.synapses, self.rng, rate)
            if since == BEAT - 1:
                self.wins.review(self.ideas, self.rng, rate)
