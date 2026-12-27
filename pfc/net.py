"""طبقات القشرة الجبهية: مرور أمامي وانتشار خلفي مكتوبان باليد، بـ numpy وحده.

- mem: ذاكرة عاملة (GRU) تحفظ التعليمة بعد اختفائها.
- plan: المخطِّط. طبقة واحدة تعيد نفسها، وكل إعادة «خطوة تفكير» تنقل الخبر خانةً واحدة.
- habit: المسار الاندفاعي. نظرة واحدة إلى ما حوله، ولا يعرف الهدف.
- meta: شبكة ثانية لا ترى العالم، بل نشاط المخطِّط وحده، وتقدّر: هل اختياري صائب؟ وهل استقر تقديري؟
"""

from __future__ import annotations

import numpy as np

from pfc.world import FEATURES, GOALS, WALL

Params = dict[str, np.ndarray]
CUE = GOALS + 1  # لون الصندوق + إشارة «هذه لك»
MEMORY, PLAN, HABIT, META = 16, 40, 64, 48
SIGNALS = 17  # ما تراه المراقبة فوق نشاط الخلايا، انظر cortex.thoughts
VIEW = 2  # مدى نظر المسار الاندفاعي بالخانات


def init(rng: np.random.Generator, dtype=np.float32) -> Params:
    """شبكة حديثة الولادة، خلاياها أكثر من الحاجة: التقليم يأتي بعد التعلّم."""

    def w(n_in: int, n_out: int, gain: float = 1.0) -> np.ndarray:
        return (rng.normal(0, gain * n_in**-0.5, (n_in, n_out))).astype(dtype)

    return {
        "mem_x": w(CUE, 3 * MEMORY),
        "mem_h": w(MEMORY, 3 * MEMORY),
        "mem_b": np.zeros(3 * MEMORY, dtype),
        "plan_x": w(FEATURES, 2 * PLAN, 2.0),
        "plan_m": w(MEMORY, 2 * PLAN),
        "plan_h": w(5 * PLAN, 2 * PLAN),
        "plan_b": np.zeros(2 * PLAN, dtype),
        "plan_q": w(PLAN, 4, 0.1),
        "plan_qb": np.zeros(4, dtype),
        **init_mlp("habit", FEATURES * (2 * VIEW + 1) ** 2, HABIT, 4, rng, dtype),
        **init_mlp("meta", PLAN + SIGNALS, META, 2, rng, dtype),
    }


def init_mlp(name: str, n_in: int, hidden: int, n_out: int, rng, dtype=np.float32) -> Params:
    return {
        f"{name}_w1": rng.normal(0, n_in**-0.5, (n_in, hidden)).astype(dtype),
        f"{name}_b1": np.zeros(hidden, dtype),
        f"{name}_w2": rng.normal(0, 0.1 * hidden**-0.5, (hidden, n_out)).astype(dtype),
        f"{name}_b2": np.zeros(n_out, dtype),
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * x))  # مستقرة عند القيم الكبيرة


# ---------- الذاكرة العاملة ----------


def memory_step(p: Params, x: np.ndarray, h: np.ndarray):
    """x (N, CUE) وh (N, M) ← h الجديدة وما يحتاجه الانتشار الخلفي."""
    ux, uh, b = x @ p["mem_x"], p["mem_h"], p["mem_b"]
    m = h.shape[1]
    keep = sigmoid(ux[:, :m] + h @ uh[:, :m] + b[:m])
    read = sigmoid(ux[:, m : 2 * m] + h @ uh[:, m : 2 * m] + b[m : 2 * m])
    fresh = np.tanh(ux[:, 2 * m :] + (read * h) @ uh[:, 2 * m :] + b[2 * m :])
    return keep * h + (1 - keep) * fresh, (x, h, keep, read, fresh)


def memory_forward(p: Params, cues: np.ndarray):
    """cues (N, T, CUE) ← الذاكرة بعد آخر لحظة (N, M)."""
    assert cues.ndim == 3 and cues.shape[2] == CUE, cues.shape
    h = np.zeros((len(cues), p["mem_h"].shape[0]), cues.dtype)
    tape = []
    for t in range(cues.shape[1]):
        h, saved = memory_step(p, cues[:, t], h)
        tape.append(saved)
    return h, tape


def memory_backward(p: Params, tape: list, dh: np.ndarray) -> Params:
    g = {k: np.zeros_like(p[k]) for k in ("mem_x", "mem_h", "mem_b")}
    uh, m = p["mem_h"], dh.shape[1]
    for x, h, keep, read, fresh in reversed(tape):
        d_fresh = dh * (1 - keep) * (1 - fresh * fresh)
        d_keep = dh * (h - fresh) * keep * (1 - keep)
        back = d_fresh @ uh[:, 2 * m :].T  # تدرّج read*h
        d_read = back * h * read * (1 - read)
        du = np.concatenate([d_keep, d_read, d_fresh], 1)  # (N, 3M)
        g["mem_x"] += x.T @ du
        g["mem_b"] += du.sum(0)
        g["mem_h"][:, : 2 * m] += h.T @ du[:, : 2 * m]
        g["mem_h"][:, 2 * m :] += (read * h).T @ d_fresh
        dh = dh * keep + back * read + d_keep @ uh[:, :m].T + d_read @ uh[:, m : 2 * m].T
    return g


# ---------- المخطِّط ----------


def gather(h: np.ndarray) -> np.ndarray:
    """كل خانة مع جاراتها الأربع: (N, H, W, C) ← (N·H·W, 5C)، وخارج الحدود صفر."""
    n, height, width, c = h.shape
    out = np.zeros((n, height, width, 5, c), h.dtype)
    out[..., 0, :] = h
    out[:, 1:, :, 1] = h[:, :-1]
    out[:, :-1, :, 2] = h[:, 1:]
    out[:, :, 1:, 3] = h[:, :, :-1]
    out[:, :, :-1, 4] = h[:, :, 1:]
    return out.reshape(-1, 5 * c)


def gather_back(d: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    n, height, width, c = shape
    d = d.reshape(n, height, width, 5, c)
    out = d[..., 0, :].copy()
    out[:, :-1] += d[:, 1:, :, 1]
    out[:, 1:] += d[:, :-1, :, 2]
    out[:, :, :-1] += d[:, :, 1:, 3]
    out[:, :, 1:] += d[:, :, :-1, 4]
    return out


def plan_input(p: Params, x: np.ndarray, m: np.ndarray) -> np.ndarray:
    assert x.ndim == 4 and x.shape[3] == FEATURES and m.shape[0] == x.shape[0], (x.shape, m.shape)
    return x @ p["plan_x"] + (m @ p["plan_m"])[:, None, None] + p["plan_b"]  # (N, H, W, 2C)


def think(p: Params, e: np.ndarray, h: np.ndarray):
    """خطوة تفكير واحدة: h (N, H, W, C) ← h الجديدة وما يحتاجه الانتشار الخلفي."""
    near = gather(h)
    u = (near @ p["plan_h"]).reshape(e.shape) + e
    c = h.shape[3]
    gate, new = sigmoid(u[..., :c]), np.tanh(u[..., c:])
    return h + gate * (new - h), (near, h, gate, new)


def values(p: Params, h: np.ndarray) -> np.ndarray:
    return h @ p["plan_q"] + p["plan_qb"]  # (N, H, W, 4)


def plan_forward(p: Params, x: np.ndarray, m: np.ndarray, steps: int):
    """← القيم بعد كل خطوة تفكير، قائمة من (N, H, W, 4)."""
    e = plan_input(p, x, m)
    h = np.zeros(x.shape[:3] + (p["plan_q"].shape[0],), e.dtype)
    hs, tape = [], []
    for _ in range(steps):
        h, saved = think(p, e, h)
        hs.append(h)
        tape.append(saved)
    return [values(p, h) for h in hs], (x, m, hs, tape)


def plan_backward(p: Params, cache, dqs: list[np.ndarray | None]) -> tuple[Params, np.ndarray]:
    """dqs: تدرّج الخسارة لقيم كل خطوة ← تدرّج المعاملات وتدرّج الذاكرة."""
    x, m, hs, tape = cache
    g = {k: np.zeros_like(p[k]) for k in ("plan_h", "plan_q", "plan_qb")}
    dh, de, c = np.zeros_like(hs[0]), 0, hs[0].shape[3]
    for h_out, (near, h, gate, new), dq in zip(reversed(hs), reversed(tape), reversed(dqs), strict=True):
        if dq is not None:
            g["plan_q"] += h_out.reshape(-1, c).T @ dq.reshape(-1, 4)
            g["plan_qb"] += dq.sum((0, 1, 2))
            dh = dh + dq @ p["plan_q"].T
        du = np.concatenate([dh * (new - h) * gate * (1 - gate), dh * gate * (1 - new * new)], 3)
        flat = du.reshape(-1, 2 * c)
        g["plan_h"] += near.T @ flat
        de = de + du
        dh = dh * (1 - gate) + gather_back(flat @ p["plan_h"].T, h.shape)
    g["plan_x"] = x.reshape(-1, FEATURES).T @ de.reshape(-1, 2 * c)
    dm = de.sum((1, 2))  # (N, 2C)
    g["plan_m"], g["plan_b"] = m.T @ dm, dm.sum(0)
    return g, dm @ p["plan_m"].T


# ---------- المسار الاندفاعي والمراقبة ----------


def look_around(x: np.ndarray) -> np.ndarray:
    """ما حول كل خانة بمدى VIEW، وخارج الحدود جدار ← (N·H·W, FEATURES·(2·VIEW+1)²)."""
    n, height, width, f = x.shape
    side = 2 * VIEW + 1
    padded = np.zeros((n, height + 2 * VIEW, width + 2 * VIEW, f), x.dtype)
    padded[..., WALL] = 1
    padded[:, VIEW:-VIEW, VIEW:-VIEW] = x
    windows = np.lib.stride_tricks.sliding_window_view(padded, (side, side), axis=(1, 2))
    return windows.reshape(n * height * width, -1)


def mlp_forward(p: Params, name: str, x: np.ndarray):
    h = np.tanh(x @ p[f"{name}_w1"] + p[f"{name}_b1"])
    return h @ p[f"{name}_w2"] + p[f"{name}_b2"], (x, h)


def mlp_backward(p: Params, name: str, cache, d: np.ndarray) -> Params:
    x, h = cache
    dh = (d @ p[f"{name}_w2"].T) * (1 - h * h)
    return {
        f"{name}_w1": x.T @ dh,
        f"{name}_b1": dh.sum(0),
        f"{name}_w2": h.T @ d,
        f"{name}_b2": d.sum(0),
    }
