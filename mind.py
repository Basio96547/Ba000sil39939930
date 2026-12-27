"""المخ الواحد: كل لحظة يحسّ، فيعرف أين هو، فيتذكر، فتتنافس الأجزاء، فيصل الفائز إليها كلها، فيتحرك الجسد.

    الوعي (awareness)   أين أنا من بيتي؟ وهل ينتهي هذا الجسد قريبًا؟
    الحُصين (Places)    ماذا رأيت، وأين؟
    الحركة (motor)      ماذا أفعل هنا؟ وكم يريحني؟
    مساحة العمل         أي اقتراح يفوز؟
    القشرة الجبهية      كيف أبلغه؟

كل شيء دفعات: الصف الواحد جسد واحد، ولكل جسد ذاكرته.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import workspace as ws
from awareness import softmax
from motor import Motor, options
from nafs import PARAMS, WEIGHTS
from pfc.cortex import Prefrontal

NOWHERE = np.array([99, 99])
BEAT = 4  # يبقى الفائز في مساحة العمل أربع نبضات، ثم تعود المنافسة


@dataclass(slots=True)
class Moment:
    """ما كان في مساحة العمل عند آخر منافسة، ويراه كل جزء."""

    offers: np.ndarray  # (N, ROWS, X)
    cell: np.ndarray  # (N, ROWS, 2)
    there: np.ndarray  # (N, ROWS)


class Mind:
    def __init__(self, params: dict[str, np.ndarray], bodies: int = 1, motor: Motor | None = None) -> None:
        self.p = params
        self.motor = motor or Motor.load()
        self.places = ws.Places(bodies)
        self.route = ws.Route(Prefrontal.load(), bodies)
        self.now = 0
        self.goal = np.tile(NOWHERE, (bodies, 1))  # الفائز الآن، أو NOWHERE إن فازت العادة
        self.value = np.zeros(bodies, np.float32)  # تقدير القشرة الجبهية لطريقه
        self.stale = np.zeros(bodies, bool)  # تغيّرت الخريطة بعد رسم الطريق
        self.here = np.zeros((bodies, 2), np.int64)
        self.habit = np.zeros(bodies, np.int64)
        self.promise = np.zeros((bodies, 7), np.float32)

    @classmethod
    def load(cls, bodies: int = 1, path: Path = WEIGHTS / "workspace.npz") -> Mind:
        with np.load(path, allow_pickle=False) as f:
            return cls({k: f[k] for k in (*PARAMS, "x_mean", "x_std")}, bodies)

    def reborn(self, body: int) -> None:
        """جسد جديد في عالم جديد: لا يتذكر شيئًا."""
        self.places.forget(body)
        self.goal[body], self.stale[body] = NOWHERE, False

    def sense(self, senses: np.ndarray) -> None:
        """كل نبضة: أين أنا؟ وماذا حولي؟ وماذا اعتدت أن أفعل هنا؟"""
        mind, rows = self.motor.mind, np.arange(len(senses))
        still = np.zeros(len(senses), np.int64)
        off = mind.feel("place", senses, still, senses) * mind.place_scale
        self.here = np.clip(np.rint(off).astype(np.int64), -ws.REACH, ws.REACH)
        self.stale |= self.places.see(senses, self.here, self.now)
        relief = self.motor.relief(options(mind, senses))  # (N, 9, 7)
        self.habit = relief.sum(2).argmax(1)
        self.promise = relief[rows, self.habit]

    def gather(self, senses: np.ndarray) -> Moment:
        """يجمع اقتراحات الأجزاء للمنافسة."""
        still = np.zeros(len(senses), np.int64)
        end = softmax(self.motor.mind.feel("end", senses, still, senses))[:, 1]
        return Moment(*ws.offers(self.places, senses, self.here, self.now, self.promise, end, self.goal, self.value))

    def ignite(self, m: Moment, winner: np.ndarray) -> None:
        """يصل الفائز (رقم الصف) إلى القشرة الجبهية، فترسم طريقه إن كان جديدًا أو تغيّرت الخريطة."""
        goal = np.where((winner > 0)[:, None], m.cell[np.arange(len(winner)), winner], NOWHERE)
        draw = np.flatnonzero((winner > 0) & ((goal != self.goal).any(1) | self.stale))
        self.route.plan(self.places, draw, self.here[draw], goal[draw])
        self.stale[draw] = False
        self.goal = goal

    def act(self) -> np.ndarray:
        """يمشي الجسد نحو الفائز. فإن فازت العادة، أو بلغه، تصرّف بالعادة."""
        far = np.abs(self.goal - self.here).sum(1)
        g = np.clip(self.goal + ws.REACH, 0, ws.SIDE - 1)
        beside = self.places.what[np.arange(len(g)), g[:, 1], g[:, 0], ws.WATER] > 0  # الماء يُبلغ من جانبه
        body = np.flatnonzero((self.goal != NOWHERE).any(1) & (far > beside))
        out, self.value = self.habit.copy(), np.zeros(len(g), np.float32)
        out[body], self.value[body] = self.route.step(body, self.here[body])
        self.now += 1
        return out

    def decide(self, senses: np.ndarray) -> np.ndarray:
        """حواس (N, 273) ← فعل لكل جسد."""
        senses = np.asarray(senses, np.float32)
        self.sense(senses)
        if self.now % BEAT == 0:
            m = self.gather(senses)
            self.ignite(m, ws.compete(self.p, m.offers, m.there))
        return self.act()
