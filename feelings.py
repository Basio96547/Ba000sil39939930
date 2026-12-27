"""المشاعر من حال الجسد: ما يجري في مساحة العمل يصل محاور النفس (`nafs.py`)، فتتغير حالها.

لا يُقال هنا «جائع إذن حزين». ما يصل النفس ثلاث إشارات تحسبها آليات قائمة:

    مفاجأة الراحة   ما ناله الجسد، ناقص ما توقعته مساحة العمل. فوق المتوقع سرور، ودونه فقد
    توقّع النهاية    منطقة الوجود في الوعي: هل ينتهي هذا الجسد قريبًا؟
    التعب والمأوى    من حواس الجسد: التعب مكان قلة النوم، والبيت مكان الأمان

والباقي عمل الشبكات التي تعلّمت من البشر ومن قواعد الدراسة. المخرج خمسة أرقام، وحدتها الانحراف المعياري، وصفرها
المعتاد. أرقام تُقاس، وليست دليلًا على أن وراءها شعورًا.

**ولا يقرؤها قرار.** جُرّب إدخالها في منافسة مساحة العمل: أربعة أطفال تدرّبوا معها وأربعة بلاها، ثم عاشوا على 48 خريطة
جديدة. الفرق في D كان -0.001، ومجال 95% من -0.016 إلى +0.013. لم يثبت نفع ولا ضرر، فبقي الأبسط.
"""

from __future__ import annotations

import numpy as np

from awareness import AT, NEEDS
from nafs import EMOTIONS, Event, Nafs

DAY = 240  # نبضات اليوم في عالم زبير
REST = 20  # نبضات بين كل راحة وأخرى: ساعتان، وهي أكثر ما رأته شبكة المرونة
STRIKING = 3.0  # المفاجأة حدث إن زادت على ثلاثة أضعاف المعتاد عند هذا الجسد
FATIGUE = AT["body"].start + NEEDS.index("راحة")


class Feelings:
    def __init__(self, bodies: int) -> None:
        self.minds = [Nafs() for _ in range(bodies)]
        self.usual = np.full(bodies, 0.05)  # متوسط حجم المفاجأة في عمره
        self.surprise = np.zeros(bodies)
        self.age = np.zeros(bodies, np.int64)

    def reborn(self, body: int) -> None:
        self.minds[body] = Nafs()
        self.usual[body], self.surprise[body], self.age[body] = 0.05, 0, 0

    @property
    def state(self) -> np.ndarray:
        """بُعد كل شعور عن معتاده (N, 5)، بترتيب EMOTIONS."""
        return np.array([n.state - n.baseline for n in self.minds], np.float32)

    def beat(
        self, surprise: np.ndarray, end: np.ndarray, senses: np.ndarray, sheltered: np.ndarray, ticks: int
    ) -> None:
        """بعد كل منافسة: المفاجأة (N,)، واحتمال النهاية (N,)، والحواس (N, 273)، وهل تحته بيت (N,)."""
        self.surprise, before = surprise, self.age // REST
        self.age += ticks
        for b, n in enumerate(self.minds):
            size = abs(surprise[b]) / self.usual[b]
            if size > STRIKING:
                strength = float(np.tanh(size / STRIKING - 1))
                n.live(
                    Event(
                        loss=strength * (surprise[b] < 0),
                        pleasant=strength * (surprise[b] > 0),
                        threat=float(end[b]),
                        sleep_loss=float(np.clip(senses[b, FATIGUE], 0, 1)),
                        safety=float(sheltered[b] > 0),
                    )
                )
            if self.age[b] // REST > before[b]:
                n.rest(REST * 24 / DAY)
        self.usual += (np.abs(surprise) - self.usual) / np.minimum(self.age / ticks + 1, 500)


assert EMOTIONS[0] == "سعادة"
