"""اللسان: يصل فص اللغة الجاهز (`language.py`) بجسد يتحرك (`motor.py`). لا شبكة جديدة ولا تدريب هنا.

يقول ما يفعله الجسد الآن، ويفهم أي فعل تعنيه كلمة يسمعها. والمكتوب باليد هو `VERBS` وحده: فعل عربي واحد لكل
نوع من أفعال الجسد. أما «آكِل» من «أَكَلَ»، وأن «مَشْرُوب» من الشرب، فمن عمل الشبكة.

كلمة واحدة لا جملة: هذا حد فص اللغة نفسه.
"""

from __future__ import annotations

from language import Language
from motor import KIND_OF, KINDS

VERBS = dict(zip(KINDS, ("هَدَأَ", "ذَهَبَ", "أَكَلَ", "شَرِبَ", "نَامَ", "لَمَسَ"), strict=True))


class Tongue:
    """تُشتق الكلمات مرة واحدة عند التحميل وتبقى في الرام، فلا حساب لغوي في حلقة الحياة."""

    def __init__(self, lobe: Language) -> None:
        self.lobe = lobe
        self._doing = [lobe.derive(VERBS[kind], "فاعل").word for kind in KINDS]
        self._roots = {lobe.understand(verb).root: kind for kind, verb in VERBS.items()}

    @classmethod
    def load(cls) -> Tongue:
        return cls(Language.load())

    def say(self, action: int) -> str:
        """رقم الفعل في ACTIONS ← ما يفعله الآن: «شَارِب»."""
        return self._doing[KIND_OF[action]]

    def hear(self, word: str) -> str | None:
        """كلمة مشكولة ← نوع الفعل الذي تعنيه من KINDS، أو None إن لم تكن من أفعال هذا الجسد."""
        return self._roots.get(self.lobe.understand(word).root)
