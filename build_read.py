"""يبني data/read.npz من مصدرين كتبهما بشر، ورخصة الناتج CC BY-SA 4.0:

- جداول UniMorph العربية (CC BY-SA 3.0): كل صيغة مكتوبة ومعها أصلها المشكول ونوعها.
- أكثر 50 ألف كلمة في ترجمات الأفلام (FrequencyWords 2018، CC BY-SA 4.0): الكلمة كما كُتبت وكم مرة قيلت، بلا تحليل.

    python build_read.py

الكلمة المكتوبة قد تكون أكثر من أصل: «كتب» كَتَبَ أو كُتُب. وأيها أكثر؟ لا أحد كتب الجواب، فيُستخرج من تكرار كل صيغ
الأصل معًا (`share`): من تكثر «يكتب» و«كتبت» و«الكتب» كلها يُعرف نصيب كل أصل من «كتب».

    seen (N, WRITTEN) ← letters وvowels (N, SPOKEN) وkind (N,)
    flags (N,): 1 فيها «ال»، 2 مضارع، 4 تقبل ضميرًا ملتصقًا، 8 كلمة كما كُتبت بلواصقها    weight (N,)    group (N,): الأصول القريبة معًا

صيغ الإعراب التي تُكتب سواءً صف واحد. والمثنى والمبني للمجهول والأمر نادرة في الكلام، فوزنها أقل: اختيار معلن هنا.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import language
from language import LETTERS, VOWELS, Sounds, sounds
from read import END, KINDS, SPOKEN, TOOL, VERB, fold, look, print_of

DATA = Path(__file__).parent / "data"
URL = "https://raw.githubusercontent.com/unimorph/ara/e9b7521ab75e3a7da6f996a428031164993e6f19/ara_atb"
SHA = "7591a52634b0bbe6b6e28b4f4455d863a0c2580653526d23c04217e5f08b0961"
KIND = {"N": 0, "ADJ": 1, "V": 2}
RARE = {"DU": 0.1, "PASS": 0.15, "IMP": 0.15}
COMMON = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/ar/ar_50k.txt"
COMMON_SHA = "bbe98b4b92902b392bdefa2e555a108fdb42a5dd79d261674be5ab666229e19f"
REAL = 120_000  # نصيب الكلمات المكتوبة فعلًا في كل دورة تعلّم

# ————— ما يلصقه الناس بالكلمة في الكتابة: إملاء، لا صرف —————
BEFORE = {
    "اسم": ("و", "ف", "ب", "ل", "ك", "وب", "ول", "فب", "فل", "وك"),
    "ماض": ("و", "ف", "ل"),
    "مضارع": ("س", "و", "ف", "وس", "فس", "ل", "ول", "فل"),
    "أداة": ("و", "ف"),
}
AFTER = ("ه", "ها", "هم", "ك", "ي", "نا", "كم", "ني", "هما", "هن")
#: الأدوات والضمائر: قائمة مغلقة في كل لغة. التي بعدها + تقبل ضميرًا: «عليه»
TOOLS = """من+ في+ على علي+ إلى إلي+ عن+ مع+ بـ+ لـ+ ل+ ب+ ك أن+ إن+ كأن+ لكن+ لأن+ لعل+ ليت+ لا لم لن ما ماذا هل أ أو أم ثم حتى إذا إذ لو لولا لما قد لقد سوف
كي لكي بل إلا سوى غير+ منذ مذ حين حينما عندما بينما كلما مهما أينما كما مما عما بما فيما ربما إنما كأنما هذا هذه ذلك تلك هؤلاء أولئك هذان هاتان ذاك
الذي التي الذين اللذان اللتان اللواتي اللاتي أنا أنت أنتما أنتم أنتن هو هي هما هم هن نحن كيف أين متى لماذا لم كم أي أية أيها أيتها يا هنا هناك هنالك
نعم كلا بلى أجل أما إما ألا هلا ليس كل+ بعض+ عند+ لدى لدي+ بين+ بعد+ قبل+ فوق+ تحت+ أمام+ خلف+ وراء+ حول+ دون+ ضد+ نحو+ خلال+ عبر+ أثناء+ حيث الآن أيضا فقط جدا"""


def heard(text: str) -> Sounds:
    """أصوات الأصل، حتى SPOKEN، وبلا حركة الآخر: المصادر لا تتفق على كتابتها."""
    old, language.SLOTS = language.SLOTS, SPOKEN + 1
    try:
        said = sounds(text)
    finally:
        language.SLOTS = old
    if said[-1][1] in "aiu":
        said = (*said[:-1], (said[-1][0], "0"))
    return said


def encode(said: Sounds) -> tuple[np.ndarray, np.ndarray]:
    letters, vowels = np.full(SPOKEN, END, np.int8), np.full(SPOKEN, -1, np.int8)
    for i, (c, v) in enumerate(said):
        letters[i], vowels[i] = LETTERS.index(c), VOWELS.index(v)
    return letters, vowels


def skeleton(said: Sounds) -> str:
    """ما يشترك فيه الأصل وإخوته تقريبًا: حروفه القوية بلا زوائد معروفة. للتقسيم وحده، ولا يُدرَّب عليه."""
    s = re.sub("[ءاويةت]", "", "".join(c for c, _ in said))
    s = re.sub("^[منس](?=..)", "", s)
    return re.sub(r"(.)\1+", r"\1", s)[:3]


def download(url: str, sha: str) -> str:
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"بصمة {url} لا تطابق المتوقعة")
    return blob.decode("utf-8")


def group_of(kind: int, flags: int) -> str:
    return "أداة" if kind == TOOL else "اسم" if kind != VERB else "مضارع" if flags & 2 else "ماض"


def analyses(word: str, forms: dict[str, list[int]], items: list) -> list[tuple[int, str]]:
    """كل ما قد تكونه كلمة مكتوبة: (رقم الصف، اللواصق)."""
    out = []
    for pre in ("", *sorted({p for v in BEFORE.values() for p in v})):
        if not word.startswith(pre):
            continue
        rest = [word[len(pre) :]]
        if pre.endswith("ل") and rest[0].startswith("ل"):
            rest.append("ا" + rest[0])  # للبيت = ل + البيت
        for stem in rest:
            for suf in ("", *AFTER):
                core = stem[: len(stem) - len(suf)]
                if not core or not stem.endswith(suf):
                    continue
                tries = {core}
                if suf:
                    tries |= {core[:-1] + "ه"} if core[-1] == "ت" else {core[:-1] + "ي"} if core[-1] == "ا" else set()
                for form in tries:
                    for i in forms.get(form, ()):
                        (_, _, kind), (flags, _) = items[i]
                        if pre and pre not in BEFORE[group_of(kind, flags)]:
                            continue
                        if suf and (not flags & 4 or flags & 1 or (suf == "ني" and kind != VERB)):
                            continue
                        out.append((i, f"{pre}+{suf}"))
    return out


def share(counts: list[tuple[str, int]], items: list) -> dict[tuple[str, int], float]:
    """(الكلمة المكتوبة، رقم الصف) ← كم مرة يُظن أنها قيلت بهذا المعنى. تكرار التوقع والتقدير على نصيب كل أصل."""
    forms = defaultdict(list)
    for i, ((form, _, _), _) in enumerate(items):
        forms[form].append(i)
    seen = [(w, n, a) for w, n in counts if (a := analyses(w, forms, items))]
    lemma = lambda i: items[i][0][1:]
    how_common, glued = defaultdict(lambda: 1.0), defaultdict(lambda: 1.0)
    for _ in range(20):
        new_l, new_g, out = defaultdict(lambda: 0.3), defaultdict(lambda: 0.3), {}
        for w, n, a in seen:
            p = np.array([how_common[lemma(i)] * glued[g, items[i][0][2]] * items[i][1][1] for i, g in a])
            p /= p.sum()
            for (i, g), q in zip(a, p, strict=True):
                # الجذر التربيعي: لا تطغى «لا» و«كان» على عشرات الآلاف غيرهما
                new_l[lemma(i)] += n**0.5 * q
                new_g[g, items[i][0][2]] += n**0.5 * q
                out[w, i] = out.get((w, i), 0) + n * q
        total = sum(new_g.values())
        how_common, glued = new_l, defaultdict(lambda: 1e-6, {k: v / total for k, v in new_g.items()})
    print(f"كلمات الترجمات: {len(seen)} من {len(counts)} لها أصل معروف")
    return out


def main() -> None:
    dropped, rows, spoken = Counter(), {}, {}
    for line in download(URL, SHA).splitlines():
        if not line.strip():
            continue
        lemma, form, tags = line.split("\t")
        tags = set(tags.strip().split(";"))
        kind = next(v for k, v in KIND.items() if k in tags)
        if lemma not in spoken:
            try:
                spoken[lemma] = heard(lemma)
            except ValueError:
                spoken[lemma] = None
        if spoken[lemma] is None:
            dropped["أصل لا يُقرأ أو أطول من المدى"] += 1
            continue
        try:
            look(form)
        except ValueError:
            dropped["صيغة طويلة أو فيها غير الحروف"] += 1
            continue
        flags = (1 if "DEF" in tags and fold(form).startswith("ال") else 0) | (2 if "IPFV" in tags else 0)
        flags |= 4 if "PSSD" in tags or (kind == VERB and "PASS" not in tags) else 0
        weight = min([RARE[t] for t in RARE if t in tags], default=1.0)
        key = (fold(form), spoken[lemma], kind)
        old = rows.get(key, (0, 0.0))
        rows[key] = (old[0] | flags, max(old[1], weight))
    tools = {fold(t.rstrip("+")): 4 if t.endswith("+") else 0 for t in TOOLS.replace("ـ", "").split()}
    rows |= {(t, (), TOOL): (f, 1.0) for t, f in tools.items()}
    items = sorted((k, v) for k, v in rows.items() if not (k[0] in tools and k[2] != TOOL))
    counts = Counter()
    for line in download(COMMON, COMMON_SHA).splitlines():
        word, n = line.split()
        try:
            look(word)
        except ValueError:
            continue
        counts[fold(word)] += int(n)
    said = share(list(counts.items()), items)
    scale = REAL / sum(v**0.5 for v in said.values())
    real = [((w, *items[i][0][1:]), (items[i][1][0] | 8, scale * v**0.5)) for (w, i), v in said.items() if v >= 1]
    items = [(k, (f, w * 0.5)) for k, (f, w) in items] + sorted(real)

    number: dict[str, int] = {}
    group = [-1 if k == TOOL else number.setdefault(skeleton(s), len(number)) for (_, s, k), _ in items]
    coded = [encode(s) for (_, s, _), _ in items]
    np.savez_compressed(
        DATA / "read.npz",
        seen=np.stack([look(w) for (w, _, _), _ in items]),
        letters=np.stack([c for c, _ in coded]),
        vowels=np.stack([v for _, v in coded]),
        kind=np.array([k for (_, _, k), _ in items], np.int8),
        flags=np.array([f for _, (f, _) in items], np.int8),
        weight=np.array([w for _, (_, w) in items], np.float32),
        group=np.array(group, np.int32),
        known=np.array([print_of(k, s or w) for (w, s, k), _ in items], np.uint32),
        source=np.array("بشر: جداول UniMorph العربية ara_atb، وتكرار الكلمات من FrequencyWords 2018 (CC BY-SA 4.0)"),
    )
    print(len(items), "صف، منها", len(real), "كما كُتبت.", len({(s, k) for (_, s, k), _ in items}), "أصل،", len(number), "مجموعة.", dict(dropped))
    for w in ("كتب", "بيت", "قال", "يوم", "علم", "المدرسه"):
        print(w, sorted([(round(v), items_name(items, i)) for (x, i), v in said.items() if x == w], reverse=True)[:4])


def items_name(items: list, i: int) -> str:
    from read import spell

    return spell(items[i][0][2], items[i][0][1]) + "/" + KINDS[items[i][0][2]]


if __name__ == "__main__":
    main()
