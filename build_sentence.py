"""يبني data/sentence.npz من مصدرين كتبهما بشر. يُشغَّل عند تغيير المصدر، لا في التدريب.

- الترتيب: بنك الجمل العربي PUD، ألف جملة حلّلها لغويون (CC BY-SA 3.0). من كل فعل أو خبر نأخذ جملة قصيرة:
  هو وفاعله ومفعوله وجارّه وظرفه وأداته، بالترتيب الذي كتبه الكاتب، وبلا الصفات والتوابع.
- التصريف: جداول الأفعال في UniMorph (CC BY-SA 3.0).

    meaning (N, أعمدة sentence.COLUMNS) ← order (N, LONGEST) أرقام TOKENS ثم -1
    form (M, 4): رقم الجملة، وموضع الكلمة فيها، وصيغتها، ومع من تتفق (-1 إن لم يُعرف)
    phrase (K, أعمدة المعنى): اسم وصفته («مدينة كبيرة»)، وphrase_person ما وافقته الصفة
    past وpresent (V, SLOTS, 2)، وinflected (V, الصيغ، الأشخاص، SLOTS, 2) فيها -2 حيث لا جواب
    family (V): الأفعال ذات الأصل الواحد، حتى تُمتحن الشبكة بما لم ترَ أخاه

لا شيء هنا من بيانات فص اللغة ولا من أوزانه: رخصتهما GPL 3، ورخصة هذا الملف CC BY-SA 3.0.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterator

import numpy as np

from language import SLOTS, Sounds, encode, sounds
from sentence import (
    COLUMNS,
    COMPLEMENTS,
    EFFECTS,
    LINKS,
    LONG,
    MOODS,
    PARTICLES,
    PAST,
    PERSON_OF,
    PREPOSITIONS,
    SIDES,
    C,
    T,
)
from train import DATA

RAW = "https://raw.githubusercontent.com"
PUD = f"{RAW}/UniversalDependencies/UD_Arabic-PUD/c606299bc9eb8baa6c61c8dd3efc9a0fbf73aa87/ar_pud-ud-test.conllu"
PUD_SHA = "befc6dd18b5b8803644ae8208e2e5f52c0957a36437627c05110914ec42281a3"
UNIMORPH = f"{RAW}/unimorph/ara/e9b7521ab75e3a7da6f996a428031164993e6f19/ara_atb"
UNIMORPH_SHA = "7591a52634b0bbe6b6e28b4f4455d863a0c2580653526d23c04217e5f08b0961"
LONGEST = 10

#: كيف يكتب الناس كل رابط. الأطول أولًا، و«أن» و«إن» و«لكن» يحسمها ما بعدها
WRITTEN = {
    ("قبل", "أن"): "قبل أن",
    ("بعد", "أن"): "بعد أن",
    ("ل", "أن"): "لأنّ",
    ("ل", "كي"): "كي",
    ("إذا", "ما"): "إذا",
    **{(w,): "لأنّ" for w in ("لأن", "لان")},
    **{(w,): "كي" for w in ("كي", "لكي")},
    **{(w,): "عندما" for w in ("عندما", "حين", "حينما", "بينما")},
    **{(w,): "إذا" for w in ("إذا", "اذا", "لو")},
    **{(w,): w for w in ("ل", "و", "ف", "ثم")},
    **{(w,): "و" for w in ("أو", "بل")},
}

#: بعد هذه الأدوات يجب أن يتقدم الاسم على الفعل، فترتيبها ليس اختيار المتكلم
SHIFTING = {"إن", "أن", "ان", "لكن", "كأن", "لأن"}
CLITICS = {"ه", "ها", "هم", "هما", "هن", "ي", "نا", "ك", "كم", "ني"}
NEGATIONS = {"لم", "لا", "لن", "ليس", "غير", "ما"}
QUESTIONS = {"كيف", "متى", "أين", "لماذا", "هل"}
UD_MOOD = {"Ind": "مرفوع", "Sub": "منصوب", "Jus": "مجزوم"}


def download(url: str, sha: str) -> str:
    with urllib.request.urlopen(url, timeout=120) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"بصمة {url} لا تطابق المتوقعة")
    return blob.decode("utf-8")


# ————— الترتيب: من شجرة الجملة إلى جملة قصيرة —————


class Word:
    """سطر واحد من ملف conllu."""

    def __init__(self, line: str) -> None:
        cells = line.split("\t")
        self.at, self.text, self.lemma, self.kind = int(cells[0]), cells[1], cells[2], cells[3]
        self.head, self.role = int(cells[6]), cells[7]
        self.has = dict(p.split("=", 1) for p in cells[5].split("|") if "=" in p)

    def person(self) -> int:
        """رقمه في PERSONS، أو -1 للمثنى وما لا يُعرف جنسه."""
        if self.has.get("Number") == "Dual" or (self.kind != "PRON" and "Gender" not in self.has):
            person = int(self.has.get("Person", 3))
            if person != 1 or self.has.get("Number") == "Dual":
                return -1
        person = int(self.has.get("Person", 3))
        feminine = person != 1 and self.has.get("Gender") == "Fem"
        key = (person, int(feminine), int(self.has.get("Number") == "Plur"))
        return PERSON_OF.index(key) if key in PERSON_OF else -1


def sentences(conllu: str) -> Iterator[list[Word]]:
    for block in conllu.strip().split("\n\n"):
        yield [Word(line) for line in block.split("\n") if re.match(r"\d+\t", line)]


def noun(w: Word, before: Word | None) -> list[int]:
    if w.kind == "PRON":
        kind = 1
    elif w.kind == "PROPN":
        kind = 3
    elif w.text.startswith("ال") or (before and before.text == "ل" and w.text[0] == "ل" != w.lemma[0]):
        kind = 2
    else:  # «كتاب الولد» معرفة بلا «ال»
        kind = 3 if w.has.get("Definite") in ("Def", "Cons", "Com") else 4
    person = int(w.has.get("Person", 3)) if kind == 1 else 3
    return [kind, person, int(w.has.get("Gender") == "Fem"), int(w.has.get("Number") == "Plur")]


def linker(core: Word, words: list[Word], children: dict[int, list[Word]]) -> tuple[str, int, int] | None:
    """الرابط الذي قبل الجملة: اسمه في LINKS، وأول كلمة فيه، وآخر كلمة."""
    found = None
    for w in children[core.at]:
        if w.at > core.at or w.role.split(":")[0] not in ("mark", "cc", "case", "advmod", "compound", "dep"):
            continue
        texts = [k.text for k in words[w.at - 1 : w.at + 1]]
        size = next((n for n in (2, 1) if tuple(texts[:n]) in WRITTEN), 1)
        name, last = WRITTEN.get(tuple(texts[:size])), w.at + size - 1
        after = [k for k in words[last : last + 2] if k.text not in NEGATIONS]
        verb = bool(after) and after[0].kind == "VERB"
        if w.text in ("أن", "ان"):
            name = "أن" if verb else "أنّ"
        elif w.text == "إن":
            name = "إذا" if verb else "إنّ"
        elif w.text == "لكن":
            name = "و" if verb else "لكنّ"
        elif name == "ل" and not (w.role == "mark" and verb):
            continue
        if name and (found is None or last > found[2]):
            found = name, w.at, last
    return found


def clauses(
    words: list[Word],
) -> Iterator[tuple[np.ndarray, list[int], list[tuple[int, int, int]], list[Word]]]:
    """المعنى، والترتيب، وصيغ ما يُصرَّف فيه (الموضع، الصيغة، الشخص)، والكلمات نفسها."""
    children: dict[int, list[Word]] = defaultdict(list)
    for w in words:
        children[w.head].append(w)
    before = lambda w: words[w.at - 2] if w.at > 1 else None

    for core in words:
        parts, is_verb = children[core.at], core.kind == "VERB"
        subjects = [w for w in parts if w.role in ("nsubj", "nsubj:pass")]
        if is_verb:
            past = core.has.get("Aspect") == "Perf"
            if "Person" not in core.has or not (past or core.has.get("Mood") in UD_MOOD):
                continue
        elif not subjects or core.kind not in ("ADJ", "NOUN", "PROPN"):
            continue
        if len(subjects) > 1 or any(w.role in ("expl", "aux") for w in parts):
            continue
        link = linker(core, words, children)
        # «يجب أن أنام»: ما بعد «أن» فاعل، ولا فاعل غيره
        if any(w.role.startswith("csubj") and (subjects or not linker(w, words, children)) for w in parts):
            continue
        shifted = any(w.text in SHIFTING and w.role in ("mark", "compound:prt", "dep", "cc") for w in parts)
        if subjects and subjects[0].kind == "PRON" and subjects[0].text in CLITICS:
            held = before(subjects[0])
            if held is None or held.text not in SHIFTING | {"ليس", "ليست"}:
                continue  # ضمير لصق مصدرًا: «رفضهم»
        elif shifted and is_verb and subjects and link is None:
            continue
        elif not is_verb and subjects[0].has.get("Case") == "Gen":
            continue  # مضاف إليه لا مبتدأ
        if any(w.kind == "PRON" and (w.has.get("PronType") == "Rel" or w.text in RELATIVE) for w in parts):
            continue
        yield from _clause(core, parts, subjects, children, words, link)


SOUND = ("ون", "ين", "و")  # جمع المذكر السالم
RELATIVE = {"التي", "الذي", "الذين", "ما", "من"}


def _clause(core, parts, subjects, children, words, link):
    before = lambda w: words[w.at - 2] if w.at > 1 else None
    is_verb, names = core.kind == "VERB", ("NOUN", "PROPN", "PRON")
    cases = lambda w: [k for k in children[w.at] if k.role == "case"]
    m = np.zeros(len(COLUMNS), np.int8)
    said: list[tuple[int, str, Word]] = []

    def put(name: str, w: Word) -> None:
        m[C[f"{name}_kind"] : C[f"{name}_kind"] + 4] = noun(w, before(w))
        said.append((w.at, name, w))

    def put_place(w: Word) -> None:
        prep = cases(w)[0]
        m[C["prep"]] = 1 + (PREPOSITIONS.index(prep.text) if prep.text in PREPOSITIONS else len(PREPOSITIONS))
        said.append((prep.at, "prep", prep))
        put("place", w)

    if len(cases(core)) > 1:
        return
    led = cases(core)[0] if cases(core) else None  # «هم من السلطات»: الجار والمجرور خبر، ومكانه مكان جارّه
    m[C["what"]] = 1 if is_verb else 2 if core.kind == "ADJ" and not led else 3
    m[C["what_known"]] = not is_verb and not led and noun(core, before(core))[0] != 4
    said.append((led.at, "what", led) if led else (core.at, "what", core))
    if subjects:
        if subjects[0].kind not in names or cases(subjects[0]):
            return
        put("who", subjects[0])
    else:
        person = core.person()
        if person < 0:
            return
        m[: len(PERSON_OF[0]) + 1] = [1, *PERSON_OF[person]]
    objects = [w for w in parts if w.role == "obj"]
    if len(objects) > 1 or any(w.kind not in names or cases(w) for w in objects):
        return
    for w in objects:
        if not is_verb:
            return
        put("whom", w)

    tense = "past" if is_verb and core.has.get("Aspect") == "Perf" else "present"
    for w in parts:
        if w.role == "cop":
            if w.text.startswith(("ليس", "لست")):
                m[C["negative"]] = 1
                said.append((w.at, "ليس", w))
            elif w.has.get("Aspect") == "Perf":
                tense = "past"
                said.append((w.at, "كان", w))
            elif any(k.text in ("لم", "لن", "س", "سوف") for k in parts):  # «لم يكن مهمًا»
                said.append((w.at, "كان", w))
            else:
                return
        elif w.has.get("Polarity") == "Neg" or (w.role == "advmod" and w.text in NEGATIONS):
            if w.text not in PARTICLES:
                return
            m[C["negative"]] = 1
            tense = {"لم": "past", "لن": "future"}.get(w.text, tense)
            said.append((w.at, w.text, w))
        elif w.text in ("س", "سوف"):
            tense = "future"
            said.append((w.at, w.text, w))
    m[C["tense"]] = ("past", "present", "future").index(tense)

    if link:
        m[C["inside"]] = 1 + EFFECTS.index(LINKS[link[0]][0])
    for w in parts:
        if w.role.split(":")[0] in ("ccomp", "xcomp", "csubj", "advcl") and (
            held := linker(w, words, children)
        ):
            name = next(
                (n for n, names in (("clause", COMPLEMENTS), ("side", SIDES)) if held[0] in names), None
            )
            if name is None:
                continue
            if m[C[name]]:  # سببان أو تكملتان: ليست جملة قصيرة
                return
            m[C[name]] = 1 + (COMPLEMENTS if name == "clause" else SIDES).index(held[0])
            said.append((held[1], name, w))

    times = [
        w
        for w in parts
        if w.role in ("obl:tmod", "advmod")
        and w.text not in NEGATIONS | QUESTIONS
        and w.has.get("Polarity") != "Neg"
        if w.kind != "ADP" and not cases(w)
    ]
    if len(times) == 1:
        m[C["when"]] = 1
        said.append((times[0].at, "when", times[0]))

    places = [w for w in parts if w.role in ("obl", "obl:arg") and w.kind in ("NOUN", "PROPN")]
    places = [w for w in places if len(cases(w)) == 1]
    start_m, start_said = m, said
    for w in places or [None]:  # جاران = جملتان
        m, said = start_m.copy(), list(start_said)
        if w is not None:
            put_place(w)
        said.sort(key=lambda s: s[0])
        if link and said[0][0] <= link[2]:  # شيء من الجملة تقدّم على رابطها
            continue
        path = [T[name] for _, name, _ in said]
        apart = T["prep"] in path and path[path.index(T["prep"]) + 1 :][:1] != [T["place"]]
        if not 2 <= len(path) <= LONGEST or apart or len(set(path)) < len(path):
            continue
        yield m, path, _forms(said, subjects, link), [s[2] for s in said]


def _forms(said, subjects, link) -> list[tuple[int, int, int]]:
    """جمع التكسير المذكر لا يقول هل هو لعاقل، فلا يُعرف منه مع من يتفق الفعل: لا يدخل هنا."""
    who = subjects[0] if subjects else None
    broken = who is not None and who.kind != "PRON" and who.has.get("Number") == "Plur"
    broken = broken and who.has.get("Gender") != "Fem" and not who.text.endswith(SOUND)
    unknown = broken or (who is not None and who.person() < 0)
    out = []
    for at, (_, name, w) in enumerate(said):
        if name in ("كان", "ليس") or (name == "what" and w.kind in ("VERB", "ADJ")):
            mood = -1
            if w.has.get("Aspect") == "Perf" and name != "ليس":
                mood = PAST
            elif w.has.get("Mood") in UD_MOOD:
                mood = MOODS.index(UD_MOOD[w.has["Mood"]])
                # منصوب بلا «لن» ولا رابط ينصبه: لا شيء في المعنى يفسّره
                explained = (link and LINKS[link[0]][0] == "فعلي") or any(name == "لن" for _, name, _ in said)
                if mood == MOODS.index("منصوب") and not explained:
                    mood = -1
            out.append((at, mood, -1 if unknown else w.person()))
    return out


def phrases(words: list[Word]) -> Iterator[tuple[np.ndarray, int]]:
    """الاسم وصفته: منه تتعلم الصفة موافقة صاحبها، فالجمل التي خبرها صفة قليلة."""
    for w in words:
        head = words[w.head - 1] if w.head else None
        if w.role != "amod" or w.kind != "ADJ" or head is None or head.kind != "NOUN":
            continue
        broken = head.has.get("Number") == "Plur" and head.has.get("Gender") != "Fem"
        if min(w.person(), head.person()) < 0 or (broken and not head.text.endswith(SOUND)):
            continue
        m = np.zeros(len(COLUMNS), np.int8)
        m[: C["who_plural"] + 1] = noun(head, None)
        m[C["what"]], m[C["tense"]] = 2, 1
        yield m, w.person()


# ————— التصريف —————


def tables(text: str) -> dict[str, dict[tuple[int, int], set[str]]]:
    """الفعل ← {(الصيغة، الشخص): أشكاله}."""
    out: dict[str, dict[tuple[int, int], set[str]]] = defaultdict(lambda: defaultdict(set))
    for line in text.splitlines():
        cells = line.split("\t")
        if len(cells) != 3 or not cells[2].startswith("V;"):
            continue
        tags = set(cells[2].split(";"))
        if "ACT" not in tags or "IMP" in tags or "DU" in tags:
            continue
        person = int(next(t for t in "123" if t in tags))
        key = (person, int("FEM" in tags), int("PL" in tags))
        if key not in PERSON_OF:  # أنتنّ
            continue
        if "PFV" in tags:
            moods = ["ماضٍ"]
        elif "IND" in tags:
            moods = ["مرفوع"]
        else:  # بلا علامة: المنصوب والمجزوم سواء («لم يأكلوا»، «لن يأكلوا»)
            moods = [m for t, m in (("SBJV", "منصوب"), ("JUS", "مجزوم")) if t in tags] or ["منصوب", "مجزوم"]
        for m in moods:
            out[cells[0]][MOODS.index(m), PERSON_OF.index(key)].add(cells[1])
        if key == (3, 1, 1) and "IPFV" in tags and not tags & {"SBJV", "JUS"}:  # يَأْكُلْنَ في كل الصيغ
            out[cells[0]][MOODS.index("مرفوع"), PERSON_OF.index(key)].add(cells[1])
    return out


def spoken(word: str) -> Sounds:
    """أصوات الفعل كاملة. `sounds` تُسقط حركة الإعراب، وفي الفعل هي ما يفرّق «أَنَامُ» عن «أَنَامَ»."""
    out = sounds(re.sub("و(\u0652?)ا$", r"و\1", word))
    end = {"\u064f": "u", "\u0650": "i"}.get(word[-1])
    return (*out[:-1], (out[-1][0], end)) if end else out


def apart(said: Sounds, present: Sounds) -> Sounds:
    """عكس `two_hamzas`: «آكُلُ» من «يَأْكُلُ» ← «أَأْكُلُ»، فتستوي مع أخواتها."""
    short = {v: k for k, v in LONG.items()}.get(said[0][1])
    if said[0][0] == "ء" and short and present[1:2] == (("ء", "0"),):
        return ("ء", short), ("ء", "0"), *said[1:]
    return said


def principal(forms: dict[tuple[int, int], set[str]]) -> tuple[str, str] | None:
    """(الماضي، المضارع) مع «هو»، حين يكون لكل منهما شكل واحد."""
    he = PERSON_OF.index((3, 0, 0))
    past, present = (forms.get((MOODS.index(m), he), set()) for m in ("ماضٍ", "مرفوع"))
    return (*past, *present) if len(past) == len(present) == 1 else None


def family(past: Sounds) -> str:
    """حروف الفعل القوية بعد حذف زوائد وزنه: «اِسْتَسْلَمَ» و«سَلَّمَ» كلاهما «سلم».

    تقسّم الأفعال إلى طيّات ولا تُدرَّب عليها. جمع أصلين متشابهين («قَوَمَ» و«قَمَّ») لا يضر، والتفريق يسرّب الجواب.
    """
    letters, vowels = "".join(c for c, _ in past), "".join(v for _, v in past)
    if past[0] == ("ت", "a") and (vowels[1] == "A" or (vowels[1] == "a" and len(letters) > 3)):
        letters = letters[1:]  # «تَسَلَّمَ» و«تَناقَلَ»
    # «اِنْتَقَلَ» و«اِسْتَمَعَ» و«اِسْتَاءَ»: النون والسين من الأصل، والزائد التاء وحدها
    own = letters.startswith("انت") or (
        letters.startswith("است")
        and (len(letters) == 4 or vowels[2] == "A" or (vowels[3] == "a" and len(letters) == 5))
    )
    if letters.startswith("است") and not own:
        letters = letters[3:]
    elif letters.startswith("ان") and not own:
        letters = letters[2:]
    elif letters.startswith("اتت"):  # «اِتَّصَلَ» من «وَصَلَ»
        letters = letters[3:]
    elif letters[0] == "ا":
        letters = letters[1] + letters[3 if letters[2] in "تطد" else 2 :]
    elif past[0] == ("ء", "a") and (vowels[1] in "0AIU" or letters[1:2] == letters[2:3]):
        letters = letters[1:]
    return re.sub(r"(.)\1+", r"\1", letters).translate(str.maketrans("", "", "ءوي"))


def main() -> None:
    meaning, order, form, group, pairs = [], [], [], [], []
    for number, words in enumerate(sentences(download(PUD, PUD_SHA))):
        for m, path, forms, _ in clauses(words):
            form += [(len(meaning), *f) for f in forms]
            meaning.append(m)
            order.append(path + [-1] * (LONGEST - len(path)))
            group.append(number)
        pairs += [(m, person, number) for m, person in phrases(words)]

    dropped, verbs = Counter(), []
    for forms in tables(download(UNIMORPH, UNIMORPH_SHA)).values():
        pair = principal(forms)
        try:
            past, present = map(sounds, pair or ("", ""))
        except ValueError:
            dropped["ماضيه أو مضارعه أطول من 6 أصوات، أو له أكثر من شكل"] += 1
            continue
        table = np.full((len(MOODS), len(PERSON_OF), SLOTS, 2), -2, np.int8)
        for (mood, person), texts in forms.items():
            try:
                said = spoken(min(texts, key=lambda t: (len(t), t)))
                table[mood, person] = encode(said if mood == PAST else apart(said, present))
            except ValueError:
                dropped["صيغة أطول من 6 أصوات"] += 1
        verbs.append((family(past), encode(past), encode(present), table))
    families = {f: i for i, f in enumerate(sorted({v[0] for v in verbs}))}
    np.savez_compressed(
        DATA / "sentence.npz",
        meaning=np.array(meaning, np.int8),
        order=np.array(order, np.int8),
        form=np.array(form, np.int16),
        group=np.array(group, np.int16),
        phrase=np.stack([m for m, _, _ in pairs]),
        phrase_person=np.array([p for _, p, _ in pairs], np.int8),
        phrase_group=np.array([g for _, _, g in pairs], np.int16),
        past=np.stack([v[1] for v in verbs]),
        present=np.stack([v[2] for v in verbs]),
        inflected=np.stack([v[3] for v in verbs]),
        family=np.array([families[v[0]] for v in verbs], np.int16),
        source=np.array("بشر: بنك الجمل UD Arabic-PUD، وجداول الأفعال UniMorph (CC BY-SA 3.0)"),
    )
    print(
        f"{len(meaning)} جملة قصيرة من {len(set(group))} جملة، و{len(pairs)} اسمًا مع صفته، و{len(verbs)} فعلًا. المتروك: {dict(dropped)}"
    )


if __name__ == "__main__":
    main()
