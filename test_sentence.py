from unicodedata import normalize

import numpy as np
import pytest

import train_sentence as t
from build_sentence import clauses, family, sentences, spoken
from language import Language, decode, sounds, write
from nafs import WEIGHTS
from sentence import (
    CHOICES,
    COLUMNS,
    INFLECT,
    MOODS,
    PERSONS,
    TOKENS,
    Link,
    Meaning,
    Pronoun,
    Quality,
    Speaker,
    T,
    Thing,
    Verb,
    join,
    noun,
    numbers,
    sayable,
)
from train_language import Area, take
from train_language import loss_and_grads as inflect_loss

ME, HE = Pronoun("أنا"), Pronoun("هو")
WANT, GO, MUST = Verb("أَرَادَ", "يُرِيدُ"), Verb("ذَهَبَ", "يَذْهَبُ"), Verb("وَجَبَ", "يَجِبُ")
EAT, DRINK, SLEEP = Verb("أَكَلَ", "يَأْكُلُ"), Verb("شَرِبَ", "يَشْرَبُ"), Verb("نَامَ", "يَنَامُ")
FRUIT, WATER, HOME = Thing("ثَمَرَة", feminine=True), Thing("مَاء", known=True), Thing("بَيْت", known=True)


def same(a: str, b: str) -> bool:
    """الشدّة قبل الحركة أو بعدها كتابة واحدة."""
    return normalize("NFC", a) == normalize("NFC", b)


@pytest.fixture(scope="module")
def data():
    return t.load()


@pytest.fixture(scope="module")
def speaker():
    return Speaker.load()


# ————— آلية التعلّم —————


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(7, 6)), rng.integers(0, 4, 7)
    shapes = {"skip": (6, 4), "w1": (6, 5), "b1": 5, "w2": (5, 4), "b2": 4}
    p = {k: rng.normal(0, 0.3, s) for k, s in shapes.items()}
    grads, eps = t.loss_and_grads(p, x, y, 0.01)[1], 1e-5
    for name, v in p.items():
        for idx in np.ndindex(v.shape):
            old = v[idx]
            v[idx] = old + eps
            up = t.loss_and_grads(p, x, y, 0.01)[0]
            v[idx] = old - eps
            down = t.loss_and_grads(p, x, y, 0.01)[0]
            v[idx] = old
            assert (up - down) / (2 * eps) == pytest.approx(grads[name][idx], rel=1e-5, abs=1e-8), (
                f"{name}{idx}"
            )


def test_inflection_gradients_match_finite_differences(data):
    rng = np.random.default_rng(0)
    rows = t.verb_rows(data)
    d = take(rows, rng.choice(len(rows["word"]), 6, replace=False))
    p = {k: rng.normal(0, 0.3, v.shape) for k, v in Area(INFLECT, 5, rng).p.items()}
    grads, eps = inflect_loss(INFLECT, p, d, 0.01)[1], 1e-5
    for name, v in p.items():
        for i in np.argsort(-np.abs(grads[name]).ravel())[:10]:
            idx = np.unravel_index(i, v.shape)
            old = v[idx]
            v[idx] = old + eps
            up = inflect_loss(INFLECT, p, d, 0.01)[0]
            v[idx] = old - eps
            down = inflect_loss(INFLECT, p, d, 0.01)[0]
            v[idx] = old
            assert (up - down) / (2 * eps) == pytest.approx(grads[name][idx], rel=1e-5), f"{name}{idx}"


def test_newborn_cells_change_nothing_and_cut_connections_stay_cut(data):
    x, y, _ = t.moments(data)["order"]
    net = t.Chooser(x.shape[1], len(TOKENS), np.random.default_rng(0))
    net.learn(x, y, 50, t.FAST, t.FAST)
    before = net.error(x, y)
    net.grow(8)
    assert len(net.p["b1"]) == t.BORN + 8 and net.error(x, y) == pytest.approx(before, rel=1e-5)
    net.prune()
    left = net.connections
    net.learn(x, y, 50, t.FAST, t.FAST)
    assert t.connections(net.p) <= net.connections == left


# ————— من شجرة الجملة إلى معناها —————

TREE = """1\tلم\tلَم\tPART\t_\tPolarity=Neg\t2\tadvmod\t_\t_
2\tيشرب\tشَرِب\tVERB\t_\tAspect=Imp|Gender=Masc|Mood=Jus|Number=Sing|Person=3|Voice=Act\t0\troot\t_\t_
3\tالولد\tوَلَد\tNOUN\t_\tCase=Nom|Definite=Def|Gender=Masc|Number=Sing\t2\tnsubj\t_\t_
4\tالصغير\tصَغِير\tADJ\t_\tGender=Masc|Number=Sing\t3\tamod\t_\t_
5\tماء\tمَاء\tNOUN\t_\tCase=Acc|Definite=Ind|Gender=Masc|Number=Sing\t2\tobj\t_\t_
6\tفي\tفِي\tADP\t_\t_\t7\tcase\t_\t_
7\tالبيت\tبَيت\tNOUN\t_\tCase=Gen|Definite=Def|Gender=Masc|Number=Sing\t2\tobl\t_\t_"""


def test_a_tree_becomes_a_short_sentence_and_its_meaning():
    (words,) = sentences(TREE)
    ((m, path, forms, _),) = clauses(words)
    assert [TOKENS[i] for i in path] == ["لم", "what", "who", "whom", "prep", "place"]
    assert forms == [(1, MOODS.index("مجزوم"), PERSONS.index("هو"))]
    boy, water, home = Thing("وَلَد", known=True), Thing("مَاء"), Thing("بَيْت", known=True)
    same = Meaning(boy, DRINK, whom=water, place=("في", home), tense="ماضٍ", negative=True)
    assert dict(zip(COLUMNS, m, strict=True)) == dict(zip(COLUMNS, numbers(same), strict=True))


JOINED = """1\tيريد\tأَرَاد\tVERB\t_\tAspect=Imp|Gender=Masc|Mood=Ind|Number=Sing|Person=3|Voice=Act\t0\troot\t_\t_
2\tالولد\tوَلَد\tNOUN\t_\tCase=Nom|Definite=Def|Gender=Masc|Number=Sing\t1\tnsubj\t_\t_
3\tأن\tأَن\tSCONJ\t_\t_\t4\tmark\t_\t_
4\tينام\tنَام\tVERB\t_\tAspect=Imp|Gender=Masc|Mood=Sub|Number=Sing|Person=3|Voice=Act\t1\tccomp\t_\t_
5\tل\tل\tADP\t_\t_\t8\tmark\t_\t_
6\tأن\tأَنّ\tSCONJ\t_\t_\t8\tmark\t_\t_
7\tه\tهُوَ\tPRON\t_\tGender=Masc|Number=Sing|Person=3\t8\tnsubj\t_\t_
8\tمتعب\tمُتعَب\tADJ\t_\tCase=Nom|Gender=Masc|Number=Sing\t1\tadvcl\t_\t_
9\tالآن\tالآن\tADV\t_\t_\t4\tadvmod\t_\t_"""


def test_a_joined_tree_becomes_a_meaning_inside_a_meaning():
    (words,) = sentences(JOINED)
    found = {tuple(TOKENS[i] for i in path): (m, forms) for m, path, forms, _ in clauses(words)}
    assert set(found) == {("what", "who", "clause", "side"), ("what", "when"), ("who", "what")}
    sleep, tired = Meaning(HE, SLEEP, when="الآنَ"), Meaning(HE, Quality("مُتْعَب"))
    whole = Meaning(Thing("وَلَد", known=True), WANT, clause=Link("أن", sleep), side=Link("لأنّ", tired))
    assert (found["what", "who", "clause", "side"][0] == numbers(whole)).all()
    assert (found["what", "when"][0] == numbers(sleep, "أن")).all()
    assert (found["who", "what"][0] == numbers(tired, "لأنّ")).all()
    assert found["what", "when"][1] == [(0, MOODS.index("منصوب"), PERSONS.index("هو"))]


def test_verb_endings_are_kept_because_they_tell_the_moods_apart():
    assert (
        spoken("أَنامُ")[-1] == ("م", "u")
        and spoken("أَنامَ")[-1] == ("م", "a")
        and spoken("أَنَمْ")[-1] == ("م", "0")
    )
    assert write(spoken("رَأَوْا")) == "رَأَو" and write(spoken("كَتَبُوا")) == "كَتَبُو"


@pytest.mark.parametrize(
    ("verbs", "strong"),
    [
        ("سَلِمَ سَلَّمَ أَسْلَمَ تَسَلَّمَ اِسْتَلَمَ اِسْتَسْلَمَ", "سلم"),
        ("نَقَلَ تَناقَلَ اِنْتَقَلَ", "نقل"),
        ("غَلَقَ اِنْغَلَقَ", "غلق"),
        ("وَصَلَ اِتَّصَلَ", "صل"),
        ("تَرَكَ", "ترك"),
    ],
)
def test_verbs_of_one_origin_are_one_family(verbs, strong):
    assert {family(sounds(v)) for v in verbs.split()} == {strong}


def test_no_source_sentence_and_no_family_is_in_two_folds(data):
    for group in (data["group"], data["family"]):
        fold = t.fold_of(group)
        assert all(len(set(fold[group == g])) == 1 for g in np.unique(group))


# ————— القول —————


def test_only_what_is_meant_can_be_said_and_only_once():
    m, said = numbers(Meaning(ME, SLEEP))[None], np.zeros((1, len(TOKENS)), bool)
    can = sayable(m, said, np.array([-1]))[0]
    assert can[T["what"]] and not can[[T["whom"], T["prep"], T["place"], T["when"], T["END"]]].any()
    said[0, T["what"]] = True
    can = sayable(m, said, np.array([T["what"]]))[0]
    assert not can[T["what"]] and can[T["END"]]


@pytest.mark.parametrize(
    ("meaning", "text"),
    [
        (Meaning(ME, EAT, whom=FRUIT), "آكُلُ ثَمَرَة"),
        (Meaning(ME, DRINK, whom=WATER, when="الآنَ"), "أَشْرَبُ المَاء الآنَ"),
        (Meaning(ME, EAT, whom=FRUIT, tense="ماضٍ"), "أَكَلْتُ ثَمَرَة"),
        (Meaning(ME, SLEEP, tense="ماضٍ", negative=True), "لَمْ أَنَم"),
        (Meaning(ME, SLEEP, tense="مستقبل"), "سَأَنَامُ"),
        (Meaning(ME, SLEEP, negative=True), "لَا أَنَامُ"),
        (Meaning(WATER, place=("في", HOME)), "المَاء فِي البَيْت"),
        (Meaning(ME, Quality("جَائِع"), when="الآنَ"), "أَنَا جَائِع الآنَ"),
        (Meaning(Thing("ثَمَرَة", feminine=True, known=True), Quality("مُرّ")), "الثَّمَرَة مُرَّة"),
    ],
)
def test_says_short_sentences_it_was_never_shown(speaker, meaning, text):
    assert same(speaker.say(meaning).text, text)


@pytest.mark.parametrize(
    ("meaning", "text"),
    [
        (
            Meaning(
                ME, WANT, clause=Link("أن", Meaning(ME, EAT)), side=Link("لأنّ", Meaning(ME, Quality("جَائِع")))
            ),
            "أُرِيدُ أَنْ آكُلَ لِأَنِّي جَائِع",
        ),
        (Meaning(HE, MUST, clause=Link("أن", Meaning(ME, SLEEP))), "يَجِبُ أَنْ أَنَامَ"),
        (Meaning(ME, WANT, clause=Link("أن", Meaning(ME, SLEEP, negative=True))), "أُرِيدُ أَلَّا أَنَامَ"),
        (
            Meaning(ME, GO, place=("إلى", HOME), side=Link("كي", Meaning(ME, SLEEP))),
            "أَذْهَبُ إِلَى البَيْت كَيْ أَنَامَ",
        ),
    ],
)
def test_says_sentences_inside_sentences(speaker, meaning, text):
    assert same(speaker.say(meaning).text, text)


def test_what_was_just_said_becomes_a_pronoun(speaker):
    boy, dog = Thing("وَلَد", known=True), Thing("كَلْب", known=True)
    ate = Meaning(boy, EAT, whom=FRUIT, tense="ماضٍ")
    told = speaker.tell(ate, Link("ثم", Meaning(boy, SLEEP, tense="ماضٍ"))).text
    assert same(told, "أَكَلَ الوَلَد ثَمَرَة ثُمَّ نَامَ")
    told = speaker.tell(ate, Meaning(FRUIT, Quality("مُرّ"))).text
    assert same(told, "أَكَلَ الوَلَد ثَمَرَة. هِيَ مُرَّة")
    # «هو» هنا يلتبس بين الولد والكلب، فيُعاد الاسم
    saw = Meaning(boy, Verb("رَأَى", "يَرَى"), whom=dog, tense="ماضٍ")
    assert "الكَلْب" in speaker.tell(saw, Meaning(dog, SLEEP, tense="ماضٍ")).text.split(".")[1]


def test_the_state_changes_the_sentence_and_no_part_of_it_is_stored(speaker):
    """المعنى نفسه مع كل شخص يعطي تصريفًا مختلفًا: لا جملة محفوظة. و«هنّ» خارجها، فأمثلتها عند البشر نادرة."""
    said = {speaker.say(Meaning(Pronoun(p), DRINK, whom=WATER, tense="ماضٍ")).text for p in PERSONS[:-1]}
    assert len(said) == len(PERSONS) - 1


def test_broca_supplies_the_word_and_the_sentence_places_it(speaker):
    word = Language.load().derive("نَامَ", "فاعل").word
    assert speaker.say(Meaning(HE, Quality(word))).text == "هُوَ نَائِم"


@pytest.mark.parametrize(
    ("verb", "form", "person", "text"),
    [
        (EAT, "منصوب", "أنا", "آكُلَ"),
        (Verb("آمَنَ", "يُؤْمِنُ"), "مرفوع", "أنا", "أُومِنُ"),
        (Verb("دَعَا", "يَدْعُو"), "ماضٍ", "أنا", "دَعَوْتُ"),
        (Verb("دَعَا", "يَدْعُو"), "ماضٍ", "هو", "دَعَا"),
        (Verb("مَشَى", "يَمْشِي"), "ماضٍ", "هو", "مَشَى"),
        (Verb("رَأَى", "يَرَى"), "مرفوع", "هي", "تَرَى"),
    ],
)
def test_common_verbs_and_their_final_alif(speaker, verb, form, person, text):
    assert same(speaker.inflect(verb, MOODS.index(form), PERSONS.index(person))[0], text)


def test_spelling_joins_what_arabic_joins():
    assert join(["أَذْهَبُ", "لِ", noun(HOME)]) == "أَذْهَبُ لِلبَيْت"
    assert join(["سَ", "أَنَامُ"]) == "سَأَنَامُ"
    assert same(noun(Thing("شَمْس", known=True)), "الشَّمْس")


@pytest.mark.parametrize(
    "wrong",
    [
        lambda: Pronoun("نحنا"),
        lambda: Meaning(ME),
        lambda: Meaning(ME, Quality("جَائِع"), whom=FRUIT),
        lambda: Meaning(ME, SLEEP, tense="أمس"),
        lambda: Meaning(ME, SLEEP, place=("فوق", HOME)),
        lambda: Link("لعلّ", Meaning(ME, SLEEP)),
        lambda: Meaning(ME, WANT, clause=Link("لأنّ", Meaning(ME, SLEEP))),
        lambda: Speaker.load().say(Meaning(ME, Verb("نام", "ينام"))),  # بلا تشكيل
    ],
)
def test_refuses_what_it_cannot_say(wrong):
    with pytest.raises(ValueError):
        wrong()


# ————— النتائج —————


def test_every_skill_passes_90_percent_on_sentences_and_roots_it_never_saw():
    with np.load(WEIGHTS / "sentence.npz", allow_pickle=False) as f:
        assert (
            min(f[f"score_{k}"] for k in ("words", "human", "mood", "agree", "inflect", "long_words")) >= 0.9
        )
        assert f["score_exact"] > f["score_table"]  # التعلّم أفضل من حفظ أشيع ترتيب


def test_interval_draws_whole_sources_and_not_their_rows():
    gain = np.random.default_rng(0).normal(0.5, 1, 200)
    low, high = t.interval(gain, np.arange(200))
    assert low < gain.mean() < high and high - low == pytest.approx(
        2 * 1.96 * gain.std() / 200**0.5, rel=0.05
    )
    # نسخ كل صف أربع مرات لا يضيف معرفة، فلا يضيق المجال
    assert t.interval(np.repeat(gain, 4), np.repeat(np.arange(200), 4)) == pytest.approx((low, high))


def test_the_saved_weights_hold_no_words(data):
    with np.load(WEIGHTS / "sentence.npz", allow_pickle=False) as f:
        assert {k for k in f.files if f[k].dtype.kind == "U"} == {"source"}
    assert set(CHOICES) | {"inflect"} == set(t.AREAS)
    verbs = {write(decode(w[:, 0], w[:, 1])) for w in data["past"]}
    assert "زَرْبَكَ" not in verbs


def test_inflects_an_invented_verb(speaker):
    made_up = Verb("زَرْبَكَ", "يُزَرْبِكُ")
    assert speaker.say(Meaning(ME, made_up)).text == "أُزَرْبِكُ"
    assert speaker.say(Meaning(ME, made_up, tense="ماضٍ")).text == "زَرْبَكْتُ"
