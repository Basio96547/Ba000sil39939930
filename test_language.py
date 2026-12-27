import numpy as np
import pytest

import train_language as t
from language import (
    AREAS,
    CONCEPTS,
    END,
    SLOTS,
    Language,
    decode,
    encode,
    features,
    forward,
    is_bare,
    recall,
    sounds,
    write,
)
from nafs import WEIGHTS


@pytest.fixture(scope="module")
def data():
    return t.load()


@pytest.fixture(scope="module")
def lobe():
    return Language.load()


def words(rows: np.ndarray) -> list:
    return [decode(w[:, 0], w[:, 1]) for w in rows]


# ————— الأصوات والإملاء —————


def test_sounds_hear_doubling_long_vowels_and_drop_case_endings():
    assert sounds("كَاتِبٌ") == (("ك", "A"), ("ت", "i"), ("ب", "0")) == sounds("كَاتِب")
    assert sounds("شَدَّ") == (("ش", "a"), ("د", "0"), ("د", "a"))
    assert sounds("آمَنَ") == (("ء", "A"), ("م", "a"), ("ن", "a"))
    assert sounds("قَوْل") == (("ق", "a"), ("و", "0"), ("ل", "0"))


def test_writing_what_was_heard_sounds_the_same(data):
    for word in {*words(data["wernicke"]["word"]), *words(data["broca"]["word"])}:
        assert sounds(write(word)) == word, write(word)


@pytest.mark.parametrize(
    "word", ["مُؤْمِن", "سَائِل", "مَسْؤُول", "قِرَاءَة", "هَيْئَة", "قَارِئ", "إِعْطَاء", "رَأَى", "قُرْآن", "مُصْطَفَى"]
)
def test_hamza_and_final_alif_are_spelled_the_usual_way(word):
    assert write(sounds(word)) == word


@pytest.mark.parametrize("word", ["", "كتب", "كاتب", "hello", "اِسْتِفْهَامِيَّة"])
def test_words_without_full_sounds_are_refused(word):
    with pytest.raises(ValueError):
        sounds(word)


# ————— آلية التعلّم —————


def small(d: dict, n: int) -> dict:
    return t.take(d, np.random.default_rng(0).choice(len(d["word"]), n, replace=False))


@pytest.mark.parametrize("area", AREAS)
def test_gradients_match_finite_differences(area, data):
    rng, shape, d = np.random.default_rng(0), AREAS[area], small(data[area], 6)
    p = {k: rng.normal(0, 0.3, v.shape) for k, v in t.Area(shape, 5, rng).p.items()}
    grads, eps = t.loss_and_grads(shape, p, d, 0.01)[1], 1e-5
    for name, v in p.items():
        for i in np.argsort(-np.abs(grads[name]).ravel())[:10]:  # الأكبر: كثير من المدخلات صفر في 6 كلمات
            idx = np.unravel_index(i, v.shape)
            old = v[idx]
            v[idx] = old + eps
            up = t.loss_and_grads(shape, p, d, 0.01)[0]
            v[idx] = old - eps
            down = t.loss_and_grads(shape, p, d, 0.01)[0]
            v[idx] = old
            num, ana = (up - down) / (2 * eps), grads[name][idx]
            assert abs(num - ana) <= 1e-6 * max(1e-3, abs(num) + abs(ana)), f"{name}{idx}"


@pytest.mark.parametrize("area", AREAS)
def test_an_area_can_memorise_a_few_words(area, data):
    first, _ = t.questions(data[area])  # سؤال واحد لكل كلمة، فلا جوابان متعارضان
    d = small(t.take(data[area], first), 32)
    a = t.Area(AREAS[area], 32, np.random.default_rng(0))
    a.learn(d, 800, t.FAST, 0.0)
    letters, choices, _ = recall(AREAS[area], a.p, d["word"], d["asked"])
    assert (letters == d["letters"]).all()
    assert (choices == d["choices"])[d["choices"] >= 0].all()


def test_newborn_cells_change_nothing_until_they_learn(data):
    d = small(data["broca"], 20)
    a = t.Area(AREAS["broca"], 8, np.random.default_rng(0))
    a.learn(d, 5, t.FAST, t.FAST)
    before = a.loss(d)
    a.grow(8)
    assert a.neurons == 16 and a.loss(d) == pytest.approx(before, rel=1e-5)


def test_cut_connections_stay_cut(data):
    d = small(data["wernicke"], 64)
    a = t.Area(AREAS["wernicke"], 8, np.random.default_rng(0))
    a.learn(d, 5, t.FAST, t.FAST)
    full = a.connections
    a.prune()
    left = a.connections
    a.learn(d, 5, t.FAST, t.FAST)
    assert left == pytest.approx(full * (1 - t.PRUNE), rel=0.01)
    assert sum(np.count_nonzero(a.p[k]) for k in ("w1", "w2")) <= a.connections == left


def test_swapping_letters_swaps_the_answer_with_them(data):
    d = data["wernicke"]
    new = t.swap_letters(d, np.random.default_rng(0))
    changed = (new["word"] != d["word"]).any((1, 2))
    assert 0.3 < changed.mean() < 0.6
    # أيّ حرف في الجواب نُسخ من موضع في الكلمة يبقى منسوخًا من الموضع نفسه
    came_from = lambda r: r["letters"][:, :, None] == r["word"][:, None, :, 0]
    assert (came_from(new) == came_from(d)).all()


# ————— البيانات والنتائج —————


def test_no_root_and_no_word_is_in_two_folds(data):
    fold, seen = t.folds(data), {}
    roots = data["wernicke"]["letters"]
    for key, f in zip(map(bytes, roots), fold["wernicke"], strict=True):
        assert seen.setdefault(key, f) == f
    for a, d in data.items():
        for key, f in zip(map(bytes, d["word"]), fold[a], strict=True):
            assert seen.setdefault(key, f) == f


def test_production_is_never_asked_for_an_unpredictable_noun(data):
    d = data["broca"]
    nouns = d["word"][d["asked"] == CONCEPTS.index("مصدر")]
    assert not any(map(is_bare, words(nouns)))


def test_every_skill_passes_90_percent_on_roots_it_never_saw():
    with np.load(WEIGHTS / "language.npz", allow_pickle=False) as f:
        assert min(f["score_understand"], f["score_say"], f["score_like"]) >= 0.9


# ————— الفص كاملًا —————


@pytest.mark.parametrize(
    "word, root, concept",
    [
        ("كَاتِب", "كتب", "فاعل"),
        ("مَكْتُوبٌ", "كتب", "مفعول"),
        ("تَفْكِير", "فكر", "مصدر"),
        ("اِسْتَخْرَجَ", "خرج", "فعل"),
        ("مُزَرْبِك", "زربك", "فاعل"),  # جذر مخترع
    ],
)
def test_understands(lobe, word, root, concept):
    meaning = lobe.understand(word)
    assert (meaning.root, meaning.concept) == (root, concept)


@pytest.mark.parametrize(
    "verb, concept, word",
    [
        ("كَتَبَ", "فاعل", "كَاتِب"),
        ("كَتَبَ", "مفعول", "مَكْتُوب"),
        ("اِسْتَقْبَلَ", "مصدر", "اِسْتِقْبَال"),
        ("اِزْدَهَرَ", "فاعل", "مُزْدَهِر"),
        ("زَرْبَكَ", "فاعل", "مُزَرْبِك"),  # فعل مخترع
        ("اِسْتَغْمَقَ", "مصدر", "اِسْتِغْمَاق"),  # فعل مخترع
    ],
)
def test_derives(lobe, verb, concept, word):
    assert lobe.derive(verb, concept).word == word


def test_reasons_by_analogy(lobe):
    assert lobe.like("مَكْتُوب", "شَرِبَ").word == "مَشْرُوب"
    assert lobe.like("تَفْكِير", "اِخْتَرَعَ").word == "اِخْتِرَاع"


def test_is_unsure_when_the_sound_does_not_settle_the_root(lobe):
    assert lobe.understand("قَائِل").certainty < 0.9 < lobe.understand("كَاتِب").certainty


def test_refuses_what_it_cannot_derive(lobe):
    for verb, concept in (("كَتَبَ", "مصدر"), ("كَتَبَ", "فعل"), ("كَتَبَ", "لون"), ("كَاتِب", "فاعل")):
        with pytest.raises(ValueError):
            lobe.derive(verb, concept)
    with pytest.raises(ValueError):
        lobe.like("كَتَبَ", "شَرِبَ")


def test_end_padding_can_never_be_copied(lobe):
    word = encode(sounds("كَتَبَ"))[None]
    shape = AREAS["wernicke"]
    _, letters, _ = forward(shape, lobe.areas["wernicke"], word, features(shape, word, None))
    assert (word[0, 3:, 0] == END).all() and (letters[0, :, 3:SLOTS] < -1e8).all()
