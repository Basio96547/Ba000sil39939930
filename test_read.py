import numpy as np
import pytest

import read as rd
import train_read as tr
from build_read import encode
from read import BLANK, END, KINDS, SPOKEN, TOOL, VERB, Ear, Reader, fold, look


@pytest.fixture(scope="module")
def reader():
    return Reader.load()


@pytest.fixture(scope="module")
def ear():
    return Ear.load()


def first(reader, word):
    return reader.read(word)[0]


def test_backprop_matches_the_slope():
    d, rng = tr.load(), np.random.default_rng(0)
    words = {k: v[rng.choice(len(d["kind"]), 200)] for k, v in d.items()}
    rows = tr.lessons(words, words["seen"])
    pick = rng.choice(len(rows["letter"]), 60)
    batch = {k: v[pick] for k, v in rows.items()}
    p = {k: v.astype(np.float64) for k, v in tr.born(rng, (20, 12)).items()}
    _, grads = tr.loss_and_grads(p, batch)
    for k, g in grads.items():
        i = np.unravel_index(np.abs(g).argmax(), g.shape)
        keep, e = p[k][i], 1e-6
        p[k][i] = keep + e
        up = tr.loss_and_grads(p, batch)[0]
        p[k][i] = keep - e
        down = tr.loss_and_grads(p, batch)[0]
        p[k][i] = keep
        assert g[i] == pytest.approx((up - down) / (2 * e), rel=1e-4), k


def test_every_answer_has_a_way_to_be_said():
    d, rng = tr.load(), np.random.default_rng(1)
    words = {k: v[rng.choice(len(d["kind"]), 2000)] for k, v in d.items()}
    rows = tr.lessons(words, tr.glue(words["seen"], words["kind"], words["flags"], rng))
    say = rows["way"][:, 0] != -2
    assert (rows["way"][say] == rows["letter"][say][:, None]).any(1).all()


def test_fast_and_plain_forward_agree(reader):
    seen = np.stack([look(w) for w in ("يكتبون", "المدرسة", "من")])
    s = rd.State.start(seen)
    slow = rd.forward(reader.p, rd.dense(rd.active(s)))[2]
    np.testing.assert_allclose(reader._scores(s), slow, rtol=1e-3, atol=1e-3)


def test_odds_are_odds(reader):
    d = tr.load()
    for found in reader.readings(d["seen"][:: len(d["seen"]) // 60]):
        odds = [p for _, _, p in found]
        assert odds == sorted(odds, reverse=True) and 0 < sum(odds) <= 1.0001


@pytest.mark.parametrize(
    ("written", "word", "kind"),
    [
        ("يكتبون", "كَتَبَ", "فعل"),
        ("سيذهب", "ذَهَبَ", "فعل"),
        ("يقول", "قَالَ", "فعل"),
        # ضعف معروف: تقدّم «بَيَّتَ» على «بَيْت»، والصحيح ثاني قراءة. يُحذف الوسم حين يُصلَح
        pytest.param("وبيتها", "بَيْت", "اسم", marks=pytest.mark.xfail(strict=True, reason="تلتبس الواو والهاء معًا")),
        ("للبيت", "بَيْت", "اسم"),
        ("الشمس", "شَمْس", "اسم"),
        ("استخراج", "اِسْتِخْرَاج", "اسم"),
        ("جائع", "جَائِع", "صفة"),
    ],
)
def test_reads_what_people_write(reader, written, word, kind):
    got = first(reader, written)
    assert (got.word, got.kind) == (word, kind)


def test_marks_on_the_word_change_nothing(reader):
    """زبير يحذف التشكيل ويطوي الهمزات، فالقراءة لا تعتمد عليهما."""
    assert reader.read("أَكَلَ") == reader.read("اكل")


def test_ambiguous_word_keeps_both(reader):
    words = {r.word for r in reader.read("كتب")[:3]}
    assert "كَتَبَ" in words and "كِتَاب" in words


def test_a_tool_is_a_tool(reader):
    for w in ("من", "هذا", "إلى", "عليه"):
        got = first(reader, w)
        assert (got.kind, got.word) == ("أداة", ""), w


def test_a_tool_never_heard_is_doubted(reader):
    """«وبيتها» تشبه «وبينها» بحرف، ولم تُسمع أداة هكذا قط."""
    got = reader.read("وبيتها")
    assert got[0].kind != "أداة" and "بَيْت" in {r.word for r in got[:3]}


def test_an_invented_verb_is_still_read(reader):
    """لم يسمعها أحد: تُقرأ بالوزن، وتبقى أول ثلاث قراءاتها فيها «زَرْبَكَ»."""
    assert "زَرْبَكَ" in {r.word for r in reader.read("يزربكون")[:3]}


def test_the_bridge_reaches_the_root(ear):
    heard = dict(ear.hear("سيذهب الولد إلى المدرسة!"))
    assert list(heard) == ["سيذهب", "الولد", "إلى", "المدرسة"]
    assert heard["سيذهب"][0].root == "ذهب" and heard["الولد"][0].root == "ولد"
    assert heard["إلى"][0].kind == "أداة" and heard["إلى"][0].root == ""


def test_a_weak_reading_that_cannot_be_said_has_no_root(ear):
    """قراءة من سبع لكلمة «لمست» لا تُنطق، وكانت توقف القراءة كلها."""
    ((_, found),) = ear.hear("لمست")
    assert found[0].word == "لَمَسَ" and found[0].root == "لمس"
    assert any(h.root == "" and h.word for h in found)


def test_text_without_arabic_is_silence(ear):
    assert ear.hear("") == [] and ear.hear("ok 123 !?") == []


@pytest.mark.parametrize("bad", ["", "abc", "كلمتان معا", "ا" * 15, "123"])
def test_rejects_what_is_not_a_word(bad):
    with pytest.raises(ValueError):
        look(bad)


def test_longest_word_does_not_break(reader):
    assert reader.read("فسيستخدمونها"[:14])[0].certainty > 0


def test_encode_marks_the_end():
    letters, vowels = encode((("ك", "a"),))
    assert letters[1] == END and vowels[1] == -1 and len(letters) == SPOKEN


def test_fold_is_what_zubair_hears():
    assert fold("أُمَّةٌ") == "امه" and fold("مـوسى") == "موسي"
    assert KINDS[VERB] == "فعل" and KINDS[TOOL] == "أداة" and (look("من")[2:] == BLANK).all()
