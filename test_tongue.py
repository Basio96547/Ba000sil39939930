import pytest

from awareness import ACTIONS
from motor import KIND_OF, KINDS
from tongue import Tongue


@pytest.fixture(scope="module")
def tongue():
    return Tongue.load()


def test_says_what_the_body_is_doing(tongue):
    said = [tongue.say(a) for a in range(len(ACTIONS))]
    assert said == ["هَادِئ", *["ذَاهِب"] * 4, "آكِل", "شَارِب", "نَائِم", "لَامِس"]


def test_understands_its_own_words(tongue):
    for action, kind in enumerate(KIND_OF):
        assert tongue.hear(tongue.say(action)) == KINDS[kind]


@pytest.mark.parametrize(
    ("word", "kind"),
    [("مَشْرُوب", "شرب"), ("شَرَاب", "شرب"), ("مَأْكُول", "أكل"), ("نَوْم", "نوم"), ("ذَهَاب", "مشي"), ("لَمْس", "لمس")],
)
def test_understands_words_it_was_never_told(tongue, word, kind):
    assert tongue.hear(word) == kind


def test_a_word_outside_the_body_is_not_forced_into_it(tongue):
    assert tongue.hear("مَكْتُوب") is None
    with pytest.raises(ValueError):
        tongue.hear("كتب")  # بلا تشكيل
