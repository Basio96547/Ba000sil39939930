"""ما يحتاج زبير لا يعمل في CI، فهنا فهم السؤال وحده. والتطبيق كله يُجرَّب في `build.py` وفي متصفح."""

import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from asked import Asked
from asked_exam import ENOUGH, FALSE, his, not_his


@pytest.fixture(scope="module")
def net():
    return Asked.load()


def test_understands_questions_about_its_life(net):
    right = [net.read(text)[:2] == (ask, about) for ask, about, text in his()]
    assert sum(right) / len(right) >= ENOUGH


def test_leaves_other_talk_to_zubair(net):
    taken = [net.read(text)[0] != "غيره" for text in not_his()]
    assert sum(taken) / len(taken) <= FALSE


@pytest.mark.parametrize("text", ["", "؟", "hello", "ا" * 5000])
def test_odd_text_is_not_a_question(net, text):
    assert net.read(text)[0] == "غيره"
