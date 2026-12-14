"""Check bounded decoding and localized prompts without loading a model."""

import pytest

from weigh.inference.integer import COMMA, MINUS, STOP, IntegerState
from weigh.inference.prompter import Prompter
from weigh.types import Question


def read(state: IntegerState, text: str) -> IntegerState:
    for char in text:
        assert char in state.allowed(), f"{char!r} should be allowed after {state.digits!r}"
        state = state.push(char)
    return state


def test_unbounded_integers_allow_digits_sign_and_separators():
    start = IntegerState(None, None)
    assert set(start.allowed()) == set("0123456789") | {MINUS}  # At least one digit is required.
    state = read(start, "53,948")
    assert state.value() == 53948 and STOP in state.allowed()
    assert read(start, "-12").value() == -12


def test_leading_zeros_and_doubled_separators_are_not_allowed():
    zero = read(IntegerState(None, None), "0")
    assert zero.allowed() == [STOP]  # No more digits after zero.
    after_comma = read(IntegerState(None, None), "1,")
    assert STOP not in after_comma.allowed() and COMMA not in after_comma.allowed()
    assert "0" not in read(IntegerState(None, None), "-").allowed()  # Exclude negative zero.


@pytest.mark.parametrize(
    "low, high, text, expected",
    [
        (0, 100, "", set("0123456789")),  # Nonnegative range.
        (0, 100, "1", set("0123456789") | {COMMA, STOP}),
        (0, 100, "10", {"0", STOP, COMMA}),  # Only 100 extends this prefix.
        (0, 100, "100", {STOP}),  # No separators after the final possible digit.
        (50, 99, "", set("56789")),
        (50, 99, "5", set("0123456789") | {COMMA}),  # Five is below the minimum.
        (-5, 5, "", set("012345") | {MINUS}),
        (-5, 5, "-", set("12345")),
    ],
)
def test_bounds_keep_only_completable_actions(low, high, text, expected):
    state = read(IntegerState(low, high), text)
    assert set(state.allowed()) == expected


def test_every_greedy_path_ends_inside_the_range():
    # Every allowed path must reach an in-range value without dead ends.
    for low, high in [(0, 0), (7, 7), (-30, -10), (95, 1005), (None, 3), (12345, None)]:
        frontier = [IntegerState(low, high)]
        seen = 0
        while frontier and seen < 5000:
            state = frontier.pop()
            actions = state.allowed()
            assert actions, (low, high, state)
            for action in actions:
                if action == STOP:
                    value = state.value()
                    assert (low is None or value >= low) and (high is None or value <= high)
                elif len(state.digits) < 5:
                    frontier.append(state.push(action))
            seen += 1


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, **_):
        return f"<user>{messages[0]['content'][-1]['text']}</user><assistant>"


def test_integer_prompt_states_the_range_in_the_question_language():
    prompter = Prompter(FakeProcessor())
    ja = prompter.suffix(Question("integer", "人数は？", minimum=1, maximum=9))
    assert ja == "人数は？\n1〜9の整数を数字で答えてください。</user><assistant>Answer: "
    en = prompter.suffix(Question("integer", "How many?", minimum=0))
    assert en == "How many?\nAnswer with an integer of at least 0, in digits.</user><assistant>Answer: "


def test_prompts_carry_no_boilerplate():
    """Avoid extra prompt tokens for unbounded integer questions."""
    prompter = Prompter(FakeProcessor())
    assert prompter.suffix(Question("integer", "人数は？")) == "人数は？</user><assistant>Answer: "
    assert (
        prompter.suffix(Question("predicate", "Is it red?")) == "Is it red?\n(A) yes\n(B) no</user><assistant>Answer: ("
    )


def test_empty_thinking_is_removed_from_the_closing():
    class ThinkingProcessor(FakeProcessor):
        def apply_chat_template(self, messages, **_):
            return f"<user>{messages[0]['content'][-1]['text']}</user><assistant><think>\n\n</think>\n\n"

    assert Prompter(ThinkingProcessor()).suffix(Question("integer", "Q")) == "Q</user><assistant>Answer: "
