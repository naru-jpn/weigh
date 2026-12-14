"""Build the same prompts for training and inference without importing MLX."""

import re
import string

from ..types import Context, Question

MAX_OPTIONS = 255
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
SENTINEL = "\u0000WEIGH_QUESTION\u0000"  # Locate the end of the shared prefix.
EMPTY_THINKING = "<think>\n\n</think>\n\n"  # Empty block emitted when thinking is disabled.


class Prompter:
    """Split the chat template into shared input and a question with its answer cue."""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.labels, self.label_ids = self._single_token_labels()
        # Keep the template transition from the user turn to the assistant turn.
        rendered = self._render(Context(""), SENTINEL)
        self._closing = rendered[rendered.index(SENTINEL) + len(SENTINEL) :].replace(EMPTY_THINKING, "")

    def options(self, question: Question) -> tuple[str, ...]:
        if question.kind == "predicate":
            return ("はい", "いいえ") if self._is_japanese(question) else ("yes", "no")
        return question.options

    def prefix(self, context: Context) -> str:
        """Render the opening template, images and shared text."""
        rendered = self._render(context, SENTINEL)
        return rendered[: rendered.index(SENTINEL)]

    def suffix(self, question: Question) -> str:
        """Append this suffix to the shared prefix to form a complete question prompt."""
        if question.kind == "integer":
            tail = self._integer_tail(question)
            return f"{question.instructions}{chr(10) + tail if tail else ''}{self._closing}Answer: "
        lines = "\n".join(f"({label}) {text}" for label, text in zip(self.labels, self.options(question)))
        return f"{question.instructions}\n{lines}{self._closing}Answer: ("

    def _integer_tail(self, question: Question) -> str:
        japanese = self._is_japanese(question)
        low, high = question.minimum, question.maximum
        if low is not None and high is not None:
            bounds = f"{low}〜{high}の" if japanese else f" between {low} and {high}"
        elif low is not None:
            bounds = f"{low}以上の" if japanese else f" of at least {low}"
        elif high is not None:
            bounds = f"{high}以下の" if japanese else f" of at most {high}"
        else:
            return ""
        return f"{bounds}整数を数字で答えてください。" if japanese else f"Answer with an integer{bounds}, in digits."

    def _render(self, context: Context, question_text: str) -> str:
        text = f"{context.text}\n\n{question_text}" if context.text else question_text
        content = [{"type": "image"} for _ in context.images] + [{"type": "text", "text": text}]
        return self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )

    @staticmethod
    def _is_japanese(question: Question) -> bool:
        return bool(JAPANESE.search(question.instructions))

    def _single_token_labels(self) -> tuple[list[str], list[int]]:
        """Select up to MAX_OPTIONS single-token labels from A to Z, then AA to ZZ."""
        letters = string.ascii_uppercase
        labels, ids = [], []
        for candidate in [*letters, *(a + b for a in letters for b in letters)]:
            tokens = self.tokenizer.encode(candidate, add_special_tokens=False)
            if len(tokens) == 1 and tokens[0] not in ids:
                labels.append(candidate)
                ids.append(tokens[0])
            if len(labels) == MAX_OPTIONS:
                break
        return labels, ids
