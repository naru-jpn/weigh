"""Track valid steps for bounded integer extraction without importing MLX."""

import math
from dataclasses import dataclass

STOP, COMMA, MINUS = "stop", ",", "-"
MAX_DIGITS = 18  # All signed values of this length fit in int64.


@dataclass(frozen=True)
class IntegerState:
    """Partial sign and digits with inclusive bounds."""

    minimum: int | None
    maximum: int | None
    negative: bool = False
    digits: str = ""
    last_was_comma: bool = False

    def push(self, action: str) -> "IntegerState":
        if action == MINUS:
            return IntegerState(self.minimum, self.maximum, True)
        if action == COMMA:
            return IntegerState(self.minimum, self.maximum, self.negative, self.digits, True)
        return IntegerState(self.minimum, self.maximum, self.negative, self.digits + action)

    def value(self) -> int:
        return -int(self.digits) if self.negative else int(self.digits)

    def allowed(self) -> list[str]:
        actions = [d for d in "0123456789" if self._feasible(self.negative, self.digits + d)]
        if not self.digits and not self.negative and self._feasible(True, ""):
            actions.append(MINUS)
        if self.digits and not self.last_was_comma:
            if actions:
                actions.append(COMMA)  # Allow a separator only if another digit can follow.
            if self._in_range(self.value()):
                actions.append(STOP)
        return actions

    def _in_range(self, n: int) -> bool:
        return (self.minimum is None or n >= self.minimum) and (self.maximum is None or n <= self.maximum)

    def _feasible(self, negative: bool, digits: str) -> bool:
        """Can this prefix still reach an integer within the requested bounds?"""
        low = -math.inf if self.minimum is None else self.minimum
        high = math.inf if self.maximum is None else self.maximum
        if len(digits) > MAX_DIGITS or (digits.startswith("0") and (digits != "0" or negative)):
            return False  # Reject leading zeros and negative zero.
        if not digits:
            span = (-(10**MAX_DIGITS - 1), -1) if negative else (0, 10**MAX_DIGITS - 1)
            return span[0] <= high and span[1] >= low
        if digits == "0":
            return low <= 0 <= high
        head = int(digits)
        for extra in range(MAX_DIGITS - len(digits) + 1):
            first, last = head * 10**extra, (head + 1) * 10**extra - 1
            if negative:
                first, last = -last, -first
            if first <= high and last >= low:
                return True
        return False
