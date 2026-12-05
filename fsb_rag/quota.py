"""In-memory quota: a global daily cap (protects the free OpenRouter limit) plus a per-visitor cap."""
import threading
from collections import defaultdict
from datetime import date


class Quota:
    def __init__(self, daily_cap: int, per_visitor_cap: int, today=date.today):
        self.daily_cap = daily_cap
        self.per_visitor_cap = per_visitor_cap
        self._today = today
        self._day = today()
        self._total = 0
        self._by_visitor: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def _roll(self) -> None:
        if self._today() != self._day:
            self._day = self._today()
            self._total = 0
            self._by_visitor.clear()

    def try_consume(self, visitor: str) -> str | None:
        """Return None if allowed (and count it), else 'daily' or 'visitor'."""
        with self._lock:
            self._roll()
            if self._total >= self.daily_cap:
                return "daily"
            if self._by_visitor[visitor] >= self.per_visitor_cap:
                return "visitor"
            self._total += 1
            self._by_visitor[visitor] += 1
            return None

    def remaining_today(self) -> int:
        with self._lock:
            self._roll()
            return max(self.daily_cap - self._total, 0)
