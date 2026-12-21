from collections import defaultdict, deque


class MemoryStore:
    """Lightweight per-user conversation and ticket memory."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._store: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=self.max_turns))

    def add(self, user_id: str, message: str) -> None:
        self._store[user_id].append(message)

    def get_history(self, user_id: str) -> list[str]:
        return list(self._store[user_id])