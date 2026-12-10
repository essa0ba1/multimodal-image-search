from dataclasses import dataclass
from enum import Enum

class Status(Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"

@dataclass
class ImageItem:
    name: str
    path: str | None = None
    url: str | None = None
    sha: str | None = None
    status: Status = Status.PENDING
    error: str | None = None

class AppState:
    def __init__(self):
        self.items: dict[str, ImageItem] = {}   # key: sha, or the path/url until hashed
        self.listeners = []

    def notify(self):
        for fn in self.listeners:
            fn()

    def counts(self):
        c = {s: 0 for s in Status}
        for it in self.items.values():
            c[it.status] += 1
        return c