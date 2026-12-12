
from dataclasses import dataclass


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    english: str = ""
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start
