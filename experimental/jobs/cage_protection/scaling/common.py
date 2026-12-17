"""One independently reproducible size and geometry."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    sequence: str
    length: int
    profile: str
    seed: int = 1234

    @property
    def key(self) -> str:
        return f"{self.sequence}-{self.length}"

    @property
    def fields(self) -> dict:
        return dict(case=self.key, sequence=self.sequence, length=self.length, seed=self.seed)
