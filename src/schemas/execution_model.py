"""Simple, transparent set-level execution probability assumption."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionAssumption:
    set_completion_probability: float = 0.85

    def __post_init__(self):
        if not 0.0 <= self.set_completion_probability <= 1.0:
            raise ValueError("set_completion_probability must be between 0 and 1")
