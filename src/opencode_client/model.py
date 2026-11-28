"""Model references: `provider/model` with an optional `#variant` (e.g. `openai/gpt-6.2-sol#high`)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelRef:
    provider: str
    id: str
    variant: str | None = None

    @classmethod
    def parse(cls, value: "str | ModelRef") -> "ModelRef":
        if isinstance(value, ModelRef):
            return value
        provider, sep, rest = value.partition("/")
        model_id, hash_, variant = rest.rpartition("#") if "#" in rest else (rest, "", "")
        if not sep or not provider or not model_id or (hash_ and not variant):
            raise ValueError(f"model must look like 'provider/model' or 'provider/model#variant', got {value!r}")
        return cls(provider, model_id, variant or None)

    def to_json(self) -> dict:
        ref = {"providerID": self.provider, "id": self.id}
        if self.variant:
            ref["variant"] = self.variant
        return ref

    def __str__(self) -> str:
        return f"{self.provider}/{self.id}" + (f"#{self.variant}" if self.variant else "")
