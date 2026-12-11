"""Output contract independent of LangChain and provider schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Label = Literal["PQC implementation", "PQC modification", "PQC migration", "NEITHER", "UNCERTAIN"]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: str = Field(min_length=40, max_length=40, pattern=r"^[0-9a-fA-F]{40}$")
    path: str = Field(min_length=1, max_length=1024)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    observation: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def check_lines(self):
        if (self.line_start is None) != (self.line_end is None):
            raise ValueError("both line numbers must be present or absent")
        if self.line_start is not None and self.line_end < self.line_start:
            raise ValueError("line_end precedes line_start")
        return self


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: Label
    reason: str = Field(min_length=1, max_length=4000)
    change_kind: list[str] = Field(default_factory=list, max_length=20)
    evidence: list[Evidence] = Field(min_length=1, max_length=30)
    before_behavior: str | None = None
    after_behavior: str | None = None
    limitations: list[str] = Field(default_factory=list, max_length=30)

    @model_validator(mode="after")
    def migration_evidence(self):
        if self.label == "PQC migration" and not (self.before_behavior and self.after_behavior):
            raise ValueError("migration requires before and after behavior")
        return self
