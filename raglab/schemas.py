from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Answer(StrictModel):
    answer: str
    source_ids: list[str]
    status: Literal["answered", "partial", "insufficient_context"]

    @model_validator(mode="after")
    def validate_answer(self):
        if not self.answer.strip():
            raise ValueError("Пустой ответ.")
        if self.status in {"answered", "partial"} and not self.source_ids:
            raise ValueError("Ответ требует хотя бы один ID.")
        if self.status == "insufficient_context" and self.source_ids:
            raise ValueError("Статус insufficient_context требует пустой список ID.")
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("Повторяющийся ID источника.")
        return self


class Decision(StrictModel):
    action: Literal["search_docs", "search_fulltext", "grep_corpus", "list_dir", "read_file", "stop"]
    reason: str
    query: str | None
    pattern: str | None
    path: str | None
    start: int | None
    end: int | None
    use_regex: bool | None
    source_ids: list[str]


class Review(StrictModel):
    grade: Literal["full", "partial", "wrong", "correct_abstain"]
    all_claims_supported: bool
    notes: str
