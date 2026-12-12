from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Chunk(BaseModel):
    """Offset-only chunk reference into an unchanged document."""
    model_config = ConfigDict(extra="forbid", strict=True)
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_type: Literal["cv", "job_description"]
    split: Literal["train", "dev", "model_test", "workflow_test", "runtime"]
    strategy: Literal["fixed_size", "section_based"]
    section: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    token_count: int = Field(ge=0)

    @model_validator(mode="after")
    def check_offsets_and_identity(self):
        if self.end_char <= self.start_char:
            raise ValueError("end_char must exceed start_char")
        if self.chunk_id != f"{self.document_id}::{self.strategy}::{self.chunk_index:05d}":
            raise ValueError("Chunk identity mismatch")
        return self
