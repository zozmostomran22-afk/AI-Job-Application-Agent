
from typing import Literal
from pydantic import BaseModel, ConfigDict, field_validator


class Document(BaseModel):

    model_config = ConfigDict(
        extra="allow",
        strict=True
    )

    document_id: str

    document_type: Literal[
        "job_description",
        "cv"
    ]

    title: str
    text: str

    language: Literal["en"] = "en"

    source: str

    source_url: str | None = None

    source_revision: str | None = None

    publication_date: str | None = None

    license: str | None = None

    is_synthetic: bool | None = None

    @field_validator(
        "document_id",
        "title",
        "text",
        "source"
    )
    @classmethod
    def validate_non_empty(cls, value):

        if not value.strip():
            raise ValueError(
                "Field must not be empty."
            )

        return value
