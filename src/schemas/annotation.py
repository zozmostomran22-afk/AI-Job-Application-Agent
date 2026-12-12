
from typing import Literal

from pydantic import BaseModel, ConfigDict


class AnnotationBase(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class RetrievalEvidence(AnnotationBase):

    document_id: str

    text: str


class RetrievalAnnotation(AnnotationBase):

    query: str

    reference_evidence: list[RetrievalEvidence]


class RequirementAnnotation(AnnotationBase):

    requirement_id: str

    requirement: str

    importance: Literal[
        "mandatory",
        "preferred",
        "unspecified"
    ]

    expected_status: Literal[
        "Matched",
        "Partial Match",
        "Missing Evidence",
        "Not Satisfied"
    ]

    job_evidence: list[str]

    cv_evidence: list[str]

    reason: str


class WorkflowAnnotation(AnnotationBase):

    reference_requirements: list[RequirementAnnotation]
