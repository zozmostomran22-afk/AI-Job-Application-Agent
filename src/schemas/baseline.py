"""Baseline output contract. Validation is structural, not semantic judging."""
from typing import Literal
from pydantic import BaseModel, ConfigDict

class StrictModel(BaseModel):
    model_config=ConfigDict(extra="forbid", strict=True)
class Citation(StrictModel):
    chunk_id: str
    quote: str
class Requirement(StrictModel):
    requirement: str
    importance: Literal["mandatory","preferred","unspecified"]
    status: Literal["Matched","Partial Match","Missing Evidence","Not Satisfied"]
    job_evidence: list[Citation]
    cv_evidence: list[Citation]
    reason: str
    suggested_action: str
class LetterSentence(StrictModel):
    text: str
    citations: list[Citation]
class VerificationItem(StrictModel):
    question: str
    citations: list[Citation]
class BaselineOutput(StrictModel):
    route: Literal["completed","missing_cv","missing_job_description","out_of_scope","insufficient_information"]
    message: str
    requirements: list[Requirement]
    cover_letter: list[LetterSentence]
    claims_to_verify: list[VerificationItem]
    disclaimer: str

def validate_baseline(raw, payload):
    result=BaselineOutput.model_validate(raw)
    chunks={c['chunk_id']:(d['document_type'],c['text']) for d in payload['documents'] for c in d['chunks']}
    def cite(c,kind=None):
        if c.chunk_id not in chunks: raise ValueError('Citation chunk_id is not in supplied documents.')
        typ,text=chunks[c.chunk_id]
        if kind and typ!=kind: raise ValueError('Citation has incorrect document type.')
        if not c.quote.strip() or c.quote not in text: raise ValueError('Citation quote must be an exact nonempty substring of its chunk.')
    if not result.message.strip() or not result.disclaimer.strip(): raise ValueError('Message and disclaimer required.')
    if result.route in ('missing_cv','missing_job_description','out_of_scope'):
        if result.requirements or result.cover_letter or result.claims_to_verify: raise ValueError('Routing-only response must have empty output lists.')
    if result.route=='completed':
        if not result.requirements or not result.cover_letter: raise ValueError('Completed route requires a gap analysis and cover letter.')
    seen=set()
    for r in result.requirements:
        key=' '.join(r.requirement.lower().split())
        if not key or not r.reason.strip() or not r.suggested_action.strip(): raise ValueError('Requirement, reason and action must not be empty.')
        if key in seen: raise ValueError('Duplicate requirement.')
        seen.add(key)
        if not r.job_evidence: raise ValueError('Every requirement needs job evidence.')
        if r.status=='Missing Evidence' and r.cv_evidence: raise ValueError('Missing Evidence needs empty CV evidence.')
        if r.status!='Missing Evidence' and not r.cv_evidence: raise ValueError('This status requires CV evidence.')
        for c in r.job_evidence: cite(c,'job_description')
        for c in r.cv_evidence: cite(c,'cv')
    for r in result.cover_letter:
        if not r.text.strip(): raise ValueError('Empty cover-letter sentence.')
        for c in r.citations: cite(c)
    for r in result.claims_to_verify:
        if not r.question.strip(): raise ValueError('Empty verification question.')
        for c in r.citations: cite(c)
    return result.model_dump(mode='json')
