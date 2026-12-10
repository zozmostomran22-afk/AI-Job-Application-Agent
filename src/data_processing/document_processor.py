
import re
import hashlib
import pandas as pd

from src.schemas.document import Document
from src.data_processing.text_cleaner import clean_text


PREPROCESSING_VERSION = "1.0"


def fingerprint(text):

    normalized = " ".join(
        text.casefold().split()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def parse_date(value):

    if not value:
        return None

    result = pd.to_datetime(
        value,
        errors="coerce",
        utc=True
    )

    if pd.isna(result):
        return None

    return result.date()


def get_date_flags(record):

    flags = []

    posted = parse_date(record.get("posted_at"))
    first_seen = parse_date(record.get("first_seen_at"))
    last_seen = parse_date(record.get("last_seen_at"))
    collected = parse_date(record.get("collection_date"))

    if posted is None:
        flags.append("missing_or_invalid_posted_date")

    if posted and first_seen and posted > first_seen:
        flags.append("posted_after_first_seen")

    if posted and last_seen and posted > last_seen:
        flags.append("posted_after_last_seen")

    if posted and collected and posted > collected:
        flags.append("posted_after_collection_date")

    if first_seen and last_seen and first_seen > last_seen:
        flags.append("first_seen_after_last_seen")

    return flags


def get_privacy_flags(text):

    flags = []

    email_pattern = (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    phone_pattern = (
        r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?"
        r"(?:\(\d{3}\)|\d{3})[\s.-]"
        r"\d{3}[\s.-]\d{4}(?!\d)"
    )

    if re.search(email_pattern, text):
        flags.append("possible_email")

    if re.search(phone_pattern, text):
        flags.append("possible_phone_number")

    return flags


def process_document(row):

    record = dict(row)

    doc_type = record["document_type"]

    # Map the original fields to the unified schema.

    if doc_type == "job_description":

        record["title"] = record.pop("job_title")
        record["text"] = record.pop("description")

    elif doc_type == "cv":

        record["title"] = record["role"]

    else:

        raise ValueError("Unsupported document type.")

    original_text = record["text"]

    # Clean text without removing document sections.

    record["title"] = clean_text(record["title"])
    record["text"] = clean_text(original_text)

    text = record["text"]

    word_count = len(text.split())

    quality_flags = []

    # Flag short documents instead of deleting them.

    if doc_type == "job_description":

        if word_count < 20:
            quality_flags.append("very_short_description")

        elif word_count < 100:
            quality_flags.append("short_description")

    # Check whether CV skills remain in the cleaned text.

    if doc_type == "cv":

        skills = record.get("skills") or []

        missing_skills = [
            skill for skill in skills
            if clean_text(skill).casefold()
            not in text.casefold()
        ]

        if missing_skills:
            quality_flags.append(
                "skills_missing_from_text"
            )

    # Preserve the original source metadata.

    record["cleaned_word_count"] = word_count

    record["text_changed"] = (
        original_text != text
    )

    record["quality_flags"] = quality_flags

    record["privacy_flags"] = get_privacy_flags(text)

    record["date_flags"] = (
        get_date_flags(record)
        if doc_type == "job_description"
        else ["publication_date_unknown"]
        if not record.get("publication_date")
        else []
    )

    record["clean_text_hash"] = fingerprint(text)

    # Ignore candidate IDs when detecting repeated CV content.

    comparison_text = text

    if doc_type == "cv":

        comparison_text = re.sub(
            r"(?im)^\s*Candidate ID:[^\n]*",
            "",
            comparison_text
        )

    record["split_fingerprint"] = fingerprint(
        comparison_text
    )

    record["preprocessing_version"] = (
        PREPROCESSING_VERSION
    )

    # Validate the entire document.

    document = Document.model_validate(record)

    return document.model_dump()
