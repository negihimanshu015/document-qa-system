"""Structured extraction of titles, abstracts, sections, tables, and references from document text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

from src.ingestion.pdf_parser import ParsedPDF


@dataclass(frozen=True, slots=True)
class Section:
    heading: str
    content: str


@dataclass(frozen=True, slots=True)
class ExtractedContent:
    title: str | None
    abstract: str | None
    sections: tuple[Section, ...]
    tables: tuple[str, ...]
    references: tuple[str, ...]


def _normalize(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _first_non_empty_line(text: str) -> str | None:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return None


_NUMBERED_HEADING = re.compile(r"^(\d+)[.)]\s+(.+)$")
_TABLE_CAPTION = re.compile(r"^Table\s+\d+", re.IGNORECASE)
_REF_SECTION = re.compile(r"^\s*References?\s*$", re.IGNORECASE)
_ABSTRACT_HEAD = re.compile(r"^\s*Abstract\s*$", re.IGNORECASE)


def extract_content(source: Union[str, ParsedPDF]) -> ExtractedContent:
    """
    Extract structured content from raw text or a ParsedPDF.
    Preserves equations and figure/table placeholders within section content.
    """
    if isinstance(source, ParsedPDF):
        text = source.full_text
        candidate_title = source.title or _first_non_empty_line(source.full_text)
    else:
        text = source if isinstance(source, str) else ""
        candidate_title = _first_non_empty_line(text)

    text = _normalize(text)
    if not text:
        return ExtractedContent(
            title=candidate_title if candidate_title else None,
            abstract=None,
            sections=(),
            tables=(),
            references=(),
        )

    lines = text.splitlines()
    abstract: str | None = None
    sections_list: list[Section] = []
    tables_list: list[str] = []
    references_list: list[str] = []
    in_abstract = False
    in_references = False
    abstract_buf: list[str] = []
    section_buf: list[str] = []
    current_heading = "Content"
    table_buf: list[str] = []
    ref_buf: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if _ABSTRACT_HEAD.match(stripped):
            if section_buf and current_heading != "Content":
                sections_list.append(Section(heading=current_heading, content="\n".join(section_buf).strip()))
            section_buf = []
            current_heading = "Content"
            in_abstract = True
            in_references = False
            abstract_buf = []
            i += 1
            continue

        if _REF_SECTION.match(stripped):
            if in_abstract and abstract_buf:
                abstract = "\n".join(abstract_buf).strip() or None
            in_abstract = False
            if section_buf:
                sections_list.append(Section(heading=current_heading, content="\n".join(section_buf).strip()))
            section_buf = []
            current_heading = "References"
            in_references = True
            ref_buf = []
            i += 1
            continue

        if _TABLE_CAPTION.match(stripped):
            if section_buf and not in_references:
                sections_list.append(Section(heading=current_heading, content="\n".join(section_buf).strip()))
            section_buf = [line]
            current_heading = stripped[:60]
            table_buf = [line]
            i += 1
            while i < len(lines) and (lines[i].strip() or (table_buf and table_buf[-1].strip())):
                table_buf.append(lines[i])
                i += 1
            tables_list.append("\n".join(table_buf).strip())
            section_buf = []
            continue

        num_match = _NUMBERED_HEADING.match(stripped)
        if num_match and len(stripped) < 120 and not in_references:
            if in_abstract and abstract_buf:
                abstract = "\n".join(abstract_buf).strip() or None
            in_abstract = False
            if section_buf:
                sections_list.append(Section(heading=current_heading, content="\n".join(section_buf).strip()))
            current_heading = num_match.group(2).strip()
            section_buf = []
            i += 1
            continue

        if in_abstract:
            abstract_buf.append(line)
        elif in_references:
            if stripped:
                ref_buf.append(stripped)
        else:
            section_buf.append(line)
        i += 1

    if in_abstract and abstract_buf:
        abstract = "\n".join(abstract_buf).strip() or None
    if section_buf:
        sections_list.append(Section(heading=current_heading, content="\n".join(section_buf).strip()))
    if ref_buf:
        references_list = ref_buf

    return ExtractedContent(
        title=candidate_title if candidate_title else None,
        abstract=abstract,
        sections=tuple(sections_list),
        tables=tuple(tables_list),
        references=tuple(references_list),
    )
