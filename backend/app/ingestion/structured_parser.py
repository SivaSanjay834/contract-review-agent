"""
Structured contract parser for CSV and JSON (BRD 8: pandas for structured data).

Accepted CSV layout - one row per clause:
    contract_id, matter_id, contract_title, effective_date,
    party_1_name, party_1_role, party_2_name, party_2_role,
    clause_number, clause_title, clause_text
  Required: clause_number, clause_text. Contract-level columns may repeat on
  every row but must not conflict.

Accepted JSON layouts:
  A) {"contract_id": "...", "matter_id": "...", "title": "...", "effective_date": "...",
      "parties": [{"name": "...", "role": "..."}],
      "clauses": [{"clause_number": "1", "clause_title": "...", "clause_text": "..."}]}
  B) [ {clause row}, {clause row}, ... ]   (same columns as the CSV)

Output mirrors the PDF parser: `full_text` is rebuilt as "N. Title" + text lines,
and every clause keeps its char span inside `full_text` for citations.
Values that cannot be read are reported in `missing` / `uncertain`, never invented.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from dateutil import parser as date_parser
from pydantic import BaseModel, Field

from app.ingestion.pdf_parser import DocumentParseError, Party

MAX_CLAUSE_ROWS = 500
MAX_CLAUSE_CHARS = 20_000

_COLUMN_ALIASES: dict[str, str] = {
    "clause_no": "clause_number", "clause_num": "clause_number", "number": "clause_number",
    "section": "clause_number", "section_number": "clause_number",
    "heading": "clause_title", "clause_heading": "clause_title", "title": "clause_title",
    "text": "clause_text", "body": "clause_text", "clause": "clause_text", "content": "clause_text",
    "contract_ref": "contract_id", "contract_no": "contract_id",
    "matter": "matter_id",
    "agreement_title": "contract_title", "contract_name": "contract_title",
    "start_date": "effective_date", "commencement_date": "effective_date",
}
_CONTRACT_LEVEL = ["contract_id", "matter_id", "contract_title", "effective_date",
                   "party_1_name", "party_1_role", "party_2_name", "party_2_role"]
_FORMULA_PREFIX = re.compile(r"^[=+@]")


class StructuredClause(BaseModel):
    clause_number: str
    clause_title: str = ""
    clause_text: str
    char_start: int = 0
    char_end: int = 0
    source_row: int | None = None


class ParsedStructuredContract(BaseModel):
    source_file: str
    file_type: str  # "csv" | "json"
    sha256: str
    size_bytes: int
    page_count: None = None
    contract_ref: str | None = None
    matter_id: str | None = None
    title: str | None = None
    effective_date: date | None = None
    effective_date_text: str | None = None
    parties: list[Party] = Field(default_factory=list)
    clauses: list[StructuredClause]
    full_text: str
    row_count: int
    warnings: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    uncertain: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = []
    for c in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
        cols.append(_COLUMN_ALIASES.get(key, key))
    df.columns = cols
    if df.columns.duplicated().any():
        dupes = sorted(set(df.columns[df.columns.duplicated()]))
        raise DocumentParseError(f"Duplicate columns after normalisation: {dupes}", code="BAD_SCHEMA")
    return df


def _clean(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return re.sub(r"[ \t ]+", " ", str(value)).strip()


def _single_value(df: pd.DataFrame, column: str, warnings: list[str]) -> str | None:
    if column not in df.columns:
        return None
    values = sorted({_clean(v) for v in df[column].tolist()} - {""})
    if not values:
        return None
    if len(values) > 1:
        raise DocumentParseError(
            f"Column '{column}' has conflicting values {values}; one file must hold one contract.",
            code="BAD_SCHEMA",
        )
    return values[0]


def _parse_date(raw: str | None, result: ParsedStructuredContract) -> None:
    if not raw:
        result.missing.append("effective_date")
        return
    result.effective_date_text = raw
    try:
        result.effective_date = date_parser.parse(raw, dayfirst=True).date()
    except (ValueError, OverflowError):
        result.uncertain.append("effective_date")
        result.warnings.append(f"Effective date '{raw}' could not be parsed; flagged for review.")


def _read_bytes(source: str | Path | bytes, filename: str | None) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DocumentParseError(f"File not found: {path.name}", code="NOT_FOUND")
        return path.read_bytes(), filename or path.name
    return source, filename or "upload"


# ----------------------------------------------------------------------
# Core builder shared by CSV and JSON
# ----------------------------------------------------------------------
def _build(df: pd.DataFrame, content: bytes, filename: str, file_type: str,
           top_level: dict[str, Any] | None = None) -> ParsedStructuredContract:
    top_level = top_level or {}
    df = _normalise_columns(df)
    warnings: list[str] = []

    for required in ("clause_number", "clause_text"):
        if required not in df.columns:
            raise DocumentParseError(
                f"Missing required column '{required}'. Found: {list(df.columns)}", code="BAD_SCHEMA"
            )
    if len(df) == 0:
        raise DocumentParseError("The file contains no clause rows.", code="EMPTY_FILE")
    if len(df) > MAX_CLAUSE_ROWS:
        raise DocumentParseError(f"{len(df)} rows exceeds the limit of {MAX_CLAUSE_ROWS}.", code="TOO_LARGE")

    # Contract-level values: JSON top-level keys win, otherwise the (consistent) column value.
    def contract_value(col: str, *json_keys: str) -> str | None:
        for k in json_keys:
            if _clean(top_level.get(k)):
                return _clean(top_level.get(k))
        return _single_value(df, col, warnings)

    contract_ref = contract_value("contract_id", "contract_id", "contract_ref")
    matter_id = contract_value("matter_id", "matter_id")
    title = contract_value("contract_title", "title", "contract_title")
    effective_raw = contract_value("effective_date", "effective_date")

    parties: list[Party] = []
    for p in top_level.get("parties") or []:
        if isinstance(p, dict) and _clean(p.get("name")):
            parties.append(Party(name=_clean(p.get("name")), role=_clean(p.get("role")) or None))
    if not parties:
        for n in (1, 2):
            name = _single_value(df, f"party_{n}_name", warnings)
            if name:
                parties.append(Party(name=name, role=_single_value(df, f"party_{n}_role", warnings)))

    # Clauses
    clauses: list[StructuredClause] = []
    seen: dict[str, str] = {}
    for row_idx, row in enumerate(df.to_dict(orient="records"), start=2 if file_type == "csv" else 0):
        number = _clean(row.get("clause_number"))
        text = _clean(row.get("clause_text"))
        clause_title = _clean(row.get("clause_title"))
        if not text:
            warnings.append(f"Row {row_idx}: empty clause_text skipped.")
            continue
        if not number:
            raise DocumentParseError(f"Row {row_idx}: clause_number is empty.", code="BAD_SCHEMA")
        if len(text) > MAX_CLAUSE_CHARS:
            raise DocumentParseError(f"Row {row_idx}: clause text exceeds {MAX_CLAUSE_CHARS} chars.", code="TOO_LARGE")
        for cell_name, cell in (("clause_text", text), ("clause_title", clause_title)):
            if _FORMULA_PREFIX.match(cell):
                warnings.append(f"Row {row_idx}: {cell_name} starts with a spreadsheet formula character.")
        if number in seen:
            if seen[number] == text:
                warnings.append(f"Row {row_idx}: duplicate of clause {number} skipped.")
                continue
            raise DocumentParseError(
                f"Row {row_idx}: clause_number {number} appears twice with different text.", code="BAD_SCHEMA"
            )
        seen[number] = text
        clauses.append(StructuredClause(clause_number=number, clause_title=clause_title,
                                        clause_text=text, source_row=row_idx))

    if not clauses:
        raise DocumentParseError("No clause rows with text were found.", code="EMPTY_FILE")

    # Rebuild a readable document and record each clause's exact span.
    lines: list[str] = []
    cursor = 0
    if title:
        lines.append(title)
        cursor += len(title) + 1
    for clause in clauses:
        heading = f"{clause.clause_number}. {clause.clause_title}".strip()
        lines.append(heading)
        cursor += len(heading) + 1
        clause.char_start = cursor
        clause.char_end = cursor + len(clause.clause_text)
        lines.append(clause.clause_text)
        cursor += len(clause.clause_text) + 1
    full_text = "\n".join(lines)

    result = ParsedStructuredContract(
        source_file=filename,
        file_type=file_type,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        contract_ref=contract_ref,
        matter_id=matter_id,
        title=title,
        parties=parties,
        clauses=clauses,
        full_text=full_text,
        row_count=len(df),
        warnings=warnings,
    )
    _parse_date(effective_raw, result)
    for name, value in (("contract_ref", contract_ref), ("matter_id", matter_id), ("title", title)):
        if not value:
            result.missing.append(name)
    if not parties:
        result.missing.append("parties")
    elif len(parties) < 2:
        result.uncertain.append("parties")
    return result


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def parse_csv(source: str | Path | bytes, filename: str | None = None) -> ParsedStructuredContract:
    content, name = _read_bytes(source, filename)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("CSV is not valid UTF-8.", code="BAD_ENCODING") from exc
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DocumentParseError(f"CSV could not be read: {exc}", code="BAD_SCHEMA") from exc
    return _build(df, content, name, "csv")


def parse_json(source: str | Path | bytes, filename: str | None = None) -> ParsedStructuredContract:
    content, name = _read_bytes(source, filename)
    try:
        data = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DocumentParseError(f"JSON could not be read: {exc}", code="BAD_SCHEMA") from exc

    if isinstance(data, dict):
        rows = data.get("clauses")
        if not isinstance(rows, list):
            raise DocumentParseError("JSON object must contain a 'clauses' list.", code="BAD_SCHEMA")
        top_level = {k: v for k, v in data.items() if k != "clauses"}
    elif isinstance(data, list):
        rows, top_level = data, {}
    else:
        raise DocumentParseError("JSON must be an object with 'clauses' or a list of clauses.", code="BAD_SCHEMA")

    if not all(isinstance(r, dict) for r in rows):
        raise DocumentParseError("Every clause entry must be a JSON object.", code="BAD_SCHEMA")
    df = pd.json_normalize(rows, max_level=0).astype(str).replace({"nan": "", "None": ""})
    return _build(df, content, name, "json", top_level)


def parse_structured(source: str | Path | bytes, filename: str) -> ParsedStructuredContract:
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        return parse_csv(source, filename)
    if ext == ".json":
        return parse_json(source, filename)
    raise DocumentParseError(f"Unsupported structured file type '{ext}'.", code="UNSUPPORTED_TYPE")
