"""Bank statement upload, account resolution, transaction commit, and balance anchoring."""

from __future__ import annotations

from datetime import date
import re
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Account
from app.schemas.accounts import REVOLVING_CREDIT_ACCOUNT_TYPES
from app.services.ledger_entry._types import (
    LedgerEntryBadRequestError,
    StatementUploadInput,
    StatementUploadResult,
)
from app.services.statement_parser import (
    PdfDocumentExtractor,
    StatementParseError,
    StatementParseResult,
    parse_csv_statement,
    parse_pdf_statement,
)

_LOCKED_KEYWORDS: tuple[str, ...] = ("simplicity", "kiwi")
_GROWTH_KEYWORDS: tuple[str, ...] = (
    "sharesies",
    "kernel",
    "milford",
    "investnow",
    "hatch",
    "broker",
)
_TIER_DEFAULTS: dict[str, tuple[str, float]] = {
    "cash": ("checking", 0.0),
    "growth": ("brokerage", 0.07),
    "locked": ("kiwisaver", 0.065),
}


def _resolve_target_institution(institution: str, parsed_institution: str) -> str:
    """Select explicit caller institution when provided, else auto-detected institution or 'Bank'."""
    if institution and institution.lower() not in ("auto", "unknown"):
        return institution
    if parsed_institution and parsed_institution != "Unknown":
        return parsed_institution
    return "Bank"


def _resolve_account_tier(target_institution: str, explicit_tier: Optional[str]) -> str:
    """Resolve explicit tier or infer cash/growth/locked from institution keywords."""
    if explicit_tier:
        return explicit_tier
    inst_lower = target_institution.lower()
    if any(keyword in inst_lower for keyword in _LOCKED_KEYWORDS):
        return "locked"
    if any(keyword in inst_lower for keyword in _GROWTH_KEYWORDS):
        return "growth"
    return "cash"


def _resolve_type_and_return(
    resolved_tier: str,
    explicit_type: Optional[str],
) -> tuple[str, float]:
    """Resolve default account type and expected annual return from tier metadata table."""
    default_type, expected_return = _TIER_DEFAULTS.get(resolved_tier, ("checking", 0.0))
    return (explicit_type or default_type), expected_return


def _extract_last4(value: Optional[str]) -> Optional[str]:
    """Extract trailing 4 consecutive digits from a masked account or card number."""
    if not value:
        return None
    match = re.search(r"(\d{4})$", value.strip())
    return match.group(1) if match else None


def _format_statement_account_name(
    target_institution: str,
    parsed_name: Optional[str],
    resolved_type: str,
    explicit_name: Optional[str],
) -> str:
    """Format an auto-created account name without duplicating the institution prefix."""
    if explicit_name and explicit_name.strip():
        return explicit_name.strip()
    cleaned_parsed = (parsed_name or "").strip()
    if cleaned_parsed:
        tokens = target_institution.strip().split()
        first_token = tokens[0] if tokens else ""
        if first_token and re.search(rf"\b{re.escape(first_token)}\b", cleaned_parsed, re.IGNORECASE):
            return cleaned_parsed
        return f"{target_institution} {cleaned_parsed}"
    return f"{target_institution} {resolved_type.capitalize()}"


def _narrow_by_currency(candidates: list[Account], target_currency: str) -> list[Account]:
    """Filter candidate accounts by currency code when present."""
    if not target_currency:
        return candidates
    return [c for c in candidates if (c.currency or "").strip().upper() == target_currency]


def _match_by_last4(
    candidates: list[Account],
    parsed_last4: str,
    target_currency: str,
) -> Optional[Account]:
    """Return a unique candidate matching the trailing 4 account digits."""
    matches = [c for c in candidates if _extract_last4(c.account_number_last4) == parsed_last4]
    if len(matches) > 1 and target_currency:
        narrowed = _narrow_by_currency(matches, target_currency)
        if narrowed:
            matches = narrowed
    return matches[0] if len(matches) == 1 else None


def _filter_by_name(candidates: list[Account], raw_name: str) -> list[Account]:
    """Match candidates by exact case-insensitive name first, then substring."""
    needle = raw_name.strip().lower()
    if not needle:
        return []
    exact = [c for c in candidates if (c.name or "").strip().lower() == needle]
    if exact:
        return exact
    return [c for c in candidates if needle in (c.name or "").strip().lower()]


def _match_by_name(
    candidates: list[Account],
    explicit_name: Optional[str],
    parsed_name: Optional[str],
    effective_type: Optional[str],
    target_currency: str,
) -> Optional[Account]:
    """Match a unique account by explicit name override or parsed statement name."""
    if explicit_name and explicit_name.strip():
        matches = _filter_by_name(candidates, explicit_name)
        if effective_type:
            typed = [c for c in matches if c.account_type == effective_type]
            if typed:
                matches = typed
    elif parsed_name and parsed_name.strip():
        pool = (
            [c for c in candidates if c.account_type == effective_type]
            if effective_type
            else candidates
        )
        matches = _filter_by_name(pool, parsed_name)
    else:
        return None

    if len(matches) > 1 and target_currency:
        narrowed = _narrow_by_currency(matches, target_currency)
        if narrowed:
            matches = narrowed
    return matches[0] if len(matches) == 1 else None


def _query_institution_candidates(db: Session, target_institution: str) -> list[Account]:
    """Return active accounts whose institution matches target_institution."""
    return list(
        db.scalars(
            select(Account).where(
                Account.institution.ilike(f"%{target_institution}%"),
                Account.is_active == True,
            )
        ).all()
    )


def _resolve_effective_account_type(
    parse_result: StatementParseResult,
    account_type: Optional[str],
) -> Optional[str]:
    """Prefer parsed statement account type over caller fallback so matching and creation stay aligned."""
    return parse_result.account_type or account_type


def _match_candidate(
    candidates: list[Account],
    parse_result: StatementParseResult,
    account_type: Optional[str],
    account_name: Optional[str],
) -> tuple[Optional[Account], Optional[str]]:
    """Apply last4, name, unique-type, and unique-currency matching precedence."""
    target_currency = (parse_result.currency or "").strip().upper()
    currency_candidates = _narrow_by_currency(candidates, target_currency)
    parsed_last4 = _extract_last4(parse_result.account_number_masked)
    if parsed_last4:
        matched = _match_by_last4(candidates, parsed_last4, target_currency)
        if matched is not None:
            return matched, "account_number_last4"

    effective_type = _resolve_effective_account_type(parse_result, account_type)
    matched = _match_by_name(
        candidates, account_name, parse_result.account_name, effective_type, target_currency
    )
    if matched is not None:
        return matched, "institution_and_name"

    if effective_type:
        typed = [c for c in currency_candidates if c.account_type == effective_type]
        return (typed[0], "unique_institution_and_type") if len(typed) == 1 else (None, None)
    if len(currency_candidates) == 1:
        return currency_candidates[0], "unique_institution_and_currency"
    return None, None


def resolve_statement_account_match(
    db: Session,
    *,
    parse_result: StatementParseResult,
    target_institution: str,
    account_id: Optional[int],
    account_type: Optional[str],
    account_name: Optional[str],
) -> tuple[Optional[Account], Optional[str]]:
    """Resolve an existing active account for a statement without mutating the database."""
    if account_id is not None:
        acc = db.get(Account, account_id)
        if acc is None:
            raise LedgerEntryBadRequestError(f"Account {account_id} not found.")
        return acc, "explicit"
    if not target_institution:
        return None, None
    candidates = _query_institution_candidates(db, target_institution)
    if not candidates:
        return None, None
    return _match_candidate(candidates, parse_result, account_type, account_name)


def _create_statement_account(
    db: Session,
    *,
    parse_result: StatementParseResult,
    target_institution: str,
    tier: Optional[str],
    account_type: Optional[str],
    account_name: Optional[str],
) -> Account:
    """Create and persist a new Account derived from statement metadata and overrides."""
    resolved_tier = _resolve_account_tier(target_institution, tier)
    resolved_type, expected_return = _resolve_type_and_return(
        resolved_tier,
        _resolve_effective_account_type(parse_result, account_type),
    )
    resolved_name = _format_statement_account_name(
        target_institution,
        parse_result.account_name,
        resolved_type,
        account_name,
    )
    created = Account(
        name=resolved_name,
        account_type=resolved_type,
        tier=resolved_tier,
        institution=target_institution,
        currency=parse_result.currency,
        expected_annual_return=expected_return,
        account_number_last4=_extract_last4(parse_result.account_number_masked),
        is_active=True,
    )
    db.add(created)
    db.commit()
    db.refresh(created)
    return created


def _find_or_create_statement_account(
    db: Session,
    *,
    parse_result: StatementParseResult,
    target_institution: str,
    account_id: Optional[int],
    tier: Optional[str],
    account_type: Optional[str],
    account_name: Optional[str],
) -> tuple[Account, bool, Optional[str]]:
    """Resolve explicit or matching active account, backfill last4 if blank, or auto-create."""
    matched, match_reason = resolve_statement_account_match(
        db,
        parse_result=parse_result,
        target_institution=target_institution,
        account_id=account_id,
        account_type=account_type,
        account_name=account_name,
    )
    if matched is not None:
        parsed_last4 = _extract_last4(parse_result.account_number_masked)
        if parsed_last4 and not (matched.account_number_last4 or "").strip():
            matched.account_number_last4 = parsed_last4
            db.commit()
            db.refresh(matched)
        return matched, False, match_reason

    created = _create_statement_account(
        db,
        parse_result=parse_result,
        target_institution=target_institution,
        tier=tier,
        account_type=account_type,
        account_name=account_name,
    )
    return created, True, None


def _anchor_statement_snapshot(
    db: Session,
    *,
    account: Account,
    parse_result: StatementParseResult,
    filename: str,
) -> bool:
    """Upsert closing balance snapshot when both closing balance and end date are known."""
    if parse_result.closing_balance is None or parse_result.end_date is None:
        return False
    from app.services.ingestion_service import upsert_account_snapshot

    normalized_filename = filename.lower()
    snap_source = "statement_pdf" if normalized_filename.endswith(".pdf") else "statement_csv"
    closing_balance = float(parse_result.closing_balance)
    if (
        account.account_type in REVOLVING_CREDIT_ACCOUNT_TYPES
        and closing_balance > 0.0
        and not parse_result.closing_balance_is_credit
    ):
        closing_balance = -closing_balance
    upsert_account_snapshot(
        db,
        account=account,
        snapshot_date=parse_result.end_date,
        balance=closing_balance,
        currency=parse_result.currency,
        source=snap_source,
        notes=f"Auto-anchored from {normalized_filename}",
    )
    return True


def commit_parsed_statement(
    db: Session,
    *,
    parse_result: StatementParseResult,
    filename: str,
    institution: str = "auto",
    account_id: Optional[int] = None,
    tier: Optional[str] = None,
    account_type: Optional[str] = None,
    account_name: Optional[str] = None,
) -> StatementUploadResult:
    """Resolve/create the target account, ingest normalized transactions, and anchor closing snapshot."""
    from app.services.ingestion_service import NormalizedTx, ingest_normalized_transactions

    target_institution = _resolve_target_institution(institution, parse_result.institution)
    account, account_created, match_reason = _find_or_create_statement_account(
        db,
        parse_result=parse_result,
        target_institution=target_institution,
        account_id=account_id,
        tier=tier,
        account_type=account_type,
        account_name=account_name,
    )
    normalized_items = [
        NormalizedTx(
            transaction_date=ptx.transaction_date,
            amount=ptx.amount,
            currency=ptx.currency or parse_result.currency,
            merchant=ptx.merchant,
            category=ptx.category,
            raw_description=ptx.raw_description,
            exchange_rate=ptx.exchange_rate,
            fee_amount=ptx.fee_amount,
        )
        for ptx in parse_result.transactions
    ]
    created_count, skipped_count, _created = ingest_normalized_transactions(
        db, account, normalized_items
    )
    snapshot_upserted = _anchor_statement_snapshot(
        db, account=account, parse_result=parse_result, filename=filename
    )
    return StatementUploadResult(
        parse_result=parse_result,
        committed=True,
        account_id=account.id,
        account_name=account.name,
        account_created=account_created,
        matched_account_id=account.id,
        matched_account_name=account.name,
        account_match_reason=match_reason,
        transactions_created=created_count,
        transactions_skipped=skipped_count,
        snapshot_upserted=snapshot_upserted,
    )


def _parse_uploaded_statement(
    filename: str,
    payload: StatementUploadInput,
    *,
    pdf_extractor: Optional[PdfDocumentExtractor],
) -> StatementParseResult:
    """Parse uploaded PDF or CSV bytes and translate StatementParseError into HTTP 400 error."""
    try:
        if filename.endswith(".pdf"):
            return parse_pdf_statement(
                payload.content,
                institution=payload.institution,
                pdf_extractor=pdf_extractor,
            )
        if filename.endswith(".csv"):
            text_content = payload.content.decode("utf-8", errors="replace")
            return parse_csv_statement(text_content, institution=payload.institution)
    except StatementParseError as exc:
        raise LedgerEntryBadRequestError(str(exc)) from exc
    raise LedgerEntryBadRequestError(
        "Unsupported file format. Please upload a .pdf or .csv statement."
    )


def _build_preview_upload_result(
    db: Session,
    parse_result: StatementParseResult,
    payload: StatementUploadInput,
) -> StatementUploadResult:
    """Resolve read-only account match telemetry for a dry-run statement upload."""
    target_institution = _resolve_target_institution(payload.institution, parse_result.institution)
    matched, match_reason = resolve_statement_account_match(
        db,
        parse_result=parse_result,
        target_institution=target_institution,
        account_id=payload.account_id,
        account_type=payload.account_type,
        account_name=payload.account_name,
    )
    return StatementUploadResult(
        parse_result=parse_result,
        committed=False,
        matched_account_id=matched.id if matched is not None else None,
        matched_account_name=matched.name if matched is not None else None,
        account_match_reason=match_reason,
    )


def process_statement_upload(
    db: Session,
    payload: StatementUploadInput,
    *,
    pdf_extractor: Optional[PdfDocumentExtractor] = None,
) -> StatementUploadResult:
    """Parse a PDF or CSV statement upload, apply overrides, and optionally commit to the ledger."""
    filename = (payload.filename or "").lower()
    parse_result = _parse_uploaded_statement(filename, payload, pdf_extractor=pdf_extractor)

    if payload.closing_balance is not None:
        parse_result.closing_balance = payload.closing_balance
        if parse_result.end_date is None:
            parse_result.end_date = date.today()
    if payload.currency and payload.currency.strip():
        parse_result.currency = payload.currency.strip().upper()
    if not payload.commit:
        return _build_preview_upload_result(db, parse_result, payload)

    return commit_parsed_statement(
        db,
        parse_result=parse_result,
        filename=filename,
        institution=payload.institution,
        account_id=payload.account_id,
        tier=payload.tier,
        account_type=payload.account_type,
        account_name=payload.account_name,
    )
