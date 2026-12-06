"""Safe mixed-date parsing for PulseIQ cleaning operations.

Supports ISO YYYY-MM-DD, YYYY/MM/DD, DD/MM/YYYY, and DD-Mon-YYYY.
Do not interpret ambiguous slash-formatted dates as MM/DD/YYYY automatically.
"""
from __future__ import annotations

import pandas as pd

DATE_FORMATS = (
    (r"^\d{4}-\d{1,2}-\d{1,2}$", "%Y-%m-%d"),
    (r"^\d{4}/\d{1,2}/\d{1,2}$", "%Y/%m/%d"),
    (r"^\d{1,2}/\d{1,2}/\d{4}$", "%d/%m/%Y"),
    (r"^\d{1,2}-[A-Za-z]{3}-\d{4}$", "%d-%b-%Y"),
)


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse supported patterns, leaving unknown/invalid entries as NaT.

    Caller must validate the count of newly introduced nulls before committing.
    """
    text = series.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for pattern, date_format in DATE_FORMATS:
        mask = text.str.fullmatch(pattern, na=False)
        if mask.any():
            result.loc[mask] = pd.to_datetime(
                text.loc[mask], format=date_format, errors="coerce"
            )
    return result


def date_parse_impact(series: pd.Series) -> dict:
    """Inspect parsing impact without changing the input Series."""
    result = parse_mixed_dates(series)
    introduced = series.notna() & result.isna()
    return {
        "input_non_null": int(series.notna().sum()),
        "introduced_missing": int(introduced.sum()),
        "invalid_examples": series.loc[introduced].astype(str).head(10).tolist(),
        "parsed": result,
    }
