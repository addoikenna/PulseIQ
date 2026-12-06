"""PulseIQ Data Cleaning Studio - deterministic, non-destructive cleaning engine.

Every operation works on a copy. Statistical imputation here is for exploratory
analysis only: ML preprocessing must fit imputers inside the training split.
"""
from __future__ import annotations

from typing import Any, Literal
import math
import re
import pandas as pd
from pydantic import BaseModel, Field, model_validator

Operation = Literal[
    "map_values", "trim", "case", "replace_missing", "drop_duplicates",
    "impute_missing", "convert_type", "rename_column", "drop_column",
    "replace_values", "parse_date", "flag_outliers", "clip_range", "drop_missing_rows",
]


class CleaningRule(BaseModel):
    operation: Operation
    column: str | None = None
    mapping: dict[str, str | float | int | bool | None] | None = None
    case_style: Literal["lower", "upper", "title"] | None = None
    missing_value: str | float | int | bool | None = None
    duplicate_columns: list[str] | None = None
    duplicate_keep: Literal["first", "last", "most_complete", "latest"] = "first"
    duplicate_date_column: str | None = None
    missing_columns: list[str] | None = None
    missing_how: Literal["any", "all"] = "any"
    missing_tokens: list[str] = Field(default_factory=list)
    strategy: Literal["mean", "median", "mode"] | None = None
    target_type: Literal["numeric", "integer", "text", "datetime", "boolean"] | None = None
    date_format: str | None = None
    dayfirst: bool = False
    new_column: str | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    iqr_multiplier: float = Field(default=1.5, gt=0, le=10)

    @model_validator(mode="after")
    def check_rule(self):
        if self.operation not in {"drop_duplicates", "drop_missing_rows"} and not self.column:
            raise ValueError(f"{self.operation} requires a column")
        if self.operation == "drop_duplicates" and self.duplicate_keep == "latest" and not self.duplicate_date_column:
            raise ValueError("Latest-record duplicate resolution requires duplicate_date_column")
        if self.operation == "drop_missing_rows" and self.missing_columns is not None and not self.missing_columns:
            raise ValueError("missing_columns cannot be empty; omit it to check all columns")
        if self.operation in {"map_values", "replace_values"} and not self.mapping:
            raise ValueError("A non-empty mapping is required")
        if self.operation == "case" and not self.case_style:
            raise ValueError("case_style is required")
        if self.operation == "replace_missing" and self.missing_value is None:
            raise ValueError("An explicit replacement value is required")
        if self.operation == "impute_missing" and not self.strategy:
            raise ValueError("impute_missing requires strategy: mean, median, or mode")
        if self.operation == "convert_type" and not self.target_type:
            raise ValueError("convert_type requires target_type")
        if self.operation in {"rename_column", "flag_outliers"} and not self.new_column:
            raise ValueError(f"{self.operation} requires new_column")
        if self.operation == "clip_range":
            if self.lower_bound is None and self.upper_bound is None:
                raise ValueError("clip_range requires lower_bound and/or upper_bound")
            if self.lower_bound is not None and self.upper_bound is not None and self.lower_bound > self.upper_bound:
                raise ValueError("lower_bound must not exceed upper_bound")
        return self


def json_value(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (float,)) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat() if pd.notna(value) else None
    if hasattr(value, "item"):
        value = value.item()
    if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return None
    return value


def profile(df: pd.DataFrame, sample_size: int = 8) -> dict[str, Any]:
    columns = []
    for col in df.columns:
        series = df[col]
        freq = series.astype("string").fillna("<NULL>").value_counts(dropna=False).head(20)
        columns.append({
            "name": str(col), "data_type": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
            "top_values": [{"value": str(v), "count": int(n)} for v, n in freq.items()],
        })
    sample = [{str(k): json_value(v) for k, v in row.items()}
              for row in df.head(sample_size).to_dict("records")]
    return {"rows": len(df), "columns_count": len(df.columns),
            "duplicate_rows": int(df.duplicated().sum()), "columns": columns, "sample": sample}


def _text_column(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _numeric_column(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _changed_count(old: pd.Series, new: pd.Series) -> int:
    # String conversion distinguishes ordinary numeric changes and is stable for nulls.
    a = old.astype("string")
    b = new.astype("string")
    return int((a.fillna("\0") != b.fillna("\0")).sum())


def _cast_mapping_value(value: Any, source: pd.Series) -> Any:
    # Text mappings may change the dtype intentionally; numeric mappings preserve
    # the existing dtype when possible and may promote when values require it.
    if value is None:
        return None
    if _numeric_column(source) and isinstance(value, str):
        try:
            return float(value) if "." in value else int(value)
        except ValueError:
            return value
    return value


def _parse_dates(series: pd.Series, date_format: str | None, dayfirst: bool) -> pd.Series:
    """Parse common mixed date formats without corrupting ambiguous slash dates.

    Recognized defaults: YYYY-MM-DD, YYYY/MM/DD, DD-Mon-YYYY,
    and numeric DD/MM/YYYY or MM/DD/YYYY. Unambiguous slash dates
    determine the order for their column; `dayfirst` resolves fully
    ambiguous columns. An explicit `date_format` overrides detection.
    """
    import warnings

    normalized = series.astype("string").str.strip()
    normalized = normalized.mask(normalized.eq(""), pd.NA)
    if date_format:
        return pd.to_datetime(normalized, format=date_format, errors="coerce", dayfirst=dayfirst)

    output = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if normalized.notna().sum() == 0:
        return output

    # Never parse a whole heterogeneous column using a format inferred from
    # the first row. Each recognized representation has a fixed interpretation.
    patterns = (
        (r"\d{4}-\d{1,2}-\d{1,2}", "%Y-%m-%d"),
        (r"\d{4}/\d{1,2}/\d{1,2}", "%Y/%m/%d"),
        (r"\d{1,2}-[A-Za-z]{3}-\d{4}", "%d-%b-%Y"),
    )
    for pattern, fmt in patterns:
        mask = normalized.str.fullmatch(pattern, case=False, na=False)
        if mask.any():
            output.loc[mask] = pd.to_datetime(normalized.loc[mask], format=fmt, errors="coerce")

    slash = normalized.str.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", na=False)
    if slash.any():
        parts = normalized.loc[slash].str.split("/", expand=True)
        a, b = parts[0].astype(int), parts[1].astype(int)
        day_evidence = bool((a > 12).any())
        month_evidence = bool((b > 12).any())
        if day_evidence and month_evidence:
            raise ValueError("Conflicting slash date orders; specify date_format or standardize the values first")
        slash_dayfirst = day_evidence or (not month_evidence and dayfirst)
        fmt = "%d/%m/%Y" if slash_dayfirst else "%m/%d/%Y"
        output.loc[slash] = pd.to_datetime(normalized.loc[slash], format=fmt, errors="coerce")

    remaining = normalized.notna() & output.isna() & ~slash
    for pattern, _ in patterns:
        remaining &= ~normalized.str.fullmatch(pattern, case=False, na=False)
    if remaining.any():
        # Fallback for uncommon formats (including timestamps). Keep the
        # existing strict validation: never silently turn valid data into NaT.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            output.loc[remaining] = pd.to_datetime(
                normalized.loc[remaining], errors="coerce", format="mixed", dayfirst=dayfirst
            )
    return output


def _strict_convert(series: pd.Series, target: str, date_format: str | None, dayfirst: bool) -> pd.Series:
    if target == "text":
        return series.astype("string")
    if target == "datetime":
        converted = _parse_dates(series, date_format=date_format, dayfirst=dayfirst)
    elif target in {"numeric", "integer"}:
        converted = pd.to_numeric(series, errors="coerce")
    elif target == "boolean":
        def one(v: Any):
            if pd.isna(v):
                return pd.NA
            if isinstance(v, bool):
                return v
            token = str(v).strip().lower()
            if token in {"true", "yes", "y", "1"}:
                return True
            if token in {"false", "no", "n", "0"}:
                return False
            return pd.NA
        converted = series.map(one).astype("boolean")
    else:
        raise ValueError("Unsupported target type")
    lost = int((series.notna() & converted.isna()).sum())
    if lost:
        raise ValueError(f"Conversion would introduce {lost} new missing values; fix invalid entries first")
    if target == "integer":
        numeric = converted.dropna()
        if not ((numeric % 1) == 0).all():
            raise ValueError("Integer conversion would discard fractional values")
        converted = converted.astype("Int64")
    return converted


def _missing_mask(series: pd.Series, tokens: list[str]) -> pd.Series:
    mask = series.isna()
    if tokens and _text_column(series):
        normalized = {str(token).strip().casefold() for token in tokens}
        mask = mask | series.astype("string").str.strip().str.casefold().isin(normalized).fillna(False)
    return mask.fillna(False)


def _records(df: pd.DataFrame, indexes: list, limit: int = 5) -> list[dict]:
    # Only return a bounded sample; never include the full dataset in preview events.
    return [{str(k): json_value(v) for k, v in row.items()}
            for row in df.loc[indexes[:limit]].to_dict("records")]


def _resolve_duplicates(df: pd.DataFrame, rule: CleaningRule):
    keys = rule.duplicate_columns or list(df.columns)
    if not keys or any(key not in df for key in keys):
        raise ValueError("Select valid duplicate columns")
    work = df.reset_index(drop=True).copy()
    work["__pulseiq_position__"] = range(len(work))
    duplicate_mask = work.duplicated(subset=keys, keep=False)
    duplicate_groups = int(work.loc[duplicate_mask].groupby(keys, dropna=False, sort=False).ngroups) if duplicate_mask.any() else 0
    if rule.duplicate_keep in {"first", "last"}:
        remove = work.duplicated(subset=keys, keep=rule.duplicate_keep)
    else:
        if rule.duplicate_keep == "latest":
            date_col = rule.duplicate_date_column
            if date_col not in df.columns:
                raise ValueError("Unknown duplicate date column")
            if date_col in keys:
                raise ValueError("Date column cannot also be a duplicate key")
            dates = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
            if duplicate_mask.any() and dates[duplicate_mask].isna().all():
                raise ValueError("No valid date values found among duplicate records")
            work["__pulseiq_rank__"] = dates
            ranked = work.sort_values(["__pulseiq_rank__", "__pulseiq_position__"], ascending=[False, True], kind="stable", na_position="last")
        else:
            fields = [col for col in df.columns if col not in keys]
            if not fields:
                raise ValueError("Most-complete matching requires at least one non-key column")
            score = pd.concat([(~_missing_mask(work[col], rule.missing_tokens)).rename(col) for col in fields], axis=1).sum(axis=1)
            work["__pulseiq_rank__"] = score
            ranked = work.sort_values(["__pulseiq_rank__", "__pulseiq_position__"], ascending=[False, True], kind="stable")
        keep_positions = ranked.drop_duplicates(subset=keys, keep="first")["__pulseiq_position__"]
        remove = ~work["__pulseiq_position__"].isin(keep_positions)
    removed_idx = work.index[remove].tolist()
    retained_idx = work.index[duplicate_mask & ~remove].tolist()
    # Collision warning: key matches with different values may represent distinct events.
    differing_groups = 0
    if rule.duplicate_columns:
        for _, group in df.loc[duplicate_mask.to_numpy()].groupby(keys, dropna=False, sort=False):
            if len(group.drop_duplicates()) > 1:
                differing_groups += 1
    event_details = {"match_columns": keys, "resolution": rule.duplicate_keep,
                     "duplicate_groups": duplicate_groups, "conflicting_groups": differing_groups,
                     "removed_sample": _records(df, removed_idx),
                     "retained_sample": _records(df, retained_idx),
                     "tie_breaker": "first row in original dataset order"}
    return df.loc[~remove.to_numpy()].reset_index(drop=True), len(removed_idx), event_details


def apply_rules(df: pd.DataFrame, rules: list[CleaningRule]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    result = df.copy(deep=True)
    events: list[dict[str, Any]] = []
    for rule in rules:
        before_rows = len(result)
        before_cols = len(result.columns)
        details = None
        if rule.operation == "drop_duplicates":
            result, count, details = _resolve_duplicates(result, rule)
        elif rule.operation == "drop_missing_rows":
            keys = rule.missing_columns or list(result.columns)
            if any(c not in result for c in keys):
                raise ValueError("Unknown missing-value column")
            masks = pd.concat([_missing_mask(result[c], rule.missing_tokens).rename(c) for c in keys], axis=1)
            remove = masks.any(axis=1) if rule.missing_how == "any" else masks.all(axis=1)
            removed_idx = result.index[remove].tolist()
            details = {"checked_columns": keys, "condition": rule.missing_how,
                       "missing_tokens": rule.missing_tokens, "removed_sample": _records(result, removed_idx)}
            count = len(removed_idx)
            result = result.loc[~remove].reset_index(drop=True)
        else:
            col = rule.column
            assert col is not None
            if col not in result.columns:
                raise ValueError(f"Unknown column: {col}")
            series = result[col]
            count = 0
            if rule.operation == "drop_column":
                if len(result.columns) == 1:
                    raise ValueError("Cannot remove the final column")
                result = result.drop(columns=[col])
                count = before_rows
            elif rule.operation == "rename_column":
                new_name = rule.new_column.strip() if rule.new_column else ""
                if not new_name or (new_name in result.columns and new_name != col):
                    raise ValueError("New column name is empty or already exists")
                result = result.rename(columns={col: new_name})
                count = before_rows if new_name != col else 0
            else:
                if rule.operation in {"trim", "case"} and not _text_column(series):
                    raise ValueError(f"{rule.operation} requires a text column: {col}")
                if rule.operation in {"impute_missing", "clip_range", "flag_outliers"} and rule.operation != "impute_missing" and not _numeric_column(series):
                    raise ValueError(f"{rule.operation} requires a numeric column: {col}")
                if rule.operation in {"map_values", "replace_values"}:
                    # Exact matching of textual representations supports both
                    # numeric category codes and text labels.
                    mapping = rule.mapping or {}
                    string_keys = {str(k): _cast_mapping_value(v, series) for k, v in mapping.items()}
                    mask = series.notna() & series.astype("string").isin(string_keys.keys())
                    new = series.astype("object").copy()
                    new.loc[mask] = series.loc[mask].astype("string").map(string_keys).to_numpy()
                    new = new.infer_objects()
                elif rule.operation == "trim":
                    new = series.astype("string").str.strip()
                elif rule.operation == "case":
                    accessor = series.astype("string").str
                    new = {"lower": accessor.lower, "upper": accessor.upper,
                           "title": accessor.title}[rule.case_style]()
                elif rule.operation == "replace_missing":
                    new = series.fillna(rule.missing_value)
                elif rule.operation == "impute_missing":
                    if rule.strategy in {"mean", "median"} and not _numeric_column(series):
                        raise ValueError("Mean/median imputation requires a numeric column")
                    observed = series.dropna()
                    if observed.empty:
                        raise ValueError("Cannot impute a column containing only missing values")
                    replacement = {"mean": observed.mean, "median": observed.median,
                                   "mode": lambda: observed.mode(dropna=True).iloc[0]}[rule.strategy]()
                    new = series.fillna(replacement)
                elif rule.operation in {"convert_type", "parse_date"}:
                    new = _strict_convert(series, "datetime" if rule.operation == "parse_date" else rule.target_type,
                                          rule.date_format, rule.dayfirst)
                elif rule.operation == "clip_range":
                    new = series.clip(lower=rule.lower_bound, upper=rule.upper_bound)
                elif rule.operation == "flag_outliers":
                    new_name = rule.new_column.strip() if rule.new_column else ""
                    if not new_name or new_name in result.columns:
                        raise ValueError("Outlier flag column name is empty or already exists")
                    numeric = series.dropna()
                    if numeric.empty:
                        raise ValueError("Cannot calculate outliers from an empty numeric column")
                    q1, q3 = numeric.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    lower, upper = q1 - rule.iqr_multiplier * iqr, q3 + rule.iqr_multiplier * iqr
                    flag = (series < lower) | (series > upper)
                    result[new_name] = flag.fillna(False).astype(bool)
                    count = int(flag.sum())
                    events.append({"operation": rule.operation, "column": col, "affected_rows": count,
                                   "rows_before": before_rows, "rows_after": len(result),
                                   "columns_before": before_cols, "columns_after": len(result.columns),
                                   "details": {"flag_column": new_name, "lower_fence": float(lower),
                                               "upper_fence": float(upper)}})
                    continue
                else:
                    raise ValueError(f"Unsupported operation: {rule.operation}")
                count = _changed_count(series, new)
                result[col] = new
        event = {"operation": rule.operation, "column": rule.column,
                 "affected_rows": count, "rows_before": before_rows,
                 "rows_after": len(result), "columns_before": before_cols,
                 "columns_after": len(result.columns)}
        if details is not None:
            event["details"] = details
        events.append(event)
    return result, events
