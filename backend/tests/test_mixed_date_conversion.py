import pandas as pd
import pytest
from app.services.cleaning_engine import CleaningRule, apply_rules


def test_mixed_formats_parse_without_missing_values():
    source = pd.DataFrame({'enrollment_date': [
        '2014-09-15', '25-Sep-2015', '18/09/2016', '2014/09/16', '01/09/2016',
    ]})
    result, events = apply_rules(source, [CleaningRule(operation='parse_date', column='enrollment_date')])
    assert result.enrollment_date.dt.strftime('%Y-%m-%d').tolist() == [
        '2014-09-15', '2015-09-25', '2016-09-18', '2014-09-16', '2016-09-01'
    ]
    assert source.enrollment_date.iloc[1] == '25-Sep-2015'
    assert events[0]['affected_rows'] > 0


def test_both_conversion_routes_share_parser():
    source = pd.DataFrame({'date': ['2014-09-15', '18/09/2016']})
    result, _ = apply_rules(source, [CleaningRule(operation='convert_type', column='date', target_type='datetime')])
    assert result.date.dt.strftime('%Y-%m-%d').tolist() == ['2014-09-15', '2016-09-18']


def test_month_first_slash_evidence():
    source = pd.DataFrame({'date': ['09/18/2016', '01/09/2016']})
    result, _ = apply_rules(source, [CleaningRule(operation='parse_date', column='date')])
    assert result.date.dt.strftime('%Y-%m-%d').tolist() == ['2016-09-18', '2016-01-09']


def test_conflicting_slash_evidence_is_rejected():
    source = pd.DataFrame({'date': ['18/09/2016', '09/18/2016']})
    with pytest.raises(ValueError, match='Conflicting slash date orders'):
        apply_rules(source, [CleaningRule(operation='parse_date', column='date')])


def test_invalid_date_is_not_silently_dropped():
    source = pd.DataFrame({'date': ['2014-09-15', 'not a date']})
    with pytest.raises(ValueError, match='introduce 1 new missing'):
        apply_rules(source, [CleaningRule(operation='parse_date', column='date')])


def test_explicit_date_format_still_works():
    source = pd.DataFrame({'date': ['12/31/2020', '01/15/2021']})
    result, _ = apply_rules(source, [CleaningRule(operation='parse_date', column='date', date_format='%m/%d/%Y')])
    assert result.date.dt.strftime('%Y-%m-%d').tolist() == ['2020-12-31', '2021-01-15']
