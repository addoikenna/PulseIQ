from app.services import cleaning_engine as mod
import pandas as pd
import pytest
R = mod.CleaningRule

def test_remove_missing_selected_and_token():
    df=pd.DataFrame({'a':['Ok',None,'Unknown','-',''], 'b':[1,2,3,4,5]})
    out,ev=mod.apply_rules(df,[R(operation='drop_missing_rows',missing_columns=['a'],missing_tokens=['Unknown','-',''])])
    assert out['a'].tolist()==['Ok']; assert ev[0]['affected_rows']==4
    assert len(df)==5

def test_any_vs_all():
    df=pd.DataFrame({'a':[None,1,None], 'b':[2,None,None]})
    out,_=mod.apply_rules(df,[R(operation='drop_missing_rows',missing_columns=['a','b'],missing_how='all')]);assert len(out)==2
    out,_=mod.apply_rules(df,[R(operation='drop_missing_rows',missing_columns=['a','b'],missing_how='any')]);assert len(out)==0

def test_completeness_and_conflicts():
    df=pd.DataFrame({'id':['A','A','B'], 'gpa':[3.2,3.2,2.5], 'attendance':[None,80,90]})
    out,ev=mod.apply_rules(df,[R(operation='drop_duplicates',duplicate_columns=['id'],duplicate_keep='most_complete')]);assert len(out)==2
    assert out.loc[out.id=='A','attendance'].iloc[0]==80
    assert ev[0]['details']['conflicting_groups']==1
    assert len(ev[0]['details']['removed_sample'])==1

def test_latest_and_tie_first():
    df=pd.DataFrame({'id':[1,1,1], 'date':['2023-02-01','2024-02-01','2024-02-01'], 'score':[5,4,3]})
    out,_=mod.apply_rules(df,[R(operation='drop_duplicates',duplicate_columns=['id'],duplicate_keep='latest',duplicate_date_column='date')]);assert out.score.tolist()==[4]

def test_exact_duplicates_preserve_distinct_id_records():
    df=pd.DataFrame({'id':['A','A','A'],'score':[1,1,2]})
    out,_=mod.apply_rules(df,[R(operation='drop_duplicates')]);assert out.score.tolist()==[1,2]

def test_validation():
    with pytest.raises(ValueError):R(operation='drop_duplicates',duplicate_keep='latest')
    with pytest.raises(ValueError):R(operation='drop_missing_rows',missing_columns=[])
