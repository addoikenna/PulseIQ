"""Contract test for creating an independent analysis from an existing cleaned version."""
from types import SimpleNamespace
import pandas as pd
import pytest
from fastapi import HTTPException

from app.routes import preparation_route as stage


class Table:
    def __init__(self, db, name):
        self.db, self.name = db, name
        self.filters = {}
        self.mode = 'select'
        self.payload = None
    def select(self, *_): return self
    def eq(self, key, value):
        self.filters[key] = value
        return self
    def limit(self, *_): return self
    def insert(self, payload):
        self.mode, self.payload = 'insert', payload
        return self
    def execute(self):
        if self.mode == 'insert':
            self.db.rows[self.name].append(self.payload.copy())
            return SimpleNamespace(data=[self.payload])
        return SimpleNamespace(data=[row for row in self.db.rows[self.name] if all(row.get(k) == v for k, v in self.filters.items())])

class Bucket:
    def __init__(self, db): self.db = db
    def upload(self, path, file, file_options=None): self.db.objects[path] = file
    def remove(self, paths):
        for path in paths: self.db.objects.pop(path, None)

class DB:
    def __init__(self):
        self.rows = {'analyses': [dict(id='source', user_id='owner', filename='students.csv', dataset_storage_path='original-path', analysis_json={'status': 'success'})],
                     'cleaning_versions': [dict(id='version-1', user_id='owner', analysis_id='source', storage_path='cleaned-path', events=[{'operation':'trim'}]) ]}
        self.objects = {}
        self.storage = SimpleNamespace(from_=lambda name: Bucket(self))
    def table(self, name): return Table(self, name)

def test_saved_version_creates_independent_analysis_and_checks_ownership(monkeypatch):
    db = DB()
    calls = []
    monkeypatch.setattr(stage, 'get_supabase_client', lambda: db)
    monkeypatch.setattr(stage, 'download_stored_dataset', lambda path: calls.append(path) or pd.DataFrame({'study_mode': ['Online', 'Blended']}))
    monkeypatch.setattr(stage, 'dataframe_to_parquet_bytes', lambda df: b'parquet-content')
    monkeypatch.setattr(stage, 'analyze_dataframe', lambda df: {'rows':len(df)})
    monkeypatch.setattr(stage, 'format_analysis_response', lambda summary, name: {'overview': {'data_quality_score': 92}, 'dashboard': {'charts': []}, 'report': {'insights': []}})
    request = stage.AnalyzeSavedVersionRequest(analysis_id='source', version_id='version-1')
    with pytest.raises(HTTPException) as error:
        stage.analyze_saved_version(request, user_id='other-user')
    assert error.value.status_code == 404
    assert len(db.rows['analyses']) == 1
    result = stage.analyze_saved_version(request, user_id='owner')
    assert result['status'] == 'success'
    assert result['analysis_id'] != 'source'
    assert result['source_analysis_id'] == 'source'
    assert result['selected_cleaning_version_id'] == 'version-1'
    assert calls == ['cleaned-path']
    assert len(db.rows['analyses']) == 2
    assert db.rows['analyses'][0]['analysis_json'] == {'status':'success'}
    assert db.rows['analyses'][1]['dataset_storage_path'] != 'original-path'
    assert db.objects[db.rows['analyses'][1]['dataset_storage_path']] == b'parquet-content'


def test_does_not_accept_version_belonging_to_other_analysis(monkeypatch):
    db = DB()
    db.rows['cleaning_versions'][0]['analysis_id'] = 'another-analysis'
    monkeypatch.setattr(stage, 'get_supabase_client', lambda: db)
    with pytest.raises(HTTPException) as error:
        stage.analyze_saved_version(stage.AnalyzeSavedVersionRequest(analysis_id='source', version_id='version-1'), user_id='owner')
    assert error.value.status_code == 404
    assert len(db.rows['analyses']) == 1
