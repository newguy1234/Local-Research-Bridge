import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import knowledge_growth as k

def fake_search(q, n):
    return [{"arxiv":"9999.00001","title":"African Safety Test","authors":["A"],"year":"2026","summary":"s","venue":"arXiv","doi":""},
            {"arxiv":"9999.00001","title":"African Safety Test","authors":["A"],"year":"2026","summary":"s","venue":"arXiv","doi":""}]

def test_seed_and_run(tmp_path):
    db=tmp_path/'kg.sqlite3'; lib=tmp_path/'lib'; lib.mkdir(); (lib/'papers.jsonl').write_text('')
    seeded=k.seed_knowledge(db_path=db)
    assert seeded['kg_after']['nodes'] >= 23 and seeded['kg_after']['edges'] >= 21
    r=k.run_once(cap=10, library=lib, db_path=db, state_path=tmp_path/'s.json', log_path=tmp_path/'l.jsonl', force=True, search=fake_search, download=False)
    assert r['added']==1 and r['skipped_duplicates']==1
    assert len((lib/'papers.jsonl').read_text().splitlines())==1
    r2=k.run_once(cap=10, library=lib, db_path=db, state_path=tmp_path/'s.json', log_path=tmp_path/'l.jsonl', force=True, search=fake_search, download=False)
    assert r2['added']==0  # dedupe across runs/topics

def test_cap_and_topics():
    assert len(k.TOPICS)>=8 and all(t['query'] and t['parent'] for t in k.TOPICS)
