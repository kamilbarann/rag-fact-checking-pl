"""Check the real run artifacts without generating again or evaluating verdict correctness."""
import hashlib,json,statistics
from pathlib import Path
from datetime import datetime
folder=Path(__file__).resolve().parent
rows=[json.loads(line) for line in (folder/'journal.jsonl').read_text().splitlines()]
header=rows[0]; claims=rows[1:]
plan=json.loads((folder/'inputs.json').read_text())
summary=json.loads((folder/'report.json').read_text())
event=json.loads((folder/'interruption.json').read_text())
before=[json.loads(line) for line in (folder/'before-signal.jsonl').read_text().splitlines()]
sessions=[json.loads(line) for line in (folder/'sessions.jsonl').read_text().splitlines()]
assert header['purpose']=='h3_apparatus_check' and summary['formal_h3_inference'] is False
assert len(claims)==5 and all(len(row['repetitions'])==2 for row in claims)
assert len({s['pid'] for s in sessions})==2
warmups=[w for row in claims for w in row['warmups']]
assert len(warmups)==2 and all(w['status']=='ok' for w in warmups)
final=[s[-1] for row in claims for s in row['repetitions']]
assert len(final)==10 and all(a['status']=='ok' for a in final)
expected_stages={'kodowanie','wyszukiwanie','reranking','generowanie','razem'}
for a in final:
    t=a['czasy_ms']
    assert set(t)==expected_stages and all(v>0 for v in t.values())
    assert sum(t[k] for k in expected_stages-{'razem'})<=t['razem']+1
    assert len(a['retrieval']['kandydaci'])==20
    assert len(a['retrieval']['po_rerankingu'])==5
    assert datetime.fromisoformat(a['started_at'])>=datetime.fromisoformat(warmups[0]['finished_at'])
medians={key:statistics.median(a['czasy_ms'][key] for a in final) for key in expected_stages}
assert medians==summary['stage_medians_ms']
prior_closed={(r['id_twierdzenia'],i):s for r in before[1:] for i,s in enumerate(r['repetitions']) if s and s[-1]['status']=='ok'}
assert len(prior_closed)==5==event['closed_before_signal']
lookup={r['id_twierdzenia']:r for r in claims}
for (claim,i),previous in prior_closed.items():
    assert lookup[claim]['repetitions'][i]==previous
repetition=event['repetition']-1
attempts=lookup[event['claim']]['repetitions'][repetition]
assert [a['status'] for a in attempts]==['interrupted','ok']
interrupted,restarted=attempts
assert interrupted['generation'] is None and 'KeyboardInterrupt' in interrupted['error']
assert interrupted['czasy_ms']['generowanie']>0
assert datetime.fromisoformat(interrupted['started_at'])<datetime.fromisoformat(event['at'])
assert datetime.fromisoformat(restarted['started_at'])>=datetime.fromisoformat(warmups[1]['finished_at'])
assert restarted['generation']['attempts'][0]['number']==1
response_ids=[a['generation']['attempts'][-1]['raw_response']['id'] for a in final]
assert len(set(response_ids))==10
for name,digest in json.loads((folder/'source-audit.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, name
for name,digest in plan['provenance']['input_sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, name
checks={'five_claims_two_repetitions':True,'warmups_excluded':True,'real_stage_timings':True,
        'real_sigint_during_generation':True,'resumed_in_new_process':True,
        'interrupted_repetition_restarted_all_stages':True,'completed_repetitions_unchanged':True,
        'ten_distinct_model_responses':True,'source_and_input_hashes_unchanged':True}
audit={'purpose':'h3_apparatus_check','checks':checks,'stage_medians_ms':medians,
       'measurements':10,'warmups':2,'interrupted_attempts':1,
       'model_request_attempts':sum(len(a['generation']['attempts']) for a in final+warmups)+1,
       'warmup_totals_ms':[w['czasy_ms']['razem'] for w in warmups],
       'interrupted_claim':event['claim'],'interrupted_repetition':event['repetition'],
       'interrupted_timings_ms':interrupted['czasy_ms'],'restarted_timings_ms':restarted['czasy_ms'],
       'worker_pids':[s['pid'] for s in sessions],
       'completed_repetitions_retained':len(prior_closed),
       'full_generation_attempt_counts':[len(a['generation']['attempts']) for a in final],
       'total_measurements_ms':sum(a['czasy_ms']['razem'] for a in final),
       'warmup_measurement_boundaries':[{k:w[k] for k in ('started_at','finished_at')} for w in warmups]}
(folder/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(audit,ensure_ascii=False,indent=2))
