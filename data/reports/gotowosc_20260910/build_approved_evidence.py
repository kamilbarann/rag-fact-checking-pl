from pathlib import Path
import hashlib, json, subprocess, sys, time
import yaml

status = json.loads(Path('data/reports/gotowosc_20260910/eksport.json').read_text())
config = yaml.safe_load(Path('config/audyt_zbioru.yaml').read_text())
if not status['published'] or status['blockers']:
    raise SystemExit('Approved export required')
for key, expected in status['outputs_sha256'].items():
    if hashlib.sha256(Path(config['outputs'][key]).read_bytes()).hexdigest() != expected:
        raise SystemExit('Export changed')
log_path = Path('data/runs/przygotowanie-dowodow-20260911.log')
with log_path.open('a', buffering=1) as log:
    for name in ('rozwojowe', 'testowe', 'odniesienia'):
        print(f'Start evidence: {name}', flush=True)
        log.write(f'\nStarting {name}: {time.strftime("%Y-%m-%dT%H:%M:%S%z")}\n')
        subprocess.run([sys.executable,'-u','-m','src.pipeline.dowody','--config',f'config/dowody_{name}.yaml'],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f'Completed evidence: {name}', flush=True)
    subprocess.run([sys.executable,'-m','src.experiments.evidence_readiness'],check=True,stdout=log,stderr=subprocess.STDOUT)
print('All three evidence files verified and pinned.',flush=True)
