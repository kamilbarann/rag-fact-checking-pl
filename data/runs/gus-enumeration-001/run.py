from pathlib import Path
from datetime import datetime, timezone
import json, os, subprocess, sys
run=Path(__file__).resolve().parent
root=run.parents[2]
state={"run_id":run.name,"runner_pid":os.getpid(),"stage":'enumerate',"state":"running"}
def status(**values):
 state.update(values,updated_at=datetime.now(timezone.utc).isoformat())
 f=run/'caffeinate.pid'
 if f.exists():state['caffeinate_pid']=int(f.read_text())
 p=run/'status.tmp';p.write_text(json.dumps(state,indent=2));p.replace(run/'status.json')
command=[sys.executable,'-u','-m','src.corpus.gov','enumerate','--config',str(run/'config.yaml')]+['--institution', 'gus', '--output-dir', 'data/corpus/gus-inventory']
print('Command:',command,flush=True)
child=subprocess.Popen(command,cwd=root)
status(child_pid=child.pid)
code=child.wait()
status(state='complete' if code==0 else 'failed',exit_code=code)
sys.exit(code)
