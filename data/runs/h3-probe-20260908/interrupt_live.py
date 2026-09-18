"""Send a real SIGINT after five closed observations, during the next one."""
import json, os, signal, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
folder = Path(__file__).resolve().parent
journal = folder / 'journal.jsonl'
deadline = time.monotonic() + 1800
while time.monotonic() < deadline:
    if journal.exists():
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        slots = [(r['id_twierdzenia'], i, s) for r in rows[1:] for i,s in enumerate(r['repetitions'])]
        closed = sum(bool(s) and s[-1]['status'] in {'ok','structural_error'} for _,_,s in slots)
        active = [(claim,i) for claim,i,s in slots if s and s[-1]['status']=='in_progress']
        if closed >= 5 and active:
            claim, repetition = active[0]
            time.sleep(10)
            before = journal.read_bytes()
            rows = [json.loads(line) for line in before.splitlines()]
            target = next(r for r in rows[1:] if r['id_twierdzenia']==claim)['repetitions'][repetition]
            if target[-1]['status'] != 'in_progress':
                continue
            pid = int((folder / 'worker.pid').read_text())
            command = subprocess.check_output(['ps','-p',str(pid),'-o','command='],text=True)
            if 'src.experiments.h3_probe' not in command or folder.name not in command:
                raise RuntimeError('Refusing to signal a process other than this probe worker')
            (folder/'before-signal.jsonl').write_bytes(before)
            event = {'signal':'SIGINT','pid':pid,'at':datetime.now(timezone.utc).isoformat(),
                     'closed_before_signal':closed,'claim':claim,'repetition':repetition+1,
                     'delay_after_observing_active_seconds':10,'command':command.strip()}
            (folder/'interruption.json').write_text(json.dumps(event,indent=2)+'\n')
            os.kill(pid,signal.SIGINT)
            print(json.dumps(event),flush=True)
            break
    time.sleep(1)
else:
    raise SystemExit('Timed out waiting for the real halfway interruption')
