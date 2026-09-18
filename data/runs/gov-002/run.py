from pathlib import Path
from datetime import datetime, timezone
import json, os, subprocess, sys

run = Path(__file__).resolve().parent
root = run.parents[2]
state = {"run_id": "gov-002", "runner_pid": os.getpid(), "gus": "pending_approval"}

def status(**values):
    state.update(values)
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    pid_file = run / "caffeinate.pid"
    if pid_file.exists():
        state["caffeinate_pid"] = int(pid_file.read_text())
    temporary = run / "status.tmp"
    temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temporary.replace(run / "status.json")

for stage in ("enumerate", "fetch"):
    print(f"Starting {stage}; GUS is disabled pending mapping approval", flush=True)
    command = [sys.executable, "-u", "-m", "src.corpus.gov", stage,
               "--config", str(run / "config.yaml")]
    child = subprocess.Popen(command, cwd=root)
    status(stage=stage, state="running", child_pid=child.pid)
    code = child.wait()
    if code:
        status(state="failed", exit_code=code)
        raise SystemExit(code)
status(stage="fetch", state="complete", exit_code=0)
print("Six-institution enumeration and fetch finished; GUS awaits approval", flush=True)
