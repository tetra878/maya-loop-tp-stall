#!/bin/bash
# 547-token prompt (ask1 620) through TP + loop with DS4_STALL_TRACE: print where() every 15 s while wedged.
set -u
H=/home/ubuntu; REPO=$H/maya-v1214; OUT=$H/loopadapter
LOG=$OUT/stall-trace.log
exec >"$LOG" 2>&1
say(){ echo "[$(date +%H:%M:%S)] $*"; }
KEEP_DOWN=0
trap 'if [ "$KEEP_DOWN" = 1 ]; then KEEP_DOWN=0; sudo systemctl start maya; fi' EXIT
cd "$REPO" || exit 1
export MAYA_DS4_TP_GGUF_UNEVEN=1
export DS4_STALL_TRACE=1
code=000
for i in $(seq 1 180); do code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8080/health); [ "$code" = 200 ] && break; sleep 2; done
say "maya health $code"
sudo systemctl stop maya; KEEP_DOWN=1
for i in $(seq 1 240); do systemctl is-active --quiet maya || break; sleep 1; done
for i in $(seq 1 240); do
  u0=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits); u1=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$u0" -lt 2000 ] && [ "$u1" -lt 2000 ] && break; sleep 2
done
say "GPUs $u0 / $u1"
python3 - "$OUT/stall-trace.json" <<'PY'
import json, sys
c = json.load(open("/opt/project-maya/maya-ds4.json"))
c["exe"]="/home/ubuntu/maya-v1214/build/maya-ds4"; c["cwd"]="/opt/project-maya"; c["port"]=8094
c["log"]="/home/ubuntu/loopadapter/stall-trace-serve.log"; c["gpu"]=[0,1]
c["args"]=list(c["args"])+["--expert-profile","/home/ubuntu/loopadapter/profile-frozen.bin","--profile-readonly",
  "--loop-adapter","/home/ubuntu/loopadapter/v41-000060.gguf","--loop-passes","2"]
json.dump(c, open(sys.argv[1],"w"), indent=1)
PY
.venv/bin/python -m serve.server --engine maya --config "$OUT/stall-trace.json" --port 8094 >"$OUT/stall-trace-serve.out" 2>&1 &
SPID=$!
ready=0
for i in $(seq 1 300); do
  kill -0 "$SPID" 2>/dev/null || { say "serve died"; break; }
  python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8094/health',timeout=2).read()" 2>/dev/null && { ready=1; break; }
  sleep 2
done
say "serve ready=$ready after $((i*2))s"
if [ "$ready" = 1 ]; then
  say "N=620 (547 tokens) start"
  timeout 80 python3 "$OUT/ask1.py" 8094 620
  say "ask rc=$?"
  say "gpu at end:"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
fi
say "stall lines:"; grep -E "^ds4: STALL|^ds4: run n=" "$OUT/stall-trace-serve.log" | tail -12
say "prompt lines:"; grep -E "prompt [0-9]+ tokens|reading the prompt: [0-9]+ of|ix_topk" "$OUT/stall-trace-serve.log" | tail -6
kill -TERM "$SPID" 2>/dev/null; for i in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done; kill -KILL "$SPID" 2>/dev/null
pkill -f "$REPO/build/maya-ds4" 2>/dev/null; sleep 3
say "restoring maya"; KEEP_DOWN=0; sudo systemctl start maya
say "done"
