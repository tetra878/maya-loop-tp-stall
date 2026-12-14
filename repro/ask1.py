"""One greedy request with max_tokens=1, so the time is the prompt read (the stall is in prefill)."""
import json, sys, time, urllib.request
port, ntok = sys.argv[1], int(sys.argv[2])
base = ("You are a careful arithmetic assistant. Work in the reasoning block, check the result a second way, "
        "then give the number alone. ")
text = (base * (max(1, ntok * 4 // len(base)) + 1))[: ntok * 4] + "\n\nQuestion: what is 17 * 23? One number."
body = json.dumps({"model": "deepseek-v4.1-flash", "messages": [{"role": "user", "content": text}],
                   "temperature": 0, "max_tokens": 1}).encode()
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=120) as r:
    d = json.loads(r.read())
print("ntok_arg=%d elapsed=%.1fs answer=%r" % (ntok, time.time() - t0,
                                               (d["choices"][0]["message"].get("content") or "").strip()[:20]), flush=True)
