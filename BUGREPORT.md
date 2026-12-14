# Long prompt + loop adapter + tensor parallel: prefill hangs at the first loop layer

**Status:** reproduced; the first failing call is named by the engine itself. The fix is **not** applied in this
snapshot.
**Tree:** `7f58365c` (`loop-rebase`: v1.2.14 + the loop-adapter patch + the two debug knobs below).
**Model:** DeepSeek-V4.1-Flash / Maya-XS, 2 GPUs, `--tp 2`, `MAYA_DS4_TP_GGUF_UNEVEN=1`.
**Adapter:** `v41-000060.gguf` — `core 24..35`, `coda 36..37`, trained 3 passes, run with `--loop-passes 2`.

---

## TL;DR

A prompt of **512 tokens or more** goes through `forward_chunks()` (`chunk_min = 512`), which calls
`loop_chunk()` on **every tensor-parallel member**. The chunk's loop buffers (`Chunk::lp_anchor`,
`lp_pre`, `lp_ref`) are allocated only on the device that owns `L[core_first]` — under TP that is the
lead member (`CUDA0`) only. On the non-lead member (`CUDA1`) `c.lp_anchor` stays `nullptr`, so the first
loop visit does:

```cpp
CK(down(c.lp_anchor + r * HD, h, n * HD * 4));   // c.lp_anchor == nullptr on CUDA1
```

`cudaMemcpyAsync` returns `invalid argument`. CUDA1's worker returns, CUDA0 stays in the layer-24
all-reduce waiting for CUDA1, and `forward_chunks()` waits for both workers forever.

The engine prints the failing call (measured, see `evidence/stall-serve-excerpt.log`):

```
ds4: CUDA1's part of a run of chunks failed: down(c.lp_anchor + r * HD, h, n * HD * 4): invalid argument
```

Then:

```
ds4: STALL 15.0s: main thread: a run of chunks: waiting for the devices;
     CUDA0: putting the chunk's layers on its streams (chunk 0, layer 24);
     CUDA1: its part of the run ended (chunk 0, layer 24); win_seq 1; ...
```

---

## Reproduction

The run used a second server on port 8094 with the same model/TP config plus the adapter; the production
`maya.service` was stopped for the run and restored afterwards.

```bash
# repro/stall-trace.sh is the exact script; the essentials:
export MAYA_DS4_TP_GGUF_UNEVEN=1
export DS4_STALL_TRACE=1
.venv/bin/python -m serve.server --engine maya --config stall-trace.json --port 8094
python3 repro/ask1.py 8094 620      # 620 chars -> 547 tokens; greedy, max_tokens=1
```

`stall-trace.json` is `/opt/project-maya/maya-ds4.json` with `--loop-adapter ... --loop-passes 2` appended
(`repro/stall-trace.sh` shows the exact JSON edit).

**Measured boundary** (same prompt builder, greedy):

| prompt | TP + loop | result |
|---|---|---|
| 368 tokens | yes | OK, 6.4 s |
| 507 tokens | yes | OK, 8.0 s |
| **547 tokens** | **yes** | **stall at `0 of 547`, > 75 s** |
| 694 tokens | yes | stall |
| 694 tokens | layer split (no TP) + loop | OK, 6.3 s |
| 547 tokens | TP + loop + `--prefill-chunk 384` | stall |
| 547 tokens | TP + loop + `DS4_IX_TOPK=1024` | stall |

The 512 boundary is `chunk_min = 512` (`src/ds4/ds4_model.cu:1193`): at `n >= chunk_min` the prompt takes
the chunked path, below it the window path. The window path uses `Dev::lp_anchor`
(`src/ds4/ds4_model.cu:7731`), which **is** allocated on every device — that is why shorter prompts work.

Not the Engram skip: `kYocoMin = 1024` rows, and the trace says `chunks=1`, so 547 is one chunk.

---

## Evidence

- `evidence/stall-serve-excerpt.log` — startup (TP plan, loop plan), the failing call, the periodic
  `where()` dumps.
- `evidence/stall-trace.log` — the whole run: serve ready, one 547-token request, timeout, GPU state.
- `gdb` (from the earlier run, same symptom): `main -> serve -> Model::feed_mark -> Model::feed_mark_ ->
  Model::Impl::forward_chunks -> clock_nanosleep`; GPU0 100 %, GPU1 0 %, engine workers futex-idle.

---

## Root cause in the code

1. `src/ds4/ds4_model.cu:6124-6131` — the chunk loop buffers are allocated only for the lead device:

```cpp
const size_t C = (size_t) chunk;
c.C = chunk;
if (lp_T > 1 && L[(size_t) lp.core_first].dev == (int) di) {   // <-- under TP this is CUDA0 only
    const size_t HD = (size_t) g.hc * g.dim;
    if (!halloc(c.lp_anchor, C * HD, err) || !halloc(c.lp_pre, C * 8, err) ||
        (o.loop_cd_omega > 0 && !halloc(c.lp_ref, C * HD, err)))
        return false;
}
```

2. `src/ds4/ds4_model.cu:21733-21735` — every device with a member of the layer runs `loop_chunk()`:

```cpp
if (!run.runs(k, v)) continue;
if (trace && !c.flow && tr_ev.size() == 2 + 2 * (size_t) k) tr_rec(s);
if (!loop_chunk(d, c, v, run.r0(k, v), T, err)) return false;
```

3. `src/ds4/ds4_model.cu:25946-25948` — the first loop visit writes the anchor through the chunk's pinned
   buffer:

```cpp
if (il == lp.core_first && p == 0) {
    CK(down(c.lp_anchor + r * HD, h, n * HD * 4));
    CK(down(c.lp_pre + r * 8, pre, n * 8 * 4));
}
```

With TP, `L[24].dev == 0` and `L[24].nm == 2`; CUDA1 has the `mi == 1` member and therefore reaches this
line with `c.lp_anchor == nullptr`. The engine's own message names exactly this call.

4. **Secondary (why it hangs instead of failing):** `src/ds4/ds4_model.cu:23549-23565` records the worker's
error and sets `eg_abort` (which only wakes the Engram reader). The surviving member is inside a TP
all-reduce / hand-off wait; it is not woken. `forward_chunks()` at 23570 waits until **all** workers are
idle, so it never returns and no error is surfaced to the request.

---

## Suggested fix (not applied)

1. Allocate `lp_anchor` / `lp_pre` / `lp_ref` on every device that owns a member of the looped core:

```cpp
bool core_dev = false;
for (int il = lp.core_first; il < lp.core_end && !core_dev; ++il)
    for (int m = 0; m < L[(size_t) il].nm; ++m)
        core_dev = core_dev || member(L[(size_t) il], m).dev == (int) di;
if (lp_T > 1 && core_dev) {
    const size_t HD = (size_t) g.hc * g.dim;
    if (!halloc(c.lp_anchor, C * HD, err) || !halloc(c.lp_pre, C * 8, err) ||
        (o.loop_cd_omega > 0 && !halloc(c.lp_ref, C * HD, err)))
        return false;
}
```

(Each TP member has its own `c.h` slice, so each needs its own pinned row buffer. The two buffers are
host-pinned, not VRAM; the existing `C * HD` size is unchanged.)

2. Make a member's failure end the run instead of leaving the peer spinning: set a run-scoped failure
flag (not just `eg_abort`) in the worker lambda, and have `forward_chunks()`'s wait loop observe it,
mark the peer transport unusable (`peer_ar_failed`, as the existing comment at 23636 already says) and
return the first error. The peer's all-reduce must observe an abort/stop flag; if it cannot, the run must
fail the model and reload rather than leave a worker thread stuck.

3. Optional hardening: in `loop_chunk()`, check `c.lp_anchor != nullptr` (and `lp_pre`) before the copy
and return a named error, so this class of bug can never present as a hang.

---

## How to verify

```bash
cd ~/maya-v1214
cmake --build build -j"$(nproc)"        # the tree that produced the binary is this snapshot
# same server on 8094, same adapter, TP 2:
python3 repro/ask1.py 8094 620          # must finish prefill and answer, not sit at 0 of 547
python3 repro/ask1.py 8094 460          # 405 tokens: the window path stays healthy
# then the 20-question A/B (stock vs T=2) and the 694-token layer-split control
```

Expected after fix 1: both devices have the buffers, CUDA1 no longer errors, and the 547-token prefill
finishes. Fix 2 is what makes any future member failure a reported error instead of a hang.

---

## Snapshot notes

This repository is a **tree snapshot**, not the branch history: the branch is based on v1.2.14 + a
6-file loop-adapter patch, while `main` on GitHub is v1.2.16. The patch against the loop base
(`600689b2`) is in `patches/loop-rebase-vs-base.diff` (840 insertions, 173 deletions, 6 files). Do not
rebase or upgrade the tree while fixing; patch this tree and hand back a diff.
