# Fix Report: Long prompt + loop adapter + tensor parallel stall & related TP+loop bugs

**Base commit:** `022afa5` (`BUGREPORT.md` snapshot, Maya v1.2.14 + loop-adapter rebase)  
**Modified files:** `src/ds4/ds4_kernels.cuh`, `src/ds4/ds4_kernels.cu`, `src/ds4/ds4_model.cu`  
**Standalone code patch:** `patches/loop-tp-stall-fix.patch` (applies cleanly on `022afa5` / `~/maya-v1214`)

> **Note:** Build & runtime verification could not be executed in the patching environment (no `nvcc` / C++ toolchain installed). All call sites, kernel signatures, CUDA `__syncthreads()` / shared-memory hazards, and `tests/` struct compatibility were audited statically.

---

## Summary of Fixes (5 items)

In addition to the two issues identified in `BUGREPORT.md`, a full audit of `patches/loop-rebase-vs-base.diff` uncovered **two additional TP + loop bugs** (Items 3 and 4 below — Item 4 would silently corrupt multi-turn / prefix-cache reuse under TP).

### 1. Primary bug: Allocate chunk loop buffers on all TP core devices (fixes >= 512 token stall)
- **File:** `src/ds4/ds4_model.cu` (`alloc_chunks`)
- **Cause:** `c.lp_anchor`, `c.lp_pre`, and `c.lp_ref` were only allocated when `L[lp.core_first].dev == di`. Under TP, `L[lp.core_first].dev` is only the lead GPU (`CUDA0`), so non-lead members (`CUDA1`, etc.) entered `loop_chunk()` at layer 24 with `c.lp_anchor == nullptr` and failed `cudaMemcpyAsync` with `invalid argument`.
- **Fix:** Check all TP members across `lp.core_first .. lp.core_end` (including `lp.core_end` when `o.loop_cd_omega > 0 && lp.core_end < g.nl`) and allocate pinned `c.lp_anchor`, `c.lp_pre`, and (if `o.loop_cd_omega > 0`) `c.lp_ref` on every device owning a member.

### 2. Secondary bug: Abort multi-GPU collectives cleanly on worker failure instead of hanging forever
- **Files:** `src/ds4/ds4_kernels.cuh`, `src/ds4/ds4_kernels.cu`, `src/ds4/ds4_model.cu`
- **Cause:**
  - When one TP worker failed (`e != kHalted`), `forward_chunks()` only set `eg_abort`. Surviving peer GPUs remained stuck inside GPU spin-wait kernels (`ar2_kernel`, `ar_sum_kernel`, `ar_rs_kernel`, `ar_rs16_kernel`, `ar_peer_kernel`, `wait_flags_kernel`, `xfer_get_kernel`) or `HostReducer`, so `cudaStreamSynchronize` / `workers[other]->idle()` never returned.
  - Under `DS4_AR2=1` on CUDA, `G.peer_arb_on` is `false`, so `peer_ar_failed` was not set either; even if a run returned, mismatched `c.arb_seq` across GPUs would deadlock the next request.
- **Fix:**
  - Added a host-mapped abort flag `col_abort` (`hmap`) and sticky failure flag `col_failed` to `Model::Impl`, wired into `ArGroup::abort`, `PeerAr::abort`, `xfer_get`, `wait_flags`, and `HostReducer`.
  - Updated `wait_at_least()` (and `ar_peer_kernel` / `HostReducer::Impl::loop()`) to poll `*abort` once every 1024 spin iterations (zero extra PCIe reads on the fast path; wakes in ~0.1–0.5 ms when aborted) and exit each collective kernel cleanly without divergent barriers.
  - On any non-halted worker failure in `forward_chunks()` or `forward_par()`, call `abort_collectives()` (`col_failed = true`, `*col_abort = 1` with `seq_cst` fence) and set `eg_abort = true`. Surviving workers exit promptly with `kPeerAborted`, and `forward_chunks()` reports the first root-cause device error rather than a secondary abort/timeout error.
  - Wired `col_failed` into `Model::broken()` and all entry guards (`forward_chunks`, `forward`, `draft_`, `pipe_ready`, `forward_multi`), so `ds4_main.cpp`'s `end_if_broken()` cleanly exits (code 3) and lets the server restart the engine.

### 3. [Additional bug] Startup data race on `lp_entry.resize()` during parallel `load_dense`
- **File:** `src/ds4/ds4_model.cu` (`load()`, `loop_alloc()`)
- **Cause:** `load_dense(di)` runs concurrently on one thread per GPU, and `loop_alloc()` called `if (lp_entry.size() < devs.size()) lp_entry.resize(devs.size());` without synchronization — a multithreaded data race / UB on TP startup.
- **Fix:** Pre-size `if (lp_T > 1) lp_entry.assign(devs.size(), {});` on the main thread right after `loop_placed(err)` before spawning `load_dense` threads, and remove the unsynchronized `resize()` in `loop_alloc()`.

### 4. [Additional bug] `restore()` and `slot_load()` only restored `lp_win` on the lead TP device
- **File:** `src/ds4/ds4_model.cu` (`restore()`, `slot_load()`)
- **Cause:** While `l.win` is restored to all TP members (`for (int m = 0; m < L[i].nm; ++m)`), `c.lp[k]` (loop pass >= 1 window rings) was only copied back to the lead member `lp_layer(k)` (`CUDA0`). On any prefix-cache hit (`restore`) or conversation slot load (`slot_load`) under TP, `CUDA1`'s `lp_win` retained stale KV state from the previous turn, silently corrupting multi-turn outputs.
- **Fix:** Iterate over all TP members `m = 0 .. l0.nm - 1` in both `restore()` and `slot_load()`, setting each member's CUDA device and copying `c.lp[k]` / slot data to every member's `lp_win[p]`.

### 5. Hardening: Null and bounds guards in `loop_chunk()` and `loop_visit()`
- **File:** `src/ds4/ds4_model.cu` (`loop_visit()`, `loop_chunk()`)
- **Fix:** Validate `c.lp_anchor`, `c.lp_pre`, `c.lp_ref`, `d.lp_anchor`, `d.lp_pre`, `d.lp_ref`, `d.lp_part`, and `lp_entry[di]` bounds before launching copies or kernels, returning a named error with device ID, layer, and pass on mismatch.

---

## How to Apply & Verify on `~/maya-v1214`

```bash
cd ~/maya-v1214
# Either pull this branch directly, or apply the standalone code patch:
git apply /path/to/patches/loop-tp-stall-fix.patch
cmake --build build -j"$(nproc)"
```

Recommended verification checklist:
1. **547-token TP=2 + T=2 repro (`BUGREPORT.md`):** `python3 repro/ask1.py 8094 620` completes prefill and returns an answer instead of stalling at `0 of 547`.
2. **Window path & layer-split controls:** `python3 repro/ask1.py 8094 460` (405 tokens, TP=2) and 694-token layer-split control remain healthy.
3. **Prefix cache / checkpoint reuse under TP=2 (validates Fix #4):** Send two requests sharing a >= 512-token prefix so the second hits `reused > 0`, and confirm the greedy output matches a fresh (reset) run bit-for-bit / token-for-token.
4. **20-question A/B** (stock vs T=2).
