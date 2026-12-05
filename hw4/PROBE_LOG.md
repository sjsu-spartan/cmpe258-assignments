# HW4 Delta Scale Probe Log

Pre-Phase-1 verification of the low-rank MLP delta (`model.share_mlp=2`, `model.share_rank=4`) at L5 scale (`dim=384`, `n_layers=6`, `mlp_mult=2`, `precision=fp32`, `optimizer=muon`). The acceptance gate in `PLAN.txt` and `RUNBOOK.md` requires `max_ratio = max ||delta||_F / ||W||_F <= 1.0` after a full 2,500-step run before locking Phase 1.

## Probe History Summary

- **Probe 0 (250 steps, CPU, seed 1337, from `PLAN.txt`):** `delta_scale = 1.0` (no `1/r` factor), tall `A` `(out, r)`. Failed with `max_ratio = 1.15` to `1.33` in Layer 1 (`val_bpb = 2.1402` on 65,536 validation tokens).
- **Probe 1 (250 steps, CPU, seed 1337, from `PLAN.txt`):** Added `delta_scale = 1/r` (`0.25`), tall `A` `(out, r)`. Passed at 250 steps with `max_ratio = 0.27` (`val_bpb = 2.1224` on 65,536 validation tokens).
- **Probe 2 (2,500 steps, RTX 4090 GPU `qvenltgdgrs0er`, `fp32`, pre-fix):** `delta_scale = 1/r` (`0.25`), tall `A` `(out, r)`. **Failed** the full-length gate with `max_ratio = 4.8353 > 1.0` (`probe.rc = 1`, `PROBE_ELAPSED_SEC = 155`, `val_bpb = 1.6604`, `val_loss = 2.7680` on 2,097,152 validation tokens).
- **Probe 3 (2,500 steps, RTX 4090 GPU `qvenltgdgrs0er`, `fp32`, post-fix):** `delta_scale = 1/r` (`0.25`), wide `A` `(r, out)`. **Passed** the full-length gate with `max_ratio = 0.2402 <= 1.0` (`smoke_probe.rc = 0`, `PROBE3_ELAPSED_SEC = 157`, `val_bpb = 1.6565`, `val_loss = 2.7614` on 2,097,152 validation tokens).

## Probe 2 Failure Details (Full 2,500 Steps, Tall `A` `(out, r)`)

Measured on `qvenltgdgrs0er` (`NVIDIA GeForce RTX 4090`, `torch 2.8.0+cu128`, `nanolm_course/outputs/hw4_probe/full`).

| Layer | Tensor | `ratio_delta_to_W` | `rms_A` | `rms_B` | `rms_W` | `rms_A / rms_B` |
|---|---|---|---|---|---|---|
| 0 | `fc` | 0.0304 | 0.6326 | 0.0412 | 0.4215 | 15.4x |
| 0 | `proj` | 0.0316 | 0.3996 | 0.0497 | 0.3097 | 8.0x |
| 1 | `fc` | **4.8353** | 5.1475 | 0.6237 | 0.4215 | 8.3x |
| 1 | `proj` | **3.8310** | 5.1511 | 0.4659 | 0.3097 | 11.1x |
| 2 | `fc` | 0.2551 | 1.6274 | 0.1013 | 0.4383 | 16.1x |
| 2 | `proj` | 0.0933 | 0.7047 | 0.0833 | 0.3101 | 8.5x |
| 3 | `fc` | 0.1954 | 1.5712 | 0.0915 | 0.4383 | 17.2x |
| 3 | `proj` | 0.1224 | 0.8065 | 0.0944 | 0.3101 | 8.5x |
| 4 | `fc` | 0.0702 | 0.8507 | 0.0665 | 0.4421 | 12.8x |
| 4 | `proj` | 0.0555 | 0.5715 | 0.0615 | 0.3132 | 9.3x |
| 5 | `fc` | 0.7524 | 2.5593 | 0.2273 | 0.4421 | 11.3x |
| 5 | `proj` | 0.7694 | 2.3701 | 0.1896 | 0.3132 | 12.5x |

### Root Cause

- In `nanolm/optim.py` (line 65), Muon multiplies every 2-D orthogonalized update by `max(1.0, rows / cols) ** 0.5` with `weight_decay = 0.0`.
- That scaling factor is asymmetric under matrix transpose (`1.0` when `rows <= cols`, `sqrt(rows / cols)` when `rows > cols`).
- `MLP.__init__` in `nanolm/models/gpt.py` previously stored `fc_a` as `(768, 4)` (`13.86x` scaling) and `proj_a` as `(384, 4)` (`9.80x` scaling), while `fc_b` `(4, 384)` and `proj_b` `(4, 768)` received `1.0x` scaling.
- Because `fc_a` and `proj_a` start at zero and receive the first gradient while `B` starts with `dL/dB = 0`, Muon amplified every step on `A` by `9.8x` to `13.9x` relative to `B`. That produced an 8x to 17x `rms_A / rms_B` imbalance across all 6 layers and pushed Layer 1 `||delta|| / ||W||` from `0.27` at 250 steps to `4.8353` at 2,500 steps.

### Fix Applied Before Phase 1

- **Chosen fix (`(r, out)` wide orientation in `gpt.py`):** Store `fc_a` as `(r, out_features)` and `proj_a` as `(r, out_features)` and transpose on forward (`F.linear(..., self.fc_a.t().to(x.dtype))`), matching `fc_b` `(r, in)` and `proj_b` `(r, in)`. All four rank-4 factors now have `rows < cols`, so Muon's aspect-ratio factor `max(1.0, rows / cols) ** 0.5` equals `1.0` for both `A` and `B`, leaving `optim.py` untouched.
- **Alternative considered and rejected:** Routing `*_a` and `*_b` to the Adam group in `optim.py` would apply the `04_golf_baseline.yaml` scalar/rest learning rate (`lr = 0.04`) with `betas = [0.9, 0.95]` directly to the factors without modifying the optimizer config.

## Stage A Verification and Probe 3 (Post-Fix, `(r, out)` Wide Orientation)

- **`nanolm/tests`:** `43 passed, 2 skipped` (`7.34s`).
- **`hw4/tests`:** `10 passed` (`0.26s`).
- **`verify_default_off.py`:** `DEFAULT-OFF KEYS CHANGE NOTHING`.
- **Smoke test (`run_hw4.py --smoke`):** `52/52` finished jobs, `0` failed or skipped (`6.3` min total); `check_runs.py` reported `0 failures, 1 warnings` (expected `smoke_stack` override warning), and `analyze_hw4.py` wrote smoke outputs to `nanolm_course/outputs/hw4_smoke/{results,figures}`.
- **Probe 3 (`nanolm_course/outputs/hw4_probe/full_r_out`, `PROBE3_ELAPSED_SEC = 157`, `val_bpb = 1.6565`, `val_loss = 2.7614`):** Passed gate with `max_ratio = 0.2402 <= 1.0` (`ok: true`).

| Layer | Tensor | `ratio_delta_to_W` | `rms_A` | `rms_B` | `rms_W` | `rms_A / rms_B` |
|---|---|---|---|---|---|---|
| 0 | `fc` | 0.0114 | 0.1016 | 0.0903 | 0.4138 | 1.13x |
| 0 | `proj` | 0.0315 | 0.1180 | 0.1183 | 0.3031 | 1.00x |
| 1 | `fc` | 0.1399 | 0.2552 | 0.4396 | 0.4138 | 0.58x |
| 1 | `proj` | 0.1947 | 0.3750 | 0.3075 | 0.3031 | 1.22x |
| 2 | `fc` | 0.1277 | 0.1870 | 0.4267 | 0.4277 | 0.44x |
| 2 | `proj` | 0.0922 | 0.2610 | 0.1932 | 0.3047 | 1.35x |
| 3 | `fc` | 0.0864 | 0.1924 | 0.3172 | 0.4277 | 0.61x |
| 3 | `proj` | 0.0841 | 0.2303 | 0.1941 | 0.3047 | 1.19x |
| 4 | `fc` | 0.0788 | 0.1721 | 0.2866 | 0.4348 | 0.60x |
| 4 | `proj` | 0.0700 | 0.1901 | 0.1535 | 0.3075 | 1.24x |
| 5 | `fc` | **0.2402** | 0.3305 | 0.6017 | 0.4348 | 0.55x |
| 5 | `proj` | 0.1148 | 0.2837 | 0.2347 | 0.3075 | 1.21x |

### Before vs. After Comparison

- `rms_A / rms_B` across all 12 tensors dropped from `8.0x` to `17.2x` (Probe 2) down to `0.44x` to `1.35x` (Probe 3).
- `max_ratio` dropped by 20x from `4.8353` (Probe 2, FAIL) to `0.2402` (Probe 3, PASS).
- Validation bpb on 2,097,152 tokens improved from `1.6604` (Probe 2) to `1.6565` (Probe 3).
