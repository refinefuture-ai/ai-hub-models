# SmolVLM op benches

Device benches for every production op. Optimize here **before** full-model
TTFT/TPS.

Requires `visa_server --runtime=htp` on device + adb forward.

```bash
export PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python

# All ops
python -m models.smolvlm.benches.run_all --host 127.0.0.1 --port 5610 --iters 20

# Single op
python -m models.smolvlm.benches.bench_linear_hmx --which decode --iters 30
python -m models.smolvlm.benches.bench_rmsnorm
python -m models.smolvlm.benches.bench_sdpa

# SDPA path A/B (fused_fp16 vs multi-step Dot+Softmax)
python -m models.smolvlm.benches.bench_sdpa \
  --tokens 1,14,36 --paths fused_fp16,steps_f32 --layouts contig
# or: bash tasks/hexagon/v81/sm8850/visa/bench_smolvlm_sdpa.sh
```

Workloads: `workloads.py` (`SmolVLMWorkload`) — decode m=1, prefill C=14,
H=1024, I=2560, GQA 15/5 hd=64, vocab tile 2464.

**SDPA A/B notes (sm8850, wall includes ~3 ms RPC floor):**

| C | fused_fp16 | steps_f32 | steps/fused |
|---|-----------:|----------:|------------:|
| 1 | ~3.0 ms | ~3.3 ms | ~1.1× |
| 14 | ~3.2 ms | ~4.0 ms | ~1.24× |
| 36 | ~4.1 ms | ~6.0 ms | ~1.45× |

Subtract C=1 fused as RPC floor → pure compute ×32 layers at C=36 ≈ **26–37 ms
fused** (after register-resident O + GQA g=3 unroll) vs **~97 ms steps**. Keep
fused. Full-model after opt: prefill @C=36 ≈ **380 tok/s** (was ~360), decode
~46, `first_token=339`.

**Prefill TRACE timeline** (Nsight-style HTML via `misc/plot_timeline.py`):

```bash
bash tasks/hexagon/v81/sm8850/visa/trace_smolvlm_prefill_timeline.sh
# → reports/hexagon/v81/sm8850/smolvlm_prefill_timeline/prefill_timeline.html
```

After op wins, gate the full model:

```bash
python -m models.smolvlm.cli --host 127.0.0.1 --port 5610 \
  --quant_dir … --layers 32 --new_tokens 24 --no_repack \
  --prompt "Hello, who are you?"
# default REFFT_LINEAR=hmx → target multi-run TPS≥20, first_token=339
```
