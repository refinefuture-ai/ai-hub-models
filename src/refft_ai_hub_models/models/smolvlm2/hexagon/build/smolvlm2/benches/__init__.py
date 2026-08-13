# Copyright 2026 REFFT authors.
"""Per-op benches for SmolVLM VISA operators.

Run on device against a live ``visa_server`` (HTP). Optimize ops with real
workloads (dtype + shapes from SmolVLM) before full-model TTFT/TPS.

Examples::

    PYTHONPATH=... python -m smolvlm2.benches.bench_rmsnorm \\
        --host 127.0.0.1 --port 5610

    PYTHONPATH=... python -m smolvlm2.benches.run_all \\
        --host 127.0.0.1 --port 5610 --iters 20
"""
