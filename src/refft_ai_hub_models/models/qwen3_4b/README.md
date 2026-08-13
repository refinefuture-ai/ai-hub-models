# Qwen3-4B-Instruct-2507

Hardware package: [`hexagon/`](hexagon/). Full script usage is in
[`hexagon/README.md`](hexagon/README.md).

```bash
cd hexagon
scripts/install.sh                          # uv venv + push refft-hexagon
scripts/export.sh --push                    # pack weights+programs → *.refft
scripts/cli.sh --prompt "Who are you?"      # refft-hexagon cli --model
scripts/perf.sh                             # C=64/128 prefill + Who are you? TTFT/TPS
scripts/serve.sh start                      # refft-hexagon serve --model
```

Debug only (`refft-hexagon vm` + host Python):

```bash
scripts/debug.sh vm start
scripts/debug.sh cli --prompt "Who are you?"
scripts/prefill.sh --only rmsnorm,rope
```
