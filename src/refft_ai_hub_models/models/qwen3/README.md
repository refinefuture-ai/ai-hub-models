# Qwen3-4B-Instruct-2507 (AI Hub model pack)

| Path | Role |
|------|------|
| [`spec.yaml`](spec.yaml) | **Model introduction only** |
| [`hexagon/info.yaml`](hexagon/info.yaml) | Hexagon hardware card (`refft-hexagon`) |
| [`hexagon/perf.yaml`](hexagon/perf.yaml) | Hexagon measurements (when generated) |
| [`hexagon/scripts/`](hexagon/scripts/) | `refft-hexagon` install / cli / perf |
| [`cuda/`](cuda/), [`mlx/`](mlx/), [`amd/`](amd/) | Other hardware packages (scaffold) |

Enter the hardware directory and run its scripts (no top-level dispatcher):

```bash
cd hexagon
scripts/install.sh
scripts/run_cli.sh --prompt "Who are you?"
scripts/run_perf.sh
```
