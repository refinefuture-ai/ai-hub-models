# LFM2.5-VL-3B

Hardware package: [`hexagon/`](hexagon/). Copied from LFM2.5-2.6B; this
first pack is the language backbone only (Who-are-you debug / official
perf on SM8850 v81). Vision encoder is not exported yet.

```bash
cd hexagon
scripts/install_sm8850.sh
scripts/export_sm8850.sh --push
scripts/cli_sm8850.sh --prompt "Who are you?"
scripts/perf_sm8850.sh

# IQ-9075 (ubuntu@10.10.0.151)
scripts/install_iq9075.sh
scripts/export_iq9075.sh --push
scripts/cli_iq9075.sh --prompt "Who are you?"
scripts/perf_iq9075.sh
```
