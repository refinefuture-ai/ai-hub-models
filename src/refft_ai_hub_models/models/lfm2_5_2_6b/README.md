# LFM2.5-2.6B

Hardware package: [`hexagon/`](hexagon/). Layout matches the
`lfm2_5_2_6b/hexagon` reference.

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
