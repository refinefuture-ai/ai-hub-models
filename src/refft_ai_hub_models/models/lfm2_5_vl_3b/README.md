# LFM2.5-VL-3B

Hardware package: [`hexagon/`](hexagon/). Language backbone is the
LFM2.5-2.6B hybrid. Official text clocks are on SM8850 v81. Vision is
host SigLIP2+projector inject (`debug --image`); DSP ViT waits on
[refft#27](https://github.com/refinefuture-ai/refft/issues/27) (`hd=72`).

```bash
cd hexagon
scripts/install_sm8850.sh
scripts/export_sm8850.sh --push
scripts/cli_sm8850.sh --prompt "Who are you?"
scripts/perf_sm8850.sh
scripts/debug_sm8850.sh vm start
scripts/debug_sm8850.sh cli --image samples/stripes_rgb.ppm \
  --prompt "What colors are in this image?"

# IQ-9075 (ubuntu@10.10.0.151)
scripts/install_iq9075.sh
scripts/export_iq9075.sh --push
scripts/cli_iq9075.sh --prompt "Who are you?"
scripts/perf_iq9075.sh
```
