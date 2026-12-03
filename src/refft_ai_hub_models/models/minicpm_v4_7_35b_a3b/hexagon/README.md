# MiniCPM-V-4.7-35B-A3B on Qualcomm Hexagon (refft lane, package pending)

There is no refft-hexagon product package for this model yet: no `scripts/`,
no VISA package. Its numbers were measured by the refft lane -- the refft
repository's Hexagon pipeline ([`tasks/hexagon/pipeline-path`](https://github.com/refinefuture-ai/refft/tree/main/tasks/hexagon/pipeline-path),
its board runners and `refft-cli`) -- on the board named in the test config.

* `perf/minicpm_v4_7_35b_a3b-board172.yaml` -- the test config (board, model, cDSP counts, plan,
  baselines, the report page's text);
* `perf/runs/*.json` -- the refft-lane run records, one per cDSP count;
* `perf.yaml` -- the measured results, rebuilt from the run records; device
  keys `Dragonwing IQ-9075 EVK (QCS9075) <N>×cDSP — refft lane`, each with its
  `per_length` section.

Render the report page:

```bash
bash src/refft_ai_hub_models/report_tool/report_tool.sh render \
  src/refft_ai_hub_models/models/<id>/hexagon/perf/minicpm_v4_7_35b_a3b-board172.yaml OUT=/tmp/report.html
```

To run the model, use the refft lane (its README in
[`tasks/hexagon/pipeline-path`](https://github.com/refinefuture-ai/refft/tree/main/tasks/hexagon/pipeline-path)).
