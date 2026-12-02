"""report_tool: a model's benchmark report page (refft vs QNN / llama.cpp).

A copy of the refft lane's report tool (tasks/hexagon/pipeline-path/
benchmark/scripts/report_tool in the refft repository), reading and writing
this repository's perf.yaml format. Per model and hardware package:
  models/<id>/hexagon/perf/<model>-<board>.yaml   the test config (by hand)
  models/<id>/hexagon/perf/runs/*.json            refft-lane run records
  models/<id>/hexagon/perf.yaml                   the measured results
                                                  (per_length sections)

Modules, one responsibility each:
  errors, fields   the error type; checked YAML field access
  config           TestConfig: reads and validates a test config
  perf_results     PerfResults rows; the refft lane's results file
  hub_perf         lane device keys, run records, perf.yaml rebuild and read
  baselines        HubPerfYaml, QnnHistoryRows, BaselineRowMapper
  numbers          JsNumberFormat: the pages' number formats
  table            TableLayout: the standard table
  comparison       ComparisonTable: the QNN-history comparison table
  vision_tables    the ViT section
  mmlu             MmluResult: the MMLU names of the text
  page             PageRenderer: the HTML page

Usage (the entry is report_tool.sh beside this package):
  report_tool.sh import <config.yaml> <lane.perf.yaml>
  report_tool.sh render <config.yaml> [OUT=<page.html>]
"""
