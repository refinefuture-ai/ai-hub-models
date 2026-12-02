#!/usr/bin/env bash
# The benchmark report tool: a model's report page (refft vs QNN / llama.cpp)
# from its test config and its hexagon/perf.yaml (the Python package beside
# this script; a copy of the refft lane's report tool).
#
# Per model and hardware package (paths under src/refft_ai_hub_models/models/<id>/hexagon):
#   perf/<model>-<board>.yaml   the test config, by hand: board, model, cDSP
#       counts / sides / plan, decode tokens, baselines (a QC AI Hub perf.yaml
#       import or explicit values; their files beside it) and the page's text
#       (format: report_tool/config.py; every path relative to the config)
#   perf/runs/*.json            refft-lane run records (one per cDSP count,
#       device key "Dragonwing IQ-9075 EVK (QCS9075) <N>×cDSP — refft lane")
#   perf.yaml                   the measured results: each device's refft block
#       carries a per_length section (format: report_tool/hub_perf.py)
#
# Usage (any directory; paths relative to the cwd):
#   bash src/refft_ai_hub_models/report_tool/report_tool.sh import <config.yaml> <lane.perf.yaml>
#       Converts the refft lane's results (refft.perf_results.v1, from the
#       refft repository's benchmark/perf/results/) into perf/runs/ and
#       rebuilds perf.yaml: through the package's scripts/write_perf_yaml.py
#       --rebuild when it has one (its product devices kept), else a
#       lane-only perf.yaml.
#   bash .../report_tool.sh render <config.yaml> [OUT=<page.html>]
#       Writes the page (default: the config's page.output, beside it).
#   bash .../report_tool.sh test
#       Runs the tool's unit tests.
# Needs python3 with PyYAML. Exit status: 0 on success; 1 with a
# "[report_tool] ..." message on any failed check; 2 on a usage error.
set -euo pipefail

readonly kPackageParent="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  sed -n '2,29p' "${BASH_SOURCE[0]}" >&2
  exit 2
}

(( $# >= 1 )) || usage
case "$1" in
  import|render)
    PYTHONPATH="${kPackageParent}${PYTHONPATH:+:${PYTHONPATH}}" exec python3 -m report_tool "$@" ;;
  test)
    PYTHONPATH="${kPackageParent}${PYTHONPATH:+:${PYTHONPATH}}" exec python3 -m unittest \
      discover -s "${kPackageParent}/report_tool" -p 'test_*.py' -t "${kPackageParent}" ;;
  *) usage ;;
esac
