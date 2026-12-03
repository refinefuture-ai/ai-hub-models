"""report_tool's command line (run through report_tool.sh; see its header).

  import <config.yaml> <lane perf.yaml>   the refft lane's results into the
                                          package's perf/runs/ and perf.yaml
  render <config.yaml> [OUT=<page.html>]  the page from the package's perf.yaml

Usage:
  python3 -m report_tool render models/qwen3_4b/hexagon/perf/qwen3_4b-board172.yaml OUT=/tmp/p.html
"""

import dataclasses
from pathlib import Path
import sys

from report_tool.config import TestConfig
from report_tool.errors import ReportToolError
from report_tool.hub_perf import HubPerfReader, LaneRecords, PerfYamlBuilder
from report_tool.page import PageRenderer
from report_tool.perf_results import PerfResults


class CommandLine:
    """Positionals and KEY=VALUE options of one command."""

    kCommands = {'import': (), 'render': ('OUT',)}
    kPositionals = {'import': 2, 'render': 1}

    def __init__(self, argv):
        if not argv or argv[0] not in self.kCommands:
            raise ReportToolError(f'usage: {" | ".join(self.kCommands)} ... (see report_tool.sh)')
        self.command = argv[0]
        self.positional = [a for a in argv[1:] if '=' not in a]
        self.options = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
        unknown = sorted(set(self.options) - set(self.kCommands[self.command]))
        if unknown or len(self.positional) != self.kPositionals[self.command]:
            raise ReportToolError(f'{self.command}: wrong arguments (see report_tool.sh)')

    def run(self):
        config = TestConfig.load(self.positional[0])
        if self.command == 'import':
            lane = Path(self.positional[1])
            # The lane results belong to the lane's copy of this config (its
            # name in the refft repository); they are filed under this one.
            perf = dataclasses.replace(PerfResults.load(lane), config=config.name)
            for path in LaneRecords(config).write(perf, f'refft lane results {lane.name}'):
                print(path.resolve())
            print(PerfYamlBuilder(config).rebuild().resolve())
            return
        out = Path(self.options.get('OUT') or config.path.resolve().parent / config.page.output)
        out.write_text(PageRenderer(config, HubPerfReader(config).perf()).html())
        print(out.resolve())


def main():
    try:
        CommandLine(sys.argv[1:]).run()
    except ReportToolError as error:
        print(f'[report_tool] {error}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
