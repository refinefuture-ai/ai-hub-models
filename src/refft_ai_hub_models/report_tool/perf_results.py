"""Measured results: the rows the report shows, and the refft lane's results file.

PerfResults is what a page renders: per cDSP count, per prompt length, best /
mean TTFT and TPS and the runs, plus provenance. In refft-ai-hub-models it
comes from a model's hexagon/perf.yaml (hub_perf.HubPerfReader); the refft
lane's own results file (refft.perf_results.v1, written by the lane's
report_tool) is read here so `report_tool.sh import` can convert it.
The lane file's format:Its format:

  schema: refft.perf_results.v1
  config: qwen3-4b-board172            # the test config's name
  decode_tokens: 12
  provenance:
    commit: e98cb5d42                  # the refft commit measured
    date: '2026-12-01'                 # the measurement date
    writer: report_tool import         # what wrote this file
    sources:                           # the raw runs, each a CSV and its log
      - {csv: benchmark/results/ab_<...>.csv, sha256: <hex>, sides: [R172, R172:tp2]}
    boot_ids: {sweep: [<boot>, ...], long: [...]}   # per plan group, as recorded
    platform: null | {board, soc, soc_id, kernel, os, ...}  # the board read at the run
    manifest: null | {path: <sweep manifest>, sha256: <hex>} # a sweep manifest import's
  results:
    1x:                                # per cDSP count, per prompt length
      - n: 30
        group: sweep
        runs: 3
        ttft_ms: {best: 48.26, mean: 48.51}   # best = min over the runs
        tps: {best: 23.66, mean: 23.60}       # best = max over the runs
        decode_tokens: 12                     # the run's generated tokens (a historical
                                              # long row may be 128)
        context: null                         # the run's KV slots, when recorded
        accepted: true                        # false: a measured run that failed its
                                              # correctness acceptance (shown for timing)

Usage:
  perf = PerfResults.load(Path('benchmark/perf/results/qwen3-4b-board172.perf.yaml'))
  perf.rows('1x')[0].ttft.best
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from report_tool.config import kCdspCounts
from report_tool.errors import ReportToolError
from report_tool.fields import Fields

kPerfSchema = 'refft.perf_results.v1'


@dataclass(frozen=True)
class Stat:
    """A metric over the runs of one length: its best and its mean."""
    best: float
    mean: float


@dataclass(frozen=True)
class LengthResult:
    """One prompt length at one cDSP count."""
    n: int
    group: str
    runs: int
    ttft: Stat
    tps: Stat
    decode_tokens: int
    context: Optional[int]
    accepted: bool


@dataclass(frozen=True)
class Source:
    """One raw run file the results came from."""
    csv: str
    sha256: str
    sides: Tuple[str, ...]


@dataclass
class PerfResults:
    """A perf.yaml's content."""
    config: str
    decode_tokens: int
    commit: str
    date: str
    writer: str
    sources: List[Source]
    boot_ids: Dict[str, List[str]]
    platform: Optional[dict] = None
    manifest: Optional[dict] = None
    results: Dict[str, List[LengthResult]] = field(default_factory=dict)

    def rows(self, count):
        """The results of cDSP count @p count, by length (empty: not measured)."""
        return sorted(self.results.get(count, []), key=lambda r: r.n)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.is_file():
            raise ReportToolError(f'no perf results {path}')
        top = Fields(yaml.safe_load(path.read_text()), str(path))
        top.only(('schema', 'config', 'decode_tokens', 'provenance', 'results'))
        if top.text('schema') != kPerfSchema:
            raise ReportToolError(f'{path}: schema is not {kPerfSchema}')
        prov = top.child('provenance')
        prov.only(('commit', 'date', 'writer', 'sources', 'boot_ids', 'platform', 'manifest'))
        sources = []
        for s in prov.children('sources'):
            s.only(('csv', 'sha256', 'sides'))
            sources.append(Source(s.text('csv'), s.text('sha256'), tuple(s.texts('sides'))))
        boots = prov.child('boot_ids')
        results_fields = top.child('results')
        results_fields.only(tuple(kCdspCounts))
        results = {}
        for count in kCdspCounts:
            if results_fields.has(count):
                results[count] = [cls._row(r) for r in results_fields.children(count)]
        perf = cls(config=top.text('config'), decode_tokens=top.integer('decode_tokens'),
                   commit=prov.text('commit'), date=str(prov.text('date')),
                   writer=prov.text('writer'), sources=sources,
                   boot_ids={g: boots.texts(g) for g in boots.raw},
                   platform=cls._optional(prov, 'platform'),
                   manifest=cls._optional(prov, 'manifest'),
                   results=results)
        perf.check(str(path))
        return perf

    @staticmethod
    def _optional(fields, key):
        child = fields.optional_child(key)
        return None if child is None else dict(child.raw)

    @staticmethod
    def _row(fields):
        fields.only(('n', 'group', 'runs', 'ttft_ms', 'tps', 'decode_tokens', 'context',
                     'accepted'))
        if not isinstance(fields.raw.get('accepted'), bool):
            raise ReportToolError(f'{fields.where}.accepted: true or false')
        context = fields.raw.get('context', 0)
        def stat(key):
            s = fields.child(key)
            s.only(('best', 'mean'))
            return Stat(s.number('best'), s.number('mean'))
        return LengthResult(fields.integer('n'), fields.text('group'), fields.integer('runs'),
                            stat('ttft_ms'), stat('tps'), fields.integer('decode_tokens'),
                            None if context is None else fields.integer('context'),
                            fields.raw['accepted'])

    def check(self, where):
        """Every value positive, each length once per count, best within the runs."""
        for count, rows in self.results.items():
            lengths = [r.n for r in rows]
            if len(lengths) != len(set(lengths)):
                raise ReportToolError(f'{where}: {count} lists a length twice')
            for r in rows:
                if (r.runs <= 0 or min(r.ttft.best, r.ttft.mean, r.tps.best, r.tps.mean) <= 0
                        or r.ttft.best > r.ttft.mean or r.tps.best < r.tps.mean):
                    raise ReportToolError(f'{where}: {count} {r.n}: invalid statistics')

    def check_against(self, config):
        """The results belong to @p config: its name, decode, counts and lengths."""
        where = f'perf results of {self.config}'
        if self.config != config.name or self.decode_tokens != config.decode_tokens:
            raise ReportToolError(f'{where}: not config {config.name} at decode '
                                  f'{config.decode_tokens}')
        for count, rows in self.results.items():
            plan = config.cdsp.get(count)
            if plan is None:
                raise ReportToolError(f'{where}: {count} is not a tested cDSP count')
            for r in rows:
                group = plan.group_of(r.n)
                if group is None or group.group != r.group:
                    raise ReportToolError(f'{where}: {count} {r.n} is not in plan group {r.group}')
