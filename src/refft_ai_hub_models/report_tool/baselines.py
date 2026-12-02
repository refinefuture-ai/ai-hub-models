"""The published baselines, placed on the report's rows.

HubPerfYaml reads a QC AI Hub perf.yaml (qualcomm/ai-hub-models, vendored
unchanged under benchmark/perf/hub/) and returns one model/device/runtime's
published contexts. BaselineRowMapper puts each baseline context on exactly
one report row: the largest report length <= the context (512 -> 512,
4096 -> 3967); every other row has no value. A published value's TTFT is
context / prefill speed x 1000 ms, its TPS the published decode speed; a
stated value (contexts[].ttft_ms) gives its TTFT itself.

QnnHistoryRows reads an archived QNN artifact (qnn_history_*.json):
its d12 rows, one stated TTFT / TPS per prompt length. BaselineSource picks
a baseline's reader.

Usage:
  contexts = BaselineSource.contexts(spec)    # hub, explicit or history
  values = BaselineRowMapper(report_lengths).map(spec, contexts)
  values[3967].ttft_ms   # 4096 / 947.87 x 1000
"""

import bisect
from dataclasses import dataclass
import json

import yaml

from report_tool.config import BaselineContext, kHubRuntimes
from report_tool.errors import ReportToolError
from report_tool.fields import Fields

kMsPerSecond = 1000.0


@dataclass(frozen=True)
class BaselineValue:
    """One baseline's value on one report row."""
    row: int
    context: int
    ttft_ms: float
    tps: float


class HubPerfYaml:
    """One model/device/runtime/compute unit's contexts of a Hub perf.yaml."""

    def __init__(self, hub):
        self.hub = hub

    def contexts(self):
        top = Fields(yaml.safe_load(self.hub.perf_yaml.read_text()), str(self.hub.perf_yaml))
        runtime = kHubRuntimes[self.hub.runtime]
        entries = [e for e in top.children('performance_metrics')
                   if e.raw.get('device') == self.hub.device and e.raw.get('runtime') == runtime]
        if len(entries) != 1:
            raise ReportToolError(f'{self.hub.perf_yaml}: {len(entries)} entries of '
                                  f'{self.hub.device} / {runtime}, expected one')
        contexts = []
        for m in entries[0].children('llm_metrics'):
            if m.text('desired_compute_unit') != self.hub.compute_unit:
                continue
            contexts.append(BaselineContext(m.integer('context_length'),
                                            m.number('tokens_per_second'),
                                            m.number('prefill_tokens_per_second'), None))
        if not contexts:
            raise ReportToolError(f'{self.hub.perf_yaml}: no {self.hub.compute_unit} metrics')
        return tuple(sorted(contexts, key=lambda c: c.context))


class QnnHistoryRows:
    """An archived QNN artifact's d12 rows as stated contexts (TTFT and TPS
    per prompt length)."""

    def __init__(self, history):
        self.path = history.path

    def raw(self):
        """The history file's content."""
        if not self.path.is_file():
            raise ReportToolError(f'no QNN history {self.path}')
        return json.loads(self.path.read_text())

    def contexts(self):
        return tuple(BaselineContext(int(r['n']), float(r['tps']), None, float(r['ttft']))
                     for r in self.raw()['d12'])


class BaselineSource:
    """A baseline's contexts, whichever its kind (Hub, explicit, history)."""

    @staticmethod
    def contexts(spec):
        if spec.hub is not None:
            return HubPerfYaml(spec.hub).contexts()
        if spec.history is not None:
            return QnnHistoryRows(spec.history).contexts()
        return spec.contexts


class BaselineRowMapper:
    """Places baseline contexts on the report's rows (prompt lengths)."""

    def __init__(self, lengths):
        self.lengths = sorted(lengths)

    def row_of(self, context):
        """The largest report length <= @p context."""
        index = bisect.bisect_right(self.lengths, context)
        if index == 0:
            raise ReportToolError(f'baseline context {context} is below every report length')
        return self.lengths[index - 1]

    def map(self, name, contexts):
        """{row: BaselineValue} of one baseline's @p contexts."""
        values = {}
        for c in contexts:
            row = self.row_of(c.context)
            if row in values:
                raise ReportToolError(f'{name}: contexts {values[row].context} and {c.context} '
                                      f'both fall on row {row}')
            ttft = (c.ttft_ms if c.ttft_ms is not None
                    else c.context / c.prefill_tok_s * kMsPerSecond)
            values[row] = BaselineValue(row, c.context, ttft, c.decode_tok_s)
        return values
