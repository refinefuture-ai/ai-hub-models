"""The test config of one model on one board (written by hand).

benchmark/perf/configs/<model>-<board>.yaml says what is measured (board,
model, run sides and packages per cDSP count, prompt lengths, rounds, decode
tokens, how it is run and checked), what it is compared with (the
baselines) and the page's text. In refft-ai-hub-models it lives at
models/<id>/hexagon/perf/<model>-<board>.yaml. Its format (every key
required; "null" where marked optional; paths are relative to the config's
own directory):

  schema: refft.perf_config.v1
  name: qwen3-4b-board172                 # = the file name, = perf.yaml's config
  board: {name: board 172, host: root@10.10.0.172, lock: board-172}
  model: {name: Qwen3-4B-Instruct-2507, quantization: W4A16,
          context_slots: 131072}          # context_slots: null = no cap
  measure:
    decode_tokens: 12
    runner: null                          # or run_model_report.sh's board runner:
      # {kind: run_ab | rolling_ab, env: {KEY: value}, sides: '{side} {side}:tp2'}
    sweep_manifest: null                  # or the checks of a sweep manifest import:
      # {run_mode: '1 PD resident', golden_30: [ids] | null,
      #  quality_reference: <tp/results file> | null}
    cdsp:                                 # the cDSP counts tested: 1x and/or 2x
      1x:
        sides: [R172, Q4BL]               # the run sides whose rows are 1x cDSP
        package: /data/refft_pipeline_qwen3-4b-w4a16_pack
        plan:                             # groups of lengths, each its rounds
          - {group: sweep, rounds: 3, lengths: [30, 60, ...]}
          - {group: long, rounds: 3, lengths: [8192, ...]}
  baselines:                              # may be empty; table order
    - name: QNN                           # QNN | llama.cpp
      dsp: 1                              # the cDSP count it ran on: 1 or 2
      source: {url: https://..., text: QC AI Hub, ...}   # url optional
      # exactly one of:
      hub:                                # an import of a QC AI Hub perf.yaml
        perf_yaml: baselines/qualcomm-ai-hub-models-v0.68.0.perf.yaml
        device: Dragonwing IQ-9075 EVK
        runtime: GenieX - QAIRT           # GenieX - QAIRT | GenieX - llama.cpp
        compute_unit: npu
      contexts:                           # explicit values: a prefill speed or a stated TTFT
        - {context: 512, prefill_tok_s: 1396.7, decode_tok_s: 15.79}
        - {context: 512, ttft_ms: 1460, decode_tok_s: 15}
      history:                            # an archived QNN artifact (its d12 rows, one
        path: qnn_history_<...>.json      #   per prompt length) and the
        os_prefix, os_suffix, os, qairt   #   environment it must match
  mmlu: null                              # or {source, report, tool, date, missing_note}
                                          # (report: a path, relative as every path)
  page:
    output: report_<...>.html             # the page's default path (render OUT= overrides)
    table: {type: standard}               # or {type: comparison,
                                          #     statistics: best_per_metric | best_and_mean}
    chart_baseline: null | {name: QNN, label: 'QNN · 1× cDSP'}  # the charts' baseline
                                          # series: that baseline's 1x cDSP values
    title, eyebrow, section_eyebrow: text
    conditions: [html, ...]               # the table's top row, one item each
    lede: text; facts: [[key, value]]; summary: [[value, key]]; notes: [html]
      (format strings over PageFields' names, e.g. {first_tps:.2f})
    contact: {text, email}
    vision: null | {source: vision_<...>.json}

Usage:
  config = TestConfig.load(Path('models/qwen3_4b/hexagon/perf/qwen3_4b-board172.yaml'))
  config.cdsp['1x'].plan[0].lengths   # (30, 60, ...)
  config.side_counts()                # {'R172': '1x', 'R172:tp2': '2x', ...}
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import yaml

from report_tool.errors import ReportToolError
from report_tool.fields import Fields

kConfigSchema = 'refft.perf_config.v1'
# The cDSP counts a page can show, in table order, and their DSP numbers.
kCdspCounts = {'1x': 1, '2x': 2}
# The baselines a page compares with.
kBaselineNames = ('QNN', 'llama.cpp')
# The Hub runtimes a baseline may import, by the name the Hub page shows.
kHubRuntimes = {'GenieX - QAIRT': 'RUNTIME_GENIEX_QAIRT',
                'GenieX - llama.cpp': 'RUNTIME_GENIEX_LLAMACPP'}
# The board runners run_model_report.sh drives.
kRunnerKinds = ('run_ab', 'rolling_ab')
# The table types (one class each: TableLayout, ComparisonTable) and the
# comparison table's statistics.
kTableStandard = 'standard'
kTableComparison = 'comparison'
kComparisonStatistics = ('best_per_metric', 'best_and_mean')
kMmluKeys = ('source', 'report', 'tool', 'date', 'missing_note')


@dataclass(frozen=True)
class PlanGroup:
    """One group of prompt lengths measured at one round count."""
    group: str
    rounds: int
    lengths: Tuple[int, ...]


@dataclass(frozen=True)
class CdspPlan:
    """One cDSP count's run sides, package and plan."""
    count: str
    sides: Tuple[str, ...]
    package: str
    plan: Tuple[PlanGroup, ...]

    def group_of(self, n):
        """The plan group measuring prompt length @p n (None: not planned)."""
        return next((g for g in self.plan if n in g.lengths), None)


@dataclass(frozen=True)
class Runner:
    """run_model_report.sh's board runner of this config."""
    kind: str
    env: Tuple[Tuple[str, str], ...]
    sides: str


@dataclass(frozen=True)
class SweepManifestChecks:
    """The checks a sweep manifest import applies (SweepManifest)."""
    run_mode: str
    golden_30: Optional[Tuple[int, ...]]
    quality_reference: Optional[str]


@dataclass(frozen=True)
class HubImport:
    """A baseline's import of a QC AI Hub perf.yaml."""
    perf_yaml: Path
    device: str
    runtime: str
    compute_unit: str


@dataclass(frozen=True)
class QnnHistory:
    """A baseline's archived QNN artifact and the environment it must match."""
    path: Path
    os_prefix: str
    os_suffix: str
    os: str
    qairt: str


@dataclass(frozen=True)
class BaselineContext:
    """One published (or stated) baseline value at a context length: either
    a prefill speed (TTFT = context / speed) or a stated TTFT."""
    context: int
    decode_tok_s: float
    prefill_tok_s: Optional[float]
    ttft_ms: Optional[float]


@dataclass(frozen=True)
class BaselineSpec:
    """One baseline of the config: its name, cDSP count, source and values
    (a Hub import, explicit contexts or a QNN history, exactly one)."""
    name: str
    dsp: int
    source_url: Optional[str]
    source_text: str
    hub: Optional[HubImport]
    contexts: Tuple[BaselineContext, ...]
    history: Optional[QnnHistory]


@dataclass(frozen=True)
class TableType:
    """The page's comparison table: its type and (comparison) statistics."""
    type: str
    statistics: Optional[str]


@dataclass(frozen=True)
class ChartBaseline:
    """The charts' baseline series: which baseline (its 1x cDSP values) and its label."""
    name: str
    label: str


@dataclass(frozen=True)
class PageText:
    """Every word of the page that is not a measured number."""
    output: str
    table: TableType
    chart_baseline: Optional[ChartBaseline]
    title: str
    eyebrow: str
    section_eyebrow: str
    conditions: Tuple[str, ...]
    lede: str
    facts: Tuple[Tuple[str, str], ...]
    summary: Tuple[Tuple[str, str], ...]
    notes: Tuple[str, ...]
    contact_text: str
    contact_email: str
    vision_source: Optional[str]


@dataclass(frozen=True)
class TestConfig:
    """A parsed, validated test config."""
    path: Path
    name: str
    board_name: str
    board_host: str
    board_lock: str
    model_name: str
    quantization: str
    context_slots: Optional[int]
    decode_tokens: int
    runner: Optional[Runner]
    sweep_manifest: Optional[SweepManifestChecks]
    cdsp: dict
    baselines: Tuple[BaselineSpec, ...]
    mmlu: Optional[dict]
    page: PageText

    @classmethod
    def load(cls, path):
        """Reads and validates @p path; raises ReportToolError on any defect."""
        path = Path(path)
        if not path.is_file():
            raise ReportToolError(f'no test config {path}')
        top = Fields(yaml.safe_load(path.read_text()), str(path), path.resolve().parent)
        top.only(('schema', 'name', 'board', 'model', 'measure', 'baselines', 'mmlu', 'page'))
        if top.text('schema') != kConfigSchema:
            raise ReportToolError(f'{path}: schema is not {kConfigSchema}')
        name = top.text('name')
        if path.name != f'{name}.yaml':
            raise ReportToolError(f'{path}: name {name} differs from the file name')
        board, model, measure = top.child('board'), top.child('model'), top.child('measure')
        board.only(('name', 'host', 'lock'))
        model.only(('name', 'quantization', 'context_slots'))
        measure.only(('decode_tokens', 'runner', 'sweep_manifest', 'cdsp'))
        mmlu = top.optional_child('mmlu')
        if mmlu is not None:
            mmlu.only(kMmluKeys)
            if set(mmlu.raw) != set(kMmluKeys):
                raise ReportToolError(f'{mmlu.where}: needs {kMmluKeys}')
        config = cls(path=path, name=name, board_name=board.text('name'),
                     board_host=board.text('host'), board_lock=board.text('lock'),
                     model_name=model.text('name'), quantization=model.text('quantization'),
                     context_slots=(None if model.raw.get('context_slots', 0) is None
                                    else model.integer('context_slots')),
                     decode_tokens=measure.integer('decode_tokens'),
                     runner=cls._runner(measure.optional_child('runner')),
                     sweep_manifest=cls._sweep(measure.optional_child('sweep_manifest')),
                     cdsp=cls._cdsp(measure.child('cdsp')),
                     baselines=tuple(cls._baseline(b) for b in top.children('baselines')),
                     mmlu=dict(mmlu.raw) if mmlu is not None else None,
                     page=cls._page(top.child('page')))
        config._check()
        return config

    @staticmethod
    def _runner(fields):
        if fields is None:
            return None
        fields.only(('kind', 'env', 'sides'))
        kind = fields.text('kind')
        if kind not in kRunnerKinds:
            raise ReportToolError(f'{fields.where}.kind: {kind} is not one of {kRunnerKinds}')
        env = fields.child('env')
        return Runner(kind, tuple((k, str(v)) for k, v in env.raw.items()), fields.text('sides'))

    @staticmethod
    def _sweep(fields):
        if fields is None:
            return None
        fields.only(('run_mode', 'golden_30', 'quality_reference'))
        golden = fields.raw.get('golden_30')
        if golden is not None and not all(isinstance(i, int) for i in fields.items('golden_30')):
            raise ReportToolError(f'{fields.where}.golden_30: integers expected')
        quality = fields.raw.get('quality_reference')
        if 'golden_30' not in fields.raw or 'quality_reference' not in fields.raw:
            raise ReportToolError(f'{fields.where}: golden_30 and quality_reference '
                                  '(null allowed) are required')
        return SweepManifestChecks(fields.text('run_mode'),
                                   tuple(golden) if golden is not None else None,
                                   fields.text('quality_reference') if quality is not None else None)

    @staticmethod
    def _cdsp(fields):
        fields.only(tuple(kCdspCounts))
        plans = {}
        for count in kCdspCounts:
            if not fields.has(count):
                continue
            entry = fields.child(count)
            entry.only(('sides', 'package', 'plan'))
            groups = []
            for g in entry.children('plan'):
                g.only(('group', 'rounds', 'lengths'))
                lengths = g.items('lengths')
                if not lengths or not all(isinstance(n, int) and n > 0 for n in lengths):
                    raise ReportToolError(f'{g.where}.lengths: positive integers expected')
                groups.append(PlanGroup(g.text('group'), g.integer('rounds'), tuple(lengths)))
            plans[count] = CdspPlan(count, tuple(entry.texts('sides')), entry.text('package'),
                                    tuple(groups))
        if not plans:
            raise ReportToolError(f'{fields.where}: no cDSP count to test')
        return plans

    @staticmethod
    def _baseline(fields):
        fields.only(('name', 'dsp', 'source', 'hub', 'contexts', 'history'))
        name, dsp = fields.text('name'), fields.integer('dsp')
        if name not in kBaselineNames:
            raise ReportToolError(f'{fields.where}.name: {name} is not one of {kBaselineNames}')
        if dsp not in kCdspCounts.values():
            raise ReportToolError(f'{fields.where}.dsp: {dsp} is not one of '
                                  f'{tuple(kCdspCounts.values())}')
        source = fields.child('source')
        source.only(('url', 'text'))
        kinds = [k for k in ('hub', 'contexts', 'history') if fields.has(k)]
        if len(kinds) != 1:
            raise ReportToolError(f'{fields.where}: exactly one of "hub", "contexts", "history"')
        hub, contexts, history = None, (), None
        if kinds[0] == 'hub':
            h = fields.child('hub')
            h.only(('perf_yaml', 'device', 'runtime', 'compute_unit'))
            runtime = h.text('runtime')
            if runtime not in kHubRuntimes:
                raise ReportToolError(f'{h.where}.runtime: {runtime} is not one of '
                                      f'{tuple(kHubRuntimes)}')
            hub = HubImport(h.path('perf_yaml'), h.text('device'), runtime, h.text('compute_unit'))
        elif kinds[0] == 'contexts':
            contexts = tuple(TestConfig._context(c) for c in fields.children('contexts'))
        else:
            h = fields.child('history')
            h.only(('path', 'os_prefix', 'os_suffix', 'os', 'qairt'))
            history = QnnHistory(h.path('path'), h.text('os_prefix'), h.text('os_suffix'),
                                 h.text('os'), h.text('qairt'))
        return BaselineSpec(name, dsp, source.text('url') if source.has('url') else None,
                            source.text('text'), hub, contexts, history)

    @staticmethod
    def _context(fields):
        fields.only(('context', 'prefill_tok_s', 'ttft_ms', 'decode_tok_s'))
        if fields.has('prefill_tok_s') == fields.has('ttft_ms'):
            raise ReportToolError(f'{fields.where}: exactly one of "prefill_tok_s" and "ttft_ms"')
        return BaselineContext(
            fields.integer('context'), fields.number('decode_tok_s'),
            fields.number('prefill_tok_s') if fields.has('prefill_tok_s') else None,
            fields.number('ttft_ms') if fields.has('ttft_ms') else None)

    @staticmethod
    def _page(fields):
        fields.only(('output', 'table', 'chart_baseline', 'title', 'eyebrow', 'section_eyebrow', 'conditions',
                     'lede', 'facts', 'summary', 'notes', 'contact', 'vision'))
        table, contact = fields.child('table'), fields.child('contact')
        table.only(('type', 'statistics'))
        kind = table.text('type')
        if kind == kTableStandard:
            table.only(('type',))
            statistics = None
        elif kind == kTableComparison:
            statistics = table.text('statistics')
            if statistics not in kComparisonStatistics:
                raise ReportToolError(f'{table.where}.statistics: {statistics} is not one of '
                                      f'{kComparisonStatistics}')
        else:
            raise ReportToolError(f'{table.where}.type: {kind} is not '
                                  f'{kTableStandard} or {kTableComparison}')
        contact.only(('text', 'email'))
        chart = fields.optional_child('chart_baseline')
        if chart is not None:
            chart.only(('name', 'label'))
            if chart.text('name') not in kBaselineNames:
                raise ReportToolError(f'{chart.where}.name: not one of {kBaselineNames}')
        vision = fields.optional_child('vision')
        if vision is not None:
            vision.only(('source',))
            vision.path('source')
        return PageText(
            output=fields.text('output'), table=TableType(kind, statistics),
            chart_baseline=(ChartBaseline(chart.text('name'), chart.text('label'))
                            if chart is not None else None),
            title=fields.text('title'), eyebrow=fields.text('eyebrow'),
            section_eyebrow=fields.text('section_eyebrow'),
            conditions=tuple(fields.texts('conditions')),
            lede=fields.text('lede'), facts=tuple(fields.pairs('facts')),
            summary=tuple(fields.pairs('summary')), notes=tuple(fields.texts('notes')),
            contact_text=contact.text('text'), contact_email=contact.text('email'),
            vision_source=vision.text('source') if vision is not None else None)

    def _check(self):
        sides = [s for plan in self.cdsp.values() for s in plan.sides]
        if len(sides) != len(set(sides)):
            raise ReportToolError(f'{self.path}: a run side is listed under two cDSP counts')
        for plan in self.cdsp.values():
            lengths = [n for g in plan.plan for n in g.lengths]
            if len(lengths) != len(set(lengths)):
                raise ReportToolError(f'{self.path}: {plan.count} plans a length twice')
            if self.context_slots is not None and any(
                    n + self.decode_tokens > self.context_slots for n in lengths):
                raise ReportToolError(f'{self.path}: {plan.count} plans a length past '
                                      f'the {self.context_slots}-slot context')
        names = [(b.name, b.dsp) for b in self.baselines]
        if len(names) != len(set(names)):
            raise ReportToolError(f'{self.path}: a baseline is listed twice at one cDSP count')
        if sum(b.history is not None for b in self.baselines) > 1:
            raise ReportToolError(f'{self.path}: at most one QNN history baseline')

    def side_counts(self):
        """Each run side's cDSP count."""
        return {side: plan.count for plan in self.cdsp.values() for side in plan.sides}

    def sweep_group(self):
        """The plan group "sweep" (its rounds and lengths), from the first count having it."""
        group = next((g for plan in self.cdsp.values() for g in plan.plan if g.group == 'sweep'),
                     None)
        if group is None:
            raise ReportToolError(f'{self.path}: no "sweep" plan group')
        return group
