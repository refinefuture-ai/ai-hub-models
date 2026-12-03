"""The standard comparison table's layout: which columns, rows and cells.

The rules (the user's rulings of 2026-12-01 / 12-02):
  - rows: every measured prompt length; a row whose every value is "-" is
    dropped, then every column whose every cell is "-";
  - two metrics, TTFT (ms, lower is better) and TPS (tok/s, higher is
    better); in each, per cDSP count (1x, 2x): each baseline with a value
    at that count, refft (when measured at that count), one Speedup per
    baseline at the SAME count (never a 2x against a 1x), and for TTFT
    refft's Prefilling Speed (length / TTFT);
  - a refft value reads best (mean); a speedup uses the best values
    (baseline / refft for TTFT, refft / baseline for TPS), 3 decimals and x.

TableLayout computes the table as a TableModel of plain cells (texts and
roles); TableHtml (page.py) writes it.

Usage:
  model = TableLayout(perf, [('QNN', '1x', {512: BaselineValue(...)})]).model()
  model.columns, model.rows   # after the empty rows and columns are dropped
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from report_tool.config import kCdspCounts
from report_tool.numbers import JsNumberFormat

kMsPerSecond = 1000.0
# The text of a cell without a value.
kEmpty = '-'
# The decimals of each kind of number.
kTtftDigits = 1
kTpsDigits = 2
kSpeedupDigits = 3
kPrefillSpeedDigits = 1
kSpeedupSign = '×'


@dataclass(frozen=True)
class Metric:
    """One metric group of the table."""
    key: str           # 'ttft' | 'tps'
    title: str         # e.g. 'TTFT'
    unit: str          # e.g. 'ms'
    arrow: str         # '↓' lower is better, '↑' higher is better


kTtft = Metric('ttft', 'TTFT', 'ms', '↓')
kTps = Metric('tps', 'TPS', 'tok/s', '↑')
kMetrics = (kTtft, kTps)


@dataclass(frozen=True)
class Cell:
    """One body cell: its best text and optional mean text (both None: "-")."""
    role: str                      # 'baseline' | 'refft' | 'speedup' | 'speed'
    best: Optional[str] = None
    mean: Optional[str] = None
    lose: bool = False             # a speedup below 1

    @property
    def empty(self):
        return self.best is None


@dataclass(frozen=True)
class Column:
    """One column: its metric, cDSP count, role, label and note."""
    metric: Metric
    count: str
    role: str
    label: str
    note: Optional[str]
    cell: Callable[[int], Cell]


@dataclass
class TableModel:
    """The table after compaction: columns and (length, cells) rows."""
    columns: List[Column]
    rows: List[Tuple[int, List[Cell]]]


class TableLayout:
    """Builds the standard table of one config's results."""

    kRefft = 'refft'
    kSpeedup = 'Speedup'
    kPrefillSpeed = 'Prefilling Speed'
    kPrefillSpeedNote = 'tok/s ↑'

    def __init__(self, perf, baselines):
        """@p perf: PerfResults; @p baselines: [(name, count, {row: BaselineValue})]
        in table order."""
        self.refft = {count: {r.n: r for r in perf.rows(count)} for count in kCdspCounts}
        self.baselines = baselines

    def lengths(self):
        return sorted({n for rows in self.refft.values() for n in rows})

    # --- cells -------------------------------------------------------------

    @staticmethod
    def _format(metric, value):
        return (JsNumberFormat.grouped(value, kTtftDigits) if metric is kTtft
                else JsNumberFormat.fixed(value, kTpsDigits))

    def _refft_cell(self, metric, count, n):
        r = self.refft[count].get(n)
        if r is None:
            return Cell(self.kRefft)
        stat = getattr(r, metric.key)
        return Cell(self.kRefft, self._format(metric, stat.best),
                    self._format(metric, stat.mean) if r.runs > 1 else None)

    def _baseline_cell(self, metric, values, n):
        v = values.get(n)
        if v is None:
            return Cell('baseline')
        return Cell('baseline', self._format(metric, v.ttft_ms if metric is kTtft else v.tps))

    def _speedup_cell(self, metric, count, values, n):
        r, v = self.refft[count].get(n), values.get(n)
        if r is None or v is None:
            return Cell('speedup')
        ratio = v.ttft_ms / r.ttft.best if metric is kTtft else r.tps.best / v.tps
        return Cell('speedup', JsNumberFormat.fixed(ratio, kSpeedupDigits) + kSpeedupSign,
                    lose=ratio < 1)

    def _speed_cell(self, count, n):
        r = self.refft[count].get(n)
        if r is None:
            return Cell('speed')
        def speed(ttft):
            return JsNumberFormat.fixed(n / (ttft / kMsPerSecond), kPrefillSpeedDigits)
        return Cell('speed', speed(r.ttft.best), speed(r.ttft.mean) if r.runs > 1 else None)

    # --- columns -----------------------------------------------------------

    def columns(self):
        columns = []
        for metric in kMetrics:
            for count in kCdspCounts:
                here = [(name, values) for name, c, values in self.baselines if c == count]
                for name, values in here:
                    columns.append(Column(metric, count, 'baseline', name, None,
                                          lambda n, m=metric, v=values: self._baseline_cell(m, v, n)))
                if not self.refft[count]:
                    continue
                columns.append(Column(metric, count, 'refft', self.kRefft, None,
                                      lambda n, m=metric, c=count: self._refft_cell(m, c, n)))
                for name, values in here:
                    note = (f'{name} / {self.kRefft}' if metric is kTtft
                            else f'{self.kRefft} / {name}')
                    columns.append(Column(metric, count, 'speedup', self.kSpeedup, note,
                                          lambda n, m=metric, c=count, v=values:
                                          self._speedup_cell(m, c, v, n)))
                if metric is kTtft:
                    columns.append(Column(metric, count, 'speed', self.kPrefillSpeed,
                                          self.kPrefillSpeedNote,
                                          lambda n, c=count: self._speed_cell(c, n)))
        return columns

    def model(self):
        """The compacted table: rows with a value, then columns with a value."""
        columns = self.columns()
        rows = [(n, [c.cell(n) for c in columns]) for n in self.lengths()]
        rows = [(n, cells) for n, cells in rows if not all(c.empty for c in cells)]
        keep = [i for i in range(len(columns)) if not all(cells[i].empty for _, cells in rows)]
        return TableModel([columns[i] for i in keep],
                          [(n, [cells[i] for i in keep]) for n, cells in rows])
