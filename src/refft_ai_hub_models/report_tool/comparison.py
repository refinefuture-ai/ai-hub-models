"""The comparison table: refft against an archived QNN history, per cDSP count.

The board-213 reports' table (the reference report of 2026-11-01 and the
pages built on it): two metric groups, TTFT and TPS, each with 1x cDSP
(refft, QNN, QNN / refft or refft / QNN) and 2x cDSP (refft, the same
ratio against QNN's 1x cDSP value); then the long-prompt rows, whose 1x TPS
of a historical decode-128 run is estimated for the page's decode as
TPS x (N + source decode / 2) / (N + decode / 2) (each cell's title says
how). Statistics: best_per_metric (the best value) or best_and_mean
("best / mean" over the rounds; the ratios too). Then, as every page: a
row whose every value is missing is dropped, then every column whose every
cell is; "–" reads "-". The test conditions are its top row, the contact
line its footer.

Usage:
  html = ComparisonTable(perf, qnn_values, 'best_per_metric', conditions, footer, 12).html()
"""

from dataclasses import dataclass, field
from html import escape
from typing import List, Optional

from report_tool.numbers import JsNumberFormat

# A value the baseline has none of (no QNN at this length / no QNN at all).
kMissing = 'N/A'
# A refft value not measured (before compaction; it then reads kNotMeasured).
kUnmeasured = '–'
kNotMeasured = '-'
kEmptyTexts = (kMissing, kUnmeasured, kNotMeasured)
kSpeedupSign = '×'
kBestAndMean = 'best_and_mean'


@dataclass
class HtmlCell:
    """One table cell: its tag, inner HTML, visible text, attributes, span."""
    tag: str
    html: str
    text: str
    attrs: str = ''
    colspan: int = 1

    @property
    def empty(self):
        return self.text in kEmptyTexts

    def render(self):
        span = f' colspan="{self.colspan}"' if self.colspan > 1 else ''
        return f'<{self.tag}{self.attrs}{span}>{self.html}</{self.tag}>'


@dataclass
class HtmlRow:
    attrs: str
    cells: List[HtmlCell] = field(default_factory=list)


class ComparisonTable:
    """The comparison table of one config's results."""

    kBmKeys = {'ttft': 'best = min · mean over the rounds', 'tps': 'best = max · mean over the rounds'}

    def __init__(self, perf, qnn, statistics, conditions, footer, decode):
        """@p qnn: {row: BaselineValue} of the QNN 1x cDSP baseline ({}: none)."""
        self.qnn, self.statistics, self.decode = qnn, statistics, decode
        self.conditions, self.footer = conditions, footer
        self.bm = statistics == kBestAndMean
        rows = {count: perf.rows(count) for count in ('1x', '2x')}
        self.ours = {r.n: r for r in rows['1x'] if r.group == 'sweep'}
        self.dual = {r.n: r for r in rows['2x'] if r.group == 'sweep'}
        self.long = {r.n: r for r in rows['1x'] if r.group != 'sweep'}
        self.long_dual = {r.n: r for r in rows['2x'] if r.group != 'sweep'}

    # --- number formats -----------------------------------------------------

    @staticmethod
    def ms(v):
        return JsNumberFormat.grouped(v, 1) + ' ms'

    @staticmethod
    def tps(v):
        return JsNumberFormat.fixed(v, 2)

    @staticmethod
    def pair_html(best, mean):
        return (f'<span class="bm"><span class="bm-b" title="best">{best}</span>'
                f'<span class="bm-s"> / </span><span class="bm-m" title="mean">{mean}</span></span>')

    def pair(self, cls, best, mean, attrs=''):
        return HtmlCell('td', self.pair_html(best, mean), f'{best} / {mean}',
                        f' class="{cls}"{attrs}')

    @staticmethod
    def text(cls, value, attrs=''):
        klass = f' class="{cls}"' if cls else ''
        return HtmlCell('td', escape(value, quote=False), value, klass + attrs)

    def ratio(self, r, cls='r', attrs=''):
        return self.text(cls + (' lose' if r < 1 else ''), JsNumberFormat.fixed(r, 3) + kSpeedupSign,
                         attrs)

    def ratio_pair(self, best, mean):
        return self.pair('r' + (' lose' if best < 1 else ''),
                         JsNumberFormat.fixed(best, 3) + kSpeedupSign,
                         JsNumberFormat.fixed(mean, 3) + kSpeedupSign)

    # --- cells ----------------------------------------------------------------

    def several(self, r):
        return r is not None and r.runs > 1

    def ttft_cell(self, cls, r, several):
        if self.bm and several:
            return self.pair(cls, JsNumberFormat.grouped(r.ttft.best, 1),
                             JsNumberFormat.grouped(r.ttft.mean, 1) + ' ms')
        return self.text(cls, self.ms(r.ttft.best))

    def tps_cell(self, cls, r, several, value, attrs=''):
        if self.bm and several:
            return self.pair(cls, self.tps(r.tps.best), self.tps(r.tps.mean), attrs)
        return self.text(cls, self.tps(value), attrs)

    def main_row(self, n):
        """A sweep length's row; without a 1x value (a TP-only sweep) its
        1x cells read "-" and its 1x ratios have no value."""
        o, q, t2 = self.ours.get(n), self.qnn.get(n), self.dual.get(n)
        def cell(r):
            return self.text('', kMissing) if r is None else self.ratio(r)
        def gain(r, metric):
            if r is None:
                return self.text('x2', kUnmeasured if q else kMissing)
            return self.ratio(r, 'r x2', f' data-metric="{metric}"')
        tr = q.ttft_ms / o.ttft.best if q and o else None
        pr = o.tps.best / q.tps if q and o else None
        several = self.bm and self.several(o)
        ttft_ratio = (self.ratio_pair(q.ttft_ms / o.ttft.best, q.ttft_ms / o.ttft.mean)
                      if q and several else cell(tr))
        tps_ratio = (self.ratio_pair(o.tps.best / q.tps, o.tps.mean / q.tps)
                     if q and several else cell(pr))
        dual_ttft = (self.ttft_cell('dual sep2 x2', t2, self.several(t2)) if t2
                     else self.text('dual sep2 x2', kUnmeasured))
        dual_tps = (self.tps_cell('dual sep2 x2', t2, self.several(t2), t2.tps.best) if t2
                    else self.text('dual sep2 x2', kUnmeasured))
        cells = [
            self.text('', str(n)),
            (self.ttft_cell('ours sep', o, self.several(o)) if o
             else self.text('ours sep', kNotMeasured)),
            self.text('genie', self.ms(q.ttft_ms) if q else kMissing), ttft_ratio, dual_ttft,
            gain(q.ttft_ms / t2.ttft.best if q and t2 else None, 'dual-ttft-speedup'),
            (self.tps_cell('ours sep', o, self.several(o), o.tps.best) if o
             else self.text('ours sep', kNotMeasured)),
            self.text('genie', self.tps(q.tps) if q else kMissing), tps_ratio, dual_tps,
            gain(t2.tps.best / q.tps if q and t2 else None, 'dual-tps-speedup')]
        return HtmlRow('', cells)

    def source_title(self, r):
        """The 1x long cells' title: how the value was measured (and estimated)."""
        if r is None:
            return 'Not measured'
        if r.context is None:
            from report_tool.errors import ReportToolError
            raise ReportToolError(f'long row {r.n}: no recorded context')
        half = self.decode // 2
        estimated = r.decode_tokens != self.decode
        return (f'TTFT measured with {r.decode_tokens} decode tokens and context {r.context}. '
                f'Source TPS={JsNumberFormat.fixed(r.tps.best, 6)}.'
                + (f' TPS{self.decode}=source TPS×(N+source decode/2)/(N+{half}), assuming time '
                   'proportional to mean KV length; fixed compute/paging costs omitted. Actual '
                   'uplift may be smaller or absent.' if estimated
                   else f' Measured decode-{self.decode} TPS; no scaling.')
                + (' Timing from the recorded diagnostic run; see original validation.'
                   if not r.accepted else ''))

    def projected_tps(self, r):
        """A long row's TPS at the page's decode (its own when measured at it)."""
        return r.tps.best * (r.n + r.decode_tokens / 2) / (r.n + self.decode / 2)

    def long_row(self, n):
        r, t2 = self.long.get(n), self.long_dual.get(n)
        source_decode = r.decode_tokens if r else self.decode
        title = f' title="{escape(self.source_title(r))}"'
        def several(row):
            return self.several(row) and row.decode_tokens == self.decode
        estimated = 'true' if r is not None and source_decode != self.decode else 'false'
        ttft = (self.ttft_cell('ours sep', r, several(r)) if r
                else self.text('ours sep', kUnmeasured))
        ttft.attrs += title
        tps_attrs = f' data-metric="long-tps" data-estimated="{estimated}"' + title
        tps = (self.tps_cell('ours sep', r, several(r), self.projected_tps(r), tps_attrs) if r
               else self.text('ours sep', kUnmeasured, tps_attrs))
        dual_attrs = ' data-metric="long-dual-tps"'
        cells = [
            self.text('', str(n)), ttft, self.text('genie', kMissing), self.text('', kMissing),
            (self.ttft_cell('dual sep2 x2', t2, several(t2)) if t2
             else self.text('dual sep2 x2', kUnmeasured)),
            self.text('x2', kMissing), tps, self.text('genie', kMissing), self.text('', kMissing),
            (self.tps_cell('dual sep2 x2', t2, several(t2), t2.tps.best, dual_attrs) if t2
             else self.text('dual sep2 x2', kUnmeasured, dual_attrs)),
            self.text('x2', kMissing)]
        attrs = (f' class="long-appendix" data-prefill="{n}" data-source-decode="{source_decode}"'
                 + (' data-accepted="false"' if r is not None and not r.accepted else '')
                 + (' data-measured="false"' if r is None else ''))
        return HtmlRow(attrs, cells)

    # --- header -------------------------------------------------------------

    def header(self):
        bm_head = '<span class="bm-head">best / mean</span>' if self.bm else ''
        def key(metric):
            return f'<span class="bm-key">{self.kBmKeys[metric]}</span>' if self.bm else ''
        def th(html, text, attrs='', colspan=1):
            return HtmlCell('th', html, text, attrs, colspan)
        items = ''.join(f'<div class="condition-item">{c}</div>' for c in self.conditions)
        bm_text = 'best / mean' if self.bm else ''
        ttft_title = 'TTFT (prefill tokens to the first token)'
        tps_title = f'TPS (decode = {self.decode} tokens)'
        labels = [('prefill', ''), ('refft', ' class="sep"'), ('QNN', ''), ('QNN / refft', ''),
                  ('refft', ' class="sep2 x2"'),
                  ('QNN / refft', ' class="x2" title="QNN 1× cDSP TTFT / refft 2× cDSP TTFT"'),
                  ('refft', ' class="sep"'), ('QNN', ''), ('refft / QNN', ''),
                  ('refft', ' class="sep2 x2"'),
                  ('refft / QNN', ' class="x2" title="refft 2× cDSP TPS / QNN 1× cDSP TPS"')]
        last = [th(label + (bm_head if label == 'refft' else ''),
                   label + (bm_text if label == 'refft' else ''), attrs)
                for label, attrs in labels]
        return [
            HtmlRow(' class="group sub conditions-row"', [
                th('', ''), th(f'<div class="condition-grid">{items}</div>', 'conditions',
                               ' class="sep same-environment" scope="colgroup"', 10)]),
            HtmlRow(' class="group"', [
                th('', ''), th(ttft_title + key('ttft'), ttft_title, ' class="sep"', 5),
                th(tps_title + key('tps'), tps_title, ' class="sep"', 5)]),
            HtmlRow(' class="group sub dsp-groups"', [
                th('', ''), th('1× cDSP', '1× cDSP', ' class="sep" scope="colgroup"', 3),
                th('2× cDSP', '2× cDSP', ' class="sep2 x2" scope="colgroup"', 2),
                th('1× cDSP', '1× cDSP', ' class="sep" scope="colgroup"', 3),
                th('2× cDSP', '2× cDSP', ' class="sep2 x2" scope="colgroup"', 2)]),
            HtmlRow('', last)]

    # --- the table ----------------------------------------------------------

    def body(self):
        rows = [self.main_row(n) for n in sorted(set(self.ours) | set(self.dual))]
        rows += [self.long_row(n) for n in sorted(set(self.long) | set(self.long_dual))]
        return rows

    @staticmethod
    def compact(head, body):
        """Drops the all-empty rows, then the all-empty columns (the header
        spans shrink with them); "–" then reads "-"."""
        body = [r for r in body if not all(c.empty for c in r.cells[1:])]
        width = len(body[0].cells) if body else 0
        drop = [col for col in range(1, width) if all(r.cells[col].empty for r in body)]
        for col in reversed(drop):
            for r in body:
                del r.cells[col]
            for h in head:
                start = 0
                for i, cell in enumerate(h.cells):
                    if col < start + cell.colspan:
                        if cell.colspan > 1:
                            cell.colspan -= 1
                        else:
                            del h.cells[i]
                        break
                    start += cell.colspan
        for r in body:
            for c in r.cells:
                if c.text == kUnmeasured:
                    c.text = c.html = kNotMeasured
        return head, body

    def html(self):
        head, body = self.compact(self.header(), self.body())
        width = sum(c.colspan for c in body[0].cells) if body else 1
        def rows(items):
            return ''.join(f'<tr{r.attrs}>' + ''.join(c.render() for c in r.cells) + '</tr>'
                           for r in items)
        return (f'<table id="t12" class="comparison"><thead>{rows(head)}</thead>'
                f'<tbody>{rows(body)}</tbody>{self.footer.row(width)}</table>')
