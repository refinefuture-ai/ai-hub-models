"""The report page: the config's text, the charts, the table, the vision section.

PageFields   the measured names the config's text may format, e.g.
             "{first_tps:.2f} tok/s" (PageFields.kNames lists them)
TableHtml    writes a TableModel as the standard table's HTML: the conditions
             as its top row, the three-level header with the shared Prefill
             cell, the values, the contact line as its footer
ContactFooter  the contact footer row of any other table of the page (the
             vision tables)
ChartData    the TTFT / TPS charts' series (drawn by the page's script)
PageRenderer fills benchmark/report/templates/report_page.html

Usage:
  html = PageRenderer(config, perf).html()
  Path(out).write_text(html)
"""

from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re

from report_tool.baselines import BaselineRowMapper, BaselineSource
from report_tool.comparison import ComparisonTable
from report_tool.mmlu import MmluResult
from report_tool.config import kCdspCounts, kTableComparison
from report_tool.errors import ReportToolError
from report_tool.numbers import JsNumberFormat
from report_tool.table import TableLayout, kEmpty
from report_tool.vision_tables import VisionTables

kTemplate = Path(__file__).resolve().parent / 'templates/report_page.html'
# The plan group whose lengths the page's summary numbers describe.
kSweepGroup = 'sweep'
# The cDSP count's label in the header and the charts (1x -> "1× cDSP").
kCountLabels = {count: f'{dsp}× cDSP' for count, dsp in kCdspCounts.items()}
# The baseline the comparison table and the text's QNN names compare with.
kQnnOneCdsp = ('QNN', '1x')


class PageFields:
    """The format names of the config's text, from the perf results.

    Names: code_ref, date (provenance); boots (the sweep's boot ids, comma
    separated, as recorded), boots_all (every plan group's, sorted);
    n_measured and lengths (the sweep's measured lengths: their count, and
    comma separated); first_n / first_ttft / first_tps and last_n /
    last_ttft / last_tps (the sweep's shortest / longest length, best
    values); ttft_128 (best TTFT at 128); tp_vs_single_last (2x / 1x best
    TPS at the sweep's longest length); against the QNN 1x cDSP baseline:
    tps_wins, ttft_wins (lengths refft is faster at), n_compared (lengths
    with a QNN value), ttft_ratio_128 (QNN / refft TTFT at 128); platform
    (the board's platform read, e.g. {platform[kernel]}) and
    kernel_release; mmlu_fact and mmlu_note (the config's mmlu block).
    The sweep is the plan group "sweep" of the lowest measured cDSP count;
    a name exists only when its inputs do.
    """

    kNames = ('code_ref', 'date', 'boots', 'boots_all', 'n_measured', 'lengths', 'first_n',
              'first_ttft', 'first_tps', 'last_n', 'last_ttft', 'last_tps', 'ttft_128',
              'tp_vs_single_last', 'tps_wins', 'ttft_wins', 'n_compared', 'ttft_ratio_128',
              'platform', 'kernel_release', 'mmlu_fact', 'mmlu_note')
    kLength128 = 128

    def __init__(self, perf, qnn=None, mmlu=None, base=None):
        """@p qnn: {row: BaselineValue} of the QNN 1x cDSP baseline (None:
        none); @p mmlu: the config's mmlu block (None: none); @p base: the
        directory its report path is relative to."""
        self.perf, self.qnn, self.mmlu, self.base = perf, qnn or {}, mmlu, base

    def sweep(self, count):
        return [r for r in self.perf.rows(count) if r.group == kSweepGroup]

    def values(self):
        counts = [c for c in kCdspCounts if self.sweep(c)]
        if not counts:
            raise ReportToolError(f'{self.perf.config}: no "{kSweepGroup}" results')
        rows = self.sweep(counts[0])
        first, last = rows[0], rows[-1]
        values = dict(code_ref=self.perf.commit, date=self.perf.date,
                      boots=', '.join(self.perf.boot_ids.get(kSweepGroup, [])),
                      boots_all=', '.join(sorted({b for boots in self.perf.boot_ids.values()
                                                  for b in boots})),
                      n_measured=len(rows), lengths=', '.join(str(r.n) for r in rows),
                      first_n=first.n, first_ttft=first.ttft.best,
                      first_tps=first.tps.best, last_n=last.n, last_ttft=last.ttft.best,
                      last_tps=last.tps.best)
        by_n = {r.n: r for r in rows}
        if self.kLength128 in by_n:
            values['ttft_128'] = by_n[self.kLength128].ttft.best
            if self.kLength128 in self.qnn:
                values['ttft_ratio_128'] = (self.qnn[self.kLength128].ttft_ms
                                            / by_n[self.kLength128].ttft.best)
        if len(counts) == len(kCdspCounts):
            values['tp_vs_single_last'] = self.sweep(counts[1])[-1].tps.best / last.tps.best
        compared = [r for r in rows if r.n in self.qnn]
        values.update(tps_wins=sum(r.tps.best > self.qnn[r.n].tps for r in compared),
                      ttft_wins=sum(r.ttft.best < self.qnn[r.n].ttft_ms for r in compared),
                      n_compared=len(compared))
        if self.perf.platform is not None:
            values['platform'] = self.perf.platform
            values['kernel_release'] = self.perf.platform['kernel'].split('-')[0]
        if self.mmlu is not None:
            result = MmluResult(self.base, self.mmlu)
            values.update(mmlu_fact=result.fact(), mmlu_note=result.note())
        return values

    def fill(self, text):
        try:
            return text.format_map(self.values())
        except (KeyError, ValueError, IndexError) as error:
            raise ReportToolError(f'page text {text[:60]!r}...: {error!r} '
                                  f'(names: {", ".join(self.kNames)})') from None


class ContactFooter:
    """The contact line as a table's last row: one centred cell over every column."""

    class _Width(HTMLParser):
        """The column count of a table: the cells (with colspans) of its first row."""

        def __init__(self):
            super().__init__()
            self.width, self.rows = 0, 0

        def handle_starttag(self, tag, attrs):
            if tag == 'tr':
                self.rows += 1
            elif tag in ('td', 'th') and self.rows == 1:
                self.width += int(dict(attrs).get('colspan') or 1)

    def __init__(self, text, email):
        self.text, self.email = text, email

    def row(self, width):
        email = escape(self.email)
        return (f'<tfoot><tr class="contact-row"><td colspan="{width}">'
                f'{escape(self.text, quote=False)}, Email: '
                f'<a href="mailto:{email}">{email}</a></td></tr></tfoot>')

    def attach(self, html):
        """@p html with the footer appended to each of its tables."""
        def footer(match):
            parser = self._Width()
            parser.feed(match.group(0))
            return match.group(0)[:-len('</table>')] + self.row(parser.width) + '</table>'
        return re.sub(r'<table\b.*?</table>', footer, html, flags=re.S)


class TableHtml:
    """The standard table's HTML of one TableModel."""

    # A body cell's classes by role.
    kRoleClasses = {'baseline': 'baseline', 'refft': 'refft', 'speedup': 'speedup',
                    'speed': 'speed'}

    def __init__(self, model, conditions, footer):
        self.model, self.conditions, self.footer = model, conditions, footer

    @staticmethod
    def paren(text):
        return f'<span class="paren">({escape(text, quote=False)})</span>'

    def conditions_row(self, width):
        items = ''.join(f'<div class="condition-item">{item}</div>' for item in self.conditions)
        return (f'<tr class="conditions-row"><th colspan="{width}">'
                f'<div class="condition-grid">{items}</div></th></tr>')

    @staticmethod
    def spans(columns, key):
        """[(first column, span)] of consecutive columns with an equal key."""
        out = []
        for column in columns:
            if out and key(out[-1][0]) == key(column):
                out[-1] = (out[-1][0], out[-1][1] + 1)
            else:
                out.append((column, 1))
        return out

    def header(self):
        columns = self.model.columns
        metrics = ''.join(
            f'<th colspan="{span}" class="metric">{c.metric.title} {self.paren(c.metric.unit)} '
            f'{c.metric.arrow}</th>'
            for c, span in self.spans(columns, lambda c: c.metric.key))
        counts = ''.join(f'<th colspan="{span}" class="count">{kCountLabels[c.count]}</th>'
                         for c, span in self.spans(columns, lambda c: (c.metric.key, c.count)))
        labels = ''.join(
            f'<th class="label{" refft" if c.role == "refft" else ""}">{escape(c.label)}'
            + (f'<span class="th-note">({escape(c.note, quote=False)})</span>' if c.note else '')
            + '</th>' for c in columns)
        prefill = ('<th rowspan="3" class="prefill-head"><span class="th-top">Prefill</span>'
                   f'<span class="th-sub">{self.paren("tokens")}</span></th>')
        return (f'<thead>{self.conditions_row(len(columns) + 1)}'
                f'<tr>{prefill}{metrics}</tr><tr>{counts}</tr><tr>{labels}</tr></thead>')

    def cell(self, cell):
        classes = self.kRoleClasses[cell.role] + (' lose' if cell.lose else '')
        if cell.empty:
            return f'<td class="{classes}">{kEmpty}</td>'
        bold = cell.role in ('refft', 'speed')
        text = f'<b>{cell.best}</b>' if bold else cell.best
        if cell.mean is not None:
            text += f'<i class="mean">({cell.mean})</i>'
        return f'<td class="{classes}">{text}</td>'

    def body(self):
        return '<tbody>' + ''.join(
            f'<tr><td class="prefill">{JsNumberFormat.count(n)}</td>'
            + ''.join(self.cell(c) for c in cells) + '</tr>'
            for n, cells in self.model.rows) + '</tbody>'

    def html(self):
        width = len(self.model.columns) + 1
        return (f'<table id="t12" class="report">{self.header()}{self.body()}'
                f'{self.footer.row(width)}</table>')


class ChartData:
    """The charts' series: refft 1x, the config's chart baseline (its 1x
    cDSP values), refft 2x, each [{x: length, ttft, tps}]. A historical
    long row's TPS is shown at the page's decode, as the comparison table."""

    kRefftSeries = (('refft · 1× cDSP', '--ours', '1x'), ('refft · 2× cDSP', '--win', '2x'))
    kBaselineColor = '--genie'
    kBaselineCount = '1x'

    def __init__(self, perf, baselines, chart_baseline):
        self.perf, self.baselines, self.chart_baseline = perf, baselines, chart_baseline

    def json(self):
        decode = self.perf.decode_tokens
        def tps(r):
            if r.decode_tokens == decode:
                return r.tps.best
            return r.tps.best * (r.n + r.decode_tokens / 2) / (r.n + decode / 2)
        def refft(count):
            return [dict(x=r.n, ttft=r.ttft.best, tps=tps(r)) for r in self.perf.rows(count)]
        (one_name, one_color, one), (two_name, two_color, two) = self.kRefftSeries
        series = [dict(name=one_name, color=one_color, pts=refft(one))]
        if self.chart_baseline is not None:
            values = next((v for name, count, v in self.baselines
                           if (name, count) == (self.chart_baseline.name, self.kBaselineCount)), {})
            series.append(dict(name=self.chart_baseline.label, color=self.kBaselineColor,
                               pts=[dict(x=v.row, ttft=v.ttft_ms, tps=v.tps)
                                    for _, v in sorted(values.items())]))
        series.append(dict(name=two_name, color=two_color, pts=refft(two)))
        xs = sorted({p['x'] for s in series for p in s['pts']})
        return json.dumps(dict(xs=xs, series=series), ensure_ascii=False,
                          separators=(',', ':')).replace('</', '<\\/')


class PageRenderer:
    """One page of a config and its perf results."""

    def __init__(self, config, perf):
        perf.check_against(config)
        self.config, self.perf = config, perf
        self.footer = ContactFooter(config.page.contact_text, config.page.contact_email)
        self.baseline_values = self.baselines()
        qnn = next((values for name, count, values in self.baseline_values
                    if (name, count) == kQnnOneCdsp), None)
        self.fields = PageFields(perf, qnn, config.mmlu, config.path.resolve().parent)
        # The vision section's tables (their evidence), once html() drew them.
        self.vision_tables = None

    def baselines(self):
        """[(name, count, {row: BaselineValue})] in table order."""
        lengths = sorted({r.n for c in kCdspCounts for r in self.perf.rows(c)})
        mapper = BaselineRowMapper(lengths)
        count_of = {dsp: count for count, dsp in kCdspCounts.items()}
        out = []
        for spec in self.config.baselines:
            contexts = BaselineSource.contexts(spec)
            out.append((spec.name, count_of[spec.dsp], mapper.map(spec.name, contexts)))
        return out

    def table(self, baselines):
        """The comparison table of the config's table type."""
        page = self.config.page
        if page.table.type == kTableComparison:
            qnn = next((values for name, count, values in baselines
                        if (name, count) == kQnnOneCdsp), {})
            return ComparisonTable(self.perf, qnn, page.table.statistics, page.conditions,
                                   self.footer, self.config.decode_tokens).html()
        model = TableLayout(self.perf, baselines).model()
        return TableHtml(model, page.conditions, self.footer).html()

    def vision(self):
        source = self.config.page.vision_source
        if source is None:
            return ''
        points = [dict(n=r.n, ttft_min=r.ttft.best, ttft_mean=r.ttft.mean)
                  for r in self.perf.rows('1x') if r.group == kSweepGroup]
        if not points:
            raise ReportToolError(f'{self.config.name}: the vision section needs a 1x sweep')
        self.vision_tables = VisionTables(self.config.path.resolve().parent, source)
        return self.footer.attach(self.vision_tables.html(points))

    def html(self):
        page, fill = self.config.page, self.fields.fill
        baselines = self.baseline_values
        values = {
            '{{title}}': escape(page.title, quote=False),
            '{{eyebrow}}': escape(page.eyebrow, quote=False),
            '{{section_eyebrow}}': escape(page.section_eyebrow, quote=False),
            '{{decode_tokens}}': str(self.config.decode_tokens),
            '{{lede}}': escape(fill(page.lede), quote=False),
            '{{facts}}': ''.join(f'<span>{fill(k)} <b>{fill(v)}</b></span>' for k, v in page.facts),
            '{{summary}}': ''.join(f'<div><span class="v">{fill(v)}</span>'
                                   f'<span class="k">{fill(k)}</span></div>'
                                   for v, k in page.summary),
            '{{table}}': self.table(baselines),
            '{{vision_section}}': self.vision(),
            '{{notes}}': ''.join(f'<li>{fill(n)}</li>' for n in page.notes),
            '{{chart_data}}': ChartData(self.perf, baselines, page.chart_baseline).json(),
        }
        html = kTemplate.read_text()
        for key, value in values.items():
            if key not in html:
                raise ReportToolError(f'{kTemplate} has no {key}')
            html = html.replace(key, value)
        left = re.findall(r'\{\{\w+\}\}', html)
        if left:
            raise ReportToolError(f'{kTemplate}: unfilled {sorted(set(left))}')
        return html
