"""The report's vision encoder (ViT) section: two static tables.

The first table is per image size: the image's pixels, patch grid, patches
and image tokens; the ViT encode time from the measured block benches
(depth x layer + merger, plus the input stage once measured); and the
estimated image TTFT, which adds the language model's measured 1x cDSP TTFT
at the image prompt's length (image tokens + the two image markers + the
report's 30-token text prompt), linearly interpolated between the report's
own measured lengths. The second table lists every vision op and block
truth with its precision and bench.

Usage:
  tables = VisionTables(repo_root, Path('.../vision_qwen3_5_35b_p1_<date>.json'))
  html = tables.html(report_points)  # the 1x cDSP sweep's {n, ttft_min, ttft_mean}
  evidence = tables.evidence()
"""

import json
from html import escape
from pathlib import Path


class VisionTables:
    """Renders the ViT section from a vision results file (refft.vision_report.v1)."""

    kSchema = 'refft.vision_report.v1'
    kPending = 'pending'

    def __init__(self, repo_root, source):
        self.repo_root = Path(repo_root)
        self.source = Path(source)
        self.data = json.loads((self.repo_root / self.source).read_text())
        if self.data.get('schema') != self.kSchema:
            raise ValueError(f'{self.source}: schema is not {self.kSchema}')
        self.tower = self.data['tower']
        self.rows = []

    # --- the per-image-size table ---------------------------------------

    @staticmethod
    def interpolate(points, n, key):
        """The points' key at prompt length n, linear between measured lengths."""
        ordered = sorted(points, key=lambda p: p['n'])
        for low, high in zip(ordered, ordered[1:]):
            if low['n'] <= n <= high['n']:
                share = (n - low['n']) / (high['n'] - low['n'])
                return low[key] + share * (high[key] - low[key])
        raise ValueError(f'prompt length {n} outside the measured lengths '
                         f'{ordered[0]["n"]}..{ordered[-1]["n"]}')

    def encode_ms(self, bench, stat):
        """The ViT encode time (ms) of one weights' bench for stat 'min_ms' /
        'mean_ms', or None while its layer or merger bench is missing."""
        if bench['layer'] is None or bench['merger'] is None:
            return None
        total = self.tower['depth'] * bench['layer'][stat] + bench['merger'][stat]
        if bench['input'] is not None:
            total += bench['input'][stat]
        return total

    def image_row(self, grid, weights, bench, points):
        """One image size and weights' computed row (None where pending)."""
        patch, merge = self.tower['patch'], self.tower['merge']
        patches = grid['h'] * grid['w']
        tokens = patches // (merge * merge)
        prompt = tokens + self.tower['image_markers'] + self.tower['text_prompt_tokens']
        row = dict(px=f'{grid["w"] * patch}×{grid["h"] * patch}', weights=weights,
                   grid=f'{grid["w"]}×{grid["h"]}', patches=patches, tokens=tokens,
                   prompt=prompt,
                   layer_min=bench['layer']['min_ms'] if bench['layer'] else None,
                   layer_mean=bench['layer']['mean_ms'] if bench['layer'] else None,
                   input_measured=bench['input'] is not None,
                   vit_min=self.encode_ms(bench, 'min_ms'),
                   vit_mean=self.encode_ms(bench, 'mean_ms'),
                   llm_min=self.interpolate(points, prompt, 'ttft_min'),
                   llm_mean=self.interpolate(points, prompt, 'ttft_mean'))
        if row['vit_min'] is None:
            row.update(ttft_min=None, ttft_mean=None, patches_per_s=None, prefill_tps=None)
        else:
            row.update(ttft_min=row['vit_min'] + row['llm_min'],
                       ttft_mean=row['vit_mean'] + row['llm_mean'],
                       patches_per_s=patches / (row['vit_mean'] / 1000.0))
            row['prefill_tps'] = prompt / (row['ttft_mean'] / 1000.0)
        return row

    @staticmethod
    def number(value, digits=1):
        return '—' if value is None else f'{value:,.{digits}f}'.replace(',', ' ')

    def pair(self, best, mean):
        if best is None:
            return self.kPending
        return f'{self.number(best)} / {self.number(mean)}'

    def image_table(self, points):
        self.rows = [self.image_row(grid, weights, bench, points)
                     for grid in self.data['grids']
                     for weights, bench in grid['benches'].items()]
        head = ('<thead><tr><th>Image W×H (px)</th><th>Patch grid W×H</th><th>ViT weights</th><th>Patches</th>'
                '<th>Image tokens</th><th>Prompt tokens</th>'
                '<th class="sep">ViT layer ms<br>best / mean</th>'
                '<th>ViT encode ms<br>best / mean</th><th>ViT patches/s<br>mean</th>'
                '<th class="sep">LLM prefill ms<br>best / mean</th>'
                '<th class="sep">Image TTFT ms (est.)<br>best / mean</th>'
                '<th>Prefill tok/s (est.)<br>mean</th></tr></thead>')
        body = []
        for r in self.rows:
            body.append(
                '<tr>'
                f'<td>{r["px"]}</td><td>{r["grid"]}</td><td>{escape(r["weights"])}</td><td>{r["patches"]}</td>'
                f'<td>{r["tokens"]}</td><td>{r["prompt"]}</td>'
                f'<td class="sep ours">{self.pair(r["layer_min"], r["layer_mean"])}</td>'
                f'<td class="ours">{self.pair(r["vit_min"], r["vit_mean"])}</td>'
                f'<td class="ours">{self.number(r["patches_per_s"], 0) if r["patches_per_s"] else self.kPending}</td>'
                f'<td class="sep ours">{self.pair(r["llm_min"], r["llm_mean"])}</td>'
                f'<td class="sep ours">{self.pair(r["ttft_min"], r["ttft_mean"])}</td>'
                f'<td class="ours">{self.number(r["prefill_tps"]) if r["prefill_tps"] else self.kPending}</td>'
                '</tr>')
        return f'<div class="table-wrap"><table id="tvit">{head}<tbody>{"".join(body)}</tbody></table></div>'

    # --- the op / block truth table ---------------------------------------

    kUnitColumns = (('unit', 'Unit'), ('shape', 'Shape'), ('weights', 'Weights'),
                    ('cases', 'Cases'), ('values', 'Values'),
                    ('board', 'Board vs device model'), ('mean', 'Mean error (step)'),
                    ('rms', 'RMS (step)'), ('min_us', 'Min µs'), ('mean_us', 'Mean µs'),
                    ('code_ref', 'refft'))

    def unit_table(self):
        head = ''.join(f'<th>{escape(title)}</th>' for _, title in self.kUnitColumns)
        body = ''.join(
            '<tr>' + ''.join(f'<td>{escape(str(unit[key]))}</td>' for key, _ in self.kUnitColumns)
            + '</tr>' for unit in self.data['units'])
        return (f'<div class="table-wrap"><table id="tvitops"><thead><tr>{head}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>')

    # --- the section ---------------------------------------------------------

    def notes(self):
        tower = self.tower
        measured = [r for r in self.rows if r['vit_min'] is not None]
        input_included = bool(measured) and all(r['input_measured'] for r in measured)
        input_note = 'ViT encode = input stage + ' if input_included else 'ViT encode = '
        return [
            f'<b>Image size:</b> patch {tower["patch"]} px, so a W×H image is a (W/{tower["patch"]})×(H/{tower["patch"]}) patch grid; '
            f'image tokens = patches / {tower["merge"] * tower["merge"]} ({tower["merge"]}×{tower["merge"]} merge). '
            f'Prompt tokens = image tokens + {tower["image_markers"]} image markers + the {tower["text_prompt_tokens"]}-token text prompt.',
            f'<b>ViT:</b> {input_note}{tower["depth"]} × one vision layer + the merger, each a measured board bench '
            '(100 runs, min / mean), all projections W4 or all int8 (the per-layer widths come with P2), 1× cDSP. '
            + ('' if input_note.startswith('ViT encode = input') else
               'The input stage (patch embed + position rows) is not yet measured and not included. '),
            '<b>Image TTFT (est.):</b> ViT encode + the language model’s 1× cDSP TTFT of this report at the prompt length '
            '(linear between its measured lengths). The tower is not yet run inside Generate; the end-to-end image TTFT is measured in P4.',
            '<b>Truths:</b> bit-exact against the device-arithmetic models; mean error and RMS against float64 with every stage clipped '
            'at its encoding (decision 130); EncoderAttentionOp’s bias is recorded, judged at P2’s G1 / G2 gates (decision 132).',
            f'<b>Sources:</b> {escape(self.data["board"])}, {escape(self.data["date"])}, branch {escape(self.data["branch"])}; '
            f'<code>{escape(str(self.source))}</code>.',
        ]

    def html(self, points):
        """The section's HTML over the report's 1x cDSP decode-12 points."""
        image = self.image_table(points)
        units = self.unit_table()
        notes = ''.join(f'<li>{note}</li>' for note in self.notes())
        return ('\n\n  <section id="vit">\n'
                f'    <div><span class="eyebrow">{escape(self.data["title"])}</span>'
                '<h2>Vision encoder (ViT): image size, encode time and image TTFT</h2></div>\n'
                f'    {image}\n'
                '    <div><h2>Vision ops and blocks: board truths and benches</h2></div>\n'
                f'    {units}\n'
                f'    <div class="notes"><ul>{notes}</ul></div>\n'
                '  </section>')

    def evidence(self):
        """The computed rows, for the validation JSON."""
        return dict(source=str(self.source), rows=self.rows)
