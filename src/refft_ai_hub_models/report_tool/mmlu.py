"""A model's MMLU result (AGENTS 7.9.3.3) for the page's text.

The test config's optional `mmlu` block: {source (the jump host's report),
report (its copy, a path relative to the test config, or null),
tool, date, missing_note}. The page's format names mmlu_fact and mmlu_note
read it (PageFields).
"""

from html import escape
import json
from pathlib import Path


class MmluResult:
    """A model's MMLU (AGENTS 7.9.3.3) as the facts row and a note.

    The config's mmlu block names the repository copy of refft-qimet's
    mmlu_report.json (fetched by run_model_report.sh from `source`), the
    tool and the date; without the copy every value reads N/A.

    Usage:
      mmlu = MmluResult(config_dir, config.mmlu)
      mmlu.fact()  # 'BF16 0.5032 → W4A16 0.4702 (−3.30)' or 'N/A'
      mmlu.note()  # the '<b>MMLU:</b> ...' note
    """
    GROUPS = (('humanities', 'humanities'), ('other', 'other'),
              ('social_sciences', 'social sciences'), ('stem', 'stem'))

    def __init__(self, repo_root, block):
        self.block = block
        path = repo_root / block['report'] if block['report'] else None
        self.report = json.loads(path.read_text()) if path and path.exists() else None
        self.name = path.name if path else None
        # The page sits beside the test config, so the link is the path itself.
        self.link = block['report'] if block['report'] else None

    @staticmethod
    def pair(entry):
        """'BF16 → W4A16 (delta in points)' of one accuracy entry."""
        delta = entry['delta'] * 100
        return (f'{entry["bf16"]:.4f} → {entry["fake_quant"]:.4f} '
                f'({delta:+.2f})').replace('-', '−')

    def fact(self):
        if self.report is None:
            return 'N/A'
        entry = self.report['accuracy']['overall_micro']
        return (f'BF16 {entry["bf16"]:.4f} → W4A16 {entry["fake_quant"]:.4f} '
                f'({entry["delta"] * 100:+.2f})').replace('-', '−')

    def note(self):
        if self.report is None:
            return ('<b>MMLU:</b> N/A. ' + self.block['missing_note'] + ' The standard is '
                    '5-shot, all 57 subjects, BF16 against the W4A16 fake-quantized '
                    'product (AGENTS 7.9.3.3).')
        protocol, accuracy = self.report['protocol'], self.report['accuracy']
        groups = '; '.join(f'{label} {self.pair(accuracy["groups"][key])}'
                           for key, label in self.GROUPS)
        tool = self.block['tool'] or 'tool commit not recorded'
        date = self.block['date'] or 'date not recorded'
        return (f'<b>MMLU:</b> {protocol["num_fewshot"]}-shot, {protocol["subjects"]} subjects, '
                f'{protocol["questions"]:,} questions (cais/mmlu test split, dev shots, '
                'lm-eval-harness mmlu prompt, letter log-likelihood), BF16 against the W4A16 '
                'fake-quantized product <code>' + escape(self.report['model']) + '</code>. '
                f'Overall micro {self.pair(accuracy["overall_micro"])} points; subject mean '
                f'{self.pair(accuracy["overall_macro_subject_mean"])}. Categories: {groups}. '
                f'Identical answers: {accuracy["prediction_agreement"] * 100:.1f} %. '
                f'Tool {escape(tool)}, {date}; per-subject results: '
                f'<a href="{self.link}">{self.name}</a> (from <code>'
                + escape(self.block['source']) + '</code>).')
