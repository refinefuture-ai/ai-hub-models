"""Unit tests of vision_tables.py (the report's ViT section).

Usage (run with report_tool's tests):
  bash tasks/hexagon/pipeline-path/benchmark/scripts/report_tool.sh test
"""

import json
from pathlib import Path
import tempfile
import unittest

from report_tool.vision_tables import VisionTables


class VisionTablesTest(unittest.TestCase):
    kPoints = [dict(n=30, ttft_min=200.0, ttft_mean=210.0),
               dict(n=130, ttft_min=400.0, ttft_mean=420.0),
               dict(n=2048, ttft_min=3000.0, ttft_mean=3100.0)]

    def write(self, grids, schema=VisionTables.kSchema):
        root = Path(self.tmp.name)
        data = dict(schema=schema, title='t', board='b', date='d', branch='br',
                    tower=dict(depth=27, patch=16, merge=2, image_markers=2,
                               text_prompt_tokens=30),
                    grids=grids, units=[dict(unit='u', shape='s', weights='w', cases='1',
                                             values='2', board='BIT-EXACT', mean='+0.0',
                                             rms='0.1', min_us='1', mean_us='2',
                                             code_ref='abc')])
        (root / 'v.json').write_text(json.dumps(data))
        return VisionTables(root, 'v.json')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_schema_checked(self):
        with self.assertRaises(ValueError):
            self.write([], schema='other')

    def test_interpolate_between_and_outside(self):
        self.assertAlmostEqual(VisionTables.interpolate(self.kPoints, 80, 'ttft_min'), 300.0)
        self.assertAlmostEqual(VisionTables.interpolate(self.kPoints, 130, 'ttft_mean'), 420.0)
        with self.assertRaises(ValueError):
            VisionTables.interpolate(self.kPoints, 4096, 'ttft_min')

    def test_measured_row(self):
        tables = self.write([dict(h=16, w=16, benches=dict(W4=dict(layer=dict(min_ms=2.0, mean_ms=3.0),
                                  merger=dict(min_ms=1.0, mean_ms=1.5), input=None)))])
        grid = tables.data['grids'][0]
        (weights, bench), = grid['benches'].items()
        row = tables.image_row(grid, weights, bench, self.kPoints)
        self.assertEqual((row['px'], row['patches'], row['tokens'], row['prompt']),
                         ('256×256', 256, 64, 96))
        self.assertAlmostEqual(row['vit_min'], 27 * 2.0 + 1.0)
        self.assertAlmostEqual(row['vit_mean'], 27 * 3.0 + 1.5)
        llm_mean = 210.0 + (96 - 30) / 100 * 210.0
        self.assertAlmostEqual(row['ttft_mean'], 27 * 3.0 + 1.5 + llm_mean)
        self.assertAlmostEqual(row['prefill_tps'], 96 / (row['ttft_mean'] / 1000.0))

    def test_input_stage_added(self):
        tables = self.write([dict(h=16, w=16, benches=dict(int8=dict(layer=dict(min_ms=2.0, mean_ms=3.0),
                                  merger=dict(min_ms=1.0, mean_ms=1.5),
                                  input=dict(min_ms=0.5, mean_ms=0.75))))])
        grid = tables.data['grids'][0]
        (weights, bench), = grid['benches'].items()
        row = tables.image_row(grid, weights, bench, self.kPoints)
        self.assertAlmostEqual(row['vit_mean'], 27 * 3.0 + 1.5 + 0.75)

    def test_pending_row_and_html(self):
        tables = self.write([dict(h=64, w=64, benches=dict(W4=dict(layer=None, merger=None, input=None)))])
        html = tables.html(self.kPoints)
        row = tables.rows[0]
        self.assertIsNone(row['ttft_mean'])
        self.assertEqual(row['tokens'], 1024)
        self.assertIn('pending', html)
        self.assertIn('<section id="vit">', html)
        self.assertIn('not yet measured', html)


if __name__ == '__main__':
    unittest.main()
