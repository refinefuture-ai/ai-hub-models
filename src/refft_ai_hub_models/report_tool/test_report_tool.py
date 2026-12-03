"""Unit tests of the ported report tool (run: report_tool.sh test).

Usage:
  bash src/refft_ai_hub_models/report_tool/report_tool.sh test
"""

from pathlib import Path
import shutil
import tempfile
import unittest

import yaml

from report_tool.config import TestConfig
from report_tool.errors import ReportToolError
from report_tool.hub_perf import (HubPerfReader, HubYamlDump, LaneRecords, PerfYamlBuilder,
                                  lane_device)
from report_tool.numbers import JsNumberFormat
from report_tool.page import PageRenderer
from report_tool.perf_results import LengthResult, PerfResults, Source, Stat

kModels = Path(__file__).resolve().parents[1] / 'models'
kConfig = kModels / 'qwen3_5_0_8b/hexagon/perf/qwen3_5_0_8b-board172.yaml'


def perf(config):
    rows = [LengthResult(30, 'sweep', 3, Stat(20.0, 20.5), Stat(80.0, 79.0), 12, None, True),
            LengthResult(60, 'sweep', 3, Stat(30.0, 31.0), Stat(78.0, 77.5), 12, None, True)]
    return PerfResults(config=config.name, decode_tokens=12, commit='abc', date='2026-12-02',
                       writer='test', sources=[Source('ab.csv', 'sha', ('R172',))],
                       boot_ids={'sweep': ['00123456', '6e0eb120']}, results={'1x': rows})


class HubYamlDumpTest(unittest.TestCase):
    def test_ambiguous_strings_round_trip(self):
        for text in ('00123456', '39341592', '2026-12-01', 'true', 'null', '1.5', 'e98cb5d42'):
            loaded = yaml.safe_load(HubYamlDump.dump({'v': text}))['v']
            self.assertEqual(loaded, text)


class LaneRoundTripTest(unittest.TestCase):
    """Run records -> lane-only perf.yaml -> the same rows."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        hexagon = Path(self.tmp.name) / 'hexagon'
        shutil.copytree(kConfig.parent, hexagon / 'perf', ignore=shutil.ignore_patterns('runs'))
        self.config = TestConfig.load(hexagon / 'perf' / kConfig.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        written = perf(self.config)
        LaneRecords(self.config).write(written, 'test')
        PerfYamlBuilder(self.config).rebuild()
        read = HubPerfReader(self.config).perf()
        self.assertEqual(read.rows('1x'), written.rows('1x'))
        self.assertEqual(read.boot_ids, written.boot_ids)
        self.assertEqual((read.commit, read.date), ('abc', '2026-12-02'))
        doc = yaml.safe_load((Path(self.tmp.name) / 'hexagon/perf.yaml').read_text())
        self.assertEqual(doc['refft_lane_devices'], [lane_device('1x')])
        self.assertEqual(doc['supported_devices'], [])

    def test_missing_perf_yaml_fails(self):
        with self.assertRaises(ReportToolError):
            HubPerfReader(self.config).perf()


class PageTest(unittest.TestCase):
    def test_every_config_renders(self):
        for path in sorted(kModels.glob('*/hexagon/perf/*.yaml')):
            with self.subTest(path=path.name):
                config = TestConfig.load(path)
                html = PageRenderer(config, HubPerfReader(config).perf()).html()
                self.assertIn('<table id="t12" class="report">', html)

    def test_number_format(self):
        self.assertEqual(JsNumberFormat.fixed(150.25, 1), '150.3')


if __name__ == '__main__':
    unittest.main()
