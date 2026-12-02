"""A model's hexagon/perf.yaml (the repository's one perf.yaml format) as report rows.

The format the hardware packages' writers produce (scripts/write_perf_yaml.py,
bench_smolvlm2.py): `devices`, `precisions.<precision>.components.<component>
.performance_metrics.<device>.refft`, and in every refft block a `per_length`
section:

  per_length:
    provenance:
      commit: e98cb5d42            # the refft commit / runtime release measured
      date: "2026-12-01"
      writer: report_tool import   # what wrote the rows
      sources:                     # the raw runs (a lane run: {csv, sha256, sides})
        - {csv: benchmark/results/ab_<...>.csv, sha256: <hex>, sides: [R172, R172:tp2]}
      boot_ids: {sweep: ["016ee185", ...], long: [...]}   # null for a product run
      platform: null
      manifest: null
    lengths:                       # one row per measured prompt length
      - n: 30
        prompt_id: null            # a product run names its prompt
        group: sweep
        runs: 3
        ttft_ms: {best: 48.26, mean: 48.51}   # best = min over the runs
        tps: {best: 23.66, mean: 23.60}       # best = max over the runs
        decode_tokens: 12
        context: null
        accepted: true

Measurements of the refft lane (the refft repository's Hexagon pipeline,
board-run CSVs) are filed under their own device keys (kLaneDeviceName, one
per cDSP count), kept apart from the product-binary devices, and listed in
`refft_lane_devices`. They are stored as run records in hexagon/perf/runs/
(LaneRecords), from which perf.yaml is rebuilt: by the package's own writer
when it has one (scripts/write_perf_yaml.py --rebuild), else by
LanePerfYaml, so a perf.sh run never drops them.

Usage:
  LaneRecords(config).write(lane_perf, source_text)   # perf/runs/*.json
  PerfYamlBuilder(config).rebuild()                    # hexagon/perf.yaml
  perf = HubPerfReader(config).perf()                  # the rows to render
"""

import json
from pathlib import Path
import re
import subprocess
import sys

import yaml

from report_tool.config import kCdspCounts
from report_tool.errors import ReportToolError
from report_tool.perf_results import LengthResult, PerfResults, Source, Stat

# The device key of a refft-lane measurement at a cDSP count (1 or 2): kept
# apart from the product-binary keys ("Dragonwing IQ-9075 (QCS9075) 1×HTP").
kLaneDeviceName = 'Dragonwing IQ-9075 EVK (QCS9075) {dsp}×cDSP — refft lane'
kLaneSoc = 'QCS9075'
kLaneChipset = 'qualcomm-qcs9075'
kLaneRuntime = 'refft lane (the refft repository\'s Hexagon pipeline, refft-cli)'
kLaneWriter = 'report_tool import'
# Where a hardware package keeps its refft-lane run records (as its writers).
kLaneRunsDir = Path('perf') / 'runs'
kPerfYaml = 'perf.yaml'
kWriterScript = Path('scripts') / 'write_perf_yaml.py'
kPerLength = 'per_length'


def lane_device(count):
    """The device key of the refft lane at cDSP count @p count ('1x' | '2x')."""
    return kLaneDeviceName.format(dsp=kCdspCounts[count])


def precision_key(config):
    """The precisions key of the config's quantization (W4A16 -> w4a16)."""
    return config.quantization.lower()


def hardware_dir(config):
    """The hardware package of a test config at <hardware>/perf/<config>.yaml."""
    return config.path.resolve().parent.parent


class LaneRecords:
    """The refft-lane run records of one config, one per cDSP count."""

    def __init__(self, config):
        self.config = config
        self.dir = hardware_dir(config) / kLaneRunsDir

    @staticmethod
    def slug(name):
        return re.sub(r'[^a-z0-9]+', '-', name.lower().replace('×', 'x')).strip('-')

    def record(self, count, perf, source_text):
        """One cDSP count's run record (the writers' lane record layout)."""
        config, dsp = self.config, kCdspCounts[count]
        provenance = {
            'commit': perf.commit, 'date': perf.date, 'writer': kLaneWriter,
            'sources': [{'csv': s.csv, 'sha256': s.sha256, 'sides': list(s.sides)}
                        for s in perf.sources],
            'boot_ids': perf.boot_ids or None, 'platform': perf.platform,
            'manifest': perf.manifest}
        lengths = [{'n': r.n, 'prompt_id': None, 'group': r.group, 'runs': r.runs,
                    'ttft_ms': {'best': r.ttft.best, 'mean': r.ttft.mean},
                    'tps': {'best': r.tps.best, 'mean': r.tps.mean},
                    'decode_tokens': r.decode_tokens, 'context': r.context,
                    'accepted': r.accepted} for r in perf.rows(count)]
        entry = {
            'status': 'measured', 'device_model': kLaneSoc, 'soc': kLaneSoc,
            'board': config.board_name, 'host': config.board_host,
            'chipset': kLaneChipset, 'runtime': kLaneRuntime,
            'runtime_release': perf.commit, 'date_utc': perf.date,
            'multi_htp': dsp > 1, 'device_world': dsp, 'physical_htp_count': dsp,
            'package': config.cdsp[count].package, 'source': source_text}
        return {'name': lane_device(count), 'precision': precision_key(config),
                'component': config.model_name, 'chipset': kLaneChipset, 'entry': entry,
                'refft': {kPerLength: {'provenance': provenance, 'lengths': lengths}}}

    def write(self, perf, source_text):
        """Writes perf/runs/<device>.json of every measured count; returns their paths."""
        perf.check_against(self.config)
        self.dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for count in kCdspCounts:
            if not perf.rows(count):
                continue
            record = self.record(count, perf, source_text)
            path = self.dir / f'{self.slug(record["name"])}.json'
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
            paths.append(path)
        return paths


class _ExactText(str):
    """A string written quoted when a YAML loader would read it as another type."""


# Strings a YAML loader would type: ints / floats / dates / bools / null.
_YAML_AMBIGUOUS = re.compile(
    r"^(?:[-+]?[0-9][0-9_]*|[-+]?(?:[0-9][0-9_]*)?\.[0-9_]*(?:[eE][-+]?[0-9]+)?"
    r"|[0-9]{4}-[0-9]{1,2}-[0-9]{1,2}(?:[Tt ].*)?|0x[0-9a-fA-F_]+|0o?[0-7_]+"
    r"|(?:y|Y|yes|Yes|YES|n|N|no|No|NO|true|True|TRUE|false|False|FALSE"
    r"|on|On|ON|off|Off|OFF|null|Null|NULL|~)|\.(?:inf|Inf|INF|nan|NaN|NAN))$")


class HubYamlDump:
    """The hardware packages' YAML layout (bench_smolvlm2.py's yaml_dump), every
    string round-tripping as text."""

    @classmethod
    def scalar(cls, value):
        if value is None:
            return 'null'
        if isinstance(value, list):
            return '[]'
        if isinstance(value, dict):
            return '{}'
        if isinstance(value, bool):
            return 'true' if value else 'false'
        if isinstance(value, (int, float)):
            return repr(value)
        text = str(value)
        if (text == '' or _YAML_AMBIGUOUS.match(text) or re.search(r'[:#\-\[\]{}",\n]', text)
                or text.strip() != text):
            return json.dumps(text, ensure_ascii=False)
        return text

    @classmethod
    def dump(cls, value, indent=0):
        pad = '  ' * indent
        if isinstance(value, dict):
            if not value:
                return pad + '{}\n'
            out = []
            for key, val in value.items():
                if isinstance(val, (dict, list)) and val:
                    out.append(f'{pad}{key}:\n{cls.dump(val, indent + 1)}')
                else:
                    out.append(f'{pad}{key}: {cls.scalar(val)}\n')
            return ''.join(out)
        if isinstance(value, list):
            if not value:
                return pad + '[]\n'
            out = []
            for item in value:
                if isinstance(item, dict):
                    first, rest = cls.dump(item, indent + 1).split('\n', 1)
                    out.append(f'{pad}- {first.strip()}\n{rest}')
                else:
                    out.append(f'{pad}- {cls.scalar(item)}\n')
            return ''.join(out)
        return pad + cls.scalar(value) + '\n'


class PerfYamlBuilder:
    """Rebuilds a hardware package's perf.yaml with its refft-lane records."""

    kHeader = ('# {model} on Qualcomm Hexagon: refft-lane measurements only (the\n'
               '# refft-ai-hub-models package is pending; no product-binary device yet).\n'
               '#\n'
               '# Generated by src/refft_ai_hub_models/report_tool/report_tool.sh import\n'
               '# from hexagon/perf/runs/*.json -- do not hand-edit. Device keys:\n'
               '# "{lane}" per cDSP count.\n')

    def __init__(self, config):
        self.config = config
        self.hardware = hardware_dir(config)

    def records(self):
        return [json.loads(p.read_text()) for p in sorted((self.hardware / kLaneRunsDir).glob('*.json'))]

    def rebuild(self):
        """Runs the package's writer (--rebuild) or writes the lane-only perf.yaml."""
        perf_yaml = self.hardware / kPerfYaml
        writer = self.hardware / kWriterScript
        if writer.is_file():
            done = subprocess.run([sys.executable, str(writer), '--rebuild', '--perf-yaml',
                                   str(perf_yaml), '--hardware-root', str(self.hardware)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                raise ReportToolError(f'{writer} --rebuild failed: {done.stderr.strip()}')
            return perf_yaml
        records = self.records()
        if not records:
            raise ReportToolError(f'no lane run records under {self.hardware / kLaneRunsDir}')
        doc = {'supported_devices': [], 'supported_chipsets': [], 'devices': {}, 'precisions': {}}
        for rec in records:
            doc['devices'][rec['name']] = rec['entry']
            components = doc['precisions'].setdefault(rec['precision'], {'components': {}})
            metrics = components['components'].setdefault(rec['component'],
                                                          {'performance_metrics': {}})
            metrics['performance_metrics'][rec['name']] = {'refft': rec['refft']}
        doc['refft_lane_devices'] = [rec['name'] for rec in records]
        header = self.kHeader.format(model=self.config.model_name,
                                     lane=kLaneDeviceName.format(dsp='N'))
        perf_yaml.write_text(header + HubYamlDump.dump(doc))
        return perf_yaml


class HubPerfReader:
    """A config's refft-lane rows from its hardware package's perf.yaml."""

    def __init__(self, config, perf_yaml=None):
        self.config = config
        self.path = Path(perf_yaml) if perf_yaml else hardware_dir(config) / kPerfYaml

    def per_length(self, doc, count):
        try:
            block = (doc['precisions'][precision_key(self.config)]['components']
                     [self.config.model_name]['performance_metrics'][lane_device(count)]['refft'])
        except (KeyError, TypeError):
            return None
        if kPerLength not in block:
            raise ReportToolError(f'{self.path}: {lane_device(count)} has no {kPerLength}')
        return block[kPerLength]

    @staticmethod
    def row(raw, where):
        try:
            return LengthResult(int(raw['n']), str(raw['group']), int(raw['runs']),
                                Stat(float(raw['ttft_ms']['best']), float(raw['ttft_ms']['mean'])),
                                Stat(float(raw['tps']['best']), float(raw['tps']['mean'])),
                                int(raw['decode_tokens']),
                                None if raw['context'] is None else int(raw['context']),
                                raw['accepted'] is True)
        except (KeyError, TypeError, ValueError) as error:
            raise ReportToolError(f'{where}: a per_length row: {error!r}') from None

    def perf(self):
        if not self.path.is_file():
            raise ReportToolError(f'no perf.yaml {self.path}')
        doc = yaml.safe_load(self.path.read_text())
        results, provenance = {}, None
        for count in self.config.cdsp:
            block = self.per_length(doc, count)
            if block is None:
                continue
            if provenance is not None and block['provenance'] != provenance:
                raise ReportToolError(f'{self.path}: the cDSP counts differ in provenance')
            provenance = block['provenance']
            results[count] = [self.row(r, f'{self.path}: {lane_device(count)}')
                              for r in block['lengths']]
        if provenance is None:
            raise ReportToolError(f'{self.path}: no refft-lane device of {self.config.name}')
        perf = PerfResults(
            config=self.config.name, decode_tokens=self.config.decode_tokens,
            commit=str(provenance['commit']), date=str(provenance['date']),
            writer=str(provenance['writer']),
            sources=[Source(str(s['csv']), str(s['sha256']), tuple(str(x) for x in s['sides']))
                     for s in provenance['sources'] or []],
            boot_ids={str(g): [str(b) for b in boots]
                      for g, boots in (provenance['boot_ids'] or {}).items()},
            platform=provenance['platform'], manifest=provenance['manifest'], results=results)
        perf.check(str(self.path))
        perf.check_against(self.config)
        return perf
