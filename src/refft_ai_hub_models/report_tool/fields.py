"""Checked access to the fields of a parsed YAML mapping.

Every reader of a YAML input (TestConfig, PerfResults, HubPerfYaml) takes its
values through Fields, so a missing key, a wrong type or an unknown key fails
with the file and the key path in the message instead of a KeyError.

Usage:
  fields = Fields(raw, 'hexagon/perf/qwen3_4b-board172.yaml', base=config_dir)
  name = fields.text('name')
  model = fields.child('model')       # a nested mapping, its own Fields
  rounds = model.integer('rounds')
  fields.only(('schema', 'name', 'model'))  # no other key allowed
"""

from pathlib import Path

from report_tool.errors import ReportToolError


class Fields:
    """One YAML mapping and where it came from (for the error messages)."""

    def __init__(self, raw, where, base=None):
        """@p base: the directory the mapping's relative paths are relative to
        (a test config's own directory)."""
        if not isinstance(raw, dict):
            raise ReportToolError(f'{where}: expected a mapping, got {type(raw).__name__}')
        self.raw = raw
        self.where = where
        self.base = base

    def _value(self, key):
        if key not in self.raw:
            raise ReportToolError(f'{self.where}: missing "{key}"')
        return self.raw[key]

    def _typed(self, key, kinds, label):
        value = self._value(key)
        # bool is an int in Python; a flag is never a number here.
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise ReportToolError(f'{self.where}.{key}: expected {label}, got {value!r}')
        return value

    def has(self, key):
        """Whether the mapping holds @p key."""
        return key in self.raw

    def text(self, key):
        """A non-empty string."""
        value = self._typed(key, str, 'a string')
        if not value:
            raise ReportToolError(f'{self.where}.{key}: empty string')
        return value

    def integer(self, key):
        return self._typed(key, int, 'an integer')

    def number(self, key):
        """An int or a float, as a float."""
        return float(self._typed(key, (int, float), 'a number'))

    def items(self, key):
        """A list (possibly empty)."""
        return self._typed(key, list, 'a list')

    def child(self, key):
        """A nested mapping as its own Fields."""
        return Fields(self._value(key), f'{self.where}.{key}', self.base)

    def optional_child(self, key):
        """A nested mapping, or None when the key is explicitly null."""
        value = self._value(key)
        return None if value is None else Fields(value, f'{self.where}.{key}', self.base)

    def children(self, key):
        """A list of mappings, each its own Fields."""
        return [Fields(item, f'{self.where}.{key}[{i}]', self.base)
                for i, item in enumerate(self.items(key))]

    def texts(self, key):
        """A list of non-empty strings."""
        values = self.items(key)
        if not all(isinstance(v, str) and v for v in values):
            raise ReportToolError(f'{self.where}.{key}: expected non-empty strings')
        return values

    def pairs(self, key):
        """A list of two-string lists (the page's facts and summary)."""
        values = self.items(key)
        if not all(isinstance(v, list) and len(v) == 2 and all(isinstance(s, str) for s in v)
                   for v in values):
            raise ReportToolError(f'{self.where}.{key}: expected [text, text] pairs')
        return [tuple(v) for v in values]

    def path(self, key):
        """A file path relative to the base directory, which must exist."""
        if self.base is None:
            raise ReportToolError(f'{self.where}.{key}: no base directory for a path')
        path = Path(self.base) / self.text(key)
        if not path.is_file():
            raise ReportToolError(f'{self.where}.{key}: no file {path}')
        return path

    def only(self, allowed):
        """Fails on any key outside @p allowed (a typo is never ignored)."""
        unknown = sorted(set(self.raw) - set(allowed))
        if unknown:
            raise ReportToolError(f'{self.where}: unknown keys {unknown}')
