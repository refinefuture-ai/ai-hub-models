"""The tool's one error type.

Every failed check (a malformed input, an incomplete run, IDs that differ)
raises ReportToolError with a message naming the input and the problem; the
command line prints it and exits non-zero. It is a ValueError, as the
validation scripts that import report_tool (tp/scripts/check_*.py) catch.

Usage:
  raise ReportToolError(f'{path}: no "results" section')
"""


class ReportToolError(ValueError):
    """A check of report_tool's inputs or outputs failed."""
