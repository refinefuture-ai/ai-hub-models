"""The pages' number formats.

The pages were first drawn by the browser (JavaScript); these formats give
the same digits for every value, so a page renders identically:
  fixed(v, d)    as Number.prototype.toFixed: the exact binary value rounded
                 to d decimals, a tie rounding up
  grouped(v, d)  as toLocaleString('en-US', {min/max fraction digits d}):
                 the shortest decimal of v (its repr) rounded half up, with
                 thousands separators
  count(n)       an integer with thousands separators

Usage:
  JsNumberFormat.fixed(150.25, 1)      # '150.3' (Python's round gives 150.2)
  JsNumberFormat.grouped(1143.94, 1)   # '1,143.9'
  JsNumberFormat.count(130944)         # '130,944'
"""

from decimal import ROUND_HALF_UP, Decimal


class JsNumberFormat:
    """Formats numbers as the pages' JavaScript did."""

    @staticmethod
    def _quantum(digits):
        return Decimal(1).scaleb(-digits)

    @classmethod
    def fixed(cls, value, digits):
        return str(Decimal(value).quantize(cls._quantum(digits), rounding=ROUND_HALF_UP))

    @classmethod
    def grouped(cls, value, digits):
        rounded = Decimal(repr(float(value))).quantize(cls._quantum(digits), rounding=ROUND_HALF_UP)
        return f'{rounded:,.{digits}f}'

    @staticmethod
    def count(n):
        return f'{n:,}'
