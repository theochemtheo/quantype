"""The format check generated packages run on import."""

from typing import assert_type

from quantype.catalogue import GENERATED_FORMAT, require_generated_format

assert_type(GENERATED_FORMAT, int)
assert_type(require_generated_format(GENERATED_FORMAT, "labquantities"), None)
