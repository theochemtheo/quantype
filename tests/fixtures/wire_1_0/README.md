# Data written by quantype 1.0

`quantities.json` holds wire objects written by `to_dict`, and `archive.npz` an
archive written by `save_npz`. `tests/runtime/test_wire_compatibility.py`
requires every 1.x release to read them with the same physical values
([ADR-016](../../../docs/decisions/ADR-016-compatibility-policy.md)).

Never rewrite these files, just as nobody rewrites the data users saved with
1.0. Test a new wire feature with new files beside them.
