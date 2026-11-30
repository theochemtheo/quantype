"""PyTorch autograd with physical derivative kinds.

``grad`` differentiates a scalar output with respect to one quantity, or to a
sequence of them, keeping the graph unless asked to detach.
"""

from importlib.util import find_spec

# On Python 3.15 the adapter defers torch until first use, so a missing torch
# is found here rather than by the import failing.
try:
    _found = find_spec("torch") is not None
except ModuleNotFoundError:
    _found = False
if not _found:
    raise ModuleNotFoundError(
        "Install quantype[torch] to use quantype.utorch", name="torch"
    )

from quantype._internal._torch import grad

__all__ = ["grad"]
