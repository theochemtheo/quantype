"""A named converter whose scalar branch uses an ordinary float annotation."""

from typing import assert_type

import numpy as np
import numpy.typing as npt
from labquantities import SurfaceTension

from quantype import Length, u
from quantype.systems import SI

type Array = npt.NDArray[np.float64]


def normalize(a: Array) -> float | Array:
    return float(a.flat[0]) if a.size == 1 else a


single = u.m(np.array([3.25])).map_storage(normalize)
assert_type(single, Length[float | Array])
scalar = single.magnitude()
assert type(scalar) is float
assert scalar == 3.25

vector = np.array([3.25, 4.5])
mapped = SurfaceTension.from_value(vector, SI).map_storage(normalize)
assert_type(mapped, SurfaceTension[float | Array, SI])
assert mapped.value is vector
