from .core import MergeSpec, MergeStrategyError, run_merge

__all__ = ["MergeSpec", "MergeStrategyError", "run_merge"]

# Ensure built-in strategies are registered on import
from . import linear  # noqa: E402,F401
from . import tv_linear  # noqa: E402,F401
from . import slerp  # noqa: E402,F401
from . import block_linear  # noqa: E402,F401
from . import block_slerp  # noqa: E402,F401
from . import block_ties  # noqa: E402,F401
from . import ties  # noqa: E402,F401
from . import ties_3way  # noqa: E402,F401
from . import dare  # noqa: E402,F401
