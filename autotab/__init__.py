"""
autotab — Meta-Learning for Automatic Model Recommendation on Tabular Datasets.

Package version, authorship, and a minimal public surface.
Import from sub-packages directly for all real usage.

Example
-------
>>> import autotab
>>> print(autotab.__version__)
'0.1.0'
"""

from __future__ import annotations

__version__: str = "0.1.0"
__author__: str = "AutoTab Research"
__license__: str = "MIT"

# NOTE: Sub-package imports are deliberately NOT re-exported here.
# Users should import from sub-packages directly:
#
#   from autotab.utils import load_config, configure_logging
#   from autotab.data import DatasetLoader
#   from autotab.meta_features import build_default_extractor
#   etc.
#
# This keeps the top-level namespace clean and avoids heavy imports
# (e.g. scikit-learn) at `import autotab` time.
