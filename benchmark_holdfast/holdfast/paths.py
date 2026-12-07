"""Folders of the benchmark: assets, configuration files and default outputs.

The package is installed in editable mode from benchmark_holdfast/ (see the
README), so the assets and configs sit next to the package folder.
"""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent  # benchmark_holdfast/
ASSETS = ROOT / "assets"
REACH_TABLES = ASSETS / "reach_tables"  # reach tables of the robot in each hold (downloaded or built)
CHECKPOINTS = ASSETS / "checkpoints"  # trained weights of the learned reference planners
BAG_ASSETS = ASSETS / "bags"  # visual meshes and textures of the bag library (renders only)
CONFIGS = ROOT / "configs"
PLANNER_CONFIGS = CONFIGS / "planners"
TEST_SETS = CONFIGS / "test_sets.toml"
OUTPUTS = ROOT / "outputs"  # default result folder of the scripts (git-ignored)


def asset_path(path) -> Path:
    """Resolve an asset path from a config: absolute paths stay, relative paths are taken from benchmark_holdfast/."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
