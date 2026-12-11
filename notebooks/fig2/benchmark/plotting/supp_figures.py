"""Supplementary figures - everything the two main-figure panels leave out.

The main figure carries the benchmark on split-by-drugs (ATC) and (targets),
and the ablations on split-by-drugs (targets) only. Two supplements pick up the
rest, both built by the wide grid in fig2_slots so they cannot drift:

  supp_benchmark_pairs_random   baselines on the two easier splits
  supp_ablations                all three remaining splits for the ablations,
                                in one figure rather than two

Both run 0.40-1.00 because the pairs split reaches 0.982.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig2_slots as F  # noqa: E402
from _common import SUPP_SPLITS, SUPP_XLIM, set_style  # noqa: E402

# ATC is in the main benchmark band but not in the main ablation panel, so the
# ablation supplement has to carry it alongside pairs and random.
ABL_SUPP_SPLITS = ("atc",) + tuple(SUPP_SPLITS)


def main() -> None:
    set_style(7.0)
    F.build_benchmark(splits=SUPP_SPLITS, xlim=SUPP_XLIM,
                      stem="supp_benchmark_pairs_random", right=F.G_RIGHT - 0.12)
    F.build_ablation_grid(splits=ABL_SUPP_SPLITS, xlim=SUPP_XLIM,
                          stem="supp_ablations", right=F.G_RIGHT - 0.12)


if __name__ == "__main__":
    main()
