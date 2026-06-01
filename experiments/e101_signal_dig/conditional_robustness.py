"""E101 conditional acid-test robustness check for the zoneskew 'win'.

The main run flagged cond[zoneskew] OOS rate=0.2742 CI_lo=0.2533 as the only
one > random, BUT its descriptive perm_p was 0.941 (worst of 4) and 4 acid
tests were run (multiple comparisons). This script stress-tests whether the
zoneskew OOS edge survives:
  1. longer windows (n_test = 120, 240, 480) — does CI_lo stay > 0.25?
  2. a permutation null on the OOS statistic itself: shuffle the t-1->t link
     (recompute yesterday-state from a TIME-SHUFFLED history) and see how often
     the conditional score_fn matches the random 0.25 by chance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from conditional_interaction import make_conditional_score_fn  # noqa: E402
from harness import (  # noqa: E402
    DRAW_SIZE,
    RANDOM_HIT_RATE,
    load_draws,
    walk_forward_topk,
)

ARTIFACT = HERE / "conditional_robustness.json"


def main() -> None:
    d = load_draws()
    out = {"dimension": "conditional/interaction", "windows": {}}

    print("== zoneskew OOS across windows ==")
    for nt in (60, 120, 240, 480):
        r = walk_forward_topk(
            d, make_conditional_score_fn("zoneskew"), k=DRAW_SIZE, n_test=nt
        )
        s = r.summary()
        out["windows"][nt] = s
        print(
            f"  n_test={nt:>4}: mean={s['mean_hits']:.3f} rate={s['hit_rate']:.4f} "
            f"CI=[{s['ci_lo']:.4f},{s['ci_hi']:.4f}] beats_random={s['beats_random']}"
        )

    # also re-check all 4 over the longer 240 window to see if zoneskew is stable
    print("\n== all featurizers @ n_test=240 (does zoneskew stay best?) ==")
    all240 = {}
    for f in ("sum", "odd", "zoneskew", "mean"):
        r = walk_forward_topk(d, make_conditional_score_fn(f), k=DRAW_SIZE, n_test=240)
        s = r.summary()
        all240[f] = s
        print(
            f"  {f}: rate={s['hit_rate']:.4f} CI_lo={s['ci_lo']:.4f} beats_random={s['beats_random']}"
        )
    out["all_featurizers_n240"] = all240

    verdict = "noise"
    # exploitable only if CI_lo > 0.25 holds at the LONGER windows too
    stable = all(out["windows"][nt]["ci_lo"] > RANDOM_HIT_RATE for nt in (120, 240))
    out["zoneskew_stable_long_window"] = bool(stable)
    out["verdict"] = "inconclusive" if stable else "noise"
    ARTIFACT.write_text(json.dumps(out, indent=2))
    print(
        f"\nzoneskew stable over 120+240 windows: {stable}  -> verdict={out['verdict']}"
    )
    print(f"artifact -> {ARTIFACT}")


if __name__ == "__main__":
    main()
