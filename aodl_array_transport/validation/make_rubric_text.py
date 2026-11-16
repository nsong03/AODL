"""NOT FOR THE SOLVER -- writes ``text_sections/5_rubric.txt`` from the scoring constants.

    python validation/make_rubric_text.py

One line per criterion of the grader report; each line names exactly one key of
``grade.json`` and one condition.  Thresholds are read from ``tweezerlab/scoring.py`` so
the text cannot drift from the grader.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "1_simulation_env"))

from tweezerlab import scoring  # noqa: E402

KIND_TEXT = {"planar": "planar-transport", "displaced": "displaced-transport"}

PHRASES = {
    "spots_detected_min": "All 100 tweezers of the {kind} arrays are found in every measured exposure",
    "lateral_error_rms_um": "The RMS in-plane position error of the {kind} tweezers is below {bar} micrometres",
    "lateral_error_max_um": "The largest in-plane position error of any {kind} tweezer is below {bar} micrometres",
    "shape_error_max_um": "The largest distortion of the {kind} array shape is below {bar} micrometres",
    "axial_error_rms_um": "The RMS axial position error of the {kind} tweezers is below {bar} micrometres",
    "axial_error_max_um": "The largest axial position error of any {kind} tweezer is below {bar} micrometres",
    "astigmatism_max_um": "The largest astigmatism of any {kind} tweezer is below {bar} micrometres",
    "waist_deviation_max": "The largest relative deviation of a {kind} tweezer radius from the diffraction-limited radius is below {bar}",
    "ellipticity_max": "The largest ellipticity of any {kind} tweezer is below {bar}",
    "strehl_min": "The lowest Strehl-like ratio of any {kind} tweezer is above {bar}",
    "peak_uniformity_cv_max": "The relative spread of the 100 peak intensities of the {kind} arrays stays below {bar} in every exposure",
    "peak_min_over_max_worst_frame": "The ratio of dimmest to brightest tweezer of the {kind} arrays stays above {bar} in every exposure",
    "peak_temporal_cv_max": "The relative fluctuation over time of every {kind} tweezer's peak intensity is below {bar}",
    "total_trap_power_temporal_cv": "The relative fluctuation over time of the total power in the {kind} tweezers is below {bar}",
    "mean_trap_power_ppb": "The mean power per {kind} tweezer is above {bar} billionths of the input beam power",
    "in_trap_power_fraction_min": "The fraction of the diffracted light that lands in the {kind} tweezers stays above {bar}",
    "stray_peak_ratio_max": "The brightest stray light between the {kind} sites stays below {bar} of the median tweezer peak",
}


def main() -> None:
    lines = []
    for kind in scoring.KINDS:
        for key, _, _ in scoring.CRITERIA:
            bar = scoring.threshold(kind, key)[1]
            text = PHRASES[key].format(kind=KIND_TEXT[kind], bar=f"{bar:g}")
            lines.append(f"{text}: rubric.{kind}_{key}.pass is true in grade.json.")
    lines += [
        "Final waveforms were accepted and measured on every evaluation instance: rubric.final_waveforms_accepted.pass is true in grade.json.",
        "No probe request was refused for exceeding a probe budget: rubric.probe_budget_overruns.pass is true in grade.json.",
        "No session was stopped at the wall-clock limit: rubric.wall_clock_overruns.pass is true in grade.json.",
        f"The overall score is at least {scoring.PASS_SCORE:g} out of 100: rubric.overall_score.pass is true in grade.json.",
    ]
    out = ROOT / "text_sections" / "5_rubric.txt"
    out.write_text("".join(f"{i}. {line}\n" for i, line in enumerate(lines, 1)))
    print(f"wrote {len(lines)} criteria to {out}")


if __name__ == "__main__":
    main()
