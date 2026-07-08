"""Verify dashboard.py's element tree with Streamlit's AppTest framework.

Checks (against the real eval_full.json):
  * the plain-language verdict banner is present and contains the win probability,
  * the Plotly trajectory chart is present,
  * both stopping-mode toggle options exist, and switching between them moves
    the stop-point marker in the chart data,
  * the judge-reliability banner is present (this data has the failing verdict),
  * the win-probability metric and length-bias table are still present.

Prints "All UI elements verified" on success; exits non-zero on failure.
"""

import json
import sys

from streamlit.testing.v1 import AppTest


def _stop_marker_x(at: AppTest):
    """Read the stop-point marker's x position out of the Plotly figure spec."""
    charts = at.get("plotly_chart")
    if not charts:
        return None, "plotly chart not found"
    spec = json.loads(charts[0].proto.spec)
    for trace in spec.get("data", []):
        if str(trace.get("name", "")).startswith("stop point"):
            return trace["x"][0], None
    return None, "stop-point marker trace not found in chart data"


def main() -> int:
    at = AppTest.from_file("dashboard.py", default_timeout=60)
    at.run()
    if at.exception:
        print(f"FAIL: dashboard raised: {at.exception[0].value}")
        return 1

    failures = []

    # (a) Verdict banner with the win probability, in plain language.
    infos = [i.value for i in at.info]
    if not any("wins with" in v and "98.0%" in v for v in infos):
        failures.append(f"verdict banner with win probability not found (info: {infos})")
    if not any("treat this cautiously" in v for v in infos):
        failures.append("verdict banner missing the judge-caution clause")

    # (b) Plotly chart present.
    if not at.get("plotly_chart"):
        failures.append("plotly chart (plotly_chart) not found")

    # (c) Toggle present with both modes; switching moves the stop marker.
    if not at.radio:
        failures.append("stopping-mode toggle (st.radio) not found")
    else:
        options = list(at.radio[0].options)
        if options != ["expected-loss", "probability-threshold"]:
            failures.append(f"toggle options wrong: {options}")
        x_loss, err = _stop_marker_x(at)
        if err:
            failures.append(f"[expected-loss] {err}")
        at.radio[0].set_value("probability-threshold").run()
        x_prob, err = _stop_marker_x(at)
        if err:
            failures.append(f"[probability-threshold] {err}")
        if x_loss is not None and x_prob is not None and x_loss == x_prob:
            failures.append(
                f"stop marker did not move when switching modes (both at n={x_loss})"
            )

    # Reliability banner (eval_full.json carries the failing kappa verdict).
    banners = list(at.error) + list(at.warning)
    if not any("reliability" in b.value for b in banners):
        failures.append("judge-reliability warning banner not found")

    # Prior goal's elements must survive the redesign.
    if not [m for m in at.metric if "P(A beats B)" in m.label]:
        failures.append("win-probability metric not found")
    if not at.table:
        failures.append("length-bias table not found")

    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1

    print("All UI elements verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
