import runpy

import pytest

from gocube_history.benchmarks import DATA_DIR, budget_at, load_external, score_elo, window, with_history

EXTRACT = runpy.run_path(str(DATA_DIR / "extract.py"))


def test_public_budgets_and_rating_scales():
    series = {item["id"]: item for item in load_external()}
    assert len(series) == 14
    assert sum(len(item["points"]) for item in series.values()) == 477
    assert series["rgsc-scratch-az"]["simulation_total"] == 9_600_000_000
    assert series["rgsc-scratch-az"]["points"][5]["sims"] == 2_400_000_000
    assert series["rgsc-continued-az"]["simulation_total"] == 2_560_000_000
    assert series["pgx-go"]["simulation_total"] == 3_355_443_200
    assert series["pytorch-az"]["simulation_total"] == 11_928_397_600
    assert series["pytorch-az"]["intervals"] == []
    assert series["rgsc-scratch-az"]["rating_scale"] != series["rgsc-continued-az"]["rating_scale"]
    assert len({series[key]["rating_scale"] for key in ("pgx-go", "pytorch-az", "mini-az200")}) == 3
    for key in ("rgsc-scratch-ge", "rgsc-continued-rgsc", "mini-az200", "mini-mz200"):
        assert series[key]["simulation_total"] is None
        assert series[key]["intervals"] == []
        assert all(point["sims"] is None for point in series[key]["points"])
    assert series["mini-az200"]["points"][0]["strength"] is None


def test_win_rate_conversion_and_unknown_budget():
    assert score_elo(.5) == 0
    assert score_elo(.8) - score_elo(.6) == pytest.approx(170.3874929)
    assert score_elo(0) is None
    assert score_elo(1) is None
    with pytest.raises(ValueError):
        score_elo(float("nan"))
    rule = {"kind": "nominal", "field": "count", "numerator": 160000, "denominator": 200}
    assert budget_at({}, rule) is None
    assert budget_at({"count": 0}, rule) == 0
    assert budget_at({"count": 200}, rule) == 160000
    with pytest.raises(ValueError):
        budget_at({"count": -1}, rule)


def test_rates_require_multi_checkpoint_observations_and_keep_signed_growth():
    points = [{"x": i, "sims": i * 100_000_000, "strength": elo}
              for i, elo in enumerate([None, 80, 140, 180, 210, 170, 160])]
    intervals = window(points, 3, 300_000_000)
    assert len(intervals) == 1
    assert intervals[0]["first"] == 1 and intervals[0]["last"] == 4
    assert intervals[0]["values"]["1b"] == pytest.approx(1300 / 3)
    assert intervals[0]["values"]["doubling"] == 65
    second = window(points, 3, 200_000_000)[-1]
    assert second["values"]["100m"] == -5
    zero_start = window([dict(p, strength=i) for i, p in enumerate(points[:3])], 3, 1)[0]
    assert "doubling" not in zero_start["values"]


def test_vector_calibration_and_error_band(tmp_path):
    svg = tmp_path / "figure.svg"
    svg.write_text("""<svg xmlns="http://www.w3.org/2000/svg" viewBox="10 20 100 120">
    <g clip-path="url(#panel)">
      <path transform="matrix(2,0,0,-2,10,140)" fill="#123" fill-opacity=".1"
        d="m10,10 20,5 0,10 -20,-5 z"/>
      <path transform="matrix(2,0,0,-2,10,140)" stroke="#123" stroke-width="6"
        d="M10 15H30"/>
    </g>
    <path stroke="#123" stroke-width="6" d="M 0 0 L 1 1"/>
    </svg>""", encoding="utf-8")
    spec = {"colors": {"run": "#123"}, "view_box": [10, 20, 100, 120], "stroke_width": "6",
            "matrix": [2, -2, 10, 140], "x": [[10, 0], [30, 1000]], "y": [[10, 0], [20, 100]],
            "stride": 1000, "end": 1000}
    assert EXTRACT["svg_series"](svg, spec) == {"run": [
        {"x": 0, "y": 50, "lo": 0, "hi": 100},
        {"x": 1000, "y": 50, "lo": 50, "hi": 150},
    ]}
    with pytest.raises(ValueError, match="transform changed"):
        EXTRACT["svg_series"](svg, {**spec, "matrix": [1, -2, 10, 140]})


def test_gocube_points_remain_in_independent_components():
    item = {"key": "cube/M1", "order": 1, "row": {"checkpoint": {"id": "M1"}}}
    budget = {"known": 60, "counts": {"unknown": 1}}
    result = {"totals": {"simulations": budget}, "history": [item], "latest": item["key"],
              "ranked": [{"points": {item["key"]: {"budget": budget, "elo": [y, y-1, y+1]}},
                          "protocol": {"komi": komi, "simulations": 64}, "efficiency": []}
                         for y, komi in [(0, .5), (240, 1.5)]]}
    benchmark = with_history(result, [])
    first, second = benchmark["gocube"]
    assert first["rating_scale"] != second["rating_scale"]
    assert first["points"][0]["y"] == 0
    assert second["points"][0]["y"] == 240
    assert first["points"][0]["partial"]
    assert benchmark["marker"] == budget
