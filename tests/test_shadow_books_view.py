import json

from src.ui.views.track_record_view import SHADOW_BOOKS, shadow_books_frame


def test_shadow_books_frame_reads_every_shadow(tmp_path):
    (tmp_path / "data").mkdir()
    months = {"2026-10": {"shadow": 0.02, "f2_book": 0.03, "j6_book": 0.02, "strategy": 0.01, "live_book": 0.01,
                          "benchmark": -0.01},
              "2026-11": {"shadow": 0.01, "f2_book": -0.02, "j6_book": 0.01, "strategy": 0.02, "live_book": 0.02,
                          "benchmark": 0.005}}
    for path, _field, _name in SHADOW_BOOKS:
        (tmp_path / path).write_text(json.dumps({"months": months}))
    df, totals = shadow_books_frame(str(tmp_path))
    assert list(df.columns) == ["Live book", *[n for _p, _f, n in SHADOW_BOOKS], "S&P 500"]
    assert list(df.index) == ["2026-10", "2026-11"]
    assert abs(totals["F2 (by size)"] - (1.03 * 0.98 - 1)) < 1e-12
    assert abs(totals["Live book"] - (1.01 * 1.02 - 1)) < 1e-12


def test_no_shadow_files_is_empty(tmp_path):
    df, totals = shadow_books_frame(str(tmp_path))
    assert df.empty and totals == {}


def test_the_committed_shadows_load():
    df, totals = shadow_books_frame(".")
    assert len(df.columns) == 7 and len(df) >= 10


def test_render_has_no_period_fstring_format():
    # Period.__format__ rejects a date spec (crashed the Portfolio page once).
    src = open("src/ui/views/track_record_view.py", encoding="utf-8").read()
    body = src[src.index("def render_shadow_books"):]
    assert "freq='M'):%" not in body


def test_the_two_size_weighted_books_differ_only_in_how_they_hold():
    import scripts.update_shadow_f2 as u
    from src.engine.track_record import TRACK_RECORD_CONFIG as cfg
    assert u.holding_rules(cfg, monthly=True) == {}               # back to target every month
    live = u.holding_rules(cfg, monthly=False)
    assert live["hold_cap"] == cfg["hold_cap"] and live["weight_reset_months"] == (3, 9)
    a, b = (json.load(open(f"data/{f}"))["months"] for f, _from, _m in u.BOOKS)
    # The live rules part from a monthly reset at the 30 Nov 2026 signal, not before.
    for k in (k for k in a if k <= "2026-11"):
        assert a[k]["f2_book"] == b[k]["f2_book"]
    assert all(r["replayed"] for k, r in b.items() if k < "2027-01")


def test_a_heading_over_percentages_sits_right_whatever_its_name(monkeypatch):
    import pandas as pd
    from src.ui import theme
    seen = []
    monkeypatch.setattr(theme.st, "iframe", lambda h, **k: seen.append(h))
    theme.render_saas_table(pd.DataFrame({"Month": ["Jan 2026"], "F2 monthly": ["+1.0%"]}))
    html = "".join(seen)
    assert '<th class="th-right">F2 monthly</th>' in html and '<th class="th-left">Month</th>' in html
