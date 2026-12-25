import pandas as pd

from scripts.audit_nasdaq import compare

DAYS = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"])


def _s(*v):
    return pd.Series(v, index=DAYS, dtype=float)


def test_a_split_after_a_former_member_left_is_not_a_disagreement():
    ours, theirs = _s(1.0, 1.1, 1.2), _s(10.0, 11.0, 12.0)
    assert compare(ours, theirs, former=True)["within"] == 3
    assert compare(ours, theirs)["within"] == 0            # a current member's is ours to fix


def test_an_event_inside_a_former_members_history_still_disagrees():
    assert compare(_s(2.0, 1.1, 1.2), _s(10.0, 11.0, 12.0), former=True)["within"] == 2


def test_a_few_answers_are_not_a_pass(monkeypatch, tmp_path):
    # 2 of 10 symbols answered and agreed: the run passed with "100% within 0.5%".
    from scripts import audit_nasdaq as an

    syms = [f"S{i}" for i in range(10)]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "universe.csv").write_text("Yahoo\n" + "\n".join(syms) + "\n")
    long = pd.concat([pd.DataFrame({"Date": DAYS, "Symbol": s, "Close": 10.0}) for s in syms])
    monkeypatch.setattr(an, "ROOT", str(tmp_path))
    monkeypatch.setattr(an, "EXCEPTIONS", str(tmp_path / "none.csv"))
    monkeypatch.setattr(an, "DELAY_S", 0)
    monkeypatch.setattr(an.ps, "read_long", lambda start: long)
    monkeypatch.setattr("scripts.audit_prices.within_membership", lambda x: x)
    answers = {"S0", "S1"}

    def history(sym, start, end):
        if sym not in answers:
            raise an.nasdaq.NasdaqUnavailable("timed out")
        return _s(10.0, 10.0, 10.0)
    monkeypatch.setattr(an, "nasdaq_history", history)
    assert an.main(["--sample", "10", "--seed", "1"]) == 1
    answers |= set(syms)
    (tmp_path / "reports").rename(tmp_path / "earlier")
    assert an.main(["--sample", "10", "--seed", "1"]) == 0
    answers.clear()
    (tmp_path / "reports").rename(tmp_path / "earlier2")
    assert an.main(["--sample", "10", "--seed", "1"]) == 1
    # Delisted former members nobody serves do not fail a run whose members were served.
    (tmp_path / "data" / "universe.csv").write_text("Yahoo\nS0\nS1\nS2\n")
    answers |= {"S0", "S1", "S2"}
    (tmp_path / "reports").rename(tmp_path / "earlier3")
    assert an.main(["--sample", "10", "--seed", "1"]) == 0
