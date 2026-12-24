from src.loaders import nasdaq

ROW = {"date": "12/23/2026", "close": "$27.29", "high": "$27.40", "low": "$27.13", "volume": "1,000"}


def _serve(monkeypatch, name):
    asked = []

    def get_json(path, params=None):
        asked.append(path)
        return {"data": {"tradesTable": {"rows": [ROW]}} if f"/{name}/" in path else None}

    monkeypatch.setattr(nasdaq, "get_json", get_json)
    return asked


def test_a_share_class_is_asked_for_by_its_second_spelling(monkeypatch):
    _serve(monkeypatch, "BF%25sl%25B")
    h = nasdaq.history("BF-B", "2026-12-01", "2026-12-24")
    assert h["Symbol"].tolist() == ["BF-B"] and h["Close"].tolist() == [27.29]


def test_an_ordinary_symbol_is_asked_for_once(monkeypatch):
    asked = _serve(monkeypatch, "none")
    assert nasdaq.history("CFR", "2026-12-01", "2026-12-24").empty and len(asked) == 1
