"""Streamlit leaves an argument whose name starts with "_" out of a cache key. A
function told its data only through such arguments returns its first answer for
every input (25 Dec 2026: "Is the market in an uptrend?" kept yesterday's basis,
and would have shown one universe's answer for another)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _cached(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any("cache_data" in ast.unparse(d) or "cache_resource" in ast.unparse(d) for d in node.decorator_list):
                yield node


def test_no_cached_function_hides_its_key():
    bad = []
    for path in [ROOT / "app.py", *sorted((ROOT / "src").rglob("*.py"))]:
        for fn in _cached(ast.parse(path.read_text())):
            names = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
            hidden = [n for n in names if n.startswith("_")]
            keyish = [n for n in hidden if any(w in n for w in ("key", "hash", "fingerprint", "revision", "version"))]
            if keyish or (hidden and len(hidden) == len(names)):
                bad.append(f"{path.relative_to(ROOT)}:{fn.lineno} {fn.name}({', '.join(names)})")
    assert not bad, "\n".join(bad)


def test_the_market_answers_change_with_their_inputs():
    import numpy as np
    import pandas as pd

    from src.ui.views import market_questions_view as v

    days = pd.bdate_range("2024-01-02", periods=600)
    up = pd.Series(np.linspace(100, 200, 600), index=days)
    px = pd.DataFrame({f"S{i}": up * (1 + i / 50) for i in range(8)})
    industry = pd.Series("Software", index=px.columns)

    def trend(size):
        key = v._inputs_key(px, up, size, industry)
        return {m.name: m.now for m in v._answers(key, px, industry, up, size)[1].measures}

    rising, falling = trend({"S&P 400": up}), trend({"S&P 400": up[::-1].set_axis(days)})
    name = "S&P 400 against its 10-month average"
    assert rising[name] > 0 > falling[name]
