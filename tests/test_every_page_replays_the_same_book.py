"""Every page that shows the model book must replay it on the same closes.

25 Dec 2026: Portfolio passed today's members only, the other pages former members
too, so Portfolio held COST and RVTY where Actions held AES and LH, and December read
+2.05% against the record's +1.89%.
"""
import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app.py"
# The first argument of each of these reaches model_record.record_run.
FIRST = {"render_portfolio_view": 0, "render_dashboard_view": 1, "render_actions_view": 1, "current_book": 0}


def test_every_caller_passes_the_deep_closes():
    seen = {}
    for node in ast.walk(ast.parse(APP.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FIRST:
            arg = node.args[FIRST[node.func.id]]
            seen[node.func.id] = arg.id if isinstance(arg, ast.Name) else ast.dump(arg)
    assert seen == dict.fromkeys(FIRST, "deep_adj_close")
