"""System constants. The US terminal runs ONE system, the S&P 500 (owner,
10 Nov 2026). Paresh's three-system machinery (S&P 500, Nano Cap, Combined)
is not carried over; the names below keep the ported engine and pages working
with a single entry. ``SYSTEM_750`` is kept as the identifier the code passes
around; its display name is the S&P 500, and its value "sp1500" is only an
identifier (the first main book was the S&P 1500).
"""

from __future__ import annotations

SYSTEM_750 = "sp1500"
SYSTEMS = (SYSTEM_750,)
SYSTEM_NAMES = {SYSTEM_750: "S&P 500"}
