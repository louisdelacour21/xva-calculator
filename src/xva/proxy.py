"""Credit curve of a counterparty: its quoted CDS where there is one, else a proxy by rating, sector and region."""
from pathlib import Path

import numpy as np
import yaml

from .market import ROOT

GRID = yaml.safe_load((Path(ROOT) / "cds_proxy.yaml").read_text(encoding="utf-8"))


def credit_curve(rating: str, sector: str, region: str, quoted_5y_bp: float | None = None, grid: dict = GRID):
    """(tenors, spreads in bp, source). Without a quote: the proxy curve. With a 5Y quote: the proxy's shape scaled
    to that level, the usual way to build a curve from the one liquid point of a thin name."""
    r, s, g = str(rating).strip().upper().rstrip("+-"), str(sector).strip().lower(), str(region).strip().lower()
    for value, table, what in ((r, grid["ratings"], "rating"), (s, grid["sector"], "sector"), (g, grid["region"], "region")):
        if value not in table:
            raise ValueError(f"{what} {value or '(blank)'!r} is not one of {', '.join(table)}")
    tenors = np.array(grid["tenors"], dtype=float)
    bp = np.array(grid["ratings"][r], dtype=float) * grid["sector"][s] * grid["region"][g]
    if quoted_5y_bp is None:
        return tenors, bp, f"proxy {r} × {s} × {g}"
    if not quoted_5y_bp > 0:
        raise ValueError(f"cds_5y_bp {quoted_5y_bp:g} must be positive, or blank for the proxy")
    return tenors, bp * quoted_5y_bp / np.interp(5.0, tenors, bp), "quoted 5Y, proxy shape"
