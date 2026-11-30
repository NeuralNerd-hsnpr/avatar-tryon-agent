"""Self-contained HTML report: per-job gallery (product, model, first try, final), QA chips, summary tables."""

from __future__ import annotations

import base64
import html
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .types import Checks

CHECKS = ("colour", "pattern", "length", "preservation", "bleed")


@dataclass
class Panel:
    label: str
    image: np.ndarray
    checks: Checks | None = None
    note: str | None = None


@dataclass
class Row:
    job_id: str
    product: np.ndarray
    model: np.ndarray
    panels: list[Panel] = field(default_factory=list)
    meta: str = ""


def _img(a: np.ndarray, h: int) -> str:
    im = Image.fromarray(a)
    im.thumbnail((10_000, h))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" height="{h}">'


def _chips(c: Checks | None) -> str:
    if c is None:
        return ""
    chips = "".join(f'<span class="chip {"ok" if c.passes.get(k) else "bad"}">{k}</span>'
                    for k in CHECKS if k in c.passes)
    nums = []
    if c.colour_de is not None:
        nums.append(f"ΔE {c.colour_de:.1f}")
    if c.texture_chi2 is not None:
        nums.append(f"pattern {c.texture_chi2:.2f}")
    if c.print_match is not None:
        nums.append(f"print {c.print_match:.2f}")
    if c.length_err is not None:
        nums.append(f"hem ±{c.length_err:.2f}")
    sep = " · "
    return f'<div class="chips">{chips}</div><div class="nums">{sep.join(nums)}</div>'


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, float_format=lambda v: f"{v:.2f}", border=0, classes="tbl", na_rep="–")


CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Inter,Roboto,sans-serif;color:#1d1d1f;max-width:1180px;margin:32px auto;padding:0 20px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:30px 0 8px}.sub{color:#6e6e73}
.banner{background:#f2f7ff;border:1px solid #b9d3f5;padding:10px 14px;border-radius:8px;margin:16px 0}
.tbl{border-collapse:collapse;width:100%;font-size:13px}.tbl th,.tbl td{padding:6px 8px;border-bottom:1px solid #e5e5ea;text-align:left}
.tbl th{background:#f5f5f7}.row{border:1px solid #e5e5ea;border-radius:10px;padding:12px;margin:12px 0}
.grid{display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap}.cell{text-align:center}.lbl{font-weight:600;margin-bottom:4px}
.chips{margin-top:4px}.chip{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;margin:1px}
.ok{background:#e3f6e8;color:#1b7f3b}.bad{background:#fde8e8;color:#b42318}.nums{color:#6e6e73;font-size:11px}
.note{font-size:12px;margin-top:2px}.meta{color:#6e6e73;font-size:12px;margin-left:8px}code{background:#f5f5f7;padding:1px 4px;border-radius:4px}
"""


def build_report(title: str, rows: list[Row], manifest: dict[str, Any], tables: dict[str, pd.DataFrame] | None = None,
                 notes: list[str] | None = None, demo: bool = False) -> str:
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style>",
           f"</head><body><h1>{html.escape(title)}</h1>",
           f"<div class='sub'>generator <code>{html.escape(str(manifest.get('generator')))}</code> · config "
           f"<code>{manifest.get('config_hash')}</code> · git <code>{manifest.get('git_sha')}</code> · "
           f"{manifest.get('created_utc')}</div>"]
    if demo:
        out.append("<div class='banner'><b>Demo profile.</b> Synthetic catalog and a CPU try-on simulator with the same "
                   "defect types as real try-on models, so the QA checks, repairs, agent and report run anywhere. "
                   "Real images come from the Leffa notebook.</div>")
    out += [f"<p>{html.escape(n)}</p>" for n in notes or []]
    for name, df in (tables or {}).items():
        out += [f"<h2>{html.escape(name)}</h2>", _table(df)]
    out.append("<h2>Jobs</h2>")
    for r in rows:
        cells = (f"<div class='cell'><div class='lbl'>product</div>{_img(r.product, 200)}</div>"
                 f"<div class='cell'><div class='lbl'>model</div>{_img(r.model, 200)}</div>")
        for p in r.panels:
            cells += (f"<div class='cell'><div class='lbl'>{html.escape(p.label)}</div>{_img(p.image, 260)}{_chips(p.checks)}"
                      + (f"<div class='note'>{html.escape(p.note)}</div>" if p.note else "") + "</div>")
        out.append(f"<div class='row'><b>{html.escape(r.job_id)}</b><span class='meta'>{html.escape(r.meta)}</span>"
                   f"<div class='grid'>{cells}</div></div>")
    out.append("</body></html>")
    return "\n".join(out)


def write(text: str, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p
