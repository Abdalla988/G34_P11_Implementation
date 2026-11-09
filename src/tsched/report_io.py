"""Exports: schedule tables (CSV), per-team views and HTML calendars.

PROVENANCE: AI-generated educational reference (Claude, Anthropic, November 2026).
Not for submission as assessed student work.
"""
from __future__ import annotations

import csv
import html
from pathlib import Path

import numpy as np

from .constraints import Evaluation, evaluate
from .instance import SLOT_CLASSES, Instance
from .schedule import Schedule

CLASS_COLOURS = {"afternoon": "#E8F1FB", "evening": "#FFF4DD", "prime": "#F3E6FA"}


def schedule_rows(inst: Instance, s: Schedule) -> list[dict]:
    rows = []
    for r in range(s.home.shape[0]):
        for m in np.argsort(s.slot[r], kind="stable"):
            h, a, sl = int(s.home[r, m]), int(s.away[r, m]), int(s.slot[r, m])
            dt = inst.slot_datetime(r, sl)
            rows.append({"round": r + 1, "round_type": inst.round_template[r],
                         "date": dt.date().isoformat(), "kick_off": dt.strftime("%a %H:%M"),
                         "slot_class": SLOT_CLASSES[int(inst.slot_class[r, sl])],
                         "home": inst.teams[h], "away": inst.teams[a],
                         "venue": inst.venues[inst.home_venue[h]]})
    return rows


def write_schedule_csv(inst: Instance, s: Schedule, path: str | Path) -> None:
    rows = schedule_rows(inst, s)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_schedule_csv(inst: Instance, path: str | Path) -> Schedule:
    """Rebuild arrays from a CSV written by write_schedule_csv (used by `validate`)."""
    tidx = {t: i for i, t in enumerate(inst.teams)}
    R, M = inst.R, inst.M
    s = Schedule(np.zeros((R, M), np.int64), np.zeros((R, M), np.int64),
                 np.zeros((R, M), np.int64))
    fill = [0] * R
    with open(path) as f:
        for row in csv.DictReader(f):
            r = int(row["round"]) - 1
            labels = [inst.slot_label(r, k) for k in range(int(inst.n_slots[r]))]
            m = fill[r]
            fill[r] += 1
            s.home[r, m] = tidx[row["home"]]
            s.away[r, m] = tidx[row["away"]]
            s.slot[r, m] = labels.index(row["kick_off"])
    return s


def _violation_cells(inst: Instance, s: Schedule):
    """(round, match) cells involved in hard violations, for highlighting."""
    R, M = s.home.shape
    rr = np.arange(R)[:, None]
    bad = {}
    venue = inst.home_venue_arr[s.home]
    day = inst.slot_day[rr, s.slot]
    for r in range(R):
        seen = {}
        for m in range(M):
            k = (int(venue[r, m]), int(day[r, m]))
            if k in seen:
                bad[(r, m)] = "ground clash"
                bad[(r, seen[k])] = "ground clash"
            seen[k] = m
            if inst.blackout[venue[r, m], r]:
                bad[(r, m)] = "blackout"
    t = inst.slot_time[rr, s.slot]
    tt = np.full((inst.n, R), np.nan)
    tt[s.home, rr] = t
    tt[s.away, rr] = t
    for team in range(inst.n):
        for r in range(1, R):
            if tt[team, r] - tt[team, r - 1] < inst.min_rest_hours:
                m = int(np.nonzero((s.home[r] == team) | (s.away[r] == team))[0][0])
                bad.setdefault((r, m), "short rest")
    return bad


def calendar_html(inst: Instance, s: Schedule, title: str, ev: Evaluation | None = None,
                  note: str = "", source: str = "") -> str:
    ev = ev or evaluate(inst, s, True)
    bad = _violation_cells(inst, s)
    css = """
    body{font-family:Arial,'Liberation Sans',sans-serif;margin:18px;color:#1d2433;background:#fff}
    h1{font-size:20px;margin:0 0 4px} .sub{color:#555;font-size:12px;margin-bottom:10px}
    table{border-collapse:collapse;font-size:11px;width:100%} th,td{border:1px solid #cfd6e4;padding:3px 5px;vertical-align:top}
    th{background:#24324a;color:#fff;font-weight:600} td.rd{white-space:nowrap;background:#f4f6fa}
    .m{margin:1px 0;padding:1px 3px;border-radius:3px} .bad{outline:2px solid #c0392b;background:#fdecea!important}
    .kpi{display:flex;gap:14px;font-size:12px;margin:6px 0 10px;flex-wrap:wrap} .kpi div{background:#f4f6fa;padding:4px 8px;border-radius:4px}
    .legend span{display:inline-block;padding:1px 6px;margin-right:6px;border-radius:3px;font-size:11px}
    .wm{margin-top:10px;font-size:10px;color:#8a8f99;text-align:right}
    """
    max_slots = int(inst.n_slots.max())
    head = "".join(f"<th>Slot {k + 1}</th>" for k in range(max_slots))
    rows = []
    for r in range(inst.R):
        cells = [[] for _ in range(max_slots)]
        for m in range(inst.M):
            sl = int(s.slot[r, m])
            h, a = int(s.home[r, m]), int(s.away[r, m])
            cls = SLOT_CLASSES[int(inst.slot_class[r, sl])]
            flag = bad.get((r, m))
            txt = (f"{html.escape(inst.teams[h])} v {html.escape(inst.teams[a])}"
                   f"<br><small>{html.escape(inst.venues[inst.home_venue[h]])}"
                   f"{' - ' + flag if flag else ''}</small>")
            cells[sl].append(f'<div class="m{" bad" if flag else ""}" '
                             f'style="background:{CLASS_COLOURS[cls]}">{txt}</div>')
        tds = []
        for k in range(max_slots):
            lab = inst.slot_label(r, k) if k < inst.n_slots[r] else ""
            inner = "".join(cells[k])
            tds.append(f"<td><b>{lab}</b>{inner}</td>" if lab else "<td></td>")
        rows.append(f'<tr><td class="rd">R{r + 1}<br>{inst.round_dates[r]}<br>'
                    f'{inst.round_template[r]}</td>{"".join(tds)}</tr>')
    legend = "".join(f'<span style="background:{c}">{k}</span>' for k, c in CLASS_COLOURS.items())
    kpi = (f"<div>Penalty {ev.penalty:.2f}</div><div>Hard violations {ev.hard_total}</div>"
           f"<div>Rest deficit {ev.S1_rest_deficit_days:.2f} d</div>"
           f"<div>Rest mismatch {ev.S2_rest_mismatch_days:.2f} d</div>"
           f"<div>Slot spread {ev.S3_slot_spread:.0f}</div><div>Breaks {ev.S4_breaks}</div>"
           f"<div>Min rest {ev.min_rest_hours:.1f} h</div>")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body><h1>{html.escape(title)}</h1>"
            f"<div class='sub'>{html.escape(inst.name)} - {inst.n} teams, {inst.R} rounds, "
            f"{len(inst.venues)} grounds, {len(inst.blackouts)} blackouts. {html.escape(note)}</div>"
            f"<div class='kpi'>{kpi}</div><div class='legend'>Slot class: {legend}"
            f"<span style='outline:2px solid #c0392b'>hard violation</span></div><br>"
            f"<table><tr><th>Round</th>{head}</tr>{''.join(rows)}</table>"
            f"<div class='wm'>{('Data: ' + html.escape(source) + ' | ') if source else ''}"
            f"AI-generated reference output (tsched) - not for submission</div>"
            f"</body></html>")


def team_view_html(inst: Instance, s: Schedule, title: str, source: str = "") -> str:
    """Team x round grid: H/A, kick-off and rest hours, coloured by slot class."""
    R = inst.R
    rr = np.arange(R)[:, None]
    t = inst.slot_time[rr, s.slot]
    tt = np.full((inst.n, R), np.nan)
    tt[s.home, rr] = t
    tt[s.away, rr] = t
    cls_tr = np.zeros((inst.n, R), dtype=int)
    cls_tr[s.home, rr] = inst.slot_class[rr, s.slot]
    cls_tr[s.away, rr] = inst.slot_class[rr, s.slot]
    home = np.zeros((inst.n, R), dtype=bool)
    home[s.home, rr] = True
    css = ("body{font-family:Arial,'Liberation Sans',sans-serif;margin:16px;font-size:14px}"
           "table{border-collapse:collapse}td,th{border:1px solid #cfd6e4;padding:3px 5px;"
           "text-align:center}th{background:#24324a;color:#fff}.short{color:#c0392b;font-weight:700}"
           ".wm{margin-top:8px;font-size:10px;color:#8a8f99}")
    head = "".join(f"<th>R{r + 1}</th>" for r in range(R))
    body = []
    for team in range(inst.n):
        tds = []
        for r in range(R):
            gap = tt[team, r] - tt[team, r - 1] if r else None
            g = "" if gap is None else (f"<br><span class='{'short' if gap < inst.comfort_rest_hours else ''}'>"
                                        f"{gap:.0f}h</span>")
            colour = CLASS_COLOURS[SLOT_CLASSES[cls_tr[team, r]]]
            tds.append(f"<td style='background:{colour}'>{'H' if home[team, r] else 'A'}{g}</td>")
        body.append(f"<tr><th>{html.escape(inst.teams[team])}</th>{''.join(tds)}</tr>")
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body><h3>{html.escape(title)}</h3>"
            f"<p>H/A per round, rest hours since the previous match (red: below "
            f"{inst.comfort_rest_hours:.0f} h); cell colour = slot class.</p>"
            f"<table><tr><th>Team</th>{head}</tr>{''.join(body)}</table>"
            f"<div class='wm'>{('Data: ' + html.escape(source) + ' | ') if source else ''}"
            f"AI-generated reference output (tsched) - not for submission</div>"
            f"</body></html>")


def html_to_png(html_path: str | Path, png_path: str | Path, width: int = 1500) -> None:
    """Render an HTML file to PNG with headless Chrome (playwright)."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome")
        pg = b.new_page(viewport={"width": width, "height": 400}, device_scale_factor=1.5)
        pg.goto(Path(html_path).resolve().as_uri())
        # crop to the content: shrink-wrap the body and screenshot that element only
        pg.add_style_tag(content="body{display:inline-block}")
        pg.locator("body").screenshot(path=str(png_path))
        b.close()
