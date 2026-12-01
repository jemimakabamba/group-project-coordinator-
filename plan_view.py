"""Visual plan panel: turns the two calculators' results into an HTML schedule chart and workload bars.

Inline styles only (no scripts, no external files), so it renders the same anywhere.
SECURITY: every name, date and number that came from a user or a document is escaped or parsed first;
the panel never inserts raw text into HTML.
"""
from __future__ import annotations

import html
from datetime import date

INDIGO, VIOLET, PINK = "#6366f1", "#8b5cf6", "#ec4899"
GRAD = f"linear-gradient(90deg,{INDIGO},{VIOLET} 55%,{PINK})"


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _d(s):
    try:
        return date.fromisoformat(str(s))
    except Exception:
        return None


def _fmt(d: date) -> str:
    return f"{d.strftime('%b')} {d.day}"


def _num(x, default=0.0):
    try:
        v = float(x)
        return v if v == v and abs(v) < 1e9 else default
    except Exception:
        return default


def _hours(v: float) -> str:
    return f"{v:g} h"


def _banner(text: str, tone: str) -> str:
    bg, fg, bd = {"bad": ("#fef2f2", "#991b1b", "#fecaca"), "good": ("#f0fdf4", "#166534", "#bbf7d0"),
                  "info": ("#eef2ff", "#3730a3", "#c7d2fe")}[tone]
    return (f'<div style="background:{bg};color:{fg};border:1px solid {bd};border-radius:12px;'
            f'padding:10px 12px;margin:8px 0;font-size:.9rem;font-weight:600">{text}</div>')


def _title(t: str) -> str:
    return f'<div style="font-weight:800;font-size:1rem;color:#312e81;margin:14px 0 4px">{t}</div>'


def empty_panel() -> str:
    return ('<div style="text-align:center;padding:28px 14px;color:#6b7280;font-size:.95rem">'
            '<div style="font-size:2rem">📊</div>'
            '<div style="font-weight:700;color:#4338ca;margin:6px 0">Your plan appears here</div>'
            'Give me your team, tasks and dates. I will draw the schedule and the workload split.</div>')


def _schedule(s: dict) -> str:
    if not isinstance(s, dict):
        return ""
    if s.get("ok") is False:
        cyc = ", ".join(_e(x) for x in (s.get("tasks_in_cycle") or []))
        return _title("Schedule") + _banner(f"🔁 Circular dependency between: {cyc or 'some tasks'}. Fix it to get a schedule.", "bad")
    sched = s.get("schedule")
    if not isinstance(sched, dict) or not sched:
        return ""
    rows = []
    for name, v in list(sched.items())[:40]:
        a, b = _d((v or {}).get("start")), _d((v or {}).get("finish"))
        if a and b:
            rows.append((str(name), a, b))
    if not rows:
        return ""
    finish = _d(s.get("project_finish")) or max(r[2] for r in rows)
    start = min(r[1] for r in rows)
    deadline = _d(s.get("deadline"))
    end = max([finish] + ([deadline] if deadline else []))
    span = max((end - start).days, 1)
    crit = {str(c) for c in (s.get("critical_path") or [])}
    out = [_title("Schedule")]
    if deadline:
        if s.get("meets_deadline"):
            n = int(_num(s.get("slack_days")))
            tail = f"{n} day{'s' if n != 1 else ''} before" if n else "exactly on"
            out.append(_banner(f"✅ Finishes {_fmt(finish)}, {tail} the deadline ({_fmt(deadline)})", "good"))
        else:
            n = int(_num(s.get("days_late")))
            out.append(_banner(f"⏰ Finishes {_fmt(finish)}, {n} day{'s' if n != 1 else ''} after the deadline ({_fmt(deadline)})", "bad"))
    else:
        out.append(_banner(f"Finishes {_fmt(finish)}", "info"))
    dl_line = ""
    if deadline:
        dl_line = (f'<div title="Deadline" style="position:absolute;left:{(deadline - start).days / span * 100:.2f}%;top:-5px;bottom:-5px;'
                   f'border-left:2px dashed {PINK}"></div>')
    for name, a, b in rows:
        left = (a - start).days / span * 100
        width = max((b - a).days / span * 100, 1.8)
        is_crit = name in crit
        bar = GRAD if is_crit else "#a5b4fc"
        days = (b - a).days
        label = f'{days}d' if width > 9 else ""
        out.append(
            '<div style="display:flex;align-items:center;gap:10px;margin:6px 0">'
            f'<div title="{_e(name)}" style="width:118px;font-size:.84rem;font-weight:600;color:#1f2937;white-space:nowrap;'
            f'overflow:hidden;text-overflow:ellipsis">{_e(name)}</div>'
            '<div style="position:relative;flex:1;height:22px;background:#eef0fb;border-radius:11px">'
            f'<div style="position:absolute;left:{left:.2f}%;width:{width:.2f}%;top:0;bottom:0;border-radius:11px;background:{bar};'
            f'color:#fff;font-size:.72rem;font-weight:700;text-align:center;line-height:22px">{label}</div>'
            f'{dl_line}</div></div>')
    out.append('<div style="display:flex;justify-content:space-between;margin:2px 0 0 128px;font-size:.75rem;color:#6b7280">'
               f'<span>{_fmt(start)}</span><span>{_fmt(end)}</span></div>')
    legend = (f'<span style="display:inline-block;width:10px;height:10px;border-radius:5px;background:{GRAD};margin-right:4px"></span>critical path '
              f'<span style="display:inline-block;width:10px;height:10px;border-radius:5px;background:#a5b4fc;margin:0 4px 0 12px"></span>has slack')
    if deadline:
        legend += f'<span style="display:inline-block;height:12px;border-left:2px dashed {PINK};margin:0 4px 0 12px;vertical-align:middle"></span>deadline'
    out.append(f'<div style="margin-top:8px;font-size:.75rem;color:#6b7280">{legend}</div>')
    return "".join(out)


def _workload(w: dict) -> str:
    if not isinstance(w, dict):
        return ""
    load = w.get("load_hours")
    if not isinstance(load, dict) or not load:
        return ""
    cap = w.get("capacity_hours") if isinstance(w.get("capacity_hours"), dict) else {}
    over = w.get("over_capacity") if isinstance(w.get("over_capacity"), dict) else {}
    assigned = w.get("assignments") if isinstance(w.get("assignments"), dict) else {}
    members = list(load.items())[:40]
    scale = max([_num(v) for _, v in members] + [_num(cap.get(n)) for n, _ in members] + [1.0])
    out = [_title("Workload split")]
    if over:
        txt = ", ".join(f"{_e(n)} +{_hours(_num(h))}" for n, h in list(over.items())[:10])
        out.append(_banner(f"⚠️ Over capacity: {txt}", "bad"))
    else:
        out.append(_banner("✅ Everyone is within their available hours", "good"))
    for name, hrs in members:
        h = _num(hrs)
        c = _num(cap.get(name), 0.0) if name in cap else 0.0
        within = min(h, c) if c else h
        extra = max(h - c, 0.0) if c else 0.0
        seg = f'<div style="width:{within / scale * 100:.2f}%;background:{GRAD};height:100%"></div>'
        if extra:
            seg += f'<div style="width:{extra / scale * 100:.2f}%;background:#ef4444;height:100%"></div>'
        tick = (f'<div title="Capacity" style="position:absolute;left:{c / scale * 100:.2f}%;top:-4px;bottom:-4px;border-left:2px solid #312e81"></div>'
                if c else "")
        chips = "".join(
            f'<span style="display:inline-block;background:#eef2ff;color:#3730a3;border-radius:8px;padding:1px 8px;margin:2px 4px 0 0;font-size:.72rem">{_e(t)}</span>'
            for t in (assigned.get(name) or [])[:12])
        note = f' <span style="color:#dc2626">(+{_hours(extra)})</span>' if extra else ""
        out.append(
            '<div style="margin:8px 0">'
            '<div style="display:flex;align-items:center;gap:10px">'
            f'<div title="{_e(name)}" style="width:118px;font-size:.84rem;font-weight:700;color:#1f2937;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{_e(name)}</div>'
            '<div style="position:relative;flex:1;height:18px;background:#eef0fb;border-radius:9px">'
            f'<div style="display:flex;height:100%;border-radius:9px;overflow:hidden">{seg}</div>{tick}</div>'
            '</div>'
            f'<div style="margin-left:128px;font-size:.8rem;color:#374151;margin-top:3px"><b>{_hours(h)}</b>{" of " + _hours(c) if c else ""}{note}</div>'
            f'<div style="margin-left:128px">{chips}</div></div>')
    return "".join(out)


def render_panel(workload=None, schedule=None) -> str:
    """HTML for the plan panel. Never raises: any problem falls back to the empty panel."""
    try:
        parts = [_schedule(schedule) if schedule else "", _workload(workload) if workload else ""]
        body = "".join(p for p in parts if p)
        if not body:
            return empty_panel()
        return f'<div style="padding:4px 4px 10px">{body}</div>'
    except Exception:
        return empty_panel()
