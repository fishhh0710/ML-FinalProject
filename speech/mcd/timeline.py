"""Strategy timeline aggregator + explicit exporters (never auto-writes files)."""
from __future__ import annotations
import csv, io, json
from .events import Event, EventBus


def strategy_rows(bus: EventBus) -> list[dict]:
    return [{"t": round(e.t, 2), "module": e.module, **e.payload} for e in bus.history if e.type == "strategy"]


def export_json(bus: EventBus) -> str:
    return json.dumps([e.to_dict() for e in bus.history], ensure_ascii=False, indent=1)


def export_csv(bus: EventBus) -> str:
    rows = strategy_rows(bus)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["t", "module", "strategy", "confidence", "evidence"])
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in w.fieldnames})
    return buf.getvalue()
