"""FastAPI app. `python -m mcd.server [--asr mock|faster-whisper] [--port 8000]`"""
from __future__ import annotations
import argparse, asyncio, importlib, json, pathlib
import numpy as np
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .events import EventBus
from .speech.module import SpeechModule
from .speech.transcriber import FasterWhisperTranscriber, MockTranscriber
from . import timeline

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_class(path: str):
    mod, cls = path.split(":")
    return getattr(importlib.import_module(mod), cls)


def build_transcriber(cfg: dict, asr: str | None):
    sc = cfg["speech"]
    asr = asr or sc["asr"]
    if asr == "mock":
        return MockTranscriber()
    bias = "、".join(c["name"] for c in cfg["cards"]) if sc.get("bias_with_card_names") else None
    return FasterWhisperTranscriber(sc["model_size"], sc["device"], sc["compute_type"], sc["language"], bias,
                                    sc.get("cpu_threads", 0))


def create_app(cfg: dict | None = None, asr: str | None = None, transcriber=None) -> FastAPI:
    cfg = cfg or json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    bus = EventBus()
    transcriber = transcriber or build_transcriber(cfg, asr)
    speech = SpeechModule(bus, cfg, cfg["cards"], transcriber)
    plugins = [load_class(p)(bus, cfg) for p in cfg["modules"]]
    for p in plugins:
        p.start()

    app = FastAPI(title="Memory Card Detective – speech demo")
    clients: set[WebSocket] = set()
    loop_holder: dict = {}

    def broadcast(ev):
        data = json.dumps(ev.to_dict(), ensure_ascii=False)
        loop = loop_holder.get("loop")
        if not loop:
            return
        for ws in list(clients):
            asyncio.run_coroutine_threadsafe(_send(ws, data), loop)

    async def _send(ws, data):
        try:
            await ws.send_text(data)
        except Exception:
            clients.discard(ws)

    bus.subscribe(broadcast)

    @app.on_event("startup")
    async def _start():
        loop_holder["loop"] = asyncio.get_running_loop()

        async def ticker():
            while True:
                await asyncio.sleep(1)
                for p in plugins:
                    if hasattr(p, "tick"):
                        p.tick()
        asyncio.create_task(ticker())

    state = {"epoch": 0}  # 每次重設 +1，讓輪詢的程式知道歷史被清掉了

    def reset_session(payload: dict | None = None):
        bus.reset(); speech.reset()
        state["epoch"] += 1
        bus.emit("game", "game.start", payload or {})

    # ── 給沒有 WebSocket 的程式（例如 sim_game）用的 HTTP 介面 ──
    @app.post("/api/reset")
    def http_reset(body: dict | None = Body(default=None)):
        """重設並開始新的一局；body 會成為 game.start 的 payload（例如 rows、cols）。"""
        reset_session(body)
        return {"ok": True, "epoch": state["epoch"]}

    @app.post("/api/event")
    def http_event(body: dict = Body(...)):
        """送一個事件進匯流排：{module, type, payload}，和 WebSocket 的 inject 相同。"""
        ev = bus.emit(body.get("module", "ext"), body["type"], body.get("payload", {}))
        return {"ok": True, "t": ev.t}

    @app.get("/api/events")
    def http_events(since: int = 0):
        """輪詢：回傳第 since 筆之後的事件。epoch 變了代表重設過，要從 0 重新讀。"""
        events = list(bus.history)
        return {"epoch": state["epoch"], "next": len(events),
                "now": bus.now(), "events": [e.to_dict() for e in events[since:]]}

    @app.get("/")
    def index():
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/api/config")
    def get_config():
        return {"cards": cfg["cards"], "categories": cfg.get("categories", {}), "grid": cfg["grid"],
                "asr": type(transcriber).__name__}

    @app.get("/api/history")
    def history():
        return [e.to_dict() for e in bus.history]

    # explicit, user-triggered exports only
    @app.get("/api/export.json")
    def export_json():
        return PlainTextResponse(timeline.export_json(bus), media_type="application/json",
                                 headers={"Content-Disposition": "attachment; filename=session.json"})

    @app.get("/api/export.csv")
    def export_csv():
        return PlainTextResponse(timeline.export_csv(bus), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": "attachment; filename=strategies.csv"})

    @app.get("/api/export_say.csv")
    def export_say_csv():
        return PlainTextResponse(timeline.export_say_csv(bus), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": "attachment; filename=say_check.csv"})

    @app.websocket("/ws")
    async def ws(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        for e in bus.history:
            await ws.send_text(json.dumps(e.to_dict(), ensure_ascii=False))
        loop = asyncio.get_running_loop()
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    pcm = np.frombuffer(msg["bytes"], dtype=np.float32)
                    # Whisper is slow: run off the event loop
                    await loop.run_in_executor(None, speech.push_audio, pcm)
                elif msg.get("text"):
                    m = json.loads(msg["text"])
                    k = m.get("type")
                    if k == "say":                     # typed text -> same path as ASR output
                        speech.handle_text(m["text"], source="typed")
                    elif k == "inject":                # fake/real event from another module
                        e = m["event"]
                        bus.emit(e.get("module", "ext"), e["type"], e.get("payload", {}))
                    elif k == "reset":
                        reset_session(m.get("payload"))
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(ws)

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    app.state.bus, app.state.speech, app.state.plugins = bus, speech, plugins
    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", choices=["mock", "faster-whisper"], default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    uvicorn.run(create_app(asr=a.asr), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
