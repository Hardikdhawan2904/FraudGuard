import asyncio
import json
from fastapi import WebSocket, WebSocketDisconnect
from data.generator import generate_realtime_transaction
from state import app_state

MAX_STORED = 1200


async def websocket_transactions(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            tx = generate_realtime_transaction()
            app_state["transactions"].insert(0, tx)
            if len(app_state["transactions"]) > MAX_STORED:
                app_state["transactions"] = app_state["transactions"][:MAX_STORED]

            await websocket.send_text(json.dumps(tx))
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
