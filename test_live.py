#!/usr/bin/env python3
"""Minimal server for testing live endpoints only."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'vision-platform/services/inference-service'))

from fastapi import FastAPI
from fastapi.responses import FileResponse
from api.live import router as live_router

app = FastAPI(title="VisioVia Live Test")
app.include_router(live_router)

BASE_DIR = os.path.join(os.path.dirname(__file__), 'vision-platform/services/inference-service')
STATIC_DIR = os.path.join(BASE_DIR, "static")

if os.path.isdir(STATIC_DIR):
    from fastapi.staticfiles import StaticFiles
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def dashboard():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

if __name__ == "__main__":
    import uvicorn
    import signal
    import sys
    
    def signal_handler(sig, frame):
        print("Shutting down...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)