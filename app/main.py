"""App entry point: one server on one port.

  /        -> Gradio web UI
  /api/*   -> REST API
  /docs    -> Swagger API docs

Run:  python -m app.main            (or: uvicorn app.main:app --host 0.0.0.0 --port 7860)
      python -m app.main --share    (UI only, with a temporary public *.gradio.live link)
"""
import argparse

import gradio as gr
import uvicorn
from fastapi import FastAPI

from app import config
from app.api import router
from app.ui import UPLOAD_TIMER_JS, build_ui

app = FastAPI(title="Document QA Bot", version="1.0.0", description="RAG question answering over your documents.")
app.include_router(router)
app = gr.mount_gradio_app(app, build_ui(), path="/", head=UPLOAD_TIMER_JS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Launch the Gradio UI with a public share link")
    args = parser.parse_args()

    if args.share:
        build_ui().launch(server_name=config.HOST, server_port=config.PORT, share=True, head=UPLOAD_TIMER_JS)
    else:
        # proxy_headers lets it work correctly behind reverse proxies / tunnels.
        uvicorn.run(app, host=config.HOST, port=config.PORT, proxy_headers=True, forwarded_allow_ips="*")
