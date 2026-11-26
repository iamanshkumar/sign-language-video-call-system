"""Run the local ASL inference service.

  cd model
  PYTHONPATH=src .venv/bin/python -m asl.service            # http://127.0.0.1:8000
  PYTHONPATH=src .venv/bin/python -m asl.service --port 8001

Binds to 127.0.0.1 only: the signer's own browser (on the same computer) is the only client.
"""
from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="Signcall local ASL inference service")
    ap.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 (local only)")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run("asl.service.app:app", host=args.host, port=args.port, log_level="info", ws_max_size=4 * 1024 * 1024)


if __name__ == "__main__":
    main()
