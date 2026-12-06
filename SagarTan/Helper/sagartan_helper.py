"""SagarTan transcription helper.

Speaks JSON lines over stdin/stdout with the SagarTan app:

  -> {"id": 1, "cmd": "load", "kind": "raj", "path": "/model/dir"}
  <- {"id": 1, "ok": true}
  -> {"id": 2, "cmd": "transcribe", "audio": "/tmp/x.f32"}   # raw float32 LE, 16 kHz mono
  <- {"id": 2, "ok": true, "text": "..."}

Anything a library prints goes to stderr so stdout stays clean.
"""

import json
import os
import sys
import traceback

# Keep a private handle on the real stdout, then point fd 1 at stderr.
_out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np  # noqa: E402

SAMPLE_RATE = 16000


class RajBackend:
    """aungzaythant/Raj-1.7B — Qwen3-ASR fine-tune, MLX on Apple Silicon."""

    def __init__(self, model_dir):
        from mlx_qwen3_asr import Session

        self.session = Session(model=model_dir)

    def transcribe(self, wav):
        if len(wav) < SAMPLE_RATE // 2:
            return ""
        return self.session.transcribe(wav).text.strip()


BACKENDS = {"raj": RajBackend}


def reply(msg):
    _out.write(json.dumps(msg, ensure_ascii=False) + "\n")
    _out.flush()


def main():
    backend = None
    loaded = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        rid = msg.get("id")
        try:
            cmd = msg["cmd"]
            if cmd == "ping":
                reply({"id": rid, "ok": True})
            elif cmd == "load":
                key = (msg["kind"], msg["path"])
                if key != loaded:
                    backend = None
                    backend = BACKENDS[msg["kind"]](msg["path"])
                    loaded = key
                reply({"id": rid, "ok": True})
            elif cmd == "transcribe":
                if backend is None:
                    raise RuntimeError("No model loaded")
                wav = np.fromfile(msg["audio"], dtype="<f4")
                reply({"id": rid, "ok": True, "text": backend.transcribe(wav)})
            else:
                raise ValueError(f"Unknown command {cmd}")
        except Exception as e:  # report every failure back to the app
            traceback.print_exc()
            reply({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
