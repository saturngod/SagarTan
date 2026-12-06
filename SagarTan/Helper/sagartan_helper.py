"""SagarTan transcription helper.

Speaks JSON lines over stdin/stdout with the SagarTan app:

  -> {"id": 1, "cmd": "load", "kind": "conformer" | "raj", "path": "/model/dir"}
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


class ConformerBackend:
    """freococo/myanmar_asr — 24M-param Conformer CTC, runs on CPU."""

    def __init__(self, model_dir):
        sys.path.insert(0, model_dir)
        import torch
        import torchaudio
        from model import BLANK_ID, load_model

        self.torch = torch
        self.blank_id = BLANK_ID
        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            token2id = json.load(f)
        self.id2token = {v: k for k, v in token2id.items()}
        with open(os.path.join(model_dir, "cmvn.json"), encoding="utf-8") as f:
            cmvn = json.load(f)
        self.mean = torch.tensor(cmvn["mean"], dtype=torch.float32).unsqueeze(-1)
        self.std = torch.tensor(cmvn["std"], dtype=torch.float32).unsqueeze(-1)
        self.model = load_model(
            weights_path=os.path.join(model_dir, "model.safetensors"),
            vocab_size=len(token2id),
            device="cpu",
        )
        self.model.eval()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=400, win_length=400, hop_length=160, n_mels=80
        )

    def transcribe(self, wav):
        torch = self.torch
        if len(wav) < SAMPLE_RATE // 2:
            return ""
        with torch.inference_mode():
            x = torch.from_numpy(wav).unsqueeze(0)
            mel = torch.log(self.mel(x).clamp(min=1e-5))
            mel = (mel - self.mean) / (self.std + 1e-9)
            logits, enc_lens = self.model(mel.transpose(1, 2))
            ids = torch.argmax(logits, dim=-1)[0, : int(enc_lens[0])].tolist()
        out, prev = [], -1
        for i in ids:
            if i != prev and i != self.blank_id:
                tok = self.id2token.get(i)
                if tok:
                    out.append(tok)
            prev = i
        # The model emits space-separated syllables; Burmese is written without them.
        return "".join(out)


class RajBackend:
    """aungzaythant/Raj-1.7B — Qwen3-ASR fine-tune, MLX on Apple Silicon."""

    def __init__(self, model_dir):
        from mlx_qwen3_asr import Session

        self.session = Session(model=model_dir)

    def transcribe(self, wav):
        if len(wav) < SAMPLE_RATE // 2:
            return ""
        return self.session.transcribe(wav).text.strip()


BACKENDS = {"conformer": ConformerBackend, "raj": RajBackend}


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
