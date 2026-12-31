<p align="center">
  <img src="icon.png" width="128" alt="SagarTan app icon">
</p>

<h1 align="center">SagarTan</h1>

<p align="center">
  Burmese and English dictation for Mac, running entirely on your device.<br>
  <b>မြန်မာလို ပြောပြီး ဘယ်နေရာမှာမဆို စာရိုက်ပါ။</b>
</p>

---

SagarTan is a menu-bar app. Press **⌥⌘**, speak, and a bar at the bottom of the screen shows the text as
you talk. Press **⌥⌘** again and the text is typed where your cursor is. **Esc** cancels.

Speech recognition runs on your Mac's CPU and GPU. Nothing is sent to a server, and there is nothing to
install besides the app — no Python, no Homebrew.

## Features

- **Dictate into any app** that has a text cursor. The text is pasted with ⌘V and your clipboard is put back afterwards.
- **Live text** in a bar at the bottom of the screen while you speak.
- **Your own shortcut**: modifier keys alone (default ⌥⌘, fires on release) or modifiers plus a key.
- **Microphone picker** that follows devices as they are plugged in or removed.
- **Transcribe File**: drop in MP3, M4A, WAV, AIFF or a video (MP4, MOV, M4V), fix any line, and export plain text or SRT subtitles.
- **Five on-device models**, downloaded from Hugging Face inside the app.

## Install

1. Download **SagarTan.dmg** from [Releases](https://github.com/saturngod/SagarTan/releases), open it, and
   drag SagarTan into Applications.
2. Open SagarTan. Its waveform icon appears in the menu bar and the main window opens.
3. Under **Models**, download a model. Myanmar ASR is the quickest start.
4. Allow **Microphone** and **Accessibility** when asked. The **Permissions** page links to both.

Requires macOS 26.6 or later. Universal: Apple Silicon and Intel.

Without Accessibility permission SagarTan can't type into other apps, so it copies the text instead and
you press ⌘V.

## Models

| | Myanmar ASR | TinyASR | Raj 0.6B | Raj 1.7B | Nara SAR |
|---|---|---|---|---|---|
| Load | 0.14 s | 0.63 s | 0.38 s | 0.73 s | 0.09 s\* |
| Transcribe 3 s clip | 0.02 s | 0.08 s | 0.75 s | 1.25 s | 0.35 s |
| Transcribe 25 s | 0.10 s | 0.38 s | 5.2 s | 7.4–9.5 s | 2.9 s |
| Download | 95 MB | 36 MB | 850 MB | 2.2 GB | 1.4 GB |
| Runs on | CPU (Accelerate) | CPU (Accelerate) | GPU (llama.cpp, Metal) | GPU (llama.cpp, Metal) | CPU (Accelerate) |
| Languages | Burmese | Burmese | Burmese + English | Burmese + English | Burmese + English |
| Word spacing | No | Yes | Yes | Yes | Yes |

Measured on an M1 Pro MacBook Pro with the model already loaded, best of three runs. Run on the
same audio, Raj 0.6B was about 1.9× faster than Raj 1.7B on a 3 s clip and 1.3× faster on 25 s.

\* Nara SAR's weights are memory-mapped, so the first transcription after launch takes a few extra seconds.
Raj generates text token by token, so its time grows with how long you speak. Nara SAR works in
10-second pieces and reuses finished ones while you dictate.

- **Myanmar ASR** — fastest; the live text keeps up as you speak.
- **TinyASR** — the smallest download, nearly as fast, with phrase spacing and punctuation. Burmese only: it often mishears English words.
- **Raj 0.6B** — the compact Raj: under half the download of 1.7B and faster, for everyday dictation.
- **Raj 1.7B** — best for Burmese mixed with English words and names; works best on Apple Silicon.
- **Nara SAR** — a middle ground, with a beam-search decoder, a character language model and Burmese syllable rules.

Models are stored in `~/Library/Application Support/SagarTan/models` and can be deleted from Settings › Models.

## Build from source

Requires Xcode with the macOS 26 SDK. llama.cpp is fetched by Swift Package Manager as a prebuilt
xcframework (`Packages/LlamaCpp`).

```bash
xcodebuild -project SagarTan.xcodeproj -scheme SagarTan -configuration Debug -derivedDataPath /tmp/sagartan-dd build
```

```bash
open /tmp/sagartan-dd/Build/Products/Debug/SagarTan.app
```

Notes:

- Debug builds use `-O`, because the Accelerate loops are about 20× slower unoptimised.
- Debug builds have the hardened runtime off, because ad-hoc signing can't load `llama.framework` under library validation.
- The app sandbox is off: SagarTan needs global key monitoring and a synthetic ⌘V.
- Ad-hoc signed builds lose the Accessibility grant on every rebuild. Set a signing team in
  Signing & Capabilities to keep it.

### Project layout

| Folder | What's in it |
|---|---|
| `SagarTan/ASR/` | Speech engines conforming to `SpeechEngine`: `ConformerCTC` (Myanmar ASR), `TinyEngine` (Zapformer transducer), `RajEngine` (llama.cpp + libmtmd), `NaraEngine` (wav2vec2 + CTC beam search with LM) |
| `SagarTan/Models/` | `ModelCatalog` (the model list) and `ModelManager` (downloads) |
| `SagarTan/Dictation/` | Dictation state machine, audio recording, microphone list, global shortcut, text insertion |
| `SagarTan/Overlay/` | The non-activating bar at the bottom of the screen |
| `SagarTan/Settings/` | The main window: Transcribe File plus General, Models and Permissions |
| `SagarTan/FileTranscription/` | Audio and video file loading, pause-based segmenting, Text/SRT export |
| `Packages/LlamaCpp/` | Local Swift package wrapping the official llama.cpp xcframework |

See [CLAUDE.md](CLAUDE.md) for how to add a model and how engines are tested.

## Credits

SagarTan is built on Burmese speech models that their authors trained and released openly. Each model
keeps its own license.

- **[Myanmar ASR](https://huggingface.co/freococo/myanmar_asr)** by freococo — Apache-2.0.
  SagarTan's Conformer engine is a Swift port of its model and transcription code.
- **[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)** by Telegram — Apache-2.0.
  SagarTan's TinyASR engine is a Swift port of [tinyasr](https://github.com/dkaraush/tinyasr).
- **[Raj 0.6B](https://huggingface.co/aungzaythant/Raj-0.6B)** and
  **[Raj 1.7B](https://huggingface.co/aungzaythant/Raj-1.7B)** by Aung Zay Thant — Apache-2.0.
  Fine-tunes of Qwen3-ASR-0.6B and Qwen3-ASR-1.7B by Qwen.
- **[Nara SAR](https://huggingface.co/YeeNyunn/nara-sar)** by the Nara contributors
  ([naraaudio.app](https://naraaudio.app)) — Apache-2.0. A fine-tune of Meta omniASR-CTC-300M.
  SagarTan's Nara engine is a Swift port of its inference code. **Powered by Nara SAR.**
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** by the ggml authors — MIT. Runs Raj on Metal.
- **[fairseq2](https://github.com/facebookresearch/fairseq2)** by Meta — MIT. The wav2vec2 architecture behind Nara SAR.

Full notices are in [`SagarTan/Credits/ThirdPartyNotices.md`](SagarTan/Credits/ThirdPartyNotices.md) and ship inside the app.
