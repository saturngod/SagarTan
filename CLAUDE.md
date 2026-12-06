# SagarTan

A macOS menu-bar dictation app for Burmese (and English), in the spirit of FluidVoice but simpler.
Press the shortcut (default ⌥⌘, fires on release) to start; live text shows in a bar at the bottom
of the screen; press again to paste the transcript at the cursor. Esc cancels.

## Hard rules

- **Native only.** End users must not install Python, uv, Homebrew or anything else. Models run
  in-process: Accelerate (CPU/AMX) or llama.cpp (Metal). No ONNX Runtime: Microsoft's official
  repo/SPM package is gone and third-party ORT builds were rejected.
- Models are **downloaded from Hugging Face inside the app** (Settings), never bundled.
- Ported model code keeps its license: add a provenance header to derived files and update
  `SagarTan/Credits/ThirdPartyNotices.md` (bundled in the app). Nara SAR's UI label must say
  "Powered by Nara SAR".

## Layout

- `SagarTan/ASR/` — speech engines, all conforming to `SpeechEngine` (`transcribe([Float]) throws -> String`,
  16 kHz mono, blocking; call off the main thread).
  - `ConformerCTC` + `MelSpectrogram` + `SafeTensors`: freococo/myanmar_asr (24M Conformer, greedy CTC).
  - `RajEngine`: aungzaythant/Raj-1.7B GGUF + mmproj via llama.cpp/libmtmd. Prompt is
    `<|im_start|>user\n<__media__><|im_end|>\n<|im_start|>assistant\n`; output is `language …<asr_text>TEXT`.
  - `NaraAcoustic` + `NaraDecoder` + `NaraEngine` + `MappedFile`: YeeNyunn/nara-sar (wav2vec2-large,
    325M) with its CTC prefix beam search, `language.lm` char 6-gram LM and Burmese syllable gate.
- `SagarTan/Models/` — `ModelCatalog` (`ASRModel.all`, `Kind`, `makeEngine`) and `ModelManager` (downloads).
- `SagarTan/Dictation/` — `DictationController` (state machine, live loop), `AudioRecorder`, `AudioDevices`
  (mic picker), `HotkeyMonitor`/`Shortcut`, `TextInserter` (⌘V paste, clipboard restore), `Transcriber`.
- `SagarTan/Overlay/` — non-activating bottom panel.
- `SagarTan/Settings/` — `MainWindowView`, the app's single window: a sidebar with Transcribe File plus the
  General / Models / Permissions settings panes (`AppPane`; `controller.pane` picks it from the menu).
- `SagarTan/FileTranscription/` — audio or video file (MP4/MOV/M4V) → 16 kHz via AVAssetReader (`AudioFileLoader`), pause-based `SpeechSegmenter`
  (≤15 s), `FileTranscription` job, Text/SRT export. Files have their own model (`fileModelID`), loaded in a
  second `Transcriber` only when it differs from the dictation model.
- `Packages/LlamaCpp/` — local SwiftPM package with the official ggml-org llama.cpp xcframework as a
  binary target (pinned tag + checksum). Update via new URL + `swift package compute-checksum`.

## Adding a model

1. Write an engine in `ASR/` conforming to `SpeechEngine` (`nonisolated`, `@unchecked Sendable`, lock if stateful).
2. Add a `Kind` case, an `ASRModel` entry (repo, subfolder, files, size) and a `makeEngine` branch.
3. Verify against a reference before wiring it in (see Testing).

## Build & run

```bash
xcodebuild -project SagarTan.xcodeproj -scheme SagarTan -configuration Debug -derivedDataPath /tmp/sagartan-dd build
```

- Swift 5 mode with `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`: mark engine/DSP types `nonisolated`.
- Debug uses `-O` (the Accelerate loops are ~20× slower unoptimised) and hardened runtime **off**
  (ad-hoc signing can't load llama.framework under library validation). Release keeps it on.
- App sandbox is off (needs global key monitoring and synthetic ⌘V).
- No signing team is set yet: ad-hoc builds lose the Accessibility grant on every rebuild, so paste
  falls back to "copied, press ⌘V". Setting a team in Signing & Capabilities fixes it.
- llama.cpp's Metal backend asserts if the process exits with a model loaded; `Transcriber.unload()`
  runs on `willTerminate`.

## Testing engines

There are no unit tests. Engines are checked with a throwaway harness compiled with `swiftc -O` against
`SagarTan/ASR/*.swift` (add `-F <llama.xcframework/macos-arm64_x86_64> -framework llama -rpath` for Raj),
loading audio with AVAudioFile. Reference sample: myanmar_asr's `example.mp3`, expected
`စစ်ကောင်စီအတွက်လေယာဉ်ဆီရောင်းချဖြန့်ဖြူးပေးနေတဲ့လူ` (abrupt ending; engines pad trailing silence).
Nara's decoder is stdlib-only Python, so dump top-10 rows and compare with `sar_decoder.py` for parity.
Don't install Python packages to test.

## Not done yet

- DMG packaging / Developer ID signing and notarisation (deferred).
- `installTap` is deprecated in macOS 27 (warning only).
