# Third-party notices

SagarTan downloads speech models from Hugging Face at the user's request and runs
them with code ported to Swift. The ported code and the models keep their licenses.

## Nara SAR

SagarTan's Nara SAR engine (`ASR/NaraAcoustic.swift`, `ASR/NaraDecoder.swift`,
`ASR/NaraEngine.swift`) is derived from Nara SAR's inference code
(`sar_acoustic.py`, `sar_decoder.py`, `sar_syllables.py`, `transcribe.py`).
Changes by the SagarTan authors: ported from Python to Swift on Apple's Accelerate
framework; the decoding recipe and settings are unchanged.

Powered by Nara SAR. https://huggingface.co/YeeNyunn/nara-sar — Apache License 2.0.

NOTICE (reproduced from the Nara SAR release):

    Nara SAR
    Copyright 2026 Nara contributors
    https://naraaudio.app
    
    Nara SAR is Nara's Burmese/English fine-tune of Meta omniASR-CTC-300M.
    Upstream model: https://huggingface.co/facebook/omniASR-CTC-300M
    Copyright 2025 Meta Platforms, Inc. and affiliates.
    The model is distributed under the Apache License, Version 2.0.
    
    This release includes Nara's fine-tuned acoustic weights, matching tokenizer,
    bilingual character language model, final CTC beam decoder and Burmese structural
    syllable rules. Original checkpoint tensors were repackaged losslessly into
    SafeTensors. The ONNX exports adapt the inference graph; the INT8 variant
    quantizes constant matrix multiplications and retains FP32 convolutions.
    
    The portable Torch architecture follows fairseq2's wav2vec2 implementation.
    Copyright (c) Meta Platforms, Inc. and affiliates.
    fairseq2 is MIT-licensed; see LICENSES/fairseq2-MIT.txt.
    
    ONNX Runtime is provided by Microsoft under the MIT license and is installed
    separately. Torch, NumPy, SafeTensors, SoundFile and their dependencies retain
    their own licenses. See THIRD_PARTY.md.
    
    This NOTICE preserves attribution and describes modifications. It does not
    add restrictions to the Apache License or require a particular product name.

### fairseq2 (wav2vec2 architecture followed by the Nara SAR acoustic model)

    MIT License
    
    Copyright (c) Meta Platforms, Inc. and affiliates.
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Myanmar ASR

`ASR/ConformerCTC.swift` and `ASR/MelSpectrogram.swift` are a Swift port of
`model.py` and `transcribe.py` from freococo/myanmar_asr
(https://huggingface.co/freococo/myanmar_asr), Apache License 2.0.
Changes: ported from PyTorch to Swift on Accelerate; greedy CTC decoding as in the original.

## Raj 0.6B and Raj 1.7B

Raj 0.6B (https://huggingface.co/aungzaythant/Raj-0.6B) is an Apache License 2.0
fine-tune of Qwen3-ASR-0.6B. Raj 1.7B (https://huggingface.co/aungzaythant/Raj-1.7B) is an
Apache License 2.0 fine-tune of Qwen3-ASR-1.7B. The original Qwen materials keep their upstream license.
It runs on llama.cpp (https://github.com/ggml-org/llama.cpp), MIT License,
Copyright (c) 2023-2026 The ggml authors.

The full Apache License 2.0 text is at https://www.apache.org/licenses/LICENSE-2.0.
