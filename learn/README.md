# Learn: the domain language of this setup

Every term used in the main README, the scripts and the notes, explained in plain words and tied to the others.

| File | Read it for |
|---|---|
| [concept-map.md](concept-map.md) | the big picture: how a token flows through the hardware, and which knob affects which part |
| [glossary.md](glossary.md) | one entry per term, grouped by layer, each with "relates to" links |

Suggested order: read the concept map first, then look terms up in the glossary as you meet them.

## The setup in one paragraph

A **model** (**Swift-Qwen4-35B-A3B** or base Qwen4-35B-A3B) is a **mixture of experts**: 35B weights stored, ~3B used per **token**. Its weights are
stored as a **GGUF** file in two **shards**, compressed by **quantization** (GSQ-RCO's **IQ3_XXS** mix, with `token_embd` re-quantized to **Q4_1**). Two **runtimes** cover different needs: **Strata** (`0.1.79` CUDA12 + **MTP**) pins all experts in RAM for the fastest 32K serving (~18 t/s), while upstream **llama.cpp** (`b13405`) streams missed experts into a VRAM **MoE cache** for desktop-safe RAM or 80K context — with **TurboQuant KV** (`q8_0/turbo3`) keeping 80K decode fast on `sm_61`.
The huge **n-gram (PLE) table** (`ngram-BF16`, lossless) stays on disk and is read row by row (**lazy mode**). Speed is measured as **pp**
(reading the prompt) and **tg** (writing the answer) in tokens per second; quality is measured by **benchmarks**
(Full-104 / Holdout-43, Driftwood, AIME25). The **reasoning budget** controls how long the model thinks before answering.
