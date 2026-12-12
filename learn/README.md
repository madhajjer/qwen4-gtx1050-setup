# Learn: the domain language of this setup

Every term used in the main README, the scripts and the notes, explained in plain words and tied to the others.

| File | Read it for |
|---|---|
| [concept-map.md](concept-map.md) | the big picture: how a token flows through the hardware, and which knob affects which part |
| [glossary.md](glossary.md) | one entry per term, grouped by layer, each with "relates to" links |

Suggested order: read the concept map first, then look terms up in the glossary as you meet them.

## The setup in one paragraph

A **model** (Qwen4-35B-A3B) is a **mixture of experts**: 35B weights stored, ~3B used per **token**. Its weights are
stored as a **GGUF** file in two **shards**, compressed by **quantization** (GSQ-RCO's **IQ3_XXS** mix). The
**runtime** (upstream **llama.cpp**'s `llama-server`) puts the small, always-used **dense** weights in the GPU's
**VRAM**, keeps the big, rarely-used **routed experts** in **RAM**, and copies the hot ones into a VRAM **MoE cache**.
The huge **n-gram (PLE) table** stays on disk and is read row by row (**lazy mode**). Speed is measured as **pp**
(reading the prompt) and **tg** (writing the answer) in tokens per second; quality is measured by **benchmarks**
(AIME25, Holdout-43). The **reasoning budget** controls how long the model thinks before answering.
