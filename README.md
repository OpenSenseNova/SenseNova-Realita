<h1 align="center">SenseNova-Realita</h1>

<p align="center">
  <a href="https://hamqiuz.github.io/causal-demo/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Homepage-00bfff.svg" alt="Homepage" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/OpenSenseNova/SenseNova-Realita"><img src="https://img.shields.io/badge/Code-181717.svg?logo=github&logoColor=white" alt="Code" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/sensenova/SenseNova-Realita-V1.0"><img src="https://img.shields.io/badge/Model-SenseNova--Realita--V1.0-yellow?logo=huggingface" alt="SenseNova-Realita V1.0 model" height="21"></a>
</p>

<p align="justify"><strong>SenseNova-Realita</strong> is an autoregressive framework for joint audio-video digital human generation with <strong>prompt switching</strong>. It is designed to follow changing motion instructions while maintaining visual and motion continuity. By keeping motion prompts separate from committed media history, it reuses the media KV cache across prompt switches.</p>

<p align="justify">Built on <strong>MiniMax-H3</strong>, SenseNova-Realita generates video and audio in temporal chunks. A persistent <strong>global prompt</strong> defines the subject and scene, while ordered segment-level <strong>motion prompts</strong> control local behavior, enabling long-form motion changes without redefining the subject or scene.</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/e57206c3-5200-4a56-94f1-ad89b76ab872" alt="SenseNova-Realita overview" width="100%">
</p>

### 📣 Latest News

- **[Planned: 2026-12-09]** Public release of the SenseNova-Realita inference codebase.

### 🔍 Method Overview

<p align="center">
  <img src="https://github.com/user-attachments/assets/1328584f-f8ac-404b-ba76-235c6bfd50b9" alt="SenseNova-Realita method illustration" width="100%">
</p>

<ul>
  <li><p align="justify"><strong>Global and segmented prompt representation.</strong> The global prompt describes persistent content, appearance, and scene semantics. Each motion prompt is attached to a temporal segment and becomes active at its chunk-aligned switch boundary.</p></li>
  <li><p align="justify"><strong>Reusable clean history.</strong> The active motion prompt conditions denoising of the current chunk but is excluded from the clean-commit pass. This keeps the committed media KV reusable across prompt switches, while retaining the generated motion in the media history.</p></li>
  <li><p align="justify"><strong>Unified support for three task modes.</strong> SenseNova-Realita supports <code>Ref2VA</code> for joint video and audio generation from a reference image, <code>RefA2V</code> for video generation driven by target audio, and <code>RefA2VA</code> for joint video and audio generation conditioned on reference audio.</p></li>
  <li><p align="justify"><strong>Four-step distilled inference.</strong> The model uses Self-Gradient-Forcing distillation. Each media chunk is generated with four denoising steps, followed by a clean-commit pass that makes it available to subsequent chunks.</p></li>
</ul>

### 🎬 Demo

#### Per-Chunk Prompt Switching

<table>
<tbody>
<tr>
<td align="center" valign="top">

https://github.com/user-attachments/assets/f6a005bf-3a7f-4735-90f0-41705f688acd

</td>
<td align="left" valign="middle">
<p>31 action prompts in a row, one every 17 frames (0.708 s of video). The top bar shows the active prompt so each switch can be checked against the motion; the bottom bar shows elapsed time. Not every switch lands within one chunk (see notes).</p>
<ul>
<li><b>Switch interval:</b> 1 chunk (17 frames, 0.708 s)</li>
<li><b>Schedule:</b> 31 consecutive action prompts (22.2 s)</li>
<li><b>Usage &amp; observations:</b> See <a href="docs/prompt_switching.md">Prompt Switching Notes</a> for segment intervals, JSON examples, hit criteria, and common failure cases.</li>
</ul>
</td>
</tr>
</tbody>
</table>

#### Long-Horizon Generation · RefA2V (Up to 24 Hours)

Four 6-second excerpts sampled at **0 h · 8 h · 16 h · 24 h** from a single continuous 24-hour `RefA2V` generation, played sequentially at original speed.

https://github.com/user-attachments/assets/6058aece-c840-4f80-bb7b-6ed92b62ed71

#### RefA2VA · Voice-Conditioned Video & Audio

Conditioning on a reference image and reference audio to jointly generate target video and speech across diverse styles and languages.

<table>
<thead>
<tr>
<th align="center" width="33%">Skiing</th>
<th align="center" width="33%">Illustrated Character</th>
<th align="center" width="33%">Polish Speech</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="top" width="33%">

https://github.com/user-attachments/assets/fe7ca8b0-630c-4b35-a5e8-439e61dbed33

</td>
<td align="center" valign="top" width="33%">

https://github.com/user-attachments/assets/d0362eda-2d42-4474-a529-3ea1b1ab6366

</td>
<td align="center" valign="top" width="33%">

https://github.com/user-attachments/assets/57eeffad-1192-47eb-9905-982a87a3e137

</td>
</tr>
</tbody>
</table>

#### Ref2VA · Image-to-Video & Audio

Joint video and speech generation from a single reference image and text prompts (21 s, 1344 × 768).

https://github.com/user-attachments/assets/ecbaaa2d-ac74-427e-93cc-aa27262e8ebf

### 🚀 Quick Start

#### 🛠️ Installation

<p align="justify">The runtime requires Linux, Python 3.11.13, the CUDA 12.6 toolkit, and PyTorch 2.13.0. FlashAttention-3 is installed by default.</p>

```bash
git clone https://github.com/OpenSenseNova/SenseNova-Realita.git
cd SenseNova-Realita
```

<details>
<summary>Install uv</summary>

```bash
uv --version
```

<p align="justify">If uv is not installed, install the latest stable release with the official standalone installer:</p>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

<p align="justify">Use uv 0.8.12 or newer. Upgrade standalone installations with:</p>

```bash
uv self update
```

</details>

<details>
<summary>Install the Python environment with uv</summary>

<p align="justify">Run the following commands from the repository root:</p>

```bash
# Point extension builds at the CUDA 12.6 toolkit installed on this node.
export CUDA_HOME="/actual/path/to/cuda-12.6"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

uv python install 3.11.13
uv sync
source .venv/bin/activate
```

<p align="justify"><code>uv sync</code> installs the CUDA 12.6 PyTorch packages and builds FlashAttention-3 from the pinned Hopper source revision. </p>

</details>

<details>
<summary>Verify the Environment</summary>

<p align="justify">Run the checks below from the repository root after installation. They use the Python interpreter in <code>.venv</code> explicitly and do not require the development dependency group.</p>

```bash
# Check the Transformers APIs used by the prompt encoder.
.venv/bin/python -c 'import transformers; from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor; print("transformers:", transformers.__version__); print("Transformers API: OK")'

# Check the MiniMax-H3 classes supplied by Diffusers.
.venv/bin/python -c 'import diffusers; from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Transformer3DModel; print("diffusers:", diffusers.__version__); print("MiniMax-H3 Diffusers API: OK")'

# Check that FlashAttention-3 and its compiled CUDA extension can load.
.venv/bin/python -c 'import flash_attn_interface; print("FlashAttention-3 import: OK")'
```

<p align="justify">All three commands must exit successfully. These are import checks; they do not validate multi-GPU communication, available memory, or a complete inference run.</p>

</details>

#### 📥 Model Preparation

<p align="justify">Obtain a compatible Realita checkpoint before running inference. To load it from Hugging Face, set <code>model.repo_path</code> in <a href="configs/inference.yaml"><code>configs/inference.yaml</code></a> to the model repository below, once it is available to your account:</p>

```yaml
model:
  repo_path: sensenova/SenseNova-Realita-V1.0
```

<p align="justify">The model directory must contain the five shared MiniMax-H3 subfolders alongside <code>transformer_realita/</code>, which holds the Realita Diffusers configuration and safetensors weights. The base MiniMax-H3 checkpoint alone does not supply the Realita transformer. A sharded checkpoint has the following layout:</p>

```text
./checkpoints/SenseNova-Realita-H3/
├── audio_vae/
├── processor/
├── text_encoder/
├── tokenizer/
├── transformer_realita/
│   ├── config.json
│   ├── diffusion_pytorch_model-*.safetensors
│   └── diffusion_pytorch_model.safetensors.index.json
└── vae/
```

LightX2V also hosts the [standard checkpoint](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0) and provides [FP8](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8) and [GGUF](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF) variants on Hugging Face.

#### 🧾 Input Manifest

<p align="justify">The default configuration reads all nine samples in <a href="examples/examples.json"><code>examples/examples.json</code></a>. Each manifest entry contains prompts, one reference image, and any required audio. Media and text-file paths inside the manifest are resolved relative to the manifest file. Paths in the YAML configuration are resolved from the working directory, so run commands from the repository root.</p>

```json
[
  {
    "sample_id": "01_refa2va",
    "height": 768,
    "width": 1344,
    "fps": 24,
    "task": "RefA2VA",
    "reference_image": ["01_refa2va/reference.jpg"],
    "ref_audio_path": "01_refa2va/audio.wav",
    "global_text": "A single person speaks to the camera ...",
    "segments": [
      {
        "end_frame": 84,
        "motion_text": "The person speaks calmly."
      },
      {
        "end_frame": 174,
        "motion_text": "The person becomes more expressive."
      }
    ]
  }
]
```

<p align="justify">Choose the task according to the audio input:</p>

| Task | Required audio field | Behavior |
|---|---|---|
| `Ref2VA` | None | Generate video and audio jointly. |
| `RefA2V` | `audio_path` | Generate video from target audio; the output audio is VAE-reconstructed. |
| `RefA2VA` | `ref_audio_path` | Condition on reference audio and generate target video and audio. |

| Field | Constraint |
|---|---|
| `sample_id` | Optional nonempty output identifier; defaults to the reference image's filename stem. |
| `task` | One of the three task names above, defined at the sample level. |
| `global_text` | Nonempty sample-level text, provided inline or as an existing UTF-8 file path. |
| `segments` | A nonempty ordered list of segments, each with `end_frame` and `motion_text`. Do not set `start_frame`, `task`, or `global_text` inside a segment. |
| `motion_text` | Nonempty segment-level text, provided inline or as an existing UTF-8 file path. |
| `fps` | Positive, finite source frame rate used to interpret `end_frame`; defaults to 24. Output is always 24 fps. |
| `end_frame` | Inclusive, zero-based end-frame index at the source `fps`. Values must be strictly increasing integers. The first segment starts at frame 0; each later segment starts at the previous end + 1. |
| `reference_image` | Exactly one path, supplied as a string or a one-element list. Empty lists and multiple images are rejected. |
| `height`, `width` | Positive integer multiples of 32; 768p output is recommended. |
| `output_frames` | Optional positive integer that trims the exported video at 24 fps. It must not exceed the scheduled generation length and does not reduce generation work. Audio is trimmed or padded with silence to match the exported video. |

#### ▶️ Inference

<p align="justify">Run the example configuration on a single node with eight NVIDIA H800 GPUs:</p>

```bash
.venv/bin/torchrun --standalone --nproc_per_node=8 \
  -m sensenova_realita.infer --config configs/inference.yaml
```
<p align="justify">Each sample produces one <code>.mp4</code> file containing the generated video and audio in <code>output_dir</code>.</p>

#### ⚡ Accelerated Inference with LightX2V

[LightX2V](https://github.com/ModelTC/LightX2V) supports audio-driven video generation (RefA2V) and joint video and speech generation conditioned on reference audio (RefA2VA). Its CLI and HTTP server use the task names `refa2v` and `refa2av`, respectively.

On eight NVIDIA GeForce RTX 5090 GPUs (32 GB each), the FP8 configuration generated 768p video at **24.8 fps for RefA2V** and **25.3 fps for RefA2VA**, above the 24 fps playback rate in both runs.

[Inference configurations](https://github.com/ModelTC/LightX2V/tree/main/configs/minimax_h3_causal) · [CLI examples](https://github.com/ModelTC/LightX2V/tree/main/scripts/minimax_h3_causal) · [HTTP server and request examples](https://github.com/ModelTC/LightX2V/tree/main/scripts/minimax_h3_causal/server)

### 🤝 Acknowledgements

<p align="justify">This inference runtime builds on the MiniMax-H3 Ref2VA Diffusers model, <a href="https://github.com/huggingface/diffusers">Diffusers</a>, and <a href="https://github.com/Dao-AILab/flash-attention/tree/main/hopper">FlashAttention-3</a>. The distillation method builds on <a href="https://github.com/zhuang2002/Self_Gradient_Forcing">Self Gradient Forcing (SGF)</a>.</p>

### ⚖️ License

<p align="justify">The code in this repository is released under the <a href="LICENSE">Apache License 2.0</a>. Third-party dependencies retain their own licenses. Model weights are distributed separately and are governed by the terms accompanying the relevant checkpoint; the code license does not grant a license to those weights.</p>

<p align="justify">The code license alone does not establish rights to third-party reference images, audio recordings, or demo content. Check the applicable permissions before reusing or redistributing those materials, including permissions for any depicted person's likeness or recorded voice.</p>
