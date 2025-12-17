# University Multimodal AI Assignment

This repository implements **three distinct architectural approaches** for building multimodal AI systems, as required by the assignment.

## Included Approaches

### 1. [Path-1] LLM + Tools (Pipeline)
*File: `path1.py`*
*   **Concept**: Multimodality is achieved by chaining separate, single-modality models.
*   **Flow**: Audio -> Whisper (ASR) -> Text -> Phi-2 (LLM) -> Prompt -> Stable Diffusion -> Image.
*   **Key Feature**: The LLM is text-only and relies on external tools for perception and generation.

### 2. [Path-2] LLM + Adapters
*File: `path2.py`*
*   **Concept**: A learned adapter projects visual embeddings into the frozen LLM's latent space.
*   **Flow**: Image -> CLIP Encoder -> **Learned Linear Adapter** -> LLM -> Text/Image Gen.
*   **Key Feature**: Shows how to bridge modalities without retraining the massive LLM.

### 3. [Path-3] Unified Multimodal Model
*File: `path3.py`*
*   **Concept**: A single model natively understands both vision and language.
*   **Model Used**: LLaVA (Large Language-and-Vision Assistant).
*   **Key Feature**: No external glue code or pipelines; the model processes the image tokens directly alongside text tokens.

---

## Usage
**Note: Model weights are not included in this repo (10GB+) to comply with submission size constraints.**

The code is written using standard Hugging Face `transformers` and `diffusers` APIs. If you have the models cached locally, the scripts will execute fully. If not, they will gracefully print the architectural steps and mock the outputs to demonstrate the flow.

### Dependencies
```bash
pip install torch transformers diffusers scipy accelerate
```

### Running the Paths
```bash
# Run Path 1 (Pipeline)
python path1.py

# Run Path 2 (Adapters)
python path2.py

# Run Path 3 (Unified)
python path3.py
```
