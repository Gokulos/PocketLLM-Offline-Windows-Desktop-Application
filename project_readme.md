# AmpleFlow — Local Pocket LLM & QLoRA Fine-Tuning

AmpleFlow is a local desktop chat application and fine-tuning pipeline built around **Mistral-7B-v0.1**. It pairs a QLoRA training script (`Train.py`) using the OpenHermes-2.5 dataset with a standalone CustomTkinter desktop GUI (`app.py`) for offline, quantized inference on consumer NVIDIA GPUs.

---

## Overview

Running capable 7B parameter models locally usually means dealing with heavy cloud APIs, clunky terminal interfaces, or massive VRAM requirements. AmpleFlow solves this by loading Mistral-7B in **4-bit NF4 quantization** via `bitsandbytes`, attaching custom-trained LoRA adapters (`my-mistral-chatbot`), and wrapping the inference engine in a clean desktop interface.

### Key Features
* **4-Bit Quantized Inference:** Runs Mistral-7B-v0.1 comfortably on consumer GPUs (minimum 6 GB VRAM) using `BitsAndBytesConfig` (`nf4` with `bfloat16` compute).
* **Automated Setup & Hardware Checks:** The launcher inspects system RAM and CUDA VRAM before initialization, queries the Hugging Face Hub API for exact model file sizes, and tracks download progress in real time.
* **Streaming Token Output:** Uses Hugging Face's `TextIteratorStreamer` on a background thread so responses stream smoothly into the UI without freezing the window.
* **Customizable Persona & Parameters:** Adjust the system prompt, assistant identity, temperature (creativity), and top-p (vocabulary diversity) directly from the Configuration tab.
* **End-to-End Fine-Tuning Included:** Comes with `Train.py` to fine-tune your own ChatML-formatted LoRA adapters on `teknium/OpenHermes-2.5`.

---

## Hardware Requirements

Because the inference engine runs strictly in 4-bit CUDA mode (CPU fallback is disabled to prevent severe latency), your machine must meet the following baseline:

* **GPU:** NVIDIA GPU with CUDA support and at least **6 GB VRAM**
* **System RAM:** **12 GB** minimum (16 GB+ recommended)
* **Storage:** ~**16 GB** of free disk space for the base model weights (`safetensors`) and tokenizer files
* **OS:** Windows 10/11 or Linux with up-to-date NVIDIA drivers and CUDA toolkit

---

## Project Structure

```text
├── app.py                  # Main desktop application (Setup Wizard + Chat & Settings UI)
├── Train.py                # QLoRA fine-tuning script using TRL's SFTTrainer
├── my-mistral-chatbot/     # Directory containing your trained LoRA adapter weights
└── .Icons/
    └── 1.png               # Optional application logo displayed in the setup & sidebar
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/AmpleFlow.git
   cd AmpleFlow
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install PyTorch with CUDA support:**
   Install the version of PyTorch matching your system's CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/). For example, for CUDA 12.1:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

4. **Install the remaining dependencies:**
   ```bash
   pip install transformers peft trl datasets bitsandbytes accelerate huggingface_hub customtkinter pillow psutil
   ```

---

## Usage

### 1. Running the Desktop App

Make sure your trained adapter folder (`my-mistral-chatbot`) is located in the root directory alongside `app.py`, then launch the application:

```bash
python app.py
```

1. **Setup Window:** The app will verify your RAM and GPU VRAM. Choose where you want the Hugging Face cache/weights stored (defaults to `./huggingface/hub`) and click **Download / Run**.
2. **Model Download:** If the weights aren't already on disk, AmpleFlow will download the `mistralai/Mistral-7B-v0.1` safetensors and load them into VRAM with your LoRA adapter attached. Subsequent launches will detect the local files and skip straight to loading.
3. **Chat & Configure:** Once initialized, use the **Chat** tab to interact with the assistant or switch to **Configuration** to tweak the system prompt, temperature, and top-p sliders.

### 2. Fine-Tuning Your Own Adapter (Optional)

If you want to retrain or customize the LoRA weights before running the GUI:

1. Open `Train.py` and update the cache paths at the top of the file to match your local directory structure:
   ```python
   os.environ["HF_HOME"] = "./huggingface"
   os.environ["HF_DATASETS_CACHE"] = "./huggingface/datasets"
   ```
2. Run the training script:
   ```bash
   python Train.py
   ```

**Training Configuration Highlights:**
* **Dataset:** `teknium/OpenHermes-2.5` formatted into ChatML tags (`<|im_start|>user ... <|im_end|>`).
* **LoRA Config:** Rank `r=16`, `lora_alpha=32`, targeting all major linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
* **Optimizer & Schedule:** `paged_adamw_8bit` with `bf16` precision, gradient checkpointing enabled, cosine learning rate scheduler (`2e-4`), and a `512` max sequence length for 1,000 steps.
* **Output:** Saves the resulting adapter and tokenizer to `./my-mistral-chatbot`.

---

## Packaging Notes

`app.py` includes path resolution (`get_base_dir()`) and safe `stdout`/`stderr` stream redirection (`TextRedirector`) specifically designed to prevent `NoneType` stream crashes when bundling the app as a `--windowed` executable with **PyInstaller** or packaging as an MSIX.

---

## Licenses & Legal

* **Base Model (`Mistral-7B-v0.1`):** Licensed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).
* **Training Dataset (`OpenHermes-2.5`):** Built from permissive open-source datasets; subject to respective upstream dataset terms.
* **LoRA Adapter Weights:** Owned and controlled by the derivative creator.