# CompMem — Browser Chatbot (Local CPU deployment)

A local browser-based chat interface for the CompMem memory prototype. The Flask server runs on your computer, while the local language model is served by Ollama. Open the interface in Chrome/Edge at `http://127.0.0.1:5000`.

## 1. Install

1. Install Python 3.10+.
2. Install Ollama for Windows/macOS/Linux: https://ollama.com/download
3. Open a terminal and download the compact model:

```bash
ollama pull qwen2.5:0.5b
```

4. In this project folder, create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run

Make sure Ollama is running, then:

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## CPU note

The application makes requests to the Ollama server at `localhost:11434`; it does not call a cloud API. Ollama chooses the available inference backend automatically. To claim a CPU-only benchmark, verify the actual backend on the test machine (for example, check Ollama logs/process monitor and confirm GPU offload is zero), record CPU/RAM/model/quantization, and report measured values from `benchmark.py`. Do not label an unverified run CPU-only. The app's live timing panel measures retrieval and model-generation time on the current computer.

## CompMem behavior and implementation boundary

- Text is chunked to at most 256 whitespace-delimited words (a practical approximation, not tokenizer-exact 256 tokens).
- The prototype creates 64-bit codes and indexes four 16-bit pieces in Python dictionaries. If `sentence-transformers` is installed, MiniLM embeddings are projected using a fixed seeded random projection; otherwise a deterministic lexical hash fallback is used.
- Search probes each 16-bit piece and its 16 one-bit neighbours, ranks candidates by 64-bit Hamming distance, and returns up to four.
- Retrieved memories are placed in the system prompt. This browser prototype does **not** patch internal transformer attention logits with the SOW's `log(alpha * r)` attention bias, and it does not load the internship's trained hash-head checkpoint unless that code/checkpoint is added.
- The cleaner is a conservative lexical-noise eviction baseline, not the SOW's trained keep-score plus LLM cluster summarization implementation.
- `memory.json` persists beside the application. Use the saved-memory panel to inspect stored text.

This is an honest browser demo of local retrieval-augmented CompMem memory, not proof that every research-phase requirement has been reproduced. Integrate your original trained encoder, attention connector and cleaner to make it fully SOW-faithful.

## Benchmarking

Run your existing `benchmark.py` separately for the scripted benchmark, and use the live panel for per-turn timing. Report actual measurements only. Record: processor, RAM, OS, Ollama version, model tag/quantization, CPU-only verification, warm-up count, test questions, number of runs, median and p95 latency. Keep retrieval latency separate from LLM generation latency.

## Files

- `app.py` — Flask browser server and chat API
- `templates/index.html` — browser interface
- `static/` — styles and frontend behavior
- `compmem_core.py` — memory, encoder fallback and MIH retrieval
- `memory.json` — created automatically after first conversation
