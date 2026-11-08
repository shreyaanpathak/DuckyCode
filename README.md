<p align="center">
  <img src="docs/logo.svg" alt="DuckyCode logo: a yellow duck in a circle" width="140">
</p>

<h1 align="center">DuckyCode</h1>

<p align="center"><b>This code ducks!!</b></p>

DuckyCode is an AI pair programmer that types into your editor at human speed while explaining its reasoning out loud. Talk over it at any time: ask a question, say "make that 256", or tell it you're confused and it draws a diagram.

The trick is **latency hiding**. A frontier-size mixture-of-experts model (Qwen3-235B-A22B) runs with most of its weights offloaded to CPU memory, so it only decodes a few tokens per second. That is far too slow for a chatbot, but it is fine for a colleague who talks and types. Speech and paced typing cover the slow decode, so you never feel the wait. The target is laptop-class edge hardware, not a GPU cluster.

## How it works

```
VS Code (your machine)                     GPU machine / cluster node
┌──────────────────────────┐   JSON lines   ┌───────────────────────────────┐
│ DuckyCode extension (TS) │◄──────────────►│ duckycode orchestrator (Rust) │
│  types, highlights,      │ stdin/stdout   │  pacing, narration, interrupts│
│  switches files, panel   │ (over ssh)     │  speculative prefill, cache   │
├──────────────────────────┤                │        │              │       │
│ DuckyCode Audio (TS, UI) │                │        ▼              ▼       │
│  speaker + microphone    │                │  llama-server    speech server│
└──────────────────────────┘                │  (llama.cpp,     (Kokoro TTS +│
                                            │  experts on CPU)  Whisper STT)│
                                            └───────────────────────────────┘
```

| Part | Path | What it does |
|---|---|---|
| Orchestrator | `crates/orchestrator` (Rust, tokio) | Streams from llama-server. Splits the output into spoken lines, code, and edit operations (`@@ insert/replace/open/show/diagram`). Types at an adaptive human pace that keeps a few seconds of output buffered. Handles interrupts by cutting the stream at exactly what you saw and prefilling your words while you are still talking. Supports step-mode check-ins and pre-bakes the demo opening (saved to disk). |
| Protocol | `crates/vscode-bridge` | JSON-lines messages between the extension and the orchestrator. |
| Extension | `extension/` (TypeScript) | Types into the editor and moves around the file (imports first, then back). Glides through replacements, opens and creates files across the repo, and highlights what is being explained. The panel has the mic, play and clear controls, a streaming transcript, Mermaid diagrams, and Keep/Undo. |
| Audio extension | `extension-audio/` (TypeScript, UI side) | Plays the voice and records the microphone on *your* machine, even when the main extension runs remotely. It also offers hands-free listening, where you just talk. Windows uses built-in APIs. |
| Speech server | `tts/tts_server.py` (Python, GPU) | Kokoro-82M voice out and Whisper small.en speech in. It runs on the GPU so it doesn't fight the CPU-side experts. |
| Inference | [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` | `-ngl 99 -cmoe`: attention on the GPU, all MoE experts in CPU RAM. |
| Demo | `demo/weather-service/` | A small multi-file repo with a slow upstream call. The demo request (in its `.vscode/settings.json`) adds an LRU+TTL cache in a new file and wires it in. |
| Tools | `tools/` | `user_sim.py` plays a scripted user (questions, interrupts, check-ins) against the real model. `simulate_cache.py` replays expert-routing traces against laptop memory budgets. |

## Requirements

- **Model server:** one NVIDIA GPU (24 GB or more; tested on H200, A100 and RTX A6000) and **~160 GB of RAM** for Qwen3-235B-A22B Q4_K_M. The experts sit in RAM.
  - A smaller MoE such as Qwen3-30B-A3B runs on a normal workstation.
- **Your machine:** VS Code 1.85+. For voice: Windows (built-in speech APIs), or macOS/Linux with `say`/`espeak-ng` and sox `rec`.
- **To build:** Rust (stable), Node.js 18+, CMake and the CUDA toolkit (for llama.cpp), and Python 3.10+ (for the speech server).

## Setup

### 1. Build llama.cpp

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

On clusters with an older assembler, add `-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON`.

### 2. Download the model

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF \
  --include "Q4_K_M/*" --local-dir models/qwen3-235b-2507
```

### 3. Start the model server

```bash
mkdir -p ~/.duckycode && openssl rand -hex 24 > ~/.duckycode/api_key && chmod 600 ~/.duckycode/api_key
llama.cpp/build/bin/llama-server \
  -m models/qwen3-235b-2507/Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf \
  -ngl 99 -cmoe -t 8 -c 8192 -lm none --reasoning off \
  --slot-save-path ./slot_cache --host 127.0.0.1 --port 8080 --api-key-file ~/.duckycode/api_key
echo http://127.0.0.1:8080 > ~/.duckycode/server_url
echo "$PWD/slot_cache" > ~/.duckycode/slot_dir
```

- `-cmoe` keeps every expert on the CPU.
- `-lm none` loads the weights into RAM up front, so the first requests don't page them in slowly.
- `--slot-save-path` lets the pre-baked demo prompt be saved and restored instantly on the next start.

### 4. (Optional) Start the speech server

This gives the natural Kokoro voice and Whisper speech recognition. Without it, DuckyCode uses your system voice and you can type instead of talking.

```bash
python -m venv envs/kokoro && . envs/kokoro/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # match your driver
pip install -r tts/requirements.txt
python tts/tts_server.py --port 8090 &
echo http://127.0.0.1:8090 > ~/.duckycode/tts_url
```

### 5. Build the orchestrator

```bash
cargo build --release          # -> target/release/duckycode
cargo test                     # parser, pacing and protocol tests
```

The orchestrator reads `~/.duckycode/{server_url,api_key,tts_url,slot_dir}`, or the environment variables `LLAMA_SERVER_URL`, `LLAMA_API_KEY`, `DUCKY_TTS_URL`, `TYPING_CPS` and `DUCKY_CHECKIN_SECS`.

### 6. Build and install the VS Code extensions

```bash
cd extension       && npm ci && npx tsc -p . && npx @vscode/vsce package -o ../dist/duckycode.vsix
cd ../extension-audio && npm ci && npx tsc -p . && npx @vscode/vsce package -o ../dist/duckycode-audio.vsix
```

If `vsce` fails with `ERR_REQUIRE_ESM`, prefix it with `NODE_OPTIONS=--experimental-require-module`.

In VS Code, go to **Extensions → ⋯ → Install from VSIX…** and install both.

**Remote server:** if the model runs on another machine, the extension starts the orchestrator there over ssh. Set:

```json
"duckyCode.remoteHost": "my-gpu-box",
"duckyCode.remoteCommand": "duckycode/target/release/duckycode"
```

`ssh my-gpu-box` must work without a password prompt. The voice and mic stay on your machine. If it all runs on one machine, leave `remoteHost` empty and set `duckyCode.orchestratorPath` to `target/release/duckycode`.

### On a Slurm cluster

`scripts/cluster/` is the setup we used:
- `demo_server.sbatch` runs `serve_duckycode.sh` in a GPU job. That script prefetches the model into the page cache with a progress bar in the editor, starts the speech server and llama-server, and records the address and key in `~/.duckycode/`.
- `scripts/launch.sh` is the extension's `remoteCommand`. It `srun`s the orchestrator into that job, so nothing runs on the login node. While the job is still queued, it tells the editor so.

Edit the paths at the top of both scripts for your account.

## Running the demo

1. Open `demo/weather-service/` as a folder in VS Code, then open `weather/api.py`.
2. Run **DuckyCode: Open Pair Programming Panel** (or click DuckyCode in the status bar). It pre-bakes the demo request; wait for **Ready**.
3. Press **▶**. It states its plan, creates `weather/cache.py`, types the cache while narrating, then switches to `api.py` and wires it in.
4. Talk to it:
   - **Mic button:** turns hands-free listening on. Just speak. DuckyCode's own voice is ignored.
   - **Text box** (under the controls): type instead of talking.
   - **Esc:** interrupt and type a change.
5. **Explain:** highlight any code, then click **Explain** (or right-click → *DuckyCode: Explain This Code*). It walks through it in the order a person would and opens other files to follow the code. It never changes anything.
6. **Auto / Step:** in Step mode it pauses with "Does that make sense?" Say "yes", or ask a question.
7. **Keep / Undo:** accept or revert everything it changed, across every file. **Clear** resets the conversation.

A suggested five-minute flow: explain the handler, press play, interrupt with "why does it need a time-to-live?", ask "how do these pieces fit together?" for a diagram, then Keep.

## Results

| Setup | Decode speed |
|---|---|
| Qwen3-235B Q4_K_M, experts in CPU RAM, one GPU | ~3–5 tok/s |
| Qwen3-Coder-480B, same setup | ~3.6 tok/s |
| Simulated 32 GB RAM / 8 GB VRAM laptop with Gen4 NVMe (expert-cache replay) | ~1.6 tok/s |

Human typing pace is about 1–3 tok/s, which is why it works.

## Credits

Inference runs on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Other components:
- the [Qwen3](https://huggingface.co/Qwen) models;
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) for the voice;
- [Whisper](https://huggingface.co/openai/whisper-small.en) for speech recognition;
- [Mermaid](https://mermaid.js.org/) for diagrams.
