<p align="center">
  <a href="https://intrafere.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/images/intrafere-logo-dark.png">
      <img src="docs/images/intrafere-logo-light.png" alt="Intrafere logo" width="150">
    </picture>
  </a>
</p>

# MOTO Autonomous ASI
## Autonomous Prototype Superintelligence for Rigorous Research and Solution Generation, with Optional Lean 4 Proof Verification
**Version: 1.1.16**

**Runtime & License**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Node.js 20.19+](https://img.shields.io/badge/node-20.19+-green.svg)](https://nodejs.org/)

**Inference Capabilities**

[![ChatGPT Subscription](https://img.shields.io/badge/ChatGPT_Subscription-Codex_OAuth-10a37f.svg)](https://chatgpt.com/)
[![SuperGrok Subscription](https://img.shields.io/badge/SuperGrok_Subscription-xAI_OAuth-black.svg)](https://grok.com/)
[![Sakana Fugu Subscription](https://img.shields.io/badge/Sakana_Fugu-Subscription_API-e85d75.svg)](https://sakana.ai/fugu/)
[![Kimi Code Subscription](https://img.shields.io/badge/Kimi_Code-Subscription_API-1f6feb.svg)](https://www.kimi.com/code/)
[![Claude API: API Key](https://img.shields.io/badge/Claude_API-API_Key-d97757.svg)](https://platform.claude.com/)
[![Amazon Bedrock: API Key](https://img.shields.io/badge/Amazon_Bedrock-API_Key-ff9900.svg)](https://aws.amazon.com/bedrock/)
[![OpenRouter: API Key](https://img.shields.io/badge/OpenRouter-API_Key-6467f2.svg)](https://openrouter.ai/)
[![LM Studio: Local Models](https://img.shields.io/badge/LM_Studio-Local_Models-7c3aed.svg)](https://lmstudio.ai/)
[![vLLM: Local Server](https://img.shields.io/badge/vLLM-Local_Server-30a2ff.svg)](https://docs.vllm.ai/)
[![OpenAI-Compatible: Any Endpoint](https://img.shields.io/badge/OpenAI--Compatible-Any_Endpoint-412991.svg)](#openai-compatible-endpoints)

**A breakthrough in AI-automated theorem generation. Press the one-click launcher file "Click To Launch MOTO.bat" to run the program. MOTO is an autonomous research and solution-generation system powered by Intrafere Research Group's prototype-superintelligence discovery of [Top-P Exploration Through Structured Brainstorming & Validated Feedback](https://intrafere.com/structured-brainstorming-validated-feedback/): a combination of reiterative brainstorming, validation, feedback, and pruning that creates prototype-level superintelligence using creative/combinatory multi-model data from nearly any combination of AI models. When relevant and enabled, MOTO pairs this exploration with automated theorem generation and Lean 4 machine-checked proofs for the exact formal statements it successfully proves.**

<p align="center">
  <img src="docs/images/moto-autonomous-research.png" alt="MOTO's Autonomous Research screen during a run: the research goal, the current brainstorm with accepted, pruned, and queued counts, run statistics, and the Live Activity feed of accepted and rejected submissions" width="900">
</p>
<p align="center"><em>Autonomous Research mid-run (illustrative sample data).</em></p>

MOTO is a fully automated invention and research generator. It generates novel and publication-worthy research papers in editable LaTeX code, and it can formalize candidate theorems and lemmas in Lean 4 while only storing proofs that Lean 4 accepts as mathematically verified. Lean 4 automation gives the user machine-checked verification for the exact formal statements produced, while informal papers and interpretations should still be reviewed with scrutiny. Unlike programs that may look similar, MOTO finds novel solutions with 0 creative user input required after launch: press start and let it run for hours or days while it autonomously searches for new solution paths. This exact version of MOTO is customized to be useful for any discipline with an interest in creative and novel solution generation in S.T.E.M.: physicists, engineers, mathematicians, chemists, researchers, etc. This harness and the discovery of Top-P exploration can also easily be modified for topics such as chatbots, niche research, AI CAD and 3D model generation, AI image generation, robotics, or anything requiring creative output and/or general autonomy. MOTO's novel brainstorming and rejection/validation stage allows autonomous long-term runtime without user intervention — if desired, research can be conducted for days or weeks without user input.

### The Core Discovery: Top-P Exploration 

MOTO is built on a [key insight](https://intrafere.com/structured-brainstorming-validated-feedback/) about how generative transformers operate: **transformers predict what tokens come next, so providing them with their own prior ideas enables deeper probing of the solution space**. At Intrafere, we have been calling this constrained brainstorming **solution basin aggregation** — each round of brainstorming explores a richer, more informed landscape, and the cross-recombination of "mined" knowledge compounds to create new insights that do not exist from the model's training alone. Intrafere considers this the mechanism that produces [ASI-like results](https://intrafere.com/structured-brainstorming-validated-feedback/) in practice. MOTO essentially "mines" creativity from a transformer's knowledge set, and this compounding effect is what differentiates it from traditional single-pass AI.

The brainstorming phase runs **multiple submitters in parallel**, each independently exploring the solution space, funneled into a **single bottleneck validator** — a completely separate model instance whose only job is to decide whether each submission genuinely advances the knowledge base. This architectural separation between creative exploration and critical evaluation mitigates the hallucination loops and drift that plague single-model autonomous agents. Every rejection carries specific feedback that steers the next round of exploration, so failure is never wasted. Iterative pruning continuously removes entries that become redundant as stronger ideas emerge, producing an ever-denser, self-refining knowledge base. [View the learning curve data](https://intrafere.com/motos-brainstorming-potential-data/) for empirical evidence of this approach.

### How Research Compounds Across Tiers

<p align="center">
  <img src="docs/images/moto-three-tiers.svg" alt="Diagram of MOTO's three tiers: parallel submitters and one validator build a brainstorm, each explored brainstorm becomes a research paper, finished papers become references for the next brainstorm, an optional third tier writes the final answer, and optional Lean 4 proof checks run after every brainstorm and paper" width="900">
</p>

Once a brainstorm is sufficiently explored, MOTO writes a research paper from it. This step then repeats — papers become a new "Tier 2" brainstorm. Previous papers are referenced in future brainstorms and future papers. This set of Tier 2 papers is another higher-order brainstorm-like database, which also self-prunes newly discovered incorrect or redundant papers just like the Tier 1 short-hand idea brainstorm does. A third tier generates the final answer, capable of producing book-length volumes.

MOTO may produce many brilliant papers as it runs; these intermediate papers are answers that rival traditional paid cloud deep research. As the user, observe MOTO as often or as little as you'd like — skip its autonomy and force it into final answer generation, or stop it early and select one of its highly creative pre-final answer papers. If the operator allows, let MOTO run for many hours and produce a final answer from its long-form synthesis mode. MOTO autonomously decides whether to output a short-form answer or collect existing papers into a long-form academic volume. With models that have context limits over 131,000 tokens, the harness easily produces final volumes exceeding 40,000 words autonomously. The built-in "critique" feature allows the user to direct-inject the full volume into nearly any AI model of their choice for evaluation. MOTO writes papers in reverse order — body first, conclusion second, introduction last — to avoid constraining the creative process with premature structural commitments. MOTO is a research prototype; the AI(s) are producing this content partially unguided and all papers should be judged with extreme scrutiny.

### Secondary Feature: Automated Theorem Generation with Lean 4 Verification

Paired with Top-P Exploration — and secondary to it — MOTO has an **optional automated theorem generation pipeline** that turns the autonomous brainstorm/proof-sketch database and paper stream into **machine-checked Lean 4 proofs**. When `lean4_enabled` is on, the coordinator first runs a one-shot *proof-framing gate* to decide whether the user's prompt is proof-amenable; if it is, every subsequent brainstorm and paper becomes a candidate source for formalization. After each completed brainstorm (Tier 1) and each completed paper (Tier 2 / Tier 3 chapter), a dedicated proof stage runs.

**Lean 4 is authoritative.** SMT results are hints only — they never substitute for Lean verification, and any proof that would compile only because of a `sorry` or `admit` is rejected. The pipeline is entirely silent and skipped when `lean4_enabled=False`, so it never blocks brainstorm or paper completion; the default hosted image stays Lean-free and Z3-free. A manual-check endpoint (`POST /api/proofs/check`) also lets you re-run the pipeline on any stored brainstorm or paper after the fact, and the compiler's "rigor mode" reuses the same Lean 4 checker to upgrade lemmas inside a paper as it's being written.

MOTO also includes a non-blocking Assistant memory layer. As submitters, writers, proof solvers, and LeanOJ solvers work, MOTO observes the current prompt/phase/target, searches local verified proof history and SyntheticLib4 when enabled, and prepares an up-to-7 memory-support pack. The main workflow never waits for this search; when a relevant pack is ready, it is injected as optional supporting context into later eligible producer calls. Validators and critique phases never receive Assistant memory.

Manual proof checks offer two execution choices: a compatibility-preserving single round, or an unbounded loop with automatic live-context pruning that remains active until the operator stops it. Pruning is occurrence-level and non-destructive. A pruned proof is suppressed only from the owning run's live model context; its Lean source, certificate, graph and history visibility, downloads, future-run proof-memory retrieval, and SyntheticLib-facing eligibility remain intact. This control does not change Autonomous Research's existing automatic proof-round count.

Give the program a try — MOTO is as cool as it sounds. Windows has a one-click launcher and Ubuntu 24.04 now has a repo-root launcher too. Use the two links below to download Python and Node.js, they should automatically install in seconds. Once those are downloaded, click the green "< > Code" drop-down menu on the top right of this GitHub page and download the zip file. On Windows, extract it to your desktop and double-click `Click To Launch MOTO.bat`. On Ubuntu 24.04, extract it and run `bash linux-ubuntu-launcher.sh`. Configure provider access through **OpenRouter/OAuth** with an OpenRouter API key, or connect LM Studio for local/faster performance. Desktop **oAuth** logins such as OpenAI Codex or xAI Grok/SuperGrok are supplementary model providers after startup, not a standalone startup path, because RAG embeddings still require OpenRouter, LM Studio, or hosted FastEmbed. xAI Console API keys are separate from Grok subscription OAuth and may consume API credits. Then select your agents in the settings profile - if desired and you are unsure you may use the preselected "fastest" profile.

***Now you are set up and every time you press launch your home lab is ready for your prompt!*** **Give MOTO the toughest question you can think of and press start to begin YOUR creations!**

**Created by [Intrafere™ LLC](https://intrafere.com)** | [News & Updates](https://intrafere.com/moto-news/)

---

## Outline of MOTO's S.T.E.M. Research and Solution System

MOTO (Multi-Output Token Orchestrator) is a high-risk high-reward, novelty-seeking S.T.E.M. research and solution system designed to run for days at a time after you press start, without user interaction. Mathematics, theorem discovery, and formal proof remain first-class capabilities whenever relevant. This program can support multiple simultaneous models working in parallel from local LM Studio, OpenRouter API keys, desktop OAuth providers such as OpenAI Codex/ChatGPT and xAI Grok/SuperGrok, any OpenAI-compatible endpoint you add yourself, or a mix of those providers.

On Windows desktop, MOTO holds system-required, execution-required, and display-required Power Requests while a top-level workflow is active and restores normal power behavior when it stops. The display stays on during the run, because on Modern Standby PCs an idle screen-off begins standby; you can still switch the monitor off with its own button. Explicit Sleep, lid-close, Hibernate, shutdown, and critical-battery actions are not blocked. On Modern Standby systems running on battery, Windows may terminate these requests five minutes after the configured sleep timeout; use AC power for unattended long runs. Hosted/generic mode does not use this desktop power request.

### Key Features

- 🤖 **Autonomous Topic Selection, Brainstorming, and Paper Generation**: AI chooses research avenues based on high-level goals and produces you a final answer with ZERO extra user input. Let MOTO run for days using the best models without touching it, or for a few hours using a faster draft model. How deep you research and how long it takes is left up to you, the user.
- **OpenRouter/OAuth**: Supports local LM Studio models, OpenRouter API-key models, and desktop-only OAuth subscription logins as separate provider paths. Run local LM Studio models offline, use OpenRouter to access many third-party providers, or add OpenAI Codex/ChatGPT or xAI Grok/SuperGrok OAuth for subscription-backed chat/model roles. OAuth is supplementary because RAG embeddings are routed separately through LM Studio, vLLM, OpenRouter, or hosted FastEmbed.
- **vLLM (desktop only)**: Point MOTO at your own vLLM servers under `Inference Connectivity > vLLM`. MOTO detects each served model and its context window, lets every role use vLLM as its provider, and can use a vLLM embedding model for RAG, so vLLM can replace LM Studio or cloud providers entirely.
- **Any OpenAI-compatible endpoint (desktop only)**: If a provider is not listed, you can still use it. Add any hosted or self-run OpenAI-compatible Chat Completions API under `OpenRouter & Cloud Subscriptions > Manual OpenAI-Compatible Endpoint Setup` with a base URL and an optional API key, then every role can pick its models. See [OpenAI-Compatible Endpoints](#openai-compatible-endpoints).
- **Wolfram|Alpha verification (optional)**: While brainstorming, working on Lean 4 proofs, or writing a paper, models can check calculations with Wolfram|Alpha before relying on them. When it is off, models are never told about it. Add your Wolfram App ID under `Agent Tools > Wolfram Alpha`. Wolfram Research is an official partner of MOTO.
- **Optional Automated Theorem Generation (Lean 4)**: When enabled, every brainstorm and paper is run through a parallel proof pipeline that identifies theorem/lemma candidates, searches Mathlib for relevant lemmas, optionally runs Z3/SMT for conservative early-exit hints, then attempts Lean 4 formalization (up to 5 retries per candidate with failure-hint direct injection). Only Lean 4-verified proofs are stored, and novel proofs are fed back into subsequent brainstorming as highest-priority context. Secondary to Top-P Exploration and silent when disabled.
- 🌐 **Auto Top-p Translate**: Read MOTO's papers, proofs, brainstorms, and results in your own language. Turn it on under `Agent Tools > Auto Top-p Translate`, pick your languages, and choose a translator model and a validator model. MOTO translates outputs in the background while your research keeps running: the translator sees the whole document, chooses which part to work on, and can improve any part again, and the validator checks every attempt; math, code, and Lean proofs are kept exactly as written. A language switch in each viewer shows the translation as it becomes ready, **Request translation** queues a single document, and **Translate all** covers older work. Translator calls are kept out of workflow token totals and paper model credits.

---

## 🚀 Quick Start

### Prerequisites

Before installation, you need:

1. **Python 3.10+** - [Download here](https://www.python.org/downloads/)
   - Windows one-click launches try to install Python 3.12 automatically with `winget` if Python is missing.
   - If Windows does not expose the new Python runtime to the current console immediately, the launcher refreshes its environment and relaunches itself once.
   - ⚠️ **IMPORTANT**: If installing manually, check "Add Python to PATH" during installation.
2. **Node.js 20.19+ or 22.12+** - [Download here](https://nodejs.org/)
   - Windows one-click launches try to install Node.js LTS automatically with `winget` if Node.js is missing or too old.
   - The launcher refreshes its environment after Node.js installation so `npm install` child scripts can resolve `node` immediately.
3. **LM Studio** (optional but HIGHLY recommended - otherwise your system will need to pay OpenRouter for RAG embedding calls, which is very slow compared to LM Studio's local embeddings) - [Download here](https://lmstudio.ai/)
   - If using OpenRouter, then download and load at least one model (e.g., DeepSeek, Llama, Qwen - older models and some models below 12 billion parameters may struggle; however, it is always worth a try!)
   - **Load the LM Studio RAG agent [optional but HIGHLY recommended for much faster outputs/answers]**: Load the embedding model `nomic-ai/nomic-embed-text-v1.5` in your LM Studio "Developer" tab (server tab) (search for "nomic-ai/nomic-embed-text-v1.5" to download it in the LM Studio downloads center). Please note: you may need to enable "Power User" or "Developer" to see this developer tab - this server will let you load the amount and capacity of simultaneous models that your PC will support. In this developer tab is where you load both your nomic-ai embedding agent and any optional local hosted agents you want to use in the program (e.g., GPT OSS 20b, DeepSeek 32B, etc.). **If you do not download LM Studio and enable the Nomic agent the system will run much slower and cost slightly more due to having to use the paid service OpenRouter for RAG calls.**
   - Start the local server (port 1234)
   - **Using vLLM instead?** Start a vLLM server for a chat model and another for an embedding model such as `nomic-ai/nomic-embed-text-v1.5`, each on its own port and not on port 8000 (MOTO uses it), for example `vllm serve <model> --port 8001`. Then add the server addresses under `Inference Connectivity > vLLM`; models and context windows are detected for you.
4. **If using cloud AI - configure OpenRouter/OAuth**:
   - **OpenRouter API key**: Sign up at OpenRouter.ai and get a paid or free API key to use cloud models from many providers. You can see which models are free by checking the "show only free models" checkbox(es) in MOTO settings.
   - **oAuth login (desktop only)**: In the `OpenRouter/OAuth` overlay, choose the `OAuth` section to sign in through a supported subscription OAuth provider such as OpenAI Codex/ChatGPT or xAI Grok/SuperGrok. This is separate from regular API-key billing, unavailable in hosted/generic mode, and supplementary to an OpenRouter key or LM Studio because OAuth providers do not supply MOTO's RAG embeddings.
5. **On first startup, pick your provider path**: After you acknowledge the disclaimer, MOTO will prompt you to configure OpenRouter or confirm that LM Studio is running with both `nomic-ai/nomic-embed-text-v1.5` and a usable chat model loaded. If you save an OpenRouter key there, the recommended default autonomous profile is applied immediately so you can open Settings and see it already selected. Desktop OAuth logins can also be configured from the header after startup, once the embedding-capable provider path is ready.

#### Privacy and External Data Flow

Your provider choices determine what leaves the machine:

- **Closest to offline during normal research:** use LM Studio at its default loopback address for both model inference and embeddings, and leave OpenRouter, desktop cloud providers, Wolfram|Alpha, and other optional network integrations disabled.
- **OpenRouter or desktop OAuth/subscription provider:** the provider receives the complete model-visible context assembled for each selected role. Depending on the workflow, this may include prompts, uploaded or retrieved text, accumulated research, drafts, proof material, feedback, and tool results.
- **OpenAI-compatible endpoint:** the endpoint you added receives the same model-visible context for each role that uses it. With a self-run endpoint on your own machine or network, that context stays there.
- **Wolfram|Alpha enabled:** Wolfram Research is an official partner of MOTO. Wolfram receives each computational query that a brainstorm, proof, or writing model generates and the App ID. A cloud model also receives the result of its own query.
- **Hosted/generic mode:** embeddings run inside the sandbox with FastEmbed, but language-model inference uses OpenRouter, so hosted operation is not near-offline.

Desktop credentials are persisted through the operating system's credential store, not browser `localStorage`; hosted credentials are environment-injected or held in backend process memory. “Near-offline” is not an air-gap guarantee: installation, updates, package/model downloads, optional Lean/Mathlib setup, non-loopback LM Studio configuration, and enabled integrations can use the network. Before processing sensitive material, read the full [security, privacy, credential-storage, logging, and provider-retention guidance](SECURITY.md#privacy-and-external-data-flow).

#### Optional Lean 4 / SMT Proof Verification Requirements

Lean 4 proof verification is optional. The launcher prepares it when available, but normal brainstorming and paper generation still run when Lean 4 is disabled or unavailable.

- **Lean 4 / elan / lake**: Required only when `lean4_enabled` is turned on. The launcher attempts a one-time `elan` install and expects both `lean` and `lake` to be available afterward.
- **Git and internet access**: Required for the first Lean 4 workspace setup because Mathlib is fetched through Lake.
- **Mathlib storage**: Plan on several additional GB for the repo-local Lean workspace, Mathlib sources, and prebuilt `.olean` cache. First setup can take a while.
- **Long folder paths on Windows**: Mathlib's compiled files are nested deep inside the Lean workspace, and Lean can't read files past 260 characters even with Windows long paths turned on. When MOTO's folder is too deep, the launcher keeps the Lean workspace in `%LOCALAPPDATA%\MOTO\lean` instead and removes the unusable copy inside the MOTO folder. If that isn't possible, it disables proof verification and asks you to move MOTO to a short path such as `C:\MOTO`.
- **Z3 / SMT**: Optional. When `smt_enabled` is turned on, MOTO uses Z3 only for conservative hints; Lean 4 remains authoritative. The launcher attempts to find or download Z3, and advanced users can provide a path through the proof settings or `MOTO_Z3_PATH`.
- **Linux note**: On Ubuntu 24.04, make sure `python3`, `python3-venv`, `bash`, `curl`, `git`, Node.js, and npm are available. A desktop keyring backend is recommended if you want provider keys saved securely.

### Installation

#### Windows (One-Click Launcher)

1. Clone or download this repository
2. Start LM Studio and load your models and "nomic-embed-text-v1.5" agent **and/or** have your OpenRouter API key ready. Desktop OAuth logins are optional add-ons after startup.
3. **Double-click `Click To Launch MOTO.bat`**
4. After acknowledging the disclaimer, choose one of the startup setup paths:
   - Open `OpenRouter/OAuth` to enter your OpenRouter API key
   - Optionally configure an OAuth provider login from the same header overlay after startup (desktop only)
   - Confirm that LM Studio is already running with a loaded model
   - Then open Settings to keep the recommended profile or switch to your saved team profile / another default profile
5. The launcher will:
   - Check all prerequisites
   - Install missing Windows Python/Node.js runtimes with `winget` when available
   - Install Python and Node.js package dependencies automatically
   - Create necessary directories
   - Check the official GitHub `main` build manifest before startup
   - Offer a prompted update flow for supported installs when `main` is ahead
   - Start backend and frontend servers
   - Open the UI in your browser

**That's it!** The system will usually be running at `http://localhost:5173`. If another local MOTO instance already owns the default ports, the launcher now opens an isolated second instance on the next free backend/frontend port pair instead of stopping the first instance.

#### Ubuntu 24.04 (Launcher + Updater Parity)

1. Clone or download this repository
2. Start LM Studio and load your models and `nomic-embed-text-v1.5` **and/or** have your OpenRouter API key ready. Desktop OAuth logins are optional add-ons after startup.
3. From the repo root, run:

```bash
bash linux-ubuntu-launcher.sh
```

4. The Ubuntu launcher will:
   - Create and reuse a repo-local `.venv` so package installs do not mutate the system Python
   - Check Python, Node.js, Playwright, and desktop keyring readiness
   - Check the official GitHub `main` build manifest before startup
   - Offer the same prompted update flow used by Windows for supported installs
   - Reuse the same multi-instance runtime contract and preservation rules as Windows
   - Start backend and frontend services in separate desktop terminals when available, or fall back to background logs under the active log root if no desktop terminal emulator is available
   - Open the UI in your browser

**Ubuntu note:** If Playwright or the desktop keyring is unavailable, the launcher stays runnable and explains the limitation. Saved provider keys will only persist when a Linux desktop keyring backend is available.

**Linux support note:** Ubuntu 24.04 is the tested Linux launcher target. Other Linux distributions may work through the manual installation flow if they provide compatible Python, Node.js/npm, shell, keyring, Lean 4/elan, and browser dependencies, but they are best-effort unless explicitly tested.

### Build Identity and Update Contract

- `moto-update-manifest.json` is the authoritative Build 0 updater/build identity manifest for the `main` branch.
- `GET /api/features` exposes the public build-comparison fields `version`, `build_commit`, `update_channel`, and `api_contract_version`.
- Official update comparisons target GitHub `main`, not GitHub Releases.
- `Click To Launch MOTO.bat` is the authoritative Windows launcher entrypoint and delegates to `moto_launcher.py`.
- `linux-ubuntu-launcher.sh` is the authoritative Ubuntu 24.04 launcher entrypoint; it bootstraps the repo-local `.venv`, delegates to `moto_launcher.py`, and is used again for relaunch after an update when MOTO was started from that wrapper.
- Clean extracted ZIP installs and clean `main`-tracking git clones are the supported automatic update-apply targets.
- Dirty or locally mutated repos remain runnable, but they are update-detection-only and are not eligible for automatic update-apply behavior.
- If launcher-managed backend/frontend services from this install are still running, the updater warns and skips update-apply until those services are closed.
- If GitHub `main` is reachable but `moto-update-manifest.json` is not published there yet, the launcher falls back to branch-head comparison and keeps update-apply disabled until the manifest is present.
- After installing frontend dependencies, the launcher runs a read-only high/critical `npm audit` and warns about findings. It never runs `npm audit fix` on your machine; dependency fixes ship as updated lockfiles.
- Preservation is defined against the active runtime roots, not only the default folders. The launcher may use `backend/data`, `backend/logs`, or instance-scoped `.moto_instances/<instance_id>/...` roots, and browser storage prefixes plus OS-keyring namespaces are part of that same preserved state boundary.

---

## 📖 Usage Guide

### Mode 1 - Autonomous Mode (multi-paper writer):

1. Go to **Autonomous Research** tab
2. Enter high-level research goal (e.g., "Solve the Langlands Bridge problem")
3. Configure model settings for all roles
4. Click **Start Autonomous Research**
5. System will:
   - Autonomously select research topics
   - Build brainstorm databases
   - Generate complete papers
   - Create final answer synthesis (after 5 papers)

### Mode 2 - Single Paper Writer (advanced/manual mode):

#### Mode 2, step 1: Aggregator (Knowledge Building)

1. Go to **Aggregator Interface** tab
2. Enter your research prompt (e.g., "Explore connections between modular forms and Galois representations")
3. Configure settings:
   - Select submitter and validator models
   - Set context window sizes (default: 131072 tokens)
   - Configure 1-10 submitters (default: 3)
4. Click **Start Aggregator**
5. Monitor progress in **Aggregator Logs** tab
6. View accepted submissions in **Live Results** tab

#### Mode 2, step 2: Compiler (Paper Generation)

1. Go to **Compiler Interface** tab
2. Enter compiler-directing prompt (e.g., "Build a paper titled 'Modular Forms in the Langlands Program'")
3. Configure settings:
   - Select Validator, Writing Submitter, and Rigor & Proofs Submitter models
   - Set context windows and output token limits
4. Click **Start Compiler**
5. Watch real-time paper construction in **Live Paper** tab
6. Monitor metrics in **Compiler Logs** tab

### Terminal and AI-agent control (`moto` command)

The launcher installs a `moto` command (plus the `moto-asi` alias) so people and AI agents such as OpenClaw or Claude Code can drive MOTO from any terminal. The command files go in a MOTO-owned folder (`%LOCALAPPDATA%\MOTO\bin` on Windows, `~/.local/bin` on Linux). On Windows that folder is added to the end of your user PATH, so existing commands keep priority. If another program already uses the name `moto`, MOTO leaves it alone and installs only `moto-asi`. Open a new terminal after the first launch.

```bash
moto status                                   # is MOTO running, what is it doing, does anything need attention?
moto launch --no-browser                      # start MOTO without opening the app
moto keys set openrouter < key.txt            # save a provider key (read from stdin, never typed as an argument)
moto vllm set http://127.0.0.1:8001 http://127.0.0.1:8002   # use your vLLM servers (models and context windows are detected)
moto autonomous start --model openai/gpt-5 --prompt "Your research question"
moto events                                   # follow live activity (reconnects if the stream drops)
moto wait --papers 1                          # block until the first paper is done
moto autonomous papers                        # list completed papers
moto autonomous stop                          # stop; progress is kept
moto think start --prompt-file question.txt --max-runtime 2h   # hand MOTO one hard question
moto think answer                             # MOTO's one answer to that question
moto shutdown                                 # stop the workflow, then close MOTO cleanly
moto --help                                   # every command
```

- **Deep thinking for AI agents (`moto think`)**: an agent such as OpenClaw or Hermes Agent can work normally and hand MOTO any decision or idea that deserves much deeper thought. `moto think start` explores the question with your saved model settings (parallel brainstorming checked by a validator), then makes one model call that answers the original question from what it explored. It does not assume you want a paper: `--papers` and `--proofs` add research papers or Lean-verified proofs only when asked. MOTO writes the answer when the exploration finishes on its own, when the optional `--max-runtime` (for example `45m`, `2h`, `1d`) is reached, or on `moto think finish`; MOTO enforces the limit itself. The agent checks back with `moto think status` or `moto think wait --timeout SECONDS` and reads the result with `moto think answer`. `moto think resume` explores further and answers again. `moto autonomous start` accepts `--max-runtime` too; a limit applies to that one start and is never remembered.

- Start commands reuse the model settings from the last time you started that workflow. On a fresh install, `--model` builds settings that use one model for every role (OpenRouter context and output limits are filled in; other providers need `--context` and `--max-tokens`). `moto config init <mode> --model ... -o FILE` writes those settings to a file you can edit and pass back with `--config FILE`. `--set` changes single fields, including nested ones such as `submitter_configs.*.model_id=...`.
- Other commands: `login codex|grok` (subscription sign-in), `proofs` (proof checks, records, certificates, search, Lean settings), `settings`, `retry openrouter|solution-path`, `alerts`, and `update check|apply`.
- `moto routes [text] --schema` lists every REST route with its request shape, and `moto api METHOD PATH` calls any of them (`--data JSON`, `--file` uploads, `-o FILE` downloads).
- Add `--json` for machine-readable output. Exit codes: 0 ok, 1 error, 2 usage, 3 MOTO not running, 4 request rejected by MOTO.
- `moto skill install` installs an agent skill for OpenClaw (`--target claude` for Claude Code). `moto skill show` prints it.
- Manage the command with `moto install-cli` / `moto uninstall-cli`. Set `MOTO_SKIP_CLI_INSTALL=1` to stop the launcher installing it.
- The running backend writes `<data root>/.moto_control.json` (its loopback URL and per-launch access token) so `moto` can find it. The file is removed at shutdown and is never written in hosted mode.

---

## 🛠️ System Architecture

### Technology Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn
- **Frontend**: React, Vite, Tailwind CSS
- **AI**: LM Studio API, vLLM OpenAI-compatible servers, any other OpenAI-compatible Chat Completions endpoint, OpenRouter API, desktop OAuth providers such as OpenAI Codex/ChatGPT and xAI Grok/SuperGrok
- **RAG**: ChromaDB, Nomic Embeddings (LM Studio or a vLLM embedding server), or OpenRouter embeddings fallback if no local embedding model is available (not recommended - slower).
- **WebSocket**: Real-time updates

### Key Components

- **RAG System**: 4-stage retrieval (query rewriting, hybrid recall, reranking, packing)
- **Multi-Agent Coordinator**: Manages parallel submitters and sequential validation
- **Context Allocator**: Direct injection vs RAG routing based on token budgets
- **Workflow Predictor**: Predicts next 20 API calls for boost selection
- **Boost Manager**: Selective task acceleration with OpenRouter
- **Live Activity Assurance**: Model failures, retries, validator outcomes, and terminal
  run causes use stable workflow-scoped identity and bounded secret-redacted detail so
  live and recovered activity remain consistent without treating provider failures as
  semantic rejections.

---

## 📁 Project Structure

```
moto-math-variant/
├── backend/
│   ├── aggregator/          # Tier 1: Multi-agent knowledge aggregation
│   ├── compiler/            # Tier 2: Paper compilation and validation
│   ├── autonomous/          # Tier 3: Autonomous topic selection and synthesis
│   ├── leanoj/              # LeanOJ Proof Solver (proof-only mode)
│   ├── api/                 # FastAPI routes and WebSocket
│   ├── shared/              # Shared utilities, models, API clients
│   │   └── translation/     # Auto Top-p Translate background service
│   ├── scripts/             # Utility and legacy startup helper scripts
│   └── data/                # Persistent storage (databases, papers, logs)
├── frontend/
│   └── src/
│       ├── components/      # React components for UI
│       ├── hooks/           # Shared React hooks
│       ├── utils/           # Shared frontend helpers
│       └── services/        # API and WebSocket clients
├── agent-skills/
│   └── moto/SKILL.md        # Agent skill for the `moto` command (OpenClaw / Claude Code)
├── tests/                   # Regression, security, and workflow tests
├── scripts/                 # Local check scripts (CI parity, CodeQL, publish safety)
├── docker/                  # Hosted backend entrypoint
├── docs/
│   └── images/              # README graphics
├── .claude/
│   └── rules/               # AI agent design specifications (full system documentation)
├── Click To Launch MOTO.bat  # One-click Windows launcher
├── linux-ubuntu-launcher.sh  # Ubuntu 24.04 launcher
├── moto_launcher.py          # Internal Python launcher orchestration
├── moto_updater.py           # Build 1 updater helper and launcher state manager
├── launcher_https.py         # Verified HTTPS for launcher and updater downloads
├── moto_cli.py               # `moto` / `moto-asi` terminal and AI-agent control command
├── Dockerfile               # Hosted (API-only) backend image
├── requirements.txt         # Python dependencies
├── requirements-generic.txt # Extra dependencies for the hosted backend
└── package.json             # Node.js dependencies
```

---

## ⚙️ Configuration

### Model Selection

**Aggregator**:
- 1-10 submitters (configurable, default 3)
- Each submitter can use different models
- Single validator model (for coherent Markov chain)

**Compiler**:
- Validator model (coherence/rigor checking)
- Writing Submitter model (outline, construction, review)
- Rigor & Proofs Submitter model (Lean/proof work and rigor enhancement)

**Autonomous Research**:
- All aggregator and compiler roles configurable
- Separate models for topic selection, completion review, etc.

### OpenRouter/OAuth

Each role supports:
- **Provider**: LM Studio (local), vLLM (your own local or LAN server), OpenRouter (cloud API key), desktop OAuth providers such as OpenAI Codex and xAI Grok/SuperGrok, or any OpenAI-compatible endpoint you have added
- **Model Selection**: Choose from available models
- **Host/Provider**: Select a specific OpenRouter provider when needed
- **Fallback**: Optional local fallback (an LM Studio or vLLM model) if a role's provider fails or runs out of credits

`OpenRouter/OAuth` in the header is where you manage OpenRouter credentials and desktop OAuth logins. OpenRouter keys are stored through the backend keyring in desktop/default mode and in memory in hosted/generic mode. Desktop OAuth logins store tokens securely on the desktop backend and are selected through the `oAuth` provider dropdown; supported providers include OpenAI Codex/ChatGPT and xAI Grok/SuperGrok. These OAuth paths are separate from regular API-key billing, are not available in hosted/generic mode, and cannot be the only startup provider because MOTO's RAG embeddings are not routed through OAuth providers.

### OpenAI-Compatible Endpoints

Desktop only. MOTO can use any hosted or self-run API that speaks the OpenAI Chat Completions format, even when the provider has no button of its own.

1. Open `OpenRouter & Cloud Subscriptions` in the header and choose `Manual OpenAI-Compatible Endpoint Setup`.
2. Add an endpoint: a name, its base URL, and an API key if it needs one. Keys are stored in the OS keyring.
3. Add the models you want to use. Enter each model's context window and maximum output tokens. MOTO fills these in only when the endpoint publishes them and never guesses.
4. Optionally set each model's reasoning style, whether it accepts a temperature and tool calls, and its prices per million tokens for the spend meter.
5. Pick the endpoint's button in any role's provider selector. Its models can also be a role's fallback.

These endpoints supply chat models only. RAG embeddings still need LM Studio, a vLLM embedding model, or OpenRouter, so an OpenAI-compatible endpoint cannot be your only provider at first startup. They are not available in hosted/generic mode.

### Context and Output Settings

All configurable per role:
- **Context Window**: Default 131072 tokens (user-adjustable)
- **Max Output Tokens**: Default 25000 tokens (recommended for reasoning models)

---

## 🔧 Troubleshooting

### Installation Issues

**"Python not recognized"**
- Double-click `Click To Launch MOTO.bat` again so it can try the `winget` Python install path
- If automatic install is unavailable, reinstall Python and check "Add Python to PATH"
- Verify: `python --version` in terminal

**"Node not recognized"**
- Double-click `Click To Launch MOTO.bat` again so it can try the `winget` Node.js LTS install path
- If automatic install is unavailable, install Node.js LTS from nodejs.org
- Verify: `node --version` in terminal

**"pip install failed"**
- Check internet connection
- Try: `python -m pip install --upgrade pip`
- Run as administrator if permission errors

### Runtime Issues

**"Failed to connect to LM Studio"**
- Ensure LM Studio is running
- Start the local server in LM Studio (port 1234)
- Load at least one model
- Load embedding model: `nomic-ai/nomic-embed-text-v1.5`

**"Port already in use"**
- MOTO now preserves the first local instance and launches a second isolated instance on the next free port pair when needed
- Close other apps using ports 8000 or 5173 only if you specifically want the default instance to reclaim those ports
- Restart computer if needed
- Use different ports in config

**High rejection rate**
- Check models are generating valid JSON
- Review validator reasoning in logs
- Ensure prompt is clear and specific
- Use larger models for better results
- View the learning curve analysis on the Intrafere.com website and ensure you are not just at a learning curve wall - hundreds of rejections in a row before the first acceptance in the brainstorming session can be common.

**System running slow**
- Use faster/smaller models
- Reduce context window size
- Close resource-intensive apps
- Check RAG cache performance in logs

### Common Error Messages

**"ChromaDB corruption detected"**
- Delete the active instance data root's `chroma_db` folder (for the default desktop instance this is `backend/data/chroma_db`)
- Restart the system (the launcher preserves runtime roots; it does not automatically clean ChromaDB)

**"Context window exceeded"**
- Reduce context size in settings
- System will automatically offload to RAG
- Check logs for detailed token usage

**JSON and output errors**
- Monitor your model(s) output(s) occasionally to see if it's stuck in output loops and is repeatedly utilizing its entire output token budget - this is a sign the model runtime instance from either LM Studio or OpenRouter has corrupted. If this is the case, you will either need to switch OpenRouter hosts for that model, switch models, or (if using LM Studio) unload and reload the model. However, if this happens once, it is likely to happen again, so you should either try to switch hosts (if using OpenRouter), switch runtime engines (if using LM Studio), or switch models entirely, as some models may be more vulnerable to this than others. This issue does not appear to be related to the MOTO harness, and the MOTO developers have no control over this deterministic model-loop corruption state. The repetitive nature of the harness appears to stress certain engines; for example, when using AMD-compatible engines, ROCm *may* have more instabilities than Vulkan as of 1/11/2026. This is an odd bug, and it is unclear whether it is related to the 3rd-party runtime engine's KV caching mechanism or some other feature of the code. If you find any information on this bug, please submit it to GitHub.

**JSON truncation errors**
- Ensure you are not experiencing the output error looping mentioned above that some LLM runtime engines seem to experience. If your JSON truncation is not a result of looping, then you should try increasing your model's max output tokens. It is highly likely that your model was truncated because you did not set enough output tokens. Allotting 20% or more of your token budget for token output is standard practice. Longer-thinking models like DeepSeek V3.2 Speciale may require much larger splits, such as 164K total tokens with 64K reserved for output tokens; however, most models function great closer to the 20% output budget mark.

---

## 📚 Documentation

- **.claude/rules/**: Complete system design specifications
  - `part-1-aggregator-tool-design-specifications.md`
  - `part-2-compiler-tool-design-specification.md`
  - `part-3-autonomous-research-mode.md`
  - `rag-design-for-overall-program.md`
  - `program-directory-and-file-definitions.md`

#### Manual Installation (All Platforms)

If you want the consumer launcher experience on Ubuntu 24.04, prefer `bash linux-ubuntu-launcher.sh` instead of the manual steps below. The manual flow remains the fallback path when you intentionally want full terminal-level control. For normal desktop use, the launchers are preferred because they create the matching backend/frontend desktop API tokens automatically.

```bash
# Clone the repository
git clone https://github.com/Intrafere/MOTO-Autonomous-ASI
cd MOTO-Autonomous-ASI

# Install Python dependencies
pip install -r requirements.txt

# Install Playwright Chromium browser (required for PDF generation - one-time ~150MB download)
python -m playwright install chromium

# Install frontend dependencies
cd frontend
npm install
cd ..

# Create necessary directories
mkdir -p backend/data/user_uploads
mkdir -p backend/logs

# Start the backend (in one terminal)
export MOTO_DESKTOP_API_TOKEN="local-dev-token"
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000

# Start the frontend (in another terminal)
cd frontend
export VITE_MOTO_DESKTOP_API_TOKEN="local-dev-token"
npm run dev
```

On Windows PowerShell, use `$env:MOTO_DESKTOP_API_TOKEN="local-dev-token"` and `$env:VITE_MOTO_DESKTOP_API_TOKEN="local-dev-token"` instead of `export ...`.

Then open `http://localhost:5173` in your browser.

---

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md) before contributing.

**Quick steps:**

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

### Development Setup

For development with AI assistance:
- Install [Cursor](https://cursor.com/) - AI-powered IDE
- The `.claude/rules/` folder contains complete design specifications
- Cursor can help you understand and modify the system

### Security

Found a security vulnerability? Please review our [Security Policy](SECURITY.md) for responsible disclosure procedures.

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **[Intrafere™ LLC](https://intrafere.com)** - Creator and maintainer
- **LM Studio** for local model hosting
- **OpenRouter** for cloud model access
- **OpenAI Codex / ChatGPT OAuth** and **xAI Grok / SuperGrok OAuth** for optional desktop subscription-backed model access
- **Nomic AI** for embedding models
- **ChromaDB** for vector storage
- **FastAPI** and **React** frameworks

---

## ⚠️ Limitations and Responsible Use

MOTO produces autonomous, AI-generated research outputs that may contain incorrect, incomplete, misleading, or fabricated claims. Outputs are not peer reviewed and should not be treated as authoritative or relied upon without independent verification by a qualified reviewer. Users are responsible for evaluating outputs and for complying with the terms and policies of any third-party models, services, or data sources they use with MOTO.

The software itself is provided under the MIT License. See [LICENSE](LICENSE) for its warranty and liability terms.

---

## 🔗 Links

- **Website**: https://intrafere.com
- **Top-P Exploration (ASI Discovery)**: https://intrafere.com/structured-brainstorming-validated-feedback/
- **Learning Curve Data**: https://intrafere.com/motos-brainstorming-potential-data/
- **Program Info**: https://intrafere.com/moto-autonomous-home-ai/
- **News & Updates**: https://intrafere.com/moto-news/
- **Donate**: https://intrafere.com/donate/
- **Agentic Programmers**: See `.claude/rules/` folder and have your agent use the rules as scaffolding to edit the program. Don't forget to keep your rules updated as you go! We recommend you keep your rules on read-only access to prevent your agent from accidentally deviating from your programming plans.
- **Issues**: https://github.com/Intrafere/MOTO-Autonomous-ASI/issues
- **LM Studio**: https://lmstudio.ai/
- **OpenRouter**: https://openrouter.ai/
- **OpenAI Codex**: https://github.com/openai/codex
- **xAI Grok**: https://x.ai/
- **Cursor IDE**: https://cursor.com/

---

## 📊 System Requirements

### Option 1 - Local Large-Model / Large-MoE Setup

Best if you want to run local models in LM Studio, especially models above 20B parameters or larger MoE-style models.

- **OS**: Windows 10+, macOS 12+, Linux; Ubuntu 24.04 is the tested Linux launcher target
- **RAM**: 32GB+ recommended
- **Storage**: 50GB+ free space for models and project data; add several GB more if Lean 4 / Mathlib proof verification is enabled
- **GPU**: 16GB+ VRAM recommended for practical local inference on 20B+ class models
- **Internet**: Required for installation; optional afterward if staying local-only

### Option 2 - Cloud-Only Setup

Best if you want the lightest local hardware requirements and are comfortable running inference in the cloud through OpenRouter. Desktop OAuth logins can supplement OpenRouter for selected roles after startup.

- **OS**: Windows, macOS, Linux, or Raspberry Pi OS; Ubuntu 24.04 is the tested Linux launcher target
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 5GB+ free space for base MOTO; use 15GB+ if enabling Lean 4 / Mathlib proof verification
- **GPU**: Not required
- **Internet**: Required

Because the heavy model inference happens in the cloud, MOTO can run on very modest local hardware in this mode, including a Raspberry Pi for OpenRouter-only usage, as long as it can run Python, Node.js, and maintain a stable internet connection. Desktop OAuth providers such as OpenAI Codex and xAI Grok/SuperGrok currently use local browser callbacks, so they are default-mode add-on login paths rather than hosted/generic-mode paths, and they still require OpenRouter or LM Studio for RAG embeddings. Lean 4 proof verification adds a local toolchain and Mathlib workspace requirement even in cloud-only mode.

---

**Built for autonomous rigorous S.T.E.M. research and solution generation, with mathematics and Lean-verified proofs as first-class capabilities. Powered by multi-agent AI.**

---

Intrafere™ and Intrafere Research Group™ are trademarks of Intrafere LLC. All rights reserved.

Third-party names and trademarks belong to their respective owners. Compatibility does not imply endorsement, sponsorship, or partnership.
