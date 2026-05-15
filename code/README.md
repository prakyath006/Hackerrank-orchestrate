# Support Triage Agent

A terminal-based AI agent that triages support tickets across three ecosystems:
**HackerRank**, **Claude**, and **Visa**.

## Architecture

```
main.py          → Entry point: reads CSV, processes tickets, writes output
agent.py         → Orchestrator: 6-step pipeline (route → retrieve → check → classify → validate → override)
retriever.py     → RAG layer: ChromaDB + sentence-transformers for semantic search
llm.py           → LLM abstraction: supports Groq, OpenAI, Anthropic, Google Gemini
prompts.py       → Prompt templates with grounding + safety rules
config.py        → Configuration: paths, model settings, escalation constants
```

### Pipeline per ticket:
1. **Company Routing** — use stated company, or infer from content
2. **Document Retrieval** — semantic search over 774 markdown docs (top-5)
3. **Pre-escalation Check** — rule-based scan for high-risk patterns
4. **LLM Classification** — structured JSON output (status, product_area, request_type, response, justification)
5. **Output Validation** — enforce allowed values
6. **Safety Override** — force escalation for dangerous tickets the LLM might have missed

## Setup

### 1. Install dependencies

```bash
cd code
pip install -r requirements.txt
```

### 2. Configure API keys

Copy the env example and add your API key (only ONE provider is needed):

```bash
cp .env.example .env
```

Edit `.env` and set one of:
- `GROQ_API_KEY` — for LLaMA 3 on Groq (recommended, extremely fast)
- `OPENROUTER_API_KEY` — for OpenRouter free models
- `OPENAI_API_KEY` — for GPT-4o
- `ANTHROPIC_API_KEY` — for Claude Sonnet
- `GOOGLE_API_KEY` — for Gemini 2.5 Flash

### 3. Run the agent

**Test on sample tickets first:**
```bash
python main.py --sample
```

**Run on the actual tickets:**
```bash
python main.py
```

**Force re-index the corpus** (if you modify data/):
```bash
python main.py --reindex
```

## Output

Results are written to `support_tickets/output.csv` with columns:
- `issue`, `subject`, `company` (inputs)
- `response`, `product_area`, `status`, `request_type`, `justification` (outputs)

## Design Decisions

1. **Local embeddings** (sentence-transformers) — no API calls for indexing, fast and free
2. **Persistent vector DB** (ChromaDB) — index once, reuse across runs
3. **Multi-provider LLM** — auto-detects available API key, no lock-in
4. **Deterministic** — temperature=0, seed=42
5. **Explicit escalation rules** — high-risk patterns force escalation regardless of LLM output
6. **Safe fallbacks** — if LLM output is malformed, escalate rather than guess
