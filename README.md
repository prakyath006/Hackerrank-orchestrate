# HackerRank Orchestrate: Support Triage Agent 🤖

[![HackerRank](https://img.shields.io/badge/Challenge-HackerRank%20Orchestrate-blue)](https://www.hackerrank.com/)
[![Status](https://img.shields.io/badge/Status-Completed-success)](https://github.com/prakyath006/Hackerrank-orchestrate)

A high-performance, deterministic AI agent designed to triage support tickets across the **HackerRank**, **Claude**, and **Visa** ecosystems. This agent leverages a multi-layer pipeline combining semantic RAG retrieval, rule-based safety triggers, and LLM-driven classification to provide accurate, grounded, and safe support responses.

## 🚀 Overview

The **Support Triage Agent** resolves complex support tickets by retrieving relevant context from a local support corpus and applying a strict 6-step processing pipeline. It is designed for **safety-first** operation, ensuring that high-risk requests (identity theft, refunds, security) are escalated to human agents immediately.

### Key Capabilities
- **Grounded Responses**: Every answer is backed by the 700+ document support corpus.
- **Deterministic Output**: Uses strict JSON schema validation and seeded LLM parameters for reproducibility.
- **Safety-First Design**: A dual-layer escalation strategy (Rule-based + LLM) catches edge cases.
- **Provider Agnostic**: Supports Groq (default), OpenAI, Anthropic, and Google Gemini out of the box.

---

## 📂 Repository Structure

- [**`code/`**](./code/) - The heart of the agent. Contains the modular architecture:
  - `agent.py`: The orchestrator and 6-step triage pipeline.
  - `retriever.py`: Local RAG implementation using ChromaDB and `sentence-transformers`.
  - `llm.py`: Multi-provider abstraction layer for seamless model switching.
  - `prompts.py`: Grounded system instructions and safety guardrails.
- [**`data/`**](./data/) - The local support corpus across three product domains.
- [**`support_tickets/`**](./support_tickets/) - Input dataset and the generated `output.csv`.
- [**`AGENTS.md`**](./AGENTS.md) - Project log and AI interaction transcript.

---

## 🛠️ Getting Started

To run the agent locally, follow these steps:

1. **Install Dependencies**:
   ```bash
   cd code
   pip install -r requirements.txt
   ```

2. **Set Up Environment**:
   Copy `.env.example` to `.env` and add your preferred API key (e.g., `GROQ_API_KEY`).

3. **Execute Triage**:
   ```bash
   python main.py
   ```
   *Use `--sample` to run against the sample dataset or `--reindex` to refresh the vector database.*

---

## 🛡️ Design & Safety

The agent follows a specialized **6-step pipeline** for every ticket:
1. **Route**: Identifies the relevant product ecosystem.
2. **Retrieve**: Semantic search for the top 5 most relevant support documents.
3. **Scan**: Rule-based detection of high-risk keywords.
4. **Classify**: LLM analyzes intent and generates a grounded response.
5. **Validate**: Schema validation against allowed enum values.
6. **Override**: Final safety gate that forces escalation based on risk assessment.

---

## 📝 Submission Deliverables

- **Code ZIP**: Located at `submission_code.zip`.
- **Predictions**: Found in `support_tickets/output.csv`.
- **Transcript**: Log file located at `%USERPROFILE%\hackerrank_orchestrate\log.txt`.

---

*This project was developed for the HackerRank Orchestrate Hackathon (May 2026).*