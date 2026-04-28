# MemoryChat — Multi-Turn Conversational Agent

A stateful chatbot that retains context across an entire conversation, not just the last message. Built with LangChain memory, a Streamlit interface, and a RAGAS-style context retention evaluation suite.

---

## Features

- **Full conversation memory** — `ConversationSummaryBufferMemory` keeps recent turns verbatim and summarises older ones, sustaining coherent context beyond 15+ turns
- **Four switchable memory strategies** — Buffer, Buffer Window, Summary, and Summary Buffer; compare them live in the UI
- **Multiple LLM providers** — Groq (free, recommended), OpenAI, Hugging Face
- **RAGAS-style evaluation** — scripted 20-turn test with LLM-as-judge scoring; targets ≥ 91 % context retention
- **Memory Inspector tab** — view the live summary buffer and raw stored messages at any point in the conversation

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/Mulit-turnChatbot.git
cd Mulit-turnChatbot
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Open .env and add your key:
# GROQ_API_KEY=gsk_...
```

Get a free Groq key at [console.groq.com](https://console.groq.com) — no credit card required.

### 3. Run

```bash
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Project structure

```
├── app.py              # Streamlit UI (Chat / Evaluation / Memory Inspector)
├── chatbot.py          # MultiTurnChatbot — LangChain chain + memory
├── evaluator.py        # ContextRetentionEvaluator — RAGAS-style scoring
├── config.py           # Provider configs, memory strategies, test data
├── requirements.txt
├── .env.example        # API key template
└── .gitignore
```

---

## Memory strategies

| Strategy | How it works | Best for |
|---|---|---|
| `ConversationSummaryBufferMemory` ★ | Keeps recent messages verbatim; summarises older ones | 15+ turns |
| `ConversationBufferMemory` | Stores the full raw history | Short sessions |
| `ConversationBufferWindowMemory` | Sliding window — last K turns only | Medium sessions |
| `ConversationSummaryMemory` | Progressively summarises everything | Very long sessions |

---

## Evaluation methodology

The **Context Retention Score** is computed by running a scripted 20-turn conversation against a fresh chatbot instance:

| Phase | Turns | Description |
|---|---|---|
| Fact injection | 1, 3, 5, 7 | Plants distinct facts: name, city, allergy, education |
| Distractor | 2, 4, 6, 8–11 | Unrelated messages simulating real drift |
| Recall | 12–20 | Six weighted questions probe the injected facts |

Each recall response is scored **0–1** by an LLM-as-judge (70 %) combined with keyword matching (30 %). The weighted average is the final score. Target: **≥ 91 %**.

---

## Supported LLM providers

| Provider | Free tier | Models |
|---|---|---|
| [Groq](https://console.groq.com) | Yes | Llama 3.1 8B, Llama 3.3 70B, Mixtral 8x7B, Gemma2 9B |
| [OpenAI](https://platform.openai.com) | No | GPT-3.5-turbo, GPT-4o-mini, GPT-4o |
| [Hugging Face](https://huggingface.co) | Yes (rate-limited) | Zephyr 7B, Mistral 7B Instruct |

---

## Requirements

- Python 3.10+
- See `requirements.txt` for full dependency list (key packages: `langchain-classic`, `langchain-groq`, `streamlit`, `plotly`, `transformers`)

---

## License

MIT
