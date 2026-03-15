# AIgenerativeBusiness

A Telegram bot for real-time financial analysis powered by a local LLM (LLaMA 3.1 via Ollama), LangChain/LangGraph agents, DuckDuckGo web search, and Yahoo Finance data.

## Features

| Command | Description |
|---|---|
| `/ask <question>` | Direct question to the AI with conversation memory |
| `/research <topic>` | Full financial research report with live web sources |
| `/stock <symbols>` | Stock analysis with live price data + recent news |
| `/evaluate` | LLM-as-a-judge evaluation of the last response |
| `/clear` | Reset conversation history |

- **Local LLM** — runs LLaMA 3.1 via [Ollama](https://ollama.com), no OpenAI key needed
- **ReAct agent** — LangGraph agent with DuckDuckGo + Yahoo Finance News tools for `/research`
- **Live stock data** — yfinance for real-time prices, metrics, and news with verified URLs
- **Access control** — whitelist of allowed Telegram user IDs
- **Dockerized** — one `docker compose up` to run the bot + PostgreSQL/pgvector

## Architecture

```
bot.py          — Telegram handlers (commands, message routing)
agents.py       — LangGraph ReAct agent, prompts, news fetcher
tickers.py      — Ticker resolution & yfinance data fetching
evaluator.py    — LLM-as-a-judge RAG evaluation
config.py       — Environment config, LLM factory (Ollama)
run.py          — Entrypoint
```

## Prerequisites

- [Docker & Docker Compose](https://docs.docker.com/get-docker/)
- [Ollama](https://ollama.com) running locally with LLaMA 3.1 pulled:
  ```bash
  ollama pull llama3.1
  ```
- A Telegram bot token from [@BotFather](https://t.me/BotFather)

## Quick Start

**1. Clone the repo**
```bash
git clone https://github.com/Alex6535/AIgenerativeBusiness.git
cd AIgenerativeBusiness
```

**2. Configure environment**
```bash
cp .env.example .env
```
Edit `.env`:
```env
TELEGRAM_BOT_TOKEN=your-telegram-bot-token
ALLOWED_USERS=your_telegram_user_id
```
> Get your Telegram user ID by messaging [@userinfobot](https://t.me/userinfobot)

**3. Start the bot**
```bash
docker compose up -d
```

The bot connects to Ollama on the host machine via `host.docker.internal:11434`.

## Local Development (without Docker)

```bash
pip install -r requirements.txt

# Start PostgreSQL separately or use Docker just for the DB:
docker compose up pgvector -d

# Run the bot
python run.py
```

## Configuration

| Variable | Default | Description |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | **Required.** Token from BotFather |
| `ALLOWED_USERS` | — | **Required.** Comma-separated Telegram user IDs |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |
| `DATABASE_URL` | `postgresql+psycopg://user:password@localhost:5532/ai` | PostgreSQL connection string |

## Stack

- **LLM** — [Ollama](https://ollama.com) / LLaMA 3.1
- **Agent framework** — [LangChain](https://python.langchain.com) + [LangGraph](https://langchain-ai.github.io/langgraph/)
- **Market data** — [yfinance](https://github.com/ranaroussi/yfinance)
- **Web search** — [DuckDuckGo](https://github.com/deedy5/duckduckgo_search)
- **Telegram** — [python-telegram-bot](https://python-telegram-bot.org)
- **Database** — PostgreSQL + [pgvector](https://github.com/pgvector/pgvector)
