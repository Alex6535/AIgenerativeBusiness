"""
run.py
======
Point d'entrée du Financial AI Agent.

Structure du projet :
  config.py    — Variables d'environnement, logging, factory LLM
  tickers.py   — Résolution de tickers (aliases, dict, regex, CSV)
  agents.py    — Agents LangGraph, prompts, nettoyage de réponse
  evaluator.py — Evaluateur LLM-as-a-judge
  bot.py       — Bot Telegram (commandes, handlers)
  run.py       — Demarrage (ce fichier)

Variables d'environnement (.env) :
  TELEGRAM_BOT_TOKEN -- Token du bot Telegram
  ALLOWED_USERS      -- IDs Telegram autorises (separes par virgule)
  OLLAMA_HOST        -- URL Ollama (defaut : http://localhost:11434)
  DATABASE_URL       -- URL PostgreSQL (defaut : localhost:5532)
"""

import os
from config import logger
from bot import FinancialTelegramBot



def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        logger.error("TELEGRAM_BOT_TOKEN non defini. Creez un fichier .env.")
        return
    FinancialTelegramBot(token).run()


if __name__ == "__main__":
    main()
