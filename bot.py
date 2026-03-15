"""
bot.py
======
Bot Telegram — FinancialTelegramBot.

Commandes disponibles :
  /ask <question>   — Question directe à l'IA (avec mémoire de conversation)
  /clear            — Effacer l'historique de conversation
  /research <sujet> — Rapport financier (recherche web temps réel)
  /stock <symboles> — Analyse boursière avec données live
  /evaluate         — Évaluer la dernière réponse
  /help             — Afficher les commandes
"""

import os
import logging
import asyncio
from textwrap import dedent
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import MAX_MSG_LEN, TODAY, get_llm
import yfinance as yf
from agents import (
    RESEARCH_SYSTEM,
    STOCK_SYSTEM,
    agent_invoke,
    build_research_agent,
    clean_response,
    fetch_news_with_sources,
)
from tickers import fetch_stock_data, resolve_tickers
from evaluator import evaluate_rag

logger = logging.getLogger(__name__)


# ── Utilitaires Telegram ──────────────────────────────────────────────────────

def split_message(text: str, limit: int = MAX_MSG_LEN) -> List[str]:
    """Découpe un texte long en morceaux ≤ limit caractères en respectant les sauts de ligne."""
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        idx = text.rfind("\n", 0, limit)
        if idx == -1:
            idx = limit
        chunks.append(text[:idx])
        text = text[idx:].lstrip("\n")
    return chunks


async def send_long(update: Update, text: str):
    """Envoie un texte potentiellement long en plusieurs messages Telegram."""
    for chunk in split_message(text):
        await update.message.reply_text(chunk)


# ── Bot principal ─────────────────────────────────────────────────────────────

class FinancialTelegramBot:
    def __init__(self, token: str):
        self.token = token
        self.allowed_users: list[str] = [
            u.strip() for u in os.getenv("ALLOWED_USERS", "").split(",") if u.strip()
        ]

        logger.info("Initialisation des agents...")
        self.research_agent = build_research_agent()

        # Historique de conversation par user_id (max 20 messages = 10 échanges)
        self.conversations: dict[int, list] = {}

        # Dernière réponse évaluable (stock ou research)
        self.last_query:  str = ""
        self.last_answer: str = ""
        self.last_type:   str = ""  # "stock" | "research"

        logger.info("Agents prêts.")

    # ── Accès ─────────────────────────────────────────────────────────────────

    def _is_allowed(self, update: Update) -> bool:
        if not self.allowed_users or not update.effective_user:
            return False
        return str(update.effective_user.id) in self.allowed_users

    async def _deny(self, update: Update):
        await update.message.reply_text("Accès refusé.")

    # ── Commandes ─────────────────────────────────────────────────────────────

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not self._is_allowed(update):
            return await self._deny(update)
        await update.message.reply_text(dedent("""\
            Commandes disponibles :

            /ask <question>   — Question directe à l'IA (avec mémoire)
            /clear            — Effacer l'historique de conversation
            /research <sujet> — Rapport financier (recherche web temps réel)
            /stock <symboles> — Analyse boursière avec données live
            /evaluate         — Évaluer la dernière réponse

            /help — Ce message
        """))

    async def cmd_ask(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Question directe à Ollama avec mémoire de conversation par utilisateur."""
        if not self._is_allowed(update):
            return await self._deny(update)
        question = " ".join(context.args) if context.args else ""
        if not question:
            return await update.message.reply_text("Usage : /ask <question>")

        user_id = update.effective_user.id
        history = self.conversations.setdefault(user_id, [])
        history.append(HumanMessage(content=question))
        if len(history) > 20:
            history[:] = history[-20:]

        messages = [
            SystemMessage(content=f"Tu es un assistant financier expert. Date du jour : {TODAY}.")
        ] + history

        await update.message.reply_text("Réflexion en cours...")
        try:
            response = await asyncio.to_thread(lambda: get_llm().invoke(messages))
            history.append(response)
            await send_long(update, response.content)
        except Exception as e:
            history.pop()
            logger.error(f"Ask error: {e}", exc_info=True)
            await update.message.reply_text(f"Erreur : {e}")

    async def cmd_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Réinitialise l'historique de conversation de l'utilisateur."""
        if not self._is_allowed(update):
            return await self._deny(update)
        self.conversations.pop(update.effective_user.id, None)
        await update.message.reply_text("Historique effacé. Nouvelle conversation commencée.")

    async def cmd_research(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Rapport de recherche financière via agent web temps réel."""
        if not self._is_allowed(update):
            return await self._deny(update)
        query = " ".join(context.args) if context.args else ""
        if not query:
            return await update.message.reply_text("Usage : /research <sujet>")
        await update.message.reply_text(f"Recherche en cours : {query}...")
        try:
            response = await asyncio.to_thread(
                agent_invoke, self.research_agent, RESEARCH_SYSTEM, query
            )
            if not response or not response.strip():
                response = "L'agent n'a pas pu générer de rapport. Essayez de reformuler la question."
            self.last_query  = query
            self.last_answer = response
            self.last_type   = "research"
            await send_long(update, response)
        except Exception as e:
            logger.error(f"Research error: {e}", exc_info=True)
            await update.message.reply_text(f"Erreur : {e}")

    async def cmd_stock(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Analyse boursière déterministe : données live + news → LLM direct."""
        if not self._is_allowed(update):
            return await self._deny(update)
        query = " ".join(context.args) if context.args else ""
        if not query:
            return await update.message.reply_text("Usage : /stock <symboles ou question>")
        await update.message.reply_text(f"Analyse en cours : {query}...")
        try:
            stock_context, not_found = await asyncio.to_thread(
                self._build_stock_context, query
            )
            if not stock_context and not_found:
                return await update.message.reply_text(
                    f"Aucune donnée boursière disponible pour : {', '.join(not_found)}\n"
                    "Raisons possibles : société non cotée, radiée, ou ticker inconnu."
                )
            response = await asyncio.to_thread(
                self._direct_stock_analysis, stock_context, query
            )
            if not_found:
                response += (
                    f"\n\n⚠️ Données indisponibles pour : {', '.join(not_found)} "
                    "(société non cotée ou ticker inconnu)."
                )
            self.last_query  = query
            self.last_answer = response
            self.last_type   = "stock"
            await send_long(update, response)
        except Exception as e:
            logger.error(f"Stock error: {e}", exc_info=True)
            await update.message.reply_text(f"Erreur : {e}")

    def _build_stock_context(self, query: str) -> tuple[str, list[str]]:
        """Collecte données financières + actualités. Retourne (contexte, tickers_introuvables)."""
        tickers   = resolve_tickers(query)
        sections: list[str] = []
        not_found: list[str] = []

        if tickers:
            data_blocks = []
            for t in tickers:
                data = fetch_stock_data(t)
                if data:
                    data_blocks.append(data)
                else:
                    not_found.append(t)
            if data_blocks:
                sections.append("## Données financières en temps réel\n" + "\n\n".join(data_blocks))

            found_tickers = [t for t in tickers if t not in not_found]
            news_blocks = []
            for t in found_tickers:
                try:
                    company_name = yf.Ticker(t).info.get("longName", t)
                except Exception:
                    company_name = t
                news = fetch_news_with_sources(t, company_name=company_name)
                if news:
                    news_blocks.append(f"**{t} — {company_name}**\n{news}")
            if news_blocks:
                sections.append("## Actualités récentes\n" + "\n\n".join(news_blocks))

        return "\n\n".join(sections), not_found

    def _direct_stock_analysis(self, stock_context: str, query: str) -> str:
        """Appel LLM direct — aucun agent, aucun outil."""
        content = f"{stock_context}\n\n---\n\n{query}" if stock_context else query
        response = get_llm().invoke([
            SystemMessage(content=STOCK_SYSTEM),
            HumanMessage(content=content),
        ])
        return clean_response(response.content)

    async def cmd_evaluate(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Évalue la dernière réponse (RAG, stock ou research) via LLM-as-a-judge."""
        if not self._is_allowed(update):
            return await self._deny(update)

        if not self.last_answer:
            return await update.message.reply_text(
                "Rien à évaluer. Utilisez /stock ou /research d'abord."
            )
        query  = self.last_query
        answer = self.last_answer
        ctx    = []
        label  = self.last_type.capitalize()

        await update.message.reply_text(f"Évaluation {label} en cours...")
        try:
            result = await asyncio.to_thread(evaluate_rag, query, answer, ctx)
            await send_long(update, result)
        except Exception as e:
            logger.error(f"Evaluate error: {e}", exc_info=True)
            await update.message.reply_text(f"Erreur : {e}")

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Répond à un message libre par l'affichage de l'aide."""
        if not self._is_allowed(update):
            return await self._deny(update)
        await self.cmd_help(update, context)

    # ── Démarrage ─────────────────────────────────────────────────────────────

    def run(self):
        app = Application.builder().token(self.token).build()
        app.add_handler(CommandHandler("help",     self.cmd_help))
        app.add_handler(CommandHandler("ask",      self.cmd_ask))
        app.add_handler(CommandHandler("clear",    self.cmd_clear))
        app.add_handler(CommandHandler("research", self.cmd_research))
        app.add_handler(CommandHandler("stock",    self.cmd_stock))
        app.add_handler(CommandHandler("evaluate", self.cmd_evaluate))
        app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message)
        )
        logger.info("Bot en écoute...")
        app.run_polling(stop_signals=None)
