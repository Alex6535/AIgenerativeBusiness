"""
agents.py
=========
Agents LangGraph et prompts système.
  - build_research_agent() : agent web (DuckDuckGo + Yahoo Finance News)
  - agent_invoke()          : invocation générique avec nettoyage de sortie
  - fetch_news_with_sources() : actualités yfinance avec URLs
"""

import re
import logging
from textwrap import dedent

import yfinance as yf
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.yahoo_finance_news import YahooFinanceNewsTool
from langgraph.prebuilt import create_react_agent

from config import TODAY, get_llm

logger = logging.getLogger(__name__)

# ── Prompts système ───────────────────────────────────────────────────────────

RESEARCH_SYSTEM = dedent(f"""\
    Tu es un analyste financier d'élite. Date du jour : {TODAY}.

    RÈGLE ABSOLUE : utilise TOUJOURS les outils de recherche web pour obtenir
    des informations ACTUELLES. Ne te fie jamais uniquement à tes données
    d'entraînement — les marchés évoluent en permanence.

    RÈGLE DE SORTIE : commence DIRECTEMENT par le rapport. N'explique jamais
    les outils que tu utilises, ne montre pas ta démarche, ne préface pas ta
    réponse. Le premier mot de ta réponse doit appartenir au rapport.

    Pour chaque demande :
    1. Cherche 5+ sources récentes et fiables (priorité aux publications 2024-2026)
    2. Croise les informations entre plusieurs sources
    3. Structure ta réponse comme un rapport financier professionnel :
       - Résumé exécutif
       - Contexte & historique
       - Résultats clés (avec données actuelles)
       - Analyse d'impact
       - Perspectives
       - Sources (OBLIGATOIRE : liste chaque source avec son URL complète)

    RÈGLE SOURCES : la section "Sources" est OBLIGATOIRE. Pour chaque information
    citée, inclus l'URL exacte du résultat de recherche. Format :
    - [Titre de l'article](URL) — Editeur, date

    Si tu ne sais pas, dis-le clairement.
""")

STOCK_SYSTEM = dedent(f"""\
    Tu es un analyste boursier senior (style credit rating). Date du jour : {TODAY}.

    Tu reçois des données financières en temps réel et maximum 3 actualités par action.
    Utilise UNIQUEMENT ces données pour rédiger ton rapport. Ne devine rien.

    Structure ton rapport :
    - Résumé exécutif (cours actuel, performance récente)
    - Métriques financières clés (tableau)
    - Actualités récentes & catalyseurs (MAX 3 articles par action, titre + URL exacte)
    - Analyse critique de l'article le plus significatif :
        * Résumé de l'article
        * Impact positif ou négatif sur l'action
        * Conclusion : ACHAT / VENTE / CONSERVER avec justification courte
    - Positionnement concurrentiel
    - Facteurs de risque
    - Analyse prospective
    - Sources (uniquement les URLs fournies dans le contexte)

    INTERDIT ABSOLU : Ne jamais inventer, deviner ou modifier des URLs.
    Si aucune actualité n'est fournie, écris simplement "Aucune actualité récente disponible."
    UNIQUEMENT les URLs fournies dans le contexte peuvent apparaître dans ta réponse.
    Format sources : [Titre](URL)

    Commence directement par le rapport, sans préambule.
""")

# ── Outils ────────────────────────────────────────────────────────────────────

web_search = DuckDuckGoSearchRun(
    description=(
        "Recherche sur le web pour obtenir des informations ACTUELLES sur les marchés "
        "financiers, les actualités économiques et les événements récents. "
        "Utilise cet outil pour toute question sur l'actualité 2024-2026."
    )
)

finance_news = YahooFinanceNewsTool()


# ── Factory agent ─────────────────────────────────────────────────────────────

def build_research_agent():
    """Crée un agent ReAct avec outils web + Yahoo Finance News."""
    return create_react_agent(get_llm(), tools=[web_search, finance_news])


# ── Nettoyage de sortie LLM ───────────────────────────────────────────────────

def clean_response(text: str) -> str:
    """Supprime les artefacts de raisonnement que LLaMA 3.1 laisse fuir dans sa réponse."""
    text = re.sub(
        r'\{"name"\s*:\s*"[^"]*"\s*,\s*"parameters"\s*:\s*\{[^}]*\}\}\s*',
        "",
        text,
    )
    preamble_patterns = [
        r"(?i)^.*j['']utiliserai.*outils.*$",
        r"(?i)^.*voici la fonction.*$",
        r"(?i)^.*je récupérerai.*$",
        r"(?i)^.*ensuite[,\s]+je\b.*$",
        r"(?i)^.*pour répondre à la question.*$",
        r"(?i)^.*à l'aide des outils.*$",
        r"(?i)^.*je créerai un rapport.*$",
        r"(?i)^.*je vais (utiliser|récupérer|chercher).*$",
    ]
    lines   = text.split("\n")
    cleaned = [
        line for line in lines
        if not any(re.match(pat, line.strip()) for pat in preamble_patterns)
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip()


# ── Invocation générique d'agent ──────────────────────────────────────────────

def agent_invoke(agent, system: str, query: str) -> str:
    """Invoque un agent LangGraph et retourne le dernier message texte, nettoyé."""
    result = agent.invoke({
        "messages": [
            SystemMessage(content=system),
            HumanMessage(content=query),
        ]
    })
    # Cherche le dernier message avec du contenu texte non vide
    for msg in reversed(result["messages"]):
        text = getattr(msg, "content", "")
        if isinstance(text, str) and text.strip():
            cleaned = clean_response(text)
            if cleaned:
                return cleaned
    return "Aucune réponse générée par l'agent."


# ── Actualités avec URLs ──────────────────────────────────────────────────────

def fetch_news_with_sources(ticker: str, company_name: str = "", max_articles: int = 3) -> str:
    """
    Récupère les actualités récentes avec titres et URLs réelles.
    Stratégie :
      1. yfinance (nouvelle API : item["content"])
      2. DuckDuckGo (fallback pour tickers EU/AS sans news yfinance)
    Retourne uniquement des URLs vérifiées issues des résultats de recherche.
    """
    # 1. yfinance — nouvelle structure : item["content"]["canonicalUrl"]["url"]
    try:
        news_items = yf.Ticker(ticker).news or []
        lines = []
        for item in news_items[:max_articles]:
            content   = item.get("content", {})
            title     = content.get("title", "").strip()
            url_obj   = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
            link      = url_obj.get("url", "").strip()
            provider  = (content.get("provider") or {}).get("displayName", "")
            pub_date  = content.get("pubDate", "")[:10]   # YYYY-MM-DD
            if title and link and link.startswith("http"):
                label = f"{provider} — {pub_date}" if provider else pub_date
                lines.append(f"- [{title}]({link}) — {label}")
        if lines:
            return "\n".join(lines)
    except Exception:
        pass

    # 2. DuckDuckGo fallback
    try:
        query   = f"{company_name or ticker} actualités financières récentes {TODAY[:4]}"
        results = web_search.run(query)
        if results and len(results) > 50:
            return f"[Recherche web récente]\n{results[:1500]}"
    except Exception:
        pass

    return ""
