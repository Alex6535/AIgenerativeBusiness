"""
evaluator.py
============
Évaluateur LLM-as-a-judge pour les réponses RAG / stock / research.
"""

import logging
from textwrap import dedent
from typing import List

from langchain_core.messages import HumanMessage

from config import get_llm

logger = logging.getLogger(__name__)


def evaluate_rag(query: str, answer: str, context: List[str]) -> str:
    """
    Évalue une réponse (RAG, stock ou research) sur 5 critères (1-5 chacun).

    Retourne un rapport structuré avec scores et recommandations.
    """
    prompt = dedent(f"""\
        Évalue cette réponse sur chaque critère de 1 à 5.

        QUERY: {query}
        CONTEXT: {' '.join(context)}
        RESPONSE: {answer}

        Critères :
        1. Fidélité (accuracy par rapport aux sources)
        2. Pertinence du contexte récupéré
        3. Complétude de la réponse
        4. Attribution des sources
        5. Cohérence et clarté

        # Rapport d'évaluation
        ### Fidélité: X/5
        ### Pertinence du contexte: X/5
        ### Complétude: X/5
        ### Attribution: X/5
        ### Cohérence: X/5
        ## Score total: X/25
        ## Recommandations
    """)
    response = get_llm().invoke([HumanMessage(content=prompt)])
    return response.content
