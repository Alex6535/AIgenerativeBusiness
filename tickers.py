"""
tickers.py
==========
Résolution de tickers boursiers depuis :
  - Alias de groupes (GAFAM, Magnificent Seven…)
  - Dict nom → ticker (entreprises courantes)
  - Symboles majuscules détectés par regex
  - Fallback CSV (tickers.csv, 12 000+ entrées)
"""

import os
import re
import difflib
import logging

import pandas as pd
import yfinance as yf

from config import TODAY

logger = logging.getLogger(__name__)

# ── Alias de groupes ──────────────────────────────────────────────────────────

TICKER_ALIASES: dict[str, list[str]] = {
    "gafam":             ["GOOGL", "AAPL", "META", "AMZN", "MSFT"],
    "gafa":              ["GOOGL", "AAPL", "META", "AMZN"],
    "sept magnifiques":  ["GOOGL", "AAPL", "META", "AMZN", "MSFT", "NVDA", "TSLA"],
    "magnificent seven": ["GOOGL", "AAPL", "META", "AMZN", "MSFT", "NVDA", "TSLA"],
    "big tech":          ["GOOGL", "AAPL", "META", "AMZN", "MSFT", "NVDA"],
}

# ── Noms communs → ticker Yahoo Finance ───────────────────────────────────────

COMPANY_TO_TICKER: dict[str, str] = {
    # France (Euronext Paris)
    # EDF : radiée de la cote en juin 2023 (nationalisation)
    "lvmh":              "MC.PA",
    "total":             "TTE.PA",
    "totalenergies":     "TTE.PA",
    "bnp":               "BNP.PA",
    "bnp paribas":       "BNP.PA",
    "sanofi":            "SAN.PA",
    "airbus":            "AIR.PA",
    "renault":           "RNO.PA",
    "orange":            "ORA.PA",
    "axa":               "CS.PA",
    "danone":            "BN.PA",
    "hermes":            "RMS.PA",
    "hermès":            "RMS.PA",
    "kering":            "KER.PA",
    "loreal":            "OR.PA",
    "l'oreal":           "OR.PA",
    "michelin":          "ML.PA",
    "pernod":            "RI.PA",
    "pernod ricard":     "RI.PA",
    "safran":            "SAF.PA",
    "stellantis":        "STLAM.MI",
    "societe generale":  "GLE.PA",
    "credit agricole":   "ACA.PA",
    "air liquide":       "AI.PA",
    "saint gobain":      "SGO.PA",
    "saint-gobain":      "SGO.PA",
    "schneider":         "SU.PA",
    "schneider electric": "SU.PA",
    "vinci":             "DG.PA",
    "capgemini":         "CAP.PA",
    "dassault":          "DSY.PA",
    "dassault systemes": "DSY.PA",
    "publicis":          "PUB.PA",
    "legrand":           "LR.PA",
    "essilorluxottica":  "EL.PA",
    "essilor":           "EL.PA",
    "thales":            "HO.PA",
    "compagnie financiere richemont": "CFR.SW",
    "richemont":         "CFR.SW",
    # Allemagne (XETRA)
    "volkswagen":        "VOW3.DE",
    "bmw":               "BMW.DE",
    "mercedes":          "MBG.DE",
    "siemens":           "SIE.DE",
    "allianz":           "ALV.DE",
    "basf":              "BAS.DE",
    "bayer":             "BAYN.DE",
    "adidas":            "ADS.DE",
    "sap":               "SAP.DE",
    "deutsche bank":     "DBK.DE",
    "deutsche telekom":  "DTE.DE",
    # UK
    "shell":             "SHEL.L",
    "bp":                "BP.L",
    "hsbc":              "HSBA.L",
    "astrazeneca":       "AZN.L",
    "unilever":          "ULVR.L",
    "gsk":               "GSK.L",
    "glaxosmithkline":   "GSK.L",
    "diageo":            "DGE.L",
    "rio tinto":         "RIO.L",
    "barclays":          "BARC.L",
    # US
    "google":            "GOOGL",
    "alphabet":          "GOOGL",
    "apple":             "AAPL",
    "microsoft":         "MSFT",
    "amazon":            "AMZN",
    "meta":              "META",
    "facebook":          "META",
    "nvidia":            "NVDA",
    "tesla":             "TSLA",
    "netflix":           "NFLX",
    "spotify":           "SPOT",
    "uber":              "UBER",
}


# ── TickerDatabase (CSV) ──────────────────────────────────────────────────────

class TickerDatabase:
    """
    Lookup de tickers depuis tickers.csv (12 000+ entrées NASDAQ/NYSE/AMEX).
    Utilisé en fallback quand les dicts statiques ne trouvent rien.

    Résolution en 3 étapes :
      1. Substring exact du nom dans la requête
      2. Mot-clé commun (≥4 chars) entre requête et nom CSV
      3. Fuzzy matching difflib (cutoff 0.82, mots ≥5 chars)
    """

    CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tickers.csv")

    _STOP_WORDS = frozenset({
        "le", "la", "les", "de", "du", "des", "un", "une", "en", "et", "ou",
        "au", "aux", "sur", "par", "pour", "avec", "est", "vs", "the", "of",
        "and", "or", "in", "on", "at", "a", "an", "is", "to", "stock",
        "action", "analyse", "cours", "prix", "quel", "quelle", "quels",
        # suffixes légaux
        "inc", "corp", "corporation", "ltd", "limited", "llc", "plc",
        "co", "company", "group", "holdings", "holding", "sa", "nv",
        "etf", "trust", "fund", "class",
    })

    def __init__(self):
        self._name_to_ticker: dict[str, str] = {}
        self._load()

    def _load(self):
        if not os.path.exists(self.CSV_PATH):
            logger.warning("tickers.csv introuvable — ticker CSV lookup désactivé.")
            return
        try:
            df = pd.read_csv(self.CSV_PATH, dtype=str).fillna("")
            for _, row in df.iterrows():
                name   = row.get("name", "").lower().strip()
                ticker = row.get("ticker", "").strip()
                if name and ticker:
                    self._name_to_ticker[name] = ticker
            logger.info(f"TickerDB : {len(self._name_to_ticker)} entrées chargées depuis tickers.csv")
        except Exception as e:
            logger.warning(f"Impossible de charger tickers.csv : {e}")

    def search(self, query: str, cutoff: float = 0.82) -> list[str]:
        if not self._name_to_ticker:
            return []

        q = query.lower().strip()
        results: list[str] = []

        # 1. Substring exact
        for name, ticker in self._name_to_ticker.items():
            if name in q and ticker not in results:
                results.append(ticker)
        if results:
            return results[:5]

        # 2. Mot-clé commun ≥4 chars
        q_words = {w for w in q.split() if w not in self._STOP_WORDS and len(w) >= 4}
        for name, ticker in self._name_to_ticker.items():
            if q_words & set(name.split()) and ticker not in results:
                results.append(ticker)
        if results:
            return results[:5]

        # 3. Fuzzy sur mots significatifs ≥5 chars
        all_names = list(self._name_to_ticker.keys())
        sig_words = [w for w in q.split() if w not in self._STOP_WORDS and len(w) >= 5]
        for n in range(min(3, len(sig_words)), 0, -1):
            for i in range(len(sig_words) - n + 1):
                phrase  = " ".join(sig_words[i:i + n])
                matches = difflib.get_close_matches(phrase, all_names, n=3, cutoff=cutoff)
                for m in matches:
                    t = self._name_to_ticker[m]
                    if t not in results:
                        results.append(t)
            if results:
                break

        return results[:5]


# Singleton chargé au démarrage
ticker_db = TickerDatabase()


# ── Résolution de tickers depuis texte libre ──────────────────────────────────

def resolve_tickers(query: str) -> list[str]:
    """
    Extrait les tickers réels depuis un texte (alias, noms, symboles, CSV).

    Ordre de priorité :
      1. Alias de groupes (GAFAM…)
      2. COMPANY_TO_TICKER (noms courants)
      3. Regex symboles majuscules (AAPL, EDF.PA…)
      4. Fallback TickerDatabase CSV
    """
    q = query.lower()
    tickers: list[str] = []

    for alias, symbols in TICKER_ALIASES.items():
        if alias in q:
            tickers.extend(symbols)

    for name, symbol in COMPANY_TO_TICKER.items():
        if name in q and symbol not in tickers:
            tickers.append(symbol)

    raw = re.findall(r'\b([A-Z]{1,5}(?:\.[A-Z]{1,2})?)\b', query)
    for t in raw:
        if t not in tickers and len(t) >= 2:
            tickers.append(t)

    # CSV en dernier recours uniquement si rien n'a été trouvé
    if not tickers:
        csv_tickers = ticker_db.search(query)
        tickers.extend(t for t in csv_tickers if t not in tickers)

    # Retire les tickers malformés avec double suffixe (ex: AI.PA.PA)
    tickers = [t for t in tickers if t.count(".") <= 1]

    return list(dict.fromkeys(tickers))


# ── Données boursières live ───────────────────────────────────────────────────

def fetch_stock_data(ticker: str) -> str | None:
    """
    Récupère les données boursières live via yfinance.
    Essaie les suffixes .PA / .L / .DE / .MI en fallback.
    Retourne None si aucune donnée trouvée.
    """
    ticker = ticker.strip().upper()
    candidates = [ticker]
    if "." not in ticker:
        candidates += [ticker + ".PA", ticker + ".L", ticker + ".DE", ticker + ".MI"]

    for t in candidates:
        try:
            stock = yf.Ticker(t)
            hist  = stock.history(period="5d")
            if hist.empty:
                continue
            info     = stock.info
            price    = hist["Close"].iloc[-1]
            change   = hist["Close"].pct_change().iloc[-1] * 100 if len(hist) >= 2 else 0
            currency = info.get("currency", "")
            return (
                f"**{t}** — {TODAY}\n"
                f"Prix : {price:.2f} {currency} ({change:+.2f}%)\n"
                f"Market Cap  : {info.get('marketCap', 'N/A')}\n"
                f"P/E Ratio   : {info.get('trailingPE', 'N/A')}\n"
                f"52w High    : {info.get('fiftyTwoWeekHigh', 'N/A')}\n"
                f"52w Low     : {info.get('fiftyTwoWeekLow', 'N/A')}\n"
                f"EPS         : {info.get('trailingEps', 'N/A')}\n"
                f"Secteur     : {info.get('sector', 'N/A')}\n"
                f"Source      : https://finance.yahoo.com/quote/{t}"
            )
        except Exception:
            continue
    return None
