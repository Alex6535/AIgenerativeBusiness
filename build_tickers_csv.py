"""
build_tickers_csv.py
====================
Genere un fichier tickers.csv enrichi (ticker, name, sector, industry, exchange)
en combinant plusieurs sources publiques :

  US :
    1. S&P 500                  - Wikipedia
    2. NASDAQ listed            - ftp.nasdaqtrader.com
    3. Other listed (NYSE/AMEX) - ftp.nasdaqtrader.com

  Europe :
    4. CAC 40         (France)      - Wikipedia  -> suffixe .PA
    5. DAX            (Allemagne)   - Wikipedia  -> suffixe .DE
    6. FTSE 100       (UK)          - Wikipedia  -> suffixe .L
    7. Euro Stoxx 50  (Zone euro)   - Wikipedia  -> suffixe selon pays
    8. AEX            (Pays-Bas)    - Wikipedia  -> suffixe .AS
    9. IBEX 35        (Espagne)     - Wikipedia  -> suffixe .MC
   10. SMI            (Suisse)      - Wikipedia  -> suffixe .SW

  Asie / Pacifique :
   11. Nikkei 225     (Japon)       - Wikipedia  -> suffixe .T
   12. Hang Seng      (Hong Kong)   - Wikipedia  -> suffixe .HK
   13. Nifty 50       (Inde)        - Wikipedia  -> suffixe .NS
   14. ASX 200        (Australie)   - Wikipedia  -> suffixe .AX
   15. KOSPI 50       (Coree du Sud)- Wikipedia  -> suffixe .KS

Usage : python build_tickers_csv.py
Output: tickers.csv
"""

import ftplib
import io
import logging

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

OUTPUT_FILE = "tickers.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ticker-builder/1.0)"}


# ---------------------------------------------------------------------------
# 1. S&P 500 via Wikipedia
# ---------------------------------------------------------------------------

def fetch_sp500() -> pd.DataFrame:
    log.info("Fetching S&P 500 from Wikipedia...")
    resp = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        headers=HEADERS, timeout=15
    )
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0][["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()
    df.columns = ["ticker", "name", "sector", "industry"]
    df["exchange"] = "NASDAQ/NYSE"
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    log.info(f"  -> {len(df)} S&P 500 tickers")
    return df


# ---------------------------------------------------------------------------
# 2. NASDAQ & NYSE via NASDAQ FTP
# ---------------------------------------------------------------------------

FTP_HOST  = "ftp.nasdaqtrader.com"
FTP_FILES = {
    "/SymbolDirectory/nasdaqlisted.txt": "NASDAQ",
    "/SymbolDirectory/otherlisted.txt":  "NYSE/AMEX",
}


def _fetch_ftp_file(ftp: ftplib.FTP, path: str) -> str:
    buf = io.BytesIO()
    ftp.retrbinary(f"RETR {path}", buf.write)
    return buf.getvalue().decode("utf-8", errors="replace")


def fetch_nasdaq_ftp() -> pd.DataFrame:
    frames = []
    log.info(f"Connecting to {FTP_HOST} via FTP...")
    try:
        with ftplib.FTP(FTP_HOST, timeout=20) as ftp:
            ftp.login()
            log.info("  Connected.")
            for path, exchange in FTP_FILES.items():
                log.info(f"  Downloading {path} ...")
                try:
                    raw = _fetch_ftp_file(ftp, path)
                    df  = pd.read_csv(io.StringIO(raw), sep="|")
                    df  = df[~df.iloc[:, 0].astype(str).str.startswith("File Creation")]
                    if exchange == "NASDAQ":
                        df = df[["Symbol", "Security Name"]].copy()
                        df.columns = ["ticker", "name"]
                        df["exchange"] = "NASDAQ"
                    else:
                        df = df[["ACT Symbol", "Security Name", "Exchange"]].copy()
                        df.columns = ["ticker", "name", "exc_code"]
                        df["exchange"] = df["exc_code"].map(
                            {"A": "AMEX", "N": "NYSE", "P": "ARCA", "Z": "BATS", "V": "IEXG"}
                        ).fillna("OTHER")
                        df = df.drop(columns=["exc_code"])
                    df["sector"]   = ""
                    df["industry"] = ""
                    frames.append(df)
                    log.info(f"    -> {len(df)} tickers ({exchange})")
                except Exception as e:
                    log.warning(f"    Erreur sur {path}: {e}")
    except Exception as e:
        log.warning(f"  FTP inaccessible: {e}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# 3. Helpers — Wikipedia table extraction
# ---------------------------------------------------------------------------

def _try_wiki_tables(url: str, max_tables: int = 10) -> pd.DataFrame | None:
    """
    Parcourt les tables d'une page Wikipedia et retourne la meilleure :
      1. La premiere ayant colonnes nommees (ticker/symbol/code + name/company)
      2. Sinon la premiere table avec >= 10 lignes (fallback positionnel)
    Gere les pd.MultiIndex de colonnes.
    """
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
    except Exception as e:
        log.warning(f"  Impossible de charger {url} : {e}")
        return None

    best_named      = None
    best_positional = None

    for df in tables[:max_tables]:
        df = df.copy()
        # Aplatir les MultiIndex de colonnes
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                " ".join(str(x) for x in col if str(x) not in ("nan", "")).strip()
                for col in df.columns
            ]
        else:
            df.columns = [str(c) for c in df.columns]

        joined = " ".join(c.lower() for c in df.columns)
        has_ticker = any(k in joined for k in ("ticker", "symbol", "code"))
        has_name   = any(k in joined for k in ("name", "company", "compan"))

        if has_ticker and has_name and best_named is None:
            best_named = df
        if len(df) >= 10 and best_positional is None:
            best_positional = df

    return best_named if best_named is not None else best_positional


def _make_index_df(
    tickers: list,
    names: list,
    suffix: str,
    exchange: str,
    sectors: list | None = None,
) -> pd.DataFrame:
    """Construit un DataFrame normalise pour un indice boursier."""
    def _add_suffix(t: str) -> str:
        s = str(t).strip()
        return s if s.endswith(suffix) else f"{s}{suffix}"

    df = pd.DataFrame({
        "ticker":   [_add_suffix(t) for t in tickers],
        "name":     [str(n).strip() for n in names],
        "sector":   sectors if sectors else [""] * len(tickers),
        "industry": [""] * len(tickers),
        "exchange": exchange,
    })
    df = df[df["name"].str.lower() != "nan"]
    df = df[df["ticker"].str.strip() != suffix]
    return df


def _col(df: pd.DataFrame, *keywords) -> str | None:
    """Premiere colonne dont le nom contient l'un des mots-cles."""
    for c in df.columns:
        if any(k in c.lower() for k in keywords):
            return c
    return None


def _positional_fallback(df: pd.DataFrame, suffix: str, exchange: str) -> pd.DataFrame:
    """Fallback : col[0]=ticker, col[1]=name, col[2]=sector si present."""
    cols = list(df.columns)
    if len(cols) < 2:
        return pd.DataFrame()
    return _make_index_df(
        df[cols[0]].tolist(), df[cols[1]].tolist(), suffix, exchange,
        df[cols[2]].tolist() if len(cols) > 2 else None,
    )


# ---------------------------------------------------------------------------
# 4. Indices europeens
# ---------------------------------------------------------------------------

def fetch_cac40() -> pd.DataFrame:
    log.info("Fetching CAC 40 (France)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/CAC_40")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "compan", "name")
    if not ticker_col or not name_col:
        result = _positional_fallback(df, ".PA", "Euronext Paris")
    else:
        sector_col = _col(df, "sector", "industr")
        result = _make_index_df(
            df[ticker_col].tolist(), df[name_col].tolist(), ".PA", "Euronext Paris",
            df[sector_col].tolist() if sector_col else None,
        )
    log.info(f"  -> {len(result)} tickers (CAC 40)")
    return result


def fetch_dax() -> pd.DataFrame:
    log.info("Fetching DAX (Allemagne)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/DAX")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "compan", "name")
    if not ticker_col or not name_col:
        result = _positional_fallback(df, ".DE", "XETRA")
    else:
        sector_col = _col(df, "sector", "industr")
        result = _make_index_df(
            df[ticker_col].tolist(), df[name_col].tolist(), ".DE", "XETRA",
            df[sector_col].tolist() if sector_col else None,
        )
    log.info(f"  -> {len(result)} tickers (DAX)")
    return result


def fetch_ftse100() -> pd.DataFrame:
    log.info("Fetching FTSE 100 (UK)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/FTSE_100_index")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "compan", "name")
    if not ticker_col or not name_col:
        result = _positional_fallback(df, ".L", "LSE")
    else:
        sector_col = _col(df, "sector", "industr")
        result = _make_index_df(
            df[ticker_col].tolist(), df[name_col].tolist(), ".L", "LSE",
            df[sector_col].tolist() if sector_col else None,
        )
    log.info(f"  -> {len(result)} tickers (FTSE 100)")
    return result


def fetch_eurostoxx50() -> pd.DataFrame:
    log.info("Fetching Euro Stoxx 50...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/EURO_STOXX_50")
    if df is None:
        return pd.DataFrame()

    COUNTRY_SUFFIX = {
        "france":      ".PA",
        "germany":     ".DE",
        "spain":       ".MC",
        "italy":       ".MI",
        "netherlands": ".AS",
        "belgium":     ".BR",
        "finland":     ".HE",
        "ireland":     ".IR",
        "luxembourg":  ".LU",
        "portugal":    ".LS",
        "austria":     ".VI",
    }

    ticker_col  = _col(df, "ticker", "symbol")
    name_col    = _col(df, "name", "compan")
    country_col = _col(df, "countr")
    sector_col  = _col(df, "sector")

    if not ticker_col or not name_col:
        log.warning("  Euro Stoxx 50 : colonnes ticker/name introuvables")
        return pd.DataFrame()

    rows = []
    for _, row in df.iterrows():
        t = str(row[ticker_col]).strip()
        n = str(row[name_col]).strip()
        if not t or t in ("nan", ""):
            continue
        country   = str(row.get(country_col, "")).lower().strip() if country_col else ""
        suffix    = COUNTRY_SUFFIX.get(country, "")
        sector    = str(row.get(sector_col, "")).strip() if sector_col else ""
        ticker_yf = t if (suffix and t.endswith(suffix)) else f"{t}{suffix}"
        rows.append({
            "ticker": ticker_yf, "name": n,
            "sector": sector, "industry": "",
            "exchange": f"Euronext ({country.title()})" if country else "Euronext",
        })

    result = pd.DataFrame(rows) if rows else pd.DataFrame()
    log.info(f"  -> {len(result)} tickers (Euro Stoxx 50)")
    return result


def fetch_aex() -> pd.DataFrame:
    log.info("Fetching AEX (Pays-Bas)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/AEX_index")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "compan", "name")
    if not ticker_col or not name_col:
        result = _positional_fallback(df, ".AS", "Euronext Amsterdam")
    else:
        sector_col = _col(df, "sector")
        result = _make_index_df(
            df[ticker_col].tolist(), df[name_col].tolist(), ".AS", "Euronext Amsterdam",
            df[sector_col].tolist() if sector_col else None,
        )
    log.info(f"  -> {len(result)} tickers (AEX)")
    return result


def fetch_ibex35() -> pd.DataFrame:
    log.info("Fetching IBEX 35 (Espagne)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/IBEX_35")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "compan", "name")
    if not ticker_col or not name_col:
        result = _positional_fallback(df, ".MC", "BME Madrid")
    else:
        sector_col = _col(df, "sector")
        result = _make_index_df(
            df[ticker_col].tolist(), df[name_col].tolist(), ".MC", "BME Madrid",
            df[sector_col].tolist() if sector_col else None,
        )
    log.info(f"  -> {len(result)} tickers (IBEX 35)")
    return result


def fetch_smi() -> pd.DataFrame:
    log.info("Fetching SMI (Suisse)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/Swiss_Market_Index")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "compan", "name")
    if not ticker_col or not name_col:
        result = _positional_fallback(df, ".SW", "SIX Swiss Exchange")
    else:
        sector_col = _col(df, "sector")
        result = _make_index_df(
            df[ticker_col].tolist(), df[name_col].tolist(), ".SW", "SIX Swiss Exchange",
            df[sector_col].tolist() if sector_col else None,
        )
    log.info(f"  -> {len(result)} tickers (SMI)")
    return result


# ---------------------------------------------------------------------------
# 5. Indices asiatiques / Pacifique
# ---------------------------------------------------------------------------

def fetch_nikkei225() -> pd.DataFrame:
    log.info("Fetching Nikkei 225 (Japon)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/Nikkei_225")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "code", "ticker", "symbol")
    name_col   = _col(df, "name", "compan")
    sector_col = _col(df, "sector", "industr")
    # Fallback positionnel
    if not ticker_col and len(df.columns) >= 2:
        ticker_col = df.columns[0]
        name_col   = df.columns[1]
        sector_col = df.columns[2] if len(df.columns) > 2 else None
    if not ticker_col or not name_col:
        log.warning("  Nikkei 225 : colonnes introuvables")
        return pd.DataFrame()
    # Les codes TSE sont numeriques (ex: 7203) -> Yahoo Finance : "7203.T"
    tickers = []
    for t in df[ticker_col].tolist():
        s = str(t).strip().split(".")[0]
        tickers.append(s)
    result = _make_index_df(
        tickers, df[name_col].tolist(), ".T", "TSE Tokyo",
        df[sector_col].tolist() if sector_col else None,
    )
    log.info(f"  -> {len(result)} tickers (Nikkei 225)")
    return result


def fetch_hangseng() -> pd.DataFrame:
    log.info("Fetching Hang Seng (Hong Kong)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/Hang_Seng_Index")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "code", "ticker", "symbol")
    name_col   = _col(df, "name", "compan")
    sector_col = _col(df, "sector")
    if not ticker_col and len(df.columns) >= 2:
        ticker_col = df.columns[0]
        name_col   = df.columns[1]
        sector_col = df.columns[2] if len(df.columns) > 2 else None
    if not ticker_col or not name_col:
        log.warning("  Hang Seng : colonnes introuvables")
        return pd.DataFrame()
    # Codes HKEX : numeriques 4 chiffres (ex: 700) -> "0700.HK"
    tickers = []
    for t in df[ticker_col].tolist():
        s = str(t).strip().split(".")[0]
        tickers.append(s.zfill(4) if s.isdigit() else s)
    result = _make_index_df(
        tickers, df[name_col].tolist(), ".HK", "HKEX",
        df[sector_col].tolist() if sector_col else None,
    )
    log.info(f"  -> {len(result)} tickers (Hang Seng)")
    return result


def fetch_nifty50() -> pd.DataFrame:
    log.info("Fetching Nifty 50 (Inde)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/NIFTY_50")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "symbol")
    name_col   = _col(df, "name", "compan")
    sector_col = _col(df, "sector")
    if not ticker_col and len(df.columns) >= 2:
        ticker_col = df.columns[0]
        name_col   = df.columns[1]
    if not ticker_col or not name_col:
        log.warning("  Nifty 50 : colonnes introuvables")
        return pd.DataFrame()
    result = _make_index_df(
        df[ticker_col].tolist(), df[name_col].tolist(), ".NS", "NSE India",
        df[sector_col].tolist() if sector_col else None,
    )
    log.info(f"  -> {len(result)} tickers (Nifty 50)")
    return result


def fetch_asx200() -> pd.DataFrame:
    log.info("Fetching ASX 200 (Australie)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/S%26P/ASX_200")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "code", "symbol")
    name_col   = _col(df, "name", "compan")
    sector_col = _col(df, "sector", "gics")
    if not ticker_col and len(df.columns) >= 2:
        ticker_col = df.columns[0]
        name_col   = df.columns[1]
    if not ticker_col or not name_col:
        log.warning("  ASX 200 : colonnes introuvables")
        return pd.DataFrame()
    result = _make_index_df(
        df[ticker_col].tolist(), df[name_col].tolist(), ".AX", "ASX",
        df[sector_col].tolist() if sector_col else None,
    )
    log.info(f"  -> {len(result)} tickers (ASX 200)")
    return result


def fetch_kospi() -> pd.DataFrame:
    log.info("Fetching KOSPI 50 (Coree du Sud)...")
    df = _try_wiki_tables("https://en.wikipedia.org/wiki/KOSPI_50")
    if df is None:
        df = _try_wiki_tables("https://en.wikipedia.org/wiki/Korea_Stock_Exchange")
    if df is None:
        return pd.DataFrame()
    ticker_col = _col(df, "ticker", "code", "symbol")
    name_col   = _col(df, "name", "compan")
    sector_col = _col(df, "sector", "industr")
    if not ticker_col and len(df.columns) >= 2:
        ticker_col = df.columns[0]
        name_col   = df.columns[1]
    if not ticker_col or not name_col:
        log.warning("  KOSPI : colonnes introuvables")
        return pd.DataFrame()
    tickers = []
    for t in df[ticker_col].tolist():
        s = str(t).strip().split(".")[0]
        tickers.append(s.zfill(6) if s.isdigit() else s)
    result = _make_index_df(
        tickers, df[name_col].tolist(), ".KS", "KRX",
        df[sector_col].tolist() if sector_col else None,
    )
    log.info(f"  -> {len(result)} tickers (KOSPI)")
    return result


# ---------------------------------------------------------------------------
# 6. Point d'entree
# ---------------------------------------------------------------------------

def build_csv():
    # US
    sp500 = fetch_sp500()
    ftp   = fetch_nasdaq_ftp()
    if ftp.empty:
        us = sp500
    else:
        ftp_dedup = ftp[~ftp["ticker"].isin(sp500["ticker"])]
        us = pd.concat([sp500, ftp_dedup], ignore_index=True)

    europe_fetchers = [
        fetch_cac40, fetch_dax, fetch_ftse100,
        fetch_eurostoxx50, fetch_aex, fetch_ibex35, fetch_smi,
    ]
    asia_fetchers = [
        fetch_nikkei225, fetch_hangseng,
        fetch_nifty50, fetch_asx200, fetch_kospi,
    ]

    all_frames = [us]
    for fetcher in europe_fetchers + asia_fetchers:
        try:
            df = fetcher()
            if not df.empty:
                all_frames.append(df)
        except Exception as e:
            log.warning(f"  Erreur dans {fetcher.__name__}: {e}")

    combined = pd.concat(all_frames, ignore_index=True)
    # Priorite au premier (S&P 500 a les meilleures metadonnees)
    combined = combined.drop_duplicates(subset=["ticker"], keep="first")
    combined["ticker"] = combined["ticker"].astype(str).str.strip()
    combined["name"]   = combined["name"].astype(str).str.strip()
    combined = combined[combined["ticker"].str.len() >= 2]
    combined = combined[combined["name"].str.lower() != "nan"]
    combined = combined.sort_values("ticker").reset_index(drop=True)

    combined.to_csv(OUTPUT_FILE, index=False)
    log.info(f"\n-> {len(combined)} tickers sauvegardes dans '{OUTPUT_FILE}'")
    log.info(f"   Colonnes : {list(combined.columns)}")

    summary = combined.groupby("exchange").size().sort_values(ascending=False).head(25)
    log.info(f"   Repartition :\n{summary.to_string()}")


if __name__ == "__main__":
    build_csv()
