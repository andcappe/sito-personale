"""Ricerca di titoli su Yahoo Finance, condivisa da tutte le caselle dei ticker del sito.

Scrivendo un nome, un ticker o un ISIN si ottengono i titoli di Yahoo con ticker, nome,
tipo (Azione, ETF, Fondo, Indice, Cripto, Future, Valuta) e borsa, come nel motore di
ricerca di Yahoo. Due fonti insieme:
- ``yf.Search``: i risultati più rilevanti (5–7, accetta anche gli ISIN);
- ``yf.Lookup``: l'elenco lungo dei simboli (fino a 25), con tutte le borse.

Uso in una dashboard:
    import ricerca_yahoo
    dcc.Dropdown(id='x', searchable=True, options=[], placeholder=ricerca_yahoo.SEGNAPOSTO)
    ricerca_yahoo.collega(app, 'x', id_desc='x-desc', id_valuta='x-valuta')
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

SEGNAPOSTO = 'Nome, ticker o ISIN (es. Apple, AAPL)'

_TIPI = {
    'equity': 'Azione', 'etf': 'ETF', 'mutualfund': 'Fondo', 'index': 'Indice',
    'cryptocurrency': 'Cripto', 'future': 'Future', 'currency': 'Valuta',
    'option': 'Opzione', 'moneymarket': 'Monetario',
}

# Codici di borsa di Lookup → nome leggibile (Search dà già exchDisp).
_BORSE = {
    'NMS': 'NASDAQ', 'NGM': 'NASDAQ', 'NCM': 'NASDAQ', 'NAS': 'NASDAQ', 'NYQ': 'NYSE',
    'PCX': 'NYSEArca', 'ASE': 'NYSE American', 'BTS': 'Cboe US', 'PNK': 'OTC',
    'OQB': 'OTC', 'OQX': 'OTC', 'MIL': 'Milano', 'GER': 'XETRA', 'FRA': 'Francoforte',
    'STU': 'Stoccarda', 'BER': 'Berlino', 'MUN': 'Monaco', 'DUS': 'Düsseldorf',
    'HAM': 'Amburgo', 'LSE': 'Londra', 'IOB': 'Londra IOB', 'PAR': 'Parigi',
    'AMS': 'Amsterdam', 'BRU': 'Bruxelles', 'LIS': 'Lisbona', 'MCE': 'Madrid',
    'EBS': 'Svizzera', 'VIE': 'Vienna', 'CPH': 'Copenaghen', 'STO': 'Stoccolma',
    'OSL': 'Oslo', 'HEL': 'Helsinki', 'ISE': 'Dublino', 'TOR': 'Toronto',
    'VAN': 'TSX Venture', 'NEO': 'Cboe Canada', 'MEX': 'Messico', 'SAO': 'San Paolo',
    'SGO': 'Santiago', 'BUE': 'Buenos Aires', 'HKG': 'Hong Kong', 'JPX': 'Tokyo',
    'TYO': 'Tokyo', 'SHH': 'Shanghai', 'SHZ': 'Shenzhen', 'KSC': 'Corea', 'KOE': 'Corea',
    'TAI': 'Taiwan', 'NSI': 'NSE India', 'BSE': 'BSE India', 'ASX': 'Australia',
    'NZE': 'Nuova Zelanda', 'SES': 'Singapore', 'JNB': 'Johannesburg', 'TLV': 'Tel Aviv',
    'CCC': 'Cripto', 'CCY': 'Valute', 'CME': 'CME', 'CMX': 'COMEX', 'NYM': 'NYMEX',
    'CBT': 'CBOT', 'NYB': 'ICE US', 'SNP': 'S&P', 'DJI': 'Dow Jones', 'WCB': 'Cboe',
}

_CACHE = {}                 # testo → (istante, risultati)
_CACHE_SEC = 6 * 3600
_NOMI = {}                  # simbolo → etichetta (per tenerla dopo la scelta)
_DATI = {}                  # simbolo → risultato (nome, tipo, borsa) per riempire i campi
_LOCK = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix='ricerca-yahoo')


def _da_search(testo):
    import yfinance as yf
    out = []
    for q in yf.Search(testo, max_results=10, news_count=0).quotes or []:
        sym = q.get('symbol')
        if not sym:
            continue
        out.append({'symbol': sym,
                    'nome': q.get('shortname') or q.get('longname') or sym,
                    'tipo': _TIPI.get(str(q.get('quoteType') or '').lower(),
                                      q.get('typeDisp') or ''),
                    'borsa': q.get('exchDisp') or _BORSE.get(q.get('exchange'), q.get('exchange') or '')})
    return out


def _da_lookup(testo):
    import yfinance as yf
    df = yf.Lookup(testo).get_all(count=25)
    out = []
    if df is None or getattr(df, 'empty', True):
        return out
    for sym, r in df.iterrows():
        cod = str(r.get('exchange') or '')
        out.append({'symbol': str(sym),
                    'nome': r.get('shortName') or str(sym),
                    'tipo': _TIPI.get(str(r.get('quoteType') or '').lower(), ''),
                    'borsa': _BORSE.get(cod, cod)})
    return out


def cerca(testo):
    """Titoli di Yahoo per un nome, un ticker o un ISIN: prima i più rilevanti (Search),
    poi l'elenco lungo (Lookup), senza doppioni. Lista di dict symbol/nome/tipo/borsa."""
    testo = (testo or '').strip()
    if len(testo) < 2:
        return []
    chiave = testo.lower()
    with _LOCK:
        c = _CACHE.get(chiave)
    if c and time.time() - c[0] < _CACHE_SEC:
        return c[1]
    f_s = _POOL.submit(_da_search, testo)
    f_l = _POOL.submit(_da_lookup, testo)
    out, visti = [], set()
    for nome, f in (('Search', f_s), ('Lookup', f_l)):
        try:
            righe = f.result(timeout=15)
        except Exception as e:
            print(f'[ricerca_yahoo] {nome} «{testo}» non riuscita: {e}')
            continue
        for r in righe:
            if r['symbol'] in visti:
                continue
            visti.add(r['symbol'])
            out.append(r)
    if out:
        with _LOCK:
            if len(_CACHE) > 500:
                _CACHE.clear()
            _CACHE[chiave] = (time.time(), out)
        for r in out:
            _DATI.setdefault(r['symbol'], r)
    return out


def etichetta(r):
    parti = [p for p in (r.get('tipo'), r.get('borsa')) if p]
    return f"{r['symbol']} — {r['nome']}" + (f" · {' · '.join(parti)}" if parti else '')


def opzioni(testo, valore=None, opzioni_attuali=None, prefisso='', libero=True):
    """Opzioni di una tendina di ricerca. ``prefisso`` va davanti al simbolo nel valore
    (es. 'yf:'); ``libero`` aggiunge «🔎 TESTO — usa come ticker» se il testo ha la forma
    di un ticker. Il valore scelto resta sempre fra le opzioni (altrimenti Dash lo toglie)."""
    testo = (testo or '').strip()
    attuale = []
    if valore:
        et = _NOMI.get(valore) or next(
            (o.get('label') for o in (opzioni_attuali or []) if o.get('value') == valore),
            str(valore)[len(prefisso):] if prefisso and str(valore).startswith(prefisso) else valore)
        attuale = [{'label': et, 'value': valore, 'search': f'{valore} {et}'}]
    if len(testo) < 2:
        return attuale
    trovati = []
    for r in cerca(testo):
        v = f"{prefisso}{r['symbol']}"
        et = etichetta(r)
        _NOMI[v] = et
        trovati.append({'label': et, 'value': v, 'search': f'{testo} {et}'})
    su = testo.upper()
    if libero and re.fullmatch(r'[A-Z0-9.\-=^]{1,15}', su) and f'{prefisso}{su}' not in {o['value'] for o in trovati}:
        _NOMI.setdefault(f'{prefisso}{su}', su)
        trovati.append({'label': f'🔎 {su} — usa come ticker', 'value': f'{prefisso}{su}',
                        'search': f'{testo} {su}'})
    vista = {o['value'] for o in trovati}
    # In fondo: in cima, Invio riprenderebbe il titolo di prima.
    return trovati + [o for o in attuale if o['value'] not in vista]


def dati(simbolo):
    """Nome, tipo e borsa di un simbolo già visto in una ricerca (o None)."""
    return _DATI.get(simbolo)


def collega(app, id_casella, id_desc=None, id_valuta=None, valute=('EUR', 'USD', 'GBP', 'CHF')):
    """Registra sulla tendina ``id_casella`` la ricerca su Yahoo e, se dati, il
    riempimento automatico di descrizione (nome del titolo) e valuta alla scelta."""
    from dash import Input, Output, State, no_update

    @app.callback(Output(id_casella, 'options'),
                  Input(id_casella, 'search_value'),
                  State(id_casella, 'value'),
                  State(id_casella, 'options'))
    def _ry_opzioni(testo, valore, attuali):
        if testo is not None and 0 < len(testo.strip()) < 2:
            return no_update
        nuove = opzioni(testo, valore, attuali)
        return nuove if nuove != (attuali or []) else no_update

    if not (id_desc or id_valuta):
        return

    uscite = []
    if id_desc:
        uscite.append(Output(id_desc, 'value', allow_duplicate=True))
    if id_valuta:
        uscite.append(Output(id_valuta, 'value', allow_duplicate=True))

    @app.callback(*uscite, Input(id_casella, 'value'), prevent_initial_call=True)
    def _ry_riempi(simbolo):
        if not simbolo:
            return [no_update] * len(uscite) if len(uscite) > 1 else no_update
        out = []
        if id_desc:
            r = dati(simbolo)
            out.append(r['nome'] if r else no_update)
        if id_valuta:
            v = None
            try:
                import data_core as dc
                v = dc.valuta_yahoo(simbolo)
                v = 'GBP' if v == 'GBp' else v      # pence: il download corregge da sé
            except Exception as e:
                print(f'[ricerca_yahoo] valuta di {simbolo} non letta: {e}')
            out.append(v if v and (valute is None or v in valute) else no_update)
        return out if len(out) > 1 else out[0]
