"""
Pianificazione finanziaria familiare — modulo condiviso (sezione Clienti).

Risponde alla domanda "quando e a quali condizioni questo nucleo puo' smettere
di lavorare", con simulazione Monte Carlo e scenari avversi (premorienza,
invalidita', uscita graduale dal lavoro), e ne scrive la relazione.

Il nucleo puo' essere di una sola persona
-----------------------------------------
La composizione e' una scelta esplicita (`pl-composizione`), non si deduce dai
campi lasciati vuoti: un campo vuoto torna None e ripiegherebbe sul default,
cioe' un coniuge di 44 anni che nessuno ha inserito. Tolto il coniguge o il
figlio, spariscono i loro campi, spariscono gli scenari che li riguardano
(premorienza di lei, reversibilita', "dopo di noi") e la relazione lo dichiara.

Perche' la simulazione e' in euro NOMINALI e non in termini reali
---------------------------------------------------------------
Il modo rapido di fare questi conti e' lavorare in euro di oggi con un
rendimento reale (nominale meno inflazione) e spese costanti. Qui non si puo':
l'imposta italiana del 26% colpisce la plusvalenza **nominale**, cioe' anche la
parte di guadagno che e' solo inflazione. Su orizzonti di 70 anni la differenza
non e' un dettaglio — un modello in termini reali sottostima sistematicamente il
prelievo fiscale. Quindi si simula in nominale (patrimonio, costo di carico,
imposte, bollo) e si deflaziona solo alla fine, per mostrare tutto in euro di
oggi.

Regole del modello
------------------
* Un anno per passo, fino all'eta' `orizzonte` del piu' giovane degli adulti
  presenti (l'ipotesi del cliente: il patrimonio deve sopravvivere ai genitori,
  quindi 120 anni).
* Il risparmio NON e' un parametro libero: e' cio' che avanza, reddito meno
  spesa. Altrimenti i tre numeri (reddito, spesa, risparmio) potrebbero
  contraddirsi. Il risparmio implicito e' mostrato in pagina come verifica.
* Flussi positivi: comprano quote, quindi alzano anche il costo di carico.
* Flussi negativi: si vende il lordo necessario a ottenere il netto che serve.
  Con plusvalenza latente g = (valore - carico) / valore, per incassare `n` netti
  bisogna vendere n / (1 - g x 26%). Il carico scende in proporzione (costo medio:
  l'Italia userebbe il LIFO, che su un PAC ventennale darebbe un carico leggermente
  diverso — e' l'approssimazione standard di questi studi, dichiarata).
* Rendimenti lognormali calibrati perche' media e deviazione standard aritmetiche
  siano quelle impostate: cosi' il patrimonio non puo' diventare negativo e le code
  hanno la forma giusta.
* Bollo dossier 0,2% annuo sul valore di fine anno.
* Successione: per i titoli ereditati il costo fiscale si rivaluta al valore di
  successione (art. 68 TUIR), e coniuge e figlio hanno 1 milione di franchigia a
  testa. Quindi l'eredita' e' confrontata al LORDO: non c'e' imposta da scontare.
* Seme fisso: ricalcolando con gli stessi parametri esce lo stesso numero. Senza,
  la probabilita' ballerebbe di mezzo punto a ogni modifica e non si capirebbe
  piu' quale variazione dipende da cosa.

Profili di investimento e cono di Ibbotson
------------------------------------------
Rendimento e volatilita' del piano non sono numeri inventati: escono dai prezzi
veri di un portafoglio. I cinque profili standard (Cauto, Prudente, Moderato,
Attivo, Dinamico) sono combinazioni fisse di azionario globale e governativo
euro — sostituibili, ma nelle proporzioni del profilo; la
scelta autonoma accetta fino a cinque ticker con i loro pesi. Sulla serie del
portafoglio si misurano media, volatilita', VaR e VaR condizionale al 5%, e da
li' parte il cono di Ibbotson — i percentili del valore futuro in forma chiusa,
calibrati sulla STESSA lognormale del motore Monte Carlo, cosi' il cono e il
grafico del piano non possono raccontare due storie diverse. Il cono proietta il
solo patrimonio di oggi, senza versamenti ne' prelievi: quelli stanno nel
grafico del piano, e tenerli separati e' l'unico modo di vedere quanto rischio
c'e' nel portafoglio in quanto tale.

Uso da un'app Dash:
    import pianificazione
    ...  pianificazione.layout()              # contenuto del tab
    pianificazione.register_callbacks(app)    # callback (una volta sola)
"""
import json
import math
import re
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import html, dcc, Input, Output, State, ALL, ctx, no_update

BLU    = '#1a3a6b'
VERDE  = '#1e7d4f'
ROSSO  = '#b3261e'
GIALLO = '#b8860b'
SEME   = 42

NOMI_DEFAULT = {'lui': 'Lui', 'lei': 'Lei', 'figlio': 'Figlio'}


# ─────────────────────────────────────────────────────────────────────────────
# Parametri
# Un'unica lista: da qui nascono i campi della pagina, gli Input del callback e
# il dizionario che arriva al motore. Aggiungere un parametro = aggiungere una
# riga (l'ordine dei valori nel callback segue questa lista).
#   (id, etichetta, default, passo, suffisso, gruppo, nota, chi)
# `etichetta` e `nota` possono contenere {lui} {lei} {figlio}: li sostituisce il
# nome scelto dall'utente. `chi` dice a chi appartiene il campo ('' = al nucleo):
# se quella persona non c'e', il campo sparisce dalla pagina.
# I default sono un foglio bianco, non un caso di esempio: eta' 18 per gli
# adulti e 0 per il figlio, redditi e spesa a zero (quindi risparmio zero).
# Si riempiono con i dati del cliente; un default plausibile ma inventato
# rischia di restare li' e di finire in relazione come se fosse un dato vero.
# ─────────────────────────────────────────────────────────────────────────────
CAMPI = [
    ('eta_lui',      'Età {lui}',                  18,    1,   'anni', 'Famiglia', '', ''),
    ('eta_lei',      'Età {lei}',                  18,    1,   'anni', 'Famiglia', '', 'lei'),
    ('eta_figlio',   'Età {figlio}',                0,    1,   'anni', 'Famiglia', '', 'figlio'),
    ('orizzonte',    'Il piano deve reggere fino a', 120, 1, 'anni', 'Famiglia',
     'Ipotesi del cliente: il patrimonio deve sopravvivere a tutti gli adulti del nucleo.', ''),

    # Patrimonio e spese per persona: il motore lavora sui totali, che _calcola
    # ricava da questi campi (totali_persone) sommando solo le persone presenti.
    ('patrimonio',   'Patrimonio finanziario {lui}', 0, 1000, '€', 'Patrimonio', '', ''),
    ('carico',       'Costo di carico {lui}',          0, 1000, '€', 'Patrimonio',
     'Quanto hai investito: serve a calcolare l’imposta del 26% sulla plusvalenza. '
     'Vuoto = uguale al patrimonio (nessun guadagno accumulato finora).', ''),
    ('patr_lei',     'Patrimonio finanziario {lei}',  0, 1000, '€', 'Patrimonio', '', 'lei'),
    ('carico_lei',   'Costo di carico {lei}',         0, 1000, '€', 'Patrimonio', '', 'lei'),
    ('patr_figlio',  'Patrimonio finanziario {figlio}', 0, 1000, '€', 'Patrimonio', '', 'figlio'),
    ('carico_figlio','Costo di carico {figlio}',      0, 1000, '€', 'Patrimonio', '', 'figlio'),

    # Un solo riquadro per cio' che entra e cio' che esce, prima e dopo la pensione:
    # la differenza e' il risparmio dell'anno.
    ('reddito_lui',  'Reddito netto da lavoro {lui}', 0, 500, '€/anno', 'Redditi e spese', '', ''),
    ('spesa_lui',    'Spese di {lui}',                0,  500, '€/anno', 'Redditi e spese', '', ''),
    ('reddito_lei',  'Reddito netto da lavoro {lei}', 0, 500, '€/anno', 'Redditi e spese', '', 'lei'),
    ('spesa_lei',    'Spese di {lei}',                0,  500, '€/anno', 'Redditi e spese', '', 'lei'),
    ('spesa',        'Spese comuni',                  0,  500, '€/anno', 'Redditi e spese',
     'Casa, utenze, auto, spesa alimentare: ciò che non è di una persona sola.', ''),
    ('spesa_figlio', 'Spese di {figlio}',             0,  500, '€/anno', 'Redditi e spese',
     'Valgono fino all’età in cui {figlio} è autonomo (sezione Scenari avversi).', 'figlio'),
    ('pens_lui',     'Pensione di {lui}',            0,  500, '€/anno', 'Redditi e spese', '', ''),
    ('spesa_pens_lui', 'Spese di {lui} in pensione', 0, 500, '€/anno', 'Redditi e spese',
     'Dalla pensione prendono il posto delle spese di quando lavora.', ''),
    ('pens_lei',     'Pensione di {lei}',            0,  500, '€/anno', 'Redditi e spese', '', 'lei'),
    ('spesa_pens_lei', 'Spese di {lei} in pensione', 0, 500, '€/anno', 'Redditi e spese',
     'Dalla pensione prendono il posto delle spese di quando lavora.', 'lei'),
    ('spesa_pens_comune', 'Spese comuni in pensione', 0, 500, '€/anno', 'Redditi e spese',
     'Le spese in pensione prendono il posto di quelle di quando si lavora dall’anno '
     'della decorrenza (con due adulti, dalla pensione dell’ultimo): quelle di lavoro '
     'vanno a 0 e restano solo queste. Le spese dei figli e degli altri a carico continuano a parte.', ''),
    ('eta_pens_lui', 'Decorrenza pensione {lui}',    67,   1, 'anni', 'Redditi e spese', '', ''),
    ('eta_pens_lei', 'Decorrenza pensione {lei}',    67,   1, 'anni', 'Redditi e spese', '', 'lei'),

    ('stop_lui',     '{lui} smette di lavorare a',     67,   1, 'anni', 'Uscita dal lavoro', '', ''),
    ('stop_lei',     '{lei} smette di lavorare a',     67,   1, 'anni', 'Uscita dal lavoro', '', 'lei'),
    ('pt_eta_lui',   '{lui} passa a orario ridotto a', 67,   1, 'anni', 'Uscita dal lavoro', '', ''),
    ('pt_rid_lui',   'Riduzione orario {lui}',          0,   5, '%',    'Uscita dal lavoro',
     'Lasciando 0% la riduzione non ha effetto: è così che si modella l’uscita graduale.', ''),
    ('pt_eta_lei',   '{lei} passa a orario ridotto a', 67,   1, 'anni', 'Uscita dal lavoro', '', 'lei'),
    ('pt_rid_lei',   'Riduzione orario {lei}',          0,   5, '%',    'Uscita dal lavoro', '', 'lei'),

    ('rendimento',   'Rendimento atteso',  7.0, 0.25, '%/anno', 'Rischio',
     'Al netto dei costi dello strumento.', ''),
    ('volatilita',   'Volatilità',        16.0, 0.5,  '%/anno', 'Rischio', '', ''),
    ('rendimento_pens', 'Rendimento atteso', 4.0, 0.25, '%/anno', 'Rischio', '', ''),
    ('volatilita_pens', 'Volatilità',      7.0, 0.5,  '%/anno', 'Rischio', '', ''),
    ('inflazione',   'Inflazione',                  0.0, 0.25, '%/anno', 'Mercato', '', ''),

    ('rend_liq',     'Rendimento del conto deposito', 2.0, 0.25, '%/anno lordo', 'Risparmio',
     'Vale solo se il risparmio va sul conto deposito: interessi tassati al 26%, senza '
     'rischio di mercato. Sotto l’inflazione perde comunque potere d’acquisto.', ''),

    ('tassa',        'Imposta su plusvalenze',     26.0, 0.5,  '%', 'Fisco', '', ''),
    ('bollo',        'Imposta di bollo dossier',   0.0, 0.05, '%/anno', 'Fisco', '', ''),

    ('eredita',      'Eredità da lasciare',           0, 5000, '€ di oggi', 'Obiettivi', '', ''),
    ('soglia',       'Il piano è valido se riesce nel', 97, 1, '% dei casi', 'Obiettivi',
     'Il cliente ha indicato una tolleranza al fallimento del 3%.', ''),
    ('simulazioni',  'Numero di simulazioni',      3000, 500, '',  'Obiettivi', '', ''),

    ('anno_evento',  'L’evento avverso accade fra',    1,   1, 'anni', 'Scenari avversi',
     'Impostato a 1 è l’ipotesi peggiore: colpisce prima che il capitale sia cresciuto.', ''),
    ('reversibilita','Aliquota di reversibilità',    60,   5, '%',    'Scenari avversi',
     'Coniuge con figlio a carico: 60% (80% con un figlio minore, da verificare caso per caso).',
     'lei'),
    ('fatt_superstite', 'Spesa dopo la perdita del coniuge', 75, 5, '% della spesa',
     'Scenari avversi', '', 'lei'),
    ('fatt_figlio',  'Spesa di {figlio} rimasto solo', 50,   5, '% della spesa',
     'Scenari avversi', '', 'figlio'),
    ('eta_indip_figlio', '{figlio} è autonomo a',      25,   1, 'anni', 'Scenari avversi', '', 'figlio'),
    ('pens_inv',     'Pensione di invalidità',     10000,  500, '€/anno', 'Scenari avversi', '', ''),
    ('costo_disab',  'Maggior costo per invalidità di un adulto', 12000, 1000, '€/anno',
     'Scenari avversi', '', ''),
    ('costo_disab_figlio', 'Maggior costo per invalidità di {figlio}', 15000, 1000, '€/anno',
     'Scenari avversi', '', 'figlio'),
    ('orizzonte_figlio', 'In quello scenario il capitale deve reggere fino ai suoi',
     90, 1, 'anni', 'Scenari avversi', '', 'figlio'),
    ('eta_decesso',  'In quello scenario gli adulti mancano a',  95, 1, 'anni', 'Scenari avversi',
     'Serve a far emergere il problema del “dopo di noi”: da lì il capitale sostiene '
     'il solo {figlio}.', 'figlio'),
]

# L'ordine in cui si compila: prima chi e' e con che cosa parte, poi redditi e
# spese (da cui nasce il risparmio), lavoro e pensioni, come si investe il
# risparmio, e solo dopo mercato, fisco e obiettivi.
# «Rischio» e' il pannello «Scelte di investimento» (patrimonio e risparmio, lavoro e
# pensione): viene subito dopo il patrimonio che investe. Il gruppo «Risparmio» sta li' dentro.
# Scelta dell'utente (18/12/2026): redditi per primi, patrimonio (col suo profilo
# di rischio) dopo il mercato.
_ORDINE_GRUPPI = ['Famiglia', 'Redditi e spese', 'Uscita dal lavoro',
                  'Mercato', 'Patrimonio', 'Rischio', 'Fisco', 'Obiettivi',
                  'Scenari avversi']


# ─────────────────────────────────────────────────────────────────────────────
# Profili di investimento e dati di mercato
#
# I cinque profili standard sono due soli strumenti in proporzioni diverse:
# azionario globale e governativo euro a breve. Non e' una semplificazione
# grafica ma la struttura del rischio — la quota azionaria e' cio' che
# distingue un profilo dall'altro. I due strumenti sono pero' solo i
# rappresentanti di quelle due classi: con la spunta «modifica» si sostituiscono
# con altri due ticker, e le percentuali dei cinque profili restano quelle.
# Con la scelta autonoma il portafoglio si costruisce invece da un massimo di
# cinque ticker, e valgono solo quelli effettivamente scritti.
#
# Rendimento, volatilita', VaR e VaR condizionale NON sono parametri scritti a
# mano: si misurano sui prezzi veri degli strumenti scelti, gia' riportati in
# euro da data_core. Da qui la cautela d'obbligo nel leggerli: sono il
# realizzato di una finestra, non una previsione.
# ─────────────────────────────────────────────────────────────────────────────
AZIONARIO = 'ISAC.L'         # iShares MSCI ACWI, azionario globale (quotato in USD)
OBBLIG    = 'CSBGE3.MI'      # iShares Euro Government Bond 3-5y, governativo euro

NOME_STRUMENTO = {
    AZIONARIO: 'azionario globale (MSCI ACWI)',
    OBBLIG:    'governativo euro 3-5 anni',
}

# In ordine di quota azionaria crescente: e' l'ordine in cui vanno letti, ed e'
# anche quello in cui compaiono nel pannello.
PROFILI = [
    ('cauto',    'Cauto',           [(AZIONARIO, 20), (OBBLIG, 80)]),
    ('prudente', 'Prudente',        [(AZIONARIO, 40), (OBBLIG, 60)]),
    ('moderato', 'Moderato',        [(AZIONARIO, 60), (OBBLIG, 40)]),
    ('attivo',   'Attivo',          [(AZIONARIO, 80), (OBBLIG, 20)]),
    ('dinamico', 'Dinamico',        [(AZIONARIO, 100)]),
    ('autonomo', 'Scelta autonoma', []),
]
PESI_PROFILO = {k: v for k, _, v in PROFILI}
NOME_PROFILO = {k: n for k, n, _ in PROFILI}
N_AUTONOMO   = 5                    # righe ticker/percentuale della scelta autonoma

# Dove va il risparmio dell'anno (redditi o pensioni meno spese). Fermo = non si
# rivaluta: in euro di oggi perde l'inflazione. Il conto deposito rende rend_liq
# netto; un profilo rende come i suoi due strumenti, misurati sui prezzi veri.
DEST_RISPARMIO = ([('fermo', 'Non investito (conto corrente, non si rivaluta)'),
                   ('deposito', 'Conto deposito')]
                  + [(k, f'Investito nel profilo {n}') for k, n, _ in PROFILI if k != 'autonomo'])
# Ripiego se i prezzi non si scaricano: ordini di grandezza, non misure.
_RISP_RIPIEGO = {'cauto': (0.030, 0.050), 'prudente': (0.040, 0.075), 'moderato': (0.050, 0.100),
                 'attivo': (0.060, 0.130), 'dinamico': (0.070, 0.160)}
_RISP_CACHE = {}                    # profilo -> (istante, mu, sd, misurato)

GIORNI_ANNO = 252.0
_ALFA = 0.05                        # coda del VaR: il 5% dei casi peggiori
# Quantili della normale standard: servono al cono senza tirarsi dietro scipy.
_Z = {5: -1.6448536269514722, 25: -0.6744897501960817, 50: 0.0,
      75: 0.6744897501960817, 95: 1.6448536269514722}

_MERC_DIR     = Path(__file__).resolve().parent / 'sessions' / '_mercato'
_MERC_TTL     = 12 * 3600           # i prezzi si riscaricano due volte al giorno
_MERC_ERR_TTL = 900                 # un ticker sbagliato resta "non trovato" 15 minuti
_MERC_MEM     = {}
_MERC_ERR     = {}
_MERC_LOCK    = threading.Lock()


def _file_cache(ticker):
    return _MERC_DIR / (re.sub(r'[^A-Za-z0-9._-]', '_', ticker) + '.json')


def serie_eur(ticker):
    """Prezzi giornalieri di un ticker in EUR, in cache.  → (Series | None, nota).

    La cache non e' un'ottimizzazione, e' una necessita': il pannello si
    ridisegna a ogni modifica dei parametri del piano e senza di essa ogni tasto
    premuto sarebbe uno scaricamento da Yahoo. Sta sotto `sessions/`, quindi
    finisce anche su R2 e sopravvive al riavvio del server (il nome con
    l'underscore non viene scambiato per un utente dai job notturni, che cercano
    un `current.json`). Anche i fallimenti restano in memoria un quarto d'ora,
    altrimenti un ticker inesistente costerebbe un tentativo di rete per ogni
    carattere digitato."""
    tk = (ticker or '').strip().upper()
    if not tk:
        return None, ''
    ora = time.time()
    with _MERC_LOCK:
        voce = _MERC_MEM.get(tk)
        if voce and ora - voce[0] < _MERC_TTL:
            return voce[1], voce[2]
        err = _MERC_ERR.get(tk)
        if err and ora - err[1] < _MERC_ERR_TTL:
            return None, err[0]

    f = _file_cache(tk)
    if f.exists() and ora - f.stat().st_mtime < _MERC_TTL:
        try:
            d = json.loads(f.read_text())
            px = pd.Series(d['p'], index=pd.to_datetime(d['d']), name=tk, dtype=float)
            nota = f"prezzi al {px.index[-1]:%d/%m/%Y}"
            with _MERC_LOCK:
                _MERC_MEM[tk] = (f.stat().st_mtime, px, nota)
            return px, nota
        except Exception:
            pass

    try:
        import data_core
        px, _valuta, errore = data_core.download_series_eur(tk, 'EUR')
    except Exception as e:
        px, errore = None, f'scaricamento fallito: {e}'
    if px is None or len(px) < 120:
        msg = errore or f"«{tk}»: Yahoo non ha dati sufficienti (il ticker è corretto?)"
        with _MERC_LOCK:
            _MERC_ERR[tk] = (msg, time.time())
        return None, msg

    px = px.astype(float).dropna()
    try:
        _MERC_DIR.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix('.tmp')
        tmp.write_text(json.dumps({'d': [x.strftime('%Y-%m-%d') for x in px.index],
                                   'p': [round(float(v), 6) for v in px.values]}))
        tmp.replace(f)
        import data_core
        data_core.cloud_push(f)
    except Exception:
        pass
    nota = f"prezzi al {px.index[-1]:%d/%m/%Y}"
    with _MERC_LOCK:
        _MERC_MEM[tk] = (time.time(), px, nota)
    return px, nota


def composizione(profilo, tickers, pesi, tk_az=None, tk_ob=None):
    """Le righe (ticker, peso) del portafoglio scelto. Nei profili standard le
    percentuali sono fisse, ma i due strumenti che le riempiono si possono
    sostituire: `tk_az` prende il posto dell'azionario e `tk_ob` quello
    dell'obbligazionario; vuoti o assenti, restano quelli di serie. Con la
    scelta autonoma valgono SOLO le righe compilate.
    In tutti i casi un ticker ripetuto somma i suoi pesi invece di entrare due
    volte: due colonne uguali conterebbero doppio nelle misure."""
    if profilo != 'autonomo':
        sost = {AZIONARIO: (tk_az or '').strip().upper() or AZIONARIO,
                OBBLIG:    (tk_ob or '').strip().upper() or OBBLIG}
        coppie = [(sost.get(t, t), w) for t, w in PESI_PROFILO.get(profilo, [])]
    else:
        coppie = list(zip(tickers or [], pesi or []))
    somma = {}
    ordine = []
    for t, w in coppie:
        t = (t or '').strip().upper()
        if not t:
            continue
        try:
            w = float(w)
        except (TypeError, ValueError):
            continue
        if w <= 0:
            continue
        if t not in somma:
            ordine.append(t)
            somma[t] = 0.0
        somma[t] += w
    return [(t, somma[t]) for t in ordine]


def _lognormale(mu, sd):
    """Parametri (mu_log, sd_log) della lognormale annua con media e deviazione
    standard ARITMETICHE pari a mu e sd. E' la stessa calibrazione di
    `_rendimenti`: cono e Monte Carlo del piano non possono contraddirsi."""
    var_log = math.log1p((sd ** 2) / ((1 + mu) ** 2))
    return math.log1p(mu) - var_log / 2, math.sqrt(var_log)


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def var_modello(mu, sd, t=1.0):
    """VaR e VaR condizionale al 5% della lognormale, in forma chiusa.
    Il condizionale e' la media dei casi che stanno sotto il VaR: per una
    lognormale E[X | X ≤ q] = e^(m+s²/2) · Φ(z − s) / 0,05."""
    m, s = _lognormale(mu, sd)
    rad = math.sqrt(t)
    q = math.exp(m * t + _Z[5] * s * rad)
    c = math.exp(m * t + s * s * t / 2) * _phi(_Z[5] - s * rad) / _ALFA
    return q - 1.0, c - 1.0


def statistiche(righe, anni=10):
    """Misura il portafoglio sui prezzi veri: rendimento medio, volatilita',
    VaR e VaR condizionale a un anno.  → dict serializzabile, pronto per lo Store."""
    out = {'ok': False, 'avvisi': [], 'anni': int(anni), 'dettaglio': []}
    if not righe:
        out['avvisi'].append('Nessuno strumento indicato: scrivi almeno un ticker '
                             'con la sua percentuale.')
        return out

    serie, buone, avvisi = {}, [], []
    for tk, w in righe:
        px, nota = serie_eur(tk)
        if px is None:
            avvisi.append(nota or f'«{tk}» non disponibile')
            continue
        serie[tk] = px
        buone.append((tk, w))
    out['avvisi'] = avvisi
    if not buone:
        return out

    prezzi = pd.concat([serie[t] for t, _ in buone], axis=1,
                       keys=[t for t, _ in buone]).dropna()
    if len(prezzi) < 120:
        out['avvisi'] = avvisi + ['Gli strumenti scelti hanno meno di sei mesi di '
                                  'storia in comune: non basta per misurare il rischio.']
        return out
    taglio = prezzi.index[-1] - pd.DateOffset(years=int(anni))
    finestra = prezzi[prezzi.index >= taglio]
    if len(finestra) >= 120:
        prezzi = finestra
    else:
        out['avvisi'] = avvisi + [f'Storia più corta dei {int(anni)} anni richiesti: '
                                  'le misure usano tutto lo storico disponibile.']

    # Stesso limite di data_core: un tick corrotto non deve diventare volatilita'.
    r = prezzi.pct_change().dropna().clip(-0.5, 0.5)
    w = np.array([x for _, x in buone], dtype=float)
    totale = float(w.sum())
    if totale <= 0:
        return out
    out['normalizzato'] = abs(totale - 100.0) > 0.51
    out['totale_scritto'] = totale
    w = w / totale

    # Portafoglio a pesi costanti: la media pesata dei rendimenti giornalieri.
    rp = r.values @ w
    mu = float(np.mean(rp) * GIORNI_ANNO)
    sd = float(np.std(rp, ddof=1) * math.sqrt(GIORNI_ANNO))
    crescita = float(np.prod(1.0 + rp))
    cagr = float(crescita ** (GIORNI_ANNO / len(rp)) - 1.0)

    # VaR e VaR condizionale a un anno dalla distribuzione EMPIRICA delle
    # finestre mobili di 252 giorni. Sono sovrapposte, quindi meno indipendenti
    # di quanto il loro numero suggerisca, ma e' l'unico modo di vedere le code
    # vere — e non quelle di una normale — su dieci anni di dati.
    cum = np.concatenate(([1.0], np.cumprod(1.0 + rp)))
    if len(cum) > 252 + 60:
        annui = cum[252:] / cum[:-252] - 1.0
        var = float(np.percentile(annui, _ALFA * 100))
        coda = annui[annui <= var]
        out['var'] = var
        out['cvar'] = float(coda.mean()) if len(coda) else var
        out['finestre'] = int(len(annui))
        out['peggio'] = float(annui.min())
    else:
        out['var'] = out['cvar'] = None
        out['finestre'] = 0
        out['peggio'] = None

    vm, cm = var_modello(mu, sd)
    for i, (tk, _) in enumerate(buone):
        ri = r.values[:, i]
        out['dettaglio'].append({
            'ticker': tk, 'nome': NOME_STRUMENTO.get(tk, ''),
            'peso': float(w[i] * 100),
            'mu': float(np.mean(ri) * GIORNI_ANNO),
            'sd': float(np.std(ri, ddof=1) * math.sqrt(GIORNI_ANNO)),
        })
    out.update({
        'ok': True, 'mu': mu, 'sd': sd, 'cagr': cagr,
        'var_modello': vm, 'cvar_modello': cm,
        'sd_pesata': float(sum(d['peso'] / 100 * d['sd'] for d in out['dettaglio'])),
        'da': f"{prezzi.index[0]:%m/%Y}", 'a': f"{prezzi.index[-1]:%d/%m/%Y}",
        'giorni': int(len(r)),
    })
    return out


def cono(v0, mu, sd, anni):
    """Cono di Ibbotson: i percentili del valore del portafoglio anno per anno,
    partendo dal valore di oggi. Nessuna simulazione — a orizzonte t il valore e'
    lognormale in forma chiusa e i percentili sono esatti.
    La riga `cvar` e' il VaR condizionale: non il 5° percentile, ma la MEDIA di
    tutti i casi che stanno sotto di esso, cioe' quanto resta quando le cose
    vanno male sul serio.  → (anni, {percentile: valori})"""
    m, s = _lognormale(mu, sd)
    t = np.arange(int(max(1, anni)) + 1, dtype=float)
    rad = np.sqrt(t)
    q = {p: v0 * np.exp(m * t + z * s * rad) for p, z in _Z.items()}
    atteso = v0 * np.exp(m * t + (s ** 2) * t / 2)
    q['cvar'] = atteso * np.array([_phi(_Z[5] - s * x) for x in rad]) / _ALFA
    return t, q


def nomi_da(n_lui, n_lei, n_figlio):
    """Nomi ripuliti, con i default quando il campo e' vuoto."""
    grezzi = {'lui': n_lui, 'lei': n_lei, 'figlio': n_figlio}
    return {k: (str(v).strip() if v and str(v).strip() else NOMI_DEFAULT[k])
            for k, v in grezzi.items()}


def righe_da(grezzi, quanti, campi, nome_base, primo=1):
    """Le persone in più dai campi della pagina: lista di dict nome + chiavi di
    ``campi``. Un campo numerico vuoto prende il suo default."""
    per = 1 + len(campi)
    out = []
    for i in range(int(quanti or 0)):
        r = grezzi[i * per:(i + 1) * per]
        if len(r) < per:
            break
        c = {'nome': (str(r[0]).strip() if r[0] and str(r[0]).strip()
                      else f'{nome_base} {i + primo}')}
        for (k, _, dflt, _, _), v in zip(campi, r[1:]):
            c[k] = float(dflt if v is None else v)
        out.append(c)
    return out


def conviventi_da(grezzi, quanti):
    """Gli altri conviventi dai campi della pagina (nome/eta/spesa/contr/fino)."""
    return righe_da(grezzi, quanti or 1, CAMPI_CONVIVENTE, 'Persona')


def saldo_conviventi(p):
    """Contributi meno spese degli altri conviventi oggi (€/anno), per il risparmio
    implicito. Chi ha già superato l'età «fino» non conta."""
    return (sum(c['contr'] - c['spesa'] for c in p.get('_conviventi', [])
                if c['eta'] < c['fino'])
            - sum(f['spesa'] for f in p.get('_figli', []) if f['eta'] < f['auto'])
            - (p.get('spesa_figlio', 0) if p.get('eta_figlio', 0) < p.get('eta_indip_figlio', 0)
               else 0))


def _dettaglio_persone(righe, col, comuni=None):
    """« (Lui 300.000 €, Lei 100.000 €)» per la relazione; vuoto se c'e' una voce sola
    o le altre sono a zero."""
    voci = [(n, r[col]) for r in (righe or []) for n in [r[0]] if r[col]]
    if len(voci) < 2:
        return ''
    return ' (' + ', '.join((comuni if n == 'comuni' and comuni else n) + ' ' + _eur(v)
                            for n, v in voci) + ')'


def totali_persone(p, comp):
    """Patrimonio, costo di carico e spese degli adulti come totali del nucleo, dai
    campi per persona (solo chi è presente). Il dettaglio resta in p['_dett'] per la
    relazione. La spesa del primo figlio resta a parte (finisce all'autonomia)."""
    nomi = p['_nomi']
    persone = [(nomi['lui'], p['patrimonio'], p['carico'])]
    if 'lei' in comp:
        persone.append((nomi['lei'], p['patr_lei'], p['carico_lei']))
    if 'figlio' in comp:
        persone.append((nomi['figlio'], p['patr_figlio'], p['carico_figlio']))
        persone += [(f['nome'], f['patr'], f['carico']) for f in p.get('_figli', [])]
    else:
        p['spesa_figlio'] = 0.0
    # Altri a carico: il loro patrimonio entra nel patrimonio comune.
    persone += [(c['nome'], c['patr'], c['carico']) for c in p.get('_conviventi', [])]
    spese = [('comuni', p['spesa']), (nomi['lui'], p['spesa_lui'])]
    if 'lei' in comp:
        spese.append((nomi['lei'], p['spesa_lei']))
    # In pensione le spese di lavoro escono e restano solo queste: vuoto = 0.
    def _o(v, d):
        return v or 0.0
    spese_pens = [('comuni', _o(p.get('spesa_pens_comune'), p['spesa'])),
                  (nomi['lui'], _o(p.get('spesa_pens_lui'), p['spesa_lui']))]
    if 'lei' in comp:
        spese_pens.append((nomi['lei'], _o(p.get('spesa_pens_lei'), p['spesa_lei'])))
    p['_dett'] = {'patrimonio': persone, 'spese': spese, 'spese_pens': spese_pens}
    p['spesa_comune'] = p['spesa']
    # Costo di carico vuoto (o 0) = uguale al patrimonio: nessuna plusvalenza oggi.
    p['_carico_inserito'] = any((x[2] or 0) > 0 for x in persone if (x[1] or 0) > 0)
    persone = [(n, pa, c if (c or 0) > 0 else pa) for n, pa, c in persone]
    p['_dett']['patrimonio'] = persone
    p['patrimonio'] = float(sum((x[1] or 0) for x in persone))
    p['carico'] = float(sum((x[2] or 0) for x in persone))
    p['spesa'] = float(sum(x[1] for x in spese))
    p['spesa_ridotta'] = float(sum(x[1] for x in spese_pens))
    return p


def testo(modello, nomi):
    """Sostituisce {lui} {lei} {figlio} in un'etichetta."""
    return modello.format(**nomi) if modello else modello


def scenari_applicabili(comp, nomi):
    """Gli scenari che hanno senso per questa composizione.
    Senza coniuge non esistono premorienza di lei ne' reversibilita'; senza figlio
    non esiste il "dopo di noi". Quando l'adulto e' uno solo, la sua premorienza
    E' gia' il caso in cui il nucleo non c'e' piu'."""
    ha_lei, ha_figlio = 'lei' in comp, 'figlio' in comp
    s = [('base', 'Base — si lavora fino alle età indicate')]
    if ha_lei:
        s += [('morte_lui', f'Premorienza di {nomi["lui"]}'),
              ('morte_lei', f'Premorienza di {nomi["lei"]}'),
              ('morte_entrambi', 'Premorienza di entrambi')]
    else:
        s += [('morte_lui', f'Premorienza di {nomi["lui"]}')]
    s += [('invalidita_lui', f'Invalidità di {nomi["lui"]}')]
    if ha_lei:
        s += [('invalidita_lei', f'Invalidità di {nomi["lei"]}'),
              ('invalidita_entrambi', 'Invalidità di entrambi')]
    if ha_figlio:
        s += [('invalidita_figlio', f'Invalidità di {nomi["figlio"]}')]
    return s


def etichetta_scenario(scenario, comp, nomi):
    for v, lbl in scenari_applicabili(comp, nomi):
        if v == scenario:
            return lbl
    return scenario


# ─────────────────────────────────────────────────────────────────────────────
# Flussi annui (in euro di oggi): reddito e spesa anno per anno
# ─────────────────────────────────────────────────────────────────────────────
def _reddito_persona(eta, p, chi, morto_da=None, invalido_da=None):
    """Reddito annuo di una persona per ogni anno, in euro di oggi.
    `eta` e' il vettore delle sue eta'; `morto_da`/`invalido_da` sono indici di anno
    (None = non accade). Chi muore smette di percepire: la reversibilita' la somma
    il chiamante al coniuge superstite."""
    reddito  = np.where(eta < p[f'stop_{chi}'], p[f'reddito_{chi}'], 0.0)
    # Orario ridotto: vale solo finche' si lavora.
    ridotto  = (eta >= p[f'pt_eta_{chi}']) & (eta < p[f'stop_{chi}'])
    reddito  = np.where(ridotto, reddito * (1 - p[f'pt_rid_{chi}'] / 100), reddito)
    pensione = np.where(eta >= p[f'eta_pens_{chi}'], p[f'pens_{chi}'], 0.0)

    anni = np.arange(len(eta))
    if invalido_da is not None:
        # Il lavoro finisce, la pensione di vecchiaia matura lo stesso e nel
        # frattempo interviene quella di invalidita'.
        colpito  = anni >= invalido_da
        reddito  = np.where(colpito, 0.0, reddito)
        pensione = np.where(colpito, pensione + p['pens_inv'], pensione)
    if morto_da is not None:
        morto    = anni >= morto_da
        reddito  = np.where(morto, 0.0, reddito)
        pensione = np.where(morto, 0.0, pensione)
    return reddito + pensione


def _reversibilita(eta, p, chi, morto_da):
    """Quota di reversibilita' che il superstite incassa. Decorre dalla morte, ma
    non prima dell'eta' in cui il defunto sarebbe andato in pensione."""
    anni = np.arange(len(eta))
    attiva = (anni >= morto_da) & (eta >= p[f'eta_pens_{chi}'])
    return np.where(attiva, p[f'pens_{chi}'] * p['reversibilita'] / 100, 0.0)


def profilo(p, scenario, comp):
    """Costruisce i flussi annui reali dello scenario per questa composizione.
    → dict: anni, reddito[], spesa[], note[]"""
    ha_lei, ha_figlio = 'lei' in comp, 'figlio' in comp
    ev = int(max(0, p['anno_evento']))
    note = []

    morto_lui = ev if scenario in ('morte_lui', 'morte_entrambi') else None
    morto_lei = ev if (ha_lei and scenario in ('morte_lei', 'morte_entrambi')) else None
    inv_lui   = ev if scenario in ('invalidita_lui', 'invalidita_entrambi') else None
    inv_lei   = ev if (ha_lei and scenario in ('invalidita_lei', 'invalidita_entrambi')) else None
    # Con un adulto solo, la sua premorienza e' gia' la fine del nucleo.
    tutti_morti = (morto_lui is not None) and (morto_lei is not None or not ha_lei)

    # ── Orizzonte ───────────────────────────────────────────────────────────
    T = int(p['orizzonte'] - p['eta_lui'])
    if ha_lei:
        T = int(max(T, p['orizzonte'] - p['eta_lei']))
    if scenario == 'invalidita_figlio':
        T = int(max(T, p['orizzonte_figlio'] - p['eta_figlio']))
    if tutti_morti:
        # Da li' il capitale serve al figlio fino alla sua autonomia; se figli non
        # ce ne sono, si misura subito quanto resta agli eredi.
        T = int(max(ev, p['eta_indip_figlio'] - p['eta_figlio'],
                    *[f['auto'] - f['eta'] for f in p.get('_figli', [])])) if ha_figlio else max(ev, 1)
    T = max(T, 1)

    anni    = np.arange(T)
    eta_lui = p['eta_lui'] + anni
    eta_lei = p['eta_lei'] + anni

    # ── Redditi ─────────────────────────────────────────────────────────────
    reddito = _reddito_persona(eta_lui, p, 'lui', morto_lui, inv_lui)
    if ha_lei:
        reddito = reddito + _reddito_persona(eta_lei, p, 'lei', morto_lei, inv_lei)
        if morto_lui is not None and morto_lei is None:
            reddito = reddito + _reversibilita(eta_lui, p, 'lui', ev)
            note.append(f"{p['_nomi']['lei']} incassa il {p['reversibilita']:.0f}% della "
                        f"pensione di {p['_nomi']['lui']} dalla decorrenza "
                        f"({p['eta_pens_lui']:.0f} anni).")
        if morto_lei is not None and morto_lui is None:
            reddito = reddito + _reversibilita(eta_lei, p, 'lei', ev)
            note.append(f"{p['_nomi']['lui']} incassa il {p['reversibilita']:.0f}% della "
                        f"pensione di {p['_nomi']['lei']} dalla decorrenza "
                        f"({p['eta_pens_lei']:.0f} anni).")

    # Orario ridotto dichiarato ma finestra vuota: la riduzione non puo' agire e
    # senza avviso sembrerebbe applicata. Capita col default, che fa partire il
    # part time alla stessa eta' in cui si smette di lavorare.
    for k in (['lui', 'lei'] if ha_lei else ['lui']):
        if p[f'pt_rid_{k}'] > 0 and p[f'pt_eta_{k}'] >= p[f'stop_{k}']:
            note.append(f"La riduzione d’orario di {p['_nomi'][k]} "
                        f"({p[f'pt_rid_{k}']:.0f}%) non ha effetto: l’orario ridotto "
                        f"partirebbe a {p[f'pt_eta_{k}']:.0f} anni, quando ha già "
                        f"smesso di lavorare ({p[f'stop_{k}']:.0f} anni).")

    # ── Spesa ───────────────────────────────────────────────────────────────
    # Spese di lavoro fino alla pensione, poi le spese in pensione: cambiano quando
    # e' in pensione l'ultimo degli adulti (scelta dell'utente: la decorrenza della
    # pensione, non l'uscita dal lavoro, da' piu' controllo).
    uscite = [p['stop_lui'] - p['eta_lui']]
    if ha_lei:
        uscite.append(p['stop_lei'] - p['eta_lei'])
    pensioni_da = [p['eta_pens_lui'] - p['eta_lui']]
    if ha_lei:
        pensioni_da.append(p['eta_pens_lei'] - p['eta_lei'])
    spesa = np.where(anni >= max(pensioni_da), p['spesa_ridotta'], p['spesa']).astype(float)

    if tutti_morti:
        reddito = np.where(anni >= ev, 0.0, reddito)
        if ha_figlio:
            spesa = np.where(anni >= ev, p.get('spesa_comune', p['spesa']) * p['fatt_figlio'] / 100, spesa)
            note.append(f"Dopo l’evento resta la sola spesa di {p['_nomi']['figlio']} "
                        f"({p['fatt_figlio']:.0f}% delle spese comuni, più le sue) fino ai "
                        f"{p['eta_indip_figlio']:.0f} anni; lì si misura quanto resta.")
        else:
            spesa = np.where(anni >= ev, 0.0, spesa)
            note.append('Nessun superstite a carico: si misura quanto resta agli eredi '
                        'al momento dell’evento.')
    elif scenario in ('morte_lui', 'morte_lei'):
        spesa = np.where(anni >= ev, spesa * p['fatt_superstite'] / 100, spesa)
        note.append(f"La spesa scende al {p['fatt_superstite']:.0f}% dall’anno dell’evento.")

    if scenario in ('invalidita_lui', 'invalidita_lei'):
        spesa = np.where(anni >= ev, spesa + p['costo_disab'], spesa)
    if scenario == 'invalidita_entrambi':
        spesa = np.where(anni >= ev, spesa + 2 * p['costo_disab'], spesa)
    if scenario == 'invalidita_figlio':
        spesa = spesa + p['costo_disab_figlio']
        # "Dopo di noi": quando gli adulti mancano cadono redditi e pensioni e
        # resta il solo figlio, che il capitale deve mantenere da solo.
        orfano = eta_lui >= p['eta_decesso']
        if ha_lei:
            orfano = orfano & (eta_lei >= p['eta_decesso'])
        reddito = np.where(orfano, 0.0, reddito)
        spesa   = np.where(orfano, p.get('spesa_comune', p['spesa']) * p['fatt_figlio'] / 100
                           + p['costo_disab_figlio'], spesa)
        note.append(f"Dai {p['eta_decesso']:.0f} anni degli adulti il capitale sostiene "
                    f"{p['_nomi']['figlio']} da solo, fino ai suoi "
                    f"{p['orizzonte_figlio']:.0f}.")

    # ── Altri conviventi ────────────────────────────────────────────────────
    # Spesa in più e contributo valgono fino all'eta' «fino» di ciascuno e finche'
    # c'e' almeno uno degli adulti: dopo, il capitale sostiene solo il figlio.
    vivi = np.ones(T, dtype=bool)
    if tutti_morti:
        vivi = anni < ev
    if scenario == 'invalidita_figlio':
        vivi = ~orfano
    for c in p.get('_conviventi', []):
        conta = vivi & ((c['eta'] + anni) < c['fino'])
        spesa = spesa + np.where(conta, c['spesa'], 0.0)
        reddito = reddito + np.where(conta, c['contr'], 0.0)
    # Figli oltre al primo: la loro spesa vale fino all'autonomia, anche se gli
    # adulti mancano (il capitale li mantiene).
    for f in p.get('_figli', []):
        spesa = spesa + np.where((f['eta'] + anni) < f['auto'], f['spesa'], 0.0)
    # Spese previste per il primo figlio: fino all'autonomia; se e' disabile
    # (scenario invalidita_figlio) non diventa autonomo e restano per sempre.
    if ha_figlio and p.get('spesa_figlio'):
        if scenario == 'invalidita_figlio':
            spesa = spesa + p['spesa_figlio']
        else:
            spesa = spesa + np.where((p['eta_figlio'] + anni) < p['eta_indip_figlio'],
                                     p['spesa_figlio'], 0.0)
    if p.get('_figli') and tutti_morti:
        note.append('Dopo l’evento il capitale mantiene anche ' + ', '.join(
            f"{f['nome']} (fino ai {f['auto']:.0f} anni)" for f in p['_figli']) + '.')

    # L'anno in cui il portafoglio passa alla fase di decumulo e' lo stesso in cui
    # parte la spesa ridotta: una data sola, cosi' le due cose non possono
    # disallinearsi, e se l'utente sposta l'uscita dal lavoro si spostano insieme.
    anno_pens = int(np.clip(int(max(uscite)), 0, T))

    return {'anni': T, 'reddito': reddito, 'spesa': spesa, 'note': note,
            'anno_pens': anno_pens}


# ─────────────────────────────────────────────────────────────────────────────
# Monte Carlo
# ─────────────────────────────────────────────────────────────────────────────
def _rendimenti(p, n, T, seme, anno_pens=None):
    """Matrice (T, n) di rendimenti nominali lognormali, calibrati perche' media e
    deviazione standard ARITMETICHE siano quelle impostate. Lognormale e non
    normale: un rendimento normale puo' scendere sotto -100% e il patrimonio
    diventerebbe negativo.

    Due fasi, non una: fino ad `anno_pens` valgono rendimento e volatilita'
    dell'accumulo, da li' in poi quelli del decumulo. Chi vive di prelievi sposta
    il capitale su un portafoglio piu' prudente, e un tasso solo per mezzo secolo
    non descrive nessuna delle due fasi. La taratura e' la stessa di prima, fatta
    anno per anno invece che una volta sola."""
    mu = np.full(T, p['rendimento'] / 100, dtype=float)
    sd = np.full(T, p['volatilita'] / 100, dtype=float)
    if anno_pens is not None:
        k = int(np.clip(anno_pens, 0, T))
        mu[k:] = p['rendimento_pens'] / 100
        sd[k:] = p['volatilita_pens'] / 100
    return _lognormali(mu, sd, _normali(n, T, seme))


def _normali(n, T, seme):
    return np.random.default_rng(seme).standard_normal((T, n))


def _lognormali(mu, sd, Z):
    """Rendimenti lognormali con media e deviazione standard aritmetiche mu, sd
    (scalari o vettori di lunghezza T) dalle normali standard Z (T, n)."""
    T = Z.shape[0]
    mu = np.broadcast_to(np.asarray(mu, dtype=float), (T,))
    sd = np.broadcast_to(np.asarray(sd, dtype=float), (T,))
    var_log = np.log1p((sd ** 2) / ((1 + mu) ** 2))
    return np.exp((np.log1p(mu) - var_log / 2)[:, None] + np.sqrt(var_log)[:, None] * Z) - 1.0


def rendimento_risparmio(dest):
    """(mu, sd, misurato) annui del profilo in cui si investe il risparmio: misurati
    con `statistiche` sui due strumenti standard (cache 12 ore), altrimenti il
    ripiego. Per «fermo» e «deposito» non serve: li gestisce `simula`."""
    if dest not in _RISP_RIPIEGO:
        return 0.0, 0.0, True
    c = _RISP_CACHE.get(dest)
    if c and time.time() - c[0] < _MERC_TTL:
        return c[1], c[2], c[3]
    try:
        st = statistiche(composizione(dest, None, None))
    except Exception as e:
        print(f'[pianificazione] profilo del risparmio {dest} non misurato: {e}')
        st = {'ok': False}
    if st.get('ok'):
        val = (time.time(), float(st['mu']), float(st['sd']), True)
    else:
        val = (time.time() - _MERC_TTL + _MERC_ERR_TTL, *_RISP_RIPIEGO[dest], False)
    _RISP_CACHE[dest] = val
    return val[1], val[2], val[3]


def _dest_pens(p):
    """Dove va il risparmio dall'uscita dal lavoro: vuoto = come mentre si lavora."""
    return p.get('dest_risp_pens') or p.get('dest_risp') or 'fermo'


def _risp_fasi(p, T, k):
    """Il risparmio anno per anno, in due fasi come il patrimonio (cambio all'anno k,
    l'uscita dal lavoro). → (investito[T], mu[T], sd[T], tasso del conto[T])."""
    tau = p['tassa'] / 100
    inv, mu, sd, dep = np.zeros(T, bool), np.zeros(T), np.zeros(T), np.zeros(T)
    d1 = p.get('dest_risp') or 'fermo'
    d2 = _dest_pens(p)
    for d, sl in ((d1, slice(0, k)), (d2, slice(k, T))):
        if d in _RISP_RIPIEGO:
            inv[sl] = True
            if d == d1:
                mu[sl], sd[sl] = p.get('_mu_risp', 0.0), p.get('_sd_risp', 0.0)
            elif '_mu_risp_pens' in p:
                mu[sl], sd[sl] = p['_mu_risp_pens'], p['_sd_risp_pens']
            else:
                mu[sl], sd[sl] = rendimento_risparmio(d)[:2]
        elif d == 'deposito':
            dep[sl] = float(p.get('rend_liq', 0)) / 100 * (1 - tau)
    return inv, mu, sd, dep


def _risp_disinveste(S, SB, tau):
    """Il risparmio esce dai titoli (profilo → conto): si paga l'imposta sulla
    plusvalenza e il nuovo costo è il valore netto."""
    S = S - tau * np.maximum(S - SB, 0.0)
    return S, S.copy()


def _preleva(V, C, netto, tau):
    """Vende da un salvadanaio (valore V, costo di carico C) quanto serve per avere
    `netto` dopo l'imposta sulla plusvalenza. → (V, C, netto ancora mancante)."""
    attivo = V > 0
    g = np.zeros_like(V)
    np.divide(V - C, V, out=g, where=attivo)
    g = np.clip(g, 0.0, 1.0)                  # in perdita non si paga imposta
    lordo = netto / (1 - g * tau)
    venduto = np.minimum(lordo, np.maximum(V, 0.0))
    quota_c = np.zeros_like(V)
    np.divide(venduto * C, V, out=quota_c, where=attivo)
    return (np.maximum(V - venduto, 0.0), np.maximum(C - quota_c, 0.0),
            np.maximum(netto - venduto * (1 - g * tau), 0.0))


def simula(p, prof, n=None, seme=SEME):
    """Esegue la simulazione. → dict con traccia (euro di oggi), successo, ecc."""
    T = prof['anni']
    n = int(n or p['simulazioni'])
    infl  = p['inflazione'] / 100
    tau   = p['tassa'] / 100
    bollo = p['bollo'] / 100
    Z = _normali(n, T, seme)
    mu = np.full(T, p['rendimento'] / 100)
    sd = np.full(T, p['volatilita'] / 100)
    if prof.get('anno_pens') is not None:
        k = int(np.clip(prof['anno_pens'], 0, T))
        mu[k:] = p['rendimento_pens'] / 100
        sd[k:] = p['volatilita_pens'] / 100
    R = _lognormali(mu, sd, Z)

    W = np.full(n, float(p['patrimonio']))
    B = np.full(n, float(p['carico']))
    # Il risparmio dell'anno va in un salvadanaio a parte (S, costo di carico SB),
    # che non si mescola col patrimonio e copre per primo i disavanzi. Fermo non
    # rende nulla; il conto deposito rende rend_liq netto; un profilo rende come i
    # suoi strumenti, con le STESSE estrazioni del patrimonio (Z): sono le stesse
    # due classi di attivo, e due sorteggi indipendenti si compenserebbero a vicenda.
    # Due fasi come il patrimonio: dall'uscita dal lavoro può cambiare destinazione.
    kr = int(np.clip(prof['anno_pens'] if prof.get('anno_pens') is not None else T, 0, T))
    inv, mu_s, sd_s, dep = _risp_fasi(p, T, kr)
    S = np.zeros(n)
    SB = np.zeros(n)
    RS = np.where(inv[:, None], _lognormali(mu_s, sd_s, Z), dep[:, None])
    fallito = np.zeros(n, dtype=bool)
    traccia = np.zeros((T + 1, n))
    traccia[0] = W
    anno_ko = np.full(n, -1)

    for t in range(T):
        fatt   = (1 + infl) ** (t + 1)
        flusso = float(prof['reddito'][t] - prof['spesa'][t]) * fatt
        if 0 < t == kr and inv[t - 1] and not inv[t]:
            S, SB = _risp_disinveste(S, SB, tau)

        # Il risparmio dell'anno entra a fine anno: lo stipendio non rende mentre
        # lo si guadagna. Le spese scoperte si prelevano invece a inizio anno.
        if flusso < 0:
            S, SB, manca = _preleva(S, SB, np.full(n, -flusso), tau)
            W, B, manca = _preleva(W, B, manca, tau)
            ko = manca > 1e-6
            anno_ko = np.where(ko & ~fallito, t, anno_ko)
            fallito |= ko

        W = W * (1 + R[t])
        W = W * (1 - bollo)
        W = np.where(fallito, 0.0, np.maximum(W, 0.0))
        S = S * (1 + RS[t])
        if inv[t]:
            S = S * (1 - bollo)               # dossier titoli: stesso bollo del patrimonio
        else:
            SB = S                            # interessi gia' tassati: nessuna plusvalenza
        if flusso > 0:
            S = S + flusso
            SB = SB + flusso
        S = np.where(fallito, 0.0, np.maximum(S, 0.0))
        traccia[t + 1] = W + S

    deflat = (1 + infl) ** np.arange(T + 1)
    traccia_reale = traccia / deflat[:, None]
    finale_reale  = traccia_reale[-1]
    successo = (~fallito) & (finale_reale >= p['eredita'])
    return {
        'T': T,
        'traccia': traccia_reale,
        'successo': successo,
        'prob': float(successo.mean() * 100),
        'fallito': fallito,
        'anno_ko': anno_ko,
        'finale': finale_reale,
    }


def percorso(p, prof, con_flussi=True):
    """Il piano rifatto a mano, anno per anno, col rendimento MEDIO di ogni fase e
    nessuna oscillazione: e' il conto che si farebbe con la calcolatrice
    (100.000 € al 2,7% per 40 anni = 100.000 × 1,027^40). Stesse regole di
    `simula` — due fasi di rendimento, bollo, salvadanaio del risparmio che copre
    per primo i disavanzi, imposte sulla plusvalenza dei prelievi — ma un solo
    percorso, in euro correnti. Serve a spiegare, non a decidere: il rischio lo
    misura la simulazione.  → dict di serie annue e totali"""
    T = prof['anni']
    infl, tau, bollo = p['inflazione'] / 100, p['tassa'] / 100, p['bollo'] / 100
    k = int(np.clip(prof.get('anno_pens') if prof.get('anno_pens') is not None else T, 0, T))
    mu = np.full(T, p['rendimento'] / 100)
    mu[k:] = p['rendimento_pens'] / 100
    inv, mu_s, _, dep = _risp_fasi(p, T, k)
    r_s = np.where(inv, mu_s, dep)

    # Costo di carico non inserito: totali_persone lo ha già posto uguale al patrimonio.
    carico = float(p['carico']) if p['carico'] > 0 else float(p['patrimonio'])
    W, B = np.array([float(p['patrimonio'])]), np.array([carico])
    S, SB = np.zeros(1), np.zeros(1)
    W_ = np.zeros(T + 1); S_ = np.zeros(T + 1)
    W_[0] = W[0]
    ent, usc, riv, bol, scop = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    versato = prelevato = bollo_pag = tasse_prel = 0.0
    ko = None
    for t in range(T):
        fi = (1 + infl) ** (t + 1)
        if con_flussi:
            ent[t], usc[t] = float(prof['reddito'][t]) * fi, float(prof['spesa'][t]) * fi
        flusso = ent[t] - usc[t]
        if 0 < t == k and inv[t - 1] and not inv[t]:
            prima = float(S[0])
            S, SB = _risp_disinveste(S, SB, tau)
            tasse_prel += prima - float(S[0])
        if flusso < 0:   # il risparmio (flusso > 0) entra a fine anno, più sotto
            prima = float(W[0] + S[0])
            S, SB, manca = _preleva(S, SB, np.array([-flusso]), tau)
            W, B, manca = _preleva(W, B, manca, tau)
            preso = prima - float(W[0] + S[0])
            prelevato += -flusso - float(manca[0])
            scop[t] = float(manca[0])
            tasse_prel += max(0.0, preso - (-flusso - float(manca[0])))
            if manca[0] > 1e-6 and ko is None:
                ko = t
        dopo_flussi = float(W[0] + S[0])
        W = W * (1 + mu[t])
        b_t = float(W[0]) * bollo
        W = W * (1 - bollo)
        S = S * (1 + r_s[t])
        if inv[t]:
            b_t += float(S[0]) * bollo
            S = S * (1 - bollo)
        else:
            SB = S
        bollo_pag += b_t
        bol[t] = b_t
        riv[t] = float(W[0] + S[0]) + b_t - dopo_flussi
        if flusso > 0:
            S, SB = S + flusso, SB + flusso
            versato += flusso
        W_[t + 1], S_[t + 1] = W[0], S[0]
    plus = max(0.0, float(W[0] - B[0])) + max(0.0, float(S[0] - SB[0]))
    return {'T': T, 'k': k, 'mu': mu, 'r_s': float(r_s[0]) if T else 0.0,
            'r_s_pens': float(r_s[k]) if k < T else None, 'W': W_, 'S': S_,
            'finale': float(W[0] + S[0]), 'plus': plus, 'tasse_fine': tau * plus,
            'versato': versato, 'prelevato': prelevato, 'tasse_prel': tasse_prel,
            'bollo': bollo_pag, 'ko': ko, 'deflat': (1 + infl) ** T,
            'entrate': ent, 'uscite': usc, 'rivalutazione': riv, 'bollo_anno': bol,
            'scoperto': scop}


def scansione_uscita(p, comp, n=800, passo=1):
    """Per ogni possibile data di uscita dal lavoro calcola la probabilita' di
    successo. Con il coniuge: smettono entrambi / solo lui / solo lei. Da soli,
    una curva sola."""
    ha_lei = 'lei' in comp
    massimo = int(p['eta_pens_lui'] - p['eta_lui'])
    if ha_lei:
        massimo = int(max(massimo, p['eta_pens_lei'] - p['eta_lei']))
    massimo = max(massimo, 1)
    offsets = list(range(0, massimo + 1, max(1, int(passo))))
    quali = ['entrambi', 'lui', 'lei'] if ha_lei else ['solo']
    curve = {k: [] for k in quali}
    for off in offsets:
        for chi in quali:
            q = dict(p)
            if chi in ('entrambi', 'lui', 'solo'):
                q['stop_lui'] = p['eta_lui'] + off
            if chi in ('entrambi', 'lei'):
                q['stop_lei'] = p['eta_lei'] + off
            curve[chi].append(simula(q, profilo(q, 'base', comp), n=n)['prob'])
    return offsets, {k: np.array(v) for k, v in curve.items()}


def prima_uscita(offsets, probabilita, soglia):
    """Primo anno in cui la probabilita' raggiunge la soglia (None se mai)."""
    ok = np.where(probabilita >= soglia)[0]
    return offsets[ok[0]] if len(ok) else None


def limite(p, scenario, comp, soglia, applica, lo, hi, meglio_alto, n=700, giri=11):
    """Bisezione: fin dove puo' spostarsi un parametro prima che il piano scenda
    sotto la soglia. `applica(q, x)` scrive il valore x nei parametri.
    meglio_alto=True  → la probabilita' cresce con x (rendimento, patrimonio):
                        si cerca il valore MINIMO ancora accettabile.
    meglio_alto=False → la probabilita' cala con x (spesa): si cerca il MASSIMO.
    Ritorna None se il piano non regge la soglia nemmeno nel caso migliore."""
    def prob(x):
        q = dict(p)
        applica(q, x)
        return simula(q, profilo(q, scenario, comp), n=n)['prob']

    if meglio_alto:
        if prob(hi) < soglia:
            return None
        if prob(lo) >= soglia:
            return lo
        for _ in range(giri):
            m = (lo + hi) / 2
            if prob(m) >= soglia:
                hi = m
            else:
                lo = m
        return hi
    if prob(lo) < soglia:
        return None
    if prob(hi) >= soglia:
        return hi
    for _ in range(giri):
        m = (lo + hi) / 2
        if prob(m) >= soglia:
            lo = m
        else:
            hi = m
    return lo


def margini(p, scenario, comp, soglia):
    """I tre margini che contano: quanto puo' deludere il mercato, quanto puo'
    crescere la spesa, quanto patrimonio serve come minimo."""
    def _rend(q, x):
        # Se il mercato delude, delude in tutte e due le fasi: il rendimento del
        # decumulo scende degli stessi punti, altrimenti il margine misurerebbe
        # solo la meta' del piano.
        q['rendimento'] = x
        q['rendimento_pens'] = max(0.0, p['rendimento_pens'] - (p['rendimento'] - x))

    def _spesa(q, x):
        # La spesa ridotta segue in proporzione: il tenore di vita e' uno solo.
        k = x / p['spesa'] if p['spesa'] else 1
        q['spesa'], q['spesa_ridotta'] = x, p['spesa_ridotta'] * k

    def _patr(q, x):
        # Il costo di carico segue in proporzione: la plusvalenza latente resta quella.
        k = x / p['patrimonio'] if p['patrimonio'] else 1
        q['patrimonio'], q['carico'] = x, p['carico'] * k

    return {
        'rendimento': limite(p, scenario, comp, soglia, _rend, 0.0, p['rendimento'], True),
        'spesa':      limite(p, scenario, comp, soglia, _spesa, p['spesa'], p['spesa'] * 4, False),
        'patrimonio': limite(p, scenario, comp, soglia, _patr, 0.0, p['patrimonio'], True),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Formattazione
# ─────────────────────────────────────────────────────────────────────────────
def _eur(v):
    if v is None or not np.isfinite(v):
        return '—'
    return f"{v:,.0f}".replace(',', '.') + ' €'


def _card(titolo, valore, nota='', colore=BLU):
    return html.Div([
        html.Div(titolo, style={'fontSize': '10px', 'color': '#666', 'fontWeight': '700',
                                'textTransform': 'uppercase', 'letterSpacing': '0.04em'}),
        html.Div(valore, style={'fontSize': '24px', 'fontWeight': '700', 'color': colore,
                                'lineHeight': '1.2', 'margin': '4px 0 2px'}),
        html.Div(nota, style={'fontSize': '11px', 'color': '#666'}),
    ], style={'flex': '1 1 170px', 'minWidth': '160px', 'padding': '12px 14px',
              'background': '#f8fafd', 'border': '1px solid #e8edf5', 'borderRadius': '10px'})


def _titolo(t, sottotitolo='', margine='18px'):
    return html.Div([
        html.Div(t, style={'fontSize': '13px', 'fontWeight': '700', 'color': BLU}),
        html.Div(sottotitolo, style={'fontSize': '11px', 'color': '#666'}) if sottotitolo else None,
    ], style={'marginTop': margine, 'marginBottom': '5px'})


def _pct_it(x, dec=1):
    return f"{x * 100:.{dec}f}%".replace('.', ',')


def _blocco_percorso(p, prof, mercato, nomi):
    """«Il patrimonio passo per passo»: il conto fatto a mano, che si allunga di una
    riga per ogni dato inserito. Parte dal solo patrimonio; il risparmio, le spese
    e le pensioni compaiono appena hanno un valore. Rendimento medio e nessuna
    oscillazione, cosi' ogni numero si rifa' con la calcolatrice."""
    solo = percorso(p, prof, con_flussi=False)
    tutto = percorso(p, prof, con_flussi=True)
    T, k = solo['T'], solo['k']
    eta0 = p['eta_lui']
    v0 = float(p['patrimonio'])
    ha_flussi = tutto['versato'] > 0 or tutto['prelevato'] > 0 or tutto['ko'] is not None
    if v0 <= 0 and not ha_flussi:
        return html.Div([
            _titolo('Il patrimonio passo per passo',
                    'Inserisci il patrimonio di oggi: qui comparirà il grafico.', margine='0'),
        ]), html.Div()

    mercato = mercato or {}
    nome_acc = (f"profilo {NOME_PROFILO.get(mercato.get('profilo'), '')}"
                if mercato.get('applicato') else 'rendimento a piacere')
    dec = mercato.get('decumulo') or {}
    nome_dec = f"profilo {dec['nome']}" if dec.get('nome') else 'rendimento a piacere'
    r1, r2 = p['rendimento'] / 100, p['rendimento_pens'] / 100

    righe = []          # (testo, valore, stile)
    def riga(testo, valore, tipo=''):
        righe.append((testo, valore, tipo))

    riga(f'Patrimonio di oggi, a {eta0:.0f} anni', _eur(v0))
    if v0 > 0:
        c0 = float(p['carico'])
        if not p.get('_carico_inserito', p['carico'] > 0):
            riga('Costo di carico: non inserito, si considera uguale al patrimonio '
                 '(nessun guadagno accumulato finora)', _eur(c0), 'oggi')
        else:
            riga('Costo di carico (quanto è stato investito)', _eur(c0), 'oggi')
            g = v0 - c0
            riga('Guadagno in conto capitale già accumulato' if g >= 0
                 else 'Perdita in conto capitale accumulata',
                 ('+ ' if g >= 0 else '− ') + _eur(abs(g)), 'piu' if g >= 0 else 'meno')
    lordo = v0
    if abs(r1 - r2) < 1e-12 and nome_acc == nome_dec:
        k = T                       # una fase sola: una riga sola
    if k > 0:
        lordo = v0 * (1 + r1) ** min(k, T)
        riga(f'Cresce al {_pct_it(r1, 2)} l’anno per {min(k, T)} anni, fino ai {eta0 + min(k, T):.0f} '
             f'anni ({nome_acc}): {_eur(v0)} × ' + f'{1 + r1:.4f}'.replace('.', ',') + f'^{min(k, T)}',
             _eur(lordo))
    if k < T:
        prima = lordo
        lordo = prima * (1 + r2) ** (T - k)
        fase = 'poi' if k > 0 else 'Cresce'
        riga(f'{fase} al {_pct_it(r2, 2)} l’anno per {T - k} anni, fino ai {eta0 + T:.0f} anni '
             f'({nome_dec}{", dopo l’uscita dal lavoro" if k > 0 else ""}): '
             f'{_eur(prima)} × ' + f'{1 + r2:.4f}'.replace('.', ',') + f'^{T - k}', _eur(lordo))
    fin_solo = float(solo['W'][-1])
    if p['bollo'] > 0:
        riga(f"Imposta di bollo {_pct_it(p['bollo'] / 100, 2)} l’anno sul dossier",
             '− ' + _eur(lordo - fin_solo), 'meno')
    riga(f'Patrimonio a {eta0 + T:.0f} anni', _eur(fin_solo), 'tot')

    if ha_flussi:
        if tutto['versato'] > 0:
            def _dove(d, r):
                return {'fermo': 'non investito, non si rivaluta',
                        'deposito': f"su conto deposito al {_pct_it(r, 2)} netto"}.get(
                            d, f"investito nel profilo {NOME_PROFILO.get(d, '')} al {_pct_it(r, 2)}")
            d1, d2 = p.get('dest_risp') or 'fermo', _dest_pens(p)
            dove = _dove(d1, tutto['r_s'])
            if d2 != d1 and tutto.get('r_s_pens') is not None:
                dove += '; in pensione ' + _dove(d2, tutto['r_s_pens'])
            riga(f'Risparmio messo da parte negli anni ({dove})', '+ ' + _eur(tutto['versato']), 'piu')
        if tutto['prelevato'] > 0:
            riga('Spese non coperte da redditi e pensioni, prelevate dal capitale',
                 '− ' + _eur(tutto['prelevato']), 'meno')
        if tutto['tasse_prel'] > 0.5:
            riga('Imposte sulla plusvalenza dei titoli venduti',
                 '− ' + _eur(tutto['tasse_prel']), 'meno')
        diff = tutto['finale'] - fin_solo
        riga('Effetto complessivo (compresi i rendimenti persi o guadagnati su quelle somme)',
             ('+ ' if diff >= 0 else '− ') + _eur(abs(diff)), 'piu' if diff >= 0 else 'meno')
        riga(f'Capitale a {eta0 + T:.0f} anni', _eur(tutto['finale']), 'tot')
    fin = tutto['finale']
    if tutto['ko'] is not None:
        riga(f"Il capitale finisce a {eta0 + tutto['ko'] + 1:.0f} anni: le spese superano "
             'redditi, pensioni e patrimonio', '0 €', 'meno')
    netto = fin
    if tutto['tasse_fine'] > 0.5:
        netto = fin - tutto['tasse_fine']
        riga(f"Se si vendesse tutto: imposta {p['tassa']:.0f}% sulla plusvalenza di "
             f"{_eur(tutto['plus'])} (valore finale meno costo di carico e risparmi versati)",
             '− ' + _eur(tutto['tasse_fine']), 'meno')
        riga('Netto incassato', _eur(netto), 'tot')
    if p['inflazione'] > 0:
        riga(f"In euro di oggi (inflazione {_pct_it(p['inflazione'] / 100)} per {T} anni: "
             "÷ " + f"{tutto['deflat']:.3f}".replace('.', ',') + ')', _eur(netto / tutto['deflat']), 'oggi')

    col = {'meno': ROSSO, 'piu': VERDE, 'oggi': '#555'}
    tr = []
    for testo, valore, tipo in righe:
        st = {'padding': '6px 10px', 'fontSize': '12px', 'borderBottom': '1px solid #f0f3f8'}
        if tipo == 'tot':
            st.update({'fontWeight': '700', 'borderTop': '1px solid #c9d3e3', 'background': '#f8fafd'})
        tr.append(html.Tr([
            html.Td(testo, style=st),
            html.Td(valore, style={**st, 'textAlign': 'right', 'whiteSpace': 'nowrap',
                                   'color': col.get(tipo, BLU if tipo == 'tot' else '#222')}),
        ]))
    tabella = html.Table(html.Tbody(tr), style={'width': '100%', 'borderCollapse': 'collapse',
                                                'fontFamily': 'Inter, sans-serif'})

    eta = eta0 + np.arange(T + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eta, y=solo['W'], name='Solo il patrimonio di oggi',
                             line={'color': BLU, 'width': 2.5},
                             hovertemplate='%{x:.0f} anni: %{y:,.0f} €<extra></extra>'))
    if ha_flussi:
        fig.add_trace(go.Scatter(x=eta, y=tutto['W'] + tutto['S'],
                                 name='Con risparmio, spese e pensioni',
                                 line={'color': VERDE, 'width': 2.5},
                                 hovertemplate='%{x:.0f} anni: %{y:,.0f} €<extra></extra>'))
    defl = (1 + p['inflazione'] / 100) ** np.arange(T + 1)
    fig.add_trace(go.Scatter(x=eta, y=(tutto['W'] + tutto['S']) / defl, name='Lo stesso, in euro di oggi',
                             line={'color': '#888', 'width': 1.5, 'dash': 'dot'},
                             hovertemplate='%{x:.0f} anni: %{y:,.0f} € di oggi<extra></extra>'))
    if 0 < k < T:
        cima = float(max(np.max(solo['W']), np.max(tutto['W'] + tutto['S'])))
        fig.add_trace(go.Scatter(x=[eta0 + k, eta0 + k], y=[0, cima], mode='lines',
                                 line={'color': '#bbb', 'width': 1, 'dash': 'dash'},
                                 name=f'Uscita dal lavoro ({eta0 + k:.0f} anni)', hoverinfo='skip'))
    fig.update_layout(
        margin={'l': 60, 'r': 20, 't': 10, 'b': 40}, height=320,
        plot_bgcolor='white', paper_bgcolor='white',
        font={'family': 'Inter, sans-serif', 'size': 11},
        legend={'orientation': 'h', 'yref': 'container', 'y': 1, 'yanchor': 'top', 'x': 0,
                'font': {'size': 10}},
        xaxis={'title': f"Età di {nomi['lui']}", 'gridcolor': '#eef2f7'},
        yaxis={'title': '€ correnti', 'gridcolor': '#eef2f7', 'tickformat': ',.0f',
               'rangemode': 'tozero'},
        hovermode='x unified')
    fig.update_layout(margin={'t': 50})

    # Proiezione anno per anno: dal capitale di inizio anno, più entrate, meno
    # spese, più rivalutazione, meno bollo e imposte sui titoli venduti.
    cap = tutto['W'] + tutto['S']
    imposte = (cap[:-1] + tutto['entrate'] - tutto['uscite'] + tutto['rivalutazione']
               - tutto['bollo_anno'] - cap[1:] + tutto['scoperto'])
    imposte[np.abs(imposte) < 0.5] = 0.0
    colonne = [('Età', None), ('Capitale a inizio anno', None),
               ('Redditi e pensioni', tutto['entrate']), ('Spese', tutto['uscite']),
               ('Rivalutazione', tutto['rivalutazione']), ('Bollo', tutto['bollo_anno']),
               ('Imposte sulle vendite', imposte), ('Spese non coperte', tutto['scoperto']),
               ('Capitale a fine anno', None)]
    # Le colonne sempre a zero non si mostrano: compaiono quando inserisci il dato.
    colonne = [(n, v) for n, v in colonne if v is None or np.any(np.abs(v) >= 0.5)]
    th = {'padding': '5px 8px', 'fontSize': '11px', 'fontWeight': '700', 'textAlign': 'right',
          'background': '#f1f5fb', 'position': 'sticky', 'top': 0, 'whiteSpace': 'nowrap'}
    td = {'padding': '4px 8px', 'fontSize': '11.5px', 'textAlign': 'right',
          'borderBottom': '1px solid #f0f3f8', 'whiteSpace': 'nowrap'}
    segno = {'Spese': ('− ', ROSSO), 'Bollo': ('− ', ROSSO), 'Imposte sulle vendite': ('− ', ROSSO),
             'Spese non coperte': ('', ROSSO),
             'Redditi e pensioni': ('+ ', VERDE), 'Rivalutazione': ('', None)}
    righe_anno = []
    for t in range(T):
        celle = []
        for n, v in colonne:
            if n == 'Età':
                celle.append(html.Td(f'{eta0 + t:.0f}', style={**td, 'textAlign': 'left'}))
            elif n == 'Capitale a inizio anno':
                celle.append(html.Td(_eur(cap[t]), style=td))
            elif n == 'Capitale a fine anno':
                celle.append(html.Td(_eur(cap[t + 1]), style={**td, 'fontWeight': '700', 'color': BLU}))
            else:
                x = float(v[t])
                pre, c = segno[n]
                if n == 'Rivalutazione':
                    pre, c = ('+ ', VERDE) if x >= 0 else ('− ', ROSSO)
                celle.append(html.Td((pre + _eur(abs(x))) if abs(x) >= 0.5 else '–',
                                     style={**td, 'color': c or '#222'}))
        righe_anno.append(html.Tr(celle))
    proiezione = html.Div(html.Table([
        html.Thead(html.Tr([html.Th(n, style={**th, 'textAlign': 'left' if n == 'Età' else 'right'})
                            for n, _ in colonne])),
        html.Tbody(righe_anno)],
        style={'width': '100%', 'borderCollapse': 'collapse', 'fontFamily': 'Inter, sans-serif'}),
        style={'maxHeight': '420px', 'overflow': 'auto', 'border': '1px solid #e2e8f0',
               'borderRadius': '6px'})

    grafici = html.Div([
        _titolo('Il patrimonio passo per passo', margine='0'),
        dcc.Graph(figure=fig, config={'displayModeBar': False, 'showTips': False}, responsive=True,
                  style={'height': '320px'}),
    ])
    return grafici, html.Div([
        _titolo('Il patrimonio passo per passo',
                'Il conto fatto con la calcolatrice: rendimento medio di ogni fase, nessuna '
                'oscillazione, euro correnti. Si allunga di una riga per ogni dato che inserisci.',
                margine='0'),
        tabella,
        html.Div('Il «Patrimonio a fine piano» del riepilogo qui sotto è un’altra misura: la '
                 'mediana di migliaia di scenari con le oscillazioni dei mercati, in euro di '
                 'oggi. Con le oscillazioni il valore centrale è più basso di quello medio.',
                 style={'fontSize': '11px', 'color': '#666', 'margin': '4px 0 12px'}),
        html.Div('Proiezione anno per anno', style={'fontSize': '13px', 'fontWeight': '700',
                                                    'color': BLU, 'margin': '0 0 6px'}),
        proiezione,
        html.Div(style={'height': '18px'}),
    ])


def descrizione_nucleo(p, comp, nomi):
    """La frase che apre la relazione. E' il punto in cui il programma dichiara
    di chi sta parlando: se il nucleo e' di una persona sola, lo dice."""
    ha_lei, ha_figlio = 'lei' in comp, 'figlio' in comp
    fig = (f"{nomi['figlio']}, {p['eta_figlio']:.0f} anni" if ha_figlio else None)
    if ha_lei:
        base = (f"Nucleo di due adulti: {nomi['lui']}, {p['eta_lui']:.0f} anni, e "
                f"{nomi['lei']}, {p['eta_lei']:.0f} anni")
    else:
        base = (f"Nucleo formato dal solo {nomi['lui']}, {p['eta_lui']:.0f} anni")
    altri_f = p.get('_figli') or []
    if ha_figlio and altri_f:
        frase = base + (f", con {len(altri_f) + 1} figli a carico ({fig}; " + '; '.join(
            f"{f['nome']}, {f['eta']:.0f} anni" for f in altri_f) + ").")
    else:
        frase = base + (f", con un figlio a carico ({fig})." if ha_figlio
                        else ", senza figli a carico.")
    conv = p.get('_conviventi') or []
    if conv:
        frase += (' Sono a carico anche ' + ', '.join(
            f"{c['nome']} ({c['eta']:.0f} anni)" for c in conv)
            + ': le loro spese e i loro contributi entrano nel calcolo.')
    return frase


# ─────────────────────────────────────────────────────────────────────────────
# Grafici
# ─────────────────────────────────────────────────────────────────────────────
def _bordi_fasce(fig, x, pc, quali):
    """Valore dei bordi delle fasce al passaggio del mouse (linee invisibili,
    in ordine dall'alto: con hovermode 'x unified' si leggono tutti insieme)."""
    for q in quali:
        fig.add_trace(go.Scatter(x=x, y=pc[q], mode='lines', line={'width': 0},
                                 showlegend=False, name=f'{q}° percentile',
                                 hovertemplate=f'{q}° percentile: %{{y:,.0f}} €<extra></extra>'))


def cvar_traccia(tr, alfa=_ALFA):
    """VaR condizionale 95% anno per anno: la MEDIA delle simulazioni che quell'anno
    stanno nel 5% peggiore (sotto il 5° percentile o uguali). Le simulazioni sono
    quelle del piano, quindi del portafoglio scelto per ciascuna fase, con versamenti,
    spese e imposte.  tr: (anni+1, simulazioni) → array (anni+1)"""
    k = max(1, int(np.ceil(alfa * tr.shape[1])))
    return np.sort(tr, axis=1)[:, :k].mean(axis=1)


def _fig_ventaglio(p, ris, nomi):
    """Ventaglio dei percentili del patrimonio, in euro di oggi, e VaR condizionale 95%."""
    tr = ris['traccia']
    x = np.arange(tr.shape[0]) + p['eta_lui']
    pc = {q: np.percentile(tr, q, axis=1) for q in (5, 25, 50, 75, 95)}
    fig = go.Figure()
    for lo, hi, col, nome in ((5, 95, 'rgba(26,58,107,0.10)', '5°–95° percentile'),
                              (25, 75, 'rgba(26,58,107,0.22)', '25°–75° percentile')):
        fig.add_trace(go.Scatter(x=x, y=pc[hi], line={'width': 0}, showlegend=False,
                                 hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=x, y=pc[lo], fill='tonexty', fillcolor=col,
                                 line={'width': 0}, name=nome, hoverinfo='skip'))
    _bordi_fasce(fig, x, pc, (95, 75))
    fig.add_trace(go.Scatter(x=x, y=pc[50], line={'color': BLU, 'width': 2.5},
                             name='Mediana',
                             hovertemplate='Mediana: %{y:,.0f} €<extra></extra>'))
    _bordi_fasce(fig, x, pc, (25, 5))
    fig.add_trace(go.Scatter(x=x, y=cvar_traccia(tr),
                             line={'color': ROSSO, 'width': 1.8, 'dash': 'dash'},
                             name='VaR condizionale 95% (media del 5% peggiore)',
                             hovertemplate='VaR condizionale 95%: %{y:,.0f} €<extra></extra>'))
    fig.add_hline(y=p['eredita'], line={'color': VERDE, 'width': 1.5, 'dash': 'dot'},
                  annotation_text=f"Eredità obiettivo {_eur(p['eredita'])}",
                  annotation_font={'size': 10, 'color': VERDE})
    fig.update_layout(
        margin={'l': 60, 'r': 20, 't': 30, 'b': 40}, height=360,
        plot_bgcolor='white', paper_bgcolor='white',
        font={'family': 'Inter, sans-serif', 'size': 11},
        legend={'orientation': 'h', 'y': 1.02, 'yanchor': 'bottom', 'x': 0, 'font': {'size': 10}},
        xaxis={'title': f"Età di {nomi['lui']}", 'gridcolor': '#eef2f7'},
        yaxis={'title': 'Patrimonio (€ di oggi)', 'gridcolor': '#eef2f7', 'tickformat': ',.0f'},
        hovermode='x unified',
    )
    return fig


def _fig_uscita(p, offsets, curve, soglia, nomi):
    """Probabilita' di successo in funzione di quando si smette di lavorare."""
    fig = go.Figure()
    stile = {'entrambi': (BLU, 'Smettono entrambi'),
             'solo':     (BLU, f"{nomi['lui']} smette di lavorare"),
             'lui':      ('#5b8cc7', f"Smette solo {nomi['lui']}"),
             'lei':      ('#c77e5b', f"Smette solo {nomi['lei']}")}
    for chi, valori in curve.items():
        col, nome = stile[chi]
        fig.add_trace(go.Scatter(
            x=[p['eta_lui'] + o for o in offsets], y=valori, name=nome,
            line={'color': col, 'width': 2.2},
            hovertemplate=nome + '<br>Età %{x}: %{y:.1f}%<extra></extra>'))
    fig.add_hline(y=soglia, line={'color': ROSSO, 'width': 1.5, 'dash': 'dash'},
                  annotation_text=f'soglia {soglia:.0f}%',
                  annotation_font={'size': 10, 'color': ROSSO})
    fig.update_layout(
        margin={'l': 55, 'r': 20, 't': 30, 'b': 40}, height=300,
        plot_bgcolor='white', paper_bgcolor='white',
        font={'family': 'Inter, sans-serif', 'size': 11},
        legend={'orientation': 'h', 'y': 1.15, 'x': 0, 'font': {'size': 10}},
        xaxis={'title': f"Età di {nomi['lui']} quando si smette di lavorare",
               'gridcolor': '#eef2f7'},
        yaxis={'title': 'Piani riusciti', 'ticksuffix': '%', 'range': [0, 101],
               'gridcolor': '#eef2f7'},
        hovermode='x unified',
    )
    return fig


def _tabella_scenari(righe, soglia):
    intestazioni = ['Scenario', 'Piani riusciti', 'Patrimonio mediano finale',
                    '5° percentile finale', 'Esito']
    th = {'padding': '7px 10px', 'fontSize': '10px', 'textTransform': 'uppercase',
          'letterSpacing': '0.04em', 'color': '#666', 'textAlign': 'left',
          'borderBottom': '2px solid #e8edf5', 'whiteSpace': 'nowrap'}
    corpo = []
    for nome, r in righe:
        ok = r['prob'] >= soglia
        td = {'padding': '7px 10px', 'fontSize': '12px', 'borderBottom': '1px solid #f0f3f8'}
        corpo.append(html.Tr([
            html.Td(nome, style={**td, 'fontWeight': '600'}),
            html.Td(f"{r['prob']:.1f}%", style={**td, 'fontWeight': '700',
                                                'color': VERDE if ok else ROSSO}),
            html.Td(_eur(np.percentile(r['finale'], 50)), style=td),
            html.Td(_eur(np.percentile(r['finale'], 5)), style=td),
            html.Td('tiene' if ok else 'non tiene',
                    style={**td, 'color': VERDE if ok else ROSSO, 'fontWeight': '600'}),
        ]))
    return html.Div(
        html.Table([html.Thead(html.Tr([html.Th(h, style=th) for h in intestazioni])),
                    html.Tbody(corpo)],
                   style={'width': '100%', 'minWidth': '560px', 'borderCollapse': 'collapse',
                          'fontFamily': 'Inter, sans-serif'}),
        style={'overflowX': 'auto'})


# ─────────────────────────────────────────────────────────────────────────────
# Relazione
# ─────────────────────────────────────────────────────────────────────────────
def _par(*pezzi):
    """Paragrafo: le stringhe sono testo, le tuple (testo, True) vanno in neretto."""
    figli = []
    for pz in pezzi:
        if isinstance(pz, tuple):
            figli.append(html.Span(pz[0], style={'fontWeight': '700', 'color': '#222'}))
        else:
            figli.append(html.Span(pz))
    return html.P(figli, style={'fontSize': '12.5px', 'lineHeight': '1.7', 'color': '#444',
                                'margin': '0 0 9px'})


def _righe_portafoglio(mercato):
    """Il paragrafo della relazione che descrive il portafoglio: che cosa c'e'
    dentro, quanto ha reso e quanto ha perso quando ha perso. Se le misure non
    sono disponibili la relazione tace, invece di inventare numeri."""
    m = mercato or {}
    if not m.get('ok'):
        return []
    nome = NOME_PROFILO.get(m.get('profilo'), 'non definito')
    strumenti = ', '.join(f"{d['peso']:.0f}% {d['ticker']}" for d in m['dettaglio'])
    frase = (f"Il patrimonio è investito secondo il profilo «{nome}» ({strumenti}). "
             f"Sui prezzi da {m['da']} al {m['a']} quel portafoglio ha reso in media "
             + f"{m['mu']:+.1%}".replace('.', ',') + ' l’anno, con una volatilità del '
             + f"{m['sd']:.1%}".replace('.', ',') + '.')
    if m.get('var') is not None:
        frase += (' Nella finestra misurata il 5% degli anni peggiori ha perso almeno il '
                  + f"{abs(m['var']):.1%}".replace('.', ',')
                  + ', e in quei casi la perdita media è stata del '
                  + f"{abs(m['cvar']):.1%}".replace('.', ',')
                  + ': è il rischio che il piano deve poter attraversare senza '
                    'costringere a vendere nel momento sbagliato.')
    if not m.get('applicato'):
        frase += (' Il piano però non usa queste misure: rendimento e volatilità '
                  'sono quelli scritti a mano in «Gestione del patrimonio».')
    righe = [_par(frase)]
    # Il portafoglio del decumulo e' un secondo portafoglio, non un'ipotesi sul
    # primo: se e' stato scelto un profilo se ne dicono i numeri misurati, se il
    # tasso e' scritto a mano il paragrafo tace e parla solo _frase_fasi.
    d = m.get('decumulo')
    if d:
        righe.append(_par(
            f"Dall’inizio del decumulo il portafoglio passa al profilo «{d['nome']}», "
            'misurato sugli stessi prezzi: rendimento medio '
            + f"{d['mu']:+.1%}".replace('.', ',') + " l’anno e volatilità "
            + f"{d['sd']:.1%}".replace('.', ',')
            + '. È il portafoglio con cui si convive quando il capitale non cresce '
              'più di versamenti ma viene venduto per vivere.'))
    return righe


def risparmio_in_pensione(p, prof, comp):
    """Risparmio mensile (€ di oggi) nel primo anno in cui tutti gli adulti hanno
    smesso di lavorare e percepiscono la pensione: pensioni meno spese. Torna
    (importo, anni da oggi) oppure None se quell'anno cade oltre l'orizzonte."""
    quali = ['lui', 'lei'] if 'lei' in comp else ['lui']
    t = max([int(prof.get('anno_pens') or 0)]
            + [int(p[f'eta_pens_{k}'] - p[f'eta_{k}']) for k in quali])
    t = max(t, 0)
    if t >= prof['anni']:
        return None
    return float(prof['reddito'][t] - prof['spesa'][t]) / 12, t


def _frase_risparmio(p):
    """Dove va il risparmio, a parole, nelle due fasi."""
    base = ('Il risparmio di ogni anno (redditi, poi pensioni, meno spese) si tiene a parte '
            'dal patrimonio e copre per primo gli anni in cui le spese superano le entrate. ')
    d1, d2 = p.get('dest_risp') or 'fermo', _dest_pens(p)
    testo = base + _frase_dest(p, d1, '_mu_risp', '_sd_risp', '_risp_misurato')
    if d2 != d1:
        testo += (' Dall’uscita dal lavoro, come il patrimonio, cambia. '
                  + _frase_dest(p, d2, '_mu_risp_pens', '_sd_risp_pens', '_risp_misurato_pens'))
        if d1 in _RISP_RIPIEGO and d2 not in _RISP_RIPIEGO:
            testo += ' Uscendo dai titoli si paga il 26% sulla plusvalenza maturata.'
    return testo


def _frase_dest(p, dest, k_mu, k_sd, k_mis):
    if dest == 'deposito':
        liq = f"{p.get('rend_liq', 0):.2f}".replace('.', ',')
        return f'Va su un conto deposito al {liq}% lordo, interessi tassati al 26%.'
    if dest in _RISP_RIPIEGO:
        fonte = ('misurati sui prezzi degli ultimi dieci anni' if p.get(k_mis, True)
                 else 'stimati: i prezzi non erano disponibili')
        mu = f'{p.get(k_mu, 0) * 100:.1f}'.replace('.', ',')
        sd = f'{p.get(k_sd, 0) * 100:.1f}'.replace('.', ',')
        return (f'È investito nel profilo {NOME_PROFILO[dest]}: rendimento {mu}% e '
                f'volatilità {sd}% annui ({fonte}).')
    return ('Non è investito: resta sul conto corrente e non si rivaluta, quindi in euro '
            'di oggi perde ogni anno l’inflazione.')


def _frase_fasi(p, comp, nomi):
    """Le due fasi del piano dette a parole: quando finisce l'accumulo, che cosa
    cambia nel portafoglio e che cosa cambia nella spesa. Il lettore deve poter
    ritrovare nel testo i numeri che ha scritto nei campi, non fidarsi."""
    quali = ['lui', 'lei'] if 'lei' in comp else ['lui']
    off = max(int(p[f'stop_{k}'] - p[f'eta_{k}']) for k in quali)
    ultimo = max(quali, key=lambda k: p[f'stop_{k}'] - p[f'eta_{k}'])
    if off <= 0:
        quando = 'già da oggi'
    else:
        quando = (f"fra {off} anni, quando {nomi[ultimo]} arriva a "
                  f"{p[f'stop_{ultimo}']:.0f} anni")
    num = lambda v, d=2: f"{v:.{d}f}".replace('.', ',')

    testo = (f"Il piano ha due fasi. Nell’accumulo il capitale è investito al "
             f"{num(p['rendimento'])}% con volatilità {num(p['volatilita'], 1)}% e "
             f"cresce anche del risparmio; il decumulo comincia {quando}")
    if (p['rendimento_pens'] != p['rendimento']
            or p['volatilita_pens'] != p['volatilita']):
        testo += (f", e da lì il portafoglio passa al {num(p['rendimento_pens'])}% "
                  f"con volatilità {num(p['volatilita_pens'], 1)}%: chi vive di "
                  'prelievi non può permettersi il rischio dell’accumulo. ')
    else:
        testo += (', con lo stesso portafoglio: non è ipotizzato alcuno spostamento '
                  'su strumenti più prudenti. ')
    if p['spesa_ridotta'] != p['spesa']:
        testo += ('Dalla pensione la spesa passa a ' + _eur(p['spesa_ridotta'])
                  + ' l’anno. Il capitale viene venduto per coprire la differenza '
                    'fra spesa e pensioni, pagando l’imposta sulla plusvalenza a '
                    'ogni prelievo.')
    else:
        testo += ('Da quell’anno la spesa resta invariata e il capitale viene venduto '
                  'per coprire la differenza fra spesa e pensioni, pagando l’imposta '
                  'sulla plusvalenza a ogni prelievo.')
    return testo


def _frase_pensione(p, ris_pens, nomi, comp):
    if ris_pens is None:
        return 'L’uscita dal lavoro con pensione cade oltre l’orizzonte del piano.'
    v, t = ris_pens
    chi = 'entrambi sono' if 'lei' in comp else f"{nomi['lui']} è"
    if v >= 0:
        return (f"Quando {chi} in pensione (fra {t} anni) le pensioni superano le spese: "
                f"il risparmio è di {_eur(v)} al mese, in euro di oggi.")
    return (f"Quando {chi} in pensione (fra {t} anni) le pensioni non coprono le spese: "
            f"mancano {_eur(-v)} al mese, in euro di oggi, prelevati dal capitale.")


def relazione(p, comp, nomi, scenario, ris, righe, marg, soglia, offsets, curve,
              mercato=None, ris_pens=None):
    """La relazione in prosa: chi è il nucleo, da dove parte, che cosa dicono i
    numeri, che cosa può andare storto, che cosa fare. È scritta dai risultati
    appena calcolati, quindi si aggiorna da sé a ogni modifica dei parametri."""
    ha_lei, ha_figlio = 'lei' in comp, 'figlio' in comp
    adulti = [nomi['lui']] + ([nomi['lei']] if ha_lei else [])
    redditi = p['reddito_lui'] + (p['reddito_lei'] if ha_lei else 0)
    risparmio = (redditi - p['spesa'] + saldo_conviventi(p)) / 12
    plus = p['patrimonio'] - p['carico']
    plus_netta = plus * (1 - p['tassa'] / 100)

    chiave = 'entrambi' if 'entrambi' in curve else 'solo'
    primo = prima_uscita(offsets, curve[chiave], soglia)
    deboli = [n for n, r in righe if r['prob'] < soglia]
    ok = ris['prob'] >= soglia
    med = np.percentile(ris['finale'], 50)
    p05 = np.percentile(ris['finale'], 5)

    sezioni = []

    # ── 1. Chi è il nucleo ──────────────────────────────────────────────────
    lavoro = ' e '.join(f"{nomi[k]} fino a {p[f'stop_{k}']:.0f} anni"
                        for k in (['lui', 'lei'] if ha_lei else ['lui']))
    sezioni.append(('Il nucleo familiare', [
        _par(descrizione_nucleo(p, comp, nomi)),
        _par('Nelle ipotesi di base lavora ', lavoro,
             ', con la pensione che decorre a ',
             ' e '.join(f"{p[f'eta_pens_{k}']:.0f} anni per {nomi[k]}"
                        for k in (['lui', 'lei'] if ha_lei else ['lui'])),
             f". L’analisi copre {ris['T']:.0f} anni: il capitale deve reggere fino ai "
             f"{p['orizzonte']:.0f} anni "
             + ('del più giovane dei due.' if ha_lei else f"di {nomi['lui']}.")),
    ] + ([] if ha_lei else [
        _par(('Attenzione: ', True), 'il calcolo è impostato su una sola persona. '
             'Non esistono quindi né reversibilità né scenari di premorienza del '
             'coniuge, e la spesa non si riduce per la perdita di un componente.')
    ])))

    # ── 2. Da dove si parte ─────────────────────────────────────────────────
    sezioni.append(('La situazione di partenza', [
        (_par('Il patrimonio finanziario è di ', (_eur(p['patrimonio']), True),
              _dettaglio_persone(p.get('_dett', {}).get('patrimonio'), 1),
              ', a fronte di un costo di carico di ', (_eur(p['carico']), True),
              f": la plusvalenza latente è di {_eur(plus)}, che al netto dell’imposta "
              f"del {p['tassa']:.0f}% vale {_eur(plus_netta)}. È il motivo per cui i "
              'disinvestimenti futuri costano più di quanto si incassa: nel modello '
              'ogni prelievo è calcolato al lordo dell’imposta.')
         if p.get('_carico_inserito', True) else
         _par('Il patrimonio finanziario è di ', (_eur(p['patrimonio']), True),
              _dettaglio_persone(p.get('_dett', {}).get('patrimonio'), 1),
              '. Il costo di carico non è stato inserito, quindi si considera uguale al '
              'patrimonio: nessun guadagno accumulato finora, l’imposta del '
              f"{p['tassa']:.0f}% si applicherà solo alla plusvalenza che maturerà da oggi.")),
        _par(f"I redditi netti ammontano a {_eur(redditi)} l’anno e la spesa del nucleo a "
             f"{_eur(p['spesa'])}"
             + _dettaglio_persone(p.get('_dett', {}).get('spese'), 1, 'spese comuni')
             + (f"; per {p['_nomi']['figlio']} sono previsti {_eur(p['spesa_figlio'])} l’anno "
                f"fino ai {p['eta_indip_figlio']:.0f} anni"
                if 'figlio' in comp and p.get('spesa_figlio') else '')
             + (f" (i figli oltre al primo aggiungono {_eur(sum(f['spesa'] for f in p.get('_figli', [])))} di spesa)"
                if p.get('_figli') else '')
             + (f" (le altre persone a carico aggiungono {_eur(sum(c['contr'] for c in p.get('_conviventi', [])))} "
                f"di contributi e {_eur(sum(c['spesa'] for c in p.get('_conviventi', [])))} di spesa)"
                if p.get('_conviventi') else '')
             + ": ne risulta un risparmio di ", (_eur(risparmio) + ' al mese', True),
             '. Dalla pensione la spesa è ipotizzata a '
             f"{_eur(p['spesa_ridotta'])} l’anno"
             + _dettaglio_persone(p.get('_dett', {}).get('spese_pens'), 1, 'spese comuni') + '.'
             if p['spesa_ridotta'] != p['spesa'] else
             '. La spesa è ipotizzata invariata anche in pensione.'),
        _par(_frase_pensione(p, ris_pens, nomi, comp) + ' ' + _frase_risparmio(p)),
        _par(_frase_fasi(p, comp, nomi)),
    ] + _righe_portafoglio(mercato)))

    # ── 3. Il risultato ─────────────────────────────────────────────────────
    if primo is None:
        frase_uscita = ('Con questi parametri non esiste un’età di uscita dal lavoro che '
                        f"raggiunga il {soglia:.0f}%: o si lavora più a lungo delle "
                        'ipotesi, o si riduce la spesa, o servono più risparmi.')
    elif primo == 0:
        frase_uscita = ('La soglia è già raggiunta oggi: '
                        + ('entrambi potrebbero smettere di lavorare da subito.'
                           if ha_lei else f"{nomi['lui']} potrebbe smettere da subito."))
    else:
        eta_fin = [f"{nomi[k]} ne avrà {p[f'eta_{k}'] + primo:.0f}"
                   for k in (['lui', 'lei'] if ha_lei else ['lui'])]
        frase_uscita = (f"La soglia viene raggiunta fra {primo} anni: " + ' e '.join(eta_fin)
                        + '. Prima di allora la probabilità resta sotto il livello '
                          'che il cliente ha indicato come accettabile.')
    sezioni.append(('Il risultato', [
        _par(f"Nello scenario «{etichetta_scenario(scenario, comp, nomi)}» il piano riesce nel ",
             (f"{ris['prob']:.1f}% delle simulazioni", True),
             f", contro una soglia richiesta del {soglia:.0f}%: ",
             ('è quindi sostenibile.' if ok else 'non è quindi sostenibile così com’è.')),
        _par(f"A fine orizzonte il patrimonio mediano residuo è di {_eur(med)} in euro di "
             f"oggi, e nel 5% dei casi peggiori si ferma a {_eur(p05)}. L’obiettivo di "
             f"lasciare {_eur(p['eredita'])} a valori odierni è incluso nella definizione "
             'di successo: un piano che si esaurisce, o che arriva in fondo sotto quella '
             'cifra, conta come fallito.'),
        _par(frase_uscita),
    ]))

    # ── 4. I rischi ─────────────────────────────────────────────────────────
    if deboli:
        rischi = [_par('Gli scenari che non reggono la soglia sono ', (', '.join(deboli), True),
                       '. Sono la misura del capitale umano ancora scoperto: '
                       'finché il patrimonio non basta da solo, quegli eventi vanno '
                       'trasferiti a un assicuratore invece che tenuti in proprio.')]
    else:
        rischi = [_par('Tutti gli scenari simulati restano sopra la soglia richiesta: '
                       'anche negli eventi avversi il piano non si interrompe.')]
    rischi.append(_par(
        'Il rischio che questi numeri non catturano è la ', ('sequenza dei rendimenti', True),
        ': il modello estrae ogni anno in modo indipendente, mentre i mercati reali '
        'incatenano le annate negative. Una crisi nei primi anni dopo l’uscita dal lavoro '
        'pesa molto più di una crisi tardiva della stessa entità.'))
    if not ha_figlio:
        rischi.append(_par('Non essendoci figli a carico, l’obiettivo di eredità vincola '
                           'solo il patrimonio finale e non genera un fabbisogno di '
                           'mantenimento nel frattempo.'))
    sezioni.append(('I rischi principali', rischi))

    # ── 5. Che fare ─────────────────────────────────────────────────────────
    azioni = []
    if primo is not None and primo > 0:
        azioni.append(f"Fissare la data di uscita dal lavoro non prima di {primo} anni da "
                      f"oggi, e riverificarla ogni anno con i valori aggiornati.")
    if deboli:
        azioni.append('Quantificare la copertura assicurativa necessaria per gli scenari '
                      'scoperti (' + ', '.join(deboli) + '), che è il passo successivo '
                      'naturale di questo studio.')
    azioni.append('Sostituire le pensioni stimate con quelle dell’estratto conto INPS: '
                  'sono il parametro che sposta di più la data di uscita.')
    if marg['spesa'] is not None and p['spesa']:
        azioni.append(f"Tenere la spesa del nucleo entro {_eur(marg['spesa'])} l’anno a "
                      'valori odierni: oltre quella cifra il piano scende sotto la soglia.')
    if ha_figlio:
        azioni.append(f"Valutare gli strumenti di tutela di {nomi['figlio']} "
                      '(trust, vincolo di destinazione, polizza): lo scenario «dopo di noi» '
                      'è quello con l’orizzonte più lungo e meno rimediabile.')
    azioni.append('Rivedere il piano a ogni cambiamento di reddito, di composizione '
                  'familiare o di regime fiscale, e comunque una volta l’anno.')
    sezioni.append(('Conclusioni e indicazioni operative', [
        html.Ol([html.Li(a, style={'fontSize': '12.5px', 'lineHeight': '1.7',
                                   'color': '#444', 'marginBottom': '5px'})
                 for a in azioni], style={'paddingLeft': '20px', 'margin': '0'}),
    ]))

    return html.Details([
        html.Summary([
            html.Span('📄 Relazione', style={'fontWeight': '700', 'color': BLU,
                                             'fontSize': '13px'}),
            html.Span('  — leggi l’analisi in forma discorsiva',
                      style={'fontSize': '11px', 'color': '#777'}),
        ], style={'cursor': 'pointer', 'padding': '2px 0'}),
        html.Div([html.Div([
            html.Div(t, style={'fontSize': '12px', 'fontWeight': '700', 'color': BLU,
                               'textTransform': 'uppercase', 'letterSpacing': '0.04em',
                               'margin': '14px 0 6px'}),
            *corpo,
        ]) for t, corpo in sezioni], style={'maxWidth': '760px'}),
    ], open=True, style={'padding': '16px 20px', 'background': 'white',
                         'border': '1px solid #e8edf5', 'borderRadius': '10px',
                         'marginBottom': '18px'})


# ─────────────────────────────────────────────────────────────────────────────
# Margini di sicurezza
# ─────────────────────────────────────────────────────────────────────────────
def _pannello_margini(p, marg, soglia, scenario, comp, nomi):
    """Di quanto la realta' puo' scostarsi dalle ipotesi prima che il piano vada
    rivisto. E' la parte che il cliente ha chiesto come "margini di sicurezza" e
    "eventi che richiedono un aggiornamento": sono numeri calcolati, non massime."""
    voci, campanelli = [], []

    r = marg['rendimento']
    if r is None:
        voci.append(('Rendimento', 'nessun margine',
                     f'il piano non raggiunge il {soglia:.0f}% nemmeno con le ipotesi attuali'))
    elif r <= 0.01:
        voci.append(('Rendimento medio', 'irrilevante',
                     'il piano regge anche con rendimento nullo: lo sostengono '
                     'redditi e pensioni, non il mercato'))
    else:
        voci.append(('Rendimento medio', f'{r:.2f}% annuo',
                     f'il minimo che regge la soglia — oggi se ne ipotizza '
                     f'{p["rendimento"]:.2f}%, cuscinetto {p["rendimento"] - r:.2f} punti'
                     + (' (anche la fase di decumulo scende degli stessi punti)'
                        if p['rendimento_pens'] != p['rendimento'] else '')))
        campanelli.append(f'il rendimento medio realizzato scende stabilmente sotto '
                          f'il {r:.1f}% annuo nominale (circa {r - p["inflazione"]:.1f}% reale)')

    sp = marg['spesa']
    if sp is None:
        voci.append(('Spesa del nucleo', 'nessun margine',
                     'già al livello attuale la soglia non è raggiunta'))
    else:
        voci.append(('Spesa sostenibile', _eur(sp) + '/anno',
                     f'contro i {_eur(p["spesa"])} attuali: '
                     f'+{(sp / p["spesa"] - 1) * 100:.0f}% di margine'
                     if p['spesa'] else ''))
        campanelli.append(f'la spesa del nucleo supera stabilmente {_eur(sp)} l’anno '
                          f'(a valori di oggi)')

    pa = marg['patrimonio']
    if pa is None:
        voci.append(('Patrimonio minimo', 'non sufficiente',
                     'nemmeno l’intero patrimonio attuale regge la soglia'))
    elif pa <= 1000:
        voci.append(('Patrimonio minimo necessario', 'nessuno',
                     'con queste date di uscita il piano si regge sui soli redditi '
                     'e pensioni: il patrimonio è tutto margine'))
    else:
        voci.append(('Patrimonio minimo necessario', _eur(pa),
                     f'contro {_eur(p["patrimonio"])} attuali: si può perdere fino al '
                     f'{(1 - pa / p["patrimonio"]) * 100:.0f}% e restare nel piano'
                     if p['patrimonio'] else ''))
        campanelli.append(f'il patrimonio scende sotto {_eur(pa)} e non recupera')

    campanelli += [
        'cambiano le date di decorrenza o gli importi delle pensioni rispetto '
        'all’estratto conto INPS usato qui',
        'cambia l’aliquota sulle rendite finanziarie o il regime di successione',
        'cambia la composizione del nucleo (convivenza, matrimonio, figli, separazione): '
        'da lì il piano va rifatto, non aggiustato',
        'arriva uno degli eventi simulati (premorienza, invalidità)',
        'cambia la composizione del portafoglio: rendimento e volatilità impostati '
        'valgono per un azionario globale',
    ]

    riga = {'display': 'flex', 'justifyContent': 'space-between', 'gap': '12px',
            'padding': '7px 0', 'borderBottom': '1px solid #f0f3f8', 'fontSize': '12px'}
    return html.Div([
        _titolo('Margini di sicurezza',
                f'Di quanto le cose possono andare peggio del previsto prima che il piano '
                f'scenda sotto il {soglia:.0f}%. Scenario '
                f'«{etichetta_scenario(scenario, comp, nomi).split(" — ")[0]}», '
                f'un parametro per volta, gli altri fermi.', margine='0'),
        html.Div([html.Div([
            html.Div([html.Div(t, style={'fontWeight': '600', 'color': '#333'}),
                      html.Div(n, style={'fontSize': '11px', 'color': '#777'})]),
            html.Div(v, style={'fontWeight': '700', 'color': BLU, 'whiteSpace': 'nowrap'}),
        ], style=riga) for t, v, n in voci]),
        _titolo('Quando il piano va rivisto', margine='16px'),
        html.Ul([html.Li(c, style={'fontSize': '11.5px', 'color': '#555', 'marginBottom': '3px',
                                   'lineHeight': '1.5'}) for c in campanelli],
                style={'paddingLeft': '18px', 'margin': '0'}),
    ], style={'padding': '14px 16px', 'background': '#fbfcfe',
              'border': '1px solid #e8edf5', 'borderRadius': '10px', 'marginTop': '16px'})


def _fig_cono(v0, t, q, nome):
    """Il cono: fasce dei percentili, mediana e riga del VaR condizionale.
    Su orizzonti lunghi la forbice fra il 5° e il 95° percentile arriva a valere
    centinaia di volte: su scala lineare la mediana finirebbe schiacciata sullo
    zero e il grafico non direbbe piu' nulla. Oltre le cento volte si passa alla
    scala logaritmica, dove una distanza uguale e' una PERCENTUALE uguale."""
    fig = go.Figure()
    for lo, hi, col, etichetta in ((5, 95, 'rgba(26,58,107,0.10)', '5°–95° percentile'),
                                   (25, 75, 'rgba(26,58,107,0.22)', '25°–75° percentile')):
        fig.add_trace(go.Scatter(x=t, y=q[hi], line={'width': 0}, showlegend=False,
                                 hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=t, y=q[lo], fill='tonexty', fillcolor=col,
                                 line={'width': 0}, name=etichetta, hoverinfo='skip'))
    _bordi_fasce(fig, t, q, (95, 75))
    fig.add_trace(go.Scatter(x=t, y=q[50], line={'color': BLU, 'width': 2.5},
                             name='Mediana',
                             hovertemplate='Mediana: %{y:,.0f} €<extra></extra>'))
    _bordi_fasce(fig, t, q, (25, 5))
    fig.add_trace(go.Scatter(x=t, y=q['cvar'],
                             line={'color': ROSSO, 'width': 1.8, 'dash': 'dash'},
                             name='VaR condizionale (media del 5% peggiore)',
                             hovertemplate='VaR condizionale: %{y:,.0f} €<extra></extra>'))
    fig.add_hline(y=v0, line={'color': '#9aa5b5', 'width': 1, 'dash': 'dot'},
                  annotation_text=f'valore di oggi {_eur(v0)}',
                  annotation_position='top left',
                  annotation_font={'size': 10, 'color': '#777'})
    log = float(q[95][-1]) > 50 * max(float(v0), 1.0)
    fig.update_layout(
        margin={'l': 62, 'r': 20, 't': 30, 'b': 40}, height=340,
        plot_bgcolor='white', paper_bgcolor='white',
        font={'family': 'Inter, sans-serif', 'size': 11},
        legend={'orientation': 'h', 'y': 1.14, 'x': 0, 'font': {'size': 10}},
        title={'text': '', 'font': {'size': 11}},
        xaxis={'title': 'Anni da oggi', 'gridcolor': '#eef2f7'},
        yaxis=dict({'title': f'Valore del portafoglio — profilo {nome} (€ correnti)'
                             + (' — scala logaritmica' if log else ''),
                    'gridcolor': '#eef2f7'},
                   **({'type': 'log', 'tickformat': '.2s'} if log
                      else {'tickformat': ',.0f'})),
        hovermode='x unified',
    )
    return fig


def _riquadro(testo_html, colore, sfondo, bordo):
    return html.Div(testo_html, style={
        'fontSize': '11.5px', 'padding': '8px 12px', 'borderRadius': '8px',
        'background': sfondo, 'border': f'1px solid {bordo}', 'color': colore,
        'lineHeight': '1.55', 'marginBottom': '10px'})


def _tabella_cono(t, q, anni, infl):
    """I numeri del cono agli orizzonti che interessano, perché un grafico si
    guarda ma non si cita in una relazione."""
    tappe = sorted({x for x in (5, 10, 20, 30, anni) if 0 < x <= anni})
    intestazioni = ['Fra', 'Sfavorevole (5°)', 'Mediana', 'Favorevole (95°)',
                    'Media del 5% peggiore', 'Mediana in € di oggi']
    th = {'padding': '7px 10px', 'fontSize': '10px', 'textTransform': 'uppercase',
          'letterSpacing': '0.04em', 'color': '#666', 'textAlign': 'left',
          'borderBottom': '2px solid #e8edf5', 'whiteSpace': 'nowrap'}
    td = {'padding': '7px 10px', 'fontSize': '12px', 'borderBottom': '1px solid #f0f3f8',
          'whiteSpace': 'nowrap'}
    corpo = []
    for x in tappe:
        i = int(x)
        oggi = q[50][i] / ((1 + infl) ** i)
        corpo.append(html.Tr([
            html.Td(f'{i} anni', style={**td, 'fontWeight': '600'}),
            html.Td(_eur(q[5][i]), style={**td, 'color': ROSSO}),
            html.Td(_eur(q[50][i]), style={**td, 'fontWeight': '700'}),
            html.Td(_eur(q[95][i]), style={**td, 'color': VERDE}),
            html.Td(_eur(q['cvar'][i]), style={**td, 'color': ROSSO}),
            html.Td(_eur(oggi), style={**td, 'color': '#666'}),
        ]))
    return html.Div(
        html.Table([html.Thead(html.Tr([html.Th(h, style=th) for h in intestazioni])),
                    html.Tbody(corpo)],
                   style={'width': '100%', 'minWidth': '620px', 'borderCollapse': 'collapse',
                          'fontFamily': 'Inter, sans-serif'}),
        style={'overflowX': 'auto', 'marginTop': '6px'})


def _tabella_strumenti(dati):
    intestazioni = ['Strumento', 'Peso', 'Rendimento medio', 'Volatilità']
    th = {'padding': '6px 10px', 'fontSize': '10px', 'textTransform': 'uppercase',
          'letterSpacing': '0.04em', 'color': '#666', 'textAlign': 'left',
          'borderBottom': '2px solid #e8edf5', 'whiteSpace': 'nowrap'}
    td = {'padding': '6px 10px', 'fontSize': '12px', 'borderBottom': '1px solid #f0f3f8'}
    corpo = []
    for d in dati['dettaglio']:
        corpo.append(html.Tr([
            html.Td([html.Span(d['ticker'], style={'fontWeight': '700'}),
                     html.Span(f"  {d['nome']}" if d['nome'] else '',
                               style={'color': '#888', 'fontSize': '11px'})], style=td),
            html.Td(f"{d['peso']:.0f}%", style=td),
            html.Td(f"{d['mu']:+.1%}".replace('.', ','), style=td),
            html.Td(f"{d['sd']:.1%}".replace('.', ','), style=td),
        ]))
    corpo.append(html.Tr([
        html.Td('Portafoglio', style={**td, 'fontWeight': '700'}),
        html.Td('100%', style={**td, 'fontWeight': '700'}),
        html.Td(f"{dati['mu']:+.1%}".replace('.', ','), style={**td, 'fontWeight': '700'}),
        html.Td(f"{dati['sd']:.1%}".replace('.', ','), style={**td, 'fontWeight': '700'}),
    ]))
    return html.Div(
        html.Table([html.Thead(html.Tr([html.Th(h, style=th) for h in intestazioni])),
                    html.Tbody(corpo)],
                   style={'width': '100%', 'minWidth': '480px', 'borderCollapse': 'collapse',
                          'fontFamily': 'Inter, sans-serif'}),
        style={'overflowX': 'auto', 'marginTop': '6px'})


def _pct(v):
    return '—' if v is None else f'{v:+.1%}'.replace('.', ',')


def _blocco_proiezione(p, dati):
    """Proiezione del patrimonio, subito sotto il riepilogo: da quanto si parte
    oggi e dove puo' arrivare il portafoglio scelto, solo per effetto del
    mercato. I versamenti e i prelievi sono un'altra cosa e stanno nel grafico
    del piano, piu' sotto: tenerli separati e' l'unico modo di vedere quanto
    rischio c'e' nel portafoglio in quanto tale."""
    if float(p['patrimonio']) <= 0:      # niente patrimonio, niente proiezione
        return html.Div(), html.Div()
    dati = dati or {}
    nome = ('a piacere' if dati.get('profilo') == 'mano'
            else NOME_PROFILO.get(dati.get('profilo'), 'non definito'))
    avvisi = dati.get('avvisi') or []

    if not dati.get('ok'):
        return html.Div([
            _titolo(f'Proiezione del portafoglio — profilo {nome}',
                    'Il portafoglio non è ancora misurabile.'),
            _riquadro([html.Div('• ' + a) for a in avvisi] or
                      [html.Div('Scegli un profilo oppure indica i ticker.')],
                      ROSSO, '#fdf3f2', '#f3ddda'),
        ]), html.Div()

    # La proiezione dura quanto il piano: se il piano deve reggere fino a 120
    # anni, il portafoglio va guardato per tutti quegli anni, non per trenta.
    # Il tetto a 120 non morde mai su eta' vere: e' solo una rete se l'utente
    # scrive un orizzonte assurdo.
    anni = int(max(1, min(120, p['orizzonte'] - p['eta_lui'])))
    v0   = float(p['patrimonio'])
    infl = p['inflazione'] / 100
    mu, sd = dati['mu'], dati['sd']
    t, q = cono(v0, mu, sd, anni)

    sotto = (f"Dal patrimonio di oggi ({_eur(v0)}), solo per effetto del mercato: " + (
             ("nessun versamento e nessun prelievo. Rendimento e volatilità scritti a mano."
              if dati.get('manuale') else
              f"nessun versamento e nessun prelievo. Misure su {dati['giorni']} giorni "
              f"di borsa, da {dati['da']} al {dati['a']}.")))
    if dati.get('standard_modificato'):
        sotto += ' Gli strumenti del profilo sono stati sostituiti a mano.'
    pezzi = [_titolo(f'Proiezione del portafoglio — profilo {nome}', sotto)]
    if avvisi:
        pezzi.append(_riquadro([html.Div('• ' + a) for a in avvisi], ROSSO,
                               '#fdf3f2', '#f3ddda'))
    if dati.get('normalizzato'):
        pezzi.append(_riquadro(
            f"Le percentuali indicate sommano a {dati['totale_scritto']:.0f}%: "
            'sono state riproporzionate a 100 mantenendo i rapporti fra loro.',
            '#7a5c00', '#fdf8ec', '#f0e2bd'))
    if dati.get('applicato'):
        pezzi.append(_riquadro([
            html.Span('Il piano sta usando questi numeri: ', style={'fontWeight': '700'}),
            html.Span(f"rendimento {mu:+.1%} e volatilità {sd:.1%}".replace('.', ','),
                      style={'fontWeight': '700'}),
            html.Span('. Sono il realizzato della finestra scelta, non una previsione: '
                      'su un orizzonte di decenni si usa di norma un’ipotesi più '
                      'prudente. Per deciderla a mano scegli «' + _A_PIACERE + '» in «Gestione del patrimonio».'),
        ], '#7a5c00', '#fdf8ec', '#f0e2bd'))

    pezzi.append(html.Div([
        _card('Rendimento medio', f'{mu:+.1%}'.replace('.', ','),
              f"composto {dati['cagr']:+.1%}".replace('.', ',') + ' l’anno',
              VERDE if mu > 0 else ROSSO),
        _card('Volatilità', f'{sd:.1%}'.replace('.', ','),
              'annua, scritta a mano' if dati.get('manuale') else 'annua, misurata sui prezzi'),
        _card('VaR 95% a 1 anno', _pct(dati.get('var_modello')),
              'perdita superata da un anno su venti'
              + (f" — realizzato {_pct(dati['var'])}" if dati.get('var') is not None
                 else ''), ROSSO),
        _card('VaR condizionale', _pct(dati.get('cvar_modello')),
              'perdita media quando si sta sotto il VaR'
              + (f" — realizzato {_pct(dati['cvar'])}" if dati.get('cvar') is not None
                 else ''), ROSSO),
    ], style={'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap', 'margin': '8px 0 4px'}))

    grafici = [_titolo(f'Proiezione del portafoglio — profilo {nome}')]
    if avvisi:
        grafici.append(_riquadro([html.Div('• ' + a) for a in avvisi], ROSSO,
                                 '#fdf3f2', '#f3ddda'))
    grafici.append(dcc.Graph(figure=_fig_cono(v0, t, q, nome),
                             config={'displayModeBar': False, 'showTips': False}))

    # ── Le stesse cose, dette a parole ──────────────────────────────────────
    # Due VaR con lo stesso nome: quello del modello disegna il bordo basso del
    # cono, quello realizzato dice come e' andata davvero. Dirli entrambi, e
    # dire quale dei due e' piu' severo, e' l'unico modo di non farli sembrare
    # un errore di calcolo.
    if dati.get('var') is not None:
        severo = dati['var_modello'] < dati['var']
        frase_var = (
            'Il bordo basso del cono è disegnato dal VaR del modello: a un anno vale '
            + _pct(dati['var_modello']) + ', e il condizionale — la media proprio di '
            'quel 5% — ' + _pct(dati['cvar_modello']) +
            '. Nella finestra di dati misurata il 5% degli anni mobili peggiori ha '
            'fatto peggio di ' + _pct(dati['var']) + ', con una perdita media di '
            + _pct(dati['cvar']) + ' e un minimo di ' + _pct(dati['peggio']) + '. ' +
            ('Il modello è dunque più severo di quanto sia davvero successo: dieci anni '
             'di borsa non contengono tutte le code possibili, ed è giusto che il piano '
             'si difenda da quelle che non si sono viste.' if severo else
             'Il modello è dunque più mite di quanto sia davvero successo: la finestra '
             'contiene una crisi che la sola volatilità non basta a descrivere, e vale '
             'la pena alzare a mano la volatilità del piano.'))
    elif dati.get('manuale'):
        frase_var = ('Il bordo basso del cono è disegnato dal VaR del modello: a un anno vale '
                     + _pct(dati['var_modello']) + ', e il condizionale '
                     + _pct(dati['cvar_modello']) + '.')
    else:
        frase_var = ('Lo storico disponibile non basta per misurare il VaR su finestre '
                     'annue: restano validi rendimento e volatilità.')
    paragrafi = [
        _par('La linea centrale è la mediana, le due fasce contengono rispettivamente il '
             '50% e il 90% dei percorsi possibili, la riga rossa tratteggiata è il ',
             ('VaR condizionale', True),
             ': non il 5° percentile, ma la media di quanto resterebbe nel 5% dei '
             'percorsi peggiori. È la domanda giusta da porsi — non «quanto posso '
             'perdere al massimo» ma «quanto perdo quando perdo».'),
        _par('Con i valori scritti a mano il portafoglio rende in media '
             if dati.get('manuale') else 'Sulla finestra misurata il portafoglio ha reso in media ',
             (f'{mu:+.1%}'.replace('.', ',') + ' l’anno', True),
             f" ({dati['cagr']:+.1%} composto)".replace('.', ',') +
             f", con una volatilità del {sd:.1%}".replace('.', ',') + '.'),
        _par(frase_var),
    ]
    if len(dati['dettaglio']) > 1:
        paragrafi.append(_par(
            f"La volatilità del portafoglio è del {sd:.1%}".replace('.', ',') +
            f", contro il {dati['sd_pesata']:.1%}".replace('.', ',') +
            ' che si otterrebbe sommando quelle dei singoli strumenti in proporzione '
            'al peso: la differenza è l’effetto della diversificazione.'))
    # Attenzione a non passare _eur() dentro un .replace('.', ','): i punti li usa
    # come separatore delle migliaia.
    infl_txt = f"{p['inflazione']:.1f}".replace('.', ',')
    paragrafi.append(_par(
        f'Fra {anni} anni la mediana vale ', (_eur(q[50][anni]), True),
        ' in euro correnti, cioè ' + _eur(q[50][anni] / ((1 + infl) ** anni)) +
        f' in euro di oggi con un’inflazione del {infl_txt}%. '
        'Nello scenario sfavorevole (5° percentile) si fermerebbe a ' +
        _eur(q[5][anni]) + '.'))
    paragrafi.append(_par(
        ('Come leggere questi numeri: ', True),
        'sono il comportamento realizzato dagli strumenti scelti nella finestra '
        'indicata, proiettato in avanti come se il futuro somigliasse a quel '
        'passato. Non è una previsione, e una finestra diversa dà numeri diversi — '
        'sui titoli di Stato, per esempio, gli ultimi dieci anni comprendono il '
        'rialzo dei tassi del 2022 e raccontano un rendimento molto più basso di '
        'quello che oggi si può ottenere a scadenza.'))
    # Su orizzonti da vita intera il numero finale diventa enorme per pura
    # matematica dell'interesse composto: va detto, o si legge come una promessa.
    if anni >= 40:
        paragrafi.append(_par(
            ('Attenzione all’orizzonte: ', True),
            f'la proiezione copre {anni} anni perché tanto dura il piano, ma ',
            (f"{mu:+.1%}".replace('.', ',') + ' l’anno per ' + str(anni) + ' anni', True),
            ' moltiplica il capitale per ' +
            f"{q[50][anni] / v0:,.0f}".replace(',', '.') +
            ' volte: è la matematica dell’interesse composto, non una previsione '
            'credibile su un secolo. Il numero a trent’anni è già il limite oltre '
            'il quale conviene ragionare per ordini di grandezza, e la parte finale '
            'del grafico va letta come un riferimento alto, non come un obiettivo.'))
    pezzi.extend(paragrafi)

    pezzi.append(_titolo('Il portafoglio agli orizzonti principali', margine='12px'))
    pezzi.append(_tabella_cono(t, q, anni, infl))
    pezzi.append(_titolo('Composizione e misure dei singoli strumenti', margine='14px'))
    pezzi.append(_tabella_strumenti(dati))
    return html.Div(grafici, style={'marginTop': '6px'}), html.Div(pezzi, style={'marginTop': '6px'})


# ─────────────────────────────────────────────────────────────────────────────
# Pagina
# ─────────────────────────────────────────────────────────────────────────────
def _passo(passo, suffisso):
    """Il passo del campo numerico. Col passo fisso il browser considera non valido
    ogni valore che non ne è multiplo (123.456 € con passo 1.000, 3,1% con passo 0,25)
    e Dash lo scarta in silenzio: il calcolo ripartiva dal valore di partenza. Solo
    gli anni restano interi."""
    return passo if suffisso == 'anni' else 'any'


def _campo(idc, etichetta, default, passo, suffisso, nota):
    figli = [
        html.Label(etichetta, id={'type': 'pl-etichetta', 'index': idc},
                   style={'fontSize': '11px', 'color': '#333',
                          'display': 'block', 'marginBottom': '2px'}),
        html.Div([
            dcc.Input(id=f'pl-{idc}', type='number', value=default,
                      step=_passo(passo, suffisso),
                      debounce=True, placeholder='uguale' if default is None else None,
                      style={'width': '104px', 'padding': '4px 7px', 'fontSize': '12px',
                             'border': '1px solid #ccd9ee', 'borderRadius': '5px',
                             'fontFamily': 'Inter, sans-serif'}),
            html.Span(suffisso, style={'fontSize': '10px', 'color': '#888',
                                       'marginLeft': '6px'}),
        ], style={'display': 'flex', 'alignItems': 'center'}),
    ]
    if nota:
        figli.append(html.Div(nota, id={'type': 'pl-nota', 'index': idc},
                              style={'fontSize': '10px', 'color': '#999', 'marginTop': '2px',
                                     'maxWidth': '230px'}))
    return html.Div(figli, id={'type': 'pl-campo', 'index': idc},
                    style={'marginBottom': '9px'})


def _campo_nome(idc, etichetta, default, visibile=True):
    return html.Div([
        html.Label(etichetta, style={'fontSize': '10px', 'color': '#666',
                                     'display': 'block', 'marginBottom': '2px'}),
        dcc.Input(id=f'pl-{idc}', type='text', value=default, debounce=True,
                  placeholder=default,
                  style={'width': '150px', 'padding': '4px 7px', 'fontSize': '12px',
                         'border': '1px solid #ccd9ee', 'borderRadius': '5px',
                         'fontFamily': 'Inter, sans-serif'}),
    ], id=f'pl-box-{idc}',
        style={'display': 'block' if visibile else 'none', 'margin': '2px 0 8px 20px'})


# Altri conviventi: fino a MAX_CONVIVENTI, ognuno coi suoi campi (id fissi, perché il
# callback del calcolo li ha come Input).
MAX_CONVIVENTI = 4
#   (chiave, etichetta, default, passo, suffisso)
CAMPI_CONVIVENTE = [
    ('eta',   'Età',                       0,     1,   'anni'),
    ('patr',  'Patrimonio finanziario',     0,     1000, '€'),
    ('carico','Costo di carico',            0,     1000, '€'),
    ('spesa', 'Spese previste',             0,     500, '€/anno'),
    ('contr', 'Contributo al nucleo',       0,     500, '€/anno'),
    ('fino',  'Conta fino ai suoi',         25,    1,   'anni'),
]


# Figli oltre al primo (il primo ha i suoi campi in CAMPI e i suoi scenari).
MAX_FIGLI = 4
CAMPI_FIGLIO_EXTRA = [
    ('eta',   'Età',                        0,    1,   'anni'),
    ('patr',  'Patrimonio finanziario',     0,    1000, '€'),
    ('carico','Costo di carico',            0,    1000, '€'),
    ('spesa', 'Spese previste',             6000, 500, '€/anno'),
    ('auto',  'Autonomo a',                 25,   1,   'anni'),
]


def _riga_persona(pref, i, campi, segnaposto):
    stile_in = {'width': '84px', 'padding': '3px 6px', 'fontSize': '12px',
                'border': '1px solid #ccd9ee', 'borderRadius': '5px',
                'fontFamily': 'Inter, sans-serif'}
    figli = [html.Div([
        html.Label('Nome', style={'fontSize': '10px', 'color': '#666', 'display': 'block'}),
        dcc.Input(id=f'pl-{pref}{i}-nome', type='text', value='', debounce=True,
                  placeholder=segnaposto, style={**stile_in, 'width': '150px'}),
    ], style={'flex': '1 1 100%'})]
    for k, et, dflt, passo, suff in campi:
        figli.append(html.Div([
            html.Label(f'{et} ({suff})', style={'fontSize': '10px', 'color': '#666',
                                                'display': 'block'}),
            dcc.Input(id=f'pl-{pref}{i}-{k}', type='number', value=dflt,
                      step=_passo(passo, suff),
                      debounce=True, style=stile_in),
        ]))
    return html.Div(figli, id=f'pl-{pref}{i}-box', className='pl-conv-riga',
                    style={'display': 'none'})


def _quanti(idc, da, a):
    return html.Div([
        html.Span('Quanti', style={'fontSize': '10px', 'color': '#666', 'marginRight': '6px'}),
        dcc.RadioItems(id=idc, value=da, inline=True,
                       options=[{'label': str(n), 'value': n} for n in range(da, a + 1)],
                       labelStyle={'fontSize': '11.5px', 'marginRight': '10px',
                                   'cursor': 'pointer'},
                       inputStyle={'marginRight': '3px'}),
    ], style={'display': 'flex', 'alignItems': 'center', 'margin': '2px 0 6px 20px'})


def _spunta(idc, etichetta):
    return dcc.Checklist(
        id=idc, value=[], options=[{'label': etichetta, 'value': 'si'}],
        labelStyle={'display': 'block', 'fontSize': '11.5px', 'color': '#333',
                    'cursor': 'pointer', 'fontWeight': '600'},
        inputStyle={'marginRight': '5px'})


def _riga_convivente(i):
    return _riga_persona('conv', i, CAMPI_CONVIVENTE, f'Persona {i}')


def _pannello_nucleo():
    """Chi compone il nucleo e come si chiama. Si parte da una persona sola: ogni
    spunta fa comparire i campi di chi si aggiunge. Sta in cima perché decide tutto
    il resto: quali campi compaiono, quali scenari esistono, come è scritta la
    relazione."""
    return html.Div([
        dcc.Store(id='pl-composizione', data=[]),
        _campo_nome('nome_lui', 'Nome', NOMI_DEFAULT['lui']),
        _spunta('pl-comp-lei', 'Coniuge o convivente'),
        _campo_nome('nome_lei', 'Nome del coniuge o convivente', NOMI_DEFAULT['lei'],
                    visibile=False),
        _spunta('pl-comp-figlio', 'Figli a carico'),
        html.Div([
            _quanti('pl-fig-quanti', 1, MAX_FIGLI),
            _campo_nome('nome_figlio', 'Nome del primo figlio', NOMI_DEFAULT['figlio']),
            html.Div([_riga_persona('fig', i, CAMPI_FIGLIO_EXTRA, f'Figlio {i}')
                      for i in range(2, MAX_FIGLI + 1)], style={'marginLeft': '20px'}),
            html.Div('Il primo figlio ha i suoi campi e i suoi scenari (invalidità, «dopo di '
                     'noi»). Per gli altri la spesa in più vale fino all’età di autonomia, '
                     'anche se gli adulti vengono a mancare.',
                     style={'fontSize': '10px', 'color': '#999', 'lineHeight': '1.45',
                            'margin': '0 0 8px 20px'}),
        ], id='pl-box-figli', style={'display': 'none'}),
        _spunta('pl-comp-altri', 'Altri a carico'),
        html.Div([
            html.Div(_quanti('pl-conv-quanti', 1, MAX_CONVIVENTI), style={'marginLeft': '-20px'}),
            *[_riga_convivente(i) for i in range(1, MAX_CONVIVENTI + 1)],
            html.Div('Genitori, parenti o altre persone a carico del nucleo. Il loro patrimonio '
                     'si somma a quello comune; le spese previste si aggiungono a quelle del '
                     'nucleo e il contributo (reddito o pensione che portano) ai redditi, '
                     'entrambi fino all’età indicata e finché c’è almeno uno degli adulti.',
                     style={'fontSize': '10px', 'color': '#999', 'lineHeight': '1.45'}),
        ], id='pl-box-altri', style={'display': 'none', 'margin': '2px 0 8px 20px'}),
        html.Div('Togliendo una spunta spariscono i campi e gli scenari che riguardano '
                 'quella persona, e la relazione lo dichiara.',
                 style={'fontSize': '10px', 'color': '#999', 'marginTop': '6px',
                        'lineHeight': '1.45'}),
    ])


def _etichetta_profilo(nome, mix):
    """L'etichetta dice subito quanta parte e' azionaria: e' l'unica cosa che
    davvero distingue un profilo dall'altro."""
    if not mix:
        return ' Scelta autonoma'
    quota = sum(w for t, w in mix if t == AZIONARIO)
    return f' {nome} — {quota:.0f}% azioni'


def _nota_standard(az, ob):
    """La riga sotto ai profili: dice quali due strumenti li stanno riempiendo.
    Se sono stati sostituiti il nome descrittivo non c'e', e allora si dichiara
    al posto di chi sta — non deve restare il dubbio su che cosa sia in uso."""
    def descr(tk, base):
        nome = NOME_STRUMENTO.get(tk, '')
        return f'{tk} ({nome})' if nome else f'{tk} (al posto di {base})'
    return f'Profili standard: {descr(az, AZIONARIO)} e {descr(ob, OBBLIG)}.'


_A_PIACERE = 'Rendimento e volatilità a piacere'


def _pannello_profilo():
    """Il profilo di rischio, subito sotto il Patrimonio: un portafoglio per gli anni
    di lavoro e uno per la pensione. Con un profilo rendimento e volatilità si
    misurano sui prezzi degli strumenti; con «a piacere» li scrive l'utente."""
    st_tk = {'width': '92px', 'padding': '3px 6px', 'fontSize': '11px',
             'border': '1px solid #ccd9ee', 'borderRadius': '5px',
             'fontFamily': 'Inter, sans-serif'}
    st_pk  = dict(st_tk, width='52px')
    st_std = dict(st_tk, width='116px')
    nota_st = {'fontSize': '10px', 'color': '#999', 'margin': '4px 0 6px',
               'lineHeight': '1.45'}

    def riga_std(etichetta, ident, base):
        return html.Div([
            html.Span(etichetta, style={'fontSize': '10.5px', 'color': '#555',
                                        'width': '86px'}),
            dcc.Input(id=ident, type='text', value=base, debounce=True,
                      placeholder=base, style=st_std),
        ], style={'display': 'flex', 'gap': '4px', 'alignItems': 'center',
                  'marginBottom': '4px'})

    righe = [html.Div([
        dcc.Input(id={'type': 'pl-tk', 'index': i}, type='text', value='',
                  debounce=True, placeholder='ticker', style=st_tk),
        dcc.Input(id={'type': 'pl-pk', 'index': i}, type='number', value=None,
                  min=0, step='any', debounce=True, placeholder='%', style=st_pk),
        html.Span('%', style={'fontSize': '10px', 'color': '#888'}),
    ], style={'display': 'flex', 'gap': '4px', 'alignItems': 'center',
              'marginBottom': '4px'}) for i in range(N_AUTONOMO)]

    def campo(idc):
        c = next(c for c in CAMPI if c[0] == idc)
        return _campo(c[0], testo(c[1], NOMI_DEFAULT), c[2], c[3], c[4],
                      testo(c[6], NOMI_DEFAULT))

    st_radio = {'display': 'block', 'fontSize': '11.5px', 'color': '#333',
                'marginBottom': '2px', 'cursor': 'pointer'}
    return html.Div([
            html.Div('Mentre si lavora', className='pl-sottotit'),
            dcc.RadioItems(
                id='pl-profilo', value='cauto',
                options=[{'label': _etichetta_profilo(n, mix), 'value': k}
                         for k, n, mix in PROFILI]
                        + [{'label': ' ' + _A_PIACERE, 'value': 'mano'}],
                labelStyle=st_radio, inputStyle={'marginRight': '4px'}),
            html.Div([
                html.Div(_nota_standard(AZIONARIO, OBBLIG), id='pl-nota-standard',
                         style=nota_st),
                dcc.Checklist(
                    id='pl-modifica-std', value=[],
                    options=[{'label': ' Modifica gli ETF dei profili standard',
                              'value': 'si'}],
                    labelStyle={'display': 'block', 'fontSize': '11px', 'color': '#333',
                                'cursor': 'pointer'},
                    inputStyle={'marginRight': '4px'}),
                html.Div([
                    riga_std('Azionario', 'pl-tk-az', AZIONARIO),
                    riga_std('Obbligazionario', 'pl-tk-ob', OBBLIG),
                    html.Div('Le percentuali dei cinque profili non cambiano: cambia '
                             'solo lo strumento che le riempie. Un campo lasciato vuoto '
                             'torna al ticker di partenza.', style=nota_st),
                ], id='pl-righe-standard', style={'display': 'none'}),
            ], id='pl-blocco-standard', style={'margin': '4px 0 6px'}),

            html.Div(righe + [
                html.Div('Entrano nel portafoglio solo i ticker scritti. Se le '
                         'percentuali non fanno 100 vengono riproporzionate.',
                         style={'fontSize': '10px', 'color': '#999', 'marginTop': '3px',
                                'lineHeight': '1.45'}),
            ], id='pl-righe-autonomo', style={'display': 'none'}),

            html.Div([campo('rendimento'), campo('volatilita')],
                     style={'marginTop': '6px'}),
            html.Div(id='pl-nota-acc', style=nota_st),

            # Il portafoglio della pensione si sceglie come quello del lavoro: o un
            # profilo, e allora i suoi numeri si MISURANO sui prezzi veri, o
            # rendimento e volatilita' scritti a mano. Sono due portafogli diversi:
            # chi vive di prelievi cambia davvero strumenti.
            html.Div('In pensione', className='pl-sottotit', style={'marginTop': '12px'}),
            dcc.RadioItems(
                id='pl-profilo-dec', value='cauto',
                options=[{'label': _etichetta_profilo(n, mix), 'value': k}
                         for k, n, mix in PROFILI if mix]
                        + [{'label': ' ' + _A_PIACERE, 'value': 'tasso'}],
                labelStyle=st_radio, inputStyle={'marginRight': '4px'}),
            html.Div([campo('rendimento_pens'), campo('volatilita_pens')],
                     style={'marginTop': '6px'}),
            html.Div(id='pl-nota-dec', style=nota_st),

            html.Div([
                html.Label('Storia usata per le misure',
                           style={'fontSize': '11px', 'color': '#333', 'display': 'block',
                                  'marginBottom': '2px'}),
                dcc.Dropdown(id='pl-storia', value=10, clearable=False,
                             options=[{'label': f'{a} anni', 'value': a}
                                      for a in (3, 5, 10)],
                             style={'width': '110px', 'fontSize': '11px'}),
            ], style={'margin': '12px 0 6px', 'borderTop': '1px solid #e2e8f0', 'paddingTop': '9px'}),

    ])


def _sezione(titolo, corpo, aperto=True):
    """Riquadro della pagina (come le sezioni del Calendario); sul cellulare è una
    scheda espandibile, chiusa all'avvio se aperto=False. Sul computer sempre aperta."""
    return html.Div(className='nb-espandi pl-box' + (' nb-aperto' if aperto else ''), children=[
        html.Div([titolo, html.I(className='fa-solid fa-chevron-down nb-espandi-ico')],
                 className='nb-espandi-btn'),
        html.Div(corpo, className='nb-espandi-corpo'),
    ])


# Titoli delle sezioni dei parametri (i gruppi di CAMPI tengono il nome interno).
_TITOLO_GRUPPO = {'Famiglia': 'Famiglia', 'Patrimonio': 'Patrimonio', 'Mercato': 'Mercato',
                  'Fisco': 'Fisco', 'Redditi e spese': 'Redditi, pensioni e spese',
                  'Uscita dal lavoro': 'Uscita dal lavoro', 'Previdenza': 'Previdenza',
                  'Risparmio': 'Come investire il risparmio',
                  'Obiettivi': 'Obiettivi', 'Scenari avversi': 'Scenari avversi'}


def _campo_dest_risparmio():
    """Destinazione del risparmio, mentre si lavora e in pensione: fermo, conto deposito
    o uno dei cinque profili. In pensione «come mentre si lavora» = nessun cambio."""
    st_radio = {'display': 'block', 'fontSize': '11.5px', 'color': '#333',
                'marginBottom': '2px', 'cursor': 'pointer'}
    nota = {'fontSize': '10px', 'color': '#999', 'margin': '4px 0 6px', 'lineHeight': '1.45'}
    mix = {k: m for k, _, m in PROFILI}
    voci = [{'label': ' ' + n if k in ('fermo', 'deposito') else _etichetta_profilo(n, mix[k]),
             'value': k}
            for k, n in [(k, n.replace('Investito nel profilo ', '').replace(', non si rivaluta', ''))
                         for k, n in DEST_RISPARMIO]]
    c = next(c for c in CAMPI if c[0] == 'rend_liq')
    return html.Div([
        html.Div('Il risparmio è ciò che avanza ogni anno dai redditi, poi dalle pensioni, '
                 'tolte le spese. Resta separato dal patrimonio e copre per primo gli anni in '
                 'disavanzo.', style=nota),
        html.Div('Mentre si lavora', className='pl-sottotit'),
        dcc.RadioItems(id='pl-dest_risp', value='fermo', options=voci,
                       labelStyle=st_radio, inputStyle={'marginRight': '4px'}),
        html.Div('In pensione', className='pl-sottotit', style={'marginTop': '12px'}),
        dcc.RadioItems(id='pl-dest_risp_pens', value='uguale',
                       options=[{'label': ' Come mentre si lavora', 'value': 'uguale'}] + voci,
                       labelStyle=st_radio, inputStyle={'marginRight': '4px'}),
        html.Div('Passando da un profilo al conto si paga il 26% sulla plusvalenza del '
                 'risparmio. Non investito non si rivaluta; in un profilo rende come i suoi '
                 'strumenti, misurati sui prezzi veri.', style=nota),
        html.Div(_campo(c[0], testo(c[1], NOMI_DEFAULT), c[2], c[3], c[4],
                        testo(c[6], NOMI_DEFAULT)), style={'marginTop': '6px'}),
    ])


def _scelte_investimento():
    """Le quattro scelte di investimento, tenute distinte: come si gestisce il patrimonio
    che c'è già e dove va il risparmio di ogni anno, mentre si lavora e in pensione."""
    return html.Div([
        html.Div('Gestione del patrimonio', className='pl-blocco-tit'),
        _pannello_profilo(),
        html.Div('Destinazione del risparmio', className='pl-blocco-tit',
                 style={'marginTop': '16px'}),
        _campo_dest_risparmio(),
    ])


# Intestazioni dentro «Redditi, pensioni e spese»: redditi con le spese di quando si
# lavora, pensioni con le spese in pensione (CAMPI e' gia' in quest'ordine).
_SOTTOTITOLI = {'reddito_lui': 'Mentre si lavora', 'pens_lui': 'In pensione'}
_TITOLO_GRUPPO['Rischio'] = 'Scelte di investimento'


def _pannello_parametri():
    """Colonna dei parametri: Nucleo Familiare, Famiglia, Patrimonio, Profilo di
    Rischio, poi un riquadro per ogni altro gruppo di CAMPI."""
    sezioni = [_sezione('Nucleo Familiare', _pannello_nucleo(), aperto=False)]
    for g in _ORDINE_GRUPPI:
        if g == 'Rischio':
            sezioni.append(_sezione('Scelte di investimento', _scelte_investimento(),
                                    aperto=False))
            continue
        campi = [c for c in CAMPI if c[5] == g]
        righe = []
        for c in campi:
            if c[0] in _SOTTOTITOLI:
                righe.append(html.Div(_SOTTOTITOLI[c[0]], className='pl-sottotit'))
            righe.append(_campo(c[0], testo(c[1], NOMI_DEFAULT), c[2], c[3], c[4],
                                testo(c[6], NOMI_DEFAULT)))
        sezioni.append(_sezione(_TITOLO_GRUPPO.get(g, g), html.Div(
            righe,
            className='pl-campi'), aperto=False))
    return html.Div(sezioni, className='pl-colonna-par')


def _metodo():
    voci = [
        ('Simulazione', 'Monte Carlo su rendimenti lognormali indipendenti, calibrati '
                        'perché media e volatilità aritmetiche siano quelle impostate. '
                        'Seme fisso: stessi parametri, stesso risultato.'),
        ('Profilo di investimento', 'Rendimento, volatilità, VaR e VaR condizionale non '
                                    'sono ipotesi scritte a mano: si misurano sui prezzi '
                                    'veri degli strumenti del profilo, riportati in euro. '
                                    'Restano il realizzato di una finestra, non una '
                                    'previsione. I due strumenti dei profili standard sono '
                                    'sostituibili con la spunta «modifica»: cambia lo '
                                    'strumento, non le percentuali del profilo.'),
        ('VaR e VaR condizionale', 'Al 5%, su finestre mobili di dodici mesi. Il VaR è la '
                                   'perdita che solo un anno su venti supera; il '
                                   'condizionale è la perdita media proprio di quegli anni. '
                                   'Le finestre si sovrappongono — meno indipendenti di '
                                   'quante sembrino — ma mostrano le code vere invece di '
                                   'quelle di una normale.'),
        ('Cono di Ibbotson', 'I percentili del valore futuro in forma chiusa, dalla stessa '
                             'lognormale del Monte Carlo: cono e grafico del piano non '
                             'possono contraddirsi. Proietta il solo patrimonio di oggi, '
                             'senza versamenti né prelievi.'),
        ('Valuta del calcolo', 'Tutto in euro nominali anno per anno, poi deflazionato: '
                               'l’imposta del 26% colpisce la plusvalenza nominale, quindi '
                               'un modello in termini reali la sottostimerebbe.'),
        ('Composizione del nucleo', 'È una scelta esplicita, non si deduce dai campi '
                                    'lasciati vuoti: un campo vuoto ripiegherebbe sul '
                                    'valore di default, cioè su un componente che nessuno '
                                    'ha inserito.'),
        ('Risparmio', 'Non è un dato di ingresso: è reddito meno spesa. Così i tre numeri '
                      'non possono contraddirsi e smettere di lavorare azzera il risparmio '
                      'da sé. Si accumula a parte dal patrimonio e copre per primo i '
                      'disavanzi; si rivaluta solo se va su un conto deposito o in un '
                      'profilo (con le stesse estrazioni del patrimonio, non indipendenti).'),
        ('Disinvestimenti', 'Per incassare un netto si vende il lordo che, tolta l’imposta '
                            'sulla plusvalenza latente, lascia quel netto. Costo di carico '
                            'medio (la norma italiana userebbe il LIFO: differenza modesta '
                            'su un PAC pluriennale, ma è un’approssimazione).'),
        ('Successione', 'Per i titoli ereditati il costo fiscale si rivaluta al valore di '
                        'successione (art. 68 TUIR) e la franchigia è di 1 milione per '
                        'coniuge e figlio: l’eredità è quindi confrontata al lordo.'),
        ('Costi ricorrenti', 'Imposta di bollo dello 0,2% annuo sul dossier. I costi dello '
                             'strumento vanno già sottratti al rendimento atteso.'),
        ('Successo di un piano', 'Il patrimonio non si esaurisce mai e a fine orizzonte '
                                 'resta almeno l’eredità obiettivo, in euro di oggi.'),
        ('Cosa NON è modellato', 'Sequenze di rendimenti autocorrelate, imposte di successione '
                                 'oltre le franchigie, polizze di protezione del capitale umano '
                                 '(da inserire quando il cliente le comunicherà), TFR e fondi '
                                 'pensione integrativi, variazioni normative.'),
    ]
    return html.Div([html.Div([
            html.Span(t + ' — ', style={'fontWeight': '700', 'color': '#333'}),
            html.Span(d, style={'color': '#555'}),
        ], style={'fontSize': '11.5px', 'lineHeight': '1.6', 'marginBottom': '5px'})
            for t, d in voci], style={'maxWidth': '760px'})


def layout():
    risultati = _sezione('Indipendenza Finanziaria', [
        html.Div([
            html.Label('Scenario:', style={'fontSize': '11px', 'fontWeight': '700',
                                           'color': BLU, 'marginRight': '8px'}),
            dcc.Dropdown(id='pl-scenario', value='base', clearable=False,
                         options=[{'label': l, 'value': v} for v, l
                                  in scenari_applicabili([], NOMI_DEFAULT)],
                         style={'flex': '0 1 330px', 'minWidth': '0', 'fontSize': '12px'}),
        ], className='pl-scenario-riga'),
        dcc.Loading(type='dot', color=BLU, children=html.Div(id='pl-risultati')),
    ])
    return html.Div([
        dcc.Store(id='pl-mercato'),
        # Il piano si ricalcola solo da qui (scelta dell'utente, 21/12/2026).
        html.Div([
            html.Button('Aggiorna il piano', id='pl-aggiorna', n_clicks=0,
                        className='pl-aggiorna'),
            html.Button('Annulla zoom', id='pl-zoom-indietro', n_clicks=0, disabled=True,
                        title='Torna alla vista precedente del grafico',
                        className='pl-zoom'),
            html.Button('Vista intera', id='pl-zoom-tutto', n_clicks=0, disabled=True,
                        title='Riporta tutti i grafici alla vista iniziale',
                        className='pl-zoom'),
            html.Span(id='pl-da-aggiornare', className='pl-da-aggiornare'),
        ], className='pl-barra'),
        html.Div([
            _pannello_parametri(),
            html.Div(risultati, className='pl-colonna-ris'),
        ], className='pl-corpo'),
    ])


# CSS della pagina, messo nell'index_string di Clienti (fondipensione/app.py).
CSS = """
  .pl-blocco-tit { font-size: 12.5px; font-weight: 800; color: #1a3a6b; background: #eef3fa;
                   border-left: 3px solid #1a3a6b; padding: 5px 8px; margin: 2px 0 8px; }
  .pl-sottotit { font-size: 12px; font-weight: 700; color: #1a3a6b; margin: 4px 0 8px; padding-bottom: 3px; border-bottom: 1px solid #e2e8f0; }
.pl-dett { margin-top: 14px; border: 1px solid #e2e8f0; border-radius: 6px; background: #fff; }
  .pl-dett-tit { cursor: pointer; padding: 10px 12px; font-size: 13px; font-weight: 700;
                 color: #1a3a6b; }
  .pl-dett-corpo { padding: 4px 12px 12px; }
  .pl-box { border: 1px solid #e2e8f0; border-radius: 6px; background: #f8fafc;
            padding: 8px 10px; margin: 0 0 10px; box-sizing: border-box; }
  .pl-box > .nb-espandi-btn { font-size: 13px; font-weight: 700; color: #1a3a6b; margin-bottom: 6px; }
  .pl-barra { position: sticky; top: 42px; z-index: 50; display: flex; align-items: center;
              gap: 8px 12px; flex-wrap: wrap; padding: 8px 0; margin-bottom: 4px;
              background: #fff; }
  .pl-aggiorna { background: #b3261e; color: #fff; border: none; border-radius: 6px;
                 padding: 10px 22px; font-size: 14px; font-weight: 700; cursor: pointer; }
  .pl-aggiorna:hover { background: #8f1d17; }
  .pl-aggiorna:disabled { opacity: .55; cursor: wait; }
  .pl-zoom { background: #fff; color: #1a3a6b; border: 1px solid #1a3a6b; border-radius: 6px;
             padding: 9px 12px; font-size: 13px; font-weight: 600; cursor: pointer; }
  .pl-zoom:hover:enabled { background: #eef3fa; }
  .pl-zoom:disabled { color: #94a3b8; border-color: #d5dce6; cursor: default; }
  .pl-da-aggiornare { font-size: 12px; font-weight: 600; color: #b3261e; }
  .pl-corpo { display: flex; align-items: flex-start; gap: 12px; }
  .pl-colonna-par { flex: 0 0 290px; max-height: 85vh; overflow-y: auto; padding-right: 4px; }
  .pl-colonna-ris { flex: 1 1 auto; min-width: 0; }
  .pl-colonna-ris > .pl-box { background: #fff; }
  .pl-scenario-riga { display: flex; align-items: center; margin-bottom: 12px; }
  .pl-conv-riga { display: flex; flex-wrap: wrap; gap: 6px 10px; padding: 6px 8px;
                  margin-bottom: 6px; background: #fff; border: 1px solid #e2e8f0;
                  border-radius: 5px; }
  @media (max-width: 900px) {
    .pl-corpo { flex-direction: column; gap: 0; }
    .pl-colonna-par, .pl-colonna-ris { flex: 1 1 auto; width: 100%; max-height: none;
                                       overflow: visible; padding-right: 0; }
    .pl-colonna-ris { order: -1; }
    .pl-box { padding: 8px; }
    .pl-barra { gap: 6px; }
    .pl-aggiorna { padding: 10px 12px; font-size: 13px; }
    .pl-zoom { padding: 10px 8px; font-size: 12px; }
  }
"""


# ─────────────────────────────────────────────────────────────────────────────
# Callback
# ─────────────────────────────────────────────────────────────────────────────
def _dati_piano(dato):
    """Tutti i dati letti dal calcolo, nell'ordine degli argomenti di `_calcola`: come
    State per il calcolo, come Input per l'avviso «dati modificati»."""
    return [
        dato('pl-scenario', 'value'),
        dato('pl-composizione', 'data'),
        dato('pl-nome_lui', 'value'),
        dato('pl-nome_lei', 'value'),
        dato('pl-nome_figlio', 'value'),
        dato('pl-mercato', 'data'),
        dato('pl-dest_risp', 'value'),
        dato('pl-dest_risp_pens', 'value'),
        dato('pl-conv-quanti', 'value'),
        *[dato(f'pl-conv{i}-{k}', 'value') for i in range(1, MAX_CONVIVENTI + 1)
          for k in ['nome'] + [c[0] for c in CAMPI_CONVIVENTE]],
        dato('pl-fig-quanti', 'value'),
        *[dato(f'pl-fig{i}-{k}', 'value') for i in range(2, MAX_FIGLI + 1)
          for k in ['nome'] + [c[0] for c in CAMPI_FIGLIO_EXTRA]],
        *[dato(f'pl-{c[0]}', 'value') for c in CAMPI],
    ]


# Zoom dei grafici, tutto nel browser. Prima di ogni gesto si annota la vista del grafico
# (gli intervalli degli assi); se il gesto la cambia, quella di prima va in `storia`.
JS_ZOOM = """function(_ris, _indietro, _tutto) {
    let Z = window._plZoom;
    if (!Z) {
        Z = window._plZoom = {storia: [], fermo: false};
        Z.vista = gd => {
            const fl = gd._fullLayout, v = {};
            Object.keys(fl).filter(k => /^[xy]axis[0-9]*$/.test(k)).forEach(k => {
                if (fl[k].autorange) v[k + '.autorange'] = true;
                else v[k + '.range'] = fl[k].range.slice();
            });
            return v;
        };
        Z.pulsanti = () => ['pl-zoom-indietro', 'pl-zoom-tutto'].forEach(id =>
            window.dash_clientside.set_props(id, {disabled: !Z.storia.length}));
        Z.cambiata = function() {
            const gd = this, nuova = Z.vista(gd);
            if (Z.fermo || JSON.stringify(nuova) === JSON.stringify(gd._plVista)) return;
            Z.storia.push({gd: gd, vista: gd._plVista});
            gd._plVista = nuova;
            Z.pulsanti();
        };
        Z.applica = passi => {
            Z.fermo = true;
            Promise.all(passi.filter(s => s.gd.isConnected).map(s =>
                window.Plotly.relayout(s.gd, s.vista).then(() => {
                    s.gd._plVista = Z.vista(s.gd); })))
                .finally(() => { Z.fermo = false; });
            Z.pulsanti();
        };
        ['pointerdown', 'touchstart'].forEach(ev => document.addEventListener(ev, e => {
            const gd = e.target.closest && e.target.closest('#pl-risultati .js-plotly-plot');
            if (!gd || !gd._fullLayout) return;
            gd._plVista = Z.vista(gd);
            gd._plCambiata = gd._plCambiata || Z.cambiata.bind(gd);
            gd.removeListener('plotly_relayout', gd._plCambiata);
            gd.on('plotly_relayout', gd._plCambiata);
        }, {capture: true, passive: true}));
    }
    const da = (window.dash_clientside.callback_context.triggered || []).map(t => t.prop_id);
    if (da.includes('pl-zoom-indietro.n_clicks')) {
        if (Z.storia.length) Z.applica([Z.storia.pop()]);
    } else if (da.includes('pl-zoom-tutto.n_clicks')) {
        const prime = new Map();            // la prima vista annotata di ogni grafico
        Z.storia.forEach(s => { if (!prime.has(s.gd)) prime.set(s.gd, s); });
        Z.storia = [];
        Z.applica([...prime.values()]);
    } else {                                // piano ricalcolato: grafici nuovi
        Z.storia = [];
        Z.pulsanti();
    }
    return window.dash_clientside.no_update;
}"""


def register_callbacks(app):

    # ── Zoom dei grafici: un passo indietro o vista intera ──────────────────
    app.clientside_callback(
        JS_ZOOM,
        Output('pl-zoom-indietro', 'title'),
        Input('pl-risultati', 'children'),
        Input('pl-zoom-indietro', 'n_clicks'),
        Input('pl-zoom-tutto', 'n_clicks'),
    )

    # ── Avviso: i dati scritti non sono più quelli del piano mostrato ───────
    # Nel browser, senza passare dal server: confronta con i dati dell'ultimo clic.
    app.clientside_callback(
        """function(n, ...dati) {
            const ora = JSON.stringify(dati);
            const da = (window.dash_clientside.callback_context.triggered || [])
                .some(t => t.prop_id === 'pl-aggiorna.n_clicks');
            if (!n) { window._plUltimo = null; return ''; }
            if (da) { window._plUltimo = ora; return ''; }
            return window._plUltimo && ora !== window._plUltimo
                ? 'Dati modificati: premi per aggiornare' : '';
        }""",
        Output('pl-da-aggiornare', 'children'),
        Input('pl-aggiorna', 'n_clicks'),
        *_dati_piano(Input),
    )

    # ── I campi e le etichette seguono la composizione del nucleo ───────────
    @app.callback(
        Output({'type': 'pl-campo', 'index': ALL}, 'style'),
        Output({'type': 'pl-etichetta', 'index': ALL}, 'children'),
        Output({'type': 'pl-nota', 'index': ALL}, 'children'),
        Output('pl-box-nome_lei', 'style'),
        Output('pl-box-figli', 'style'),
        Output('pl-box-altri', 'style'),
        *[Output(f'pl-fig{i}-box', 'style') for i in range(2, MAX_FIGLI + 1)],
        *[Output(f'pl-conv{i}-box', 'style') for i in range(1, MAX_CONVIVENTI + 1)],
        Input('pl-composizione', 'data'),
        Input('pl-conv-quanti', 'value'),
        Input('pl-fig-quanti', 'value'),
        Input('pl-nome_lui', 'value'),
        Input('pl-nome_lei', 'value'),
        Input('pl-nome_figlio', 'value'),
    )
    def _campi_visibili(comp, quanti, quanti_fig, n_lui, n_lei, n_figlio):
        comp = comp or []
        nomi = nomi_da(n_lui, n_lei, n_figlio)
        per_id = {c[0]: c for c in CAMPI}

        def visibile(idc):
            chi = per_id[idc][7]
            return (not chi) or (chi in comp)

        # L'ordine dei match pattern non e' quello di CAMPI: lo si legge da
        # ctx.outputs_list, altrimenti si assegnano stili all'elemento sbagliato.
        stili = [{'marginBottom': '9px'} if visibile(o['id']['index']) else {'display': 'none'}
                 for o in ctx.outputs_list[0]]
        etich = [testo(per_id[o['id']['index']][1], nomi) for o in ctx.outputs_list[1]]
        note  = [testo(per_id[o['id']['index']][6], nomi) for o in ctx.outputs_list[2]]
        mostra = {'display': 'block', 'margin': '2px 0 8px 20px'}
        nascondi = {'display': 'none'}
        altri = 'altri' in comp
        righe = [{'display': 'flex'} if altri and i <= (quanti or 1) else nascondi
                 for i in range(1, MAX_CONVIVENTI + 1)]
        figli = 'figlio' in comp
        righe_fig = [{'display': 'flex'} if figli and i <= (quanti_fig or 1) else nascondi
                     for i in range(2, MAX_FIGLI + 1)]
        return (stili, etich, note,
                mostra if 'lei' in comp else nascondi,
                {'display': 'block'} if figli else nascondi,
                mostra if altri else nascondi, *righe_fig, *righe)

    # ── Le tre spunte formano la composizione del nucleo ────────────────────
    @app.callback(
        Output('pl-composizione', 'data'),
        Input('pl-comp-lei', 'value'),
        Input('pl-comp-figlio', 'value'),
        Input('pl-comp-altri', 'value'),
    )
    def _componi(lei, figlio, altri):
        return ([k for k, v in (('lei', lei), ('figlio', figlio), ('altri', altri)) if v])

    # ── Gli scenari disponibili dipendono da chi c'è ────────────────────────
    @app.callback(
        Output('pl-scenario', 'options'),
        Output('pl-scenario', 'value'),
        Input('pl-composizione', 'data'),
        Input('pl-nome_lui', 'value'),
        Input('pl-nome_lei', 'value'),
        Input('pl-nome_figlio', 'value'),
        State('pl-scenario', 'value'),
    )
    def _opzioni_scenario(comp, n_lui, n_lei, n_figlio, scelto):
        comp = comp or []
        scen = scenari_applicabili(comp, nomi_da(n_lui, n_lei, n_figlio))
        valori = [v for v, _ in scen]
        return ([{'label': l, 'value': v} for v, l in scen],
                scelto if scelto in valori else 'base')

    # ── Il portafoglio: misure sui prezzi veri ──────────────────────────────
    @app.callback(
        Output('pl-mercato', 'data'),
        Output('pl-righe-autonomo', 'style'),
        Output('pl-blocco-standard', 'style'),
        Output('pl-righe-standard', 'style'),
        Output('pl-nota-standard', 'children'),
        Output('pl-tk-az', 'value'),
        Output('pl-tk-ob', 'value'),
        Output('pl-rendimento', 'value'),
        Output('pl-volatilita', 'value'),
        Output('pl-rendimento_pens', 'value'),
        Output('pl-volatilita_pens', 'value'),
        Output('pl-nota-dec', 'children'),
        Output('pl-nota-acc', 'children'),
        Input('pl-profilo', 'value'),
        Input('pl-storia', 'value'),
        Input('pl-modifica-std', 'value'),
        Input('pl-tk-az', 'value'),
        Input('pl-tk-ob', 'value'),
        Input('pl-profilo-dec', 'value'),
        Input({'type': 'pl-tk', 'index': ALL}, 'value'),
        Input({'type': 'pl-pk', 'index': ALL}, 'value'),
        # Fino a che il profilo non è misurato il pulsante aspetta: cliccando prima
        # il piano userebbe ancora il rendimento di prima.
        running=[(Output('pl-aggiorna', 'disabled'), True, False)],
    )
    def _mercato(profilo, storia, modifica, tk_az, tk_ob, dec, tickers, pesi):
        mano     = profilo == 'mano'
        standard = profilo not in ('autonomo', 'mano')
        libero   = bool(modifica)
        az = (tk_az or '').strip().upper() or AZIONARIO
        ob = (tk_ob or '').strip().upper() or OBBLIG
        if not libero:
            az, ob = AZIONARIO, OBBLIG

        if mano:        # a piacere: niente da misurare, valgono i due campi
            dati = {'ok': False, 'avvisi': [], 'anni': int(storia or 10), 'dettaglio': []}
        else:
            dati = statistiche(composizione(profilo, tickers, pesi, az, ob), storia or 10)
        dati['profilo'] = profilo
        dati['standard_modificato'] = standard and (az, ob) != (AZIONARIO, OBBLIG)
        applica = bool(dati.get('ok'))
        dati['applicato'] = applica
        if mano:
            nota_acc = 'Scrivi tu rendimento e volatilità degli anni di lavoro.'
        elif applica:
            nota_acc = (f'Misurati sul profilo {NOME_PROFILO.get(profilo, "")}. Puoi '
                        f'correggerli; per sceglierli tu usa «{_A_PIACERE}».')
        else:
            nota_acc = 'Profilo non misurabile ora: restano i due valori scritti.'

        st_auto = {'display': 'block' if profilo == 'autonomo' else 'none'}
        st_bloc = {'margin': '4px 0 6px', 'display': 'block' if standard else 'none'}
        st_righe = {'display': 'block' if libero else 'none'}
        # Tolta la spunta i due campi tornano a vista ai ticker di serie: se
        # restassero scritti quelli sostituiti mostrerebbero un portafoglio che
        # il calcolo non sta piu' usando. Con la spunta attiva non si toccano.
        v_az = no_update if libero or (tk_az or '').strip().upper() == AZIONARIO else AZIONARIO
        v_ob = no_update if libero or (tk_ob or '').strip().upper() == OBBLIG else OBBLIG

        # Rendimento e volatilità degli anni di lavoro si riempiono da soli e
        # restano modificabili: la modifica a mano dura fino al prossimo cambio
        # di profilo. Con «a piacere» non si toccano (no_update).
        rend = round(dati['mu'] * 100, 2) if applica else no_update
        vol  = round(dati['sd'] * 100, 2) if applica else no_update

        # Il portafoglio del decumulo: stessi due strumenti (anche se sostituiti),
        # altre percentuali. La misura passa dalla stessa cache dei prezzi, quindi
        # non costa un secondo download.
        dec = dec or 'cauto'
        nome_dec = NOME_PROFILO.get(dec, '')
        rend_dec = vol_dec = no_update
        dati['decumulo'] = None
        if dec == 'tasso':
            nota_dec = 'Scrivi tu rendimento e volatilità degli anni di pensione.'
        else:
            d2 = statistiche(composizione(dec, [], [], az, ob), storia or 10)
            if d2.get('ok'):
                rend_dec = round(d2['mu'] * 100, 2)
                vol_dec  = round(d2['sd'] * 100, 2)
                dati['decumulo'] = {'profilo': dec, 'nome': nome_dec,
                                    'mu': d2['mu'], 'sd': d2['sd']}
                nota_dec = f'Misurati sul profilo {nome_dec}. Puoi correggerli.'
            else:
                nota_dec = (f'Profilo {nome_dec} non misurabile ora: restano i due valori '
                            'scritti a mano.')

        return (dati, st_auto, st_bloc, st_righe, _nota_standard(az, ob),
                v_az, v_ob, rend, vol, rend_dec, vol_dec, nota_dec, nota_acc)

    # ── Il calcolo ──────────────────────────────────────────────────────────
    @app.callback(
        Output('pl-risultati', 'children'),
        Input('pl-aggiorna', 'n_clicks'),
        *_dati_piano(State),
        running=[(Output('pl-aggiorna', 'disabled'), True, False)],
    )
    def _calcola(_n, scenario, comp, n_lui, n_lei, n_figlio, mercato, dest_risp, dest_pens,
                 quanti, *valori):
        comp = comp or []
        nomi = nomi_da(n_lui, n_lei, n_figlio)
        per_conv = 1 + len(CAMPI_CONVIVENTE)
        grezzi_conv = valori[:MAX_CONVIVENTI * per_conv]
        valori = valori[MAX_CONVIVENTI * per_conv:]
        quanti_fig, valori = valori[0], valori[1:]
        per_fig = 1 + len(CAMPI_FIGLIO_EXTRA)
        grezzi_fig = valori[:(MAX_FIGLI - 1) * per_fig]
        valori = valori[(MAX_FIGLI - 1) * per_fig:]
        # Un campo svuotato dall'utente torna None: si riprende il default, altrimenti
        # il calcolo esploderebbe mentre si sta ancora scrivendo. NON e' cosi' che si
        # toglie una persona dal nucleo: per quello c'e' la spunta.
        p = {c[0]: (c[2] if v is None else float(v)) for c, v in zip(CAMPI, valori)}
        p['simulazioni'] = int(max(200, min(20000, p['simulazioni'])))
        p['_nomi'] = nomi
        p['dest_risp'] = dest_risp if dest_risp in dict(DEST_RISPARMIO) else 'fermo'
        p['_mu_risp'], p['_sd_risp'], p['_risp_misurato'] = rendimento_risparmio(p['dest_risp'])
        p['dest_risp_pens'] = dest_pens if dest_pens in dict(DEST_RISPARMIO) else None
        (p['_mu_risp_pens'], p['_sd_risp_pens'],
         p['_risp_misurato_pens']) = rendimento_risparmio(_dest_pens(p))
        p['_conviventi'] = (conviventi_da(grezzi_conv, quanti) if 'altri' in comp else [])
        p['_figli'] = (righe_da(grezzi_fig, (quanti_fig or 1) - 1, CAMPI_FIGLIO_EXTRA, 'Figlio', 2)
                       if 'figlio' in comp else [])
        totali_persone(p, comp)
        soglia = p['soglia']

        scen = scenari_applicabili(comp, nomi)
        if scenario not in [v for v, _ in scen]:
            scenario = 'base'      # la spunta e' cambiata prima che il dropdown si aggiornasse

        # Finché non c'è nessun importo (patrimonio, redditi, pensioni, spese) non si
        # proietta nulla: scelta dell'utente (21/12/2026).
        base = profilo(p, 'base', comp)
        if p['patrimonio'] <= 0 and not np.any(base['reddito']) and not np.any(base['spesa']):
            return html.Div(_titolo('Inserisci i tuoi dati',
                                    'Scrivi il patrimonio oppure redditi, spese e pensioni, '
                                    'poi premi «Aggiorna il piano».', margine='0'))

        prof = profilo(p, scenario, comp)
        ris  = simula(p, prof)
        offsets, curve = scansione_uscita(p, comp)
        marg = margini(p, scenario, comp, soglia)

        ha_lei = 'lei' in comp
        redditi = p['reddito_lui'] + (p['reddito_lei'] if ha_lei else 0)
        risparmio = (redditi - p['spesa'] + saldo_conviventi(p)) / 12
        ris_pens = risparmio_in_pensione(p, prof, comp)
        _q = lambda d: {'fermo': 'non investito', 'deposito': 'su conto deposito'}.get(
            d, f"profilo {NOME_PROFILO.get(d, '')}")
        quota_txt = ' · ' + _q(p['dest_risp'])
        if _dest_pens(p) != p['dest_risp']:
            quota_txt += ', in pensione ' + _q(_dest_pens(p))
        chiave = 'entrambi' if ha_lei else 'solo'
        primo = prima_uscita(offsets, curve[chiave], soglia)

        ok = ris['prob'] >= soglia
        med = np.percentile(ris['finale'], 50)
        p05 = np.percentile(ris['finale'], 5)

        # L'eta' di TUTTI gli adulti, non solo di lui: la domanda di chi legge e'
        # «io a che eta' smetto», e con due persone le eta' sono due.
        adulti_k = ['lui', 'lei'] if ha_lei else ['lui']
        if primo is None:
            testo_fire, nota_fire = 'mai', f'sotto la soglia del {soglia:.0f}% a ogni età'
        else:
            quando = 'già da oggi' if not primo else f'fra {primo} anni'
            testo_fire = ' e '.join(f"{p[f'eta_{k}'] + primo:.0f}" for k in adulti_k) + ' anni'
            nota_fire = (f"{' e '.join(nomi[k] for k in adulti_k)} — {quando}"
                         if ha_lei else quando)

        # Tutti gli scenari applicabili a confronto, con gli stessi parametri.
        righe = [(lbl.split(' — ')[0],
                  simula(p, profilo(p, v, comp), n=max(1000, p['simulazioni'] // 2)))
                 for v, lbl in scen]
        deboli = [n for n, r in righe if r['prob'] < soglia]

        titolo_fire = ('Possono smettere di lavorare a' if ha_lei
                       else f"{nomi['lui']} può smettere a")

        # L'ordine di lettura: in cima i quattro numeri che rispondono alla domanda
        # («regge? a che eta' si smette? quanto resta alla fine?»), subito sotto la
        # vita intera del capitale — accumulo e poi decumulo fino all'eta' del
        # piano — e solo dopo il portafoglio da solo e la relazione in prosa.
        perc_graf, perc_dett = _blocco_percorso(p, prof, mercato, nomi)
        dati_proi = mercato
        if (mercato or {}).get('profilo') == 'mano':
            # A piacere: il cono si disegna sui due valori scritti dall'utente.
            mu_m, sd_m = p['rendimento'] / 100, p['volatilita'] / 100
            vm, cm = var_modello(mu_m, sd_m)
            dati_proi = {'ok': True, 'profilo': 'mano', 'manuale': True, 'mu': mu_m,
                         'sd': sd_m, 'var_modello': vm, 'cvar_modello': cm,
                         'cagr': (1 + mu_m) / math.sqrt(1 + (sd_m / (1 + mu_m)) ** 2) - 1,
                         'var': None, 'dettaglio': [], 'avvisi': []}
        proi_graf, proi_dett = _blocco_proiezione(p, dati_proi)
        sotto_ventaglio = ('Dal patrimonio di oggi fino ai ' f"{p['orizzonte']:.0f}" ' anni, con '
                           'versamenti, spese, pensioni e imposte. In euro di oggi. '
                           'La linea rossa tratteggiata è il VaR condizionale 95%: anno per '
                           'anno, la media del 5% di simulazioni peggiori col portafoglio scelto.'
                           + (f" · Accumulo al {p['rendimento']:.2f}% per "
                              f"{prof['anno_pens']} anni, poi decumulo al "
                              f"{p['rendimento_pens']:.2f}%".replace('.', ',')
                              if p['rendimento_pens'] != p['rendimento'] else '')
                           + (' · ' + ' · '.join(prof['note']) if prof['note'] else ''))
        nota = {'fontSize': '11.5px', 'color': '#555', 'lineHeight': '1.5', 'margin': '2px 0 10px'}

        # In vista solo i grafici; ogni descrizione sta nella sezione chiusa sotto.
        dettagli = html.Details([
            html.Summary('📄 Descrizioni e dettagli', className='pl-dett-tit'),
            html.Div([
                html.Div('Quando e a quali condizioni il nucleo può smettere di lavorare, '
                         'tenuto conto di fisco, previdenza, eredità da lasciare e degli scenari '
                         'avversi. Dopo ogni modifica premi «Aggiorna il piano».', style=nota),
                _titolo('Riepilogo del piano',
                        'I numeri che rispondono alla domanda: regge o no.', margine='0'),
                html.Div([
                    _card('Piani riusciti', f"{ris['prob']:.1f}%",
                          f"soglia richiesta {soglia:.0f}%", VERDE if ok else ROSSO),
                    _card(titolo_fire, testo_fire, nota_fire,
                          BLU if primo is not None else ROSSO),
                    _card('Patrimonio a fine piano', _eur(med),
                          f"mediana a {p['orizzonte']:.0f} anni, in € di oggi · "
                          f"5° percentile {_eur(p05)}"),
                    _card('Risparmio oggi', _eur(risparmio) + '/mese',
                          'redditi netti meno spese' + quota_txt,
                          BLU if risparmio >= 0 else ROSSO),
                    _card('Risparmio in pensione',
                          (_eur(ris_pens[0]) + '/mese') if ris_pens else '—',
                          (f"pensioni meno spese, fra {ris_pens[1]} anni · € di oggi"
                           if ris_pens else 'oltre l’orizzonte del piano'),
                          BLU if (ris_pens and ris_pens[0] >= 0) else ROSSO),
                ], style={'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap',
                          'marginBottom': '14px'}),

                *([] if all(p[f'pens_{k}'] for k in (['lui', 'lei'] if ha_lei else ['lui'])) else [html.Div([
                    html.Span('⚠ ', style={'color': GIALLO, 'fontWeight': '700'}),
                    html.Span('Pensione non inserita per '
                              + ' e '.join(nomi[k] for k in (['lui', 'lei'] if ha_lei else ['lui'])
                                           if not p[f'pens_{k}'])
                              + ': il calcolo la conta zero. Va presa dalla stima '
                              'dell’estratto conto INPS: è il parametro che sposta di più '
                              'la data di uscita dal lavoro.',
                              style={'color': '#7a5c00'}),
                ], style={'fontSize': '11.5px', 'padding': '8px 12px', 'borderRadius': '8px',
                          'background': '#fdf8ec', 'border': '1px solid #f0e2bd',
                          'marginBottom': '12px', 'lineHeight': '1.5'})]),

                perc_dett,
                _titolo('Crescita e decumulo del capitale', margine='0'),
                html.Div(sotto_ventaglio, style=nota),
                proi_dett,
                relazione(p, comp, nomi, scenario, ris, righe, marg, soglia, offsets, curve,
                          mercato, ris_pens),
                _titolo('Quando si può smettere di lavorare', margine='0'),
                html.Div('Probabilità che il piano regga, al variare della data di uscita. '
                         'Scenario base, parametri correnti.', style=nota),
                _titolo('Tutti gli scenari a confronto'),
                _tabella_scenari(righe, soglia),
                html.Div(
                    ('Scenari che non reggono la soglia: ' + ', '.join(deboli) +
                     '. Sono questi a dire di quanta copertura assicurativa c’è bisogno.')
                    if deboli else
                    'Tutti gli scenari reggono la soglia richiesta.',
                    style={'fontSize': '11px', 'marginTop': '8px', 'padding': '9px 12px',
                           'borderRadius': '8px',
                           'background': '#fdf3f2' if deboli else '#f1f8f4',
                           'color': ROSSO if deboli else VERDE,
                           'border': f"1px solid {'#f3ddda' if deboli else '#d9ece1'}"}),
                _pannello_margini(p, marg, soglia, scenario, comp, nomi),
                _titolo('Metodologia e ipotesi'),
                _metodo(),
            ], className='pl-dett-corpo'),
        ], className='pl-dett')

        return html.Div([
            perc_graf,
            _titolo(f'Crescita e decumulo del capitale — '
                    f"{etichetta_scenario(scenario, comp, nomi)}"),
            dcc.Graph(figure=_fig_ventaglio(p, ris, nomi),
                      config={'displayModeBar': False, 'showTips': False}),
            proi_graf,
            _titolo('Quando si può smettere di lavorare', margine='0'),
            dcc.Graph(figure=_fig_uscita(p, offsets, curve, soglia, nomi),
                      config={'displayModeBar': False, 'showTips': False}),
            dettagli,
        ])
