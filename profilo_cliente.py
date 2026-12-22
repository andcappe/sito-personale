"""
Profilo cliente — test di valutazione (sotto-tab di Clienti).

Riporta le schede del Corso di Educazione Finanziaria, Modulo 1:
  · parte 3  capacità (A1–A6) e tolleranza (B1–B6) al rischio → profilo
  · parte 4  test di competenza V/F (8), autovalutazione per ambito (7),
             desiderio di imparare (D1–D5), di autonomia (E1–E5) → posizionamento

Tutti i punteggi sono calcolati qui (funzioni pure, sotto) e le risposte stanno in
`sessions/<utente>/profilo_cliente.json`, replicato sullo storage persistente come gli
altri file dell'utente. Il pulsante «Applica alla Pianificazione» scrive il profilo
di rischio nei due selettori di Indipendenza Finanziaria (`pl-profilo`, `pl-profilo-dec`).
"""
import json
from datetime import datetime

from dash import html, dcc, Input, Output, State, no_update
from dash.exceptions import PreventUpdate

import data_core

BLU = '#1a3a6b'

# ─────────────────────────────────────────────────────────────────────────────
# Domande (testo identico alle schede del corso)
# ─────────────────────────────────────────────────────────────────────────────
CAPACITA = [
    ('A1', 'Entro quanto tempo mi serve il denaro che sto per investire?',
     ['meno di 3 anni', '3 – 10 anni', '10 – 20 anni', 'oltre 20 anni']),
    ('A2', 'Quanto è stabile il mio reddito?',
     ['molto variabile o incerto', 'abbastanza stabile, un solo reddito',
      'stabile, due redditi', 'molto stabile e con ampi margini']),
    ('A3', 'Ho un fondo di emergenza?',
     ['non ce l’ho', 'meno di 3 mesi di spese essenziali', 'da 3 a 6 mesi',
      'completo rispetto al mio profilo (6 mesi o più)']),
    ('A4', 'Se questo capitale perdesse il 30%, i miei obiettivi essenziali salterebbero?',
     ['sì, sicuramente', 'probabilmente sì', 'in parte, potrei rinviarli',
      'no, non cambierebbero']),
    ('A5', 'Quanto pesano i miei impegni fissi (mutuo, rate, figli a carico) sul reddito?',
     ['molto alti', 'alti', 'medi', 'bassi']),
    ('A6', 'Il mio tasso di risparmio netto',
     ['meno del 5%', '5 – 10%', '10 – 20%', 'oltre il 20%']),
]
TOLLERANZA = [
    ('B1', 'Il mio portafoglio perde il 20% in tre mesi. Che cosa faccio?',
     ['vendo tutto', 'vendo una parte', 'non faccio niente', 'ne approfitto per comprare']),
    ('B2', 'Quale perdita temporanea massima potrei sopportare senza perdere il sonno?',
     ['fino al 5%', 'fino al 10%', 'fino al 20%', '30% o più']),
    ('B3', 'Qual è la frase che mi rappresenta di più?',
     ['non voglio perdere nulla', 'accetto poco rischio per un rendimento modesto',
      'accetto oscillazioni per rendimenti più alti',
      'voglio il massimo, anche con forti perdite']),
    ('B4', 'Ho esperienza di investimenti?',
     ['nessuna', 'solo conti e titoli di Stato', 'fondi e ETF',
      'azioni e altri strumenti per più anni, anche durante un crollo']),
    ('B5', 'Con 10.000 € in un anno, quale intervallo di risultati sceglierei?',
     ['tra 9.500 € e 10.800 €', 'tra 8.500 € e 12.500 €', 'tra 7.000 € e 14.500 €',
      'tra 5.500 € e 17.000 €']),
    ('B6', 'Dopo un calo del 30% servono 3 anni per recuperare. Io…',
     ['non lo accetterei', 'starei a disagio e probabilmente venderei',
      'resisterei con fatica', 'resisterei con serenità']),
]
# (testo, risposta corretta, spiegazione)
TEST = [
    ('Se i tassi di mercato salgono, il prezzo di un BTP già in circolazione tende a scendere.',
     'V', 'I nuovi titoli offrono di più, quindi i vecchi perdono valore.'),
    ('Il TER indica il costo annuo di gestione di un fondo o di un ETF.',
     'V', 'Il TER (Total Expense Ratio) è il costo annuo, in percentuale.'),
    ('Dopo una perdita del 50% basta un guadagno del 50% per tornare in pari.',
     'F', 'Dopo −50% serve +100% (1 ÷ 0,50 − 1).'),
    ('Un ETF azionario globale elimina il rischio di mercato.',
     'F', 'Elimina il rischio specifico, non il rischio di mercato.'),
    ('Le cedole dei titoli di Stato italiani sono tassate al 12,5%, contro il 26% di azioni ed ETF.',
     'V', '12,5% sui titoli di Stato, 26% su azioni, ETF e obbligazioni societarie (da verificare sulla norma vigente).'),
    ('Un certificato «a capitale protetto» non è esposto al rischio che l’emittente fallisca.',
     'F', 'Il capitale è protetto solo se l’emittente è solvente: rischio emittente.'),
    ('Il fondo di emergenza va investito in azioni per battere l’inflazione.',
     'F', 'Serve in caso di imprevisto, anche quando i mercati scendono.'),
    ('Un’obbligazione a 30 anni è più sensibile alle variazioni dei tassi di una a 2 anni.',
     'V', 'Maggiore duration, maggiore sensibilità ai tassi.'),
]
AMBITI = ['Bilancio e liquidità', 'Obbligazioni e titoli di Stato', 'Fondi, ETF e costi',
          'Azioni e diversificazione', 'Fisco', 'Previdenza',
          'Mercati e contesto macro (tassi, inflazione, geopolitica)']
LIVELLI = [(1, '1 Principiante'), (2, '2 Base'), (3, '3 Intermedio'), (4, '4 Avanzato')]
NOME_LIVELLO = {1: 'Principiante', 2: 'Base', 3: 'Intermedio', 4: 'Avanzato'}
IMPARARE = [
    ('D1', 'Quanto tempo posso dedicare ogni settimana a studiare e seguire i miei investimenti?',
     ['meno di 30 minuti', '30 – 60 minuti', '1 – 2 ore', 'più di 2 ore']),
    ('D2', 'Quando incontro un termine finanziario che non conosco…',
     ['lo ignoro', 'chiedo a qualcuno', 'lo cerco quando serve', 'lo approfondisco sempre']),
    ('D3', 'Seguire notizie su mercati, tassi e geopolitica…',
     ['mi annoia', 'lo faccio saltuariamente', 'lo faccio con regolarità',
      'lo faccio con interesse e cerco di capirne le cause']),
    ('D4', 'Sono disposto a frequentare corsi e a leggere libri o relazioni?',
     ['no', 'poco', 'sì', 'molto volentieri']),
    ('D5', 'Un calo di mercato per me è…',
     ['solo un problema', 'un fastidio', 'un’occasione per capire',
      'un’occasione per imparare e agire con metodo']),
]
AUTONOMIA = [
    ('E1', 'Chi voglio che decida sulle scelte di investimento?',
     ['un esperto, io approvo', 'in gran parte un esperto', 'io, con un confronto',
      'io, da solo']),
    ('E2', 'Eseguire operazioni (acquisti, ribilanciamenti, adempimenti fiscali) per me è…',
     ['un peso', 'accettabile', 'piacevole', 'una passione']),
    ('E3', 'Quanto tempo posso dedicare ogni mese alla gestione (esclusi studio e notizie)?',
     ['meno di 1 ora', '1 – 3 ore', '3 – 6 ore', 'più di 6 ore']),
    ('E4', 'Se il mio giudizio contrasta con quello di un esperto…',
     ['seguo l’esperto', 'tendo a seguire l’esperto', 'ne discuto e decido io',
      'seguo il mio giudizio']),
    ('E5', 'Quanto sono disposto a lasciare che un’altra persona scelga per me gli strumenti?',
     ['completamente', 'in gran parte', 'in parte', 'per nulla']),
]

# Profili del corso → (nome, azionario massimo %, profilo di Indipendenza Finanziaria)
# Le sigle di destra sono le chiavi di pianificazione.PROFILI (20/40/60/80/100% azioni).
PROFILI_RISCHIO = [
    (9,  'Prudente',   20,  'cauto'),
    (13, 'Moderato',   40,  'prudente'),
    (17, 'Bilanciato', 60,  'moderato'),
    (21, 'Dinamico',   80,  'attivo'),
    (24, 'Aggressivo', 100, 'dinamico'),
]
PERDITA_MAX_B2 = {1: 5, 2: 10, 3: 20, 4: 30}      # % di perdita temporanea accettata

# Massimo azionario per orizzonte (anni, fino a, %)
MAX_ORIZZONTE = [(3, 10), (5, 30), (10, 50), (20, 70), (10 ** 6, 90)]
N_OBIETTIVI = 5


# ─────────────────────────────────────────────────────────────────────────────
# Calcoli (funzioni pure)
# ─────────────────────────────────────────────────────────────────────────────
def _somma(r, ids):
    """Somma dei punteggi 1–4; None se manca anche una sola risposta."""
    v = [r.get(i) for i in ids]
    if any(x not in (1, 2, 3, 4) for x in v):
        return None
    return sum(v)


def profilo_da_punteggio(p):
    for tetto, nome, az, chiave in PROFILI_RISCHIO:
        if p <= tetto:
            return nome, az, chiave
    return PROFILI_RISCHIO[-1][1:]


def max_azionario_orizzonte(anni, emergenza=False):
    if emergenza:
        return 0
    for tetto, m in MAX_ORIZZONTE:
        if anni <= tetto:
            return m
    return 90


def anni_it(a):
    return f'{a:g} ' + ('anno' if a == 1 else 'anni')


def livello_test(punti):
    return 1 if punti <= 2 else 2 if punti <= 4 else 3 if punti <= 6 else 4


def posizionamento(punti_test, autonomia):
    alte = punti_test >= 5
    alta = autonomia >= 13
    if alta:
        return 'Autonomo evoluto' if alte else 'Autonomo in formazione'
    return 'Assistito selettivo' if alte else 'Assistito guidato'


DESCRIZIONE_POS = {
    'Autonomo in formazione': 'Vuole gestire da sé ma le competenze sono ancora da costruire: '
                              'serve un percorso di studio e un controllo periodico di un esperto indipendente.',
    'Autonomo evoluto': 'Competenze e voglia di decidere sono alte: può gestire in autonomia, '
                        'con revisioni periodiche e attenzione ai propri automatismi.',
    'Assistito guidato': 'Competenze e autonomia basse: conviene affidarsi a un professionista '
                         'con mandato e regole chiare, costruendo nel tempo la consapevolezza.',
    'Assistito selettivo': 'Competenze buone ma poca voglia di gestire: delega l’esecuzione '
                           'e mantiene il controllo sulle scelte strategiche.',
}


def calcola(r):
    """r = dict di risposte. Restituisce tutte le misure disponibili (None se incomplete)."""
    out = {}
    C = _somma(r, [d[0] for d in CAPACITA])
    T = _somma(r, [d[0] for d in TOLLERANZA])
    out['C'], out['T'] = C, T
    if C is not None and T is not None:
        m = min(C, T)
        nome, az, chiave = profilo_da_punteggio(m)
        out.update(punteggio=m, profilo=nome, az_max=az, chiave=chiave,
                   limitante='capacità' if C < T else 'tolleranza' if T < C else 'entrambe')
        b2 = r.get('B2')
        out['perdita_max'] = PERDITA_MAX_B2.get(b2)
        pat = r.get('patrimonio')
        if pat and out['perdita_max'] is not None:
            out['perdita_euro'] = pat * out['perdita_max'] / 100.0
    # competenze
    ris = [r.get(f't{i}') for i in range(len(TEST))]
    if all(x in ('V', 'F') for x in ris):
        sbagliate = [i for i, x in enumerate(ris) if x != TEST[i][1]]
        out['test'] = len(TEST) - len(sbagliate)
        out['sbagliate'] = sbagliate
        out['liv_misurato'] = livello_test(out['test'])
    auto = [r.get(f'c{i}') for i in range(len(AMBITI))]
    if all(x in (1, 2, 3, 4) for x in auto):
        media = sum(auto) / len(auto)
        out['media_auto'] = media
        out['liv_dichiarato'] = int(media + 0.5)           # arrotondamento «da scuola»
        if 'liv_misurato' in out:
            out['divario'] = out['liv_dichiarato'] - out['liv_misurato']
    D = _somma(r, [d[0] for d in IMPARARE])
    E = _somma(r, [d[0] for d in AUTONOMIA])
    out['D'], out['E'] = D, E
    if 'test' in out and E is not None:
        out['posizione'] = posizionamento(out['test'], E)
    # un rischio per ogni obiettivo
    ob = []
    for i in range(N_OBIETTIVI):
        nome, anni = r.get(f'ob_nome{i}'), r.get(f'ob_anni{i}')
        if nome and anni is not None and 'az_max' in out:
            emerg = 'emergenza' in str(nome).lower()
            mo = max_azionario_orizzonte(float(anni), emerg)
            ob.append((nome, float(anni), mo, out['az_max'], min(mo, out['az_max'])))
    out['obiettivi'] = ob
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Persistenza per utente
# ─────────────────────────────────────────────────────────────────────────────
def _percorso(utente=None):
    u = utente or data_core.get_username()
    return data_core.ROOT / 'sessions' / u / 'profilo_cliente.json'


def carica(utente=None):
    try:
        with open(_percorso(utente)) as f:
            return json.load(f)
    except Exception:
        return {}


def salva(risposte, utente=None):
    d = dict(risposte, aggiornato=datetime.now().isoformat(timespec='seconds'))
    return data_core.write_json_atomic(_percorso(utente), d)


# ─────────────────────────────────────────────────────────────────────────────
# Matrice del tipo di cliente (competenze × autonomia) e sintesi per la scheda utente
# ─────────────────────────────────────────────────────────────────────────────
# righe = autonomia (alta, bassa); colonne = competenze (basse, alte)
MATRICE = [
    ('Autonomia alta (13–20)', ['Autonomo in formazione', 'Autonomo evoluto']),
    ('Autonomia bassa (5–12)', ['Assistito guidato', 'Assistito selettivo']),
]
COL_MATRICE = ['Competenze basse (test 0–4)', 'Competenze alte (test 5–8)']


def matrice(attivo=None):
    """La matrice 2×2 come tabella Dash; la casella del cliente è evidenziata."""
    testa = html.Thead(html.Tr([html.Th('')] + [html.Th(c) for c in COL_MATRICE]))
    corpo = [html.Tr([html.Th(etich, className='pc-riga')] + [
        html.Td(c, className='pc-attiva' if c == attivo else '') for c in celle])
        for etich, celle in MATRICE]
    return html.Table([testa, html.Tbody(corpo)], className='pc-matrice')


def sintesi(utente):
    """Per l'elenco admin: (profilo di rischio, posizionamento) o None se il cliente
    non ha mai salvato risposte."""
    r = carica(utente)
    if not r:
        return None
    o = calcola(r)
    return {'profilo': o.get('profilo'), 'az_max': o.get('az_max'),
            'posizione': o.get('posizione'), 'test': o.get('test'),
            'aggiornato': r.get('aggiornato')}


def scheda_html(utente, e):
    """La sezione «Profilo cliente — Test» della pagina utente dell'admin (HTML)."""
    r = carica(utente)
    if not r:
        return ('<h2>Profilo cliente — Test</h2>'
                '<div class="nota">Questo utente non ha ancora compilato i test '
                '(Clienti › Profilo cliente — Test).</div>')
    o = calcola(r)

    def cella(k, v, nota=''):
        return (f'<div class="stat-card"><div class="num" style="font-size:20px">{e(v)}</div>'
                f'<div class="lbl">{e(k)}{(" · " + e(nota)) if nota else ""}</div></div>')

    carte = []
    if 'profilo' in o:
        carte.append(cella('Profilo di rischio', o['profilo'],
                           f'azionario fino al {o["az_max"]}% · C {o["C"]} · T {o["T"]}'))
        if o.get('perdita_max') is not None:
            v = f'{o["perdita_max"]}%' + (f' = {o["perdita_euro"]:,.0f} €'.replace(',', '.')
                                          if 'perdita_euro' in o else '')
            carte.append(cella('Perdita massima accettata', v))
    if 'test' in o:
        carte.append(cella('Test competenze', f'{o["test"]} / 8',
                           f'livello {NOME_LIVELLO[o["liv_misurato"]]}'))
    if 'divario' in o:
        carte.append(cella('Divario di fiducia', f'{o["divario"]:+d}',
                           f'dichiarato {o["liv_dichiarato"]} − misurato {o["liv_misurato"]}'))
    if o.get('D') is not None:
        carte.append(cella('Desiderio di imparare', f'{o["D"]} / 20'))
    if o.get('E') is not None:
        carte.append(cella('Desiderio di autonomia', f'{o["E"]} / 20'))
    if 'posizione' in o:
        carte.append(cella('Posizionamento', o['posizione']))

    attivo = o.get('posizione')
    st_td = 'padding:8px 10px;border:1px solid rgba(255,255,255,.25);text-align:center;font-size:12px'
    st_on = st_td + ';background:#0f6e6e;color:#fff;font-weight:700'
    m = '<table style="border-collapse:collapse;margin:10px 0"><tr><td></td>' + ''.join(
        f'<td style="font-size:11px;text-align:center;opacity:.7">{e(c)}</td>' for c in COL_MATRICE) + '</tr>'
    for etich, celle in MATRICE:
        m += (f'<tr><td style="font-size:11px;text-align:right;opacity:.7;padding-right:8px">{e(etich)}</td>'
              + ''.join(f'<td style="{st_on if c == attivo else st_td}">{e(c)}</td>' for c in celle)
              + '</tr>')
    m += '</table>'

    righe_ob = ''.join(
        f'<tr><td>{e(n)}</td><td class="num">{anni_it(a)}</td><td class="num">{mo}%</td>'
        f'<td class="num">{mp}%</td><td class="num"><b>{mn}%</b></td></tr>'
        for n, a, mo, mp, mn in o.get('obiettivi', []))
    tab_ob = ('<h3>Obiettivi dei clienti</h3><table><thead><tr><th>Obiettivo</th>'
              '<th class="num">Orizzonte</th><th class="num">Max da orizzonte</th>'
              '<th class="num">Max da profilo</th><th class="num">Azionario massimo</th>'
              f'</tr></thead><tbody>{righe_ob}</tbody></table>') if righe_ob else ''
    da_studiare = ''
    if o.get('sbagliate'):
        da_studiare = ('<div class="nota">Test sbagliati, da approfondire: '
                       + ' · '.join(f'{i + 1}. {e(TEST[i][2])}' for i in o['sbagliate']) + '</div>')
    agg = e(r.get('aggiornato', ''))
    return (f'<h2>Profilo cliente — Test</h2>'
            f'<div class="nota">Compilato da Clienti › Profilo cliente — Test. '
            f'Ultimo salvataggio: {agg}.</div>'
            f'<div class="stats">{"".join(carte)}</div>{m}{da_studiare}{tab_ob}')


# ─────────────────────────────────────────────────────────────────────────────
# Stile (messo nell'index_string di Clienti, fondipensione/app.py)
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
  .pc-pagina { max-width: 1240px; margin: 0 auto; font-family: Inter, sans-serif; }
  .pc-titolo { font-size: 20px; font-weight: 700; color: #1a3a6b; margin: 0 0 2px; }
  .pc-sotto { font-size: 12.5px; color: #5a6b85; margin: 0 0 14px; line-height: 1.5; }
  .pc-card { background: #fff; border: 1px solid #dde5f0; border-radius: 10px;
             box-shadow: 0 1px 3px rgba(26,58,107,.06); padding: 16px 18px; margin: 0 0 14px;
             box-sizing: border-box; }
  .pc-card-tit { display: flex; align-items: center; gap: 9px; font-size: 14.5px;
                 font-weight: 700; color: #1a3a6b; margin: 0 0 4px; }
  .pc-num { display: inline-flex; align-items: center; justify-content: center; width: 22px;
            height: 22px; border-radius: 50%; background: #1a3a6b; color: #fff; font-size: 11.5px;
            flex: 0 0 22px; }
  .pc-card-nota { font-size: 11.5px; color: #7a889c; margin: 0 0 8px 31px; line-height: 1.45; }
  .pc-gruppo { font-size: 11px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
               color: #0f6e6e; margin: 4px 2px 8px; padding-bottom: 4px;
               border-bottom: 2px solid #0f6e6e; }
  .pc-colonne { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px;
                align-items: start; }
  .pc-hero { border-top: 4px solid #1a3a6b; }
  .pc-tessere { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
                gap: 10px; margin-top: 8px; }
  .pc-tessera { background: #f5f8fc; border-radius: 8px; padding: 9px 12px;
                border-left: 4px solid #1a3a6b; }
  .pc-tessera.pc-vuota { border-left-color: #c3ccd9; }
  .pc-tessera.pc-verde { border-left-color: #0f6e6e; background: #eaf5f4; }
  .pc-tessera.pc-rossa { border-left-color: #b3261e; background: #fdeeed; }
  .pc-t-lbl { font-size: 10.5px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
              color: #6b7a90; }
  .pc-t-val { font-size: 19px; font-weight: 700; color: #1a3a6b; line-height: 1.25; margin: 1px 0; }
  .pc-vuota .pc-t-val { color: #aab4c3; }
  .pc-t-nota { font-size: 11px; color: #5a6b85; line-height: 1.35; }
  .pc-avanza { height: 6px; background: #e6ecf4; border-radius: 3px; overflow: hidden;
               margin: 6px 0 2px; }
  .pc-avanza > div { height: 100%; background: #0f6e6e; transition: width .3s; }
  .pc-avanza-txt { font-size: 11px; color: #6b7a90; }
  .pc-hero-corpo { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 20px;
                   align-items: start; margin-top: 4px; }
  .pc-sub { font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
            color: #6b7a90; margin: 12px 0 4px; }
  .pc-matrice { border-collapse: separate; border-spacing: 4px; width: 100%; table-layout: fixed; }
  .pc-matrice th { font-size: 10.5px; font-weight: 600; color: #7a889c; text-align: center;
                   padding: 2px 4px; }
  .pc-matrice th.pc-riga { text-align: right; width: 22%; }
  .pc-matrice td { text-align: center; font-size: 12.5px; padding: 12px 6px; background: #f1f4f9;
                   color: #5a6b85; border-radius: 6px; border: 1px solid #e0e6ef; }
  .pc-matrice td.pc-attiva { background: #0f6e6e; color: #fff; font-weight: 700;
                             border-color: #0f6e6e; box-shadow: 0 2px 6px rgba(15,110,110,.35); }
  .pc-descr { font-size: 12.5px; color: #2c3a50; line-height: 1.5; margin-top: 8px;
              padding: 8px 10px; background: #f5f8fc; border-radius: 6px; }
  .pc-ripasso { font-size: 11.5px; color: #5a6b85; line-height: 1.5; margin-top: 8px; }
  .pc-azioni { display: flex; align-items: center; gap: 12px; margin-top: 12px;
               padding-top: 12px; border-top: 1px solid #e6ecf4; flex-wrap: wrap; }
  .pc-btn { background: #1a3a6b; color: #fff; border: none; border-radius: 6px; padding: 9px 18px;
            font-size: 13px; font-weight: 700; cursor: pointer; }
  .pc-btn:hover { background: #12294d; }
  .pc-esito { font-size: 12px; color: #0f6e6e; }
  .pc-obiettivi { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.4fr); gap: 22px;
                  align-items: start; }
  .pc-ob-riga { display: grid; grid-template-columns: 1fr 74px; gap: 8px; margin-bottom: 6px; }
  .pc-ob-riga input, .pc-patr input { width: 100%; padding: 7px 9px; font-size: 12.5px;
                  border: 1px solid #ccd6e4; border-radius: 6px; box-sizing: border-box;
                  font-family: Inter, sans-serif; }
  .pc-ob-riga input:focus, .pc-patr input:focus { outline: none; border-color: #1a3a6b;
                  box-shadow: 0 0 0 2px rgba(26,58,107,.15); }
  .pc-tab { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .pc-tab th { text-align: left; font-size: 10.5px; letter-spacing: .05em; text-transform: uppercase;
               color: #6b7a90; font-weight: 600; padding: 4px 8px; border-bottom: 2px solid #e0e6ef; }
  .pc-tab td { padding: 8px; border-bottom: 1px solid #edf1f7; color: #2c3a50; }
  .pc-tab .pc-r { text-align: right; font-variant-numeric: tabular-nums; }
  .pc-barra { display: inline-block; vertical-align: middle; width: 70px; height: 7px;
              background: #e6ecf4; border-radius: 4px; overflow: hidden; margin-right: 6px; }
  .pc-barra > span { display: block; height: 100%; background: #0f6e6e; }
  .pc-vuoto { font-size: 12.5px; color: #8a96a8; padding: 14px 10px; background: #f5f8fc;
              border-radius: 8px; line-height: 1.5; }
  .pc-dom { padding: 9px 0 10px; border-top: 1px solid #edf1f7; }
  .pc-dom:first-of-type { border-top: none; }
  .pc-dom-t { font-size: 12.5px; font-weight: 600; color: #1f2d44; margin-bottom: 6px; line-height: 1.4; }
  .pc-dom-t b { color: #1a3a6b; margin-right: 4px; }
  .pc-radio label { display: flex; align-items: center; gap: 8px; margin: 0 0 4px;
                    padding: 6px 10px; border: 1px solid #dfe6f0; border-radius: 6px;
                    font-size: 12.3px; color: #33425a; cursor: pointer; background: #fff; }
  .pc-radio label:hover { background: #f3f7fc; border-color: #b8c7dd; }
  .pc-radio label:has(input:checked) { background: #e6f2f1; border-color: #0f6e6e;
                    color: #0b4f4f; font-weight: 600; }
  .pc-radio input { margin: 0 8px 0 0 !important; accent-color: #0f6e6e; flex: 0 0 auto; }
  .pc-vf { display: flex; gap: 8px; }
  .pc-vf label { flex: 0 0 auto; min-width: 90px; justify-content: center; }
  .pc-amb { display: flex; align-items: center; gap: 10px; padding: 5px 0;
            border-top: 1px solid #edf1f7; }
  .pc-amb:first-of-type { border-top: none; }
  .pc-amb-n { flex: 1; font-size: 12.5px; color: #33425a; }
  .pc-patr { margin-top: 12px; padding-top: 10px; border-top: 1px solid #edf1f7; max-width: 240px; }
  @media (max-width: 1000px) {
    .pc-colonne, .pc-hero-corpo, .pc-obiettivi { grid-template-columns: minmax(0, 1fr); }
  }
"""

# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────
def _card(num, titolo, figli, nota=None):
    testa = html.Div([html.Span(str(num), className='pc-num') if num else None, titolo],
                     className='pc-card-tit')
    return html.Div([testa] + ([html.Div(nota, className='pc-card-nota')] if nota else [])
                    + figli, className='pc-card')


def _domanda(idc, testo, opzioni, valore):
    return html.Div([
        html.Div([html.B(idc), testo], className='pc-dom-t'),
        dcc.RadioItems(id=f'pc-{idc}', value=valore, className='pc-radio',
                       options=[{'label': o, 'value': i + 1} for i, o in enumerate(opzioni)]),
    ], className='pc-dom')


def layout():
    r = carica()
    rischio = [
        html.Div('Profilo di rischio', className='pc-gruppo'),
        _card(1, 'Capacità di rischio', [_domanda(i, t, o, r.get(i)) for i, t, o in CAPACITA],
              'Quanto posso permettermi di rischiare.'),
        _card(2, 'Tolleranza alle perdite',
              [_domanda(i, t, o, r.get(i)) for i, t, o in TOLLERANZA] + [
                  html.Div([
                      html.Div('Patrimonio finanziario investito o da investire (€)',
                               className='pc-dom-t'),
                      dcc.Input(id='pc-patrimonio', type='number', min=0, step=1000, debounce=True,
                                value=r.get('patrimonio')),
                      html.Div('Serve a tradurre la perdita massima accettata in euro.',
                               className='pc-card-nota', style={'margin': '4px 0 0'}),
                  ], className='pc-patr')],
              'Quanto riesco a sopportare, anche emotivamente.'),
    ]
    competenze = [
        html.Div('Competenze e stile di gestione', className='pc-gruppo'),
        _card(3, 'Test di competenza', [
            html.Div([
                html.Div([html.B(f'{i + 1}.'), t[0]], className='pc-dom-t'),
                dcc.RadioItems(id=f'pc-t{i}', value=r.get(f't{i}'), className='pc-radio pc-vf',
                               options=[{'label': 'Vero', 'value': 'V'},
                                        {'label': 'Falso', 'value': 'F'}]),
            ], className='pc-dom') for i, t in enumerate(TEST)],
            'Vero o falso: 1 punto per ogni risposta corretta.'),
        _card(4, 'Autovalutazione', [
            html.Div([
                html.Span(a, className='pc-amb-n'),
                dcc.Dropdown(id=f'pc-c{i}', value=r.get(f'c{i}'), clearable=True,
                             searchable=False, placeholder='livello',
                             options=[{'label': l, 'value': v} for v, l in LIVELLI],
                             style={'width': '150px', 'fontSize': '12px'}),
            ], className='pc-amb') for i, a in enumerate(AMBITI)],
            'Il livello che penso di avere in ogni ambito.'),
        _card(5, 'Desiderio di imparare',
              [_domanda(i, t, o, r.get(i)) for i, t, o in IMPARARE]),
        _card(6, 'Desiderio di autonomia',
              [_domanda(i, t, o, r.get(i)) for i, t, o in AUTONOMIA]),
    ]
    obiettivi = _card(None, 'Obiettivi dei clienti', [
        html.Div([
            html.Div([
                html.Div('Scrivi gli obiettivi e fra quanti anni servono.', className='pc-sub',
                         style={'marginTop': '0'}),
                *[html.Div([
                    dcc.Input(id=f'pc-ob_nome{i}', type='text', value=r.get(f'ob_nome{i}'),
                              placeholder=f'Obiettivo {i + 1}', debounce=True),
                    dcc.Input(id=f'pc-ob_anni{i}', type='number', min=0, step=1, debounce=True,
                              value=r.get(f'ob_anni{i}'), placeholder='anni'),
                ], className='pc-ob-riga') for i in range(N_OBIETTIVI)],
                html.Div('Se il nome contiene «emergenza» l’azionario massimo è 0%.',
                         className='pc-card-nota', style={'margin': '2px 0 0'}),
            ]),
            html.Div(id='pc-obiettivi'),
        ], className='pc-obiettivi'),
    ], 'Per ogni obiettivo l’azionario massimo è il più basso fra quello consentito '
       'dall’orizzonte e quello del profilo di rischio.')
    return html.Div([
        dcc.Store(id='pc-esito'),
        html.Div('Profilo cliente — Test', className='pc-titolo'),
        html.Div('Rispondi con sincerità: nelle sezioni 1 e 3–6 non esistono risposte giuste. '
                 'Punteggi, profilo e obiettivi si calcolano da soli e le risposte vengono '
                 'salvate nel profilo.', className='pc-sotto'),
        html.Div([
            html.Div('Profilo del cliente', className='pc-card-tit'),
            html.Div(id='pc-riepilogo'),
            html.Div([
                html.Button('Applica alla Pianificazione', id='pc-applica', n_clicks=0,
                            className='pc-btn'),
                html.Span(id='pc-applica-esito', className='pc-esito'),
            ], className='pc-azioni'),
        ], className='pc-card pc-hero'),
        obiettivi,
        html.Div([html.Div(rischio), html.Div(competenze)], className='pc-colonne'),
    ], className='pc-pagina')


# ─────────────────────────────────────────────────────────────────────────────
# Riepilogo
# ─────────────────────────────────────────────────────────────────────────────
def _tessera(titolo, valore, nota='', tono=''):
    return html.Div([
        html.Div(titolo, className='pc-t-lbl'),
        html.Div(valore, className='pc-t-val'),
        html.Div(nota, className='pc-t-nota'),
    ], className='pc-tessera' + (f' pc-{tono}' if tono else ''))


def riepilogo(o, fatte=0, totale=1):
    t = []
    if 'profilo' in o:
        t.append(_tessera('Profilo di rischio', o['profilo'],
                          f'azionario fino al {o["az_max"]}% · C {o["C"]} · T {o["T"]} '
                          f'(limita la {o["limitante"]})', 'verde'))
        if o.get('perdita_max') is not None:
            v = f'{o["perdita_max"]}%'
            if 'perdita_euro' in o:
                v += f' = {o["perdita_euro"]:,.0f} €'.replace(',', '.')
            t.append(_tessera('Perdita massima accettata', v))
    else:
        t.append(_tessera('Profilo di rischio', '—', 'completa le sezioni 1 e 2', 'vuota'))
    if 'test' in o:
        t.append(_tessera('Competenze (test)', f'{o["test"]} / 8',
                          f'livello {o["liv_misurato"]} · {NOME_LIVELLO[o["liv_misurato"]]}'))
    else:
        t.append(_tessera('Competenze (test)', '—', 'completa il test', 'vuota'))
    if 'divario' in o:
        d = o['divario']
        t.append(_tessera('Divario di fiducia', f'{d:+d}',
                          f'dichiarato {o["liv_dichiarato"]} − misurato {o["liv_misurato"]} · '
                          + ('si crede più competente' if d > 0 else
                             'si sottovaluta' if d < 0 else 'coerente'),
                          'rossa' if d > 0 else ''))
    if o.get('D') is not None:
        t.append(_tessera('Desiderio di imparare', f'{o["D"]} / 20',
                          'alto' if o['D'] >= 13 else 'basso'))
    if o.get('E') is not None:
        t.append(_tessera('Desiderio di autonomia', f'{o["E"]} / 20',
                          'alta' if o['E'] >= 13 else 'bassa'))

    perc = int(100 * fatte / totale)
    avanza = html.Div([
        html.Div(html.Div(style={'width': f'{perc}%'}), className='pc-avanza'),
        html.Div(f'{fatte} risposte su {totale}' + (' · completo' if fatte == totale else ''),
                 className='pc-avanza-txt'),
    ])
    destra = [html.Div('Tipo di cliente', className='pc-sub', style={'marginTop': '0'}),
              matrice(o.get('posizione'))]
    if 'posizione' in o:
        destra.append(html.Div([html.B(o['posizione'] + '. '), DESCRIZIONE_POS[o['posizione']]],
                               className='pc-descr'))
    else:
        destra.append(html.Div('La casella si colora dopo il test di competenza e le domande '
                               'sull’autonomia.', className='pc-descr'))
    if o.get('sbagliate'):
        destra.append(html.Div('Da approfondire (test): ' + ' · '.join(
            f'{i + 1}. {TEST[i][2]}' for i in o['sbagliate']), className='pc-ripasso'))
    return [avanza, html.Div([html.Div(t, className='pc-tessere'), html.Div(destra)],
                             className='pc-hero-corpo')]


def tabella_obiettivi(o):
    """La sezione «Obiettivi dei clienti»: azionario massimo per obiettivo."""
    if 'az_max' not in o:
        return html.Div('Completa le sezioni 1 e 2 per calcolare il profilo, poi scrivi gli '
                        'obiettivi: qui compare l’azionario massimo di ciascuno.',
                        className='pc-vuoto')
    if not o.get('obiettivi'):
        return html.Div(f'Profilo {o["profilo"]}: azionario fino al {o["az_max"]}%. Scrivi '
                        'almeno un obiettivo con i suoi anni per vedere il limite di ciascuno.',
                        className='pc-vuoto')
    testa = html.Thead(html.Tr([html.Th('Obiettivo'), html.Th('Orizzonte', className='pc-r'),
                                html.Th('Da orizzonte', className='pc-r'),
                                html.Th('Da profilo', className='pc-r'),
                                html.Th('Azionario massimo')]))
    righe = []
    for nome, anni, mo, mp, mn in o['obiettivi']:
        righe.append(html.Tr([
            html.Td(html.B(nome)), html.Td(anni_it(anni), className='pc-r'),
            html.Td(f'{mo}%', className='pc-r'), html.Td(f'{mp}%', className='pc-r'),
            html.Td([html.Span(html.Span(style={'width': f'{mn}%'}), className='pc-barra'),
                     html.B(f'{mn}%')])]))
    return html.Table([testa, html.Tbody(righe)], className='pc-tab')


# ─────────────────────────────────────────────────────────────────────────────
# Callback
# ─────────────────────────────────────────────────────────────────────────────
_CHIAVI = ([d[0] for d in CAPACITA] + [d[0] for d in TOLLERANZA]
           + [f't{i}' for i in range(len(TEST))] + [f'c{i}' for i in range(len(AMBITI))]
           + [d[0] for d in IMPARARE] + [d[0] for d in AUTONOMIA] + ['patrimonio']
           + [f'ob_nome{i}' for i in range(N_OBIETTIVI)]
           + [f'ob_anni{i}' for i in range(N_OBIETTIVI)])
_N_RISPOSTE = len(_CHIAVI) - 1 - 2 * N_OBIETTIVI      # le domande dei test, senza campi liberi


def register_callbacks(app):

    @app.callback(
        Output('pc-riepilogo', 'children'),
        Output('pc-obiettivi', 'children'),
        Output('pc-esito', 'data'),
        [Input(f'pc-{k}', 'value') for k in _CHIAVI],
    )
    def _calcola(*valori):
        r = dict(zip(_CHIAVI, valori))
        o = calcola(r)
        # Salva solo dopo una risposta: l'apertura a vuoto non cancella quanto già salvato.
        if any(v not in (None, '') for v in valori):
            salva(r)
        fatte = sum(1 for k in _CHIAVI[:_N_RISPOSTE] if r.get(k) not in (None, ''))
        return (riepilogo(o, fatte, _N_RISPOSTE), tabella_obiettivi(o),
                {'chiave': o.get('chiave'), 'profilo': o.get('profilo')})

    @app.callback(
        Output('pl-profilo', 'value'),
        Output('pl-profilo-dec', 'value'),
        Output('pc-applica-esito', 'children'),
        Input('pc-applica', 'n_clicks'),
        State('pc-esito', 'data'),
        prevent_initial_call=True,
    )
    def _applica(n, esito):
        if not n:
            raise PreventUpdate
        if not esito or not esito.get('chiave'):
            return no_update, no_update, 'Completa prima le sezioni 1 e 2: serve il profilo di rischio.'
        return (esito['chiave'], esito['chiave'],
                f'Profilo «{esito["profilo"]}» impostato in Indipendenza Finanziaria '
                '(lavoro e pensione). Premi «Aggiorna il piano» per ricalcolare.')
