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
N_OBIETTIVI = 4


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
    st_c = {'padding': '8px 10px', 'border': '1px solid #cfd8e3', 'fontSize': '12px',
            'textAlign': 'center', 'width': '38%'}
    st_h = {'padding': '4px 8px', 'fontSize': '10.5px', 'color': '#777',
            'fontWeight': '600', 'textAlign': 'center'}
    righe = [html.Tr([html.Th('')] + [html.Th(c, style=st_h) for c in COL_MATRICE])]
    for etich, celle in MATRICE:
        righe.append(html.Tr([html.Th(etich, style=dict(st_h, textAlign='right'))] + [
            html.Td(c, style=dict(st_c, background='#0f6e6e', color='#fff',
                                  fontWeight='700') if c == attivo else st_c)
            for c in celle]))
    return html.Table(righe, style={'borderCollapse': 'collapse', 'marginTop': '8px'})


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
        f'<tr><td>{e(n)}</td><td class="num">{a:g} anni</td><td class="num">{mo}%</td>'
        f'<td class="num">{mp}%</td><td class="num"><b>{mn}%</b></td></tr>'
        for n, a, mo, mp, mn in o.get('obiettivi', []))
    tab_ob = ('<h3>Un rischio per ogni obiettivo</h3><table><thead><tr><th>Obiettivo</th>'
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
# Layout
# ─────────────────────────────────────────────────────────────────────────────
_ST_DOM = {'fontSize': '12px', 'fontWeight': '600', 'color': '#222', 'margin': '10px 0 3px'}
_ST_RAD = {'display': 'block', 'fontSize': '12px', 'color': '#333', 'cursor': 'pointer',
           'marginBottom': '1px'}
_ST_TIT = {'fontSize': '14px', 'fontWeight': '700', 'color': BLU, 'margin': '0 0 6px'}


def _domanda(idc, testo, opzioni, valore):
    return html.Div([
        html.Div(f'{idc} · {testo}', style=_ST_DOM),
        dcc.RadioItems(id=f'pc-{idc}', value=valore, labelStyle=_ST_RAD,
                       inputStyle={'marginRight': '6px'},
                       options=[{'label': f' {o}', 'value': i + 1}
                                for i, o in enumerate(opzioni)]),
    ])


def _riquadro(titolo, figli, nota=None):
    corpo = ([html.Div(nota, style={'fontSize': '11px', 'color': '#777', 'marginBottom': '4px'})]
             if nota else []) + figli
    return html.Div([html.Div(titolo, style=_ST_TIT), *corpo], className='pl-box',
                    style={'background': '#fff'})


def layout():
    r = carica()
    colonna_sx = [
        _riquadro('1 · Capacità di rischio (quanto posso permettermi)',
                  [_domanda(i, t, o, r.get(i)) for i, t, o in CAPACITA]),
        _riquadro('2 · Tolleranza alle perdite (quanto riesco a sopportare)',
                  [_domanda(i, t, o, r.get(i)) for i, t, o in TOLLERANZA]),
        html.Div([
            html.Div('Patrimonio finanziario investito o da investire (€)', style=_ST_DOM),
            dcc.Input(id='pc-patrimonio', type='number', min=0, step=1000, debounce=True,
                      value=r.get('patrimonio'), style={'width': '150px', 'padding': '4px'}),
            html.Div('Serve a tradurre la perdita massima accettata in euro.',
                     style={'fontSize': '10px', 'color': '#999', 'marginTop': '2px'}),
        ], className='pl-box', style={'background': '#fff'}),
        _riquadro('3 · Un rischio per ogni obiettivo', [
            html.Div([
                dcc.Input(id=f'pc-ob_nome{i}', type='text', value=r.get(f'ob_nome{i}'),
                          placeholder='obiettivo', debounce=True,
                          style={'width': '55%', 'padding': '4px', 'marginRight': '6px'}),
                dcc.Input(id=f'pc-ob_anni{i}', type='number', min=0, step=1, debounce=True,
                          value=r.get(f'ob_anni{i}'), placeholder='anni',
                          style={'width': '60px', 'padding': '4px'}),
            ], style={'marginBottom': '4px'}) for i in range(N_OBIETTIVI)
        ], nota='Scrivi gli obiettivi e dopo quanti anni servono. Se il nome contiene '
                '«emergenza» l’azionario massimo è 0%.'),
    ]
    colonna_dx = [
        _riquadro('4 · Test di competenza (vero / falso)', [
            html.Div([
                html.Div(f'{i + 1}. {t[0]}', style=_ST_DOM),
                dcc.RadioItems(id=f'pc-t{i}', value=r.get(f't{i}'), inline=True,
                               options=[{'label': ' Vero', 'value': 'V'},
                                        {'label': ' Falso', 'value': 'F'}],
                               labelStyle={'marginRight': '18px', 'fontSize': '12px'},
                               inputStyle={'marginRight': '4px'}),
            ]) for i, t in enumerate(TEST)]),
        _riquadro('5 · Autovalutazione: il livello che penso di avere', [
            html.Div([
                html.Span(a, style={'flex': '1', 'fontSize': '12px'}),
                dcc.Dropdown(id=f'pc-c{i}', value=r.get(f'c{i}'), clearable=True,
                             searchable=False, placeholder='livello',
                             options=[{'label': l, 'value': v} for v, l in LIVELLI],
                             style={'width': '150px', 'fontSize': '12px'}),
            ], style={'display': 'flex', 'alignItems': 'center', 'gap': '8px',
                      'marginBottom': '4px'}) for i, a in enumerate(AMBITI)]),
        _riquadro('6 · Desiderio di imparare',
                  [_domanda(i, t, o, r.get(i)) for i, t, o in IMPARARE]),
        _riquadro('7 · Desiderio di autonomia',
                  [_domanda(i, t, o, r.get(i)) for i, t, o in AUTONOMIA]),
    ]
    return html.Div([
        dcc.Store(id='pc-esito'),
        html.Div([
            html.Div('Profilo cliente — Test', style={'fontSize': '17px', 'fontWeight': '700',
                                                      'color': BLU}),
            html.Div('Rispondi con sincerità: nelle sezioni 1, 2 e 5–7 non esistono risposte '
                     'giuste. I punteggi e il profilo si calcolano da soli e le risposte vengono '
                     'salvate nel tuo profilo.',
                     style={'fontSize': '12px', 'color': '#666', 'margin': '3px 0 10px'}),
        ]),
        html.Div([
            html.Div(id='pc-riepilogo'),
            html.Div([
                html.Button('Applica alla Pianificazione', id='pc-applica', n_clicks=0,
                            className='pl-aggiorna',
                            style={'padding': '7px 16px', 'fontSize': '13px'}),
                html.Span(id='pc-applica-esito',
                          style={'fontSize': '12px', 'color': '#0f6e6e', 'marginLeft': '10px'}),
            ], style={'marginTop': '10px'}),
        ], className='pl-box', style={'background': '#fff'}),
        html.Div([
            html.Div(colonna_sx, style={'flex': '1 1 0', 'minWidth': '0'}),
            html.Div(colonna_dx, style={'flex': '1 1 0', 'minWidth': '0'}),
        ], className='pc-colonne', style={'display': 'flex', 'gap': '12px',
                                          'alignItems': 'flex-start', 'flexWrap': 'wrap'}),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Riepilogo
# ─────────────────────────────────────────────────────────────────────────────
def _voce(titolo, valore, nota='', colore=BLU):
    return html.Div([
        html.Div(titolo, style={'fontSize': '10.5px', 'color': '#777', 'textTransform': 'uppercase'}),
        html.Div(valore, style={'fontSize': '17px', 'fontWeight': '700', 'color': colore}),
        html.Div(nota, style={'fontSize': '11px', 'color': '#666'}),
    ], style={'flex': '1 1 150px', 'minWidth': '140px', 'padding': '6px 10px',
              'borderLeft': f'3px solid {colore}', 'background': '#f8fafc'})


def riepilogo(o):
    voci = []
    if 'profilo' in o:
        nota = f'azionario fino al {o["az_max"]}% · C {o["C"]} · T {o["T"]} (limita la {o["limitante"]})'
        voci.append(_voce('Profilo di rischio', o['profilo'], nota))
        if o.get('perdita_max') is not None:
            v = f'{o["perdita_max"]}%'
            if 'perdita_euro' in o:
                v += f' = {o["perdita_euro"]:,.0f} €'.replace(',', '.')
            voci.append(_voce('Perdita massima accettata', v))
    else:
        voci.append(_voce('Profilo di rischio', '—', 'completa le sezioni 1 e 2', '#999'))
    if 'test' in o:
        voci.append(_voce('Competenze (test)', f'{o["test"]} / 8',
                          f'livello {o["liv_misurato"]} · {NOME_LIVELLO[o["liv_misurato"]]}'))
    else:
        voci.append(_voce('Competenze (test)', '—', 'completa il test', '#999'))
    if 'divario' in o:
        d = o['divario']
        lettura = ('si crede più competente del test' if d > 0 else
                   'si sottovaluta' if d < 0 else 'coerente')
        voci.append(_voce('Divario di fiducia', f'{d:+d}',
                          f'dichiarato {o["liv_dichiarato"]} − misurato {o["liv_misurato"]} · {lettura}',
                          '#b3261e' if d > 0 else BLU))
    if o.get('D') is not None:
        voci.append(_voce('Desiderio di imparare', f'{o["D"]} / 20',
                          'alto' if o['D'] >= 13 else 'basso'))
    if o.get('E') is not None:
        voci.append(_voce('Desiderio di autonomia', f'{o["E"]} / 20',
                          'alta' if o['E'] >= 13 else 'bassa'))
    if 'posizione' in o:
        voci.append(_voce('Posizionamento', o['posizione'], '', '#0f6e6e'))

    corpo = [html.Div('Profilo del cliente', style=_ST_TIT),
             html.Div(voci, style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '8px'})]
    corpo.append(html.Div('Tipo di cliente', style=dict(_ST_TIT, marginTop='10px', fontSize='12px')))
    corpo.append(matrice(o.get('posizione')))
    if 'posizione' in o:
        corpo.append(html.Div(DESCRIZIONE_POS[o['posizione']],
                              style={'fontSize': '12px', 'color': '#333', 'marginTop': '8px'}))
    else:
        corpo.append(html.Div('La casella si evidenzia dopo il test di competenza e le domande '
                              'sull’autonomia.', style={'fontSize': '11px', 'color': '#999',
                                                        'marginTop': '6px'}))
    if o.get('sbagliate'):
        corpo.append(html.Div('Da approfondire (test): ' + ' · '.join(
            f'{i + 1}. {TEST[i][2]}' for i in o['sbagliate']),
            style={'fontSize': '11px', 'color': '#666', 'marginTop': '6px'}))
    if o.get('obiettivi'):
        righe = [html.Tr([html.Th(h, style={'textAlign': 'left', 'padding': '2px 10px',
                                            'fontSize': '11px', 'color': '#777'})
                          for h in ('Obiettivo', 'Orizzonte', 'Max da orizzonte',
                                    'Max da profilo', 'Azionario massimo')])]
        for nome, anni, mo, mp, mn in o['obiettivi']:
            righe.append(html.Tr([html.Td(x, style={'padding': '2px 10px', 'fontSize': '12px'})
                                  for x in (nome, f'{anni:g} anni', f'{mo}%', f'{mp}%', f'{mn}%')]))
        corpo.append(html.Table(righe, style={'marginTop': '8px', 'borderCollapse': 'collapse'}))
    return corpo


# ─────────────────────────────────────────────────────────────────────────────
# Callback
# ─────────────────────────────────────────────────────────────────────────────
_CHIAVI = ([d[0] for d in CAPACITA] + [d[0] for d in TOLLERANZA]
           + [f't{i}' for i in range(len(TEST))] + [f'c{i}' for i in range(len(AMBITI))]
           + [d[0] for d in IMPARARE] + [d[0] for d in AUTONOMIA] + ['patrimonio']
           + [f'ob_nome{i}' for i in range(N_OBIETTIVI)]
           + [f'ob_anni{i}' for i in range(N_OBIETTIVI)])


def register_callbacks(app):

    @app.callback(
        Output('pc-riepilogo', 'children'),
        Output('pc-esito', 'data'),
        [Input(f'pc-{k}', 'value') for k in _CHIAVI],
    )
    def _calcola(*valori):
        r = dict(zip(_CHIAVI, valori))
        o = calcola(r)
        # Salva solo dopo una risposta: l'apertura a vuoto non cancella quanto già salvato.
        if any(v not in (None, '') for v in valori):
            salva(r)
        return riepilogo(o), {'chiave': o.get('chiave'), 'profilo': o.get('profilo')}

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
