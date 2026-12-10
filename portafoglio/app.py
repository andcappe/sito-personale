"""
Dashboard Analisi Portafoglio — versione client standalone
Replica esatta della Tab 1 di ir_fe_14.py
"""

import io
import json
import base64
import time
import threading
import os
import sys
import uuid
import pickle
from pathlib import Path
from datetime import datetime, timedelta

# Assicura che la cartella superiore sia disponibile per l'import di navbar.py
PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import sessions_manager as _sm
import data_core as dc          # logica dati condivisa (un solo posto)
import ricerca_yahoo            # ricerca dei titoli su Yahoo (tutte le caselle dei ticker)

from style_analysis import get_style_analysis_tab, register_style_analysis_callbacks, SA_CSS
from style_analysis import _sa_sez, _SA_CAMPO, _SA_ETIC, _SA_BTN

import numpy as np
import pandas as pd
import yfinance as yf
import yf_seriale; yf_seriale.installa()   # un yf.download alla volta (anche standalone)
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dash import Dash, html, dcc, dash_table, Input, Output, State, ALL, callback_context, no_update
from dash.exceptions import PreventUpdate
from flask import send_file as flask_send_file

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────
_EXTERNAL_STYLESHEETS = [
    'https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=Inter:wght@400;600;700&display=swap',
    'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css',
]

app = Dash(__name__, suppress_callback_exceptions=True,
           external_stylesheets=_EXTERNAL_STYLESHEETS,
           requests_pathname_prefix='/portafoglio/',
           routes_pathname_prefix='/portafoglio/')
app.server.config['MAX_CONTENT_LENGTH'] = 256 * 1024 * 1024

# Titoletto di una sezione dentro il menu «Opzioni».
_PF_OPZ_TITOLO = {'font-size': '11px', 'font-weight': '600', 'color': '#5a6b85',
                  'text-transform': 'uppercase', 'letter-spacing': '0.04em',
                  'margin-bottom': '6px'}

# Pulsanti principali della pagina (File, Strumenti, Update): stesse misure e colore,
# il blu del sito.
_PF_BTN_PRINCIPALE = {'background-color': '#1a3a6b', 'color': 'white', 'border': 'none',
                      'padding': '6px 14px', 'border-radius': '4px', 'cursor': 'pointer',
                      'font-weight': '600', 'font-size': '12px', 'line-height': '18px',
                      'display': 'inline-block', 'user-select': 'none'}

# Menu «Descrizione dati tabella» (pulsante con l'ingranaggio accanto a Opzioni):
# una riga etichetta | valore.
def _pf_info_riga(etichetta, valore, colore='#1a3a5c'):
    return html.Div([
        html.Span(etichetta, style={'color': '#5a6b85', 'font-size': '12px'}),
        html.Span(valore, style={'color': colore, 'font-size': '12px', 'font-weight': '600',
                                 'white-space': 'nowrap'}),
    ], style={'display': 'flex', 'justify-content': 'space-between', 'gap': '16px',
              'padding': '3px 0', 'border-bottom': '1px dotted #e2e8f0'})


app.index_string = '''
<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>Analisi Strategica di Portafoglio</title>
{%favicon%}
{%css%}
<style>
  html { font-size: 16px; }
  /* Un solo carattere per tutta la pagina: prima il corpo non ne dichiarava uno e
     tutto ciò che non aveva uno stile proprio usciva in Times (nomi dei titoli,
     parametri, intestazioni della griglia). */
  body, button, input, select, textarea { font-family: 'Inter', sans-serif; }
  /* Menu «Strumenti» della barra comandi: <details> nativo, si apre col clic sul
     pulsante; NAVBAR-indipendente, la chiusura (clic fuori o su una voce) è nello
     script in fondo. */
  .pf-strumenti { position: relative; display: inline-block; margin-right: 4px; }
  .pf-strumenti > summary { list-style: none; }
  .pf-strumenti > summary::-webkit-details-marker { display: none; }
  .pf-strumenti-menu { position: absolute; top: calc(100% + 4px); left: 0; z-index: 1500;
    background: #fff; border: 1px solid #c0d0e8; border-radius: 6px; padding: 4px;
    box-shadow: 0 6px 20px rgba(26,58,107,0.18); min-width: 240px;
    display: flex; flex-direction: column; gap: 2px; }
  .pf-strumenti-menu > * { width: 100%; }
  /* Cellulare: Parametri, Range temporale, Asset e Grafici sono quattro schede
     uguali (sfondo chiaro, bordo sottile); via le righe blu e l'<hr> fra loro. */
  @media (max-width: 900px) {
    .pf-sez { background: #f8fafc !important; border: 1px solid #e2e8f0 !important;
      border-radius: 6px !important; padding: 5px 14px 5px 8px !important;
      margin: 0 0 8px 0 !important; width: 100% !important; box-sizing: border-box; }
    .pf-sez > .nb-espandi-btn { font-size: 12px !important; font-weight: 700 !important;
      color: #1a3a5c !important; padding: 4px 0 !important; border-bottom: none !important; }
    .pf-fascia { background: transparent !important; border: none !important; }
    .pf-hr { display: none !important; }
    .pf-corpo { border-bottom: none !important; }
  }
  /* Finestra Temporale: date compatte come nella «Finestra Temporale» della Frontiera. */
  .pf-date .SingleDatePickerInput { border: 1px solid #ccd9ee; border-radius: 4px; }
  .pf-date .DateInput { width: 104px; }
  .pf-date .DateInput_input { font-size: 13px; padding: 4px 8px; height: 28px; line-height: 20px; }
  /* Descrizione dati tabella: sul cellulare il pulsante sta a destra e il menu
     uscirebbe dallo schermo, quindi prende tutta la larghezza. */
  @media (max-width: 900px) {
    .pf-info > .pf-strumenti-menu { position: fixed; top: auto; left: 16px; right: 16px; min-width: 0 !important; }
  }
  .pf-voce:hover { background: #eef3fb !important; }
  @keyframes spin {
    0%   { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
  }
  /* Doppioni della riga in alto sul cellulare: si nasconde quello del tab non attivo. */
  html body .pf-via { display: none !important; }
  @media (max-width: 900px) { .roll-grafico .modebar-container { display: none !important; } }
'''+ SA_CSS +'''</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
<script>
// Menu «Strumenti»: si chiude con un clic fuori o dopo aver scelto una voce
// (setTimeout: il clic deve prima arrivare al pulsante o al campo file).
// «Ricalcola Frontiera» della riga in alto (cellulare): preme il pulsante vero
// dentro l'iframe della Frontiera (stessa origine).
document.addEventListener('click', function(e){
  if (!e.target.closest) return;
  // «Crea tabella» della riga in alto (cellulare): preme il pulsante vero dei Rendimenti.
  if (e.target.closest('#pf-crea-cell')) {
    try {
      var fr = document.getElementById('iframe-rendimenti');
      var bt = fr && fr.contentDocument && fr.contentDocument.getElementById('rend-update-btn');
      if (bt) bt.click();
    } catch (err) {}
    return;
  }
  var calc = e.target.closest('#pf-ricalcola-cell'), info = e.target.closest('#pf-info-cell');
  var pop = document.getElementById('pf-info-pop');
  if (pop && !info && !pop.contains(e.target)) pop.remove();
  // Un clic fuori dall'iframe dei Rendimenti chiude il suo menu ⚙ (il clic non gli arriva).
  try {
    var ir = document.getElementById('iframe-rendimenti');
    if (ir && ir.contentDocument) ir.contentDocument.querySelectorAll('details.rend-menu[open]')
      .forEach(function(d){ d.removeAttribute('open'); });
  } catch (err) {}
  if (!calc && !info) return;
  // ⚙ sul tab Analisi: copia del menu «Descrizione dati tabella», che sta nei Parametri
  // (sezione che sul cellulare può essere chiusa). Sola lettura, senza id doppi.
  if (info && info.getAttribute('data-tab') !== 'tab-frontiera') {
    if (pop) { pop.remove(); return; }
    var dt = info.getAttribute('data-tab');
    var orig = document.querySelector(dt === 'tab-sa' ? '.sa-info > .pf-strumenti-menu'
      : dt === 'tab-correlazioni' ? '.corr-info > .pf-strumenti-menu'
      : '.pf-info:not(.sa-info):not(.corr-info) > .pf-strumenti-menu');
    // Tab Rendimenti: il menu ⚙ sta nei Parametri dell'iframe (sezione chiusa all'apertura).
    if (info.getAttribute('data-tab') === 'tab-rendimenti') {
      try {
        var irf = document.getElementById('iframe-rendimenti');
        orig = irf && irf.contentDocument && irf.contentDocument.querySelector('.rend-menu-corpo');
      } catch (err) { orig = null; }
    }
    if (!orig) return;
    pop = orig.cloneNode(true);
    pop.id = 'pf-info-pop';
    pop.querySelectorAll('[id]').forEach(function(n){ n.removeAttribute('id'); });
    var r = info.getBoundingClientRect();
    pop.style.cssText = 'position:fixed;left:16px;right:16px;top:' + Math.round(r.bottom + 6) + 'px;' +
      'z-index:2000;background:#fff;border:1px solid #ccd9ee;border-radius:6px;padding:10px 12px;' +
      'box-shadow:0 6px 18px rgba(26,58,107,0.18);display:flex;flex-direction:column;';
    document.body.appendChild(pop);
    return;
  }
  try {
    var f = document.getElementById('iframe-frontiera');
    var b = f && f.contentDocument && f.contentDocument.getElementById(calc ? 'fe-calc-btn' : 'fe-info');
    if (b && calc) b.click();
    if (b && info) { if (b.open) b.removeAttribute('open'); else b.setAttribute('open', ''); }
  } catch (err) {}
});
document.addEventListener('click', function(e){
  document.querySelectorAll('details.pf-strumenti[open]').forEach(function(d){
    var dentro = d.contains(e.target);
    // solo le voci-pulsante chiudono: le spunte del menu «Opzioni» no
    var suVoce = dentro && e.target.closest('.pf-voce');
    if (!dentro || suVoce) setTimeout(function(){ d.removeAttribute('open'); }, 0);
  });
});
(function(){
  var _tip=null;
  function _pos(el){
    var r=el.getBoundingClientRect();
    var color=el.getAttribute('data-tooltip-color')||'#1a3a6b';
    var text=el.getAttribute('data-tooltip')||'';
    if(!text)return;
    if(_tip){_tip.remove();_tip=null;}
    _tip=document.createElement('div');
    _tip.textContent=text;
    _tip.style.cssText='position:fixed;background:#fff;color:#1a2a4a;border:2px solid '+color+';border-radius:5px;padding:4px 10px;font-size:11px;font-family:Inter,sans-serif;font-weight:600;z-index:99999;pointer-events:none;white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,0.13);';
    document.body.appendChild(_tip);
    var tx=r.right+8, ty=r.top+r.height/2-_tip.offsetHeight/2;
    if(tx+_tip.offsetWidth>window.innerWidth-8) tx=r.left-_tip.offsetWidth-8;
    _tip.style.left=Math.max(4,tx)+'px';
    _tip.style.top=Math.max(4,Math.min(ty,window.innerHeight-_tip.offsetHeight-4))+'px';
  }
  function _find(e){
    var el=e.target;
    while(el&&el!==document.body){if(el.hasAttribute&&el.hasAttribute('data-tooltip'))return el;el=el.parentNode;}
    return null;
  }
  document.addEventListener('mouseover',function(e){var el=_find(e);if(el)_pos(el);},true);
  document.addEventListener('mouseout',function(e){
    var el=_find(e);
    if(el&&!el.contains(e.relatedTarget)){if(_tip){_tip.remove();_tip=null;}}
  },true);
})();
</script>
</body>
</html>
'''

# Percorsi file
_XLSX        = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ETF.xlsx')
_PROFILO_HTML = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              'profilo.html'))
_FOTO_PNG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          'assets', 'foto.png'))

# Cartella condivisa Files/ (un livello sopra rispetto a portafoglio/)
_FILES_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent / 'Files'

_FILE_ORDER = ['ETF', 'CRIPTO', 'COMMODITIES', 'VALUTE']
from navbar import ETICHETTA_PERSONALE
from settings.caratteri import NOME_ASSET
_PERSONALE_OPT = {'label': ETICHETTA_PERSONALE, 'value': '__personale__'}

def _dataset_xlsx_paths():
    """Path dei .xlsx dei dataset in Files/, esclusi i file di lock temporanei (~$)
    che Excel crea quando un foglio è aperto: non sono dataset validi e vanno saltati
    ovunque si iterino i file (elenco dropdown, download iniziale, scheduler)."""
    if not _FILES_DIR.exists():
        return []
    return sorted(f for f in _FILES_DIR.glob('*.xlsx') if not f.name.startswith('~$'))

def _dataset_ordinati():
    """I dataset di Files/ nell'ordine del menu (_FILE_ORDER), ETF per primo.
    Lo usano il prewarm al boot e i job notturni: devono partire dal dataset piu'
    guardato, non dall'ordine alfabetico di _dataset_xlsx_paths()."""
    files = _dataset_xlsx_paths() or [Path(_XLSX)]
    files.sort(key=lambda f: _FILE_ORDER.index(f.stem.upper())
               if f.stem.upper() in _FILE_ORDER else 99)
    return files

def _list_files():
    """Restituisce lista di opzioni dcc.Dropdown dai .xlsx in Files/."""
    files = _dataset_xlsx_paths()
    if not files:
        return [{'label': 'ETF', 'value': 'ETF.xlsx'}]
    files.sort(key=lambda f: _FILE_ORDER.index(f.stem.upper()) if f.stem.upper() in _FILE_ORDER else 99)
    return [{'label': f.stem, 'value': f.name} for f in files] or \
           [{'label': 'ETF', 'value': 'ETF.xlsx'}]

def _list_files_with_personale():
    return [_PERSONALE_OPT] + _list_files()

def _xlsx_path(filename='ETF.xlsx'):
    """Percorso assoluto del file xlsx nella cartella Files/."""
    fp = _FILES_DIR / filename
    if fp.exists():
        return str(fp)
    return _XLSX  # fallback al file locale


_HEADER_KEYS = {'TICKER', 'ISIN', 'SIMBOLO', 'SYMBOL', 'CODICE', 'CODE',
                'TITOLO', 'CUSIP'}

def _read_asset_excel(source):
    """
    Legge un Excel di asset gestendo eventuali righe-titolo sopra le intestazioni.
    Se le intestazioni reali (TICKER/ISIN/…) non sono nella prima riga ma più sotto
    (es. una riga 'Tabella 1' iniziale), trova la riga di intestazione corretta e
    scarta tutto ciò che la precede. Per i file prezzi (date + numeri) o con header
    già corretto ricade sulla lettura standard.
    source: bytes/bytearray oppure percorso/file-like.
    """
    import io as _io_ra

    def _mk():
        return _io_ra.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source

    try:
        raw = pd.read_excel(_mk(), header=None)
    except Exception:
        return pd.read_excel(_mk())

    hdr_idx = None
    for i in range(min(6, len(raw))):
        vals = [str(x).strip().upper() for x in raw.iloc[i].tolist()]
        if any(v in _HEADER_KEYS for v in vals):
            hdr_idx = i
            break

    if hdr_idx is None:
        # Nessuna intestazione asset riconosciuta → lettura standard (es. file prezzi)
        return pd.read_excel(_mk())

    cols = [str(x).strip() for x in raw.iloc[hdr_idx].tolist()]
    df = raw.iloc[hdr_idx + 1:].copy()
    df.columns = cols
    df = df.dropna(how='all').reset_index(drop=True)
    # Scarta colonne senza nome / 'nan'
    keep = [c for c in df.columns if c and str(c).strip().lower() != 'nan']
    df = df.loc[:, keep]
    # Sicurezza: rimuovi eventuali righe-intestazione duplicate tra i dati
    if len(df.columns):
        c0 = df[df.columns[0]].astype(str).str.strip().str.upper()
        df = df[~c0.isin(_HEADER_KEYS)].reset_index(drop=True)
    return df

# Rotta Flask per servire la pagina profilo
@app.server.route('/health')
def health_check():
    return 'OK', 200

@app.server.route('/')
@app.server.route('/sito')
def serve_profilo():
    # È questa la rotta che serve la homepage (registrata prima di quella in wsgi.py):
    # i caratteri vengono da settings/caratteri.py
    try:
        from settings import caratteri
        with open(_PROFILO_HTML, 'r', encoding='utf-8') as f:
            return caratteri.in_homepage(f.read()), 200, {
                'Content-Type': 'text/html; charset=utf-8'}
    except Exception:
        return flask_send_file(_PROFILO_HTML)

@app.server.route('/foto.png')
def serve_foto():
    return flask_send_file(_FOTO_PNG, mimetype='image/png')

def _solo_admin():
    """Redirect alla home se l'utente in sessione non è admin, altrimenti None."""
    from flask import redirect
    from auth import get_user
    u = _get_username()
    user = get_user(u) if u != 'anon' else None
    if not user or user.get('role') != 'admin':
        return redirect('/')
    return None

@app.server.route('/clienti')
def pagina_clienti():
    from flask import Response
    if (r := _solo_admin()) is not None:
        return r
    files = sorted(SESSIONS_DIR.glob('tickers_*.xlsx'))
    righe = ''
    for i, f in enumerate(files, 1):
        ts_raw = f.stem.replace('tickers_', '')
        try:
            ts_fmt = datetime.strptime(ts_raw, '%Y%m%d_%H%M%S').strftime('%d/%m/%Y %H:%M:%S')
        except Exception:
            ts_fmt = ts_raw
        try:
            df_tmp = pd.read_excel(f)
            n_asset = len(df_tmp)
        except Exception:
            n_asset = '?'
        righe += (
            f'<tr>'
            f'<td style="padding:8px 16px;font-weight:700;color:#1a3a6b">#{i:03d}</td>'
            f'<td style="padding:8px 16px">{ts_fmt}</td>'
            f'<td style="padding:8px 16px">{n_asset} asset</td>'
            f'<td style="padding:8px 16px">'
            f'<a href="/clienti/download/{f.name}" '
            f'style="color:#2554a0;font-weight:600">⬇ Scarica</a>'
            f'</td>'
            f'</tr>\n'
        )
    if not righe:
        righe = '<tr><td colspan="4" style="padding:20px;color:#888;text-align:center">Nessun file caricato ancora.</td></tr>'
    html = f'''<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8"/>
  <title>File Clienti — Andrea Cappelletti</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet"/>
  <style>
    body{{font-family:Inter,sans-serif;background:#fff;color:#1a2a4a;margin:0;padding:40px 5%}}
    h1{{font-size:1.6rem;color:#1a3a6b;margin-bottom:4px}}
    p{{color:#5a7099;font-size:0.9rem;margin-bottom:2rem}}
    table{{width:100%;border-collapse:collapse;box-shadow:0 2px 12px rgba(26,58,107,.08)}}
    th{{background:#1a3a6b;color:#fff;padding:10px 16px;text-align:left;font-size:0.82rem;letter-spacing:.05em;text-transform:uppercase}}
    tr:nth-child(even){{background:#f5f8fe}}
    tr:hover{{background:#e8f0fb}}
    a{{text-decoration:none}}
    .back{{display:inline-block;margin-top:2rem;color:#2554a0;font-weight:600;font-size:.85rem}}
  </style>
</head>
<body>
  <h1>File Clienti Caricati</h1>
  <p>Ogni file ticker caricato dal portale è elencato qui con data, ora e numero di asset.</p>
  <table>
    <thead><tr><th>#</th><th>Data/Ora</th><th>Asset</th><th>File</th></tr></thead>
    <tbody>{righe}</tbody>
  </table>
  <a class="back" href="/">← Torna al sito</a>
</body>
</html>'''
    return Response(html, mimetype='text/html')

@app.server.route('/clienti/download/<filename>')
def download_client_file(filename):
    from flask import abort
    if (r := _solo_admin()) is not None:
        return r
    if not filename.startswith('tickers_') or not filename.endswith('.xlsx'):
        abort(404)
    filepath = SESSIONS_DIR / filename
    if not filepath.exists():
        abort(404)
    return flask_send_file(str(filepath),
                           mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                           as_attachment=True,
                           download_name=filename)

@app.server.route('/test-yf')
def test_yf():
    import json as _json
    done = threading.Event()
    result = [None]
    def _go():
        try:
            df = yf.download('AAPL', start='2024-01-01', auto_adjust=True,
                             progress=False, threads=False)
            result[0] = {'ok': True, 'rows': len(df), 'cols': list(df.columns)}
        except Exception as e:
            result[0] = {'ok': False, 'error': str(e)}
        finally:
            done.set()
    threading.Thread(target=_go, daemon=True).start()
    done.wait(timeout=30)
    return _json.dumps(result[0] or {'ok': False, 'error': 'timeout'})

# ─────────────────────────────────────────────────────────────────────────────
# Colori
# ─────────────────────────────────────────────────────────────────────────────
color_palette = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b',
    '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#a6cee3',
    '#b2df8a', '#fb9a99', '#fdbf6f', '#cab2d6', '#ffff99',
    '#191970', '#006400', '#8B0000', '#4B0082', '#2F4F4F',
    '#8B4513', '#FF1493', '#696969', '#556B2F', '#008B8B',
    '#E9967A', '#90EE90', '#B0C4DE', '#D3D3D3'
]

# ─────────────────────────────────────────────────────────────────────────────
# Calcoli
# ─────────────────────────────────────────────────────────────────────────────
def calculate_rolling_information_ratio(asset_returns, benchmark_returns, window):
    active_return = asset_returns - benchmark_returns.to_numpy()
    rolling_mean  = active_return.rolling(window=window).mean()
    rolling_std   = active_return.rolling(window=window).std()
    return (rolling_mean / rolling_std) * np.sqrt(252)

def calculate_rolling_sharpe_ratio(returns, window):
    rolling_mean = returns.rolling(window=window).mean()
    rolling_std  = returns.rolling(window=window).std()
    return (rolling_mean / rolling_std) * np.sqrt(252)

def calculate_tracking_error_volatility(asset_returns, benchmark_returns, window):
    active_return = asset_returns - benchmark_returns
    return active_return.rolling(window=window).std() * np.sqrt(252)

def calculate_drawdown(returns_series):
    cumulative   = (1 + returns_series).cumprod()
    rolling_max  = cumulative.cummax()
    return (cumulative - rolling_max) / rolling_max

def _buyhold_cum(rets_df, weights):
    """Curva cumulata BUY & HOLD (metodo B). I pesi indicati sono quelli di OGGI
    (fine finestra): vengono scontati indietro dividendoli per la crescita di ogni
    asset, così i pesi iniziali impliciti, lasciati driftare, tornano a fine finestra
    esattamente ai pesi indicati. NON ribilancia (a differenza della serie di rischio).
    rets_df: rendimenti giornalieri nella finestra; weights: {asset: peso%}.
    Ritorna una Series cumulata ribasata a 0 all'inizio, oppure None."""
    tot = sum(w for w in weights.values() if w and w > 0)
    if tot <= 0 or rets_df is None or rets_df.empty:
        return None
    g     = (1 + rets_df.fillna(0)).cumprod()      # crescita di ogni asset nella finestra
    g_end = g.iloc[-1]
    w0 = {a: (w / tot) / g_end[a]                   # peso iniziale implicito (scontato indietro)
          for a, w in weights.items()
          if w and w > 0 and a in g.columns and g_end[a] > 0}
    s = sum(w0.values())
    if s <= 0:
        return None
    val = sum((w0[a] / s) * g[a] for a in w0)       # valore del portafoglio (Series)
    cum = val / val.iloc[0] - 1                      # ribasa a 0 a inizio finestra
    # Rendimento parametrato al capitale investito: pesi <100% → quota a liquidità
    # (rend. 0) → rendimento ridotto; pesi >100% → leva → rendimento amplificato.
    return cum * (tot / 100.0)

def _rebalanced_cum(rets_df, weights):
    """Curva cumulata con RIBILANCIAMENTO ANNUALE. I pesi indicati (normalizzati)
    sono i pesi TARGET: vengono ripristinati all'inizio di ogni anno solare, ed entro
    l'anno driftano coi rendimenti (buy&hold intra-anno). A differenza di _buyhold_cum,
    che lascia i pesi driftare per tutta la finestra, qui a fine anno si torna ai target.
    rets_df: rendimenti giornalieri nella finestra; weights: {asset: peso%}.
    Ritorna una Series cumulata ribasata a 0 all'inizio, oppure None."""
    tot = sum(w for w in weights.values() if w and w > 0)
    if tot <= 0 or rets_df is None or rets_df.empty:
        return None
    active = [a for a, w in weights.items()
              if w and w > 0 and a in rets_df.columns]
    if not active:
        return None
    wt = pd.Series({a: weights[a] / tot for a in active})   # pesi target normalizzati
    r  = rets_df[active].fillna(0.0)
    port_ret = pd.Series(0.0, index=r.index)
    for _, sub in r.groupby(r.index.year):
        growth      = (1 + sub).cumprod()
        prev_growth = growth.shift(1)
        prev_growth.iloc[0] = 1.0                   # inizio anno: pesi = target
        num   = prev_growth.mul(wt, axis=1)         # peso (non normalizzato) a inizio giornata
        w_day = num.div(num.sum(axis=1), axis=0)    # pesi correnti driftati, normalizzati
        port_ret.loc[sub.index] = (w_day * sub).sum(axis=1)
    cum = (1 + port_ret).cumprod()
    result = cum / cum.iloc[0] - 1                   # ribasa a 0 a inizio finestra
    # Rendimento parametrato al capitale investito: <100% → liquidità (rend. ridotto),
    # >100% → leva (rend. amplificato).
    return result * (tot / 100.0)

def calculate_historical_cvar(returns_series, window, tail_pct=0.05):
    """CVaR storico (expected shortfall, VaR condizionale): media del tail_pct peggiore
    (0.10 → 90%, 0.05 → 95%) dei rendimenti composti a N=window giorni, sulla
    distribuzione espansa di tutto ciò che si è visto fino a t. Non è il VaR (quantile)."""
    # Rendimenti composti rolling a N giorni
    n_day_ret = (1 + returns_series).rolling(window, min_periods=window).apply(np.prod, raw=True) - 1
    def _cvar(w):
        # I NaN (primi N-1 giorni, giorni prima che l'asset esistesse) non sono
        # osservazioni: contati nella dimensione della coda la allargavano fin verso la
        # mediana, tanto più quanto l'asset è giovane rispetto al range.
        w = w[~np.isnan(w)]
        if not len(w):
            return np.nan
        n_tail = max(1, int(len(w) * tail_pct))
        return np.partition(w, n_tail - 1)[:n_tail].mean()
    return n_day_ret.expanding(min_periods=window + 1).apply(_cvar, raw=True)

def _rolling_volatility(returns_series, window):
    return returns_series.rolling(window, min_periods=window // 2).std() * np.sqrt(252)

def _thin(s, max_pts=500):
    """Downsample una serie/DataFrame a max_pts punti per il rendering."""
    if len(s) <= max_pts:
        return s
    step = max(1, len(s) // max_pts)
    return s.iloc[::step]

# ─────────────────────────────────────────────────────────────────────────────
# Cache DataFrame
# ─────────────────────────────────────────────────────────────────────────────
_DF_CACHE: dict = {}

def _df_key(json_str):
    return json_str[:4000]

# Tetto ai rendimenti giornalieri: oltre ±50%/giorno è un tick corrotto che fa
# esplodere volatilità/covarianze. _get_df è usato SOLO per i rendimenti
# (stock_data) — NON usarlo per i prezzi (li clipperebbe).
_MAX_DAILY_RET = 0.5

# ─── Gettone al posto del payload ────────────────────────────────────────────
# 'stock-data' e 'original-prices-data' contenevano l'intero storico
# serializzato: ~2 MB spediti al browser a ogni apertura di pagina, e rispediti
# indietro al server a ogni callback che li prende come State. Ora, quando i
# dati vengono da `current.json`, gli store portano solo un gettone corto e i
# DataFrame restano di qua. Chi legge non se ne accorge: `_get_df` e
# `_get_prices` accettano sia il gettone sia il vecchio JSON, perché gli altri
# rami (upload di un file, buffer in memoria) continuano a passare il payload.
_REF_PREFIX = 'ref:'
_REF_DATA: dict = {}          # gettone -> (close_returns, original_prices)
_REF_SEQ = 0
# Quanti tenerne in memoria. Su un gettone sfrattato si ricostruisce da
# current.json (vedi `_ref_get`): tenerne pochi costa una rilettura del JSON,
# non un dato perso. Il numero è basso apposta — ogni coppia trattenuta è
# memoria che prima veniva liberata subito, e l'istanza su Digital Ocean è
# piccola: là un pugno di MB di troppo si paga con un riavvio del container.
_REF_MAX = 2


def _ref_new(username, cr, op):
    """Tiene i dati sul server e torna il gettone da mettere negli store."""
    global _REF_SEQ
    _REF_SEQ += 1
    tok = f"{_REF_PREFIX}{username}|{_REF_SEQ}"
    _REF_DATA[tok] = (cr, op)
    while len(_REF_DATA) > _REF_MAX:
        _REF_DATA.pop(next(iter(_REF_DATA)))
    return tok


def _e_gettone(v):
    """True se il valore dello store è un gettone e non lo storico serializzato."""
    return isinstance(v, str) and v.startswith(_REF_PREFIX)


def _ref_get(tok):
    """(close_returns, original_prices) da un gettone, None se non si risolve.

    Su miss ricostruisce da `current.json`: dopo un riavvio del processo una
    pagina rimasta aperta nel browser continua a funzionare invece di svuotarsi.
    Per questo il gettone porta dentro il nome utente.
    """
    dati = _REF_DATA.get(tok)
    if dati is None:
        try:
            u = tok[len(_REF_PREFIX):].split('|')[0]
            cr, op, _tm = dc.build_dataset(u)
        except Exception:
            return None
        if cr is None or cr.empty:
            return None
        dati = (cr, op)
        _REF_DATA[tok] = dati
    return dati


def _get_df(json_str):
    if not json_str:
        return None
    if _e_gettone(json_str):
        # Gettone: o si risolve, o non ci sono dati. Non è JSON, quindi non deve
        # mai finire in read_json — solleverebbe invece di comportarsi da "vuoto".
        dati = _ref_get(json_str)
        return None if dati is None else dati[0].clip(-_MAX_DAILY_RET, _MAX_DAILY_RET)
    key = _df_key(json_str)
    if key not in _DF_CACHE:
        df = pd.read_json(io.StringIO(json_str), orient='split')
        df.index = pd.to_datetime(df.index)
        df = df.clip(-_MAX_DAILY_RET, _MAX_DAILY_RET)   # neutralizza tick corrotti
        _DF_CACHE[key] = df
        if len(_DF_CACHE) > 20:
            oldest = next(iter(_DF_CACHE))
            del _DF_CACHE[oldest]
    return _DF_CACHE[key].copy()


def _get_prices(json_str):
    """Come `_get_df` ma per i prezzi: **non** clippa, il tetto vale sui rendimenti."""
    if not json_str:
        return None
    if _e_gettone(json_str):
        dati = _ref_get(json_str)
        return None if (dati is None or dati[1] is None) else dati[1].copy()
    try:
        df = pd.read_json(io.StringIO(json_str), orient='split')
        df.index = pd.to_datetime(df.index)
        return df
    except Exception:
        return None

# ─────────────────────────────────────────────────────────────────────────────
# Cache giornaliera su disco
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Dati di mercato — download + persistenza su disco
# ─────────────────────────────────────────────────────────────────────────────
DOWNLOAD_BATCH_SIZE = 10

_DL_STATE  = {'status': 'idle', 'current': 0, 'total': 0, 'errors': [], 'suggestions': {}, 'auto_fixed': {}}
_DL_BUFFER: dict = {}   # dati file attivo — salvati su disco, permanenti
_DL_LOCK   = threading.Lock()

_CL_BUFFERS: dict = {}   # {username: {dati cliente}} — per-utente, solo in memoria
_CL_STATES:  dict = {}   # {username: stato download cliente}
_CL_LOCK   = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# Memoria dei ticker che Yahoo non trova
# ─────────────────────────────────────────────────────────────────────────────
# Un ticker sbagliato o delistato non costa "un titolo in meno": costa il giro
# lungo (`_find_working_ticker` prova varie borse, poi `_suggest_ticker` cerca
# il nome) a OGNI download. Su un'istanza piccola sono i minuti in piu' sotto
# carico che fanno finire la memoria. Qui li ricordiamo e li saltiamo, con una
# scadenza: se dopo un po' il titolo torna disponibile lo si riprova da solo.
# Il file sta in portafoglio/sessions/ perche' e' un prefisso sincronizzato su
# R2 — altrimenti la memoria si perderebbe a ogni riavvio del container.
_INTROVABILI_FILE   = Path(os.path.dirname(os.path.abspath(__file__))) / 'sessions' / 'ticker_introvabili.json'
_INTROVABILI_GIORNI = 14
_INTROVABILI_LOCK   = threading.Lock()


def _introvabili_leggi() -> dict:
    """{ticker: 'YYYY-MM-DD' dell'ultimo fallimento}. Non solleva mai."""
    try:
        with io.open(_INTROVABILI_FILE, encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


# Giorni in cui la lista si è riempita di falsi "introvabili": l'11/10/2026 due
# yf.download in parallelo si sono mescolati i risultati (vedi yf_seriale.py) e
# hanno marcato titoli buoni come EIMI.MI e SGLD.MI. Quelle voci si ignorano: al
# peggio un titolo davvero introvabile viene riprovato una volta in più.
_INTROVABILI_GIORNI_INQUINATI = {'2026-10-11'}


def _introvabili_attivi() -> set:
    """I ticker da saltare adesso (falliti da meno di _INTROVABILI_GIORNI)."""
    limite = datetime.now() - timedelta(days=_INTROVABILI_GIORNI)
    fuori  = set()
    for tk, quando in _introvabili_leggi().items():
        if quando in _INTROVABILI_GIORNI_INQUINATI:
            continue
        try:
            if datetime.strptime(quando, '%Y-%m-%d') >= limite:
                fuori.add(tk)
        except Exception:
            pass
    return fuori


def _introvabili_aggiorna(esiti: dict):
    """esiti = {ticker: True se e' fallito adesso, False se e' arrivato}.

    Chiamare SOLO quando la risposta di Yahoo e' arrivata davvero: su un batch
    andato in timeout i titoli non sono introvabili, e' la rete che non va.
    """
    if not esiti:
        return
    oggi = datetime.now().strftime('%Y-%m-%d')
    with _INTROVABILI_LOCK:
        d = _introvabili_leggi()
        prima = dict(d)
        for tk, fallito in esiti.items():
            if fallito:
                d[tk] = oggi
            else:
                d.pop(tk, None)
        if d == prima:
            return
        try:
            _INTROVABILI_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = _INTROVABILI_FILE.with_suffix('.json.tmp')
            with io.open(tmp, 'w', encoding='utf-8') as f:
                json.dump(d, f, indent=1, sort_keys=True)
            os.replace(tmp, _INTROVABILI_FILE)   # scrittura atomica come current.json
            _cloud_push(_INTROVABILI_FILE)       # senza questo si perde a ogni riavvio
        except Exception as e:
            print(f"⚠ memoria ticker introvabili non salvata: {e}")


def _introvabili_filtra(tickers, descrizione, valuta):
    """Toglie dal download i ticker gia' noti come introvabili.

    Restituisce (tickers, descrizione, valuta, messaggi_da_mostrare).
    Se sono introvabili TUTTI, non salta nulla: meglio un download lento di un
    download vuoto (magari e' cambiato qualcosa e vale la pena riprovare).
    """
    noti = _introvabili_attivi()
    if not noti:
        return tickers, descrizione, valuta, []
    tieni   = [i for i, tk in enumerate(tickers) if tk not in noti]
    saltati = [tk for tk in tickers if tk in noti]
    if not tieni or not saltati:
        return tickers, descrizione, valuta, []
    print(f"⏭ saltati {len(saltati)} ticker che Yahoo non trova: {', '.join(saltati[:10])}"
          + (' …' if len(saltati) > 10 else ''))
    msg = [f"{tk}: saltato — Yahoo non lo trova (riprovo fra qualche giorno)" for tk in saltati]
    return ([tickers[i] for i in tieni],
            [descrizione[i] for i in tieni],
            [valuta[i] for i in tieni], msg)


def _problemi_saltati(prima_t, prima_d, prima_v, dopo_t):
    """Controllo asset: gli asset tolti dal download da _introvabili_filtra."""
    rimasti = set(dopo_t)
    return [_problema_introvabile(d, t, nota=' (saltato, riprovo fra qualche giorno)', valuta=v)
            for t, d, v in zip(prima_t, prima_d, prima_v) if t not in rimasti]


def _problema_introvabile(desc, ticker, suggerimenti=None, nota='', valuta=''):
    """valuta: quella scritta nel file. L'asset non finisce in current.json, quindi
    Gestisci la rilegge da qui per rimetterlo in lista con ticker e valuta giusti."""
    msg = 'Yahoo Finance non trova questo ticker' + nota
    if suggerimenti:
        msg += f" — prova: {' · '.join(suggerimenti[:3])}"
    valuta = valuta.strip() if isinstance(valuta, str) else ''
    extra = {'valuta_file': valuta} if valuta else {}
    return dc.problema(desc, ticker, 'introvabile', msg, **extra)


def _problema_sostituito(desc, ticker, t_ok, curr_ok):
    return dc.problema(desc, ticker, 'ticker_sostituito',
                       f"Yahoo non trova {ticker}: al suo posto è stata usata la quotazione "
                       f"{t_ok} ({curr_ok}), controlla che sia lo stesso titolo",
                       gravita='avviso', ticker_usato=t_ok)


def _controlla_dopo_download(username, problemi, origine, azzera=False, riscaricati=()):
    """Aggiorna il Controllo asset dell'utente. Non fa mai fallire il download."""
    try:
        dc.controlla_asset(username, problemi, origine=origine, azzera=azzera,
                           riscaricati=riscaricati, timeout=15)
    except Exception as e:
        print(f"⚠ Controllo asset [{username}] non riuscito: {e}", flush=True)


_active_file_store: dict = {'filename': 'ETF.xlsx'}  # file attivo corrente
_PENDING: dict = {}  # ticker in attesa di download da Gestisci — processati da start_refresh

_ISIN_LOCK  = threading.Lock()
_ISIN_STATE: dict = {
    'running': False, 'done': False, 'req_id': None,
    'progress': '', 'n_done': 0, 'n_total': 0,
    'result_bytes': None, 'excluded': [],
    'tickers': [], 'descr': [], 'valuta': [], 'pesi': [],
}

_ROOT_DIR = Path(os.path.dirname(os.path.abspath(__file__))).parent

def _cloud_push(path):
    """Replica il file su storage persistente (S3/R2) se configurato. Best-effort."""
    try:
        import cloud_storage
        cloud_storage.push(path)
    except Exception:
        pass


def _user_json_path(username=None):
    u = username or _get_username()
    d = _ROOT_DIR / 'sessions' / u
    d.mkdir(parents=True, exist_ok=True)
    return d / 'current.json'


def _personale_path(username=None):
    """File personale PERSISTENTE (copia di current.json) per tornarci dopo i default."""
    u = username or _get_username()
    d = _ROOT_DIR / 'sessions' / u
    d.mkdir(parents=True, exist_ok=True)
    return d / 'personale.json'


def _mark_personale(username=None):
    """Marca il file di lavoro come Personale. UN SOLO file: scrive il tipo dentro
    current.json (nessuna copia/altro file). Al rientro current.json viene
    ricaricato così com'è (è già il file personale)."""
    u = username or _get_username()
    _active_file_store['is_personale'] = True
    _active_file_store['filename'] = '__personale__'
    _set_tipo('personale', username=u)


# ─────────────────────────────────────────────────────────────────────────────
# TAPPA 1 — Scrittura unica, ATOMICA e COERENTE del file dati (current.json)
# Garanzia: il file non resta mai scritto a metà (temp+rename) e non viene
# committato se incoerente → se un processo non si chiude, i dati restano
# allineati all'ultimo stato buono.
# ─────────────────────────────────────────────────────────────────────────────
def _profile_consistency(data):
    """Verifica la coerenza del profilo. Ritorna (ok, lista_errori)."""
    errs = []
    if not isinstance(data, dict):
        return False, ['struttura non valida']
    if not data:
        return True, []  # vuoto = lecito (default non ancora caricato)
    for desc, v in data.items():
        if not isinstance(v, dict):
            continue  # chiavi meta (es. "_tipo": "personale") — non sono asset, si ignorano
        dates = v.get('dates'); rets = v.get('returns')
        if not dates or not rets:
            errs.append(f'{desc}: senza prezzi/rendimenti')
        elif len(dates) != len(rets):
            errs.append(f'{desc}: dates({len(dates)})≠returns({len(rets)})')
    return (len(errs) == 0), errs


_JSON_WRITE_LOCK = threading.Lock()


def _atomic_json_write(path, data, *, validate=True):
    """
    Scrive il JSON in modo atomico (temp+rename). Se validate=True e i dati sono
    incoerenti NON sovrascrive il file (resta l'ultimo stato buono) e ritorna False.

    Temp file con nome UNIVOCO (pid+thread+counter): con gunicorn multi-thread (e
    la Frontiera nello stesso processo) due scritture concorrenti NON devono mai
    condividere lo stesso .tmp, altrimenti si sovrappongono e corrompono il JSON
    (es. virgole doppie). Un lock serializza inoltre le scritture nel processo.
    """
    if validate:
        ok, errs = _profile_consistency(data)
        if not ok:
            print(f"⚠ profilo INCOERENTE — non salvato. Esempi: {errs[:3]}")
            return False
    tmp = Path(f'{path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        with _JSON_WRITE_LOCK:
            with open(tmp, 'w') as f:
                json.dump(data, f)
            os.replace(tmp, path)   # atomico sullo stesso filesystem
        _cloud_push(path)           # replica su storage persistente (S3/R2)
        return True
    except Exception as e:
        print(f'⚠ _atomic_json_write: {e}')
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return False


def profile_report(username=None):
    """Report ispezionabile dello stato del file (per verifica oggettiva)."""
    try:
        data = json.load(open(_user_json_path(username)))
    except Exception:
        return {'asset': 0, 'tutti_con_prezzi': True, 'incoerenze': [], 'esiste': False}
    ok, errs = _profile_consistency(data)
    con_prezzi = sum(1 for v in data.values() if v.get('returns'))
    return {
        'esiste': True,
        'asset': len(data),
        'con_prezzi': con_prezzi,
        'tutti_con_prezzi': (con_prezzi == len(data)),
        'pesi_P1': sum(1 for v in data.values() if v.get('P1', 0)),
        'pesi_P2': sum(1 for v in data.values() if v.get('P2', 0)),
        'pesi_P3': sum(1 for v in data.values() if v.get('P3', 0)),
        'coerente': ok,
        'incoerenze': errs[:10],
    }


def _write_user_json(cr, op, tm, vm=None, username=None, reset_state=False, tipo=None):
    if cr is None or op is None:
        return
    vm = vm or {}
    path = _user_json_path(username)
    existing = {}
    try:
        existing = json.load(open(path))   # serve sempre per conservare _tipo
    except Exception:
        pass
    dates = [d.strftime('%Y-%m-%d') for d in op.index]
    result = {}
    for desc in cr.columns:
        if desc not in op.columns:
            continue
        ex = existing.get(desc, {}) if not reset_state else {}
        if not isinstance(ex, dict):
            ex = {}
        result[desc] = {
            'ticker':   tm.get(desc, desc),
            'currency': vm.get(desc, ex.get('currency', 'EUR')),
            'dates':    dates,
            'prices':   [round(float(v), 4) if pd.notna(v) else None for v in op[desc]],
            'returns':  [round(float(v), 6) if pd.notna(v) else None for v in cr[desc]],
            'checked':  False if reset_state else ex.get('checked', False),
            'P1':       0     if reset_state else ex.get('P1', 0),
            'P2':       0     if reset_state else ex.get('P2', 0),
            'P3':       0     if reset_state else ex.get('P3', 0),
        }
    # Tipo del file di lavoro (unica fonte: current.json). Se non passato, conserva
    # quello esistente.
    _tipo = tipo if tipo is not None else existing.get('_tipo')
    if _tipo:
        result['_tipo'] = _tipo
    # La marcatura delle regole di conversione si conserva come _tipo: senza,
    # una riscrittura del file lo rimanderebbe in coda al riavvio.
    if existing.get('_versione_prezzi'):
        result['_versione_prezzi'] = existing['_versione_prezzi']
    _atomic_json_write(path, result)
    # La valuta qui arriva dal pkl da cui stiamo riscrivendo, che puo' essere
    # vecchio (i pkl dei dataset condivisi non ce l'hanno nemmeno). Se in questo
    # processo Yahoo ha gia' detto la valuta di questi ticker la si allinea
    # subito: niente rete, solo quello che sappiamo gia'.
    try:
        note = dc.valute_note([v['ticker'] for v in result.values()
                               if isinstance(v, dict) and v.get('ticker')])
        if any(note.values()):
            dc.allinea_valute(username, yahoo=note)
    except Exception as _e:
        print(f"⚠ allineamento valute saltato: {_e}")

def _update_user_json(checked=None, weights=None, username=None):
    path = _user_json_path(username)
    try:
        data = json.load(open(path))
    except Exception:
        return
    changed = False
    if checked is not None:
        s = set(checked)
        for desc in data:
            if not isinstance(data[desc], dict):
                continue
            v = desc in s
            if data[desc].get('checked') != v:
                data[desc]['checked'] = v
                changed = True
    if weights is not None:
        for desc in data:
            if not isinstance(data[desc], dict):
                continue
            for k in ('P1', 'P2', 'P3'):
                v = float(weights.get(k, {}).get(desc, 0) or 0)
                if data[desc].get(k) != v:
                    data[desc][k] = v
                    changed = True
    if changed:
        _atomic_json_write(path, data)

def _read_user_json(username=None):
    """Solo voci-asset di current.json (le chiavi meta tipo _tipo sono escluse)."""
    try:
        raw = json.load(open(_user_json_path(username)))
        return {k: v for k, v in raw.items() if isinstance(v, dict)}
    except Exception:
        return {}


def _read_tipo(username=None):
    """Tipo del file di lavoro: 'personale' oppure 'default:ETF.xlsx' ('' se assente)."""
    try:
        raw = json.load(open(_user_json_path(username)))
        return raw.get('_tipo', '') or ''
    except Exception:
        return ''


def _set_tipo(tipo, username=None):
    """Imposta il tipo dentro current.json (nessun file separato)."""
    path = _user_json_path(username)
    try:
        raw = json.load(open(path))
    except Exception:
        return
    if raw.get('_tipo') != tipo:
        raw['_tipo'] = tipo
        _atomic_json_write(path, raw)


def _file_di_lavoro(username=None):
    """Valore da mostrare nel selettore file, dedotto da '_tipo' di current.json:
    '__personale__' se il file di lavoro è personale, altrimenti il dataset di
    default effettivamente caricato. Fallback 'ETF.xlsx' se il tipo manca o punta
    a un .xlsx non più presente in Files/."""
    tipo = _read_tipo(username)
    if tipo == 'personale':
        return '__personale__'
    if tipo.startswith('default:'):
        fn = tipo.split(':', 1)[1].strip()
        if fn in {o['value'] for o in _list_files()}:
            return fn
    return 'ETF.xlsx'


def _get_username() -> str:
    """Username dalla sessione Flask; 'anon' come fallback."""
    try:
        from flask import session as _fs
        return _fs.get('username') or 'anon'
    except Exception:
        return 'anon'


# ─── Memoria delle serie spente in legenda ──────────────────────────────────
# Un click su una voce di legenda spegne la serie (visible='legendonly'), ma Plotly
# lo ricorda solo finché la uirevision non cambia: aggiungere/togliere una serie o
# cambiare file ridisegnava tutto acceso. Qui lo stato vive per utente in
# sessions/<user>/grafici_nascosti.json ({id_grafico: [nomi serie]}), sincronizzato
# su R2, e viene riapplicato a ogni figura prima di restituirla. Chiave = nome della
# serie, così vale anche per serie che ricompaiono dopo essere state tolte.
_GRAFICI_CON_MEMORIA = ('controls-and-graph', 'rolling-corr-chart',
                        'roll-chart-returns', 'roll-chart-diff', 'roll-chart-summary')
_NASCOSTI_LOCK = threading.Lock()


def _nascosti_path(username: str) -> Path:
    return Path(dc.ROOT) / 'sessions' / username / 'grafici_nascosti.json'


def _leggi_nascosti(username: str) -> dict:
    try:
        with open(_nascosti_path(username)) as f:
            raw = json.load(f)
        return {k: list(v) for k, v in raw.items() if isinstance(v, list)}
    except Exception:
        return {}


def _applica_nascosti(fig, graph_id: str):
    """Spegne (legendonly) le serie che l'utente aveva spento in legenda."""
    try:
        nascosti = set(_leggi_nascosti(_get_username()).get(graph_id, []))
        if not nascosti:
            return fig
        for tr in fig.data:
            if tr.name in nascosti:
                tr.visible = 'legendonly'
    except Exception as e:
        print(f"⚠ [legenda] {graph_id}: {e}", flush=True)
    return fig


def _scrivi_nascosti(username: str, tutti: dict):
    """Scrittura atomica + push su R2. Va chiamata con _NASCOSTI_LOCK preso."""
    path = _nascosti_path(username)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(tutti, f)
    os.replace(tmp, path)
    dc.cloud_push(path)


def _dimentica_nascosti(graph_id: str, nomi: set):
    """Toglie `nomi` dalle serie spente di `graph_id` (se c'erano)."""
    username = _get_username()
    with _NASCOSTI_LOCK:
        tutti = _leggi_nascosti(username)
        prima = set(tutti.get(graph_id, []))
        dopo = prima - set(nomi)
        if dopo == prima:
            return
        tutti[graph_id] = sorted(dopo)
        _scrivi_nascosti(username, tutti)


def _cl_buf(username: str) -> dict:
    with _CL_LOCK:
        if username not in _CL_BUFFERS:
            _CL_BUFFERS[username] = {}
        return _CL_BUFFERS[username]


def _cl_state(username: str) -> dict:
    with _CL_LOCK:
        if username not in _CL_STATES:
            _CL_STATES[username] = {'status': 'idle', 'current': 0, 'total': 0, 'errors': [], 'suggestions': {}}
        return _CL_STATES[username]


def _cl_clear(username: str):
    with _CL_LOCK:
        _CL_BUFFERS[username] = {}
        _CL_STATES[username]  = {'status': 'idle', 'current': 0, 'total': 0, 'errors': [], 'suggestions': {}}


def _user_cache_path(username: str, filename: str = None) -> Path:
    fn   = filename or _active_file_store.get('filename', 'ETF.xlsx')
    stem = Path(fn).stem
    return SESSIONS_DIR / f'market_data_{stem}_user_{username}.pkl'


def _build_ticker_list(filename='ETF.xlsx'):
    df   = pd.read_excel(_xlsx_path(filename))
    cols = df.columns.tolist()
    return list(df[cols[0]]), list(df[cols[1]]), list(df[cols[2]])



def _clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Corregge valori fuori scala ×100 o ÷100 (es. Yahoo Finance che alterna GBp↔GBP/EUR).
    Per ogni asset:
    - valori < 2% della mediana → troppo bassi (÷100) → ×100
    - valori > 50× la mediana  → troppo alti  (×100)  → ÷100
    Soglie molto conservative: non tocca nulla che non sia inequivocabilmente sbagliato.
    """
    df = df.copy()
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        med = s.median()
        if med <= 0:
            continue
        # valori troppo bassi (÷100)
        low_mask = (df[col] > 0) & (df[col] < med * 0.02)
        if low_mask.any():
            df.loc[low_mask, col] = df.loc[low_mask, col] * 100
            print(f"  ⚠ {col}: {low_mask.sum()} valori ×100 (erano < 2% mediana)")
        # valori troppo alti (×100) — ricalcola mediana dopo eventuale correzione
        med2 = df[col].dropna().median()
        high_mask = (df[col] > 0) & (df[col] > med2 * 50)
        if high_mask.any():
            df.loc[high_mask, col] = df.loc[high_mask, col] / 100
            print(f"  ⚠ {col}: {high_mask.sum()} valori ÷100 (erano > 50× mediana)")
    return df


# Quota minima di titoli con un prezzo VERO perche' una data in coda resti nel file.
_CODA_MIN_REALI = 0.5


def _taglia_coda_vuota(prezzi: pd.DataFrame, reali: dict) -> pd.DataFrame:
    """Toglie in coda le date in cui la maggior parte dei titoli non ha un prezzo vero.

    Di notte (job 00:00-02:30) Yahoo restituisce gia' la riga del giorno appena chiuso
    ma senza i prezzi di quasi tutti i titoli europei e americani; il ffill la riempiva
    col giorno prima e, sui titoli esteri, la divideva per il cambio NUOVO. Risultato:
    l'ultima data del file era sempre falsa (0% sui titoli in euro, solo il movimento
    del cambio sugli altri) e si correggeva da sola la notte dopo, quando ne arrivava
    un'altra falsa. Meglio un file che finisce il giorno prima, con dati veri.

    reali: {descrizione: Serie bool, True dove Yahoo ha dato un prezzo (prima del
    ffill)}. Votano solo i titoli che hanno quotato nelle ultime 10 date: uno sospeso
    da mesi non deve tenere bassa la quota. Le date in mezzo non si toccano mai."""
    if prezzi is None or prezzi.empty or not reali:
        return prezzi
    try:
        m = pd.DataFrame({k: v.astype(float) for k, v in reali.items()})
        m.index = pd.to_datetime(m.index)
        m = m.reindex(prezzi.index).fillna(0) > 0
        attivi = m.tail(10).any()
        m = m.loc[:, attivi[attivi].index]
        if m.shape[1] == 0:
            return prezzi
        quota = m.mean(axis=1)
        buone = quota[quota >= _CODA_MIN_REALI]
        if buone.empty:
            return prezzi
        ultima = buone.index.max()
        tolte = prezzi.index[prezzi.index > ultima]
        if len(tolte):
            print(f"  ✂ tolte {len(tolte)} date in coda senza prezzi veri "
                  f"({', '.join(d.strftime('%d/%m') for d in tolte)}): "
                  f"il file finisce al {ultima:%d/%m/%Y}")
            return prezzi.loc[:ultima]
    except Exception as e:
        print(f"  ⚠ controllo date in coda non riuscito: {e}")
    return prezzi


def _atomic_pkl_write(path: Path, data: dict):
    """Scrive il pkl in modo atomico: prima su .tmp, poi os.replace."""
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(data, f)
    os.replace(tmp, path)
    _cloud_push(path)           # replica su storage persistente (S3/R2)


def _do_add_tickers(new_tickers, new_descr, new_valuta, start_date, cache_file):
    """
    Scarica solo i nuovi ticker (stessa procedura nightly) su file temp,
    fa il merge con il pkl esistente, scrive atomicamente, aggiorna il buffer.
    Lo status rimane 'running' fino a merge completato.
    """
    global _DL_STATE, _DL_BUFFER
    total = len(new_tickers)
    tmp_pkl = cache_file.parent / (cache_file.stem + '_adding_new.pkl')

    try:
        # Scarica i nuovi ticker su file temporaneo (NON tocca il pkl di default)
        _do_download(new_tickers, new_descr, new_valuta, start_date,
                     cache_file=tmp_pkl, update_buffer=False)
        # _do_download lascia _DL_STATE['status'] invariato (update_buffer=False)

        if not tmp_pkl.exists():
            with _DL_LOCK:
                _DL_STATE['status'] = 'error'
            return

        with open(tmp_pkl, 'rb') as f:
            new_data = pickle.load(f)

        # Merge: leggi il pkl esistente, aggiungi le nuove colonne
        merged = dict(new_data)
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    ex = pickle.load(f)
                ex_op = ex.get('original_prices')
                ex_cr = ex.get('close_returns')
                ex_tm = dict(ex.get('ticker_map', {}))
                if ex_op is not None and ex_cr is not None:
                    for col in new_data['original_prices'].columns:
                        ex_op[col] = new_data['original_prices'][col].reindex(ex_op.index).ffill()
                        ex_cr[col] = new_data['close_returns'][col].reindex(ex_op.index)
                    ex_tm.update(new_data['ticker_map'])
                    merged['original_prices'] = ex_op
                    merged['close_returns']   = ex_cr
                    merged['ticker_map']      = ex_tm
                    merged['valuta_map']      = {**ex.get('valuta_map', {}),
                                                 **new_data.get('valuta_map', {})}
                    print(f"✓ Merge — {len(ex_op.columns)} asset totali")
            except Exception as e:
                print(f"⚠ Merge fallito, uso solo nuovi: {e}")

        # Scrittura atomica — il pkl di default viene sostituito solo qui
        _atomic_pkl_write(cache_file, merged)

        with _DL_LOCK:
            _DL_BUFFER.update(merged)
            _DL_STATE['status']  = 'done'
            _DL_STATE['current'] = total

    except Exception as e:
        print(f"❌ _do_add_tickers: {e}")
        with _DL_LOCK:
            _DL_STATE['status'] = 'error'
    finally:
        if tmp_pkl.exists():
            tmp_pkl.unlink()


def _do_reload_from_disk(cache_file, active_file='ETF.xlsx'):
    """Ricarica dati + ARIMA dal disco senza scaricare nulla da internet."""
    global _DL_STATE, _DL_BUFFER
    with _DL_LOCK:
        _DL_STATE = {'status': 'running', 'current': 0, 'total': 1, 'errors': []}
    try:
        if not cache_file.exists():
            with _DL_LOCK:
                _DL_STATE['status'] = 'error'
            print(f"⚠ Reload: {cache_file.name} non trovato")
            return
        with open(cache_file, 'rb') as f:
            data = pickle.load(f)
        # Carica anche ARIMA dal file separato
        arima_pkl = _arima_cache_path(active_file)
        if arima_pkl.exists():
            try:
                with open(arima_pkl, 'rb') as f:
                    ad = pickle.load(f)
                if ad.get('arima'):
                    data['arima']             = ad['arima']
                    data['arima_computed_at'] = ad.get('arima_computed_at', '')
            except Exception:
                pass
        with _DL_LOCK:
            _DL_BUFFER.update(data)
            _DL_STATE['status']  = 'done'
            _DL_STATE['current'] = 1
        print(f"✓ Dati ricaricati da disco — {data.get('saved_at', '?')}")
    except Exception as e:
        print(f"⚠ Reload dal disco fallito: {e}")
        with _DL_LOCK:
            _DL_STATE['status'] = 'error'


def _do_full_update(tickers, descr, valuta, start_date, cache_file, incremental=False):
    """Download incrementale o completo. ARIMA non viene eseguito qui (gira solo a mezzanotte)."""
    if incremental:
        _do_add_tickers(tickers, descr, valuta, start_date, cache_file)
    else:
        _do_download(tickers, descr, valuta, start_date, cache_file=cache_file, update_buffer=True)


def _do_download(tickers, descrizione, valuta, start_date, cache_file=None, update_buffer=True,
                 username=None, tipo=None, cerca_alternative=True):
    """Scarica da Yahoo Finance e salva nella cache; cache_file=None usa market_data.pkl.
    Se username è dato e update_buffer, scrive anche current.json (fonte unica).
    tipo: imposta '_tipo' in current.json (es. 'default:CRIPTO.xlsx').
    cerca_alternative=False: un ticker senza dati si riprova da solo e NON si
    sostituisce con un'altra quotazione (aggiornamento notturno: il file
    dell'utente non si cambia di nascosto).
    Restituisce i problemi trovati, per il Controllo asset."""
    global _DL_STATE, _DL_BUFFER
    _prima = (list(tickers), list(descrizione), list(valuta))
    tickers, descrizione, valuta, _saltati = _introvabili_filtra(tickers, descrizione, valuta)
    problemi = _problemi_saltati(*_prima, tickers)
    total = len(tickers)
    with _DL_LOCK:
        _DL_STATE = {'status': 'running', 'current': 0, 'total': total, 'errors': list(_saltati)}

    # Proxy e User-Agent da variabili d'ambiente (configura su Render se Yahoo blocca)
    _proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or None
    _ua    = (os.environ.get('YF_USER_AGENT') or
              'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
              'AppleWebKit/537.36 (KHTML, like Gecko) '
              'Chrome/124.0.0.0 Safari/537.36')

    _dl_kwargs = dict(auto_adjust=True, progress=False)
    if _proxy:
        # yfinance recente NON accetta proxy= in download() (TypeError). requests
        # usa già HTTPS_PROXY/https_proxy dall'ambiente; in più lo impostiamo via
        # set_config quando disponibile. NON passare proxy nei kwargs di download.
        try:
            yf.set_config(proxy=_proxy)
        except Exception:
            pass
        print(f"▶ Download via proxy: {_proxy.split('@')[-1]}")

    # Patch User-Agent sulla sessione requests usata da yfinance
    try:
        import yfinance.data as _yfd
        if hasattr(_yfd, 'YfData'):
            _yfd.YfData._headers = {'User-Agent': _ua}
    except Exception:
        pass

    # Cambi: valuta di ogni ticker secondo Yahoo e cambi EUR<valuta>=X che servono
    cambi       = dc.CambiEuro(tickers, valuta, start_date)
    all_prices  = {}
    failed_map  = {}   # {ticker: descrizione} per ticker non scaricati
    _resolved   = {}   # {descrizione: ticker_risolto} per aggiornare ticker_map
    valuta_map  = {}   # {descrizione: valuta con cui i prezzi sono stati convertiti}
    senza_cambio = set()
    reali       = {}   # {descrizione: dove Yahoo ha dato un prezzo} → _taglia_coda_vuota

    def _in_euro(px, desc, t, curr, dichiarata):
        """Mette in all_prices la serie in euro. Senza cambio l'asset resta fuori,
        con un errore visibile: lasciato in valuta passerebbe per euro.
        La valuta e' quella di Yahoo, sia per convertire sia da scrivere nel file."""
        if px.dropna().empty:
            raise ValueError(f"{t}: nessun prezzo")
        px_eur, codice, errore = cambi.converti(px, t, curr)
        if errore:
            print(f"⚠ {errore}")
            with _DL_LOCK:
                _DL_STATE['errors'].append(errore)
            senza_cambio.add(desc)
            problemi.append(dc.problema(desc, t, 'cambio_mancante', errore))
            return False
        all_prices[desc] = px_eur
        valuta_map[desc] = dc.valuta_da_salvare(dichiarata, codice)
        return True

    def _ripiega(t, desc, curr):
        """Ticker senza dati. Di giorno si sceglie la quotazione con più storico
        (ticker + valuta); con cerca_alternative=False si riprova solo lui."""
        if cerca_alternative:
            t_ok, curr_ok, px_ok = _find_working_ticker(t, start_date, _dl_kwargs, curr)
        else:
            t_ok, curr_ok, px_ok = _riprova_ticker(t, start_date, _dl_kwargs, curr)
        if not t_ok or px_ok is None:
            failed_map[t] = desc
            return
        if not _in_euro(px_ok, desc, t_ok, curr_ok, curr) or t_ok == t:
            return
        _resolved[desc] = t_ok
        with _DL_LOCK:
            _DL_STATE.setdefault('auto_fixed', {})[t] = f"{t_ok} ({curr_ok})"
        problemi.append(_problema_sostituito(desc, t, t_ok, curr_ok))
        print(f"✅ Auto-corretto: {t} → {t_ok} ({curr_ok})")

    for i in range(0, total, DOWNLOAD_BATCH_SIZE):
        bt = tickers[i:i + DOWNLOAD_BATCH_SIZE]
        bd = descrizione[i:i + DOWNLOAD_BATCH_SIZE]
        bv = valuta[i:i + DOWNLOAD_BATCH_SIZE]
        try:
            raw = yf.download(bt, start=start_date, group_by='ticker', **_dl_kwargs)
            if raw.empty:
                raise ValueError("risposta vuota")
            for j, t in enumerate(bt):
                desc, curr = bd[j], bv[j]
                try:
                    px = (raw[(t, 'Close')].copy() if isinstance(raw.columns, pd.MultiIndex)
                          else raw['Close'].copy())
                    if _in_euro(px.ffill(), desc, t, curr, curr):
                        reali[desc] = px.notna()
                except Exception:
                    _ripiega(t, desc, curr)
        except Exception:
            # Batch fallito (es. HTTP 404) → riprova ogni ticker rimasto senza dati
            for j2, t in enumerate(bt):
                if bd[j2] not in all_prices and bd[j2] not in senza_cambio:
                    _ripiega(t, bd[j2], bv[j2])
        _introvabili_aggiorna({tk: tk in failed_map for tk in bt})
        with _DL_LOCK:
            _DL_STATE['current'] = min(i + DOWNLOAD_BATCH_SIZE, total)
        time.sleep(0.3)

    # Per i ticker rimasti falliti, cerca suggerimenti testuali (max 6)
    if failed_map:
        suggestions = {}
        for t in list(failed_map.keys())[:6]:
            sug = _suggest_ticker(t)
            if sug:
                suggestions[t] = sug
                print(f"💡 Suggerimenti per {t}: {sug}")
            with _DL_LOCK:
                _DL_STATE['errors'].append(f"{t}: non trovato su Yahoo Finance")
        with _DL_LOCK:
            _DL_STATE['suggestions'] = suggestions
        nota = '' if cerca_alternative else " (restano i prezzi dell'ultimo aggiornamento)"
        problemi.extend(_problema_introvabile(d, t, suggestions.get(t), nota)
                        for t, d in failed_map.items())

    if not all_prices:
        with _DL_LOCK:
            _DL_STATE['status'] = 'error'
        print("❌ Download fallito: nessun dato")
        return problemi

    original_prices = pd.DataFrame(all_prices)
    original_prices.index = pd.to_datetime(original_prices.index)
    original_prices = _taglia_coda_vuota(original_prices, reali)
    original_prices = original_prices.ffill()
    original_prices = _clean_prices(original_prices)
    close_returns   = original_prices.pct_change(fill_method=None).clip(-_MAX_DAILY_RET, _MAX_DAILY_RET)
    ticker_map      = {descrizione[i]: _resolved.get(descrizione[i], tickers[i])
                       for i in range(len(tickers))}
    saved_at        = datetime.now().strftime('%d/%m/%Y %H:%M')

    data = {
        'date':            datetime.now().strftime('%Y-%m-%d'),
        'saved_at':        saved_at,
        'ticker_map':      ticker_map,
        'original_prices': original_prices,
        'close_returns':   close_returns,
        'valuta_map':      valuta_map,
    }
    target_pkl = cache_file or _MARKET_DATA_FILE
    try:
        _atomic_pkl_write(target_pkl, data)
        print(f"✓ {target_pkl.name} salvato — {len(all_prices)} asset — {saved_at}")
    except Exception as e:
        print(f"⚠ Salvataggio su disco fallito: {e}")

    # Fonte unica: current.json si scrive PRIMA di dire 'done', così il polling
    # legge già il file nuovo e il Controllo asset lo ha già guardato.
    if username and update_buffer:
        try:
            _write_user_json(close_returns, original_prices, ticker_map, valuta_map,
                             username=username, reset_state=True, tipo=tipo)
        except Exception as e:
            print(f"⚠ _do_download current.json fallito: {e}", flush=True)
        _controlla_dopo_download(username, problemi, 'download dati', azzera=True)
    with _DL_LOCK:
        if update_buffer:
            _DL_BUFFER.update(data)
            _DL_STATE['status'] = 'done'
        _DL_STATE['current'] = total
    return problemi


def _do_download_client(tickers, descrizione, valuta, start_date, username='anon', pesi_p1=None,
                        problemi_file=None):
    """Come `_do_download_client_impl`, ma non lascia mai lo stato su 'running'.

    Il polling mostra la barra di avanzamento finché legge `'running'`, e nessuno
    lo tira fuori da lì: se il thread moriva a metà (eccezione durante la
    scrittura di current.json, rete che non risponde) l'utente restava davanti a
    una barra che girava per sempre. Qui lo stato finisce sempre da qualche
    parte — 'done' se il lavoro è arrivato in fondo, 'error' altrimenti.
    """
    try:
        _do_download_client_impl(tickers, descrizione, valuta, start_date,
                                 username, pesi_p1, problemi_file)
    except Exception as e:
        import traceback
        print(f"❌ Download cliente [{username}] interrotto: {e}")
        traceback.print_exc()
    finally:
        with _CL_LOCK:
            st = _CL_STATES.setdefault(username, {})
            if st.get('status') == 'running':
                st['status'] = 'error'
                st.setdefault('errors', []).append(
                    "Il download si è interrotto prima di finire.")


def _do_download_client_impl(tickers, descrizione, valuta, start_date, username='anon', pesi_p1=None,
                             problemi_file=None):
    """Download per file cliente: dati isolati in _CL_BUFFERS[username].
    problemi_file: righe del file scartate prima del download (Controllo asset)."""
    _prima = (list(tickers), list(descrizione), list(valuta))
    valute_file = dict(zip(descrizione, valuta))   # anche degli asset non scaricati (Gestisci)
    tickers, descrizione, valuta, _saltati = _introvabili_filtra(tickers, descrizione, valuta)
    problemi = list(problemi_file or []) + _problemi_saltati(*_prima, tickers)
    total = len(tickers)
    with _CL_LOCK:
        _CL_STATES[username]  = {'status': 'running', 'current': 0, 'total': total,
                                 'errors': list(_saltati)}
        _CL_BUFFERS[username] = {}

    _proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or None
    _ua    = (os.environ.get('YF_USER_AGENT') or
              'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
              'AppleWebKit/537.36 (KHTML, like Gecko) '
              'Chrome/124.0.0.0 Safari/537.36')
    _dl_kwargs = dict(auto_adjust=True, progress=False)
    if _proxy:
        # yfinance recente non accetta proxy= in download(): requests usa già
        # HTTPS_PROXY dall'ambiente; lo impostiamo anche via set_config se c'è.
        try:
            yf.set_config(proxy=_proxy)
        except Exception:
            pass

    try:
        import yfinance.data as _yfd
        if hasattr(_yfd, 'YfData'):
            _yfd.YfData._headers = {'User-Agent': _ua}
    except Exception:
        pass

    # Cambi (valuta secondo Yahoo + EUR<valuta>=X): le chiamate di rete hanno un
    # timeout dentro CambiEuro, come il ciclo dei titoli qui sotto. Senza, se Yahoo
    # non rispondeva, il thread si bloccava PRIMA del primo titolo con la barra a 0.
    cambi      = dc.CambiEuro(tickers, valuta, start_date)
    all_prices = {}
    valuta_map = {}
    esclusi_fx = set()   # senza cambio: NON sono ticker introvabili
    non_trovati = {}     # {descrizione: ticker} senza nessun prezzo su Yahoo
    reali      = {}      # {descrizione: dove Yahoo ha dato un prezzo} → _taglia_coda_vuota

    for i in range(0, total, DOWNLOAD_BATCH_SIZE):
        bt = tickers[i:i + DOWNLOAD_BATCH_SIZE]
        bd = descrizione[i:i + DOWNLOAD_BATCH_SIZE]
        bv = valuta[i:i + DOWNLOAD_BATCH_SIZE]
        raw_res = [None]
        def _dl_batch(syms=bt):
            try:
                raw_res[0] = yf.download(syms, start=start_date,
                                         group_by='ticker', **_dl_kwargs)
            except Exception:
                pass
        _bt = threading.Thread(target=_dl_batch, daemon=True)
        _bt.start()
        _bt.join(timeout=60)  # max 60s per batch — se si blocca salta
        if _bt.is_alive() or raw_res[0] is None or raw_res[0].empty:
            with _CL_LOCK:
                _CL_STATES[username]['errors'].append(
                    f"Batch {i//DOWNLOAD_BATCH_SIZE+1} ({','.join(bt)}): timeout o risposta vuota")
            problemi.extend(dc.problema(d, t, 'non_scaricato',
                                        "Yahoo non ha risposto in tempo: riprova a caricare il file")
                            for t, d in zip(bt, bd))
        else:
            raw = raw_res[0]
            for j, t in enumerate(bt):
                desc, curr = bd[j], bv[j]
                try:
                    px = (raw[(t, 'Close')].copy() if isinstance(raw.columns, pd.MultiIndex)
                          else raw['Close'].copy())
                    if px.dropna().empty:
                        non_trovati[desc] = t
                        continue
                    px_eur, codice, errore = cambi.converti(px.ffill(), t, curr)
                    if errore:
                        esclusi_fx.add(desc)
                        with _CL_LOCK:
                            _CL_STATES[username]['errors'].append(errore)
                        problemi.append(dc.problema(desc, t, 'cambio_mancante', errore))
                    else:
                        all_prices[desc] = px_eur
                        reali[desc]      = px.notna()
                        # la valuta di Yahoo: quella con cui si converte e' anche
                        # quella che finisce nel file
                        valuta_map[desc] = dc.valuta_da_salvare(curr, codice)
                except KeyError:
                    non_trovati[desc] = t
                except Exception as e2:
                    with _CL_LOCK:
                        _CL_STATES[username]['errors'].append(f"{t}: {e2}")
                    problemi.append(dc.problema(desc, t, 'non_scaricato', f"Errore nel download: {e2}"))
            # Yahoo ha risposto: ora sappiamo davvero chi c'e' e chi no.
            _introvabili_aggiorna({tk: bd[k] not in all_prices and bd[k] not in esclusi_fx
                                   for k, tk in enumerate(bt)})
        with _CL_LOCK:
            _CL_STATES[username]['current'] = min(i + DOWNLOAD_BATCH_SIZE, total)
        time.sleep(0.3)

    if non_trovati:
        sug = {}
        for desc, t in non_trovati.items():
            s_t = _suggest_ticker(t) if len(sug) < 6 else []
            if s_t:
                sug[t] = s_t
            problemi.append(_problema_introvabile(desc, t, s_t, valuta=valute_file.get(desc, '')))
        with _CL_LOCK:
            st = _CL_STATES[username]
            st['errors'].extend(f"{t}: non trovato su Yahoo Finance" for t in non_trovati.values())
            st['suggestions'] = {**st.get('suggestions', {}), **sug}

    if not all_prices:
        _controlla_dopo_download(username, problemi, 'caricamento file', azzera=True)
        with _CL_LOCK:
            _CL_STATES[username]['status'] = 'error'
        print(f"❌ Download cliente [{username}] fallito: nessun dato")
        return

    original_prices = pd.DataFrame(all_prices)
    original_prices.index = pd.to_datetime(original_prices.index)
    original_prices = _taglia_coda_vuota(original_prices, reali)
    original_prices = original_prices.ffill()
    original_prices = _clean_prices(original_prices)
    close_returns   = original_prices.pct_change(fill_method=None).clip(-_MAX_DAILY_RET, _MAX_DAILY_RET)
    ticker_map      = {descrizione[i]: tickers[i] for i in range(len(tickers))}
    saved_at        = datetime.now().strftime('%d/%m/%Y %H:%M')

    with _CL_LOCK:
        _CL_BUFFERS[username].update({
            'date':            datetime.now().strftime('%Y-%m-%d'),
            'saved_at':        saved_at,
            'ticker_map':      ticker_map,
            'original_prices': original_prices,
            'close_returns':   close_returns,
            'valuta_map':      valuta_map,
            'valuta_file':     valute_file,
        })
        _CL_STATES[username]['current'] = total
    # Scrivi JSON e pesi P1 PRIMA di segnalare 'done' al poll
    _write_user_json(close_returns, original_prices, ticker_map, valuta_map, username=username, reset_state=True)
    # `_write_user_json(reset_state=True)` qui sopra azzera anche 'checked', e
    # nessuno lo rimetteva: il file caricato finiva in current.json con i prezzi e
    # con i pesi, ma con zero asset selezionati, e la pagina restava vuota a
    # download finito — sembrava che il sito si fosse bloccato. Si selezionano
    # tutti gli asset scaricati: i pesi restano quelli del file e definiscono P1,
    # la spunta serve solo a farli comparire nell'analisi.
    _update_user_json(checked=list(all_prices),
                      weights=({'P1': pesi_p1, 'P2': {}, 'P3': {}} if pesi_p1 else None),
                      username=username)
    print(f"✓ Selezionati {len(all_prices)} asset"
          + (f", pesi P1 su {len(pesi_p1)}" if pesi_p1 else " (il file non porta pesi)"))
    # Auto-save nella sessione di lavoro condivisa
    _sm.save_working(username, {
        'close_returns':   close_returns,
        'original_prices': original_prices,
        'ticker_map':      ticker_map,
        'valuta_map':      valuta_map,
        'saved_at':        saved_at,
        '_source':         'user_file',
    })
    _controlla_dopo_download(username, problemi, 'caricamento file', azzera=True)
    with _CL_LOCK:
        _CL_STATES[username]['status'] = 'done'
    # Caricare un file ticker da zero → file di lavoro Personale (persistito).
    _mark_personale(username)
    print(f"✓ Download cliente [{username}]: {len(all_prices)} asset isolati")


def _do_gestisci_download(new_tickers, new_descr, new_valuta, start_date, username, filename, all_descr=None,
                          persist_personale=False, valute_file=None, azzera_controllo=False, problemi_extra=None):
    """Scarica nuovi ticker da Gestisci, merge con i dati correnti (_DL_BUFFER), salva pkl utente.
    all_descr: lista completa delle descrizioni desiderate — filtra il merged result a questi soli.
    valute_file: {descrizione: valuta} di tutte le righe di Gestisci — comandano anche sugli
    asset non riscaricati. azzera_controllo: la lista è stata riscritta, i vecchi problemi
    di download nel Controllo asset non valgono più. problemi_extra: righe della lista
    non scaricate apposta (ticker già introvabili), da tenere nel Controllo asset."""
    _prima = (list(new_tickers), list(new_descr), list(new_valuta))
    new_tickers, new_descr, new_valuta, _saltati = _introvabili_filtra(
        new_tickers, new_descr, new_valuta)
    problemi = list(problemi_extra or []) + _problemi_saltati(*_prima, new_tickers)
    total    = len(new_tickers)
    user_pkl = SESSIONS_DIR / f'market_data_{Path(filename).stem}_user_{username}.pkl'

    with _DL_LOCK:
        _DL_STATE.update({'status': 'running', 'current': 0, 'total': total,
                          'errors': list(_saltati)})
    # Su file personale il polling legge il buffer CLIENT: tienilo allineato (running)
    with _CL_LOCK:
        _CL_STATES.setdefault(username, {}).update(
            {'status': 'running', 'current': 0, 'total': total, 'errors': list(_saltati)})

    # Non copiare il pkl esistente: partiamo sempre da zero per non includere ticker non voluti.
    # Se l'utente non ha un pkl, non creiamone uno adesso — lo creiamo dopo il merge.

    _proxy     = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or None
    _ua        = (os.environ.get('YF_USER_AGENT') or
                  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')
    _dl_kwargs = dict(auto_adjust=True, progress=False)
    if _proxy:
        # yfinance recente non accetta proxy= in download(): requests usa già
        # HTTPS_PROXY dall'ambiente; lo impostiamo anche via set_config se c'è.
        try:
            yf.set_config(proxy=_proxy)
        except Exception:
            pass
    try:
        import yfinance.data as _yfd
        if hasattr(_yfd, 'YfData'):
            _yfd.YfData._headers = {'User-Agent': _ua}
    except Exception:
        pass

    # Cambi: valuta di ogni ticker secondo Yahoo e cambi EUR<valuta>=X che servono
    cambi = dc.CambiEuro(new_tickers, new_valuta, start_date)

    all_prices       = {}
    _gestisci_failed = []   # ticker falliti → usati per suggerimenti
    _resolved_g = {}        # {descrizione: ticker_risolto} per aggiornare ticker_map
    new_vm      = {}        # {descrizione: valuta con cui i prezzi sono stati convertiti}
    reali_g     = {}        # {descrizione: dove Yahoo ha dato un prezzo} → _taglia_coda_vuota

    def _in_euro(px, desc, t, curr, dichiarata):
        """Serie in euro in all_prices; senza cambio l'asset resta fuori con un errore.
        La valuta e' quella di Yahoo, sia per convertire sia da scrivere nel file."""
        if px.dropna().empty:
            raise ValueError(f"{t}: nessun prezzo")
        px_eur, codice, errore = cambi.converti(px, t, curr)
        if errore:
            print(f"⚠ {errore}")
            with _DL_LOCK:
                _DL_STATE['errors'].append(errore)
            with _CL_LOCK:
                _CL_STATES.setdefault(username, {}).setdefault('errors', []).append(errore)
            problemi.append(dc.problema(desc, t, 'cambio_mancante', errore))
            return False
        all_prices[desc] = px_eur
        new_vm[desc]     = dc.valuta_da_salvare(dichiarata, codice)
        return True

    for i in range(0, total, DOWNLOAD_BATCH_SIZE):
        bt = new_tickers[i:i + DOWNLOAD_BATCH_SIZE]
        bd = new_descr[i:i + DOWNLOAD_BATCH_SIZE]
        bv = new_valuta[i:i + DOWNLOAD_BATCH_SIZE]
        try:
            raw = yf.download(bt, start=start_date, group_by='ticker', **_dl_kwargs)
            if raw.empty:
                raise ValueError("risposta vuota")
            for j, t in enumerate(bt):
                desc, curr = bd[j], bv[j]
                try:
                    px = (raw[(t, 'Close')].copy() if isinstance(raw.columns, pd.MultiIndex)
                          else raw['Close'].copy())
                    if _in_euro(px.ffill(), desc, t, curr, curr):
                        reali_g[desc] = px.notna()
                except Exception:
                    # Nessun dato: scegli la quotazione con più storico (ticker + valuta)
                    t_ok, curr_ok, px_ok = _find_working_ticker(t, start_date, _dl_kwargs, curr)
                    if t_ok and px_ok is not None:
                        if not _in_euro(px_ok, desc, t_ok, curr_ok, curr):
                            continue
                        _resolved_g[desc] = t_ok
                        if t_ok != t:
                            problemi.append(_problema_sostituito(desc, t, t_ok, curr_ok))
                        with _DL_LOCK:
                            _DL_STATE.setdefault('auto_fixed', {})[t] = f"{t_ok} ({curr_ok})"
                        with _CL_LOCK:
                            _CL_STATES.setdefault(username, {}).setdefault('auto_fixed', {})[t] = f"{t_ok} ({curr_ok})"
                        print(f"✅ Auto-corretto gestisci: {t} → {t_ok} ({curr_ok})")
                    else:
                        _gestisci_failed.append(t)
        except Exception:
            # Batch fallito (es. HTTP 404 su tutti) → riprova ciascun ticker individualmente
            for j, t in enumerate(bt):
                desc, curr = bd[j], bv[j]
                t_ok, curr_ok, px_ok = _find_working_ticker(t, start_date, _dl_kwargs, curr)
                if t_ok and px_ok is not None:
                    if not _in_euro(px_ok, desc, t_ok, curr_ok, curr):
                        continue
                    _resolved_g[desc] = t_ok
                    if t_ok != t:
                        problemi.append(_problema_sostituito(desc, t, t_ok, curr_ok))
                    with _DL_LOCK:
                        _DL_STATE.setdefault('auto_fixed', {})[t] = f"{t_ok} ({curr_ok})"
                    with _CL_LOCK:
                        _CL_STATES.setdefault(username, {}).setdefault('auto_fixed', {})[t] = f"{t_ok} ({curr_ok})"
                    print(f"✅ Auto-corretto gestisci (batch-err): {t} → {t_ok} ({curr_ok})")
                else:
                    _gestisci_failed.append(t)
        _introvabili_aggiorna({tk: tk in _gestisci_failed for tk in bt})
        with _DL_LOCK:
            _DL_STATE['current'] = min(i + DOWNLOAD_BATCH_SIZE, total)
        time.sleep(0.3)

    # Per i ticker rimasti falliti, cerca suggerimenti testuali
    if _gestisci_failed:
        sug = {}
        for t in _gestisci_failed[:6]:
            s = _suggest_ticker(t)
            if s:
                sug[t] = s
                print(f"💡 Suggerimenti per {t}: {s}")
            with _DL_LOCK:
                _DL_STATE['errors'].append(f"{t}: non trovato su Yahoo Finance")
        if sug:
            with _DL_LOCK:
                _DL_STATE['suggestions'] = {**_DL_STATE.get('suggestions', {}), **sug}
            with _CL_LOCK:
                st = _CL_STATES.setdefault(username, {})
                st['suggestions'] = {**st.get('suggestions', {}), **sug}
        _descr_di = dict(zip(new_tickers, new_descr))
        problemi.extend(_problema_introvabile(_descr_di.get(t, t), t, sug.get(t),
                                              valuta=(valute_file or {}).get(_descr_di.get(t, t), ''))
                        for t in _gestisci_failed)

    if not all_prices:
        with _DL_LOCK:
            _DL_STATE['status'] = 'error'
        with _CL_LOCK:
            _CL_STATES.setdefault(username, {})['status'] = 'error'
        print(f"❌ Gestisci [{username}]: nessun dato scaricato")
        _controlla_dopo_download(username, problemi, 'Gestisci', azzera=azzera_controllo,
                                 riscaricati=_prima[1])
        return

    new_prices = pd.DataFrame(all_prices)
    new_prices.index = pd.to_datetime(new_prices.index)
    new_prices = _taglia_coda_vuota(new_prices, reali_g)
    new_prices = new_prices.ffill()
    new_prices = _clean_prices(new_prices)

    new_tm     = {new_descr[i]: _resolved_g.get(new_descr[i], new_tickers[i])
                  for i in range(len(new_tickers))}
    merged_op  = new_prices.copy()
    merged_tm  = dict(new_tm)
    merged_vm  = dict(new_vm)

    # Merge con i dati esistenti. FONTE PRIMARIA: current.json (sempre la lista
    # corrente completa) → l'accodo non perde mai gli asset esistenti.
    # Fallback: pkl utente, poi _DL_BUFFER.
    ex_op, ex_tm, ex_vm = None, {}, {}
    try:
        _cur = json.load(open(_user_json_path(username)))
        _cols = {}
        for _a, _v in _cur.items():
            if isinstance(_v, dict) and _v.get('prices') and _v.get('dates'):
                _cols[_a] = pd.Series(_v['prices'], index=pd.to_datetime(_v['dates']))
                ex_tm[_a] = _v.get('ticker') or _a
                ex_vm[_a] = _v.get('currency') or 'EUR'
        if _cols:
            ex_op = pd.DataFrame(_cols).sort_index()
            print(f"✓ Merge gestisci da current.json — {len(ex_op.columns)} asset esistenti")
    except Exception as _e:
        ex_op, ex_tm, ex_vm = None, {}, {}

    if (ex_op is None or ex_op.empty) and user_pkl.exists():
        try:
            with open(user_pkl, 'rb') as f:
                ex = pickle.load(f)
            ex_op = ex.get('original_prices')
            ex_tm = dict(ex.get('ticker_map', {}))
            ex_vm = dict(ex.get('valuta_map', {}))
            print(f"✓ Merge gestisci da pkl utente")
        except Exception as e:
            print(f"⚠ Merge gestisci pkl fallito: {e}")
            ex_op, ex_tm, ex_vm = None, {}, {}

    if ex_op is None or ex_op.empty:
        with _DL_LOCK:
            ex_op = _DL_BUFFER.get('original_prices')
            ex_tm = dict(_DL_BUFFER.get('ticker_map', {}))
            ex_vm = dict(_DL_BUFFER.get('valuta_map', {}))
        if ex_op is not None and not ex_op.empty:
            print(f"✓ Merge gestisci da _DL_BUFFER — {len(ex_op.columns)} asset esistenti")

    if ex_op is not None and not ex_op.empty:
        ex_op = ex_op.copy()
        for col in new_prices.columns:
            ex_op[col] = new_prices[col].reindex(ex_op.index).ffill()
        merged_op = ex_op
        ex_tm.update(new_tm)
        merged_tm = ex_tm
        merged_vm = {**ex_vm, **new_vm}
        print(f"✓ Merge gestisci — {len(merged_op.columns)} asset pre-filtro")

    # Le valute scritte in Gestisci valgono solo per gli asset non riscaricati:
    # per quelli appena scaricati comanda la valuta con cui sono stati convertiti
    # (quella di Yahoo), altrimenti il file tornerebbe a dire 'EUR' su un titolo
    # in dollari subito dopo averlo convertito dai dollari.
    for _d, _v in (valute_file or {}).items():
        if _d not in new_vm and dc.valuta_dichiarata(_v):
            merged_vm[_d] = dc.valuta_dichiarata(_v)

    # Filtra: tieni solo le descrizioni che l'utente vuole (all_descr)
    if all_descr is not None:
        want = set(all_descr)
        keep = [c for c in merged_op.columns if c in want]
        merged_op = merged_op[keep]
        merged_tm = {k: v for k, v in merged_tm.items() if k in want}
        merged_vm = {k: v for k, v in merged_vm.items() if k in want}
        print(f"✓ Filtro gestisci — {len(merged_op.columns)} asset finali")

    merged_cr   = merged_op.pct_change(fill_method=None)
    saved_at    = datetime.now().strftime('%d/%m/%Y %H:%M')
    merged_data = {
        'date':            datetime.now().strftime('%Y-%m-%d'),
        'saved_at':        saved_at,
        'ticker_map':      merged_tm,
        'original_prices': merged_op,
        'close_returns':   merged_cr,
        'valuta_map':      merged_vm,
    }
    _atomic_pkl_write(user_pkl, merged_data)
    # current.json e Controllo asset PRIMA di dire 'done': il polling legge il file nuovo
    _write_user_json(merged_cr, merged_op, merged_tm, merged_vm, username=username)
    _controlla_dopo_download(username, problemi, 'Gestisci', azzera=azzera_controllo,
                             riscaricati=_prima[1])
    with _DL_LOCK:
        _DL_BUFFER.update(merged_data)
        _DL_STATE['status']  = 'done'
        _DL_STATE['current'] = total
    # Stato client 'done': il polling (su file personale) legge current.json aggiornato
    with _CL_LOCK:
        _CL_STATES.setdefault(username, {}).update({'status': 'done', 'current': total})
    print(f"✓ Gestisci [{username}]: {user_pkl.name} — {len(merged_op.columns)} asset")

    # L'accodo modifica il file → tipo "personale" dentro current.json (un solo
    # file, nessuna copia). Così al rientro current.json viene ricaricato com'è.
    if persist_personale:
        _set_tipo('personale', username=username)


# ─────────────────────────────────────────────────────────────────────────────
# ISIN → Ticker conversion helpers
# ─────────────────────────────────────────────────────────────────────────────
import re as _re_isin

_ISIN_PATTERN = _re_isin.compile(r'^[A-Z]{2}[A-Z0-9]{9}[0-9]$')

_DEFAULT_PORTFOLIO_ROWS = [
    ('ISAC.L',    'Az. ACWI',                    'USD'),
    ('SWDA.MI',   'Az. World',                    'EUR'),
    ('DBMFE.PA',  'Alt. MF',                      'EUR'),
    ('UIQ4.DE',   'Alt. Eu.Def',                  'EUR'),
    ('JEGA.MI',   'Alt. Pr.Inc.Ac',               'EUR'),
    ('INFL.PA',   'Alt. Inf.Br.',                 'EUR'),
    ('IWVU.L',    'Az. World Value Factor',        'USD'),
    ('QDVE.DE',   'AZ. USA Info Tech SP500',       'EUR'),
    ('CNDX.L',    'Az.USA Nasdaq100',              'USD'),
    ('CSSPX.MI',  'Az. USA SP500',                'EUR'),
    ('IUSG',      'Az. USA Growth SP500',          'USD'),
    ('VUG',       'Az. USA Growth',               'USD'),
    ('IVE',       'Az. USA Value SP500',           'USD'),
    ('ZPRV.DE',   'Az USA Value Small Cap',        'EUR'),
    ('R2US.MI',   'Az USA Small Cap Russell2000',  'EUR'),
    ('ZPRX.DE',   'Az EUROPA Value Small Cap',     'EUR'),
    ('XSX6.MI',   'Az. Europe Stoxx 600',          'EUR'),
    ('EIMI.MI',   'Az. Emerging Market',           'EUR'),
]


def _is_isin(s):
    return bool(_ISIN_PATTERN.match(str(s).strip().upper()))


def _parse_weight_col(series):
    """Normalizza una colonna pesi a float 0-100. Ritorna Series o None."""
    try:
        cleaned = series.astype(str).str.strip().str.replace('%', '', regex=False)
        nums = pd.to_numeric(cleaned, errors='coerce').dropna()
        if len(nums) == 0 or nums.min() < 0:
            return None
        if nums.max() <= 1.01:
            return (nums * 100).round(4)
        if nums.max() <= 100.01:
            return nums.round(4)
    except Exception:
        pass
    return None


_COL_TICKER = ('TICKER', 'SIMBOLO', 'SYMBOL', 'ISIN', 'CODICE', 'CODE', 'TITOLO', 'CUSIP')
_COL_DESCR  = ('DESCRIZIONE', 'DESCRIPTION', 'NOME', 'NAME', 'DENOMINAZIONE', 'ASSET')
_COL_VALUTA = ('VALUTA', 'CURRENCY', 'DIVISA', 'CCY')


def _testo_cella(x):
    t = '' if x is None else str(x).strip()
    return '' if t.lower() in ('nan', 'none', 'nat') else t


def _sembra_valuta(serie):
    """Una colonna presa per posizione e' la valuta solo se contiene codici (USD, GBp)."""
    v = [t for t in (_testo_cella(x) for x in serie) if t]
    return bool(v) and sum(bool(_re_isin.fullmatch(r'[A-Za-z]{3,4}', t)) for t in v) >= len(v) / 2


def _leggi_lista_asset(df, esclusa=None):
    """Righe di un file lista asset → (righe, problemi), righe = [(indice, ticker,
    descrizione, valuta)].

    Le colonne si cercano per intestazione (TICKER/SIMBOLO, DESCRIZIONE/NOME,
    VALUTA/CURRENCY); dove l'intestazione manca vale la posizione classica
    (1ª ticker, 2ª descrizione, 3ª valuta). La valuta scritta serve solo come
    ripiego: quella buona la dice Yahoo al download, ed e' quella che poi resta.
    Righe senza ticker e descrizioni ripetute non si caricano e diventano problemi.
    esclusa: colonna da non prendere per posizione (i pesi)."""
    cols = list(df.columns)
    nomi = {}
    for c in cols:
        nomi.setdefault(str(c).strip().upper(), c)
    def _cerca(chiavi):
        return next((nomi[k] for k in chiavi if k in nomi), None)
    c_t, c_d, c_v = _cerca(_COL_TICKER), _cerca(_COL_DESCR), _cerca(_COL_VALUTA)
    if c_t is None:
        c_t = cols[0]
    usate = {c for c in (c_t, c_d, c_v, esclusa) if c is not None}
    if c_d is None and len(cols) > 1 and cols[1] not in usate:
        c_d = cols[1]
        usate.add(c_d)
    if c_v is None and len(cols) > 2 and cols[2] not in usate and _sembra_valuta(df[cols[2]]):
        c_v = cols[2]

    righe, problemi, viste = [], [], {}
    for idx, r in df.iterrows():
        t = _testo_cella(r[c_t])
        d = _testo_cella(r[c_d]) if c_d is not None else ''
        v = dc.valuta_dichiarata(_testo_cella(r[c_v])) if c_v is not None else ''
        if not t:
            if d:
                problemi.append(dc.problema(d, '', 'ticker_mancante',
                                            'Riga del file senza ticker: non caricata'))
            continue
        d = d or t
        if d in viste:
            problemi.append(dc.problema(
                d, t, 'descrizione_duplicata',
                f"Descrizione ripetuta nel file: caricata la riga con {viste[d]}, scartata quella con {t}"))
            continue
        viste[d] = t
        righe.append((idx, t, d, v))
    return righe, problemi


def _detect_ticker_and_weight_cols(df):
    """Restituisce (ticker_col, weight_col, weight_series)."""
    _TICKER_H = {'ticker', 'isin', 'simbolo', 'symbol', 'codice', 'code', 'titolo', 'cusip'}
    _WEIGHT_H = {'peso', 'weight', 'allocation', '%', 'pct', 'percentual',
                 'quota', 'alloc', 'perc', 'ponder', 'peso %', 'weight %'}

    ticker_col = None
    for col in df.columns:
        if str(col).strip().lower() in _TICKER_H:
            ticker_col = col
            break
    if ticker_col is None:
        ticker_col = df.columns[0]

    weight_col, w_vals = None, None
    for col in df.columns:
        if col == ticker_col:
            continue
        if str(col).strip().lower() in _WEIGHT_H:
            w_vals = _parse_weight_col(df[col])
            if w_vals is not None:
                weight_col = col
                break
    if weight_col is None:
        for col in df.columns:
            if col == ticker_col:
                continue
            w_vals = _parse_weight_col(df[col])
            if w_vals is not None:
                weight_col = col
                break

    return ticker_col, weight_col, w_vals


_OPENFIGI_EXCH = {
    'LN': '.L',   'IM': '.MI',  'GY': '.DE',  'FP': '.PA',
    'NA': '.AS',  'BB': '.BR',  'SM': '.MC',  'VX': '.SW',
    'SW': '.SW',  'AV': '.VI',  'SS': '.ST',  'HE': '.HE',
    'DC': '.CO',  'OS': '.OL',  'LI': '.LI',
}


_TICKER_SUFFIXES = ['.MI', '.DE', '.L', '.PA', '.AS', '.MC', '.SW', '.OL', '.ST', '.HE', '.CO', '.VI', '.BR', '.LI']
# Valuta implicita di alcuni suffissi (fallback quando la ricerca Yahoo non la dà)
_SUFFIX_CCY = {'.L': 'GBP', '.SW': 'CHF'}   # gli altri suffissi europei sono in EUR


def _yahoo_currency(sym, fallback='EUR'):
    """Valuta reale di quotazione di un simbolo Yahoo (via fast_info), con fallback
    sul suffisso di borsa. Es. BTCW.SW→CHF, BTCW.L→USD, AAPL→USD.
    Serve perché yf.Search NON restituisce la valuta in modo affidabile."""
    # Codice esatto di Yahoo: 'GBp' (penny) in maiuscolo diventerebbe sterline.
    c = dc.valuta_yahoo(sym)
    if c:
        return c
    for sfx, ccy in _SUFFIX_CCY.items():
        if sym.upper().endswith(sfx):
            return ccy
    return 'USD' if '.' not in sym else fallback


def _riprova_ticker(ticker, start_date, dl_kwargs, currency='EUR'):
    """Riscarica un solo ticker senza cercarne altri. Stesso risultato di
    _find_working_ticker: (ticker, valuta, serie) oppure (None, None, None)."""
    try:
        px = dc._colonna_close(yf.download(ticker, start=start_date, **dl_kwargs), ticker)
    except Exception:
        return None, None, None
    if not isinstance(px, pd.Series) or px.dropna().shape[0] <= 10:
        return None, None, None
    return ticker, currency, px.ffill()


def _find_working_ticker(ticker, start_date, dl_kwargs, currency='EUR'):
    """
    Quando un ticker/ISIN non ha dati, cerca su Yahoo TUTTE le quotazioni dello
    stesso strumento (ricerca per ISIN o per simbolo) più i suffissi di borsa
    europei, scarica i candidati in un unico batch e sceglie quello con il MAGGIOR
    numero di dati storici. Restituisce (ticker_ok, valuta_ok, serie_prezzi) — con
    la valuta della quotazione scelta — altrimenti (None, None, None).
    """
    ticker = (ticker or '').strip()
    if not ticker:
        return None, None, None

    # 1) Raccogli i candidati {simbolo: valuta} da ricerca Yahoo (ISIN o simbolo)
    cands = {}
    try:
        if _is_isin(ticker):
            for sym, _name, curr in _yahoo_search_isin(ticker.upper(), ''):
                if sym:
                    cands.setdefault(sym, curr or currency)
        else:
            s = yf.Search(ticker, max_results=10, news_count=0)
            for q in (s.quotes or []):
                if str(q.get('quoteType', '')).upper() not in ('EQUITY', 'ETF', 'FUND', 'MUTUALFUND'):
                    continue
                sym = q.get('symbol', '').strip()
                if sym:
                    cands.setdefault(sym, q.get('currency') or currency)
    except Exception:
        pass

    # Suffissi di borsa europei (solo se il simbolo non ne ha già uno)
    if '.' not in ticker:
        for sfx in _TICKER_SUFFIXES:
            cands.setdefault(ticker + sfx, _SUFFIX_CCY.get(sfx, 'EUR'))

    if not cands:
        return None, None, None

    # 2) Scarica i candidati e scegli quello con più dati storici
    symbols = list(cands.keys())[:8]
    try:
        raw = yf.download(symbols, start=start_date, group_by='ticker', **dl_kwargs)
    except Exception:
        return None, None, None
    if raw is None or raw.empty:
        return None, None, None

    best_sym, best_curr, best_px, best_n = None, None, None, 0
    for sym in symbols:
        try:
            col = (raw[(sym, 'Close')].copy()
                   if isinstance(raw.columns, pd.MultiIndex)
                   else raw['Close'].copy())
            col = col.dropna()
            n = int(col.shape[0])
            if n > best_n and n > 10:          # almeno 10 barre valide
                best_sym, best_curr, best_px, best_n = sym, cands[sym], col.ffill(), n
        except Exception:
            pass

    if best_sym:
        curr_final = _yahoo_currency(best_sym, currency)
        return best_sym, curr_final, best_px
    return None, None, None


def _suggest_ticker(ticker):
    """
    Lista di suggerimenti testuali per un ticker fallito (usata per il messaggio UI
    quando anche _find_working_ticker non ha trovato nulla).
    """
    suggestions = []
    try:
        s = yf.Search(ticker, max_results=6, news_count=0)
        for q in (s.quotes or []):
            sym  = q.get('symbol', '').strip()
            name = (q.get('shortname') or q.get('longname') or '')[:40]
            if sym and sym.upper() != ticker.upper():
                candidate = f'{sym}' + (f' — {name}' if name else '')
                if candidate not in suggestions:
                    suggestions.append(candidate)
                    if len(suggestions) >= 4:
                        break
    except Exception:
        pass
    return suggestions


def _yahoo_search_isin(isin, ua):
    """Cerca ISIN: yf.Search con retry, poi OpenFIGI come fallback."""
    results = []

    # 1. yf.Search con retry su rate-limit
    for attempt in range(3):
        try:
            s = yf.Search(isin, max_results=10, news_count=0)
            for q in (s.quotes or []):
                if q.get('quoteType') not in ('EQUITY', 'ETF', 'FUND', 'MUTUALFUND',
                                              'Equity', 'ETF', 'Fund', 'Mutualfund'):
                    continue
                sym  = q.get('symbol', '').strip()
                name = q.get('shortname') or q.get('longname') or sym
                curr = q.get('currency', 'EUR')
                if sym:
                    results.append((sym, name, curr))
            break  # successo, esci dal retry
        except Exception:
            if attempt < 2:
                time.sleep(1.0)

    if results:
        return results

    # 2. OpenFIGI come fallback (Bloomberg ISIN→ticker, gratuito)
    try:
        import requests as _rq
        r = _rq.post(
            'https://api.openfigi.com/v3/mapping',
            json=[{'idType': 'ID_ISIN', 'idValue': isin}],
            headers={'Content-Type': 'application/json'},
            timeout=10,
        )
        for entry in (r.json()[0].get('data') or []):
            ticker_base = entry.get('ticker', '').strip()
            exch        = entry.get('exchCode', '')
            suffix      = _OPENFIGI_EXCH.get(exch, '')
            sym         = ticker_base + suffix if ticker_base else ''
            name        = entry.get('name', sym)
            if sym:
                results.append((sym, name, 'EUR'))
    except Exception:
        pass

    return results


def _best_ticker_from_candidates(candidates, start_date, dl_kwargs):
    """Tra i candidati sceglie quello con più dati storici.
    Con 1 solo candidato lo accetta direttamente (yf.Search già restituisce il migliore).
    Con più candidati fa un batch download per confrontare."""
    if not candidates:
        return None
    # Candidato unico: fidarsi di yf.Search senza download aggiuntivo
    if len(candidates) == 1:
        return candidates[0]
    # Più candidati: confronta con batch download
    symbols = [c[0] for c in candidates[:6]]
    try:
        raw = yf.download(symbols, start=start_date, group_by='ticker', **dl_kwargs)
        if raw.empty:
            return candidates[0]
        best_sym, best_n = None, 0
        for sym in symbols:
            try:
                col = (raw[(sym, 'Close')] if isinstance(raw.columns, pd.MultiIndex)
                       else raw['Close'])
                n = int(col.dropna().shape[0])
                if n > best_n:
                    best_n, best_sym = n, sym
            except Exception:
                pass
        if best_sym:
            return next((c for c in candidates if c[0] == best_sym), candidates[0])
    except Exception:
        pass
    return candidates[0]


def _run_isin_conversion(file_bytes, username, req_id):
    """Thread principale: ISIN→ticker, costruisce Excel, avvia download dati."""
    import io as _io

    ua = ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
          'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36')
    dl_kwargs  = dict(auto_adjust=True, progress=False)
    start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')

    def _upd(**kw):
        with _ISIN_LOCK:
            if _ISIN_STATE.get('req_id') != req_id:
                return False
            _ISIN_STATE.update(kw)
            return True

    try:
        df = _read_asset_excel(file_bytes)
    except Exception as e:
        _upd(running=False, done=True, progress=f'⚠ Errore lettura file: {e}')
        return

    if df.empty:
        _upd(running=False, done=True, progress='⚠ File vuoto.')
        return

    ticker_col, weight_col, w_vals = _detect_ticker_and_weight_cols(df)

    # Rileva colonna descrizione e valuta per il modo TICKER
    col_names = df.columns.tolist()
    desc_col  = col_names[1] if len(col_names) > 1 else None
    curr_col  = col_names[2] if len(col_names) > 2 else None

    rows = df[ticker_col].dropna().astype(str).str.strip().tolist()
    rows = [r for r in rows if r and r.lower() not in ('nan', '')]

    # Rileva modalità: ISIN o TICKER
    n_isins   = sum(1 for r in rows if _is_isin(r.strip().upper()))
    mode_isin = n_isins > 0   # True = file con ISIN, False = file con ticker
    _upd(n_total=len(rows), n_done=0,
         progress=f'Modalità: {"conversione ISIN" if mode_isin else "validazione ticker"} — {len(rows)} righe')

    converted, excluded = [], []

    for idx, raw_val in enumerate(rows):
        if not _upd(progress=f'Analisi {idx+1}/{len(rows)}: {raw_val}…', n_done=idx):
            return

        val_up = raw_val.strip().upper()

        if _is_isin(val_up):
            # ── Modalità ISIN: cerca ticker su Yahoo ─────────────────────────
            candidates = _yahoo_search_isin(val_up, ua)
            time.sleep(0.4)
            if not candidates:
                excluded.append((raw_val, 'ISIN non trovato su Yahoo Finance'))
                continue
            ticker, name, currency = candidates[0]
        else:
            # ── Modalità TICKER: leggi da file ───────────────────────────────
            ticker = val_up
            try:
                row_df = df[df[ticker_col].astype(str).str.strip().str.upper() == val_up]
                name   = str(row_df[desc_col].iloc[0]).strip() if desc_col and not row_df.empty else ticker
                currency = str(row_df[curr_col].iloc[0]).strip().upper() if curr_col and not row_df.empty else 'EUR'
                if currency.lower() in ('nan', ''):
                    currency = 'EUR'
            except Exception:
                name, currency = ticker, 'EUR'

        # Peso
        peso = None
        if weight_col is not None and w_vals is not None:
            try:
                mask = df[ticker_col].astype(str).str.strip() == raw_val
                idx_match = df[mask].index
                if not idx_match.empty and idx_match[0] in w_vals.index:
                    peso = float(w_vals.loc[idx_match[0]])
            except Exception:
                pass

        converted.append((ticker, name, currency, peso))

    # ── Validazione / correzione ticker (solo modalità TICKER) ───────────────
    # OpenFIGI (Bloomberg) + yf.Search per trovare il simbolo Yahoo corretto
    # con l'estensione di borsa giusta (.MI, .L, .DE…) basata sulla valuta.
    if converted and not mode_isin:
        import requests as _rq

        # Mappa codice exchange OpenFIGI → suffisso Yahoo + valuta tipica
        _EXCH = {
            'LN': ('.L',  'GBP'), 'IM': ('.MI', 'EUR'), 'GY': ('.DE', 'EUR'),
            'FP': ('.PA', 'EUR'), 'NA': ('.AS', 'EUR'), 'BB': ('.BR', 'EUR'),
            'SM': ('.MC', 'EUR'), 'AV': ('.VI', 'EUR'), 'SS': ('.ST', 'SEK'),
            'HE': ('.HE', 'EUR'), 'DC': ('.CO', 'DKK'), 'OS': ('.OL', 'NOK'),
            'SW': ('.SW', 'CHF'), 'US': ('',    'USD'), 'UW': ('',    'USD'),
            'UN': ('',    'USD'), 'UA': ('',    'USD'),
        }
        # Preferenza borsa per valuta
        _PREF = {
            'EUR': ['IM','GY','FP','NA','BB','SM','AV','HE'],
            'GBP': ['LN'],
            'USD': ['UW','UN','US','UA'],
            'CHF': ['SW'], 'SEK': ['SS'], 'DKK': ['DC'], 'NOK': ['OS'],
        }

        def _resolve_ticker(ticker, currency):
            """Trova il simbolo Yahoo corretto tramite OpenFIGI, fallback yf.Search."""
            curr_up = (currency or 'EUR').strip().upper()

            # 1. OpenFIGI: cerca per ticker su tutti gli exchange
            try:
                r = _rq.post(
                    'https://api.openfigi.com/v3/mapping',
                    json=[{'idType': 'TICKER', 'idValue': ticker}],
                    headers={'Content-Type': 'application/json'},
                    timeout=8,
                )
                entries = r.json()[0].get('data') or []
                candidates = []
                for e in entries:
                    t_raw = e.get('ticker', '').strip()
                    exch  = e.get('exchCode', '')
                    if not t_raw or exch not in _EXCH:
                        continue
                    suffix, _ = _EXCH[exch]
                    candidates.append((t_raw + suffix, exch))

                # Scegli la borsa che corrisponde alla valuta del file
                prefs = _PREF.get(curr_up, [])
                for pref_exch in prefs:
                    for sym, exch in candidates:
                        if exch == pref_exch:
                            return sym, currency
                # Fallback: primo candidato OpenFIGI
                if candidates:
                    return candidates[0][0], currency
            except Exception:
                pass

            # 2. yf.Search come fallback
            try:
                s = yf.Search(ticker, max_results=10, news_count=0)
                quotes = [q for q in (s.quotes or [])
                          if q.get('quoteType') in
                          ('EQUITY','ETF','FUND','Mutualfund','Equity','Fund')]
                # Preferisci il quote con la valuta giusta
                for q in quotes:
                    if q.get('currency','').upper() == curr_up:
                        return q['symbol'], q.get('currency', currency)
                if quotes:
                    return quotes[0]['symbol'], quotes[0].get('currency', currency)
            except Exception:
                pass

            return ticker, currency  # nessuna correzione trovata

        ok = []
        n_tot = len(converted)
        for idx_v, (t, d, v, p) in enumerate(converted):
            if not _upd(progress=f'Verifica {idx_v+1}/{n_tot}: {t}…'):
                return

            new_sym, new_curr = _resolve_ticker(t, v)
            time.sleep(0.25)

            # Validazione rapida del simbolo trovato
            valid = [False]
            def _chk(sym=new_sym):
                try:
                    fi = yf.Ticker(sym).fast_info
                    valid[0] = bool(getattr(fi, 'currency', None))
                except Exception:
                    pass
            th = threading.Thread(target=_chk, daemon=True)
            th.start()
            th.join(timeout=6)

            if valid[0]:
                ok.append((new_sym, d, new_curr or v, p))
            else:
                excluded.append((t, f'Ticker non trovato su Yahoo Finance (provato: {new_sym})'))

        converted = ok

    if not _upd(progress='Creazione file Excel…', n_done=len(rows)):
        return

    # ── Excel output ──────────────────────────────────────────────────────────
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment

    wb = Workbook()
    ws = wb.active
    ws.title = 'Portafoglio'

    hdr_fill = PatternFill('solid', fgColor='1A3A5C')
    hdr_font = Font(bold=True, color='FFFFFF', size=10)
    hdr_aln  = Alignment(horizontal='center', vertical='center')
    has_pesi = any(c[3] is not None for c in converted)
    headers  = ['TICKER', 'DESCRIZIONE', 'VALUTA'] + (['Peso %'] if has_pesi else [])

    for ci, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=ci, value=h)
        c.fill, c.font, c.alignment = hdr_fill, hdr_font, hdr_aln

    ws.column_dimensions['A'].width = 14
    ws.column_dimensions['B'].width = 32
    ws.column_dimensions['C'].width = 8
    if has_pesi:
        ws.column_dimensions['D'].width = 10

    alt = PatternFill('solid', fgColor='EEF4FF')
    whi = PatternFill('solid', fgColor='FFFFFF')

    def _wr(r, t, d, v, p):
        f = alt if r % 2 == 0 else whi
        for ci, val in enumerate([t, d, v] + ([round(p, 2) if p is not None else ''] if has_pesi else []), 1):
            ws.cell(r, ci, val).fill = f

    row_n = 2
    # Modalità ISIN: aggiungi default come riferimento
    # Modalità TICKER: solo i ticker dell'utente (già validati)
    if mode_isin:
        for t, d, v in _DEFAULT_PORTFOLIO_ROWS:
            _wr(row_n, t, d, v, None)
            row_n += 1
    for t, d, v, p in converted:
        _wr(row_n, t, d, v, p)
        row_n += 1

    if excluded:
        ws2 = wb.create_sheet('Titoli non trovati')
        ws2.cell(1, 1, 'Valore originale').font = Font(bold=True)
        ws2.cell(1, 2, 'Motivo esclusione').font = Font(bold=True)
        ws2.column_dimensions['A'].width = 20
        ws2.column_dimensions['B'].width = 48
        for i, (v, r) in enumerate(excluded, 2):
            ws2.cell(i, 1, v)
            ws2.cell(i, 2, r)

    buf = _io.BytesIO()
    wb.save(buf)

    tickers = [c[0] for c in converted]
    descrs  = [c[1] for c in converted]
    valutas = [c[2] for c in converted]
    pesi    = [c[3] for c in converted]

    modo_txt = 'convertiti da ISIN' if mode_isin else 'validati'
    _upd(
        running=False, done=True,
        progress=f'✓ {len(converted)} titoli {modo_txt}, {len(excluded)} esclusi.',
        result_bytes=buf.getvalue(),
        tickers=tickers, descr=descrs, valuta=valutas, pesi=pesi,
    )

    if tickers:
        def _download_and_set_weights():
            # Assicura che _DL_BUFFER sia popolato prima del merge
            with _DL_LOCK:
                buf_op = _DL_BUFFER.get('original_prices')
            if buf_op is None and _MARKET_DATA_FILE.exists():
                try:
                    with open(_MARKET_DATA_FILE, 'rb') as _f:
                        _d = pickle.load(_f)
                    with _DL_LOCK:
                        if not _DL_BUFFER.get('original_prices'):
                            _DL_BUFFER.update(_d)
                    buf_op = _d.get('original_prices')
                except Exception:
                    pass
            # all_descr = asset esistenti + nuovi da ISIN (non filtrare via il portafoglio)
            existing_descr = list(buf_op.columns) if buf_op is not None else []
            all_descr = existing_descr + [d for d in descrs if d not in existing_descr]
            _do_gestisci_download(tickers, descrs, valutas, start_date,
                                  username, 'ETF.xlsx', all_descr)
            if any(p is not None for p in pesi):
                w_map = {descrs[i]: pesi[i] for i in range(len(descrs))
                         if pesi[i] is not None}
                _update_user_json(weights={'P1': w_map, 'P2': {}, 'P3': {}},
                                  username=username)
        threading.Thread(target=_download_and_set_weights, daemon=True).start()


# ─────────────────────────────────────────────────────────────────────────────
# Carica solo nomi (avvio rapido)
# ─────────────────────────────────────────────────────────────────────────────
def load_ticker_names_only(filename='ETF.xlsx'):
    try:
        df        = pd.read_excel(_xlsx_path(filename))
        col_names = df.columns.tolist()
        if len(col_names) < 2:
            return [], {}
        tickers     = list(df[col_names[0]])
        descrizione = list(df[col_names[1]]) if len(col_names) > 1 else [str(t) for t in tickers]
        ticker_map  = {descrizione[i]: tickers[i] for i in range(len(tickers))}
        options     = [{'label': d, 'value': d} for d in descrizione]
        print(f"✓ Nomi caricati: {len(options)} asset da {filename}")
        return options, ticker_map
    except Exception as e:
        print(f"Errore lettura nomi: {e}")
        return [], {}


# ─────────────────────────────────────────────────────────────────────────────
# Gestione sessioni
# ─────────────────────────────────────────────────────────────────────────────
SESSIONS_DIR = Path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sessions'))
SESSIONS_DIR.mkdir(exist_ok=True)
_INDEX_FILE          = SESSIONS_DIR / 'index.json'
_MARKET_DATA_FILE    = SESSIONS_DIR / 'market_data.pkl'
_ACTIVE_TICKERS_FILE = SESSIONS_DIR / 'active_tickers.xlsx'

def _file_cache_path(filename='ETF.xlsx'):
    """Percorso del pkl di cache per un dato file (ETF usa market_data.pkl per compat)."""
    stem = Path(filename).stem
    if stem == 'ETF':
        return _MARKET_DATA_FILE
    return SESSIONS_DIR / f'market_data_{stem}.pkl'


def _arima_cache_path(filename='ETF.xlsx'):
    """Percorso del pkl ARIMA separato dal pkl principale."""
    stem = Path(filename).stem
    if stem == 'ETF':
        return SESSIONS_DIR / 'market_data_arima.pkl'
    return SESSIONS_DIR / f'market_data_{stem}_arima.pkl'


def _load_xlsx_rows(filename):
    """Carica un file xlsx da Files/ come lista di dict per DataTable."""
    try:
        df = pd.read_excel(_xlsx_path(filename))
        cols = df.columns.tolist()
        rows = []
        for _, row in df.iterrows():
            rows.append({
                'ticker':      str(row[cols[0]]),
                'descrizione': str(row[cols[1]]) if len(cols) > 1 else str(row[cols[0]]),
                'valuta':      str(row[cols[2]]) if len(cols) > 2 else 'EUR',
            })
        return rows
    except Exception as e:
        print(f"⚠ _load_xlsx_rows({filename}): {e}")
        return []


def _save_xlsx_rows(filename, rows):
    """Scrive i dati del DataTable nel file Files/{filename} preservando i nomi colonna."""
    try:
        try:
            existing = pd.read_excel(_xlsx_path(filename))
            cols = existing.columns.tolist()
        except Exception:
            cols = ['Ticker', 'Descrizione', 'Valuta']
        c0 = cols[0] if cols else 'Ticker'
        c1 = cols[1] if len(cols) > 1 else 'Descrizione'
        c2 = cols[2] if len(cols) > 2 else 'Valuta'
        df = pd.DataFrame({
            c0: [r.get('ticker', '') for r in rows],
            c1: [r.get('descrizione', '') for r in rows],
            c2: [r.get('valuta', 'EUR') for r in rows],
        })
        target = _FILES_DIR / filename
        df.to_excel(str(target), index=False)
        return True
    except Exception as e:
        print(f"⚠ _save_xlsx_rows({filename}): {e}")
        return False


CLIENT_SESSION_STORES = [
    "weights-store-P1",
    "weights-store-P2",
    "weights-store-P3",
    "global-assets-selected",
    "stock-data",
    "original-prices-data",
    "asset-checklist",
    "ticker-map-store",
    "insufficient-data-store",
]


def _read_index():
    if not _INDEX_FILE.exists():
        return []
    try:
        return json.loads(_INDEX_FILE.read_text(encoding='utf-8'))
    except Exception:
        return []

def _write_index(records):
    _INDEX_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')

def list_sessions():
    records = _read_index()
    return sorted(records, key=lambda r: r.get('updated_at', ''), reverse=True)

def save_session(name, description, store_data):
    sid  = str(uuid.uuid4())[:8]
    now  = datetime.now().isoformat(timespec='seconds')
    data = json.dumps(store_data, ensure_ascii=False)
    size_kb = round(len(data.encode()) / 1024, 1)
    (SESSIONS_DIR / f'{sid}.json').write_text(data, encoding='utf-8')
    rec = {'id': sid, 'name': name or sid, 'description': description,
           'size_kb': size_kb, 'created_at': now, 'updated_at': now}
    records = _read_index()
    records.append(rec)
    _write_index(records)
    return rec

def load_session(session_id):
    f = SESSIONS_DIR / f'{session_id}.json'
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text(encoding='utf-8'))
    except Exception:
        return {}

def delete_session(session_id):
    f = SESSIONS_DIR / f'{session_id}.json'
    if f.exists():
        f.unlink()
    records = [r for r in _read_index() if r['id'] != session_id]
    _write_index(records)


def _format_ts(iso_str):
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime('%d/%m/%Y %H:%M')
    except Exception:
        return iso_str[:16]


def _build_session_row(record):
    sid  = record['id']
    name = record.get('name', sid[:8])
    desc = record.get('description', '')
    ts   = _format_ts(record.get('updated_at', record.get('created_at', '')))
    size = record.get('size_kb', '?')
    btn_s = {'border': 'none', 'border-radius': '3px', 'cursor': 'pointer',
             'font-size': '10px', 'padding': '3px 8px', 'font-weight': 'bold'}
    return html.Div([
        html.Div([
            html.Span(name, style={'font-weight': 'bold', 'font-size': '11px',
                                   'color': '#1a3a5c', 'margin-right': '8px'}),
            html.Span(f'({size} KB)', style={'font-size': '9px', 'color': '#999'}),
            html.Br(),
            html.Span(desc[:60] + ('…' if len(desc) > 60 else ''),
                      style={'font-size': '10px', 'color': '#555'}),
            html.Br(),
            html.Span(f'🕐 {ts}', style={'font-size': '9px', 'color': '#888'}),
        ], style={'flex': '1', 'min-width': '0'}),
        html.Div([
            html.Button('📂 Carica',
                        id={'type': 'session-load-btn',   'index': sid},
                        n_clicks=0,
                        style={**btn_s, 'background-color': '#1a3a5c',
                               'color': 'white', 'margin-right': '4px'}),
            html.Button('🗑 Elimina',
                        id={'type': 'session-delete-btn', 'index': sid},
                        n_clicks=0,
                        style={**btn_s, 'background-color': '#c0392b', 'color': 'white'}),
        ], style={'display': 'flex', 'align-items': 'center',
                  'flex-shrink': '0', 'margin-left': '10px'}),
    ], style={'display': 'flex', 'align-items': 'center', 'padding': '6px 8px',
              'border-bottom': '1px solid #eee', 'background': 'white',
              'border-radius': '3px', 'margin-bottom': '3px'})


def get_session_panel_layout():
    btn_base = {'border': 'none', 'border-radius': '4px', 'cursor': 'pointer',
                'font-size': '11px', 'padding': '4px 10px', 'font-weight': 'bold'}
    return html.Div([
        html.Div([
            html.Button('💾 Sessioni', id='session-toggle-btn', n_clicks=0,
                        style={**btn_base, 'background-color': '#1a3a5c',
                               'color': 'white', 'margin-left': '12px',
                               'padding': '6px 14px', 'font-size': '12px'}),
            html.Button('🔄 Default', id='reset-default-btn', n_clicks=0,
                        title='Ricarica asset dai file di default',
                        style={**btn_base, 'background-color': '#5a3a1a',
                               'color': 'white', 'padding': '6px 12px', 'font-size': '12px'}),
        ], style={'display': 'inline-flex', 'align-items': 'center', 'gap': '4px'}),
        html.Div(id='session-panel', style={'display': 'none'}, children=[
            html.Div([
                # Colonna sinistra: salva
                html.Div([
                    html.B('💾 Salva sessione corrente',
                           style={'font-size': '12px', 'color': '#1a3a5c',
                                  'display': 'block', 'margin-bottom': '8px'}),
                    dcc.Input(id='session-name-input', type='text',
                              placeholder='Nome sessione…', debounce=False,
                              style={'width': '100%', 'margin-bottom': '6px',
                                     'padding': '5px 8px', 'border': '1px solid #aaa',
                                     'border-radius': '4px', 'font-size': '11px'}),
                    dcc.Textarea(id='session-desc-input',
                                 placeholder='Note / descrizione (opzionale)…', rows=2,
                                 style={'width': '100%', 'margin-bottom': '6px',
                                        'padding': '5px 8px', 'border': '1px solid #aaa',
                                        'border-radius': '4px', 'font-size': '11px',
                                        'resize': 'none'}),
                    html.Button('💾 Salva', id='session-save-btn', n_clicks=0,
                                style={**btn_base, 'background-color': '#1b7a34',
                                       'color': 'white', 'width': '100%'}),
                    html.Div(id='session-save-status',
                             style={'font-size': '10px', 'margin-top': '5px',
                                    'color': '#555', 'min-height': '16px'}),
                ], style={'width': '30%', 'padding-right': '20px',
                          'border-right': '1px solid #ddd'}),
                # Colonna destra: elenco
                html.Div([
                    html.Div([
                        html.B('📂 Sessioni salvate',
                               style={'font-size': '12px', 'color': '#1a3a5c'}),
                        html.Button('🔄', id='session-refresh-btn', n_clicks=0,
                                    title='Aggiorna elenco',
                                    style={**btn_base, 'background-color': '#e8e8e8',
                                           'color': '#333', 'margin-left': '8px',
                                           'padding': '3px 8px'}),
                    ], style={'display': 'flex', 'align-items': 'center',
                              'margin-bottom': '8px'}),
                    html.Div(id='session-list-container',
                             style={'max-height': '240px', 'overflow-y': 'auto'}),
                    dcc.Store(id='session-load-trigger',   data=None),
                    dcc.Store(id='session-delete-trigger', data=None),
                    dcc.Store(id='session-selected-id',    data=None),
                ], style={'flex': '1', 'padding-left': '20px'}),
            ], style={'display': 'flex'}),
        ]),
    ], style={'display': 'inline-block'})


# ─────────────────────────────────────────────────────────────────────────────
# File panel — selettore default + file personali + salva con nome
# ─────────────────────────────────────────────────────────────────────────────
def get_file_panel_layout():
    _bb = {'border': 'none', 'border-radius': '4px', 'cursor': 'pointer',
           'font-size': '11px', 'padding': '4px 10px', 'font-weight': 'bold'}
    # Solo da PC: sul cellulare resta il selettore del file (nb-nascondi-cell).
    return html.Div(className='nb-nascondi-cell', children=[
        html.Button('📁 File', id='file-panel-btn', n_clicks=0,
                    style={**_PF_BTN_PRINCIPALE, 'margin-right': '4px'}),
        html.Div(id='file-panel', style={'display': 'none'}, children=[
            html.Div([
                # ── Colonna sinistra: Salva (i default sono nel selettore esterno) ──
                html.Div([
                    html.B('💾 Salva sessione come…',
                           style={'font-size': '11px', 'color': '#1a3a5c',
                                  'display': 'block', 'margin-bottom': '8px'}),
                    dcc.Input(id='fp-save-name', type='text',
                              placeholder='Es. Mario_Cliente_ABC…',
                              style={'width': '100%', 'padding': '5px 8px',
                                     'border': '1px solid #aaa', 'border-radius': '4px',
                                     'font-size': '11px', 'margin-bottom': '6px'}),
                    html.Button('💾 Salva', id='fp-save-btn', n_clicks=0,
                                style={**_bb, 'background': '#1b7a34',
                                       'color': 'white', 'width': '100%'}),
                    html.Div(id='fp-save-status',
                             style={'font-size': '10px', 'margin-top': '5px',
                                    'color': '#555', 'min-height': '16px'}),
                ], style={'width': '220px', 'padding-right': '20px',
                          'border-right': '1px solid #ddd'}),
                # ── Colonna destra: file personali ────────────────────────
                html.Div([
                    html.Div([
                        html.B('📁 I miei file',
                               style={'font-size': '11px', 'color': '#1a3a5c'}),
                        html.Button('🔄', id='fp-refresh-btn', n_clicks=0,
                                    style={**_bb, 'background': '#e8e8e8',
                                           'color': '#333', 'margin-left': '8px',
                                           'padding': '3px 8px'}),
                    ], style={'display': 'flex', 'align-items': 'center',
                              'margin-bottom': '8px'}),
                    html.Div(id='fp-file-list',
                             style={'max-height': '280px', 'overflow-y': 'auto'}),
                ], style={'flex': '1', 'padding-left': '20px'}),
            ], style={'display': 'flex'}),
            # Footer: pulsante Chiudi in basso a destra
            html.Div([
                html.Button('Chiudi', id='fp-close-btn', n_clicks=0,
                            style={**_bb, 'background-color': '#5a1a6a', 'color': 'white',
                                   'padding': '7px 20px'}),
            ], style={'display': 'flex', 'justify-content': 'flex-end', 'margin-top': '14px',
                      'border-top': '1px solid #eee', 'padding-top': '10px'}),
        ]),
    ], style={'display': 'inline-block', 'position': 'relative'})


# ─────────────────────────────────────────────────────────────────────────────
# Date range bar
# ─────────────────────────────────────────────────────────────────────────────
def get_date_range_bar(suffix):
    _today         = pd.Timestamp.today().normalize()
    _ten_years_ago = (_today - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    _today_str     = _today.strftime('%Y-%m-%d')
    if suffix == 'tab1':
        # Si parte già dalla Finestra Temporale condivisa (sync_date_range la
        # restringe poi ai dati): un calendario ricreato non torna a 10 anni fa.
        _f = dc.leggi_finestra()
        if _f:
            _ten_years_ago = _f[0]
            _today_str = _today_str if _f[1] == 'ultimo' else _f[1]
    # Sul cellulare è una sezione espandibile (chiusa all'apertura). Nome, etichette
    # «Da»/«A» sopra le date e calendario sono gli stessi della «Finestra Temporale»
    # di Frontiera (23/11/2026): se cambi qui, cambia anche lì.
    _riga = {'display': 'flex', 'align-items': 'center', 'gap': '4px'}
    # Etichetta piccola sopra la data, come in Frontiera, su computer e cellulare.
    _campo = {'display': 'flex', 'flex-direction': 'column', 'gap': '2px'}
    _etic = {'font-size': '11px', 'color': '#6b7a99', 'font-weight': '600', 'white-space': 'nowrap'}
    return html.Div(className='nb-piena', children=[
        html.Div(className='nb-espandi nb-a-capo pf-sez', children=[
            html.Div(className='nb-espandi-btn', children=[
                html.Span('📅 ', className='nb-nascondi-cell'), 'Finestra Temporale',
                html.I(className='fa-solid fa-chevron-down nb-espandi-ico'),
            ], style={'font-size': '11px', 'font-weight': 'bold',
                      'color': '#1a3a5c', 'white-space': 'nowrap',
                      'margin-right': '10px', 'padding-bottom': '8px'}),
            html.Div(className='nb-espandi-corpo pf-date', style={**_riga, 'gap': '10px'}, children=[
                html.Div([
                    html.Div('Da', className='nb-etic-data', style=_etic),
                    dcc.DatePickerSingle(id=f'dr-start-{suffix}', display_format='DD/MM/YYYY',
                                         first_day_of_week=1, date=_ten_years_ago,
                                         clearable=False),
                ], style=_campo),
                html.Div([
                    html.Div('A', className='nb-etic-data', style=_etic),
                    dcc.DatePickerSingle(id=f'dr-end-{suffix}', display_format='DD/MM/YYYY',
                                         first_day_of_week=1, date=_today_str,
                                         clearable=False),
                ], style=_campo),
                # Il periodo effettivo dei dati: solo sul computer. In Analisi
                # Portafoglio (tab1) sta nel menu «Descrizione dati tabella».
                *([] if suffix == 'tab1' else [html.Div(id=f'dr-label-{suffix}', className='nb-nascondi-cell',
                         style={'font-size': '10px', 'color': '#888', 'white-space': 'nowrap',
                                'align-self': 'flex-end', 'padding-bottom': '8px',
                                'margin-left': '10px', 'min-width': '200px'})]),
            ]),
        ], style={'display': 'flex', 'align-items': 'flex-end', 'padding': '4px 0',
                  'gap': '4px'}),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Layout Tab — Matrice di Correlazione (portata da ir_fe_14.py, adattata)
# ─────────────────────────────────────────────────────────────────────────────
def get_correlation_matrix_tab(options_tickers=None):
    """Matrice di correlazione (rendimenti settimanali) + correlazione rolling.

    Come Style Analysis (23/11/2026, richiesta dell'utente): riga «Aggiorna» + ⚙ con
    tutte le descrizioni, poi le schede Finestra Temporale (condivisa con Analisi,
    Frontiera e Style Analysis), Parametri (giorni e benchmark predefinito del file),
    Asset da confrontare (MT/ML), Tabella delle Correlazioni, Correlazioni Rolling.
    Si calcola solo con «Aggiorna».
    """
    campo = lambda etic, comp: html.Div([html.Div(etic, style=_SA_ETIC), comp], style=_SA_CAMPO)
    _btn_tutti = {'font-size': '11px', 'padding': '0 4px', 'border': '1px solid #ccc',
                  'borderRadius': '3px', 'cursor': 'pointer', 'lineHeight': '15px'}
    _col = {'width': '40px', 'display': 'flex', 'flexDirection': 'column',
            'alignItems': 'center', 'gap': '2px'}
    tempo = html.Div(className='sa-date', style={'display': 'flex', 'gap': '10px', 'flex-wrap': 'wrap'},
                     children=[
        campo('Da', dcc.DatePickerSingle(id='dr-start-corr', display_format='DD/MM/YYYY',
                                         first_day_of_week=1, clearable=False)),
        campo('A', dcc.DatePickerSingle(id='dr-end-corr', display_format='DD/MM/YYYY',
                                        first_day_of_week=1, clearable=False)),
    ])
    parametri = html.Div(style={'display': 'flex', 'gap': '14px', 'flex-wrap': 'wrap',
                                'align-items': 'flex-end'}, children=[
        campo('Giorni per la correlazione',
              dcc.Input(id='correlation-window-input', type='number', value=252, min=10,
                        debounce=True, placeholder='Giorni',
                        style={'width': '90px', 'height': '30px', 'font-size': '13px'})),
        campo('Benchmark', dcc.Dropdown(id='benchmark-selector-corr', options=[], value=None,
                                        placeholder='Seleziona benchmark…', clearable=False,
                                        style={'width': '260px', 'font-size': '12px'})),
    ])
    asset = html.Div(style={'max-width': '560px'}, children=[
        html.Div([
            html.Div('Asset', style={'flex': '1', 'font-size': '11px', 'font-weight': '700',
                                     'color': '#1a3a5c'}),
            html.Div([html.Div('MT', title='Matrice di correlazione',
                               style={'font-size': '11px', 'font-weight': '700', 'color': '#1a3a5c'}),
                      html.Button('☑', id='corr-mt-all', n_clicks=0,
                                  title='Seleziona/deseleziona tutti — Matrice',
                                  style={**_btn_tutti, 'background': '#eef4ff'})], style=_col),
            html.Div([html.Div('ML', title='Matrice rolling (contro il benchmark)',
                               style={'font-size': '11px', 'font-weight': '700', 'color': '#e6550d'}),
                      html.Button('☑', id='corr-ml-all', n_clicks=0,
                                  title='Seleziona/deseleziona tutti — Rolling',
                                  style={**_btn_tutti, 'background': '#fff3e8'})], style=_col),
        ], style={'display': 'flex', 'align-items': 'flex-end', 'gap': '4px',
                  'padding': '0 2px 6px 2px', 'borderBottom': '1px solid #e0e0e0'}),
        html.Div(id='corr-asset-grid', style={'max-height': '420px', 'overflow-y': 'auto'}, children=[
            html.Div('(carica i dati per popolare)',
                     style={'font-size': '10px', 'color': '#aaa', 'font-style': 'italic',
                            'text-align': 'center', 'padding': '10px 4px'})]),
    ])
    _leg = lambda t, bg, col: html.Span(t, style={'background': bg, 'color': col, 'padding': '2px 6px',
                                                   'margin': '2px 4px 2px 0', 'border-radius': '3px',
                                                   'font-size': '11px', 'display': 'inline-block'})
    _tit = lambda t: html.Div(t, style={'font-size': '12px', 'font-weight': '700', 'color': '#1a3a5c',
                                        'margin': '8px 0 2px 0'})
    _txt = {'font-size': '12px', 'color': '#5a6b85', 'white-space': 'normal'}
    # Le descrizioni stanno tutte nel menu ⚙ (richiesta dell'utente): sotto i titoli
    # delle schede restano solo i grafici. Sul cellulare lo apre il ⚙ della riga in alto.
    riepilogo = html.Div(className='pf-strumenti-menu',
                         style={'padding': '10px 12px', 'gap': '0', 'min-width': '300px',
                                'max-width': '420px'}, children=[
        html.Div('Descrizione dati correlazioni', style={'font-size': '12px', 'font-weight': '700',
                                                         'color': '#1a3a5c'}),
        _tit('Asset'),
        html.Div(id='corr-filter-info', style=_txt, children='Premi «Aggiorna».'),
        html.Div('MT = tabella delle correlazioni · ML = correlazioni rolling contro il benchmark',
                 style=_txt),
        _tit('Tabella delle Correlazioni'),
        html.Div(id='date-values-correlation', style=_txt),
        html.Div('Rendimenti settimanali. Colori:', style=_txt),
        html.Div([_leg('Verde ≥ 0,70', '#2ca02c', 'white'),
                  _leg('Bianco fra −0,50 e 0,70', '#e0e0e0', 'black'),
                  _leg('Rosso ≤ −0,50', '#d62728', 'white')]),
        _tit('Correlazioni Rolling'),
        html.Div(id='corr-roll-info', style=_txt),
        _tit('Finestra Temporale'),
        html.Div('Condivisa con Analisi Portafoglio, Frontiera e Style Analysis.', style=_txt),
    ])
    comandi = html.Div(className='nb-nascondi-cell',
                       style={'display': 'flex', 'align-items': 'center', 'gap': '6px',
                              'margin': '0 0 10px 0'}, children=[
        html.Button('Aggiorna', id='corr-aggiorna-btn', n_clicks=0, style=_SA_BTN),
        html.Details(className='pf-strumenti pf-info corr-info', children=[
            html.Summary(html.I(className='fa-solid fa-gear'), title='Descrizione dati',
                         style={**_SA_BTN, 'padding': '6px 9px'}),
            riepilogo,
        ]),
    ])
    _vuoto = _corr_vuoto('Premi «Aggiorna»')
    matrice = dcc.Loading(id='loading-correlation', type='circle', children=[
        dcc.Graph(id='correlation-heatmap', className='sa-grafico', responsive=True, figure=_vuoto,
                  style={'--sa-h': '420px', '--sa-hc': '360px'},
                  config={'displaylogo': False})])
    rolling = dcc.Loading(id='loading-rolling-corr', type='circle', children=[
        dcc.Graph(id='rolling-corr-chart', className='sa-grafico', responsive=True, figure=_vuoto,
                  style={'--sa-h': '420px', '--sa-hc': '360px'},
                  config={'displaylogo': False})])
    return html.Div(className='corr-pagina', style={'padding': '8px 12px 0 12px'}, children=[
        comandi,
        _sa_sez('Finestra Temporale', tempo, aperta=False),
        _sa_sez('Parametri', parametri, aperta=False),
        _sa_sez('Asset da confrontare', asset),
        _sa_sez('Tabella delle Correlazioni', matrice),
        _sa_sez('Correlazioni Rolling', rolling),
    ])


def _corr_vuoto(msg):
    f = go.Figure().add_annotation(text=msg, xref='paper', yref='paper', x=0.5, y=0.5,
                                   showarrow=False, font=dict(size=14, color='#888'))
    f.update_layout(paper_bgcolor='white', plot_bgcolor='white',
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    margin=dict(l=20, r=20, t=20, b=20))
    return f


# ─────────────────────────────────────────────────────────────────────────────
# Layout Tab — Analisi Rolling (portata da IR_FE_14.py tab-8, adattata)
# ─────────────────────────────────────────────────────────────────────────────
# Dal 23/11/2026 gli asset si scelgono fra quelli del file caricato (benchmark +
# fino a quattro confronti; prima erano ticker Yahoo scritti a mano, e le funzioni
# _roll_scarica / valute restano ma non si usano). La finestra non e' una sola in
# giorni ma una o piu' spunte in ANNI (1/2/3/5/10 + una libera).
_ROLL_ANNI    = [1, 2, 3, 5, 10]
_ROLL_GG_ANNO = 252            # giorni di borsa in un anno
_ROLL_H_RIGA  = 300            # px per finestra nei due grafici affiancati
_ROLL_COLORI  = ['#1a3a5c', '#e6194b', '#2ca02c', '#ff7f0e', '#9467bd']   # BM, A1…A4

# Valute che si possono indicare a mano per ogni asset. Il confronto rolling ha
# senso solo fra serie nella stessa moneta, quindi tutto viene riportato in euro
# come nel resto del sito: Yahoo quota il cambio come EUR<valuta>=X e per passare
# a euro si DIVIDE il prezzo per quel cambio.
_ROLL_VALUTE = ['EUR', 'USD', 'GBP', 'GBp', 'CHF', 'JPY', 'CAD', 'AUD', 'NZD',
                'SEK', 'NOK', 'DKK', 'PLN', 'CZK', 'HUF', 'HKD', 'SGD', 'CNY',
                'KRW', 'INR', 'BRL', 'MXN', 'ZAR', 'TRY', 'ILS']

# Piazze che quotano in centesimi (penny, agorot, cent, cent di dollaro): la
# tabella sta in data_core, condivisa con i download del Portafoglio.
_ROLL_CENTESIMI = dc.CENTESIMI


def _roll_opzioni_valuta():
    """Tendina valute: 'Auto' lascia decidere a Yahoo."""
    etichette = {'GBp': 'GBp (penny)'}
    return ([{'label': 'Auto', 'value': ''}]
            + [{'label': etichette.get(v, v), 'value': v} for v in _ROLL_VALUTE])


def _roll_casella(id_, etichetta, segnaposto, larghezza='140px'):
    """Ticker + valuta di quotazione.

    La valuta serve perche' i prezzi vanno riportati in euro prima di confrontarli:
    'Auto' la chiede a Yahoo, ma Yahoo a volte non risponde o la sbaglia, e in quel
    caso l'asset resterebbe nella sua moneta senza che si veda. Indicandola a mano
    la conversione e' certa.
    """
    return html.Div([
        html.Label(etichetta, style={'font-size': '11px', 'color': '#1a3a5c',
                                     'font-weight': 'bold', 'margin-bottom': '2px'}),
        html.Div([
            dcc.Input(id=id_, type='text', value='', debounce=True,
                      placeholder=segnaposto,
                      style={'width': larghezza, 'font-size': '12px', 'padding': '5px 8px',
                             'border': '1px solid #ccc', 'borderRadius': '4px'}),
            dcc.Dropdown(id=id_ + '-valuta', options=_roll_opzioni_valuta(),
                         value='', clearable=False, searchable=False,
                         style={'width': '92px', 'fontSize': '11px'}, optionHeight=26),
        ], style={'display': 'flex', 'align-items': 'center', 'gap': '4px'}),
    ], style={'display': 'flex', 'flexDirection': 'column',
              'margin-right': '12px', 'margin-bottom': '6px'})


def _roll_vuoto(testo, colore='#888'):
    fig = go.Figure()
    fig.add_annotation(text=testo, xref='paper', yref='paper', x=0.5, y=0.5,
                       showarrow=False, font=dict(size=13, color=colore))
    fig.update_layout(height=260, paper_bgcolor='white', plot_bgcolor='white',
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(t=20, b=20, l=20, r=20))
    return fig


def get_rolling_analysis_tab():
    """Confronto rolling fra un benchmark e fino a quattro asset del file caricato.

    Schede come Style Analysis e Correlazioni (23/11/2026, richiesta dell'utente):
    Finestra Temporale (condivisa), Asset da confrontare (benchmark + fino a 4, scelti
    fra gli asset del file), Finestre rolling, Rendimenti Rolling a confronto, Riepilogo
    sovraperformance, Statistiche. «▶ Calcola Rolling» e il ⚙ con le informazioni stanno
    nella riga in alto accanto al file (`roll_comandi_top`).
    """
    campo = lambda etic, comp: html.Div([html.Div(etic, style=_SA_ETIC), comp], style=_SA_CAMPO)
    tempo = html.Div(className='sa-date', style={'display': 'flex', 'gap': '10px', 'flex-wrap': 'wrap'},
                     children=[
        campo('Da', dcc.DatePickerSingle(id='dr-start-roll', display_format='DD/MM/YYYY',
                                         first_day_of_week=1, clearable=False)),
        campo('A', dcc.DatePickerSingle(id='dr-end-roll', display_format='DD/MM/YYYY',
                                        first_day_of_week=1, clearable=False)),
    ])
    # Si sceglie un asset del file oppure si scrive un ticker Yahoo (compare la voce
    # «🔎 TICKER — da Yahoo», valore 'yf:TICKER'): `_roll_opzioni_ricerca`.
    _tendina = lambda id_, ph: dcc.Dropdown(id=id_, options=[], value=None, placeholder=ph,
                                            clearable=True, searchable=True, optionHeight=28,
                                            style={'width': '240px', 'font-size': '12px'})
    asset = html.Div(style={'display': 'flex', 'gap': '10px 16px', 'flex-wrap': 'wrap',
                            'align-items': 'flex-end'}, children=[
        campo('Benchmark', dcc.Dropdown(id='roll-bm-scelta', options=[], value=None,
                                        clearable=False, searchable=True,
                                        placeholder='Asset o ticker Yahoo…', optionHeight=28,
                                        style={'width': '240px', 'font-size': '12px'})),
        *[campo(f'Asset {i}', _tendina(f'roll-asset-{i}', 'Asset o ticker Yahoo…'))
          for i in range(1, 5)],
    ])
    asset = html.Div([
        asset,
        html.Div('Scegli fra gli asset del file o scrivi un ticker Yahoo (es. AAPL, CSSPX.MI) '
                 'e seleziona «🔎 … da Yahoo». Il confronto usa solo il periodo in cui ci sono '
                 'tutte le serie.', style={'font-size': '11px', 'color': '#6b7a99', 'margin-top': '6px'}),
        html.Div(id='roll-avviso', style={'font-size': '11px', 'color': '#8a5a00', 'margin-top': '4px'}),
    ])
    finestre = html.Div(style={'display': 'flex', 'align-items': 'center', 'flex-wrap': 'wrap',
                               'gap': '6px 14px'}, children=[
        dcc.Checklist(id='roll-windows-check',
                      options=[{'label': f' {a} anno' if a == 1 else f' {a} anni', 'value': a}
                               for a in _ROLL_ANNI],
                      value=[1, 3, 5], inline=True,
                      labelStyle={'margin-right': '14px', 'font-size': '12px', 'color': '#1a3a5c'}),
        html.Div([html.Span('a piacere', style={**_SA_ETIC, 'margin-right': '6px'}),
                  dcc.Input(id='roll-custom-anni', type='number', min=0.1, max=30, step=0.5,
                            placeholder='anni',
                            style={'width': '75px', 'font-size': '12px', 'padding': '4px 6px',
                                   'border': '1px solid #ccc', 'borderRadius': '4px'})],
                 style={'display': 'flex', 'align-items': 'center'}),
    ])
    _vuoto = _roll_vuoto('Premi «▶ Calcola Rolling»')
    _graf = lambda id_: dcc.Graph(id=id_, className='roll-grafico', figure=_vuoto,
                                  responsive=True, style={'width': '100%', 'height': '260px'},
                                  config={'displaylogo': False})
    _sotto = {'font-size': '11px', 'color': '#6b7a99', 'margin': '2px 0 0 4px'}
    confronto = html.Div(style={'display': 'flex', 'flex-wrap': 'wrap', 'gap': '16px',
                                'align-items': 'flex-start'}, children=[
        html.Div([dcc.Loading(id='loading-roll-ret', type='circle',
                              children=[_graf('roll-chart-returns')]),
                  html.Div('Rendimento rolling di ogni asset', style=_sotto)],
                 style={'flex': '1 1 460px', 'min-width': '0'}),
        html.Div([dcc.Loading(id='loading-roll-diff', type='circle',
                              children=[_graf('roll-chart-diff')]),
                  html.Div('Asset − benchmark: sopra lo zero l\'asset ha fatto meglio', style=_sotto)],
                 style={'flex': '1 1 460px', 'min-width': '0'}),
    ])
    riepilogo = html.Div([
        dcc.Loading(id='loading-roll-sum', type='circle', children=[_graf('roll-chart-summary')]),
        # Il titolo sta sotto: sopra si sovrapponeva al menu di Plotly.
        html.Div('Riga 1 = quanto spesso · Riga 2 = di quanto', style=_sotto),
    ])
    return html.Div(className='roll-pagina', style={'padding': '8px 12px 20px 12px'}, children=[
        _sa_sez('Finestra Temporale', tempo, aperta=False),
        _sa_sez('Asset da confrontare', asset),
        _sa_sez('Finestre rolling', finestre, aperta=False),
        _sa_sez('Rendimenti Rolling a confronto', confronto),
        _sa_sez('Riepilogo sovraperformance', riepilogo),
        _sa_sez('Statistiche', html.Div(id='roll-stats-table', className='sa-scorri')),
    ])


def roll_comandi_top():
    """«▶ Calcola Rolling» + ⚙ nella riga in alto, accanto al file (solo sul tab Rolling)."""
    _txt = {'font-size': '12px', 'color': '#5a6b85', 'white-space': 'normal'}
    _tit = lambda t: html.Div(t, style={'font-size': '12px', 'font-weight': '700', 'color': '#1a3a5c',
                                        'margin': '8px 0 2px 0'})
    bottone = {**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
               'white-space': 'nowrap', 'padding': '7px 12px'}
    return html.Div(id='pf-roll-cmd', className='pf-via',
                    style={'display': 'flex', 'align-items': 'center', 'gap': '6px',
                           'margin-left': '8px'}, children=[
        html.Button('▶ Calcola Rolling', id='roll-calc-button', n_clicks=0, style=bottone),
        html.Details(className='pf-strumenti pf-info roll-info', children=[
            html.Summary(html.I(className='fa-solid fa-gear'), title='Informazioni Analisi Rolling',
                         style={**bottone, 'background-color': '#0066cc', 'padding': '7px 10px'}),
            html.Div(className='pf-strumenti-menu',
                     style={'padding': '10px 12px', 'gap': '0', 'min-width': '300px',
                            'max-width': '440px'}, children=[
                html.Div('Analisi Rolling', style={'font-size': '12px', 'font-weight': '700',
                                                   'color': '#1a3a5c'}),
                _tit('Ultimo calcolo'),
                html.Div(id='roll-status', style=_txt, children='Premi «▶ Calcola Rolling».'),
                _tit('Come funziona'),
                html.Div('Per ogni finestra (1, 3, 5 anni…) si confronta il rendimento di ogni '
                         'asset con quello del benchmark sullo stesso periodo di calendario.',
                         style=_txt),
                html.Div('Gli asset sono quelli del file caricato, già in euro. Si usa anche lo '
                         'storico prima della data iniziale, quanto serve alla finestra più lunga: '
                         'altrimenti il primo tratto del grafico resterebbe vuoto.', style=_txt),
                html.Div('Riepilogo: in alto quanto spesso l\'asset batte il benchmark (linea '
                         'arancione = 50%), in basso di quanto in media quando vince o perde.',
                         style=_txt),
                _tit('Finestra Temporale'),
                html.Div('Condivisa con Analisi Portafoglio, Frontiera, Style Analysis e '
                         'Correlazioni.', style=_txt),
            ]),
        ]),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Layout Tab 1
# ─────────────────────────────────────────────────────────────────────────────
# Gli indicatori (AKRatio, Sharpe, TEV, DrawDown, Volatilità, CVaR) non hanno più una
# colonna di spunte: update_graph li disegna tutti per ogni titolo spuntato in CH.
_LARG_NOME, _LARG_CH, _LARG_PESO = '34%', '6%', '17%'
_COLONNE_ASSET = [   # larghezza, etichetta, colore, tooltip, id del pulsante ☑
    (_LARG_CH,   'CH', '#1a3a5c', 'Deseleziona tutti (o seleziona tutti se nessuno è spuntato)', 'deselect-all-tickers'),
    (_LARG_PESO, 'P1', '#e6194b', 'Azzera pesi P1 (se già a zero: pesi uguali sugli asset spuntati in CH)', 'reset-p1-tab1'),
    (_LARG_PESO, 'P2', '#3cb44b', 'Azzera pesi P2 (se già a zero: pesi uguali sugli asset spuntati in CH)', 'reset-p2-tab1'),
    (_LARG_PESO, 'P3', '#4363d8', 'Azzera pesi P3 (se già a zero: pesi uguali sugli asset spuntati in CH)', 'reset-p3-tab1'),
]


def _etichette_colonne():
    """Riga delle etichette (Asset, CH, P1, P2, P3) direttamente sopra la griglia
    asset, con le stesse larghezze delle righe; i ☑ azzerano la colonna. Sta dentro
    la sezione «Asset», quindi vale per computer e cellulare (prima stava nella fascia
    blu del range date e il cellulare ne aveva una copia)."""
    return html.Div([
        html.Div('Asset', **{'data-tooltip': 'Nome dell\'asset'}, style={
            'width': _LARG_NOME, 'fontWeight': '700', 'fontSize': '11px',
            'paddingLeft': '4px', 'color': '#1a3a5c',
            'display': 'flex', 'alignItems': 'center', 'overflow': 'hidden',
        }),
        *[html.Div([
            html.Span(lbl, style={'fontWeight': '700', 'fontSize': '11px', 'color': col,
                                  'lineHeight': '1', 'whiteSpace': 'nowrap'}),
            html.Button('☑', id=btn_id, n_clicks=0, title=tip, style={
                'fontSize': '10px', 'border': 'none', 'background': 'none',
                'cursor': 'pointer', 'color': col,
                'padding': '0', 'margin': '0', 'lineHeight': '1'}),
        ], className='col-header-cell', style={
            'width': w, 'display': 'flex', 'flexDirection': 'column',
            'alignItems': 'center', 'justifyContent': 'center', 'gap': '1px',
            'overflow': 'hidden',
        }) for w, lbl, col, tip, btn_id in _COLONNE_ASSET],
    ], style={
        'display': 'flex', 'alignItems': 'center', 'minHeight': '30px',
        'background': '#eaf4fb', 'borderBottom': '1px solid #aed6f1',
        'position': 'sticky', 'top': '0', 'zIndex': '2',
    })


def _testa_cell(titolo):
    """Intestazione di una sezione che si chiude solo sul cellulare: titolo a
    sinistra, freccia a destra (allineata con quelle di Parametri e Range).
    Sul computer non si vede (nb-testa-cell) e la sezione resta aperta."""
    return html.Div(className='nb-espandi-btn nb-testa-cell', children=[
        titolo,
        html.I(className='fa-solid fa-chevron-down nb-espandi-ico'),
    ], style={'font-size': '12px', 'font-weight': '700', 'color': '#1a3a5c',
              'padding': '6px 0 4px 4px', 'border-bottom': '1px solid #aed6f1'})


def get_portfolio_analysis_tab(options_tickers):
    return html.Div([
        html.Div([
            # ── Riga controlli ────────────────────────────────────────────
            # Sul cellulare è una sezione espandibile, chiusa all'apertura
            # (nb-espandi / nb-espandi-btn / nb-espandi-corpo, CSS e JS in navbar.py).
            html.Div(className='nb-espandi pf-sez', children=[
                html.Span(className='nb-espandi-btn', children=[
                    'Parametri', html.Span(':', className='nb-nascondi-cell'),
                    html.I(className='fa-solid fa-chevron-down nb-espandi-ico'),
                ], style={'margin-right': '10px', 'white-space': 'nowrap',
                          'font-size': '12px', 'font-weight': '700',
                          'color': '#1a3a5c'}),
                html.Div(className='nb-espandi-corpo', children=[
                    html.Div([
                        html.Label('Benchmark:',
                                   style={'margin-right': '4px', 'white-space': 'nowrap',
                                          'font-size': '10px'}),
                        dcc.Dropdown(
                            options=options_tickers or [],
                            value=None,
                            id='benchmark-selector',
                            placeholder='Seleziona…',
                            style={'width': '180px', 'font-size': '10px', 'min-width': '180px'}
                        ),
                    ], style={'margin-right': '10px', 'display': 'flex', 'align-items': 'center'}),
                    html.Div([
                        html.Label('AK-SH-TV W:',
                                   style={'margin-right': '4px', 'white-space': 'nowrap',
                                          'font-size': '10px'}),
                        dcc.Input(id='ir-window-input', type='number', value=100, min=1,
                                  placeholder='100', style={'width': '45px', 'font-size': '10px'}),
                    ], style={'display': 'flex', 'align-items': 'center', 'margin-right': '8px'}),
                    html.Div([
                        html.Label('MA:',
                                   style={'margin-right': '4px', 'white-space': 'nowrap',
                                          'font-size': '10px'}),
                        dcc.Input(id='ak-ma-input', type='number', value=10, min=1,
                                  placeholder='10', style={'width': '40px', 'font-size': '10px'}),
                    ], style={'display': 'flex', 'align-items': 'center', 'margin-right': '8px'}),
                    html.Div([
                        html.Label('VOL-cVAR W:',
                                   style={'margin-right': '4px', 'white-space': 'nowrap',
                                          'font-size': '10px'}),
                        dcc.Input(id='vol-window-input', type='number', value=100, min=1,
                                  placeholder='100', style={'width': '45px', 'font-size': '10px'}),
                    ], style={'display': 'flex', 'align-items': 'center', 'margin-right': '8px'}),
                    html.Button('Update', id='update-portfolio-button', n_clicks=0,
                                className='nb-nascondi-cell',
                                style={**_PF_BTN_PRINCIPALE, 'padding': '4px 14px'}),
                    # Opzioni in un menu come «Strumenti»: le spunte non lo chiudono
                    # (si chiude col clic fuori), così si spuntano più portafogli di fila.
                    html.Details(className='pf-strumenti', style={'margin-left': '8px'}, children=[
                        html.Summary('⚙️ Opzioni ▾', style=_PF_BTN_PRINCIPALE),
                        html.Div(className='pf-strumenti-menu', style={'padding': '10px 12px', 'gap': '10px'},
                                 children=[
                            html.Div([
                                html.Div('Ribilanciamento annuale', style=_PF_OPZ_TITOLO,
                                         title='I portafogli sono Buy & Hold di default; '
                                               'spunta un portafoglio per ribilanciarne i pesi '
                                               'ai target all\'inizio di ogni anno.'),
                                dcc.Checklist(
                                    id='rebal-checkbox',
                                    options=[{'label': ' P1', 'value': 'rb1'},
                                             {'label': ' P2', 'value': 'rb2'},
                                             {'label': ' P3', 'value': 'rb3'}],
                                    value=[], inline=True,
                                    inputStyle={'margin-right': '4px'},
                                    labelStyle={'margin-right': '14px', 'cursor': 'pointer'},
                                    style={'font-size': '12px', 'color': '#1a3a5c',
                                           'white-space': 'nowrap'},
                                ),
                            ]),
                            html.Div([
                                html.Div('Filtro AKR', style=_PF_OPZ_TITOLO),
                                dcc.RadioItems(
                                    id='ir-filter-radio',
                                    options=[
                                        {'label': 'Tutti', 'value': 'all'},
                                        {'label': '>−1',   'value': 'gt_minus1'},
                                        {'label': '>0',    'value': 'gt_0'},
                                    ],
                                    value='all', inline=True,
                                    inputStyle={'margin-right': '4px'},
                                    labelStyle={'margin-right': '14px', 'font-size': '12px',
                                                'color': '#1a3a5c', 'cursor': 'pointer'},
                                ),
                            ]),
                        ]),
                    ]),
                    # Descrizione dati tabella: numero asset e periodo, tolti dallo schermo.
                    # Sul cellulare il pulsante è il ⚙ della riga in alto (pf-info-cell).
                    # Gli id asset-count-display e dr-label-tab1 sono gli stessi di prima.
                    html.Details(className='pf-strumenti pf-info nb-nascondi-cell', style={'margin-left': '4px'}, children=[
                        html.Summary(html.I(className='fa-solid fa-gear'),
                                     title='Descrizione dati tabella',
                                     style={**_PF_BTN_PRINCIPALE, 'padding': '6px 9px'}),
                        html.Div(className='pf-strumenti-menu',
                                 style={'padding': '10px 12px', 'gap': '0', 'min-width': '260px'},
                                 children=[
                            html.Div('Descrizione dati tabella', style=_PF_OPZ_TITOLO),
                            html.Div(id='asset-count-display'),
                            html.Div(id='dr-label-tab1'),
                        ]),
                    ]),
                ], style={'display': 'flex', 'align-items': 'center', 'flex-wrap': 'wrap', 'gap': '0px'}),
            ], style={'margin-bottom': '8px', 'display': 'flex', 'align-items': 'center',
                      'flex-wrap': 'wrap', 'padding': '5px 8px',
                      'background': '#f8fafc', 'border': '1px solid #e2e8f0',
                      'border-radius': '6px'}),

            html.Hr(className='pf-hr'),

            # ── Intestazione full-width: etichette colonne (sx) + range date (dx) ──
            html.Div([
                # Range temporale, allineato a destra. Le etichette delle colonne
                # (Asset, CH, P1…P3) stanno sopra la griglia, in _etichette_colonne().
                html.Div(
                    get_date_range_bar('tab1'), className='nb-piena',
                    style={'width': '100%', 'display': 'flex', 'align-items': 'center',
                           'justify-content': 'flex-end'},
                ),
            ], className='nb-impila-inv pf-fascia', style={
                'display': 'flex', 'background': '#eaf4fb',
                'border-top': '2px solid #2e6da4', 'border-bottom': '1px solid #aed6f1',
            }),

            # ── Riga dati: griglia asset (sx 35%) + grafico (dx 65%); impilati sul cellulare ─────
            html.Div([
                # Colonna sinistra: pulsanti Des + righe asset (generati dal callback).
                # Sul cellulare è una sezione «Asset» che si chiude (aperta all'avvio).
                html.Div([
                  _testa_cell('Asset'),
                  html.Div(className='nb-espandi-corpo', children=[
                    html.Div(
                        '▶ Dati caricati — clicca UPDATE per aggiornare i grafici',
                        id='update-hint',
                        style={'display': 'none', 'font-size': '9px', 'color': '#c0392b',
                               'font-weight': '600', 'padding': '2px 5px 4px 5px',
                               'background': '#fdf2f0', 'border-left': '3px solid #c0392b',
                               'margin-bottom': '4px', 'border-radius': '0 4px 4px 0'}
                    ),
                    _etichette_colonne(),
                    html.Div(id='weights-grid-container', style={'display': 'block'}),
                    dcc.Dropdown(id='inline-ticker-input', options=[], searchable=True,
                                 clearable=True, placeholder='🔎 Aggiungi: ' + ricerca_yahoo.SEGNAPOSTO,
                                 className='pf-cerca-yahoo',
                                 style={'fontSize': '11px', 'marginTop': '6px'}),
                    html.Div([
                        dcc.Input(id='inline-desc-input', placeholder='Descrizione',
                                  style={'flex': '1 1 140px', 'minWidth': '0', 'fontSize': '11px',
                                         'padding': '3px 5px', 'border': '1px solid #ccc',
                                         'borderRadius': '3px'}),
                        dcc.Dropdown(id='inline-valuta-dropdown',
                                     options=[{'label': 'EUR', 'value': 'EUR'},
                                              {'label': 'USD', 'value': 'USD'},
                                              {'label': 'GBP', 'value': 'GBP'},
                                              {'label': 'CHF', 'value': 'CHF'}],
                                     value='EUR', clearable=False,
                                     style={'width': '70px', 'fontSize': '11px',
                                            'display': 'inline-block'}),
                        html.Button('➕', id='inline-add-btn', n_clicks=0,
                                    style={'fontSize': '10px', 'padding': '2px 7px',
                                           'background': '#e8f5e9', 'border': '1px solid #a5d6a7',
                                           'color': '#1b5e20', 'borderRadius': '3px',
                                           'cursor': 'pointer'}),
                    ], style={'display': 'flex', 'alignItems': 'center', 'gap': '3px',
                              'padding': '4px 0 0 0'}),
                    html.Span(id='inline-add-status',
                              style={'fontSize': '10px', 'color': '#555', 'display': 'block',
                                     'padding': '2px 2px 4px 2px'}),
                    html.Div([
                        html.Hr(style={'margin': '10px 0'}),
                        html.Div([
                            html.Div('Totale Pesi:',
                                     style={'width': '40%', 'font-weight': 'bold',
                                            'padding-left': '4px', 'font-size': '9px'}),
                            html.Div(id='sum-p1-display', children='0%',
                                     style={'width': _LARG_PESO, 'text-align': 'right',
                                            'padding-right': '5px', 'font-weight': 'bold',
                                            'color': '#d62728', 'font-size': '10px',
                                            'box-sizing': 'border-box'}),
                            html.Div(id='sum-p2-display', children='0%',
                                     style={'width': _LARG_PESO, 'text-align': 'right',
                                            'padding-right': '5px', 'font-weight': 'bold',
                                            'color': '#d62728', 'font-size': '10px',
                                            'box-sizing': 'border-box'}),
                            html.Div(id='sum-p3-display', children='0%',
                                     style={'width': _LARG_PESO, 'text-align': 'right',
                                            'padding-right': '5px', 'font-weight': 'bold',
                                            'color': '#d62728', 'font-size': '10px',
                                            'box-sizing': 'border-box'}),
                            html.Div('', style={'width': '42%'}),
                        ], style={'display': 'flex', 'align-items': 'center'}),
                    ], style={'margin-top': '10px'}),
                  ]),
                ], className='nb-piena nb-espandi nb-aperto pf-sez',
                   style={'width': '35%', 'vertical-align': 'top'}),

                # Colonna destra: grafico (sul cellulare sezione «Grafici», aperta all'avvio)
                html.Div([
                  _testa_cell('Grafici'),
                  html.Div(className='nb-espandi-corpo', children=[
                    # Niente «⤢ Legenda» qui (24/11/2026, scelta dell'utente): basta la legenda del grafico.
                    dcc.Loading(
                        id='graph-loading',
                        target_components={'controls-and-graph': 'figure'},
                        overlay_style={'visibility': 'visible',
                                       'background': 'rgba(248,250,255,0.85)'},
                        custom_spinner=html.Div([
                            html.Div(style={
                                'width': '44px', 'height': '44px',
                                'border': '4px solid #d0ddf0',
                                'borderTop': '4px solid #1a3a6b',
                                'borderRadius': '50%',
                                'animation': 'spin 0.8s linear infinite',
                            }),
                            html.Div('Calcolo in corso…', style={
                                'marginTop': '14px', 'color': '#1a3a6b',
                                'fontWeight': '700', 'fontSize': '13px',
                                'fontFamily': 'Inter, sans-serif',
                                'letterSpacing': '0.02em',
                            }),
                        ], style={'display': 'flex', 'flexDirection': 'column',
                                  'alignItems': 'center', 'padding': '60px'}),
                        children=html.Div(
                            dcc.Graph(id='controls-and-graph',
                                      style={'width': '100%', 'height': '1900px',
                                             'margin': '0', 'padding': '0'},
                                      config={'responsive': True}),
                            style={'overflow-y': 'auto', 'max-height': '82vh',
                                   'width': '100%', 'margin-bottom': '-10px'},
                        ),
                    ),
                    html.Div(id='output', style={'display': 'none'}),
                    html.Div(id='date-values', style={'display': 'none'}),
                    dcc.Textarea(id='selected-column',           value='', style={'display': 'none'}),
                    dcc.Textarea(id='insufficient-data-tickers', value='', style={'display': 'none'}),
                  ]),
                ], className='nb-piena nb-espandi nb-aperto pf-sez',
                   style={'width': '65%', 'vertical-align': 'top'}),
            # Sul cellulare (nb-impila): griglia asset sopra, grafico sotto a tutta larghezza.
            ], className='nb-impila pf-corpo', style={'display': 'flex', 'border-bottom': '2px solid #2e6da4'}),
        ]),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Stili modale progresso
# ─────────────────────────────────────────────────────────────────────────────
_MODAL_HIDDEN = {
    'display': 'none', 'position': 'fixed', 'top': '0', 'left': '0',
    'width': '100%', 'height': '100%', 'background': 'rgba(26,58,92,0.45)',
    'zIndex': '2000', 'justifyContent': 'center', 'alignItems': 'center',
}
_MODAL_SHOWN = {**_MODAL_HIDDEN, 'display': 'flex'}

_EDITOR_HIDDEN = {'display': 'none'}
_EDITOR_SHOWN  = {
    'display': 'flex', 'position': 'fixed', 'top': '0', 'left': '0',
    'width': '100%', 'height': '100%', 'background': 'rgba(0,0,0,0.5)',
    'zIndex': '3000', 'justifyContent': 'center', 'alignItems': 'center',
}

# Voce del menu «Strumenti»: tutte uguali, testo a sinistra, a tutta larghezza.
_PF_VOCE = {'font-size': '12px', 'padding': '7px 12px', 'border-radius': '4px',
            'cursor': 'pointer', 'background': '#ffffff', 'border': '1px solid transparent',
            'color': '#1a3a5c', 'text-align': 'left', 'width': '100%',
            'font-weight': '500', 'display': 'block'}
# Pulsante del Controllo asset (voce del menu): verde se tutto a posto, giallo con
# avvisi, rosso con errori.
_CTRL_BTN = dict(_PF_VOCE)
_CTRL_BTN_OK  = {**_CTRL_BTN, 'background': '#eafaf1', 'border': '1px solid #a5d6a7',
                 'color': '#1b5e20'}
_CTRL_BTN_AVV = {**_CTRL_BTN, 'background': '#fff8e1', 'border': '1px solid #ffd54f',
                 'color': '#8d6e00'}
_CTRL_BTN_ERR = {**_CTRL_BTN, 'background': '#fdecea', 'border': '1px solid #e57373',
                 'color': '#b71c1c', 'font-weight': 'bold'}

_FILL_LOADING = {
    'height': '100%', 'width': '0%',
    'background': 'linear-gradient(90deg,#007755,#00aa77)',
    'borderRadius': '8px', 'transition': 'width 0.5s ease',
}
_STATUS_GREY  = {'fontSize': '0.78rem', 'color': '#6b7a99',
                 'fontFamily': 'Inter, sans-serif', 'textAlign': 'center',
                 'minHeight': '20px', 'marginTop': '6px'}
_STATUS_GREEN = {**_STATUS_GREY, 'color': '#007755', 'fontWeight': '600'}
_STATUS_RED   = {**_STATUS_GREY, 'color': '#c0392b', 'fontWeight': '600'}

# Etichetta gruppo + separatore verticale per la barra comandi
_GRP_LABEL = {'font-size': '9px', 'font-weight': '700', 'color': '#8a96a8',
              'letter-spacing': '0.05em', 'text-transform': 'uppercase',
              'margin': '0 6px 0 2px'}
_GRP_SEP   = {'width': '1px', 'height': '26px', 'background': '#d0d8e4',
              'margin': '0 10px'}


# ─────────────────────────────────────────────────────────────────────────────
# Layout principale
# ─────────────────────────────────────────────────────────────────────────────
# Sotto-tab del Portafoglio: una sola lista per i dcc.Tabs e la tendina del cellulare.
_PF_SOTTOTAB = [
    ('📊 Analisi Portafoglio',   'tab-portfolio'),
    ('📈 Frontiera Efficiente',  'tab-frontiera'),
    ('📅 Rendimenti Storici',    'tab-rendimenti'),
    ('📐 Style Analysis',        'tab-sa'),
    ('🔗 Matrice Correlazioni',  'tab-correlazioni'),
    ('📉 Analisi Rolling',       'tab-rolling'),
]


def _tendina_pf():
    from navbar import tendina_cell
    return tendina_cell('pf-tendina', _PF_SOTTOTAB)


def _navbar():
    from navbar import make_navbar
    # stessi margini del contenuto ('padding': '0 1%' + 8 px del body)
    return make_navbar(current='portafoglio', margine='calc(8px + 1%)')
app.layout = html.Div([
    # ── Navbar ───────────────────────────────────────────────────────────────
    _navbar(),

    # ── Contenuto (margine top per navbar fissa 64px) ────────────────────────
    html.Div([

    # ── Intestazione pagina (nascosta su cellulare: nb-nascondi-cell) ────────
    html.Div(className='nb-nascondi-cell', children=[
        html.H1([
            'Analisi Strategica di Portafoglio',
            html.Span(' - ', style={'color': '#9baabf'}),
            html.Span('Analisi delle metriche dei rischi Finanziari', style={
                'font-size': '1.1rem', 'font-weight': '400', 'color': '#4a5d7a',
            }),
        ], style={
            'margin': '0',
            'font-size': '1.6rem',
            'font-weight': '700',
            'color': '#1a3a6b',
            'letter-spacing': '0.01em',
        }),
    ], style={
        'padding': '14px 20px 12px',
        'border-bottom': '2px solid #e2e8f0',
        'background': 'linear-gradient(90deg, #f0f4fb 0%, #ffffff 100%)',
        'margin-bottom': '10px',
    }),

    # ── Barra comandi ─────────────────────────────────────────────────────────
    html.Div(id='cmd-bar', children=[
        # ── Controlli legacy nascosti (callback ancora attivi) ────────────────
        html.Div([
            dcc.Loading(type='circle', color='#007755', children=[
                html.Button('⟳ Aggiorna', id='refresh-data-btn', n_clicks=0,
                            title='Forza nuovo download da Yahoo Finance',
                            style={'background-color': '#007755', 'color': 'white',
                                   'border': 'none', 'padding': '7px 16px',
                                   'border-radius': '4px', 'cursor': 'pointer',
                                   'font-weight': 'bold', 'font-size': '12px'}),
            ]),
            html.Span(id='data-last-updated'),
            html.Button('✏️ Gestisci', id='gestisci-btn', n_clicks=0),
            get_session_panel_layout(),
            html.Button(id='delete-column-button', n_clicks=0),
            html.Div(id='upload-status'),
            # Importa Frontiera: legacy, sostituito da Importa/Esporta Portafoglio
            html.Button(id='import-frontier-btn', n_clicks=0),
            html.Div(id='import-frontier-msg'),
            dcc.ConfirmDialog(id='import-frontier-confirm',
                              message='Sovrascrivere i pesi P1/P2/P3 con quelli della Frontiera?'),
        ], style={'display': 'none'}),

        # ── Selettore file ESTERNO: default (ETF/Cripto/Commodities) o file personale ──
        # Sul cellulare: selettore + Update sulla stessa riga.
        # L'Update qui è un doppione che clicca quello vero (update-portfolio-button,
        # nascosto sul cellulare dentro i parametri): delega in navbar.NAVBAR_JS.
        html.Div([
            dcc.Dropdown(id='file-selector', options=_list_files(),
                         value='ETF.xlsx', clearable=False,
                         style={'width': '200px', 'font-size': '11px'}, optionHeight=28),
            html.Button('Update', id='pf-update-cell', className='nb-solo-cell nb-clicca',
                        **{'data-bersaglio': 'update-portfolio-button'},
                        # senza 'display': lo decide nb-solo-cell (nascosto sul computer)
                        style={**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
                               'padding': '7px 12px', 'margin-left': '8px'}),
            # Sul tab Frontiera, al posto di Update: preme «Calcola Frontiera» nell'iframe
            # (script nell'index_string); il colore lo copia la Frontiera (arancione =
            # parametri cambiati).
            html.Button('⟳ Ricalcola Frontiera', id='pf-ricalcola-cell', className='nb-solo-cell pf-via',
                        style={**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
                               'background-color': '#0066cc', 'white-space': 'nowrap',
                               'padding': '7px 12px', 'margin-left': '8px'}),
            # Sul tab Rendimenti Storici, al posto di Update: preme «Crea tabella» nell'iframe.
            html.Button('Crea tabella', id='pf-crea-cell', className='nb-solo-cell pf-via',
                        style={**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
                               'white-space': 'nowrap',
                               'padding': '7px 12px', 'margin-left': '8px'}),
            # ⚙ accanto: sul tab Analisi mostra «Descrizione dati tabella», sul tab Frontiera
            # apre il menu informazioni della Frontiera (fe-info nell'iframe).
            # Sul tab Style Analysis, al posto di Update: preme «Esegui Style Analysis».
            html.Button('▶ Esegui', id='pf-sa-cell', className='nb-solo-cell nb-clicca pf-via',
                        **{'data-bersaglio': 'btn-run-sa'},
                        style={**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
                               'white-space': 'nowrap',
                               'padding': '7px 12px', 'margin-left': '8px'}),
            # Sul tab Analisi Rolling (computer e cellulare): «▶ Calcola Rolling» + ⚙.
            roll_comandi_top(),
            # Sul tab Matrice Correlazioni, al posto di Update: preme «Aggiorna».
            html.Button('Aggiorna', id='pf-corr-cell', className='nb-solo-cell nb-clicca pf-via',
                        **{'data-bersaglio': 'corr-aggiorna-btn'},
                        style={**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
                               'white-space': 'nowrap',
                               'padding': '7px 12px', 'margin-left': '8px'}),
            html.Button('⚙', id='pf-info-cell', className='nb-solo-cell', title='Informazioni',
                        style={**{k: v for k, v in _PF_BTN_PRINCIPALE.items() if k != 'display'},
                               'background-color': '#0066cc', 'padding': '7px 10px',
                               'margin-left': '6px'}),
        ], className='nb-piena nb-riga-cresci',
           style={'display': 'flex', 'align-items': 'center', 'margin-right': '12px'}),

        # ── Pulsanti (etichette/separatori rimossi; ordine da definire) ───────
        # Solo da PC: sul cellulare resta il selettore del file (nb-nascondi-cell).
        get_file_panel_layout(),

        # Menu «Strumenti»: le funzioni di servizio in un'unica tendina, voci uguali.
        # Solo da PC, come prima (nb-nascondi-cell).
        html.Details(className='pf-strumenti nb-nascondi-cell', children=[
            html.Summary('🧰 Strumenti ▾', style=_PF_BTN_PRINCIPALE),
            html.Div(className='pf-strumenti-menu', children=[
                dcc.Upload(
                    id='upload-data', className='pf-voce',
                    children=html.Div(['⬆ Carica file']),
                    style=_PF_VOCE,
                    multiple=False,
                ),
                html.Button('🔀 Converti ISIN', id='isin-open-btn', n_clicks=0, className='pf-voce',
                            title='Carica un file con ISIN e converti in ticker Yahoo Finance',
                            style=_PF_VOCE),
                html.Button('📋 Template', id='btn-download-template', n_clicks=0, className='pf-voce',
                            title='Scarica il file Excel template da compilare con i tuoi titoli',
                            style=_PF_VOCE),
                html.Button('🔄 Importa/Esporta Portafoglio', id='port-io-btn', n_clicks=0,
                            className='pf-voce',
                            title='Salva i portafogli P1/P2/P3 in un profilo o importane di salvati',
                            style=_PF_VOCE),
                html.Button('📥 Esporta prezzi', id='save-data-button', n_clicks=0, className='pf-voce',
                            title='Scarica i prezzi correnti come file Excel (date + prezzi per asset)',
                            style=_PF_VOCE),
                html.Button('🔎 Controllo asset', id='ctrl-asset-btn', n_clicks=0, className='pf-voce',
                            title='Asset che Yahoo non trova o con la valuta sbagliata nel file',
                            style=_CTRL_BTN),
            ]),
        ]),
        dcc.Store(id='ctrl-asset-rev', data=0),
        html.Div(id='download-status', style={'font-size': '11px', 'margin-right': '8px'}),
    ], style={'display': 'flex', 'align-items': 'center',
              'font-size': '10px', 'position': 'relative',
              'padding': '6px 0', 'flex-wrap': 'wrap', 'gap': '2px'}),

    # ── Modal Importa/Esporta Portafoglio ─────────────────────────────────────
    html.Div(id='pio-overlay',
             style={'display': 'none', 'position': 'fixed', 'top': '0', 'left': '0',
                    'width': '100%', 'height': '100%', 'z-index': '9000',
                    'background': 'rgba(0,0,0,0.45)', 'align-items': 'center',
                    'justify-content': 'center'},
             children=[
        html.Div([
            html.Div([
                html.Span('🔄 Importa / Esporta Portafoglio',
                          style={'font-weight': '700', 'font-size': '14px', 'color': '#1a3a5c'}),
                html.Button('✕', id='pio-close', n_clicks=0,
                            style={'background': 'none', 'border': 'none', 'font-size': '18px',
                                   'cursor': 'pointer', 'color': '#666', 'float': 'right'}),
            ], style={'display': 'flex', 'justify-content': 'space-between',
                      'align-items': 'center', 'margin-bottom': '12px'}),

            dcc.RadioItems(id='pio-mode',
                           options=[{'label': ' 📤 Esporta', 'value': 'export'},
                                    {'label': ' 📥 Importa', 'value': 'import'}],
                           value='export', inline=True,
                           inputStyle={'margin-right': '4px'},
                           labelStyle={'margin-right': '18px', 'font-size': '12px',
                                       'font-weight': '600'},
                           style={'margin-bottom': '14px', 'padding-bottom': '10px',
                                  'border-bottom': '1px solid #eee'}),

            # ── ESPORTA ───────────────────────────────────────────────────────
            html.Div(id='pio-export-view', children=[
                html.Div('1. Colonna da esportare:',
                         style={'font-size': '11px', 'font-weight': '600',
                                'color': '#1a3a5c', 'margin-bottom': '6px'}),
                dcc.RadioItems(id='pio-exp-col',
                               options=[{'label': ' P1', 'value': 'P1'},
                                        {'label': ' P2', 'value': 'P2'},
                                        {'label': ' P3', 'value': 'P3'}],
                               value='P1', inline=True,
                               inputStyle={'margin-right': '4px'},
                               labelStyle={'margin-right': '16px', 'font-size': '12px',
                                           'font-weight': '600'},
                               style={'margin-bottom': '12px'}),
                html.Div('2. Salva come Analisi (nuova o sovrascrivi esistente):',
                         style={'font-size': '11px', 'font-weight': '600',
                                'color': '#1a3a5c', 'margin-bottom': '6px'}),
                html.Div([
                    dcc.Dropdown(id='pio-exp-profile', placeholder='Sovrascrivi un\'analisi esistente…',
                                 style={'font-size': '11px', 'flex': '1'}),
                    html.Button('🗑', id='pio-exp-del-btn', n_clicks=0,
                                title="Cancella l'analisi selezionata",
                                style={'background': '#c0392b', 'color': 'white', 'border': 'none',
                                       'padding': '6px 10px', 'border-radius': '4px',
                                       'cursor': 'pointer', 'font-size': '12px', 'margin-left': '6px'}),
                ], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '6px'}),
                dcc.Input(id='pio-exp-new', placeholder='…oppure scrivi una nuova analisi',
                          style={'width': '100%', 'font-size': '11px', 'margin-bottom': '12px',
                                 'padding': '5px 8px', 'border': '1px solid #aaa',
                                 'border-radius': '4px'}),
                html.Button('📤 Esporta', id='pio-exp-btn', n_clicks=0,
                            style={'background': '#1b7a34', 'color': 'white', 'border': 'none',
                                   'padding': '7px 16px', 'border-radius': '4px',
                                   'cursor': 'pointer', 'font-size': '12px', 'font-weight': 'bold'}),
                html.Div(id='pio-exp-status',
                         style={'font-size': '11px', 'margin-top': '8px', 'min-height': '16px'}),
            ]),

            # ── IMPORTA ────────────────────────────────────────────────────────
            html.Div(id='pio-import-view', style={'display': 'none'}, children=[
                html.Div('1. Analisi da importare:',
                         style={'font-size': '11px', 'font-weight': '600',
                                'color': '#1a3a5c', 'margin-bottom': '6px'}),
                dcc.Dropdown(id='pio-imp-profile', placeholder="Scegli un'analisi…",
                             style={'font-size': '11px', 'margin-bottom': '12px'}),
                html.Div('2. Metti nella colonna:',
                         style={'font-size': '11px', 'font-weight': '600',
                                'color': '#1a3a5c', 'margin-bottom': '6px'}),
                dcc.RadioItems(id='pio-imp-target',
                               options=[{'label': ' P1', 'value': 'P1'},
                                        {'label': ' P2', 'value': 'P2'},
                                        {'label': ' P3', 'value': 'P3'}],
                               value='P1', inline=True,
                               inputStyle={'margin-right': '4px'},
                               labelStyle={'margin-right': '16px', 'font-size': '12px',
                                           'font-weight': '600'},
                               style={'margin-bottom': '12px'}),
                html.Button('📥 Importa', id='pio-imp-btn', n_clicks=0,
                            style={'background': '#1a3a5c', 'color': 'white', 'border': 'none',
                                   'padding': '7px 16px', 'border-radius': '4px',
                                   'cursor': 'pointer', 'font-size': '12px', 'font-weight': 'bold'}),
                html.Div(id='pio-imp-status',
                         style={'font-size': '11px', 'margin-top': '8px', 'min-height': '16px'}),

                # ── Gestione dell'analisi selezionata sopra ──────────────────
                html.Hr(style={'margin': '14px 0 10px'}),
                html.Div('Gestisci l\'analisi selezionata sopra:',
                         style={'font-size': '11px', 'font-weight': '600',
                                'color': '#1a3a5c', 'margin-bottom': '6px'}),
                html.Div([
                    dcc.Input(id='pio-rename-input', placeholder='Nuovo nome…',
                              style={'flex': '1', 'font-size': '11px', 'padding': '5px 8px',
                                     'border': '1px solid #aaa', 'border-radius': '4px',
                                     'margin-right': '4px'}),
                    html.Button('✏️ Rinomina', id='pio-rename-btn', n_clicks=0,
                                style={'background': '#2e6da4', 'color': 'white', 'border': 'none',
                                       'padding': '6px 10px', 'border-radius': '4px',
                                       'cursor': 'pointer', 'font-size': '11px', 'margin-right': '4px'}),
                    html.Button('🗑 Cancella', id='pio-del-btn', n_clicks=0,
                                style={'background': '#c0392b', 'color': 'white', 'border': 'none',
                                       'padding': '6px 10px', 'border-radius': '4px',
                                       'cursor': 'pointer', 'font-size': '11px'}),
                ], style={'display': 'flex', 'align-items': 'center', 'margin-bottom': '10px'}),
                html.Button('🧹 Azzera P1/P2/P3 (svuota i portafogli)',
                            id='pio-reset-cols-btn', n_clicks=0,
                            style={'background': '#fff3e0', 'color': '#e65100',
                                   'border': '1px solid #ffb74d', 'padding': '6px 12px',
                                   'border-radius': '4px', 'cursor': 'pointer', 'font-size': '11px',
                                   'font-weight': 'bold'}),
                html.Div(id='pio-manage-status',
                         style={'font-size': '11px', 'margin-top': '8px', 'min-height': '16px',
                                'color': '#555'}),
            ]),

        ], style={'background': 'white', 'border-radius': '10px', 'padding': '20px 24px',
                  'width': '460px', 'box-shadow': '0 4px 24px rgba(0,0,0,0.18)',
                  'position': 'relative'}),
    ]),

    # ── Modal Controllo asset ─────────────────────────────────────────────────
    html.Div(id='ctrl-asset-overlay', style=_EDITOR_HIDDEN, children=[
        html.Div(style={
            'background': 'white', 'borderRadius': '8px', 'padding': '20px',
            'width': '920px', 'maxWidth': '94vw', 'maxHeight': '86vh', 'overflowY': 'auto',
            'boxShadow': '0 4px 24px rgba(0,0,0,0.35)',
        }, children=[
            html.Div([
                html.H4('🔎 Controllo asset',
                        style={'margin': 0, 'fontSize': '14px', 'fontWeight': '700'}),
                html.Button('✕', id='ctrl-asset-close', n_clicks=0,
                            style={'background': 'none', 'border': 'none', 'fontSize': '20px',
                                   'cursor': 'pointer', 'color': '#666', 'lineHeight': 1}),
            ], style={'display': 'flex', 'justifyContent': 'space-between',
                      'alignItems': 'center', 'marginBottom': '8px'}),
            html.Div("Asset che Yahoo Finance non trova, sostituiti con un'altra quotazione "
                     "o fermi da giorni. La valuta di ogni asset la rileva Yahoo: i prezzi "
                     "sono convertiti in euro con quella, e con quella viene corretta da sola "
                     "la valuta scritta nel file quando non corrisponde.",
                     style={'fontSize': '11px', 'color': '#555', 'marginBottom': '10px'}),
            dcc.Loading(type='circle', children=[
                html.Div(id='ctrl-asset-info',
                         style={'fontSize': '12px', 'fontWeight': '600', 'marginBottom': '8px'}),
                dash_table.DataTable(
                    id='ctrl-asset-table',
                    columns=[{'name': 'Asset',           'id': 'asset'},
                             {'name': 'Ticker',          'id': 'ticker'},
                             {'name': 'Valuta nel file', 'id': 'valuta_file'},
                             {'name': 'Valuta Yahoo',    'id': 'valuta_yahoo'},
                             {'name': 'Problema',        'id': 'problema'}],
                    data=[], sort_action='native',
                    style_table={'maxHeight': '52vh', 'overflowY': 'auto', 'overflowX': 'auto'},
                    style_header={'backgroundColor': '#f5f7fa', 'fontWeight': '700',
                                  'fontSize': '12px', 'padding': '6px 8px'},
                    style_cell={'fontSize': '12px', 'padding': '5px 8px', 'textAlign': 'left',
                                'border': '1px solid #e0e4ec', 'whiteSpace': 'normal',
                                'height': 'auto'},
                    style_cell_conditional=[{'if': {'column_id': 'problema'},
                                             'minWidth': '320px'}],
                ),
                html.Div(id='ctrl-asset-msg', style={'fontSize': '12px', 'marginTop': '8px'}),
            ]),
            html.Div([
                html.Button('↻ Controlla ora', id='ctrl-asset-run', n_clicks=0,
                            style={'fontSize': '12px', 'padding': '6px 14px', 'borderRadius': '4px', 'cursor': 'pointer',
                                   'background': '#f0f4fb', 'border': '1px solid #c0d0e8',
                                   'color': '#1a3a5c'}),
                html.Button('💱 Rileggi le valute da Yahoo', id='ctrl-asset-fix', n_clicks=0,
                            title='Rifà subito l\'allineamento delle valute, utile se '
                                  'Yahoo non aveva risposto',
                            style={'fontSize': '12px', 'padding': '6px 14px', 'borderRadius': '4px', 'cursor': 'pointer',
                                   'background': '#fff3e0', 'border': '1px solid #ffb74d',
                                   'color': '#e65100', 'fontWeight': 'bold'}),
            ], style={'display': 'flex', 'gap': '8px', 'marginTop': '12px'}),
            dcc.ConfirmDialog(id='ctrl-asset-fix-confirm',
                              message="Richiedere a Yahoo la valuta di ogni asset e riallineare "
                                      "quella scritta nel file? I prezzi in euro non cambiano."),
        ]),
    ]),

    # ── Modal Gestione Lista ──────────────────────────────────────────────────
    html.Div(id='file-editor-overlay', style=_EDITOR_HIDDEN, children=[
        html.Div(style={
            'background': 'white', 'borderRadius': '8px', 'padding': '20px',
            'width': '700px', 'maxHeight': '82vh', 'overflowY': 'auto',
            'boxShadow': '0 4px 24px rgba(0,0,0,0.35)',
        }, children=[
            html.Div([
                html.H4(id='file-editor-title',
                        style={'margin': 0, 'fontSize': '14px', 'fontWeight': '700'}),
                html.Button('✕', id='file-editor-close', n_clicks=0,
                            style={'background': 'none', 'border': 'none', 'fontSize': '20px',
                                   'cursor': 'pointer', 'color': '#666', 'lineHeight': 1}),
            ], style={'display': 'flex', 'justifyContent': 'space-between',
                      'alignItems': 'center', 'marginBottom': '14px'}),
            dash_table.DataTable(
                id='file-editor-table',
                columns=[
                    {'name': 'Ticker',      'id': 'ticker',      'editable': True},
                    {'name': 'Descrizione', 'id': 'descrizione', 'editable': True},
                    {'name': 'Valuta',      'id': 'valuta',      'editable': True},
                ],
                data=[],
                row_deletable=True,
                style_table={'maxHeight': '280px', 'overflowY': 'auto'},
                style_header={'backgroundColor': '#f5f7fa', 'fontWeight': '700',
                              'fontSize': '12px', 'padding': '6px 8px'},
                style_cell={'fontSize': '12px', 'padding': '5px 8px', 'textAlign': 'left',
                            'border': '1px solid #e0e4ec'},
                style_data_conditional=[{'if': {'row_index': 'odd'},
                                         'backgroundColor': '#fafbfd'}],
            ),
            html.Div([
                dcc.Dropdown(id='new-ticker-input', options=[], searchable=True, clearable=True,
                             placeholder='🔎 ' + ricerca_yahoo.SEGNAPOSTO,
                             style={'flex': '1 1 100%', 'fontSize': '12px'}),
                dcc.Input(id='new-desc-input', placeholder='Descrizione',
                          debounce=False,
                          style={'width': '210px', 'fontSize': '12px', 'padding': '5px 8px',
                                 'border': '1px solid #ccc', 'borderRadius': '4px'}),
                dcc.Dropdown(
                    id='new-valuta-dropdown',
                    options=[{'label': 'EUR', 'value': 'EUR'},
                             {'label': 'USD', 'value': 'USD'},
                             {'label': 'GBP', 'value': 'GBP'},
                             {'label': 'CHF', 'value': 'CHF'}],
                    value='EUR', clearable=False,
                    style={'width': '85px', 'fontSize': '12px', 'display': 'inline-block'},
                ),
                html.Button('➕ Aggiungi', id='add-ticker-btn', n_clicks=0,
                            style={'fontSize': '12px', 'padding': '5px 14px',
                                   'background': '#e8f5e9', 'border': '1px solid #a5d6a7',
                                   'color': '#1b5e20', 'borderRadius': '4px',
                                   'cursor': 'pointer', 'fontWeight': '600'}),
            ], style={'display': 'flex', 'alignItems': 'center', 'gap': '8px',
                      'marginTop': '12px', 'flexWrap': 'wrap'}),
            html.Div([
                html.Div(id='file-editor-status',
                         style={'fontSize': '12px', 'color': '#555', 'flex': 1}),
                html.Button('💾 Salva e Aggiorna', id='save-file-editor-btn', n_clicks=0,
                            style={'fontSize': '12px', 'padding': '7px 18px',
                                   'background': '#1a3a5c', 'color': 'white',
                                   'border': 'none', 'borderRadius': '4px',
                                   'cursor': 'pointer', 'fontWeight': '600'}),
            ], style={'display': 'flex', 'justifyContent': 'space-between',
                      'alignItems': 'center', 'marginTop': '14px'}),
        ]),
    ]),

    # ── Stores ───────────────────────────────────────────────────────────────
    dcc.Location(id='page-url', refresh=False),
    dcc.Interval(id='file-url-once', interval=250, n_intervals=0, max_intervals=1),
    dcc.Interval(id='refresh-poll-interval', interval=1000, n_intervals=0, disabled=True),
    dcc.Store(id='active-xlsx-file',        data='ETF.xlsx'),
    dcc.Store(id='asset-checklist',         data=[]),
    dcc.Store(id='stock-data',              data=None),
    dcc.Store(id='original-prices-data',    data=None),
    dcc.Store(id='ticker-map-store',        data={}),
    dcc.Store(id='insufficient-data-store', data=[]),
    dcc.Store(id='weights-store-P1',        data={}),
    dcc.Store(id='weights-store-P2',        data={}),
    dcc.Store(id='weights-store-P3',        data={}),
    dcc.Store(id='global-assets-selected',  data=[]),
    dcc.Store(id='tab1-slider-store',       data=None),
    dcc.Store(id='custom-tickers-store',    data=None),
    dcc.Store(id='upload-done-ts',          data=None),
    dcc.Store(id='nav-reload',              storage_type='memory', data=None),
    dcc.Store(id='legenda-controls-and-graph', data=None),
    dcc.Store(id='legenda-rolling-corr-chart', data=None),
    dcc.Store(id='legenda-roll-chart-returns', data=None),
    dcc.Store(id='legenda-roll-chart-diff', data=None),
    dcc.Store(id='legenda-roll-chart-summary', data=None),
    dcc.Store(id='legenda-pulizia', data=None),
    dcc.Download(id='download-data'),
    dcc.Download(id='download-template'),
    dcc.Download(id='isin-download-data'),
    dcc.Interval(id='isin-poll', interval=600, n_intervals=0, disabled=True),
    dcc.Store(id='isin-req-id', data=None),
    dcc.Store(id='style-analysis-store', data=None),
    dcc.Store(id='pending-upload-store', data=None),
    # Modal stilizzato per la conferma di sovrascrittura all'upload di un file
    html.Div(id='overwrite-modal-overlay', style=_EDITOR_HIDDEN, children=[
        html.Div(style={'background': 'white', 'borderRadius': '8px', 'padding': '24px 26px',
                        'width': '420px', 'maxWidth': '90vw',
                        'boxShadow': '0 4px 24px rgba(0,0,0,0.35)'}, children=[
            html.Div([
                html.H4('Sovrascrivere il lavoro in corso?',
                        style={'margin': 0, 'fontSize': '14px', 'fontWeight': '700', 'color': '#1a3a5c'}),
                html.Button('✕', id='overwrite-x', n_clicks=0,
                            style={'background': 'none', 'border': 'none', 'fontSize': '20px',
                                   'cursor': 'pointer', 'color': '#666', 'lineHeight': 1}),
            ], style={'display': 'flex', 'justifyContent': 'space-between',
                      'alignItems': 'center', 'marginBottom': '14px'}),
            html.Div("Hai una sessione non salvata: caricare il nuovo file sostituirà "
                     "l'analisi in corso. Continuare?",
                     style={'fontSize': '12px', 'color': '#444', 'marginBottom': '18px',
                            'lineHeight': '1.4'}),
            html.Div([
                html.Button('Annulla', id='overwrite-no', n_clicks=0,
                            style={'background': '#e8e8e8', 'color': '#333', 'border': 'none',
                                   'borderRadius': '4px', 'padding': '8px 16px', 'cursor': 'pointer',
                                   'fontSize': '12px', 'fontWeight': 'bold', 'marginRight': '8px'}),
                html.Button('Sì, carica', id='overwrite-yes', n_clicks=0,
                            style={'background': '#1a3a5c', 'color': 'white', 'border': 'none',
                                   'borderRadius': '4px', 'padding': '8px 16px', 'cursor': 'pointer',
                                   'fontSize': '12px', 'fontWeight': 'bold'}),
            ], style={'display': 'flex', 'justifyContent': 'flex-end'}),
        ]),
    ]),
    dcc.Store(id='pending-fileload-store', data=None),
    dcc.Store(id='fp-delete-trigger', data=None),
    dcc.Store(id='sm-dirty-sink', data=None),
    # Modal stilizzato (coerente col sito) per la conferma di sovrascrittura
    html.Div(id='fileload-modal-overlay', style=_EDITOR_HIDDEN, children=[
        html.Div(style={'background': 'white', 'borderRadius': '8px', 'padding': '24px 26px',
                        'width': '420px', 'maxWidth': '90vw',
                        'boxShadow': '0 4px 24px rgba(0,0,0,0.35)'}, children=[
            html.Div([
                html.H4('Sovrascrivere il lavoro in corso?',
                        style={'margin': 0, 'fontSize': '14px', 'fontWeight': '700', 'color': '#1a3a5c'}),
                html.Button('✕', id='fileload-x', n_clicks=0,
                            style={'background': 'none', 'border': 'none', 'fontSize': '20px',
                                   'cursor': 'pointer', 'color': '#666', 'lineHeight': 1}),
            ], style={'display': 'flex', 'justifyContent': 'space-between',
                      'alignItems': 'center', 'marginBottom': '14px'}),
            html.Div("Hai una sessione non salvata: caricare questo file sostituirà "
                     "l'analisi in corso. Continuare?",
                     style={'fontSize': '12px', 'color': '#444', 'marginBottom': '18px',
                            'lineHeight': '1.4'}),
            html.Div([
                html.Button('Annulla', id='fileload-no', n_clicks=0,
                            style={'background': '#e8e8e8', 'color': '#333', 'border': 'none',
                                   'borderRadius': '4px', 'padding': '8px 16px', 'cursor': 'pointer',
                                   'fontSize': '12px', 'fontWeight': 'bold', 'marginRight': '8px'}),
                html.Button('Sì, carica', id='fileload-yes', n_clicks=0,
                            style={'background': '#1a3a5c', 'color': 'white', 'border': 'none',
                                   'borderRadius': '4px', 'padding': '8px 16px', 'cursor': 'pointer',
                                   'fontSize': '12px', 'fontWeight': 'bold'}),
            ], style={'display': 'flex', 'justifyContent': 'flex-end'}),
        ]),
    ]),

    # ── Modale ISIN conversion ────────────────────────────────────────────────
    html.Div(id='isin-modal-overlay',
             style={'display': 'none', 'position': 'fixed', 'top': '0', 'left': '0',
                    'width': '100%', 'height': '100%', 'z-index': '9000',
                    'background': 'rgba(0,0,0,0.45)', 'align-items': 'center',
                    'justify-content': 'center'},
             children=[
        html.Div([
            html.Div([
                html.Span('🔀 Converti ISIN in Ticker',
                          style={'font-weight': '700', 'font-size': '14px', 'color': '#1a3a5c'}),
                html.Button('✕', id='isin-close-btn', n_clicks=0,
                            style={'background': 'none', 'border': 'none', 'font-size': '18px',
                                   'cursor': 'pointer', 'color': '#666', 'float': 'right'}),
            ], style={'display': 'flex', 'justify-content': 'space-between',
                      'align-items': 'center', 'margin-bottom': '12px'}),

            html.P('Carica un file Excel con una colonna di ISIN (o ticker). '
                   'Il sistema trova il ticker Yahoo con più dati storici, '
                   'costruisce il file portafoglio e scarica i prezzi.',
                   style={'font-size': '11px', 'color': '#555', 'margin-bottom': '12px'}),

            dcc.Upload(id='isin-upload',
                children=html.Div([
                    html.I(className='fa-solid fa-file-excel',
                           style={'font-size': '28px', 'color': '#e65100', 'margin-bottom': '8px'}),
                    html.Div('Trascina il file Excel qui', style={'font-weight': '600', 'font-size': '12px'}),
                    html.Div('oppure clicca per selezionare', style={'font-size': '10px', 'color': '#888'}),
                ], style={'textAlign': 'center', 'padding': '20px'}),
                style={'border': '2px dashed #ffb74d', 'border-radius': '8px',
                       'background': '#fffde7', 'cursor': 'pointer', 'margin-bottom': '12px'},
                multiple=False,
            ),

            html.Div(id='isin-progress-text',
                     style={'font-size': '11px', 'color': '#555', 'min-height': '20px',
                            'margin-bottom': '8px'}),

            html.Div([
                html.Button('📥 Scarica file portafoglio', id='isin-dl-btn', n_clicks=0,
                            style={'display': 'none', 'font-size': '11px', 'padding': '6px 14px',
                                   'background': '#1b7a34', 'color': 'white', 'border': 'none',
                                   'border-radius': '4px', 'cursor': 'pointer',
                                   'font-weight': 'bold', 'margin-right': '8px'}),
                html.Span(id='isin-load-status',
                          style={'font-size': '11px', 'color': '#1a7a4a', 'font-weight': '600'}),
            ]),

        ], style={
            'background': 'white', 'border-radius': '10px', 'padding': '20px 24px',
            'width': '520px', 'box-shadow': '0 4px 24px rgba(0,0,0,0.18)',
            'position': 'relative',
        }),
    ]),

    # ── Modale progresso aggiornamento ───────────────────────────────────────
    html.Div([
        html.Div([
            # Intestazione
            html.Div([
                html.Div([
                    html.I(className='fas fa-chart-line',
                           style={'marginRight': '8px', 'color': '#007755'}),
                    html.Span('Aggiornamento Dati di Mercato', style={
                        'fontSize': '1.05rem', 'fontWeight': '700',
                        'color': '#1a3a5c',
                    }),
                ], style={'display': 'flex', 'alignItems': 'center'}),
                html.Button('✕', id='progress-modal-close', n_clicks=0, style={
                    'background': 'none', 'border': 'none', 'cursor': 'pointer',
                    'fontSize': '18px', 'color': '#6b7a99', 'padding': '0 4px',
                    'lineHeight': '1', 'marginLeft': '16px',
                }),
            ], style={
                'display': 'flex', 'justifyContent': 'space-between',
                'alignItems': 'center', 'marginBottom': '22px',
                'paddingBottom': '14px', 'borderBottom': '1px solid #e2e8f0',
            }),
            # Barra progresso
            html.Div(
                html.Div(id='modal-progress-fill', style=_FILL_LOADING),
                style={
                    'width': '100%', 'height': '12px', 'background': '#e2e8f0',
                    'borderRadius': '8px', 'overflow': 'hidden', 'marginBottom': '12px',
                },
            ),
            # Testo percentuale
            html.Div(id='modal-pct-text', style={
                'fontSize': '0.9rem', 'color': '#1a3a5c', 'fontWeight': '700',
                'fontFamily': 'Inter, sans-serif', 'textAlign': 'center',
                'marginBottom': '6px',
            }),
            # Messaggio stato
            html.Div(id='modal-status-text', style=_STATUS_GREY),
        ], style={
            'background': '#ffffff', 'borderRadius': '14px',
            'padding': '30px 36px', 'width': '440px', 'maxWidth': '90vw',
            'boxShadow': '0 24px 64px rgba(26,58,92,0.22)',
        }),
    ], id='progress-modal-overlay', style=_MODAL_HIDDEN),

    # ── Overlay scarica dati ──────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.Div(style={
                'width': '64px', 'height': '64px',
                'border': '6px solid #e2e8f0',
                'borderTop': '6px solid #1a3a5c',
                'borderRadius': '50%',
                'animation': 'spin 0.9s linear infinite',
                'marginBottom': '20px',
            }),
            html.Div('Scarica dati', style={
                'fontFamily': "'Inter', sans-serif",
                'fontSize': '1.05rem', 'fontWeight': '600',
                'color': '#1a3a5c', 'letterSpacing': '0.02em',
            }),
        ], style={
            'display': 'flex', 'flexDirection': 'column',
            'alignItems': 'center', 'justifyContent': 'center',
            'background': '#ffffff', 'borderRadius': '16px',
            'padding': '40px 56px',
            'boxShadow': '0 24px 64px rgba(26,58,92,0.22)',
        }),
    ], id='download-overlay', style=_MODAL_HIDDEN),

    # ── Tab navigation ────────────────────────────────────────────────────────
    # Sul cellulare i dcc.Tabs (impilati, ~230 px) si nascondono e al loro posto
    # c'è la tendina «Tabs Strumenti» (navbar.tendina_cell, callback _pf_tendina_*).
    _tendina_pf(),
    # Larghezza della finestra, letta dal browser: il grafico di Analisi Portafoglio
    # si costruisce sul server e sul cellulare cambia disposizione delle legende.
    dcc.Store(id='pf-larghezza'),
    dcc.Store(id='pf-parametri-condivisi'),
    # larghezza vera del riquadro del grafico (sul computer allinea la legenda)
    dcc.Store(id='pf-larg-grafico'),
    dcc.Store(id='pf-legenda-adatta'),
    dcc.Tabs(id='main-tabs', value='tab-portfolio',
             parent_className='nb-nascondi-cell',
             style={'margin': '0 0 0 0'},
             colors={'border': '#dee2e6', 'primary': '#1a3a5c', 'background': '#f0f4fa'},
             children=[
        dcc.Tab(label=lab, value=val,
                style={'font-size': '12px', 'padding': '8px 18px'},
                selected_style={'font-size': '12px', 'padding': '8px 18px',
                                'font-weight': 'bold', 'border-top': '3px solid #1a3a5c'})
        for lab, val in _PF_SOTTOTAB
    ]),
    # Pre-renderizzato col tab Portafoglio: così i suoi componenti
    # (update-portfolio-button, dr-start-tab1, griglia…) esistono GIÀ nel layout
    # iniziale e i callback non vanno in "nonexistent object" all'avvio.
    # render_tab1 lo ri-renderizza al cambio tab.
    html.Div(id='tab1-content', children=get_portfolio_analysis_tab([])),
    # SA layout sempre presente nel DOM (nascosto finché non si clicca il tab)
    # Garantisce che i callback sa_populate_x/y trovino i componenti al caricamento
    html.Div(id='tab-sa-content',
             children=get_style_analysis_tab([]),
             style={'display': 'none'}),
    # Matrice Correlazioni: layout sempre presente nel DOM (nascosto), così i
    # callback trovano sempre i componenti (stesso pattern di Style Analysis).
    html.Div(id='tab-corr-content',
             children=get_correlation_matrix_tab([]),
             style={'display': 'none'}),
    # Analisi Rolling: stesso schema: i componenti devono esistere gia' al primo
    # caricamento, altrimenti il callback va in "nonexistent object".
    html.Div(id='tab-roll-content',
             children=get_rolling_analysis_tab(),
             style={'display': 'none'}),
    dcc.Store(id='corr-calculated', data=False),
    # Frontiera e Rendimenti incorporate via iframe (app standalone, navbar nascosta).
    # src impostato dinamicamente al click del tab con timestamp anti-cache,
    # così l'iframe si ricarica fresco e i callback colpiscono il server corrente.
    html.Div(id='tab-frontiera-content', style={'display': 'none'}, children=[
        html.Iframe(id='iframe-frontiera', src='',
                    style={'width': '100%', 'height': 'calc(100vh - 150px)',
                           'border': 'none'}),
    ]),
    html.Div(id='tab-rendimenti-content', style={'display': 'none'}, children=[
        html.Iframe(id='iframe-rendimenti', src='',
                    style={'width': '100%', 'height': 'calc(100vh - 150px)',
                           'border': 'none'}),
    ]),

], style={'marginTop': '106px', 'padding': '0 1%'}),
])


# ── Sotto-tab sul cellulare: tendina «Tabs Strumenti» ─────────────────────
@app.callback(
    Output('main-tabs', 'value', allow_duplicate=True),
    Input({'type': 'pf-tendina-voce', 'index': ALL}, 'n_clicks'),
    prevent_initial_call=True,
)
def _pf_tendina_scegli(clicks):
    tid = callback_context.triggered_id
    if not tid or not any(clicks):
        raise PreventUpdate
    return tid['index']


app.clientside_callback(
    """function (val) {
        var voci = %s, lab = voci[0][0];
        voci.forEach(function (v) { if (v[1] === val) lab = v[0]; });
        return [lab, voci.map(function (v) {
            return v[1] === val ? 'nb-tendina-voce nb-attiva' : 'nb-tendina-voce'; })];
    }""" % json.dumps(_PF_SOTTOTAB),
    Output('pf-tendina-att', 'children'),
    Output({'type': 'pf-tendina-voce', 'index': ALL}, 'className'),
    Input('main-tabs', 'value'),
)


# Larghezza della finestra per update_graph, che costruisce il grafico sul server.
# Si rilegge all'apertura/cambio tab e quando la finestra cambia (rotazione del
# cellulare, browser ristretto, devtools): prima restava quella dell'apertura e un
# browser ristretto dopo vedeva il grafico da computer (sette legende a destra).
# Si scrive solo se cambia davvero (si passa la soglia dei 900 px o, sul cellulare,
# la larghezza si sposta di oltre 30 px), perché ogni scrittura ridisegna il grafico.
app.clientside_callback(
    """function (v, prima) {
        var MAX = 900;
        // Larghezza vera del riquadro del grafico: è State di update_graph (non ridisegna
        // da sola), serve ad allineare la legenda all'area dei grafici sul computer.
        function misuraGrafico() {
            var g = document.getElementById('controls-and-graph');
            var r = g ? Math.round(g.getBoundingClientRect().width) : 0;
            if (r > 0) { try { window.dash_clientside.set_props('pf-larg-grafico', {data: r}); } catch (e) {} }
        }
        // La legenda si adatta in pf-legenda-adatta (dopo ogni disegno e a ogni cambio
        // di larghezza del riquadro): qui basta richiamarla.
        function adattaLegenda() {
            if (window._pfAdattaLegenda) { window._pfAdattaLegenda(); }
        }
        function serve(w, p) {
            if (!p) { return true; }
            if ((w <= MAX) !== (p <= MAX)) { return true; }
            return w <= MAX && Math.abs(w - p) > 30;
        }
        if (!window._pfLargAscolto) {
            window._pfLargAscolto = true;
            window._pfLarg = prima || null;
            var t = null;
            window.addEventListener('resize', function () {
                clearTimeout(t);
                t = setTimeout(function () {
                    misuraGrafico();
                    adattaLegenda();
                    var w = window.innerWidth;
                    if (serve(w, window._pfLarg)) {   // dcc.Store non ha un elemento nel DOM
                        window._pfLarg = w;
                        try { window.dash_clientside.set_props('pf-larghezza', {data: w}); } catch (e) {}
                    }
                }, 300);
            });
        }
        misuraGrafico();
        var w = window.innerWidth;
        if (!serve(w, prima)) { return window.dash_clientside.no_update; }
        window._pfLarg = w;
        return w;
    }""",
    Output('pf-larghezza', 'data'),
    Input('main-tabs', 'value'),
    State('pf-larghezza', 'data'),
)

# Legenda su due colonne, garantita dal browser (computer e cellulare).
# _pf_legenda_unica calcola sul server la larghezza della voce, ma con una larghezza del
# riquadro misurata prima (all'apertura o all'ultimo resize della finestra). Se poi il
# riquadro cambia per altri motivi (la griglia asset carica e compare la barra di
# scorrimento, una sezione si apre o si chiude, Safari misura il testo un po' più
# largo), le due voci non stanno più nella riga e Plotly le mette una per riga.
# Qui, dopo ogni figura nuova e a ogni cambio di larghezza del riquadro
# (ResizeObserver), si ricalcola la voce sull'area vera del grafico (_fullLayout._size.w,
# così la legenda resta larga quanto i grafici sotto) e si CONTROLLA il risultato: se
# le voci stanno ancora in una colonna si stringono di 15 px alla volta (max 6 tentativi).
app.clientside_callback(
    """function (fig) {
        if (!window._pfAdattaLegenda) {
            window._pfAdattaLegenda = function () {
                if (!window.Plotly) { return; }
                var cell = window.innerWidth <= 900;
                var gd = document.querySelector('#controls-and-graph .js-plotly-plot');
                var fl = gd && gd._fullLayout;
                var lg = gd && gd.layout && gd.layout.legend;
                if (!fl || !fl._size || !lg || lg.entrywidthmode !== 'pixels') { return; }
                if (gd._pfLegInCorso) { return; }
                // Computer: due voci = area del grafico (legenda da x=0, allineata ai grafici).
                // Cellulare: la legenda parte dal bordo della figura (x negativo), come in
                // _pf_legenda_unica: voce = (figura − 20) / 2 − 55.
                var voce = cell ? Math.max(60, Math.floor((fl.width - 20) / 2) - 55)
                                : Math.max(60, Math.floor((fl._size.w - 92) / 2));
                var tentativi = 0;
                function colonne() {
                    var xs = {}, n = 0;
                    gd.querySelectorAll('.legend .traces').forEach(function (e) {
                        xs[Math.round(e.getBoundingClientRect().left)] = 1; n++;
                    });
                    return [Object.keys(xs).length, n];
                }
                function verifica() {
                    var c = colonne();
                    if (c[1] > 1 && c[0] < 2 && tentativi < 6 && voce > 60) {
                        tentativi++; voce = Math.max(60, voce - 15); imposta();
                    }
                }
                function imposta() {
                    if (Math.abs((gd.layout.legend.entrywidth || 0) - voce) < 1) { verifica(); return; }
                    gd._pfLegInCorso = true;
                    Promise.resolve(window.Plotly.relayout(gd, {'legend.entrywidth': voce}))
                        .then(function () { gd._pfLegInCorso = false; verifica(); },
                              function () { gd._pfLegInCorso = false; });
                }
                imposta();
            };
        }
        // Nomi accorciati in legenda («…»): passandoci sopra si apre lo stesso popup dei
        // nomi nella griglia asset (data-tooltip, script nell'index_string), bordato col
        // colore dell'asset. Il nome intero è il legendgroup del segnaposto. Plotly
        // ridisegna le voci a ogni clic/relayout: si rimarcano a ogni plotly_afterplot.
        function marcaNomi(gd) {
            gd.querySelectorAll('.legend .traces').forEach(function (e) {
                var d = e.__data__, tr = d && d[0] && d[0].trace;
                if (!tr) { return; }
                var nome = tr.name || '', pieno = tr.legendgroup || '';
                if (pieno && nome !== pieno && nome.slice(-1) === '\u2026') {
                    e.setAttribute('data-tooltip', pieno);
                    e.setAttribute('data-tooltip-color', (tr.line && tr.line.color) || '#1a3a6b');
                } else {
                    e.removeAttribute('data-tooltip');
                }
            });
        }
        var gd = document.querySelector('#controls-and-graph .js-plotly-plot');
        if (gd && gd.on && !gd._pfMarcaNomi) {
            gd._pfMarcaNomi = true;
            gd.on('plotly_afterplot', function () { marcaNomi(gd); });
        }
        if (gd) { setTimeout(function () { marcaNomi(gd); }, 350); }
        var box = document.getElementById('controls-and-graph');
        if (box && window.ResizeObserver && !box._pfOsserva) {
            box._pfOsserva = true;
            var t = null;
            new ResizeObserver(function () {
                clearTimeout(t); t = setTimeout(window._pfAdattaLegenda, 250);
            }).observe(box);
        }
        setTimeout(window._pfAdattaLegenda, 300);
        return window.dash_clientside.no_update;
    }""",
    Output('pf-legenda-adatta', 'data'),
    Input('controls-and-graph', 'figure'),
)

# Soglia del cellulare, la stessa delle regole CSS di navbar.NAVBAR_CSS.
_PF_CELL_MAX = 900


def _reconstruct_from_json(ns):
    first = next(iter(ns.values()))
    dates = pd.to_datetime(first['dates'])
    pr, ret, tm, vm = {}, {}, {}, {}
    for desc, v in ns.items():
        p = v.get('prices') or []
        r = v.get('returns') or []
        if p:  pr[desc]  = [float(x) if x is not None else float('nan') for x in p]
        if r:  ret[desc] = [float(x) if x is not None else float('nan') for x in r]
        tm[desc] = v.get('ticker', desc)
        vm[desc] = v.get('currency', 'EUR')
    op = pd.DataFrame(pr,  index=dates) if pr  else None
    cr = pd.DataFrame(ret, index=dates) if ret else None
    return cr, op, tm, vm


app.clientside_callback(
    """
    function(_) {
        var t = 0;
        try {
            if (window.performance && window.performance.getEntriesByType) {
                var e = window.performance.getEntriesByType('navigation');
                if (e.length > 0) { t = e[0].type === 'reload' ? 1 : 0; }
            } else if (window.performance && window.performance.navigation) {
                t = window.performance.navigation.type;
            }
        } catch(ex) {}
        return t;
    }
    """,
    Output('nav-reload', 'data'),
    Input('nav-reload',  'data'),
    prevent_initial_call=False,
)


# ─────────────────────────────────────────────────────────────────────────────
# Callback: intercetta upload → warning se sessione non salvata
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('pending-upload-store', 'data'),
    Output('overwrite-modal-overlay', 'style'),
    Output('upload-data',          'contents', allow_duplicate=True),
    Input('upload-data',           'contents'),
    State('upload-data',           'filename'),
    prevent_initial_call=True,
)
def _stage_upload(contents, filename):
    if not contents:
        raise PreventUpdate
    _u = _get_username()
    needs = _sm.has_unsaved_changes(_u)
    payload = {'contents': contents, 'filename': filename or '', 'await': needs}
    if needs:
        # Mostra warning — resetta contents per permettere re-upload stesso file
        return payload, _EDITOR_SHOWN, None
    # Nessuna sessione a rischio — procedi direttamente (contents rimane)
    return payload, _EDITOR_HIDDEN, no_update


@app.callback(
    Output('pending-upload-store', 'data', allow_duplicate=True),
    Output('overwrite-modal-overlay', 'style', allow_duplicate=True),
    Input('overwrite-no',          'n_clicks'),
    Input('overwrite-x',           'n_clicks'),
    prevent_initial_call=True,
)
def _cancel_upload(n_no, n_x):
    if not (n_no or n_x):
        raise PreventUpdate
    return None, _EDITOR_HIDDEN   # annulla il pending + chiudi modal


# Chiudi il modal di sovrascrittura upload al click di "Sì, carica"
@app.callback(
    Output('overwrite-modal-overlay', 'style', allow_duplicate=True),
    Input('overwrite-yes', 'n_clicks'),
    prevent_initial_call=True,
)
def _close_overwrite_modal(n):
    if not n:
        raise PreventUpdate
    return _EDITOR_HIDDEN


# ─────────────────────────────────────────────────────────────────────────────
# Callback: inizializzazione + upload
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('upload-status',           'children'),
    Output('asset-checklist',         'data'),
    Output('stock-data',              'data'),
    Output('original-prices-data',    'data'),
    Output('insufficient-data-store', 'data'),
    Output('ticker-map-store',        'data'),
    Output('data-last-updated',       'children'),
    Output('custom-tickers-store',    'data'),
    Output('refresh-poll-interval',   'disabled',    allow_duplicate=True),
    Output('refresh-poll-interval',   'n_intervals', allow_duplicate=True),
    Output('refresh-data-btn',        'disabled',    allow_duplicate=True),
    Output('progress-modal-overlay',  'style',       allow_duplicate=True),
    Output('modal-progress-fill',     'style',       allow_duplicate=True),
    Output('modal-pct-text',          'children',    allow_duplicate=True),
    Output('modal-status-text',       'children',    allow_duplicate=True),
    Output('modal-status-text',       'style',       allow_duplicate=True),
    Output('upload-done-ts',          'data',        allow_duplicate=True),
    Input('nav-reload',              'data'),
    Input('pending-upload-store',    'data'),     # sostituisce upload-data diretta
    Input('overwrite-yes',           'n_clicks'),
    State('upload-data',             'filename'),
    prevent_initial_call=True,
)
def update_output(nav_reload, pending_upload, _confirm_n, filename):
    import time as _time
    ctx = callback_context
    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else ''

    # Risolvi contents e filename da pending-upload-store
    contents = None
    if triggered_id in ('pending-upload-store', 'overwrite-yes') and pending_upload:
        # Serve conferma e non è ancora arrivato il "Sì" → attendi (non caricare)
        if triggered_id == 'pending-upload-store' and pending_upload.get('await'):
            raise PreventUpdate
        contents = pending_upload.get('contents')
        filename = pending_upload.get('filename', filename)
        # Se triggered dal "Sì" ma pending è None → l'utente ha annullato
        if triggered_id == 'overwrite-yes' and not contents:
            raise PreventUpdate
        triggered_id = 'upload-data'   # trattalo come upload normale

    _noup = (no_update,) * 8

    if triggered_id == 'nav-reload':
        _cl_clear(_get_username())
        _PENDING.clear()
        _u = _get_username()

        # ── FILE UNICO (Opzione A) ─────────────────────────────────────────────
        # All'avvio carica SEMPRE current.json (l'unico file di lavoro): NON
        # resetta mai. Così Portafoglio, Correlazioni, Frontiera e Rendimenti
        # leggono tutti lo stesso file → niente disallineamenti. Il default ETF
        # si carica solo come SEED iniziale (file vuoto) o scegliendolo dal menu.
        cr, op, tm = None, None, {}
        try:
            cr, op, tm = dc.build_dataset(_u)
        except Exception:
            cr = None
        if cr is not None and not cr.empty:
            # Il file di lavoro può essere un default QUALSIASI (COMMODITIES, CRIPTO…):
            # va letto da '_tipo', non dato per scontato ETF, altrimenti il selettore
            # resta su ETF mentre a schermo ci sono altri dati (e riselezionare ETF,
            # valore già mostrato, non farebbe scattare nessun callback).
            _fdl = _file_di_lavoro(_u)
            _is_pers = (_fdl == '__personale__')
            _active_file_store['filename'] = _fdl
            _active_file_store['is_personale'] = _is_pers
            with _DL_LOCK:
                _DL_BUFFER.clear()
                _DL_BUFFER.update({'close_returns': cr, 'original_prices': op, 'ticker_map': tm})
            options = [{'label': c, 'value': c} for c in cr.columns]
            _lbl = 'File personale' if _is_pers else 'File di lavoro'
            # Gettone invece dello storico serializzato: i dati vengono da
            # current.json, quindi il server li sa ricostruire da solo.
            _tok = _ref_new(_u, cr, op)
            return (
                html.Div(f'✓ {len(options)} asset — {_lbl}',
                         style={'color': '#007755', 'font-size': '11px'}),
                options,
                _tok,
                _tok,
                [], tm, _lbl, None,
                *_noup, no_update,
            )

        # ── SEED INIZIALE: current.json vuoto/assente → default ETF fresco ─────
        _active_file_store['filename'] = 'ETF.xlsx'
        _active_file_store['is_personale'] = False
        saved_at = ''
        _data = _sm.load_default('ETF')
        if _data is not None:
            cr       = _data.get('close_returns')
            op       = _data.get('original_prices')
            tm       = _data.get('ticker_map', {})
            saved_at = _data.get('saved_at', '')
        if cr is None:
            with _DL_LOCK:
                cr       = _DL_BUFFER.get('close_returns')
                op       = _DL_BUFFER.get('original_prices')
                tm       = _DL_BUFFER.get('ticker_map', {})
                saved_at = _DL_BUFFER.get('saved_at', '')
        if cr is not None:
            with _DL_LOCK:
                _DL_BUFFER.update({'close_returns': cr, 'original_prices': op,
                                   'ticker_map': tm, 'saved_at': saved_at})
            _write_user_json(cr, op, tm,
                             (_data or {}).get('valuta_map') or _DL_BUFFER.get('valuta_map'),
                             reset_state=True, tipo='default:ETF.xlsx')
            options  = [{'label': col, 'value': col} for col in cr.columns]
            # `_write_user_json` ha appena scritto current.json: il gettone è
            # ricostruibile anche qui.
            _tok = _ref_new(_u, cr, op)
            return (
                html.Div(f'✓ {len(options)} asset — ETF (default)',
                         style={'color': '#007755', 'font-size': '11px'}),
                options,
                _tok,
                _tok,
                [], tm, f"Aggiornati: {saved_at}" if saved_at else '', None,
                *_noup, no_update,
            )
        options, ticker_map = load_ticker_names_only()
        return (
            html.Div('⏳ Download dati in corso…',
                     style={'color': '#e67e22', 'font-size': '11px'}),
            options, None, None, [], ticker_map, '', None,
            *_noup, no_update,
        )

    elif triggered_id == 'upload-data' and contents is not None:
        try:
            _, content_string = contents.split(',')
            decoded  = base64.b64decode(content_string)
            done_ts  = _time.time()

            df        = _read_asset_excel(decoded)
            col_names = df.columns.tolist()

            is_price_file = False
            try:
                pd.to_datetime(df[col_names[0]], errors='raise')
                num_cols = df.drop(columns=[col_names[0]]).select_dtypes(include='number').columns.tolist()
                is_price_file = len(num_cols) >= 1
            except Exception:
                pass

            if is_price_file:
                df_prices = df.set_index(col_names[0])
                df_prices.index = pd.to_datetime(df_prices.index)
                df_prices = df_prices.select_dtypes(include='number').ffill().dropna(how='all')
                df_prices = _clean_prices(df_prices)
                close_returns = df_prices.pct_change(fill_method=None)
                options    = [{'label': c, 'value': c} for c in df_prices.columns]
                ticker_map = {c: c for c in df_prices.columns}
                saved_at   = datetime.now().strftime('%d/%m/%Y %H:%M')
                with _DL_LOCK:
                    _DL_BUFFER.update({
                        'date': datetime.now().strftime('%Y-%m-%d'),
                        'saved_at': saved_at,
                        'close_returns': close_returns,
                        'original_prices': df_prices,
                        'ticker_map': ticker_map,
                    })
                _write_user_json(close_returns, df_prices, ticker_map, reset_state=True)
                # Caricare un file da zero → file di lavoro Personale (persistito).
                _mark_personale()
                return (
                    html.Div(f'✓ {len(options)} asset — prezzi caricati dal file',
                             style={'color': '#007755', 'font-size': '11px'}),
                    options,
                    close_returns.to_json(date_format='iso', orient='split'),
                    df_prices.to_json(date_format='iso', orient='split'),
                    [], ticker_map, f"Caricati: {saved_at}", None,
                    *_noup, done_ts,
                )

            else:
                try:
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    _arch = _ROOT_DIR / 'archive' / _get_username()
                    _arch.mkdir(parents=True, exist_ok=True)
                    stem = Path(filename or 'upload').stem
                    copy_path = _arch / f'{stem}_{ts}.xlsx'
                    with open(copy_path, 'wb') as fout:
                        fout.write(decoded)
                    print(f"✓ File cliente archiviato: {copy_path}")
                except Exception as e:
                    print(f"⚠ Archiviazione file cliente fallita: {e}")

                # Colonne per intestazione (ticker, descrizione, valuta, pesi):
                # descrizione e valuta restano quelle scritte nel file.
                _, peso_col, peso_vals = _detect_ticker_and_weight_cols(df)
                righe, problemi_file = _leggi_lista_asset(df, esclusa=peso_col)
                if not righe:
                    raise ValueError('nel file non ci sono ticker da caricare')
                tickers     = [r[1] for r in righe]
                descrizione = [r[2] for r in righe]
                valuta      = [r[3] for r in righe]
                ticker_map  = dict(zip(descrizione, tickers))
                options     = [{'label': d, 'value': d} for d in descrizione]
                custom      = {'tickers': tickers, 'descr': descrizione, 'valuta': valuta}

                pesi_map = {}
                if peso_col is not None and peso_vals is not None:
                    for idx, _t, desc, _v in righe:
                        try:
                            if idx in peso_vals.index and float(peso_vals.loc[idx]) > 0:
                                pesi_map[desc] = float(peso_vals.loc[idx])
                        except Exception:
                            pass

                start_date = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
                _username  = _get_username()
                print(f"▶ Upload file ticker [{_username}]: {len(tickers)} asset da scaricare da {start_date}"
                      + (f', pesi P1 trovati: {len(pesi_map)}' if pesi_map else ''))
                threading.Thread(
                    target=_do_download_client,
                    args=(tickers, descrizione, valuta, start_date),
                    kwargs={'username': _username, 'pesi_p1': pesi_map,
                            'problemi_file': problemi_file},
                    daemon=True,
                ).start()
                scarti = (f' — ⚠ {len(problemi_file)} righe scartate (vedi Controllo asset)'
                          if problemi_file else '')

                return (
                    html.Div(f'⏳ Download avviato — {len(options)} asset da Yahoo Finance…{scarti}',
                             style={'color': '#e67e22', 'font-size': '11px'}),
                    options, None, None, [], ticker_map, '', custom,
                    False, 0, True, _MODAL_SHOWN, _FILL_LOADING,
                    f'Avvio — {len(tickers)} asset…', '', _STATUS_GREY,
                    done_ts,
                )

        except Exception as e:
            return (
                html.Div(f'Errore: {e}'), [], None, None, [], {}, '', None,
                *_noup, no_update,
            )

    raise PreventUpdate


# Clientside: appena upload-done-ts cambia (ogni upload completato),
# azzera upload-data.contents nel browser → il prossimo upload dello
# stesso file viene rilevato come nuovo (None → base64).
app.clientside_callback(
    """
    function(ts) {
        if (!ts) return window.dash_clientside.no_update;
        return null;
    }
    """,
    Output('upload-data', 'contents', allow_duplicate=True),
    Input('upload-done-ts', 'data'),
    prevent_initial_call=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Callback: renderizza contenuto Tab1 + mostra/nasconde tab SA
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('tab1-content',           'children'),
    Output('tab1-content',           'style'),
    Output('tab-sa-content',         'style'),
    Output('tab-frontiera-content',  'style'),
    Output('tab-rendimenti-content', 'style'),
    Output('tab-corr-content',       'style'),
    Output('tab-roll-content',       'style'),
    Input('main-tabs',       'value'),
    Input('asset-checklist', 'data'),
)
def render_tab1(active_tab, options_tickers):
    show = {'display': 'block'}
    hide = {'display': 'none'}
    if active_tab == 'tab-sa':
        return no_update, hide, show, hide, hide, hide, hide
    if active_tab == 'tab-frontiera':
        return no_update, hide, hide, show, hide, hide, hide
    if active_tab == 'tab-rendimenti':
        return no_update, hide, hide, hide, show, hide, hide
    if active_tab == 'tab-correlazioni':
        return no_update, hide, hide, hide, hide, show, hide
    if active_tab == 'tab-rolling':
        return no_update, hide, hide, hide, hide, hide, show
    return get_portfolio_analysis_tab(options_tickers), show, hide, hide, hide, hide, hide


# Parametri dell'Analisi condivisi con Rendimenti Storici (stessa origine, quindi stesso
# localStorage anche dentro l'iframe): Rendimenti li legge all'apertura.
app.clientside_callback(
    """function(bench, w, ma, filtro) {
        try {
            var p = {bench: bench, akr_w: w, akr_ma: ma, filtro: filtro};
            Object.keys(p).forEach(function(k) {
                if (p[k] !== null && p[k] !== undefined && p[k] !== '')
                    localStorage.setItem('par-' + k, JSON.stringify(p[k]));
            });
        } catch (e) {}
        return window.dash_clientside.no_update;
    }""",
    Output('pf-parametri-condivisi', 'data'),
    Input('benchmark-selector', 'value'),
    Input('ir-window-input', 'value'),
    Input('ak-ma-input', 'value'),
    Input('ir-filter-radio', 'value'),
)


# Riga in alto sul cellulare: sul tab Frontiera «Ricalcola Frontiera» e sul tab Rendimenti
# «Crea tabella» prendono il posto di Update.
app.clientside_callback(
    """function(tab) {
        var fr = tab === 'tab-frontiera';
        var r = document.getElementById('pf-ricalcola-cell');
        if (r) r.style.backgroundColor = '#0066cc';   // l'iframe riparte senza frontiera
        // ⚙ sul tab Analisi (menu «Descrizione dati tabella») e sul tab Frontiera (fe-info)
        var rd = tab === 'tab-rendimenti', sa = tab === 'tab-sa';
        var co = tab === 'tab-correlazioni', ro = tab === 'tab-rolling';
        var rc = document.getElementById('pf-roll-cmd');
        if (rc) rc.className = ro ? '' : 'pf-via';
        var info = fr || rd || sa || co || tab === 'tab-portfolio';
        var g = document.getElementById('pf-info-cell');
        if (g) g.setAttribute('data-tab', tab || '');
        var pop = document.getElementById('pf-info-pop');
        if (pop) pop.remove();
        // Style Analysis: i grafici disegnati a tab nascosto hanno misure sbagliate.
        if (sa || co || ro) setTimeout(function(){
            document.querySelectorAll('#tab-sa-content .js-plotly-plot, #tab-corr-content .js-plotly-plot, #tab-roll-content .js-plotly-plot').forEach(function(g){
                try { window.Plotly.Plots.resize(g); } catch (e) {}
            });
        }, 60);
        return [(fr || rd || sa || co || ro) ? 'nb-solo-cell nb-clicca pf-via' : 'nb-solo-cell nb-clicca',
                fr ? 'nb-solo-cell' : 'nb-solo-cell pf-via',
                info ? 'nb-solo-cell' : 'nb-solo-cell pf-via',
                rd ? 'nb-solo-cell' : 'nb-solo-cell pf-via',
                sa ? 'nb-solo-cell nb-clicca' : 'nb-solo-cell nb-clicca pf-via',
                co ? 'nb-solo-cell nb-clicca' : 'nb-solo-cell nb-clicca pf-via'];
    }""",
    Output('pf-update-cell', 'className'),
    Output('pf-ricalcola-cell', 'className'),
    Output('pf-info-cell', 'className'),
    Output('pf-crea-cell', 'className'),
    Output('pf-sa-cell', 'className'),
    Output('pf-corr-cell', 'className'),
    Input('main-tabs', 'value'),
)


# Carica/ricarica l'iframe (fresco, anti-cache) quando si apre il relativo tab
@app.callback(
    Output('iframe-frontiera',  'src'),
    Output('iframe-rendimenti', 'src'),
    Input('main-tabs', 'value'),
    prevent_initial_call=True,
)
def _load_tab_iframe(active_tab):
    ts = int(time.time() * 1000)
    if active_tab == 'tab-frontiera':
        return f'/frontiera/?embed=1&t={ts}', no_update
    if active_tab == 'tab-rendimenti':
        return no_update, f'/rendimenti/?embed=1&t={ts}'
    raise PreventUpdate


# ─────────────────────────────────────────────────────────────────────────────
# Callback: Matrice di Correlazione (heatmap rendimenti settimanali)
# Portato da ir_fe_14.py, adattato ai date-picker e store del portafoglio.
# ─────────────────────────────────────────────────────────────────────────────
_CORR_COLORSCALE = [
    [0.0, '#8B0000'], [0.25, '#d62728'], [0.375, '#e0e0e0'], [0.5, 'white'],
    [0.625, '#f0f0f0'], [0.85, '#ccffcc'], [0.9, '#2ca02c'], [1.0, '#006400'],
]


def _corr_heatmap_figure(corr_matrix, title_text):
    n = len(corr_matrix.columns)
    # Nomi accorciati sugli assi (il nome intero resta nel tooltip): con nomi lunghi
    # sul cellulare le celle restavano larghe pochi pixel.
    corto = lambda c: str(c) if len(str(c)) <= 16 else str(c)[:15] + '…'
    max_lbl = max((len(corto(c)) for c in corr_matrix.columns), default=6)
    tick_size = max(7, min(12, int(130 / max(n, 1))))
    l_margin = max(80, max_lbl * tick_size * 0.65)
    b_margin = max(80, max_lbl * tick_size * 0.65)
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values, x=[corto(c) for c in corr_matrix.columns],
        y=[corto(c) for c in corr_matrix.index],
        customdata=[[[r, c] for c in corr_matrix.columns] for r in corr_matrix.index],
        colorscale=_CORR_COLORSCALE, zmid=0, zmin=-1, zmax=1,
        text=np.round(corr_matrix.values, 2), texttemplate='%{text}',
        textfont={'size': max(8, min(16, int(180 / max(n, 1))))},
        showscale=False,   # i colori li spiega la legenda sotto il grafico
        hovertemplate='%{customdata[0]} vs %{customdata[1]}<br>Correlazione: %{z:.3f}<extra></extra>',
    ))
    fig.update_layout(
        xaxis=dict(side='bottom', tickangle=-45, tickfont=dict(size=tick_size), automargin=True),
        yaxis=dict(autorange='reversed', tickfont=dict(size=tick_size), automargin=True),
        margin=dict(l=int(l_margin), b=int(b_margin), t=12, r=20), autosize=True,
        paper_bgcolor='white',
    )
    return fig


# Costruisce la griglia asset (colonne MT/ML) e popola il benchmark, quando
# cambiano i dati caricati. MT pre-spuntati = SELEZIONE CONDIVISA (campo `checked`
# di current.json) → coerente con tutte le altre tab. ML inizialmente vuoti.
@app.callback(
    Output('corr-asset-grid',         'children'),
    Output('benchmark-selector-corr', 'options'),
    Output('benchmark-selector-corr', 'value'),
    Input('stock-data',               'data'),
    State('benchmark-selector-corr',  'value'),
    prevent_initial_call=True,
)
def build_corr_grid(stock_data, bench_attuale):
    df = _get_df(stock_data)
    if df is None or df.empty:
        return ([html.Div('(carica i dati per popolare)',
                          style={'font-size': '10px', 'color': '#aaa', 'font-style': 'italic',
                                 'text-align': 'center', 'padding': '10px 4px'})], [], None)
    assets = list(df.columns)
    ns = _read_user_json(_get_username())
    mt_default = {a for a in assets if ns.get(a, {}).get('checked')}

    def _chk(kind, asset, checked, color):
        return html.Div(
            dcc.Checklist(id={'type': kind, 'index': asset},
                          options=[{'label': '', 'value': asset}],
                          value=[asset] if checked else [],
                          inputStyle={'cursor': 'pointer', 'accentColor': color, 'margin': '0'},
                          style={'display': 'flex', 'justifyContent': 'center'}),
            style={'width': '34px', 'display': 'flex', 'justifyContent': 'center', 'alignItems': 'center'})

    rows = []
    for i, a in enumerate(assets):
        rows.append(html.Div([
            html.Div(html.Span(a, **{'data-tooltip': a},
                               style={'overflow': 'hidden', 'whiteSpace': 'nowrap',
                                      'textOverflow': 'ellipsis', 'maxWidth': '100%',
                                      **NOME_ASSET, 'color': '#1a3a5c'}),
                     style={'flex': '1', 'overflow': 'hidden', 'paddingRight': '4px', 'minWidth': '0'}),
            _chk('corr-mt', a, a in mt_default, '#1a3a5c'),
            _chk('corr-ml', a, False, '#e6550d'),
        ], style={'display': 'flex', 'align-items': 'center', 'gap': '4px',
                  'padding': '2px', 'borderBottom': '1px dotted #eee',
                  'background': 'white' if i % 2 == 0 else '#fafcff'}))
    return rows, [{'label': a, 'value': a} for a in assets], _corr_bench_predefinito(assets, bench_attuale)


def _corr_bench_predefinito(assets, attuale=None):
    """Benchmark del file, come in Analisi Portafoglio (_PF_BENCH_PREDEFINITI)."""
    if attuale in assets:
        return attuale
    for nome in _PF_BENCH_PREDEFINITI:
        for a in assets:
            if str(a).startswith(nome):
                return a
    return assets[0] if assets else None


# Finestra Temporale condivisa (sessions/<u>/finestra.json) con Analisi, Frontiera e
# Style Analysis: si rilegge a ogni apertura del tab e a ogni dato nuovo.
@app.callback(
    Output('dr-start-corr', 'date'),
    Output('dr-end-corr',   'date'),
    Input('stock-data',     'data'),
    Input('main-tabs',      'value'),
    prevent_initial_call=False,
)
def corr_date_condivise(stock_data, tab):
    if callback_context.triggered_id == 'main-tabs' and tab != 'tab-correlazioni':
        raise PreventUpdate
    df = _get_df(stock_data) if stock_data else None
    if df is None or df.empty:
        raise PreventUpdate
    return dc.finestra_iniziale(df.index.min(), df.index.max())


@app.callback(
    Output('corr-calculated', 'data', allow_duplicate=True),
    Input('dr-start-corr',    'date'),
    Input('dr-end-corr',      'date'),
    State('stock-data',       'data'),
    prevent_initial_call=True,
)
def corr_salva_finestra(da, a, stock_data):
    if da and a:
        df = _get_df(stock_data) if stock_data else None
        dc.scrivi_finestra(da, a, dmax=df.index.max() if df is not None and not df.empty else None)
    return no_update


# Pulsanti seleziona/deseleziona tutti (toggle) per colonna MT e ML
@app.callback(
    Output({'type': 'corr-mt', 'index': ALL}, 'value'),
    Input('corr-mt-all', 'n_clicks'),
    State({'type': 'corr-mt', 'index': ALL}, 'value'),
    State({'type': 'corr-mt', 'index': ALL}, 'id'),
    prevent_initial_call=True,
)
def corr_mt_all(n, vals, ids):
    if not n:
        raise PreventUpdate
    any_unchecked = any(not v for v in (vals or []))
    return [[i['index']] if any_unchecked else [] for i in ids]


@app.callback(
    Output({'type': 'corr-ml', 'index': ALL}, 'value'),
    Input('corr-ml-all', 'n_clicks'),
    State({'type': 'corr-ml', 'index': ALL}, 'value'),
    State({'type': 'corr-ml', 'index': ALL}, 'id'),
    prevent_initial_call=True,
)
def corr_ml_all(n, vals, ids):
    if not n:
        raise PreventUpdate
    any_unchecked = any(not v for v in (vals or []))
    return [[i['index']] if any_unchecked else [] for i in ids]


# La spunta MT è la SELEZIONE CONDIVISA: scrivila nel campo `checked` di
# current.json (fonte unica) + aggiorna lo store globale, così è coerente con
# tutte le altre tab e persiste nella dashboard temporanea / file personale.
@app.callback(
    Output('global-assets-selected', 'data', allow_duplicate=True),
    Input({'type': 'corr-mt', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def corr_mt_to_checked(mt_vals):
    sel = [v[0] for v in (mt_vals or []) if v]
    _update_user_json(checked=sel)
    return sel


# All'apertura del tab Correlazioni allinea le spunte MT alla selezione condivisa
# (campo `checked`), SENZA ricostruire la griglia → le spunte ML restano intatte.
@app.callback(
    Output({'type': 'corr-mt', 'index': ALL}, 'value', allow_duplicate=True),
    Input('main-tabs', 'value'),
    State({'type': 'corr-mt', 'index': ALL}, 'id'),
    prevent_initial_call=True,
)
def sync_mt_on_open(active_tab, ids):
    if active_tab != 'tab-correlazioni' or not ids:
        raise PreventUpdate
    ns = _read_user_json(_get_username())
    return [[i['index']] if ns.get(i['index'], {}).get('checked') else [] for i in ids]


@app.callback(
    Output('correlation-heatmap',     'figure'),
    Output('date-values-correlation',  'children'),
    Output('corr-filter-info',         'children'),
    Output('corr-calculated',          'data'),
    Output('correlation-heatmap',     'style'),
    Input('corr-aggiorna-btn',         'n_clicks'),
    State({'type': 'corr-mt', 'index': ALL}, 'value'),
    State('benchmark-selector-corr',   'value'),
    State('dr-start-corr',             'date'),
    State('dr-end-corr',               'date'),
    State('correlation-window-input',  'value'),
    State('stock-data',                'data'),
    prevent_initial_call=True,
)
def update_correlation_matrix(_n, mt_vals, benchmark_sel, date_start, date_end, corr_window,
                              stock_data):
    _r = update_correlation_matrix_impl(mt_vals, benchmark_sel, stock_data,
                                        date_start, date_end, corr_window)
    n = len([v for v in (mt_vals or []) if v])
    # Altezza secondo il numero di asset: con 30 asset 420 px li schiacciava.
    alto = max(420, min(1000, 140 + 30 * n))
    alto_cell = max(360, min(800, 150 + 24 * n))
    return (*_r, {'--sa-h': f'{alto}px', '--sa-hc': f'{alto_cell}px'})


def update_correlation_matrix_impl(mt_vals, benchmark_sel, stock_data,
                                   date_start, date_end, corr_window):
    def _empty(msg):
        f = go.Figure().add_annotation(text=msg, xref='paper', yref='paper',
                                       x=0.5, y=0.5, showarrow=False, font=dict(size=16, color='#888'))
        f.update_layout(paper_bgcolor='white', margin=dict(l=20, r=20, t=20, b=20))
        return f

    close_returns = _get_df(stock_data)
    if close_returns is None or close_returns.empty:
        return _empty('Nessun dato disponibile'), 'Nessun dato', '', no_update

    # Asset spuntati nella colonna MT (la spunta determina il calcolo)
    mt_sel = [v[0] for v in (mt_vals or []) if v]
    cols   = [c for c in mt_sel if c in close_returns.columns]
    if len(cols) < 2:
        return _empty('Spunta almeno 2 asset nella colonna MT'), '', 'Seleziona ≥2 asset (MT)', no_update

    # Filtro date (DatePickerSingle → stringhe 'YYYY-MM-DD')
    try:
        filtered_df = close_returns.loc[pd.to_datetime(date_start):pd.to_datetime(date_end)] \
                      if (date_start and date_end) else close_returns
    except Exception:
        filtered_df = close_returns
    if filtered_df.empty:
        filtered_df = close_returns
    start_date = filtered_df.index[0]  if not filtered_df.empty else pd.Timestamp.now()
    end_date   = filtered_df.index[-1] if not filtered_df.empty else pd.Timestamp.now()

    filtered_df = filtered_df[cols]
    filter_info = f'{len(cols)} asset selezionati (MT)'

    if corr_window and corr_window > 0:
        filtered_df = filtered_df.tail(corr_window)

    if filtered_df.empty or filtered_df.shape[1] < 2:
        return _empty('Dati insufficienti nel range selezionato'), 'Dati insufficienti', filter_info, no_update

    # Rendimenti settimanali: neutralizza lo sfasamento degli orari di chiusura
    weekly_df   = filtered_df.resample('W').apply(lambda x: (1 + x).prod() - 1).dropna()
    corr_matrix = weekly_df.corr()
    n_weeks     = len(weekly_df)

    # Il titolo sta sopra il grafico (dentro si sovrapponeva al menu di Plotly).
    title_text = (f'Ultimi {min(corr_window, len(filtered_df))} giorni → {n_weeks} settimane'
                  if corr_window and corr_window > 0 else f'{n_weeks} settimane')
    title_text += (f" · dal {filtered_df.index[0].strftime('%d/%m/%Y')}"
                   f" al {filtered_df.index[-1].strftime('%d/%m/%Y')}")

    if benchmark_sel and benchmark_sel in corr_matrix.columns:
        order = corr_matrix[benchmark_sel].abs().sort_values(ascending=False).index.tolist()
        corr_matrix = corr_matrix.loc[order, order]
        title_text += f' · ordinata per correlazione con {benchmark_sel}'

    fig = _corr_heatmap_figure(corr_matrix, title_text)
    date_message = title_text
    return fig, date_message, filter_info, True


@app.callback(
    Output('rolling-corr-chart',      'figure'),
    Output('corr-roll-info',          'children'),
    Input('corr-aggiorna-btn',        'n_clicks'),
    State({'type': 'corr-ml', 'index': ALL}, 'value'),
    State('benchmark-selector-corr',  'value'),
    State('dr-start-corr',            'date'),
    State('dr-end-corr',              'date'),
    State('correlation-window-input', 'value'),
    State('stock-data',               'data'),
    prevent_initial_call=True,
)
def update_rolling_corr(_n, ml_vals, benchmark, date_start, date_end, window, stock_data):
    fig = update_rolling_corr_impl(ml_vals, benchmark, stock_data, date_start, date_end, window)
    info = fig.layout.meta if isinstance(fig.layout.meta, str) else ''
    return fig, info


def update_rolling_corr_impl(ml_vals, benchmark, stock_data, date_start, date_end, window):
    def _empty(msg=''):
        f = go.Figure()
        if msg:
            f.add_annotation(text=msg, xref='paper', yref='paper', x=0.5, y=0.5,
                             showarrow=False, font=dict(size=13, color='#888'))
        f.update_layout(paper_bgcolor='#fafafa', plot_bgcolor='#fafafa',
                        margin=dict(l=40, r=20, t=30, b=40))
        return f

    # Asset spuntati nella colonna ML (la spunta determina il rolling)
    selected_assets = [v[0] for v in (ml_vals or []) if v]
    if not selected_assets or not benchmark:
        return _empty('Spunta gli asset (colonna ML) e scegli un benchmark per la correlazione rolling')
    df = _get_df(stock_data)
    if df is None or df.empty:
        return _empty('Nessun dato disponibile')
    try:
        if date_start and date_end:
            df = df.loc[pd.to_datetime(date_start):pd.to_datetime(date_end)]
    except Exception:
        pass
    if benchmark not in df.columns:
        return _empty(f'Benchmark "{benchmark}" non trovato nel dataset')
    assets_to_plot = [a for a in selected_assets if a in df.columns and a != benchmark]
    if not assets_to_plot or df.empty:
        return _empty('Nessun asset valido selezionato')

    roll_window_days  = max(int(window or 60), 10)
    roll_window_weeks = max(roll_window_days // 5, 4)
    all_cols  = list(set(assets_to_plot + [benchmark]))
    df_weekly = (df[all_cols].dropna().resample('W')
                 .apply(lambda x: (1 + x).prod() - 1).dropna())
    if df_weekly.empty or len(df_weekly) < roll_window_weeks:
        return _empty('Dati insufficienti per la finestra rolling selezionata')

    fig = go.Figure()
    palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
               '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    all_y = []
    for i, asset in enumerate(assets_to_plot):
        rolling_corr = (df_weekly[asset].rolling(roll_window_weeks)
                        .corr(df_weekly[benchmark]).dropna())
        all_y.extend(rolling_corr.values.tolist())
        fig.add_trace(go.Scatter(
            x=rolling_corr.index, y=rolling_corr.values, mode='lines',
            name=asset,
            line=dict(color=palette[i % len(palette)], width=1.8),
            hovertemplate=f'{asset} vs {benchmark}: %{{y:.3f}}<extra></extra>'))

    if all_y:
        y_min, y_max = min(all_y), max(all_y)
        margin = max((y_max - y_min) * 0.08, 0.05)
        y_range = [y_min - margin, y_max + margin]
    else:
        y_min, y_max, y_range = -1.0, 1.0, [-1.05, 1.05]
    fig.add_hline(y=0, line_dash='dash', line_color='#999', line_width=1)
    if y_max >= 0.7:
        fig.add_hline(y=0.7, line_dash='dot', line_color='#2ca02c', line_width=1,
                      annotation_text='0.70', annotation_position='right')
    if y_min <= -0.5:
        fig.add_hline(y=-0.5, line_dash='dot', line_color='#d62728', line_width=1,
                      annotation_text='-0.50', annotation_position='right')
    # Niente titolo dentro il grafico (copriva il menu di Plotly): lo scrive
    # update_rolling_corr sopra il grafico, da layout.meta. Legenda in cima.
    fig.update_layout(
        meta=(f'Contro {benchmark} · finestra di {roll_window_weeks} settimane '
              f'({roll_window_days} giorni) · rendimenti settimanali'),
        yaxis_title='Correlazione', yaxis=dict(range=y_range, zeroline=False),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0,
                    font=dict(size=11)),
        margin=dict(l=50, r=20, t=40, b=30), hovermode='x unified',
        paper_bgcolor='white', plot_bgcolor='#f9f9f9')
    fig.update_xaxes(automargin=True)
    _applica_nascosti(fig, 'rolling-corr-chart')
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Analisi Rolling — calcoli (matematica portata da IR_FE_14.py tab-8)
# ─────────────────────────────────────────────────────────────────────────────
def _roll_giorni_cal(anni):
    """Giorni di calendario di una finestra espressa in anni."""
    return max(7, int(round(anni * 365.25)))


def _roll_cum(prezzi, anni):
    """Rendimento su una finestra di N anni di CALENDARIO.

    Non si contano 252 righe all'indietro: su Yahoo lo storico di parecchi ETF
    europei ha giorni mancanti (IWMO.MI ha 165 quotazioni nel 2015 e 170 nel
    2016, contro le 252 di QQQ), e contando le righe la finestra "3 anni"
    risaliva fino a 3,46 anni per un titolo e a 3,01 per l'altro: i due
    rendimenti coprivano periodi diversi e la loro differenza non voleva dire
    niente. Qui si confronta il prezzo di oggi con quello dell'ultimo giorno
    utile esattamente N anni fa, uguale per tutti i mercati.
    """
    gg = _roll_giorni_cal(anni)
    prima = prezzi.reindex(prezzi.index - pd.Timedelta(days=gg), method='ffill')
    prima.index = prezzi.index
    r = prezzi / prima - 1
    # Finche' non c'e' N anni di storico il confronto cadrebbe sul primo prezzo
    # disponibile, cioe' su una finestra piu' corta di quella chiesta: si scarta.
    return r.where(prezzi.index >= prezzi.index[0] + pd.Timedelta(days=gg))


def _roll_vol(rendimenti, anni):
    """Volatilità rolling annualizzata, sulla stessa finestra di calendario."""
    minimi = max(2, int(round(anni * _ROLL_GG_ANNO)) // 2)
    return (rendimenti.rolling(f'{_roll_giorni_cal(anni)}D', min_periods=minimi)
            .std() * np.sqrt(_ROLL_GG_ANNO))


def _roll_dd(prezzi, anni):
    """Drawdown rolling: quanto si è sotto al massimo della finestra mobile."""
    massimo = prezzi.rolling(f'{_roll_giorni_cal(anni)}D', min_periods=1).max()
    return (prezzi - massimo) / massimo


# Valuta secondo Yahoo e centesimi: la stessa logica dei download del Portafoglio.
_roll_valuta       = dc.valuta_yahoo
_roll_valuta_piena = dc.valuta_piena


def _roll_scarica(tickers, data_inizio, valute_scelte=None):
    """Prezzi giornalieri in EUR per i ticker chiesti, da `data_inizio` a oggi.

    `valute_scelte` è {ticker: codice} e vince su Yahoo; dove manca (o è vuoto)
    la valuta la si chiede a Yahoo.

    Restituisce (prezzi: {ticker: Series}, info: {ticker: dict}, errori: [str]),
    dove ogni `info` racconta com'è andata la conversione: valuta di partenza,
    da dove arriva quel dato, cambio usato, riuscita sì/no. Serve a mostrarlo in
    pagina: un asset rimasto nella sua moneta falserebbe tutti i confronti e
    senza quella riga non se ne accorgerebbe nessuno.

    Come nel resto del sito tutto viene riportato in EUR e la chiamata di rete
    sta in un thread con timeout: senza, una risposta che non arriva mai
    lascerebbe la pagina a girare all'infinito.
    """
    prezzi, info, errori = {}, {}, []
    valute_scelte = valute_scelte or {}

    for t in tickers:
        scelta = (valute_scelte.get(t) or '').strip()
        if scelta:
            grezza, origine = scelta, 'scelta'
        else:
            grezza = _roll_valuta(t)
            origine = 'Yahoo' if grezza else 'ignota'
            if not grezza:
                grezza = 'EUR'
                errori.append(f"{t}: Yahoo non dice la valuta, trattato come EUR "
                              f"— indicala a mano se non lo è")
        piena, divisore = _roll_valuta_piena(grezza)
        if dc.e_cambio(t):
            # Un tasso di cambio e' gia' un rapporto fra due monete: niente conversione.
            piena, divisore = 'EUR', 1.0
        info[t] = {'grezza': grezza, 'valuta': piena, 'origine': origine,
                   'divisore': divisore, 'convertita': False,
                   'cambio': None if piena == 'EUR' else f'EUR{piena}=X'}

    serve_fx = sorted({d['cambio'] for d in info.values() if d['cambio']})
    simboli  = list(tickers) + serve_fx

    risposta = [None]

    def _scarica():
        try:
            risposta[0] = yf.download(simboli, start=data_inizio, group_by='ticker',
                                      auto_adjust=True, progress=False)
        except Exception as e:
            errori.append(f"Yahoo non ha risposto: {e}")

    th = threading.Thread(target=_scarica, daemon=True)
    th.start()
    th.join(timeout=90)
    if th.is_alive():
        return {}, info, ["Yahoo non ha risposto entro 90 secondi — riprova."]

    raw = risposta[0]
    if raw is None or raw.empty:
        return {}, info, errori or ["Yahoo non ha restituito nessun dato."]

    def _colonna(simbolo):
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                return raw[(simbolo, 'Close')].dropna()
            return raw['Close'].dropna()
        except Exception:
            return None

    fx = {}
    for simbolo in serve_fx:
        s = _colonna(simbolo)
        if s is not None and not s.empty:
            fx[simbolo] = s

    for t in tickers:
        s = _colonna(t)
        if s is None or s.empty:
            errori.append(f"{t}: nessun dato su Yahoo Finance (ticker sbagliato?)")
            continue
        d = info[t]
        # Prima i centesimi (penny, agorot, cent) e poi il cambio sulla valuta piena.
        if d['divisore'] != 1.0:
            s = s / d['divisore']
        if d['cambio'] is None:
            d['convertita'] = True                      # già in euro, niente da fare
        elif d['cambio'] in fx:
            s = s / fx[d['cambio']].reindex(s.index).ffill()
            d['convertita'] = True
        else:
            errori.append(f"{t}: cambio {d['cambio']} non disponibile, "
                          f"serie lasciata in {d['valuta']}")
        # Ordinato: le finestre di calendario e le rolling a tempo lo pretendono.
        s = s.dropna().sort_index()
        if s.empty:
            errori.append(f"{t}: serie vuota dopo la conversione in EUR")
            continue
        prezzi[t] = s

    return prezzi, info, errori


def _roll_valuta_testo(d):
    """Come e' stato riportato in euro un asset, in breve: 'USD → EUR'."""
    if not d:
        return '—'
    if d['cambio'] is None and d['divisore'] == 1.0:
        return 'EUR'
    if not d['convertita']:
        return f"{d['grezza']} (non convertita)"
    return f"{d['grezza']} → EUR"


def _roll_riga_valute(info, nomi):
    """Un riquadro per asset con la valuta di partenza e il cambio applicato.

    Il grafico mostra solo numeri gia' convertiti: senza questa riga non si
    saprebbe se un confronto e' fra due serie in euro o fra una in euro e una
    rimasta in dollari, che e' un confronto senza senso.
    """
    base = {'font-size': '10px', 'padding': '2px 7px', 'border-radius': '10px',
            'border': '1px solid', 'white-space': 'nowrap'}
    riquadri = []
    for t in nomi:
        d = info.get(t)
        if not d:
            continue
        if not d.get('convertita'):
            testo = f"{t}: {d['grezza']} — NON convertita"
            stile = {**base, 'color': '#b71c1c', 'border-color': '#e6a2a2',
                     'background-color': '#fdecec', 'font-weight': '700'}
        elif d['cambio'] is None and d['divisore'] == 1.0:
            testo = f"{t}: EUR"
            stile = {**base, 'color': '#555', 'border-color': '#ddd',
                     'background-color': '#f6f6f6'}
        else:
            cambio = f" ÷ {d['cambio']}" if d['cambio'] else ''
            cent   = ' ÷ 100' if d['divisore'] != 1.0 else ''
            testo  = f"{t}: {d['grezza']} → EUR{cent}{cambio}"
            stile  = {**base, 'color': '#1b5e20', 'border-color': '#bcd9bd',
                      'background-color': '#f0f7f0'}
        if d.get('origine') == 'scelta':
            testo += ' (impostata)'
        riquadri.append(html.Span(testo, style=stile))
    if not riquadri:
        return None
    return html.Div(
        [html.Span('Valute: ', style={'font-size': '10px', 'color': '#888',
                                      'font-weight': 'bold'})] + riquadri,
        style={'display': 'flex', 'flex-wrap': 'wrap', 'gap': '6px',
               'align-items': 'center', 'margin-top': '3px'})


def _roll_etichetta(anni):
    return f"{anni:g} anno" if anni == 1 else f"{anni:g} anni"


_ROLL_N_ASSET = 4   # asset da confrontare col benchmark


_ROLL_YF = 'yf:'      # prefisso del valore di una tendina per un ticker Yahoo
_ROLL_TENDINE = ['roll-bm-scelta'] + [f'roll-asset-{i}' for i in range(1, _ROLL_N_ASSET + 1)]


def _roll_nome(valore):
    """Nome mostrato: l'asset del file così com'è, il ticker Yahoo senza prefisso."""
    return valore[len(_ROLL_YF):] if valore and valore.startswith(_ROLL_YF) else valore


def _roll_registra_ricerca(id_):
    @app.callback(
        Output(id_, 'options'),
        Output(id_, 'value'),
        Input('stock-data', 'data'),
        Input(id_, 'search_value'),
        State(id_, 'value'),
        State(id_, 'options'),
    )
    def _roll_opzioni_ricerca(stock_data, cerca, valore, attuali):
        """Opzioni = asset del file + la voce Yahoo per il testo scritto (e per il
        ticker Yahoo già scelto, altrimenti la tendina non saprebbe cosa mostrare).
        Valore (solo al cambio dei dati, nello stesso callback: separati, il valore
        arrivava prima delle opzioni e la tendina lo scartava): si parte dal solo
        benchmark predefinito, gli asset da confrontare restano vuoti; un ticker
        Yahoo scelto resta, un asset che non sta più nel file si toglie."""
        da_ricerca = callback_context.triggered_id == id_
        if da_ricerca and not cerca and attuali:
            raise PreventUpdate
        df = _get_df(stock_data) if stock_data else None
        assets = list(df.columns) if df is not None and not df.empty else []
        if not da_ricerca:
            if valore and not valore.startswith(_ROLL_YF) and valore not in assets:
                valore = None
            if id_ == 'roll-bm-scelta' and assets and not (valore and valore.startswith(_ROLL_YF)):
                valore = _corr_bench_predefinito(assets, valore)
        opz = [{'label': a, 'value': a} for a in assets]
        # Titoli di Yahoo per il testo scritto (nome, ticker o ISIN), più il ticker
        # Yahoo già scelto: altrimenti la tendina non saprebbe cosa mostrare.
        extra = ricerca_yahoo.opzioni(
            cerca, valore if valore and valore.startswith(_ROLL_YF) else None,
            attuali, prefisso=_ROLL_YF)
        return extra + opz, (no_update if da_ricerca else valore)
    return _roll_opzioni_ricerca


for _id in _ROLL_TENDINE:
    _roll_registra_ricerca(_id)


# Finestra Temporale condivisa con gli altri tab (sessions/<u>/finestra.json).
@app.callback(
    Output('dr-start-roll', 'date'),
    Output('dr-end-roll',   'date'),
    Input('stock-data',     'data'),
    Input('main-tabs',      'value'),
    prevent_initial_call=False,
)
def roll_date_condivise(stock_data, tab):
    if callback_context.triggered_id == 'main-tabs' and tab != 'tab-rolling':
        raise PreventUpdate
    df = _get_df(stock_data) if stock_data else None
    if df is None or df.empty:
        raise PreventUpdate
    return dc.finestra_iniziale(df.index.min(), df.index.max())


@app.callback(
    Output('corr-calculated', 'data', allow_duplicate=True),
    Input('dr-start-roll',    'date'),
    Input('dr-end-roll',      'date'),
    State('stock-data',       'data'),
    prevent_initial_call=True,
)
def roll_salva_finestra(da, a, stock_data):
    if da and a:
        df = _get_df(stock_data) if stock_data else None
        dc.scrivi_finestra(da, a, dmax=df.index.max() if df is not None and not df.empty else None)
    return no_update


def _roll_prezzi_file(df, nomi):
    """Indice di prezzo (base 1) dai rendimenti in euro del file. Gli zeri in testa
    (giorni prima che l'asset esistesse) si tolgono, sennò le prime finestre
    risulterebbero piatte invece che vuote."""
    out = {}
    for t in nomi:
        if t not in df.columns:
            continue
        r = df[t].dropna()
        nz = r.to_numpy().nonzero()[0]
        if not len(nz):
            continue
        r = r.iloc[nz[0]:]
        out[t] = (1 + r).cumprod()
    return out


@app.callback(
    Output('roll-chart-returns', 'figure'),
    Output('roll-chart-diff',    'figure'),
    Output('roll-chart-summary', 'figure'),
    Output('roll-stats-table',   'children'),
    Output('roll-status',        'children'),
    Output('roll-chart-returns', 'style'),
    Output('roll-chart-diff',    'style'),
    Output('roll-chart-summary', 'style'),
    Output('roll-avviso',        'children'),
    Input('roll-calc-button',    'n_clicks'),
    State('roll-bm-scelta',      'value'),
    *[State(f'roll-asset-{i}', 'value') for i in range(1, _ROLL_N_ASSET + 1)],
    State('roll-windows-check',  'value'),
    State('roll-custom-anni',    'value'),
    State('dr-start-roll',       'date'),
    State('dr-end-roll',         'date'),
    State('stock-data',          'data'),
    prevent_initial_call=True,
)
def calcola_rolling(*args):
    """Con responsive=True Dash ignora layout.height: l'altezza va nello style."""
    out = _calcola_rolling(*args)
    stili = [{'width': '100%', 'height': f"{(f.layout.height or 450)}px"} for f in out[:3]]
    avviso = out[5] if len(out) > 5 else out[4]     # errori di scelta: visibili anche fuori dal ⚙
    return (*out[:5], *stili, avviso)


def _calcola_rolling(n_clicks, bm, a1, a2, a3, a4, finestre_spuntate, anni_liberi,
                     dr_start, dr_end, stock_data):
    if not n_clicks:
        raise PreventUpdate
    confronti = []
    for x in (a1, a2, a3, a4):
        if x and x != bm and x not in confronti and _roll_nome(x) != _roll_nome(bm):
            confronti.append(x)
    if not bm or not confronti:
        msg = _roll_vuoto('Scegli il benchmark e almeno un asset da confrontare.', '#c0392b')
        return msg, msg, msg, None, '⚠ Scegli il benchmark e almeno un asset.'

    # ── Finestre richieste ────────────────────────────────────────────────
    anni = sorted({float(a) for a in (finestre_spuntate or [])})
    if anni_liberi and float(anni_liberi) > 0:
        anni = sorted(set(anni) | {round(float(anni_liberi), 2)})
    if not anni:
        msg = _roll_vuoto('Spunta almeno una finestra rolling.', '#c0392b')
        return msg, msg, msg, None, '⚠ Nessuna finestra rolling selezionata.'

    # ── Date ──────────────────────────────────────────────────────────────
    try:
        d_ini = pd.to_datetime(dr_start)
        d_fin = pd.to_datetime(dr_end)
    except Exception:
        d_ini, d_fin = None, None
    if d_ini is None or d_fin is None or d_ini >= d_fin:
        msg = _roll_vuoto('Finestra temporale non valida.', '#c0392b')
        return msg, msg, msg, None, '⚠ Controlla le date.'

    # Asset del file: indice di prezzo dai rendimenti in EUR. Ticker Yahoo: scaricati
    # anche PRIMA della data iniziale (una finestra di N anni ha il primo valore
    # dopo N anni), riportati in EUR e trattati come i dati del file (rendimenti
    # limitati a ±50% al giorno). Poi tutte le serie si tagliano al periodo comune.
    t0 = time.time()
    df = _get_df(stock_data) if stock_data else None
    if df is None or df.empty:
        msg = _roll_vuoto('Nessun dato: carica un file.', '#c0392b')
        return msg, msg, msg, None, '⚠ Nessun dato.', '⚠ Nessun dato: carica un file.'
    scelti = [bm] + confronti
    dal_file = [v for v in scelti if not v.startswith(_ROLL_YF)]
    da_yahoo = [_roll_nome(v) for v in scelti if v.startswith(_ROLL_YF)]
    grezzi = {_roll_nome(k): v for k, v in _roll_prezzi_file(df, dal_file).items()}
    info_val, errori = {}, []
    for t in grezzi:
        info_val[t] = {'grezza': 'EUR', 'valuta': 'EUR', 'origine': 'file', 'divisore': 1.0,
                       'convertita': True, 'cambio': None}
    if da_yahoo:
        inizio = (d_ini - pd.DateOffset(years=int(np.ceil(max(anni))), days=45)).strftime('%Y-%m-%d')
        p_yf, i_yf, e_yf = _roll_scarica(da_yahoo, inizio)
        # Un ticker che Yahoo non conosce: basta «nessun dato», non anche la valuta.
        errori += [e for e in e_yf
                   if not any(e.startswith(f'{t}: Yahoo non dice') for t in da_yahoo if t not in p_yf)]
        info_val.update({t: d for t, d in i_yf.items() if t in p_yf})
        for t, p in p_yf.items():
            r = p.pct_change().clip(-_MAX_DAILY_RET, _MAX_DAILY_RET).dropna()
            if len(r):
                grezzi[t] = (1 + r).cumprod()
    if not any(i.get('origine') != 'file' for i in info_val.values()):
        info_val = None           # solo dati del file: niente colonna Valuta
    bm = _roll_nome(bm)
    confronti = [_roll_nome(v) for v in confronti]

    # Periodo comune: dal primo giorno in cui ci sono tutte le serie all'ultimo in cui
    # ci sono tutte. Calendari diversi (borse italiane e USA) si allineano col prezzo
    # dell'ultimo giorno disponibile, solo dentro la vita di ogni serie.
    prezzi, avviso = {}, []
    if bm in grezzi:
        validi = {t: grezzi[t] for t in [bm] + confronti if t in grezzi}
        inizio_c = max(p.index[0] for p in validi.values())
        fine_c = min(p.index[-1] for p in validi.values())
        chi_ini = max(validi, key=lambda t: validi[t].index[0])
        chi_fin = min(validi, key=lambda t: validi[t].index[-1])
        if inizio_c < fine_c:
            tab = pd.concat(validi, axis=1).sort_index().ffill().loc[inizio_c:fine_c]
            for t in validi:
                prezzi[t] = tab[t] / tab[t].iloc[0]
            limite = (f" (fermo a {chi_fin})"
                      if fine_c < max(p.index[-1] for p in validi.values()) - pd.Timedelta(days=5) else '')
            avviso.append(f"Periodo comune a tutte le serie: dal {inizio_c:%d/%m/%Y} (inizio di "
                          f"{chi_ini}) al {fine_c:%d/%m/%Y}{limite}.")
        else:
            errori.append('le serie scelte non hanno giorni in comune')
    durata = time.time() - t0
    if errori:
        avviso.append('⚠ ' + ' · '.join(errori[:4]))
    avviso = html.Div([html.Div(x) for x in avviso]) if avviso else None
    if bm not in prezzi:
        msg = _roll_vuoto(f"Benchmark '{bm}' senza dati.", '#c0392b')
        return msg, msg, msg, None, f'⚠ {bm} senza dati', avviso
    serie = [t for t in confronti if t in prezzi]
    if not serie:
        msg = _roll_vuoto('Nessun asset di confronto con dati.', '#c0392b')
        return msg, msg, msg, None, '⚠ nessun confronto valido', avviso

    nomi   = [bm] + serie
    colore = {t: _ROLL_COLORI[i % len(_ROLL_COLORI)] for i, t in enumerate(nomi)}

    # ── Serie rolling, una per finestra ───────────────────────────────────
    rendimenti = {t: prezzi[t].pct_change().clip(-_MAX_DAILY_RET, _MAX_DAILY_RET)
                  for t in nomi}
    troppo_corti = []
    cum, vol, ddn = {}, {}, {}
    for a in anni:
        for t in nomi:
            c = _roll_cum(prezzi[t], a).loc[d_ini:d_fin].dropna()
            cum[(a, t)] = c
            vol[(a, t)] = _roll_vol(rendimenti[t], a).loc[d_ini:d_fin].dropna()
            ddn[(a, t)] = _roll_dd(prezzi[t], a).loc[d_ini:d_fin].dropna()
            if c.empty:
                troppo_corti.append(f"{t} @ {_roll_etichetta(a)}")

    # ── Grafico 1: rendimenti rolling a confronto ─────────────────────────
    fig_ret = make_subplots(
        rows=len(anni), cols=1, shared_xaxes=False, vertical_spacing=0.08,
        subplot_titles=[f'Rendimento rolling {_roll_etichetta(a)}' for a in anni])
    for r, a in enumerate(anni, start=1):
        for t in nomi:
            s = cum[(a, t)]
            if s.empty:
                continue
            fig_ret.add_trace(go.Scatter(
                x=s.index, y=s.values * 100,
                name=f'{t} (BM)' if t == bm else t,
                legendgroup=t, showlegend=(r == 1),
                line=dict(color=colore[t], width=2.4 if t == bm else 1.7),
                hovertemplate='%{y:.2f}%<extra>' + t + '</extra>',
            ), row=r, col=1)
        fig_ret.add_hline(y=0, line_color='#999', line_width=1, row=r, col=1)
        fig_ret.update_yaxes(title_text='Rendimento (%)', title_font=dict(size=9),
                             row=r, col=1)
    fig_ret.update_layout(
        # Stessa altezza per riga del grafico gemello: affiancati, le finestre
        # devono stare sulla stessa linea.
        height=max(360, _ROLL_H_RIGA * len(anni)),
        # Niente titolo dentro il grafico (si sovrapponeva al menu): la legenda sta in
        # cima alla figura, i titoli delle finestre sopra ogni riquadro.
        hovermode='x unified', paper_bgcolor='white', plot_bgcolor='#f9f9f9',
        legend=dict(orientation='h', x=0, xanchor='left', yref='container', y=0.995,
                    yanchor='top', font=dict(size=10)),
        margin=dict(t=100, b=35, l=55, r=15))

    # ── Grafico 2: extra-rendimento (asset − benchmark) ───────────────────
    # Segno: positivo = l'asset ha fatto meglio del benchmark su quella finestra.
    stat = {}          # {(anni, ticker): dict di statistiche}
    fig_diff = make_subplots(
        rows=len(anni), cols=1, shared_xaxes=False, vertical_spacing=0.08,
        subplot_titles=[f'Asset − benchmark, finestra {_roll_etichetta(a)}' for a in anni])
    for r, a in enumerate(anni, start=1):
        base = cum[(a, bm)]
        for t in serie:
            s = cum[(a, t)]
            comune = s.index.intersection(base.index)
            if comune.empty:
                continue
            d = (s.loc[comune] - base.loc[comune]) * 100
            fig_diff.add_trace(go.Scatter(
                x=d.index, y=d.values, name=t, legendgroup=t, showlegend=(r == 1),
                line=dict(color=colore[t], width=1.7),
                hovertemplate='%{y:+.2f} p.p.<extra>' + t + '</extra>',
            ), row=r, col=1)

            n_tot   = int(d.notna().sum())
            vince   = d[d > 0]
            perde   = d[d < 0]
            stat[(a, t)] = {
                'periodi':    n_tot,
                'pct_asset':  round(len(vince) / n_tot * 100, 1) if n_tot else 0.0,
                'pct_bm':     round(len(perde) / n_tot * 100, 1) if n_tot else 0.0,
                'media_su':   round(float(vince.mean()), 2) if len(vince) else 0.0,
                'media_giu':  round(float(perde.mean()), 2) if len(perde) else 0.0,
                'rend_asset': round(float(s.mean() * 100), 2) if len(s) else 0.0,
                'rend_bm':    round(float(base.mean() * 100), 2) if len(base) else 0.0,
                'vol':        round(float(vol[(a, t)].mean() * 100), 2) if len(vol[(a, t)]) else 0.0,
                'maxdd':      round(float(ddn[(a, t)].min() * 100), 2) if len(ddn[(a, t)]) else 0.0,
            }
        fig_diff.add_hline(y=0, line_color='black', line_width=1, row=r, col=1)
        fig_diff.update_yaxes(title_text='Δ vs BM (punti perc.)', title_font=dict(size=9),
                              row=r, col=1)
    fig_diff.update_layout(
        height=max(360, _ROLL_H_RIGA * len(anni)),
        hovermode='x unified', paper_bgcolor='white', plot_bgcolor='#f9f9f9',
        legend=dict(orientation='h', x=0, xanchor='left', yref='container', y=0.995,
                    yanchor='top', font=dict(size=10)),
        margin=dict(t=100, b=35, l=55, r=15))

    # ── Grafico 3: riepilogo (stesse quattro statistiche dell'originale) ───
    fig_sum = _roll_riepilogo(stat, anni, serie, colore, bm)

    # ── Tabella ───────────────────────────────────────────────────────────
    tabella = _roll_tabella(stat, anni, serie, bm, info_val)

    # ── Riga di stato ─────────────────────────────────────────────────────
    pezzi = [f"✅ Benchmark {bm} contro {', '.join(serie)}",
             f"dal {d_ini:%d/%m/%Y} al {d_fin:%d/%m/%Y}",
             'finestre ' + ', '.join(_roll_etichetta(a) for a in anni)]
    if troppo_corti:
        pezzi.append('⚠ storico insufficiente per: ' + ', '.join(troppo_corti[:6])
                     + (' …' if len(troppo_corti) > 6 else ''))
    if errori:
        pezzi.append('⚠ ' + ' · '.join(errori[:3]))
    if info_val:
        pezzi.append(_roll_riga_valute(info_val, nomi))
    stato = html.Div([p if not isinstance(p, str) else html.Div(p) for p in pezzi if p])
    _applica_nascosti(fig_ret, 'roll-chart-returns')
    _applica_nascosti(fig_diff, 'roll-chart-diff')
    _applica_nascosti(fig_sum, 'roll-chart-summary')
    return fig_ret, fig_diff, fig_sum, tabella, stato, avviso


def _roll_riepilogo(stat, anni, serie, colore, bm):
    """Le quattro barre di IR_FE_14: frequenza e magnitudo, per ogni finestra."""
    if not stat:
        return _roll_vuoto('Nessun confronto disponibile.')
    x = [_roll_etichetta(a) for a in anni]
    fig = make_subplots(
        rows=2, cols=2, vertical_spacing=0.20, horizontal_spacing=0.10,
        subplot_titles=[
            # su due righe: sul cellulare i titoli affiancati si sovrapponevano
            '% periodi in cui<br>l\'asset batte il benchmark',
            f'% periodi in cui<br>{bm} batte l\'asset',
            'Δ medio quando<br>l\'asset vince',
            'Δ medio quando<br>l\'asset perde',
        ])
    fig.update_annotations(font_size=11)
    campi = [('pct_asset', 1, 1, '%{y:.1f}%'), ('pct_bm', 1, 2, '%{y:.1f}%'),
             ('media_su', 2, 1, '%{y:+.2f}%'), ('media_giu', 2, 2, '%{y:+.2f}%')]
    for campo, r, c, hov in campi:
        for t in serie:
            y = [stat.get((a, t), {}).get(campo, 0.0) for a in anni]
            fig.add_trace(go.Bar(
                x=x, y=y, name=t, legendgroup=t, showlegend=(r == 1 and c == 1),
                marker_color=colore[t], marker_line_width=1, marker_line_color='white',
                text=[f'{v:.1f}' for v in y], textposition='outside', textfont=dict(size=8),
                hovertemplate='<b>%{x}</b><br>' + t + ': ' + hov + '<extra></extra>',
            ), row=r, col=c)
    for c in (1, 2):
        fig.add_hline(y=50, line_color='orange', line_width=1.2, line_dash='dash',
                      row=1, col=c)
        fig.add_hline(y=0, line_color='black', line_width=1.0, row=2, col=c)
    fig.update_yaxes(title_text='% periodi', title_font=dict(size=9), row=1, col=1)
    fig.update_yaxes(title_text='Δ medio (%)', title_font=dict(size=9), row=2, col=1)
    fig.update_layout(
        height=620, barmode='group', paper_bgcolor='white', plot_bgcolor='#f9f9f9',
        legend=dict(orientation='h', y=-0.12, font=dict(size=10)),
        margin=dict(t=55, b=60, l=55, r=15),
        uniformtext_minsize=7, uniformtext_mode='hide')
    return fig


def _roll_tabella(stat, anni, serie, bm, info_val=None):
    """Le stesse statistiche in numeri, una riga per asset e finestra."""
    if not stat:
        return None
    info_val = info_val or {}
    colonne = [
        ('Asset', 'asset'), ('Valuta', 'valuta'),
        ('Finestra', 'finestra'), ('Periodi', 'periodi'),
        (f'% Asset↑', 'pct_asset'), (f'% {bm}↑', 'pct_bm'),
        ('Δ medio se vince', 'media_su'), ('Δ medio se perde', 'media_giu'),
        ('Rend. medio asset', 'rend_asset'), (f'Rend. medio {bm}', 'rend_bm'),
        ('Volatilità media', 'vol'), ('Max drawdown', 'maxdd'),
    ]
    if not info_val:
        colonne = [c for c in colonne if c[1] != 'valuta']
    righe = []
    for t in serie:
        for a in anni:
            s = stat.get((a, t))
            if not s:
                continue
            righe.append({'asset': t, 'finestra': _roll_etichetta(a),
                          'valuta': _roll_valuta_testo(info_val.get(t)), **s})
    if not righe:
        return html.Div('Nessuna statistica disponibile.',
                        style={'font-size': '12px', 'color': '#888'})
    return dash_table.DataTable(
        columns=[{'name': n, 'id': i} for n, i in colonne],
        data=righe,
        style_table={'overflowX': 'auto'},
        style_header={'backgroundColor': '#f0f4fa', 'fontWeight': '700',
                      'fontSize': '11px', 'padding': '6px 8px', 'color': '#1a3a5c'},
        style_cell={'fontSize': '11px', 'padding': '5px 8px', 'textAlign': 'right',
                    'border': '1px solid #e0e4ec'},
        style_cell_conditional=[
            {'if': {'column_id': 'asset'},    'textAlign': 'left', 'fontWeight': '600'},
            {'if': {'column_id': 'valuta'},   'textAlign': 'left', 'color': '#666'},
            {'if': {'column_id': 'finestra'}, 'textAlign': 'left'},
        ],
        style_data_conditional=[
            {'if': {'row_index': 'odd'}, 'backgroundColor': '#fafbfd'},
            {'if': {'filter_query': '{pct_asset} > 50', 'column_id': 'pct_asset'},
             'color': '#1b5e20', 'fontWeight': '700'},
            {'if': {'filter_query': '{pct_bm} > 50', 'column_id': 'pct_bm'},
             'color': '#b71c1c', 'fontWeight': '700'},
        ],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Callback: cambio file dataset
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('active-xlsx-file',          'data'),
    Output('stock-data',                'data',     allow_duplicate=True),
    Output('original-prices-data',      'data',     allow_duplicate=True),
    Output('asset-checklist',           'data',     allow_duplicate=True),
    Output('ticker-map-store',          'data',     allow_duplicate=True),
    Output('data-last-updated',         'children', allow_duplicate=True),
    Output('upload-status',             'children', allow_duplicate=True),
    Output('weights-store-P1',          'data',     allow_duplicate=True),
    Output('weights-store-P2',          'data',     allow_duplicate=True),
    Output('weights-store-P3',          'data',     allow_duplicate=True),
    Output('update-portfolio-button',   'n_clicks', allow_duplicate=True),
    Input('file-selector',              'value'),
    State('update-portfolio-button',    'n_clicks'),
    prevent_initial_call=True,
)
def on_file_selected(filename, cur_clicks):
    if not filename:
        raise PreventUpdate
    _u = _get_username()

    # UN SOLO file: "👤 Personale" è solo l'ETICHETTA dello stato corrente —
    # current.json È GIÀ il file personale, non c'è nulla da ricaricare.
    # (Per questo l'accodo che porta il selettore a Personale non cambia i dati.)
    if filename == '__personale__':
        raise PreventUpdate

    # Riallineamento del selettore (restore_file_selector al caricamento pagina):
    # il file richiesto è GIÀ quello di lavoro → non c'è nulla da caricare, e
    # ricaricarlo sovrascriverebbe current.json col default fresco perdendo pesi
    # P1/P2/P3 e selezioni.
    if _read_tipo(_u) == f'default:{filename}':
        raise PreventUpdate

    # Selezione di un DEFAULT (ETF/CRIPTO/Commodities): sovrascrive il file di
    # lavoro col default fresco e riporta lo stato a "default" (non personale).
    _active_file_store['filename'] = filename
    _active_file_store['is_personale'] = False
    _cl_clear(_u)
    _tipo_def = f'default:{filename}'

    _noup4 = (no_update,) * 4

    cache = _file_cache_path(filename)
    if cache.exists():
        try:
            with open(cache, 'rb') as f:
                data = pickle.load(f)
            cr       = data.get('close_returns')
            op       = data.get('original_prices')
            tm       = data.get('ticker_map', {})
            vm       = data.get('valuta_map', {})
            saved_at = data.get('saved_at', '')
            if cr is not None:
                with _DL_LOCK:
                    _DL_BUFFER.clear()
                    _DL_BUFFER.update(data)
                _write_user_json(cr, op, tm, vm, reset_state=True, tipo=_tipo_def)
                options = [{'label': c, 'value': c} for c in cr.columns]
                # Gettone: current.json è appena stato allineato a questi dati.
                _tok = _ref_new(_u, cr, op)
                return (filename,
                        _tok,
                        _tok,
                        options, tm,
                        f'Aggiornati: {saved_at}',
                        html.Div(f'✓ {len(options)} asset — {Path(filename).stem}',
                                 style={'color': '#007755', 'font-size': '11px'}),
                        {}, {}, {}, (cur_clicks or 0) + 1)
        except Exception:
            pass

    # Cache non trovata → scarica da Yahoo Finance
    try:
        tickers, descr, valuta = _build_ticker_list(filename)
    except Exception:
        raise PreventUpdate
    options  = [{'label': d, 'value': d} for d in descr]
    tm       = {descr[i]: tickers[i] for i in range(len(tickers))}
    start    = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    with _DL_LOCK:
        _DL_BUFFER.clear()
        _DL_STATE.update({'status': 'running', 'current': 0, 'total': len(tickers), 'errors': []})
    threading.Thread(target=_do_download,
                     args=(tickers, descr, valuta, start),
                     kwargs={'cache_file': cache, 'username': _get_username(),
                             'tipo': _tipo_def},
                     daemon=True).start()
    print(f"▶ Download {filename}: {len(tickers)} ticker")
    return (filename, None, None, options, tm,
            f'Download {Path(filename).stem}…',
            html.Div(f'⏳ Download {Path(filename).stem} — {len(tickers)} asset…',
                     style={'color': '#e67e22', 'font-size': '11px'}),
            {}, {}, {}, (cur_clicks or 0) + 1)


# Apertura da URL: /portafoglio/?file=VALUTE.xlsx → preseleziona quel file di default
@app.callback(
    Output('file-selector', 'value', allow_duplicate=True),
    Input('file-url-once',  'n_intervals'),
    State('page-url',       'search'),
    prevent_initial_call=True,
)
def _preselect_file_from_url(_n, search):
    if not search:
        raise PreventUpdate
    import urllib.parse as _up
    wanted = (_up.parse_qs(search.lstrip('?')).get('file', [''])[0] or '').strip()
    if not wanted:
        raise PreventUpdate
    if not wanted.lower().endswith('.xlsx'):
        wanted += '.xlsx'
    if wanted in {o['value'] for o in _list_files()}:
        return wanted
    raise PreventUpdate


# Apertura da URL: /portafoglio/?tab=sa → apre direttamente quella tab
_TAB_ALIASES = {
    'portfolio': 'tab-portfolio', 'portafoglio': 'tab-portfolio',
    'frontiera': 'tab-frontiera',
    'rendimenti': 'tab-rendimenti',
    'sa': 'tab-sa', 'style': 'tab-sa', 'style-analysis': 'tab-sa', 'styleanalysis': 'tab-sa',
    'correlazioni': 'tab-correlazioni', 'corr': 'tab-correlazioni',
    'rolling': 'tab-rolling', 'roll': 'tab-rolling',
}
_TAB_VALID = {'tab-portfolio', 'tab-frontiera', 'tab-rendimenti', 'tab-sa',
              'tab-correlazioni', 'tab-rolling'}


@app.callback(
    Output('main-tabs', 'value', allow_duplicate=True),
    Input('file-url-once', 'n_intervals'),
    State('page-url',      'search'),
    prevent_initial_call=True,
)
def _preselect_tab_from_url(_n, search):
    if not search:
        raise PreventUpdate
    import urllib.parse as _up
    wanted = (_up.parse_qs(search.lstrip('?')).get('tab', [''])[0] or '').strip().lower()
    if not wanted:
        raise PreventUpdate
    tab = _TAB_ALIASES.get(wanted, wanted)
    if tab in _TAB_VALID:
        return tab
    raise PreventUpdate


# ─────────────────────────────────────────────────────────────────────────────
# Callback: apri/chiudi modal editor lista asset
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('file-editor-overlay', 'style'),
    Output('file-editor-table',   'data'),
    Output('file-editor-title',   'children'),
    Output('file-editor-status',  'children', allow_duplicate=True),
    Input('gestisci-btn',         'n_clicks'),
    Input('file-editor-close',    'n_clicks'),
    State('file-selector',        'value'),
    prevent_initial_call=True,
)
def toggle_file_editor(open_n, close_n, filename):
    triggered = callback_context.triggered_id
    if triggered == 'gestisci-btn' and open_n:
        fn   = filename or 'ETF.xlsx'
        _u   = _get_username()
        rows = None

        # 1. Buffer cliente: file caricato via drag-and-drop nella sessione corrente (priorità max)
        with _CL_LOCK:
            cl_status = _CL_STATES.get(_u, {}).get('status', 'idle')
            cl_tm     = dict(_CL_BUFFERS.get(_u, {}).get('ticker_map', {}))
            cl_vm     = {**_CL_BUFFERS.get(_u, {}).get('valuta_file', {}),
                         **_CL_BUFFERS.get(_u, {}).get('valuta_map', {})}
        if cl_status == 'done' and cl_tm:
            ns_cl = _read_user_json(_u)
            rows = [{'ticker': v, 'descrizione': k,
                     'valuta': (ns_cl.get(k) or {}).get('currency') or cl_vm.get(k, '')}
                    for k, v in cl_tm.items()]

        # 2. JSON utente (source of truth — sempre coerente con i dati caricati)
        if not rows:
            ns = _read_user_json(_u)
            if ns:
                rows = [{'ticker': v['ticker'], 'descrizione': k, 'valuta': v.get('currency', 'EUR')}
                        for k, v in ns.items()]

        # Asset che Yahoo non trova: non sono in current.json ma restano nella lista,
        # con il ticker e la valuta del file, così il ticker si corregge qui
        if rows:
            _visti = {r['descrizione'] for r in rows}
            for p in dc.leggi_controllo(_u).get('problemi', []):
                a = p.get('asset')
                if (p.get('tipo') in ('introvabile', 'non_scaricato', 'cambio_mancante')
                        and p.get('ticker') and a and a not in _visti):
                    rows.append({'ticker': p['ticker'], 'descrizione': a,
                                 'valuta': p.get('valuta_file') or cl_vm.get(a, '')})
                    _visti.add(a)

        # 3. Xlsx del file selezionato (fallback diretto)
        if not rows:
            rows = _load_xlsx_rows(fn)

        stem = Path(fn).stem
        return _EDITOR_SHOWN, rows, f'Gestisci lista: {stem}', ''
    return _EDITOR_HIDDEN, no_update, no_update, no_update


# ─────────────────────────────────────────────────────────────────────────────
# Controllo asset: pulsante con il conteggio e pannello con l'elenco
# ─────────────────────────────────────────────────────────────────────────────
def _controllo_o_ricalcola(username, origine):
    """Il resoconto salvato se riguarda la lista di adesso, altrimenti lo rifà."""
    rep = dc.controllo_attuale(username)
    return rep if rep is not None else dc.controlla_asset(username, origine=origine, timeout=15)


def _conta_controllo(rep):
    probs = (rep or {}).get('problemi', [])
    n_err = sum(p.get('gravita') == 'errore' for p in probs)
    return n_err, len(probs) - n_err


@app.callback(
    Output('ctrl-asset-btn', 'children'),
    Output('ctrl-asset-btn', 'style'),
    Input('data-last-updated', 'children'),
    Input('ctrl-asset-rev',    'data'),
)
def ctrl_asset_badge(_aggiornato, _rev):
    _u = _get_username()
    if not dc.read_current(_u):
        return '🔎 Controllo asset', _CTRL_BTN
    try:
        rep = _controllo_o_ricalcola(_u, 'apertura pagina')
    except Exception as e:
        print(f"⚠ Controllo asset [{_u}]: {e}", flush=True)
        return '🔎 Controllo asset', _CTRL_BTN
    n_err, n_avv = _conta_controllo(rep)
    if n_err:
        return f"⚠ Controllo asset: {n_err} {'errore' if n_err == 1 else 'errori'}", _CTRL_BTN_ERR
    if n_avv:
        return f"🔎 Controllo asset: {n_avv} {'avviso' if n_avv == 1 else 'avvisi'}", _CTRL_BTN_AVV
    return '✓ Controllo asset', _CTRL_BTN_OK


@app.callback(
    Output('ctrl-asset-fix-confirm', 'displayed'),
    Input('ctrl-asset-fix',          'n_clicks'),
    prevent_initial_call=True,
)
def ctrl_asset_chiedi_correzione(n):
    return bool(n)


@app.callback(
    Output('ctrl-asset-overlay', 'style'),
    Output('ctrl-asset-table',   'data'),
    Output('ctrl-asset-info',    'children'),
    Output('ctrl-asset-msg',     'children'),
    Output('ctrl-asset-rev',     'data'),
    Input('ctrl-asset-btn',      'n_clicks'),
    Input('ctrl-asset-close',    'n_clicks'),
    Input('ctrl-asset-run',      'n_clicks'),
    Input('ctrl-asset-fix-confirm', 'submit_n_clicks'),
    State('ctrl-asset-rev',      'data'),
    prevent_initial_call=True,
)
def ctrl_asset_panel(_apri, _chiudi, _controlla, _correggi, rev):
    trig = callback_context.triggered_id
    if trig == 'ctrl-asset-close':
        return _EDITOR_HIDDEN, no_update, no_update, no_update, no_update
    _u = _get_username()
    msg, nuovo_rev = '', no_update
    try:
        if not dc.read_current(_u):
            rep = {}
        elif trig == 'ctrl-asset-run':
            rep = dc.controlla_asset(_u, origine='controllo manuale')
            nuovo_rev = (rev or 0) + 1
        elif trig == 'ctrl-asset-fix-confirm':
            n = dc.correggi_valute(_u)
            rep = dc.controlla_asset(_u, origine='valute corrette')
            msg = (f'✓ Valuta di Yahoo scritta nel file per {n} asset' if n else
                   'Nessuna valuta da correggere (o Yahoo non risponde, riprova più tardi)')
            nuovo_rev = (rev or 0) + 1
        else:
            rep = _controllo_o_ricalcola(_u, 'apertura pannello')
    except Exception as e:
        return _EDITOR_SHOWN, [], '', f'⚠ Controllo non riuscito: {e}', no_update

    if not rep:
        return _EDITOR_SHOWN, [], 'Nessun asset nel file di lavoro.', msg, nuovo_rev
    n_err, n_avv = _conta_controllo(rep)
    esito = ('✓ nessun problema' if not (n_err or n_avv)
             else f"{n_err} {'errore' if n_err == 1 else 'errori'}, "
                  f"{n_avv} {'avviso' if n_avv == 1 else 'avvisi'}")
    info = (f"{rep.get('n_asset', 0)} asset controllati il {rep.get('aggiornato', '')} "
            f"({rep.get('origine', '')}) — {esito}")
    righe = [{'asset':        p.get('asset', ''),
              'ticker':       p.get('ticker', ''),
              'valuta_file':  p.get('valuta_file', ''),
              'valuta_yahoo': p.get('valuta_yahoo', ''),
              'problema':     ('❌ ' if p.get('gravita') == 'errore' else '⚠ ') + str(p.get('messaggio', ''))}
             for p in rep.get('problemi', [])]
    return _EDITOR_SHOWN, righe, info, msg, nuovo_rev


# Ricerca dei titoli su Yahoo (nome, ticker o ISIN) nelle due caselle «aggiungi»:
# alla scelta riempie descrizione e valuta.
ricerca_yahoo.collega(app, 'inline-ticker-input', id_desc='inline-desc-input',
                      id_valuta='inline-valuta-dropdown')
ricerca_yahoo.collega(app, 'new-ticker-input', id_desc='new-desc-input',
                      id_valuta='new-valuta-dropdown')


# ─────────────────────────────────────────────────────────────────────────────
# Callback: aggiungi riga al DataTable editor
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('file-editor-table', 'data',         allow_duplicate=True),
    Output('new-ticker-input',  'value'),
    Output('new-desc-input',    'value'),
    Input('add-ticker-btn',     'n_clicks'),
    State('new-ticker-input',   'value'),
    State('new-desc-input',     'value'),
    State('new-valuta-dropdown','value'),
    State('file-editor-table',  'data'),
    prevent_initial_call=True,
)
def add_ticker_row(n, ticker, desc, valuta, rows):
    if not ticker or not ticker.strip():
        raise PreventUpdate
    new_row = {
        'ticker':      ticker.strip().upper(),
        'descrizione': (desc.strip() if desc and desc.strip() else ticker.strip().upper()),
        'valuta':      valuta or 'EUR',
    }
    return (rows or []) + [new_row], None, ''


# ─────────────────────────────────────────────────────────────────────────────
# Callback: salva xlsx e avvia download in background
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('file-editor-status',       'children',    allow_duplicate=True),
    Output('file-editor-overlay',      'style',       allow_duplicate=True),
    Output('file-selector',            'options',     allow_duplicate=True),
    Output('refresh-poll-interval',    'disabled',    allow_duplicate=True),
    Output('refresh-poll-interval',    'n_intervals', allow_duplicate=True),
    Output('refresh-data-btn',         'disabled',    allow_duplicate=True),
    Output('asset-checklist',          'data',        allow_duplicate=True),
    Input('save-file-editor-btn',      'n_clicks'),
    State('file-editor-table',         'data'),
    State('file-selector',             'value'),
    prevent_initial_call=True,
)
def save_file_editor(n, rows, filename):
    if not rows:
        return '⚠ La lista è vuota, nessun file salvato.', no_update, no_update, no_update, no_update, no_update, no_update
    filename = filename or 'ETF.xlsx'
    _u       = _get_username()
    _active_file_store['filename'] = filename

    try:
        righe       = [r for r in rows if str(r.get('ticker') or '').strip()]
        tickers     = [str(r['ticker']).strip() for r in righe]
        descr       = [str(r.get('descrizione') or '').strip() or t for r, t in zip(righe, tickers)]
        # La valuta scritta nella tabella comanda (vuota → la mette Yahoo)
        valuta_list = [dc.valuta_dichiarata(r.get('valuta')) for r in righe]
        new_vm      = {d: v for d, v in zip(descr, valuta_list) if v}

        user_pkl = _user_cache_path(_u, filename)
        new_tm   = {descr[i]: tickers[i] for i in range(len(tickers))}
        want     = set(descr)

        # ── Determina la sorgente dati già scaricati ──────────────────────────
        # Priorità: buffer cliente (file caricato via drag-and-drop) >
        #           pkl utente (Gestisci precedente) > cache di default
        src_data = None
        with _CL_LOCK:
            cl_status = _CL_STATES.get(_u, {}).get('status', 'idle')
            cl_buf    = dict(_CL_BUFFERS.get(_u, {}))

        if cl_status == 'done' and cl_buf.get('original_prices') is not None:
            src_data = cl_buf
            # Salva subito il file personale come pkl utente così i prossimi
            # accessi lo trovano anche dopo che CL_BUFFERS sarà resettato
            _atomic_pkl_write(user_pkl, cl_buf)

        if src_data is None and user_pkl.exists():
            try:
                with open(user_pkl, 'rb') as f:
                    src_data = pickle.load(f)
            except Exception:
                pass

        if src_data is None:
            default_pkl = _file_cache_path(filename)
            if default_pkl.exists():
                try:
                    with open(default_pkl, 'rb') as f:
                        src_data = pickle.load(f)
                except Exception:
                    pass

        existing_descr = set()
        if src_data is not None:
            existing_descr = set(src_data.get('ticker_map', {}).keys())
            if not existing_descr and src_data.get('original_prices') is not None:
                existing_descr = set(src_data['original_prices'].columns)

        # Ticker attuale di ogni asset: se nella tabella è cambiato va riscaricato
        ticker_prima = dict(src_data.get('ticker_map', {})) if src_data is not None else {}
        ticker_prima.update({d: v['ticker'] for d, v in _read_user_json(_u).items()
                             if v.get('ticker')})

        # Resetta il buffer cliente — ora il pkl utente è la fonte di verità
        _cl_clear(_u)

        # ── Ticker da scaricare: nuovi, o con il ticker cambiato ─────────────
        new_idx    = [i for i, d in enumerate(descr)
                      if d not in existing_descr
                      or str(ticker_prima.get(d) or tickers[i]).strip() != tickers[i]]
        # Ticker che Yahoo già non trova e senza prezzi: restano in lista apposta, per
        # correggerli, ma non si riscaricano (darebbero «nessun dato» e il salvataggio
        # andrebbe perso). Il Controllo asset continua a segnalarli, con o senza download.
        _noti       = _introvabili_attivi()
        _con_prezzi = (set(src_data['original_prices'].columns)
                       if src_data is not None and src_data.get('original_prices') is not None else set())
        _senza      = {i for i, d in enumerate(descr) if tickers[i] in _noti and d not in _con_prezzi}
        problemi_saltati = [_problema_introvabile(descr[i], tickers[i],
                                                  nota=' (saltato, riprovo fra qualche giorno)',
                                                  valuta=valuta_list[i]) for i in sorted(_senza)]
        new_idx = [i for i in new_idx if i not in _senza]
        dl_tickers = [tickers[i] for i in new_idx]
        dl_descr   = [descr[i]   for i in new_idx]
        dl_valuta  = [valuta_list[i] for i in new_idx]
        start      = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')

        if not dl_tickers:
            # Nessun ticker nuovo — applica solo aggiunte/rimozioni alla sorgente
            if src_data is not None and src_data.get('original_prices') is not None:
                src_op    = src_data['original_prices']
                keep_cols = [c for c in src_op.columns if c in want]
                sliced    = {}
                for key, val in src_data.items():
                    if isinstance(val, pd.DataFrame) and not val.empty:
                        sliced[key] = val[[c for c in keep_cols if c in val.columns]]
                    else:
                        sliced[key] = val
                sliced['ticker_map']    = new_tm
                sliced['valuta_map']    = {**{k: v for k, v in (src_data.get('valuta_map') or {}).items()
                                              if k in want}, **new_vm}
                sliced['close_returns'] = sliced['original_prices'].pct_change(fill_method=None)
                sliced['saved_at']      = datetime.now().strftime('%d/%m/%Y %H:%M')
                _atomic_pkl_write(user_pkl, sliced)
                with _DL_LOCK:
                    _DL_BUFFER.update(sliced)
                    _DL_STATE.update({'status': 'done', 'current': len(keep_cols),
                                      'total': len(keep_cols), 'errors': []})
                _write_user_json(sliced['close_returns'], sliced['original_prices'], new_tm,
                                 sliced['valuta_map'])
                threading.Thread(target=_controlla_dopo_download, args=(_u, problemi_saltati, 'Gestisci'),
                                 kwargs={'azzera': True}, daemon=True).start()
            return ('✓ Lista aggiornata — nessun nuovo asset da scaricare.',
                    no_update, _list_files(),
                    False, 0, True, no_update)

        # ── Avvia download in background, editor rimane aperto ───────────────
        print(f"▶ Download gestisci: {len(dl_tickers)} nuovi ticker per {_u}")
        t = threading.Thread(
            target=_do_gestisci_download,
            args=(dl_tickers, dl_descr, dl_valuta, start, _u, filename, descr),
            kwargs={'valute_file': new_vm, 'azzera_controllo': True,
                    'problemi_extra': problemi_saltati},
            daemon=True,
        )
        t.start()

    except Exception as e:
        print(f"⚠ Errore save_file_editor: {e}")
        return f'⚠ {e}', _EDITOR_HIDDEN, _list_files(), no_update, no_update, no_update, no_update

    return (f'⏳ Download {len(dl_tickers)} asset in corso…',
            no_update, _list_files(),
            False, 0, True, no_update)


# ─────────────────────────────────────────────────────────────────────────────
# Callback: avvia aggiornamento manuale
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('refresh-poll-interval',   'disabled',    allow_duplicate=True),
    Output('refresh-poll-interval',   'n_intervals', allow_duplicate=True),
    Output('refresh-data-btn',        'disabled',    allow_duplicate=True),
    Output('progress-modal-overlay',  'style',       allow_duplicate=True),
    Output('modal-progress-fill',     'style',       allow_duplicate=True),
    Output('modal-pct-text',          'children',    allow_duplicate=True),
    Output('modal-status-text',       'children',    allow_duplicate=True),
    Output('modal-status-text',       'style',       allow_duplicate=True),
    Input('refresh-data-btn', 'n_clicks'),
    State('dr-start-tab1',    'date'),
    prevent_initial_call=True,
)
def start_refresh(n_clicks, start_date_picker):
    if not n_clicks:
        raise PreventUpdate

    with _DL_LOCK:
        if _DL_STATE.get('status') == 'running':
            current = _DL_STATE.get('current', 0)
            total   = _DL_STATE.get('total', 1) or 1
            pct     = int(current / total * 100)
            return (False, 0, True, _MODAL_SHOWN,
                    {**_FILL_LOADING, 'width': f'{pct}%'},
                    f'Aggiornamento in corso: {current}/{total}…',
                    'Un aggiornamento è già in corso…', _STATUS_GREY)

        # Prendi i ticker pendenti da Gestisci (se presenti)
        pending = dict(_PENDING)
        _PENDING.clear()

    active_file = _active_file_store.get('filename', 'ETF.xlsx')
    cache = _file_cache_path(active_file)
    _cl_clear(_get_username())

    if pending:
        # Nuovi ticker da Gestisci: download solo quelli + merge nel pkl
        dl_tickers  = pending['tickers']
        dl_descr    = pending['descr']
        dl_valuta   = pending['valuta']
        incremental = pending.get('incremental', True)
        start_date  = pending['start']
        with _DL_LOCK:
            _DL_STATE.update({'status': 'running', 'current': 0,
                              'total': len(dl_tickers), 'errors': []})
        threading.Thread(
            target=_do_full_update,
            args=(dl_tickers, dl_descr, dl_valuta, start_date, cache),
            kwargs={'incremental': incremental},
            daemon=True,
        ).start()
        print(f"▶ Download {len(dl_tickers)} nuovi ticker per {active_file}")
        label = f'{len(dl_tickers)} nuovi asset'
    else:
        # Nessun ticker pendente: ricarica il file di default dal disco (nessun download)
        threading.Thread(
            target=_do_reload_from_disk,
            args=(cache, active_file),
            daemon=True,
        ).start()
        print(f"▶ Ricaricamento {active_file} da disco")
        label = f'Caricamento {Path(active_file).stem}'

    return (False, 0, True, _MODAL_SHOWN, _FILL_LOADING,
            f'{label}…', '', _STATUS_GREY)


# ─────────────────────────────────────────────────────────────────────────────
# Callback: polling aggiornamento
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('stock-data',              'data',     allow_duplicate=True),
    Output('original-prices-data',    'data',     allow_duplicate=True),
    Output('asset-checklist',         'data',     allow_duplicate=True),
    Output('ticker-map-store',        'data',     allow_duplicate=True),
    Output('data-last-updated',       'children', allow_duplicate=True),
    Output('refresh-poll-interval',   'disabled', allow_duplicate=True),
    Output('refresh-data-btn',        'disabled', allow_duplicate=True),
    Output('modal-progress-fill',     'style',    allow_duplicate=True),
    Output('modal-pct-text',          'children', allow_duplicate=True),
    Output('modal-status-text',       'children', allow_duplicate=True),
    Output('modal-status-text',       'style',    allow_duplicate=True),
    Output('progress-modal-overlay',  'style',    allow_duplicate=True),
    Output('file-editor-overlay',     'style',    allow_duplicate=True),
    Output('file-selector',           'options',  allow_duplicate=True),
    Output('file-selector',           'value',    allow_duplicate=True),
    Output('update-portfolio-button', 'n_clicks', allow_duplicate=True),
    Output('inline-add-status',       'children', allow_duplicate=True),
    Output('weights-store-P1',        'data',     allow_duplicate=True),
    Output('weights-store-P2',        'data',     allow_duplicate=True),
    Output('weights-store-P3',        'data',     allow_duplicate=True),
    Input('refresh-poll-interval', 'n_intervals'),
    State('update-portfolio-button',  'n_clicks'),
    prevent_initial_call=True,
)
def poll_refresh_progress(n, n_btn):
    _u = _get_username()
    cl_state  = dict(_cl_state(_u))
    cl_buffer = dict(_cl_buf(_u))
    with _DL_LOCK:
        dl_state  = dict(_DL_STATE)
        dl_buffer = dict(_DL_BUFFER)

    client_active = cl_state.get('status') in ('running', 'done', 'error')
    state  = cl_state  if client_active else dl_state
    buffer = cl_buffer if client_active else dl_buffer

    def _ncol(b):
        cr = b.get('close_returns')
        return len(cr.columns) if cr is not None else 0
    print(f"[POLL] client_active={client_active} cl_status={cl_state.get('status')} "
          f"dl_status={dl_state.get('status')} cl_cols={_ncol(cl_buffer)} dl_cols={_ncol(dl_buffer)}", flush=True)

    status  = state.get('status', 'idle')
    current = state.get('current', 0)
    total   = state.get('total', 1) or 1
    pct     = int(current / total * 100)
    modal_fill = {**_FILL_LOADING, 'width': f'{pct}%'}

    _NU3 = (no_update, no_update, no_update)

    if status == 'idle':
        # `n_intervals` viene azzerato quando un download parte, quindi qui `n` è
        # da quanti secondi la barra è aperta. Nessuno stato dopo qualche secondo
        # vuol dire che il download di cui la barra parla non esiste più: o il
        # container è stato riavviato (lo stato vive solo in memoria), o non è
        # mai partito. Prima si faceva PreventUpdate e la barra girava per
        # sempre; meglio dirlo.
        if (n or 0) < 5:
            raise PreventUpdate
        orf_fill = {**_FILL_LOADING, 'width': '100%', 'background': '#c0392b'}
        return (no_update, no_update, no_update, no_update, no_update,
                True, False,
                orf_fill, '❌ Download interrotto',
                'Il download si è fermato prima di finire (il server è stato '
                'riavviato). Riprova a caricare il file.', _STATUS_RED,
                no_update, _EDITOR_HIDDEN,
                no_update, no_update, no_update, '❌ Download interrotto', *_NU3)
    if status == 'running':
        return (no_update, no_update, no_update, no_update, no_update,
                False, True,
                modal_fill, f'{current} / {total}  ({pct}%)',
                'Download in corso…', _STATUS_GREY, no_update, no_update,
                no_update, no_update, no_update, no_update, *_NU3)

    if status == 'error':
        err_fill   = {**_FILL_LOADING, 'width': '100%', 'background': '#c0392b'}
        sug_err    = state.get('suggestions', {})
        auto_fixed = state.get('auto_fixed', {})
        err_list   = state.get('errors', [])
        fix_lines  = [f'✅ Auto-corretto: {t} → {t_ok}' for t, t_ok in auto_fixed.items()]
        err_lines  = []
        for err in err_list[:5]:
            t_fail = err.split(':')[0].strip()
            sug    = sug_err.get(t_fail, [])
            line   = f'❌ {err}'
            if sug:
                line += f'\n💡 Prova: {" · ".join(sug[:3])}'
            elif 'cambio' not in err:
                line += '\n💡 Ticker europeo? Prova .MI .DE .L .PA .AS ecc.'
            err_lines.append(line)
        if not err_lines and sug_err:
            for t, sug in list(sug_err.items())[:3]:
                err_lines.append(f'❌ {t}: non trovato\n💡 Prova: {" · ".join(sug[:3])}')
        all_lines = fix_lines + err_lines
        err_msg   = '\n'.join(all_lines) if all_lines else 'Errore durante il download.'
        badge_msg = f'❌ {err_lines[0].split(chr(10))[0]}' if err_lines else '❌ Errore download'
        return (no_update, no_update, no_update, no_update, no_update,
                True, False,
                err_fill, '❌ Download fallito',
                err_msg, _STATUS_RED, no_update, _EDITOR_HIDDEN,
                no_update, no_update, no_update, badge_msg, *_NU3)

    # FONTE UNICA: leggi il dataset da current.json (così non dipende da quale
    # buffer ha scritto il download). Fallback al buffer se current.json è vuoto.
    close_returns, original_prices, ticker_map = dc.build_dataset(_u)
    _da_current = close_returns is not None and not close_returns.empty
    if not _da_current:
        close_returns   = buffer.get('close_returns')
        original_prices = buffer.get('original_prices')
        ticker_map      = buffer.get('ticker_map', {})
    if close_returns is None or close_returns.empty:
        err_fill = {**_FILL_LOADING, 'width': '100%', 'background': '#c0392b'}
        return (no_update, no_update, no_update, no_update, no_update,
                True, False,
                err_fill, '❌ Nessun dato ricevuto',
                'Il download è terminato senza dati.', _STATUS_RED, no_update, _EDITOR_HIDDEN,
                no_update, no_update, no_update, '❌ Nessun dato', *_NU3)

    options      = [{'label': col, 'value': col} for col in close_returns.columns]
    saved_at     = buffer.get('saved_at', '')
    if _da_current:
        # I dati vengono da current.json: basta il gettone, il server li
        # ricostruisce da lì anche dopo un riavvio.
        returns_json = prices_json = _ref_new(_u, close_returns, original_prices)
    else:
        # Buffer in memoria (file caricato dall'utente, mai scritto su disco):
        # non c'è nulla da cui ricostruire, il payload deve viaggiare per intero.
        returns_json = close_returns.to_json(date_format='iso', orient='split')
        prices_json  = original_prices.to_json(date_format='iso', orient='split')
    ok_fill      = {**_FILL_LOADING, 'width': '100%'}

    errors      = state.get('errors', [])
    suggestions = state.get('suggestions', {})
    auto_fixed  = state.get('auto_fixed', {})
    n_ok        = len(options)
    n_err       = len(errors)
    err_note    = f' — ⚠ {n_err} non trovati' if n_err else ''

    # Ticker auto-corretti (es. BMPS → BMPS.MI trovato automaticamente)
    fix_lines = [f'✅ Auto-corretto: {t} → {t_ok}'
                 for t, t_ok in auto_fixed.items()]

    # Ticker ancora falliti + suggerimenti
    err_lines = []
    for err in errors[:5]:
        t_failed = err.split(':')[0].strip()
        sug = suggestions.get(t_failed, [])
        line = f'❌ {err}'
        if sug:
            line += f'\n   💡 Prova: {" · ".join(sug[:3])}'
        elif 'cambio' not in err:
            line += '\n   💡 Ticker europeo? Prova ad aggiungere .MI .DE .L .PA ecc.'
        err_lines.append(line)

    all_lines = fix_lines + err_lines
    status_msg = (
        f'Dati pronti — {n_ok} asset scaricati{err_note}.\n'
        + ('\n'.join(all_lines) if all_lines else '')
    )

    # Ripristina i pesi P1/P2/P3 DAI dati correnti (current.json), così aggiungere
    # un asset NON cancella i portafogli creati. (Azzerare le store non bastava:
    # se c'erano asset selezionati, la griglia non li rileggeva da current.json.)
    _nsw = _read_user_json(_u)
    p1w = {d: v.get('P1', 0) for d, v in _nsw.items() if v.get('P1', 0)}
    p2w = {d: v.get('P2', 0) for d, v in _nsw.items() if v.get('P2', 0)}
    p3w = {d: v.get('P3', 0) for d, v in _nsw.items() if v.get('P3', 0)}

    return (
        returns_json, prices_json, options, ticker_map,
        f"Aggiornati: {saved_at}",
        True, False,
        ok_fill, f'✓ {n_ok} asset{err_note}',
        status_msg, _STATUS_GREEN if not n_err else {**_STATUS_GREEN, 'color': '#b8860b'},
        _MODAL_HIDDEN, _EDITOR_HIDDEN,
        no_update, no_update,
        (n_btn or 0) + 1, f'✓ {n_ok} asset caricati',
        p1w, p2w, p3w,   # pesi ripristinati da current.json (no wipe dei portafogli)
    )


# ─────────────────────────────────────────────────────────────────────────────
# Callback: elimina asset dalla lista inline
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('stock-data',              'data',     allow_duplicate=True),
    Output('asset-checklist',         'data',     allow_duplicate=True),
    Output('update-portfolio-button', 'n_clicks', allow_duplicate=True),
    Output('file-selector',           'options',  allow_duplicate=True),
    Output('file-selector',           'value',    allow_duplicate=True),
    Input({'type': 'delete-asset-btn', 'index': ALL}, 'n_clicks'),
    State('asset-checklist',          'data'),
    State('update-portfolio-button',  'n_clicks'),
    State('file-selector',            'value'),
    prevent_initial_call=True,
)
def delete_asset_inline(clicks, options, current_clicks, filename):
    triggered = callback_context.triggered_id
    if not triggered or not any(c for c in (clicks or [])):
        raise PreventUpdate
    asset = triggered['index']
    _u = _get_username()
    fn = filename or 'ETF.xlsx'

    with _DL_LOCK:
        cr = _DL_BUFFER.get('close_returns')
        op = _DL_BUFFER.get('original_prices')
        tm = dict(_DL_BUFFER.get('ticker_map', {}))
        if cr is not None and asset in cr.columns:
            _DL_BUFFER['close_returns'] = cr.drop(columns=[asset])
        if op is not None and asset in op.columns:
            _DL_BUFFER['original_prices'] = op.drop(columns=[asset])
        tm.pop(asset, None)
        _DL_BUFFER['ticker_map'] = tm
        new_cr = _DL_BUFFER.get('close_returns')
        new_op = _DL_BUFFER.get('original_prices')

    ns = _read_user_json(_u)
    if asset in ns:
        del ns[asset]
        # Scrittura ATOMICA (mai json.dump diretto su current.json: non atomico →
        # con scritture concorrenti corrompe il file). _mark_personale() più sotto
        # ripristina il campo _tipo.
        _atomic_json_write(_user_json_path(_u), ns, validate=False)

    user_pkl = _user_cache_path(_u, fn)
    try:
        if user_pkl.exists():
            data = pickle.load(open(user_pkl, 'rb'))
            for key, val in list(data.items()):
                if isinstance(val, pd.DataFrame) and asset in val.columns:
                    data[key] = val.drop(columns=[asset])
            data['ticker_map'] = tm
        else:
            data = {'close_returns': new_cr, 'original_prices': new_op,
                    'ticker_map': tm, 'saved_at': datetime.now().strftime('%d/%m/%Y %H:%M')}
        _atomic_pkl_write(user_pkl, data)
    except Exception as e:
        print(f'⚠ delete_asset_inline pkl: {e}')

    # Modifica del file (rimozione titolo) → diventa Personale e si persiste.
    _mark_personale(_u)
    new_options = [o for o in (options or []) if o['value'] != asset]
    # Gettone: current.json è appena stato riscritto senza l'asset eliminato.
    new_stock = _ref_new(_u, new_cr, new_op) if new_cr is not None else no_update
    return new_stock, new_options, (current_clicks or 0) + 1, _list_files_with_personale(), '__personale__'


# ─────────────────────────────────────────────────────────────────────────────
# Callback: aggiungi asset inline
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('inline-ticker-input',     'value',    allow_duplicate=True),
    Output('inline-desc-input',       'value',    allow_duplicate=True),
    Output('inline-add-status',       'children', allow_duplicate=True),
    Output('refresh-poll-interval',   'disabled', allow_duplicate=True),
    Output('refresh-poll-interval',   'n_intervals', allow_duplicate=True),
    Output('refresh-data-btn',        'disabled', allow_duplicate=True),
    Output('file-selector',           'options',  allow_duplicate=True),
    Output('file-selector',           'value',    allow_duplicate=True),
    Input('inline-add-btn',           'n_clicks'),
    State('inline-ticker-input',      'value'),
    State('inline-desc-input',        'value'),
    State('inline-valuta-dropdown',   'value'),
    State('file-selector',            'value'),
    State('stock-data',               'data'),
    State('original-prices-data',     'data'),
    State('ticker-map-store',         'data'),
    prevent_initial_call=True,
)
def add_asset_inline(n, ticker, desc, valuta, filename, sd_json, op_json, tm_store):
    if not n or not ticker or not ticker.strip():
        raise PreventUpdate
    ticker = ticker.strip().upper()
    desc   = (desc or ticker).strip()
    valuta = valuta or 'EUR'
    _u = _get_username()
    fn = filename if filename and filename != '__personale__' else 'ETF.xlsx'

    # Riallinea current.json con ciò che è MOSTRATO a schermo (store del grid):
    # all'avvio il display può venire dal buffer ETF (es. 29 asset) mentre
    # current.json è rimasto a una sessione precedente (es. 21). Sincronizzando
    # qui, l'accodo parte sempre dallo stesso identico set visualizzato.
    # reset_state=False → preserva pesi P1/P2/P3 e selezioni già impostati.
    try:
        # Dai resolver, non da read_json: gli store possono portare un gettone
        # al posto dello storico serializzato.
        _disp_cr = _get_df(sd_json)
        _disp_op = _get_prices(op_json)
        if _disp_cr is not None and _disp_op is not None:
            if not _disp_cr.empty and not _disp_op.empty:
                _write_user_json(_disp_cr, _disp_op, dict(tm_store or {}), username=_u)
    except Exception as _e:
        print(f"⚠ resync current.json pre-add: {_e}", flush=True)

    # Asset ESISTENTI dalla fonte unica current.json (ora allineata al display),
    # così l'accodo non perde mai gli asset già presenti. Fallback al buffer.
    try:
        _cur = json.load(open(_user_json_path(_u)))
        existing_tm = {a: (v.get('ticker') or a)
                       for a, v in _cur.items() if isinstance(v, dict)}
    except Exception:
        existing_tm = {}
    if not existing_tm:
        with _DL_LOCK:
            existing_tm = dict(_DL_BUFFER.get('ticker_map', {}))

    if desc in existing_tm:
        return no_update, no_update, f'⚠ "{desc}" già presente', no_update, no_update, no_update, no_update, no_update

    start     = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    all_descr = list(existing_tm.keys()) + [desc]
    # Aggiungere un titolo modifica il file → diventa Personale (un solo file:
    # marco _tipo dentro current.json, niente copie/altri file).
    _active_file_store['is_personale'] = True
    _active_file_store['filename'] = '__personale__'
    _set_tipo('personale', username=_u)
    threading.Thread(
        target=_do_gestisci_download,
        args=([ticker], [desc], [valuta], start, _u, fn, all_descr),
        kwargs={'persist_personale': True},
        daemon=True,
    ).start()
    return None, '', f'⏳ Download {ticker}…', False, 0, True, _list_files_with_personale(), '__personale__'


# ─────────────────────────────────────────────────────────────────────────────
# Callback: chiudi modale aggiornamento
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('progress-modal-overlay', 'style', allow_duplicate=True),
    Input('progress-modal-close', 'n_clicks'),
    prevent_initial_call=True,
)
def close_progress_modal(n):
    if not n:
        raise PreventUpdate
    return _MODAL_HIDDEN


# ─────────────────────────────────────────────────────────────────────────────
# Callback: salva dati (download Excel)
# ─────────────────────────────────────────────────────────────────────────────
# Clientside: mostra overlay immediatamente al click (callback primario per download-overlay.style)
app.clientside_callback(
    """
    function(n) {
        if (!n || n === 0) return {display: 'none'};
        return {
            display: 'flex', position: 'fixed', top: '0', left: '0',
            width: '100%', height: '100%',
            background: 'rgba(26,58,92,0.45)',
            zIndex: '2000', justifyContent: 'center', alignItems: 'center'
        };
    }
    """,
    Output('download-overlay', 'style'),
    Input('save-data-button',  'n_clicks'),
    prevent_initial_call=True,
)

@app.callback(
    Output('download-data',    'data'),
    Output('download-status',  'children'),
    Output('download-overlay', 'style', allow_duplicate=True),
    Input('save-data-button',  'n_clicks'),
    State('original-prices-data', 'data'),
    prevent_initial_call=True,
)
def salva_dati(n_clicks, original_prices_data):
    if not n_clicks or n_clicks == 0:
        raise PreventUpdate
    try:
        if not dc.read_current(_get_username()):
            return (no_update,
                    html.Div('⚠ Nessun dato disponibile — clicca prima ⟳ Aggiorna',
                             style={'color': '#e67e22', 'font-size': '11px'}),
                    _MODAL_HIDDEN)
        # Esporta dal file UNICO current.json (fogli Asset + Prezzi) via modulo condiviso
        return (
            dcc.send_bytes(lambda b: b.write(dc.export_bytes(_get_username())),
                           'dati_portafoglio.xlsx'),
            html.Div('✓ File scaricato', style={'color': 'green', 'font-size': '11px'}),
            _MODAL_HIDDEN,
        )
    except Exception as e:
        return no_update, html.Div(f'Errore: {e}', style={'color': 'red'}), _MODAL_HIDDEN


# ─────────────────────────────────────────────────────────────────────────────
# Callback: importa portafogli dalla Frontiera Efficiente
# ─────────────────────────────────────────────────────────────────────────────
_FE_PORT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              'sessions', 'fe_portfolio.json')

@app.callback(
    Output('import-frontier-confirm', 'displayed'),
    Output('import-frontier-msg', 'children'),
    Input('import-frontier-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def ask_import_frontier(n):
    if not n:
        raise PreventUpdate
    if not os.path.exists(_FE_PORT_FILE):
        return False, '⚠ Nessun portafoglio salvato dalla Frontiera'
    try:
        with open(_FE_PORT_FILE) as f:
            data = json.load(f)
        saved_at = data.get('saved_at', '')
        ports = list(data.get('portfolios', {}).keys())
        return True, f'Trovato: {", ".join(ports)} del {saved_at}'
    except Exception as e:
        return False, f'⚠ Errore lettura: {e}'


@app.callback(
    Output('weights-store-P1', 'data', allow_duplicate=True),
    Output('weights-store-P2', 'data', allow_duplicate=True),
    Output('weights-store-P3', 'data', allow_duplicate=True),
    Output({'type': 'weight-input', 'index': ALL}, 'value', allow_duplicate=True),
    Output('import-frontier-msg', 'children', allow_duplicate=True),
    Input('import-frontier-confirm', 'submit_n_clicks'),
    State({'type': 'weight-input', 'index': ALL}, 'id'),
    State({'type': 'weight-input', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def do_import_frontier(submit, all_ids, all_vals):
    if not submit:
        raise PreventUpdate
    try:
        with open(_FE_PORT_FILE) as f:
            data = json.load(f)
        ports = data.get('portfolios', {})
        w1 = ports.get('F1', {})
        w2 = ports.get('F2', {})
        w3 = ports.get('F3', {})

        new_vals = []
        for inp_id, cur_val in zip(all_ids, all_vals):
            idx = inp_id['index']  # es. 'P1-Az. ACWI'
            if idx.startswith('P1-'):
                asset = idx[3:]
                new_vals.append(w1.get(asset, 0) if w1 else cur_val)
            elif idx.startswith('P2-'):
                asset = idx[3:]
                new_vals.append(w2.get(asset, 0) if w2 else cur_val)
            elif idx.startswith('P3-'):
                asset = idx[3:]
                new_vals.append(w3.get(asset, 0) if w3 else cur_val)
            else:
                new_vals.append(cur_val)

        imported = [k for k in ['F1','F2','F3'] if k in ports]
        return w1 or no_update, w2 or no_update, w3 or no_update, new_vals, f'✓ Importato: {", ".join(imported)}'
    except Exception as e:
        return no_update, no_update, no_update, all_vals, f'⚠ Errore: {e}'


# ═════════════════════════════════════════════════════════════════════════════
# IMPORTA / ESPORTA PORTAFOGLIO — profili condivisi (sessions_manager)
# ═════════════════════════════════════════════════════════════════════════════
_PIO_OVERLAY = {'position': 'fixed', 'top': '0', 'left': '0', 'width': '100%',
                'height': '100%', 'z-index': '9000', 'background': 'rgba(0,0,0,0.45)',
                'align-items': 'center', 'justify-content': 'center'}

@app.callback(
    Output('pio-overlay',     'style'),
    Output('pio-exp-profile', 'options'),
    Output('pio-imp-profile', 'options'),
    Input('port-io-btn', 'n_clicks'),
    Input('pio-close',   'n_clicks'),
    prevent_initial_call=True,
)
def toggle_pio(open_n, close_n):
    if callback_context.triggered_id == 'port-io-btn':
        opts = [{'label': a, 'value': a} for a in _sm.list_analyses(_get_username())]
        return {**_PIO_OVERLAY, 'display': 'flex'}, opts, opts
    return {**_PIO_OVERLAY, 'display': 'none'}, no_update, no_update


# Reset dei campi del dialogo ad ogni apertura (evita stato vecchio)
@app.callback(
    Output('pio-mode',        'value',    allow_duplicate=True),
    Output('pio-imp-profile', 'value',    allow_duplicate=True),
    Output('pio-imp-status',  'children', allow_duplicate=True),
    Output('pio-exp-status',  'children', allow_duplicate=True),
    Output('pio-exp-new',     'value',    allow_duplicate=True),
    Output('pio-exp-profile', 'value',    allow_duplicate=True),
    Input('port-io-btn', 'n_clicks'),
    prevent_initial_call=True,
)
def pio_reset(n):
    if not n:
        raise PreventUpdate
    return 'export', None, '', '', '', None


@app.callback(
    Output('pio-export-view', 'style'),
    Output('pio-import-view', 'style'),
    Input('pio-mode', 'value'),
)
def pio_switch_view(mode):
    if mode == 'import':
        return {'display': 'none'}, {'display': 'block'}
    return {'display': 'block'}, {'display': 'none'}


@app.callback(
    Output('pio-exp-status',  'children'),
    Output('pio-exp-profile', 'options', allow_duplicate=True),
    Output('pio-imp-profile', 'options', allow_duplicate=True),
    Output('pio-exp-new',     'value'),
    Input('pio-exp-btn', 'n_clicks'),
    State('pio-exp-col',     'value'),
    State({'type': 'weight-input', 'index': ALL}, 'id'),
    State({'type': 'weight-input', 'index': ALL}, 'value'),
    State('pio-exp-profile', 'value'),
    State('pio-exp-new',     'value'),
    prevent_initial_call=True,
)
def pio_export(n, col, all_ids, all_vals, ana_sel, ana_new):
    if not n:
        raise PreventUpdate
    _u = _get_username()
    # Nome analisi: nuovo (prevale) o esistente da sovrascrivere
    name = (ana_new or '').strip() or (ana_sel or '').strip()
    if not name:
        return '⚠ Scrivi un nome nuovo o scegli un\'analisi da sovrascrivere', no_update, no_update, no_update

    col = col if col in ('P1', 'P2', 'P3') else 'P1'
    # 1) FONTE DI VERITÀ: current.json — sincronizzato da tutte le tab
    #    (la griglia del Portafoglio è obsoleta se hai calcolato in Frontiera).
    ns = _read_user_json(_u) or {}
    weights = {a: float(v.get(col, 0) or 0) for a, v in ns.items() if v.get(col, 0)}
    # 2) Fallback: griglia corrente (se current.json non ha pesi per quella colonna)
    if not weights:
        for inp_id, val in zip(all_ids or [], all_vals or []):
            idx = inp_id['index']
            if idx.startswith(col + '-') and val:
                try:
                    weights[idx[3:]] = float(val)
                except (TypeError, ValueError):
                    pass
    print(f"[PIO-EXPORT] col={col} | current.json+griglia={len(weights)} asset "
          f"{list(weights.items())[:4]}", flush=True)
    if not weights:
        return f'⚠ La colonna {col} non ha pesi da esportare', no_update, no_update, no_update

    # Meta autosufficiente: ticker+valuta di ogni asset (da current.json) per poter
    # ri-aggiungere/riscaricare gli asset mancanti al momento dell'import.
    ns = _read_user_json(_u) or {}
    meta = {a: {'ticker': (ns.get(a, {}) or {}).get('ticker', ''),
                'valuta': (ns.get(a, {}) or {}).get('currency', 'EUR')}
            for a in weights}
    ok = _sm.save_analysis(_u, name, weights, meta=meta)
    opts = [{'label': a, 'value': a} for a in _sm.list_analyses(_u)]
    if ok:
        return (f'✅ Colonna {col} salvata nell\'analisi "{name}" ({len(weights)} asset)',
                opts, opts, '')
    return '⚠ Errore durante l\'esportazione', no_update, no_update, no_update


def _import_add_missing_thread(username, dl_tickers, dl_descr, dl_valuta,
                               all_descr, target, full_weights, keep):
    """Thread: scarica+merge gli asset mancanti, poi applica i pesi alla colonna target."""
    start = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    try:
        if dl_tickers:
            _do_gestisci_download(dl_tickers, dl_descr, dl_valuta, start,
                                  username, 'ETF.xlsx', all_descr=all_descr)
        w = {'P1': dict(keep.get('P1', {})), 'P2': dict(keep.get('P2', {})),
             'P3': dict(keep.get('P3', {}))}
        w[target] = full_weights
        _update_user_json(weights=w, username=username)
        print(f"✓ Import con download: +{len(dl_tickers)} asset, pesi su {target}")
    except Exception as e:
        print(f"⚠ Import add-missing fallito: {e}")
        with _DL_LOCK:
            _DL_STATE['status'] = 'error'


@app.callback(
    Output('weights-store-P1', 'data', allow_duplicate=True),
    Output('weights-store-P2', 'data', allow_duplicate=True),
    Output('weights-store-P3', 'data', allow_duplicate=True),
    Output({'type': 'weight-input', 'index': ALL}, 'value', allow_duplicate=True),
    Output('pio-imp-status', 'children'),
    Output('pio-overlay', 'style', allow_duplicate=True),
    Output('refresh-poll-interval',  'disabled',    allow_duplicate=True),
    Output('refresh-poll-interval',  'n_intervals', allow_duplicate=True),
    Output('progress-modal-overlay', 'style',       allow_duplicate=True),
    Output('refresh-data-btn',       'disabled',    allow_duplicate=True),
    Input('pio-imp-btn', 'n_clicks'),
    State('pio-imp-profile', 'value'),
    State('pio-imp-target',  'value'),
    State('weights-store-P1', 'data'),
    State('weights-store-P2', 'data'),
    State('weights-store-P3', 'data'),
    State({'type': 'weight-input', 'index': ALL}, 'id'),
    State({'type': 'weight-input', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def pio_import(n, analysis, target, p1d, p2d, p3d, all_ids, all_vals):
    _NU4 = (no_update, no_update, no_update, no_update)  # poll/progress (caso immediato)
    if not n:
        raise PreventUpdate
    if not analysis:
        return (no_update, no_update, no_update, no_update,
                "⚠ Scegli un'analisi da importare", no_update, *_NU4)
    _u = _get_username()
    target = target if target in ('P1', 'P2', 'P3') else 'P1'
    imported = {a: float(v) for a, v in (_sm.get_analysis(_u, analysis) or {}).items()}
    if not imported:
        return (no_update, no_update, no_update, no_update,
                '⚠ Analisi vuota', no_update, *_NU4)

    # Asset attualmente nel dataset: fonte di verità current.json (la griglia può
    # essere obsoleta se hai lavorato in un altro tab). Fallback sulle celle griglia.
    current_assets = set((_read_user_json(_u) or {}).keys())
    if not current_assets:
        current_assets = {d['index'][3:] for d in (all_ids or []) if d['index'].startswith('P1-')}
    missing = [a for a in imported if a not in current_assets]

    # ── CASO 1: tutti gli asset sono presenti → carica subito ─────────────────
    if not missing:
        slot = {'P1': dict(p1d or {}), 'P2': dict(p2d or {}), 'P3': dict(p3d or {})}
        slot[target] = imported
        new_vals = []
        for inp_id, curv in zip(all_ids or [], all_vals or []):
            idx = inp_id['index']
            if idx.startswith(target + '-'):
                new_vals.append(imported.get(idx[3:], 0))
            else:
                new_vals.append(curv)
        _update_user_json(weights={'P1': slot['P1'], 'P2': slot['P2'], 'P3': slot['P3']},
                          username=_u)
        msg = f'✓ Analisi "{analysis}" importata in {target} ({len(imported)} asset)'
        return (slot['P1'], slot['P2'], slot['P3'], new_vals, msg,
                {**_PIO_OVERLAY, 'display': 'none'}, *_NU4)

    # ── CASO 2: alcuni asset mancano dal dataset → ri-aggiungili e scaricali ──
    meta = _sm.get_analysis_meta(_u, analysis) or {}
    dl_descr   = [a for a in missing if (meta.get(a) or {}).get('ticker')]
    dl_tickers = [meta[a]['ticker'] for a in dl_descr]
    dl_valuta  = [(meta.get(a) or {}).get('valuta', 'EUR') for a in dl_descr]
    no_ticker  = [a for a in missing if not (meta.get(a) or {}).get('ticker')]

    if not dl_tickers:
        # Nessun ticker disponibile (analisi vecchia senza meta): carica solo i presenti
        present = {a: w for a, w in imported.items() if a in current_assets}
        slot = {'P1': dict(p1d or {}), 'P2': dict(p2d or {}), 'P3': dict(p3d or {})}
        slot[target] = present
        new_vals = [present.get(d['index'][3:], 0) if d['index'].startswith(target + '-')
                    else cv for d, cv in zip(all_ids or [], all_vals or [])]
        _update_user_json(weights={'P1': slot['P1'], 'P2': slot['P2'], 'P3': slot['P3']},
                          username=_u)
        msg = (f'⚠ {len(missing)} asset non nel portafoglio e senza ticker salvato: '
               f'caricati solo i {len(present)} presenti. Ri-esporta l\'analisi per includerli.')
        return (slot['P1'], slot['P2'], slot['P3'], new_vals, msg,
                {**_PIO_OVERLAY, 'display': 'none'}, *_NU4)

    # Mantieni le altre colonne; la target verrà riempita coi pesi completi dopo il download
    keep = {'P1': dict(p1d or {}), 'P2': dict(p2d or {}), 'P3': dict(p3d or {})}
    keep[target] = {}
    all_descr = list(dict.fromkeys(list(current_assets) + dl_descr))

    _cl_clear(_u)  # così il poll usa _DL_STATE (non il buffer cliente)
    with _DL_LOCK:
        _DL_STATE.update({'status': 'running', 'current': 0,
                          'total': len(dl_tickers), 'errors': []})
    threading.Thread(
        target=_import_add_missing_thread,
        args=(_u, dl_tickers, dl_descr, dl_valuta, all_descr, target, imported, keep),
        daemon=True,
    ).start()

    extra = f' ({len(no_ticker)} senza ticker, esclusi)' if no_ticker else ''
    msg = f'⏳ Aggiungo {len(dl_tickers)} asset mancanti e scarico i dati…{extra}'
    # Non imposto i pesi ora: il download + poll aggiornano griglia e pesi al termine
    return (no_update, no_update, no_update, no_update, msg,
            {**_PIO_OVERLAY, 'display': 'none'},
            False, 0, _MODAL_SHOWN, True)


# ── Rinomina l'analisi selezionata ───────────────────────────────────────────
@app.callback(
    Output('pio-exp-profile', 'options', allow_duplicate=True),
    Output('pio-imp-profile', 'options', allow_duplicate=True),
    Output('pio-imp-profile', 'value',   allow_duplicate=True),
    Output('pio-rename-input', 'value'),
    Output('pio-manage-status', 'children'),
    Input('pio-rename-btn', 'n_clicks'),
    State('pio-imp-profile', 'value'),
    State('pio-rename-input', 'value'),
    prevent_initial_call=True,
)
def pio_rename(n, old, new):
    if not n:
        raise PreventUpdate
    if not old:
        return no_update, no_update, no_update, no_update, "⚠ Seleziona prima un'analisi da rinominare"
    new = (new or '').strip()
    if not new:
        return no_update, no_update, no_update, no_update, '⚠ Scrivi il nuovo nome'
    _u = _get_username()
    ok = _sm.rename_analysis(_u, old, new)
    opts = [{'label': a, 'value': a} for a in _sm.list_analyses(_u)]
    if ok:
        return opts, opts, new, '', f'✏️ "{old}" rinominata in "{new}"'
    return no_update, no_update, no_update, no_update, '⚠ Rinomina non riuscita'


# ── Cancella l'analisi selezionata ───────────────────────────────────────────
@app.callback(
    Output('pio-exp-profile', 'options', allow_duplicate=True),
    Output('pio-imp-profile', 'options', allow_duplicate=True),
    Output('pio-imp-profile', 'value',   allow_duplicate=True),
    Output('pio-manage-status', 'children', allow_duplicate=True),
    Input('pio-del-btn', 'n_clicks'),
    State('pio-imp-profile', 'value'),
    prevent_initial_call=True,
)
def pio_delete(n, name):
    if not n:
        raise PreventUpdate
    if not name:
        return no_update, no_update, no_update, "⚠ Seleziona prima un'analisi da cancellare"
    _u = _get_username()
    ok = _sm.delete_analysis(_u, name)
    opts = [{'label': a, 'value': a} for a in _sm.list_analyses(_u)]
    if ok:
        return opts, opts, None, f'🗑 Analisi "{name}" cancellata'
    return no_update, no_update, no_update, '⚠ Cancellazione non riuscita'


# ── Cancella l'analisi selezionata DALLA VISTA ESPORTA ───────────────────────
@app.callback(
    Output('pio-exp-profile', 'options', allow_duplicate=True),
    Output('pio-imp-profile', 'options', allow_duplicate=True),
    Output('pio-exp-profile', 'value',   allow_duplicate=True),
    Output('pio-exp-status',  'children', allow_duplicate=True),
    Input('pio-exp-del-btn', 'n_clicks'),
    State('pio-exp-profile', 'value'),
    prevent_initial_call=True,
)
def pio_export_delete(n, name):
    if not n:
        raise PreventUpdate
    if not name:
        return no_update, no_update, no_update, "⚠ Seleziona prima un'analisi da cancellare nel menu sopra"
    _u = _get_username()
    ok = _sm.delete_analysis(_u, name)
    opts = [{'label': a, 'value': a} for a in _sm.list_analyses(_u)]
    if ok:
        return opts, opts, None, f'🗑 Analisi "{name}" cancellata'
    return no_update, no_update, no_update, '⚠ Cancellazione non riuscita'


# ── Azzera i pesi P1/P2/P3 (svuota i portafogli correnti) ─────────────────────
@app.callback(
    Output('weights-store-P1', 'data', allow_duplicate=True),
    Output('weights-store-P2', 'data', allow_duplicate=True),
    Output('weights-store-P3', 'data', allow_duplicate=True),
    Output({'type': 'weight-input', 'index': ALL}, 'value', allow_duplicate=True),
    Output('pio-manage-status', 'children', allow_duplicate=True),
    Output('pio-overlay', 'style', allow_duplicate=True),
    Input('pio-reset-cols-btn', 'n_clicks'),
    State({'type': 'weight-input', 'index': ALL}, 'id'),
    prevent_initial_call=True,
)
def pio_reset_cols(n, all_ids):
    if not n:
        raise PreventUpdate
    all_ids = all_ids or []
    new_vals = [0 for _ in all_ids]  # azzera tutte le celle P1/P2/P3
    _update_user_json(weights={'P1': {}, 'P2': {}, 'P3': {}}, username=_get_username())
    return ({}, {}, {}, new_vals, '🧹 P1/P2/P3 azzerati',
            {**_PIO_OVERLAY, 'display': 'none'})


# ─────────────────────────────────────────────────────────────────────────────
# Callback: scarica template ticker Excel
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('download-template', 'data'),
    Input('btn-download-template', 'n_clicks'),
    prevent_initial_call=True,
)
def download_template(n_clicks):
    # Template generato dal modulo condiviso data_core (uguale in Analisi Tattica)
    return dcc.send_bytes(lambda b: b.write(dc.template_bytes()), 'template_portafoglio.xlsx')


# ─────────────────────────────────────────────────────────────────────────────
# Callback: benchmark dropdown popolato dopo caricamento dati
# ─────────────────────────────────────────────────────────────────────────────
# Benchmark scelto all'apertura di Analisi Portafoglio, uno per file: vale il primo
# nome (DESCRIZIONE dell'xlsx) presente nel file. Confronto per inizio del nome,
# così «Crude Oil» (WTI, CL=F) regge al cambio di mese del contratto; il Brent si
# chiama «Brent Crude Oil…» e non viene preso. Nessuna corrispondenza: primo asset.
_PF_BENCH_PREDEFINITI = (
    'Az. ACWI',      # ETF
    'Bitcoin USD',   # CRIPTO
    'EUR/USD',       # VALUTE
    'Crude Oil',     # COMMODITIES (petrolio WTI)
)


@app.callback(
    Output('benchmark-selector', 'options'),
    Output('benchmark-selector', 'value'),
    Input('asset-checklist', 'data'),
    State('benchmark-selector', 'value'),
)
def update_benchmark_options(options_tickers, current_value):
    if not options_tickers:
        return [], None
    portfolio_opts = [
        {'label': '── Portafoglio P1', 'value': 'Port1'},
        {'label': '── Portafoglio P2', 'value': 'Port2'},
        {'label': '── Portafoglio P3', 'value': 'Port3'},
    ]
    all_options = portfolio_opts + options_tickers
    if current_value and any(opt['value'] == current_value for opt in all_options):
        return all_options, current_value
    # Predefinito: quello del file (ACWI, Bitcoin, EUR/USD, WTI); altrimenti il primo asset.
    for nome in _PF_BENCH_PREDEFINITI:
        for opt in options_tickers:
            if str(opt['value']).startswith(nome):
                return all_options, opt['value']
    return all_options, options_tickers[0]['value'] if options_tickers else None


# ─────────────────────────────────────────────────────────────────────────────
# Callback: mostra/nascondi hint Update
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('update-hint', 'style'),
    Input('stock-data',              'data'),
    Input('update-portfolio-button', 'n_clicks'),
)
def toggle_update_hint(stock_data, update_clicks):
    _shown  = {'display': 'block', 'font-size': '9px', 'color': '#c0392b',
                'font-weight': '600', 'padding': '2px 5px 4px 5px',
                'background': '#fdf2f0', 'border-left': '3px solid #c0392b',
                'margin-bottom': '4px', 'border-radius': '0 4px 4px 0'}
    _hidden = {**_shown, 'display': 'none'}
    ctx = callback_context
    triggered = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else ''
    if triggered == 'update-portfolio-button' and update_clicks:
        return _hidden
    if triggered == 'stock-data' and stock_data:
        return _shown
    return _hidden


# Riquadro del nome asset nella griglia: padding fisso, il filo (box-shadow inset)
# lo imposta _pf_colora_nomi, quindi il testo non si sposta quando compare.
_PF_NOME_FILO = {'padding': '3px 6px', 'borderRadius': '5px',
                 'boxSizing': 'border-box', 'boxShadow': 'none'}


# ─────────────────────────────────────────────────────────────────────────────
# Callback: griglia pesi e asset
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('weights-grid-container', 'children'),
    Output('asset-count-display',    'children'),
    Input('update-portfolio-button', 'n_clicks'),
    # stock-data è Input: così alla PRIMA apertura la lista si costruisce una volta
    # sola, quando update_output carica i dati (vedi PreventUpdate sotto). Al RITORNO
    # da un'altra tab lo store riparte vuoto ma la memoria (_DL_BUFFER) è piena, e la
    # lista si ricostruisce da lì all'init (prevent_initial_call=False).
    Input('stock-data',    'data'),
    State('asset-checklist', 'data'),
    State({'type': 'graph-select-checkbox',  'index': ALL}, 'value'),
    State('weights-store-P1', 'data'),
    State('weights-store-P2', 'data'),
    State('weights-store-P3', 'data'),
    State('benchmark-selector', 'value'),
    State('ir-window-input',    'value'),
    State('ir-filter-radio',    'value'),
    prevent_initial_call=False,
)
def generate_asset_and_weight_inputs(update_clicks, stock_data_json, options_tickers,
                                      graph_vals,
                                      saved_p1, saved_p2, saved_p3,
                                      benchmark_value, ir_window, ir_filter):
    _placeholder = html.Div(
        'Carica i dati per visualizzare gli asset',
        style={'color': '#888', 'font-style': 'italic', 'font-size': '11px', 'padding': '12px 8px'}
    )
    # Se stock-data non è nello store, prova direttamente dal buffer in memoria
    # (caso RITORNO da un'altra tab: store vuoto ma dati già caricati).
    if not stock_data_json:
        with _DL_LOCK:
            buf = dict(_DL_BUFFER)
        cr = buf.get('close_returns')
        if cr is not None and not cr.empty:
            stock_data_json = cr.to_json(date_format='iso', orient='split')
            if not options_tickers:
                options_tickers = [{'label': c, 'value': c} for c in cr.columns]
    if not stock_data_json or not options_tickers:
        # PRIMA apertura: né store né memoria hanno dati. Non mostrare il placeholder
        # (sarebbe un render inutile): aspetta che update_output carichi stock-data,
        # il cui cambio (Input) fa ripartire questa callback una sola volta coi dati.
        # Se però è l'utente a premere Update senza dati, il placeholder serve.
        if update_clicks:
            return [_placeholder], ''
        raise PreventUpdate

    # Ripristina selezioni precedenti
    saved_selected = []
    for grp in (graph_vals or []):
        saved_selected.extend(grp)

    asset_names = [option['value'] for option in options_tickers]
    saved_p1 = saved_p1 or {}
    saved_p2 = saved_p2 or {}
    saved_p3 = saved_p3 or {}

    # Ripristina dalla FONTE UNICA (current.json) in modo indipendente: la
    # selezione 📊 (checked) va riletta anche quando ci sono pesi, altrimenti
    # tornando da un'altra tab (es. Correlazioni) le spunte sparirebbero.
    _ns = None
    if not saved_selected:
        _ns = _read_user_json()
        saved_selected = [d for d, v in _ns.items() if v.get('checked')]
    if not saved_p1 and not saved_p2 and not saved_p3:
        if _ns is None:
            _ns = _read_user_json()
        saved_p1 = {d: v.get('P1', 0) for d, v in _ns.items()}
        saved_p2 = {d: v.get('P2', 0) for d, v in _ns.items()}
        saved_p3 = {d: v.get('P3', 0) for d, v in _ns.items()}

    # Calcola AKRatio per colorazione etichette
    assets_above_threshold = set()
    if ir_filter and ir_filter != 'all' and benchmark_value:
        df_all = _get_df(stock_data_json)
        window = ir_window if (ir_window and ir_window > 0) else 30
        if df_all is not None and benchmark_value in df_all.columns:
            threshold = 0.0 if ir_filter == 'gt_0' else -1.0
            benchmark_returns = df_all[benchmark_value].dropna()
            for asset in asset_names:
                if asset == benchmark_value or asset not in df_all.columns:
                    continue
                tail = pd.concat([df_all[asset].dropna(), benchmark_returns], axis=1).dropna().iloc[-window:]
                if len(tail) < window:
                    continue
                ir_val = calculate_rolling_information_ratio(
                    tail.iloc[:, 0], tail.iloc[:, 1], window=window).iloc[-1]
                if pd.notna(ir_val) and ir_val > threshold:
                    assets_above_threshold.add(asset)

    n_total = len(asset_names)
    n_above = len(assets_above_threshold)
    if ir_filter and ir_filter != 'all':
        label = '> 0' if ir_filter == 'gt_0' else '> −1'
        count_text = [
            _pf_info_riga('Numero asset:', f'{n_total}'),
            _pf_info_riga(f'In rosso (AKRatio {label}):', f'{n_above}', '#c0392b'),
        ]
    else:
        count_text = [_pf_info_riga('Numero asset:', f'{n_total}')]

    rows = []

    def _chk(chk_id, opt_val, sel_val, w):
        return html.Div(
            dcc.Checklist(id=chk_id,
                          options=[{'label': '', 'value': opt_val}],
                          value=sel_val,
                          inputStyle={'width': '10px', 'height': '10px',
                                      'cursor': 'pointer', 'margin': '0'},
                          style={'display': 'flex', 'justify-content': 'center',
                                 'align-items': 'center', 'width': '100%'},
                          className='asset-checkbox'),
            style={'width': w, 'height': '22px', 'display': 'flex',
                   'align-items': 'center', 'justify-content': 'center'})

    for asset in asset_names:
        def create_weight_input(portfolio_index, a=asset):
            port_key  = f'P{portfolio_index}'
            saved_val = {1: saved_p1, 2: saved_p2, 3: saved_p3}[portfolio_index].get(a, 0)
            return dcc.Input(
                id={'type': 'weight-input', 'index': f'{port_key}-{a}'},
                type='number', value=saved_val, min=0, max=100, step=0.1, placeholder='0',
                style={'width': '96%', 'text-align': 'right', 'font-size': '11px',
                       'height': '20px', 'padding': '1px 3px', 'box-sizing': 'border-box'}
            )

        asset_val   = [asset]                       if asset in saved_selected else []
        # i fili rosso/blu intorno al nome li mette _pf_colora_nomi (anche al cambio del
        # filtro AKR, senza Update); il testo resta del colore base
        _label_color = '#1a3a5c'

        row_content = html.Div([
            html.Div(
                # id per _pf_colora_nomi: filo rosso col filtro AKR, filo blu se la
                # serie storica non copre il range date (padding fisso: il testo non
                # si sposta quando il filo compare).
                html.Span(asset, id={'type': 'pf-nome-asset', 'index': asset}, style={
                    'color': _label_color, **NOME_ASSET, **_PF_NOME_FILO,
                    'overflow': 'hidden', 'whiteSpace': 'nowrap',
                    'textOverflow': 'ellipsis', 'maxWidth': '100%',
                }),
                **{'data-tooltip': asset, 'data-tooltip-color': _label_color},
                style={'width': _LARG_NOME, 'height': '28px', 'display': 'flex',
                       'alignItems': 'center', 'paddingLeft': '0px',
                       'overflow': 'hidden', 'position': 'relative', 'cursor': 'default'},
            ),
            _chk({'type': 'graph-select-checkbox',  'index': asset}, asset, asset_val, _LARG_CH),
            html.Div(create_weight_input(1), className='weight-input-cell', style={'width': _LARG_PESO}),
            html.Div(create_weight_input(2), className='weight-input-cell', style={'width': _LARG_PESO}),
            html.Div(create_weight_input(3), className='weight-input-cell', style={'width': _LARG_PESO}),
            html.Button('×', id={'type': 'delete-asset-btn', 'index': asset}, n_clicks=0,
                        style={'fontSize': '11px', 'width': '16px', 'height': '16px',
                               'background': 'none', 'border': '1px solid #ddd',
                               'color': '#bbb', 'cursor': 'pointer', 'borderRadius': '2px',
                               'padding': '0', 'flexShrink': '0', 'lineHeight': '14px',
                               'marginLeft': '2px'}),
        ], style={'display': 'flex', 'align-items': 'center', 'border-bottom': '1px dotted #eee'})
        rows.append(row_content)

    # Righe portafogli P1/P2/P3
    def _pchk(chk_id, opt_val, sel_val, w):
        return html.Div(
            dcc.Checklist(id=chk_id,
                          options=[{'label': '', 'value': opt_val}],
                          value=sel_val,
                          inputStyle={'width': '10px', 'height': '10px',
                                      'cursor': 'pointer', 'margin': '0'},
                          style={'display': 'flex', 'justify-content': 'center',
                                 'align-items': 'center', 'width': '100%'}),
            style={'width': w, 'height': '22px', 'display': 'flex',
                   'align-items': 'center', 'justify-content': 'center'})

    for portfolio_num in [1, 2, 3]:
        portfolio_name  = f'Port{portfolio_num}'
        port_val        = [portfolio_name] if portfolio_name in saved_selected else []

        portfolio_row = html.Div([
            html.Div(
                html.Span(portfolio_name, style={
                    'color': '#0066cc', **NOME_ASSET,
                    'overflow': 'hidden', 'whiteSpace': 'nowrap',
                    'textOverflow': 'ellipsis', 'maxWidth': '100%',
                }),
                **{'data-tooltip': portfolio_name, 'data-tooltip-color': '#0066cc'},
                style={'width': _LARG_NOME, 'height': '28px', 'display': 'flex',
                       'alignItems': 'center', 'paddingLeft': '4px',
                       'overflow': 'hidden', 'position': 'relative', 'cursor': 'default'}),
            _pchk({'type': 'graph-select-checkbox',  'index': portfolio_name}, portfolio_name, port_val, _LARG_CH),
            html.Div('', style={'width': _LARG_PESO}),
            html.Div('', style={'width': _LARG_PESO}),
            html.Div('', style={'width': _LARG_PESO}),
        ], style={'display': 'flex', 'align-items': 'center', 'border-bottom': '1px dotted #eee',
                  'background-color': '#f0f0f0'})
        rows.append(portfolio_row)

    return rows, count_text


# ─────────────────────────────────────────────────────────────────────────────
# Callback: raccoglie asset selezionati nello store globale
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('global-assets-selected', 'data'),
    Input({'type': 'graph-select-checkbox', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def collect_selected_assets(all_values):
    selected = [v[0] for v in all_values if v]
    # Un asset tolto dalla selezione esce anche dalla memoria della legenda:
    # rimesso più avanti, ricompare acceso invece che ancora spento.
    try:
        prima = {d for d, v in _read_user_json().items()
                 if isinstance(v, dict) and v.get('checked')}
        tolti = prima - set(selected)
        if tolti:
            _dimentica_nascosti('controls-and-graph',
                                set().union(*(_pf_nomi_legenda(a) for a in tolti)))
    except Exception as e:
        print(f"⚠ [legenda] pulizia asset tolti: {e}", flush=True)
    _update_user_json(checked=selected)
    return selected


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks: pulsanti cancella colonna
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Callback: colore dei nomi asset nella griglia
#   filo rosso = AKRatio sopra la soglia del filtro AKR (solo con «>−1» o «>0»; con «Tutti» mai)
#   filo blu   = serie storica che non copre il range date scelto (parte dopo o finisce prima)
#   entrambi   = filo rosso fuori e blu dentro; il testo resta sempre del colore base
# Passandoci sopra, il popup del nome (data-tooltip sullo Span, che vince su quello del
# Div intorno) dice perché: da quando parte la serie, e il valore dell'AKRatio.
# Stesso blu della Frontiera (_FE_BLU_STORIA in frontiera-efficiente/app.py).
# ─────────────────────────────────────────────────────────────────────────────
_PF_ROSSO = '#c0392b'
_PF_BLU_STORIA = '#1d6fe0'
_PF_NOME_BASE = '#1a3a5c'


def _pf_fili(rosso, blu):
    """Fili intorno al nome (box-shadow inset: dentro il riquadro, quindi la cella
    stretta con overflow hidden non li taglia). Entrambi: rosso fuori, blu dentro."""
    if rosso and blu:
        return (f'inset 0 0 0 1.5px {_PF_ROSSO}, inset 0 0 0 2.5px #fff, '
                f'inset 0 0 0 4px {_PF_BLU_STORIA}')
    if rosso:
        return f'inset 0 0 0 1.5px {_PF_ROSSO}'
    if blu:
        return f'inset 0 0 0 1.5px {_PF_BLU_STORIA}'
    return 'none'
_PF_STORIA_TOLLERANZA = pd.Timedelta(days=7)   # weekend, festivi, date di inizio non di borsa


def _pf_akr_sopra_soglia(df, benchmark, finestra, filtro):
    """{asset: ultimo AKRatio} per gli asset sopra la soglia del filtro AKR
    (stesso calcolo di generate_asset_and_weight_inputs)."""
    if not filtro or filtro == 'all' or not benchmark or benchmark not in df.columns:
        return {}
    finestra = finestra if (finestra and finestra > 0) else 30
    soglia = 0.0 if filtro == 'gt_0' else -1.0
    bench = df[benchmark].dropna()
    sopra = {}
    for a in df.columns:
        if a == benchmark:
            continue
        coda = pd.concat([df[a].dropna(), bench], axis=1).dropna().iloc[-finestra:]
        if len(coda) < finestra:
            continue
        v = calculate_rolling_information_ratio(coda.iloc[:, 0], coda.iloc[:, 1],
                                                window=finestra).iloc[-1]
        if pd.notna(v) and v > soglia:
            sopra[a] = float(v)
    return sopra


@app.callback(
    Output({'type': 'pf-nome-asset', 'index': ALL}, 'style'),
    Output({'type': 'pf-nome-asset', 'index': ALL}, 'data-tooltip'),
    Output({'type': 'pf-nome-asset', 'index': ALL}, 'data-tooltip-color'),
    Output('asset-count-display', 'children', allow_duplicate=True),
    Input('dr-start-tab1', 'date'),
    Input('dr-end-tab1',   'date'),
    Input('weights-grid-container', 'children'),
    Input('ir-filter-radio',    'value'),
    Input('benchmark-selector', 'value'),
    Input('ir-window-input',    'value'),
    State('stock-data', 'data'),
    State({'type': 'pf-nome-asset', 'index': ALL}, 'id'),
    State({'type': 'pf-nome-asset', 'index': ALL}, 'style'),
    prevent_initial_call=True,
)
def _pf_colora_nomi(start, end, _griglia, filtro, benchmark, finestra, stock_data, ids, stili):
    """Senza l'avviso blu gli anni mancanti di una serie corta conterebbero come
    rendimento 0 senza che nulla lo dica (vedi _buyhold_cum)."""
    if not ids:
        raise PreventUpdate
    df = _get_df(stock_data)
    if df is None or df.empty:
        with _DL_LOCK:
            df = _DL_BUFFER.get('close_returns')
    if df is None or df.empty:
        raise PreventUpdate
    akr = _pf_akr_sopra_soglia(df, benchmark, finestra, filtro)
    ini = max(pd.Timestamp(start[:10]), df.index.min()) if start else df.index.min()
    fin = min(pd.Timestamp(end[:10]), df.index.max()) if end else df.index.max()
    g = lambda t: t.strftime('%d/%m/%Y')
    etichetta = '> 0' if filtro == 'gt_0' else '> −1'
    nuovi, popup, colori = [], [], []
    n_rossi = n_blu = 0
    for i, st in zip(ids, stili):
        st = dict(st or {})
        a = i['index']
        righe = []
        corta = False
        if a in df.columns:
            tutta = df[a].dropna()
            serie = tutta.loc[ini:fin]
            if tutta.empty or serie.empty:
                corta = True
                righe.append(f'nessun dato fra il {g(ini)} e il {g(fin)}')
            else:
                if serie.index[0] > ini + _PF_STORIA_TOLLERANZA:
                    corta = True
                    righe.append(f'serie storica dal {g(tutta.index[0])} '
                                 f'(il range parte dal {g(ini)})')
                if serie.index[-1] < fin - _PF_STORIA_TOLLERANZA:
                    corta = True
                    righe.append(f'dati fermi al {g(serie.index[-1])} '
                                 f'(il range finisce il {g(fin)})')
        if a in akr:
            righe.insert(0, f'AKRatio {akr[a]:.2f} ({etichetta})')
        # Testo sempre del colore base; le condizioni sono fili intorno al nome, così si
        # distinguono tutte e quattro le combinazioni. Bordo del popup: rosso se c'è
        # l'AKR, altrimenti blu.
        colore = _PF_ROSSO if a in akr else (_PF_BLU_STORIA if corta else _PF_NOME_BASE)
        n_rossi += a in akr
        n_blu += corta
        st['color'] = _PF_NOME_BASE
        st['boxShadow'] = _pf_fili(a in akr, corta)
        st.pop('--pf-base', None)
        nuovi.append(st)
        popup.append(f'{a} — ' + '; '.join(righe) if righe else None)
        colori.append(colore)
    conta = [_pf_info_riga('Numero asset:', f'{len(ids)}')]
    if filtro and filtro != 'all':
        conta.append(_pf_info_riga(f'Filo rosso (AKRatio {etichetta}):', f'{n_rossi}', _PF_ROSSO))
    if n_blu:
        conta.append(_pf_info_riga('Filo blu (serie storica più corta del range):',
                                   f'{n_blu}', _PF_BLU_STORIA))
    return nuovi, popup, colori, conta


# Righe dei portafogli nella griglia (hanno la spunta CH ma non sono asset).
_PF_RIGHE_PORTAFOGLIO = {'Port1', 'Port2', 'Port3'}


@app.callback(
    Output({'type': 'graph-select-checkbox', 'index': ALL}, 'value'),
    Input('deselect-all-tickers', 'n_clicks'),
    State({'type': 'graph-select-checkbox', 'index': ALL}, 'id'),
    State({'type': 'graph-select-checkbox', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def deselect_all_tickers(n, ids, vals):
    """☑ di CH: se qualcosa è spuntato toglie tutto; se non c'è niente spunta tutti
    gli asset (le righe Port1–3 no: senza pesi non avrebbero una curva)."""
    if not n: raise PreventUpdate
    if any(v for v in vals):
        return [[] for _ in vals]
    return [[] if i['index'] in _PF_RIGHE_PORTAFOGLIO else [i['index']] for i in ids]


def _pf_equipesa(n):
    """n pesi uguali che sommano esattamente 100 (passo 0,1 dei campi): lo scarto
    dell'arrotondamento si distribuisce un decimo per asset sui primi (42 asset:
    34 al 2,4% e 8 al 2,3%)."""
    q, r = divmod(1000, n)
    return [(q + 1) / 10 if k < r else q / 10 for k in range(n)]


@app.callback(
    Output({'type': 'weight-input', 'index': ALL}, 'value'),
    Input('reset-p1-tab1', 'n_clicks'),
    Input('reset-p2-tab1', 'n_clicks'),
    Input('reset-p3-tab1', 'n_clicks'),
    State({'type': 'weight-input', 'index': ALL}, 'id'),
    State({'type': 'weight-input', 'index': ALL}, 'value'),
    State({'type': 'graph-select-checkbox', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def reset_portfolio_weights(n1, n2, n3, all_ids, all_vals, ch_vals):
    """☑ di P1/P2/P3: se la colonna ha pesi li azzera; se è già tutta a zero dà
    pesi uguali agli asset spuntati in CH."""
    prefix = {'reset-p1-tab1': 'P1-', 'reset-p2-tab1': 'P2-',
              'reset-p3-tab1': 'P3-'}.get(callback_context.triggered_id)
    if not prefix:
        raise PreventUpdate
    colonna = [k for k, i in enumerate(all_ids) if i['index'].startswith(prefix)]
    nuovi = list(all_vals)
    if any((all_vals[k] or 0) != 0 for k in colonna):
        for k in colonna:
            nuovi[k] = 0
        return nuovi
    spuntati = {v[0] for v in (ch_vals or []) if v} - _PF_RIGHE_PORTAFOGLIO
    scelti = [k for k in colonna if all_ids[k]['index'][len(prefix):] in spuntati]
    if not scelti:
        raise PreventUpdate
    for k, peso in zip(scelti, _pf_equipesa(len(scelti))):
        nuovi[k] = peso
    return nuovi


# ─────────────────────────────────────────────────────────────────────────────
# Callback: somme pesi
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('sum-p1-display', 'children'),
    Output('sum-p2-display', 'children'),
    Output('sum-p3-display', 'children'),
    Output('sum-p1-display', 'style'),
    Output('sum-p2-display', 'style'),
    Output('sum-p3-display', 'style'),
    Output('weights-store-P1', 'data'),
    Output('weights-store-P2', 'data'),
    Output('weights-store-P3', 'data'),
    Input({'type': 'weight-input', 'index': ALL}, 'value'),
    State({'type': 'weight-input', 'index': ALL}, 'id'),
    State('weights-store-P1', 'data'),
    State('weights-store-P2', 'data'),
    State('weights-store-P3', 'data'),
    prevent_initial_call=True,
)
def update_portfolio_weights(all_input_values, all_input_ids, p1_data, p2_data, p3_data):
    p1 = dict(p1_data or {})
    p2 = dict(p2_data or {})
    p3 = dict(p3_data or {})

    for val, inp_id in zip(all_input_values, all_input_ids):
        idx = inp_id['index']
        if idx.startswith('P1-'):
            p1[idx[3:]] = val or 0
        elif idx.startswith('P2-'):
            p2[idx[3:]] = val or 0
        elif idx.startswith('P3-'):
            p3[idx[3:]] = val or 0

    sum1 = sum(v for v in p1.values() if v)
    sum2 = sum(v for v in p2.values() if v)
    sum3 = sum(v for v in p3.values() if v)

    def _style(s):
        base = {'width': _LARG_PESO, 'text-align': 'right', 'padding-right': '5px',
                'font-size': '10px', 'font-weight': 'bold', 'box-sizing': 'border-box'}
        base['color'] = '#1b7a34' if abs(s - 100) < 0.01 else '#d62728'
        return base

    _update_user_json(weights={'P1': p1, 'P2': p2, 'P3': p3})
    return (f'{sum1:.1f}%', f'{sum2:.1f}%', f'{sum3:.1f}%',
            _style(sum1), _style(sum2), _style(sum3),
            p1, p2, p3)



# ─────────────────────────────────────────────────────────────────────────────
# Legenda: ricorda le serie spente/riaccese dall'utente (vedi _applica_nascosti)
# ─────────────────────────────────────────────────────────────────────────────
# Lato client si traducono gli indici di restyleData in nomi di serie (la figura
# è già nel browser: niente round-trip del grafico intero); lato server si
# aggiorna il file dell'utente.
for _gid in _GRAFICI_CON_MEMORIA:
    app.clientside_callback(
        """
        function(rd, fig) {
            var nu = window.dash_clientside.no_update;
            if (!rd || !fig || !fig.data) return nu;
            var ch = rd[0] || {};
            if (!('visible' in ch)) return nu;
            var vis = ch.visible;
            var idx = rd[1];
            if (!idx) { idx = fig.data.map(function(_, i) { return i; }); }
            var stato = {};
            idx.forEach(function(i, k) {
                var v = Array.isArray(vis) ? vis[k] : vis;
                var t = fig.data[i];
                if (!t || !t.name) return;
                // visible=false arriva solo dalla rimozione di un asset tolto
                // dalla selezione (callback sotto), non da un click in legenda.
                if (v === false) return;
                stato[t.name] = (v !== 'legendonly');
            });
            if (!Object.keys(stato).length) return nu;
            return {stato: stato, t: Date.now()};
        }
        """,
        Output(f'legenda-{_gid}', 'data'),
        Input(_gid, 'restyleData'),
        State(_gid, 'figure'),
        prevent_initial_call=True,
    )


# Asset tolto dalla selezione → la sua curva esce subito dal grafico e dalla
# legenda, senza aspettare Update (che ridisegnerebbe comunque senza). Si spegne
# con visible=false invece di cancellare la traccia: così gli indici di
# restyleData restano allineati alla figura che il callback qui sopra legge.
app.clientside_callback(
    """
    function(sel, ids) {
        var nu = window.dash_clientside.no_update;
        var gd = document.querySelector('#controls-and-graph .js-plotly-plot');
        if (!gd || !gd.data || !ids) return nu;
        var scelti = {};
        (sel || []).forEach(function(a) { scelti[a] = true; });
        var togliere = {};
        ids.forEach(function(id) {
            if (id && !scelti[id.index]) togliere[id.index] = true;
        });
        var idx = [];   // tutte le serie dell'asset (cumulata, indicatori, voce in legenda)
        gd.data.forEach(function(t, i) {
            if (t.legendgroup && togliere[t.legendgroup] && t.visible !== false) idx.push(i);
        });
        if (idx.length) window.Plotly.restyle(gd, {visible: false}, idx);
        return nu;
    }
    """,
    Output('legenda-pulizia', 'data'),
    Input('global-assets-selected', 'data'),
    State({'type': 'graph-select-checkbox', 'index': ALL}, 'id'),
    prevent_initial_call=True,
)


@app.callback(
    [Input(f'legenda-{g}', 'data') for g in _GRAFICI_CON_MEMORIA],
    prevent_initial_call=True,
)
def salva_legenda(*modifiche):
    gid = callback_context.triggered_id
    if not isinstance(gid, str) or not gid.startswith('legenda-'):
        raise PreventUpdate
    gid = gid[len('legenda-'):]
    dato = modifiche[_GRAFICI_CON_MEMORIA.index(gid)] or {}
    stato = dato.get('stato') or {}
    if not stato:
        raise PreventUpdate
    username = _get_username()
    with _NASCOSTI_LOCK:
        tutti = _leggi_nascosti(username)
        nascosti = set(tutti.get(gid, []))
        for nome, visibile in stato.items():
            if visibile:
                nascosti.discard(nome)
            else:
                nascosti.add(nome)
        tutti[gid] = sorted(nascosti)
        try:
            _scrivi_nascosti(username, tutti)
        except Exception as e:
            print(f"⚠ [legenda] salvataggio fallito: {e}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# Callback: seleziona colonna dal click sul grafico
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('selected-column', 'value'),
    Input('update-portfolio-button', 'n_clicks'),
    Input('delete-column-button',    'n_clicks'),
    Input('controls-and-graph',      'clickData'),
    State('controls-and-graph',      'figure'),
    prevent_initial_call=True,
)
def update_selected_column(update_clicks, delete_clicks, clickData, figure):
    ctx = callback_context
    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else ''
    if triggered_id in ('update-portfolio-button', 'delete-column-button'):
        return ''
    if triggered_id == 'controls-and-graph' and clickData and clickData['points']:
        curve_number = clickData['points'][0]['curveNumber']
        if figure and 'data' in figure and curve_number < len(figure['data']):
            return figure['data'][curve_number].get('name', '')
    return ''


# ─────────────────────────────────────────────────────────────────────────────
# Callback: date picker → tab1-slider-store (grafico reagisce al cambio date)
# ─────────────────────────────────────────────────────────────────────────────
def _pf_info_periodo(s, e, ts_min, ts_max):
    """Righe del periodo nel menu «Descrizione dati tabella» (timestamp in secondi)."""
    g = lambda t: pd.Timestamp(t, unit='s').strftime('%d/%m/%Y')
    return [_pf_info_riga('Data iniziale:', g(s)),
            _pf_info_riga('Data finale:', g(e)),
            _pf_info_riga('Dati disponibili:', f'{g(ts_min)} — {g(ts_max)}', '#5a6b85')]


@app.callback(
    Output('dr-start-tab1',     'date'),
    Output('dr-end-tab1',       'date'),
    Output('dr-label-tab1',     'children'),
    Output('tab1-slider-store', 'data'),
    Input('stock-data',         'data'),
    Input('dr-start-tab1',      'date'),
    Input('dr-end-tab1',        'date'),
    prevent_initial_call=False,
)
def sync_date_range(stock_data, start_date, end_date):
    ctx = callback_context
    if not stock_data:
        raise PreventUpdate

    df = _get_df(stock_data)
    if df is None or df.empty:
        raise PreventUpdate

    ts_min = int(df.index.min().timestamp())
    ts_max = int(df.index.max().timestamp())

    # Anche la chiamata iniziale (triggered_id None): sul cellulare stock-data è già
    # pronto quando parte, e prima la data finale restava «oggi» invece dell'ultimo dato.
    if ctx.triggered_id in (None, 'stock-data'):
        # Inizializzazione: la Finestra Temporale condivisa con Frontiera e Style
        # Analysis (sessions/<u>/finestra.json), altrimenti 10 anni fa → ultimo dato,
        # sempre ristretta ai dati. Il tab si ridisegna a ogni ritorno su Analisi, quindi
        # una data cambiata negli altri tab arriva qui.
        d_start, d_end = dc.finestra_iniziale(df.index.min(), df.index.max())
        s = int(pd.Timestamp(d_start).timestamp())
        e = int(pd.Timestamp(d_end).timestamp())
        return d_start, d_end, _pf_info_periodo(s, e, ts_min, ts_max), [s, e]

    # L'utente ha cambiato una delle due date: non riscrivere i picker (evita loop)
    try:
        s = int(pd.Timestamp(start_date).timestamp()) if start_date else ts_min
        e = int(pd.Timestamp(end_date).timestamp())   if end_date   else ts_max
    except Exception:
        s, e = ts_min, ts_max

    s0, e0 = s, e
    s = max(ts_min, min(s, ts_max))
    e = max(ts_min, min(e, ts_max))

    # Data fuori dai dati (anche «oggi» dei calendari ricreati quando il tab si
    # ridisegna dopo questo callback): si riporta sull'ultimo/primo dato, così
    # la data finale mostrata è sempre quella vera, come in Frontiera.
    g = lambda t: pd.Timestamp(t, unit='s').strftime('%Y-%m-%d')
    dc.scrivi_finestra(g(s), g(e), dmax=df.index.max())   # condivisa con Frontiera e Style Analysis
    return (g(s) if s != s0 else no_update, g(e) if e != e0 else no_update,
            _pf_info_periodo(s, e, ts_min, ts_max), [s, e])


# ─────────────────────────────────────────────────────────────────────────────
# Callback: aggiorna grafico principale
# ─────────────────────────────────────────────────────────────────────────────
# Cellulare: colori netti, uno per asset e uguale in tutti e sette i grafici. Il rosso
# resta al benchmark e alla linea evidenziata col clic (rossa, spessore 8).
# Ordinati perché due vicini siano il più diversi possibile; niente pastelli e niente
# rossi (rosso = benchmark e linea cliccata). Valgono anche sul computer.
_PF_COLORI_CELL = ['#0047ff', '#ff8c00', '#00a651', '#9400d3', '#000000', '#00bcd4',
                   '#ff1493', '#8b4513', '#c8a800', '#708090', '#006400', '#000080',
                   '#ff6f61', '#7fff00', '#b03060', '#40e0d0']
_PF_COLORE_BENCH = '#e00000'
# Suffissi con cui update_graph nomina le serie dei sette grafici → nome dell'asset.
_PF_SUFFISSI = (' Cum. Returns', '_AKRatio', ' Sharpe Ratio', ' TEV', ' DrawDown',
                ' Volatilità', ' CVaR90', ' CVaR95')
_PF_NOME_MAX = 16      # caratteri in legenda sul cellulare, poi «…» (due colonne)
_PF_NOME_MAX_PC = 28   # sul computer (margine destro di 220 px)
# Spessore della linea evidenziata in rosso col clic (era 8 px, troppo grossa).
_PF_LARG_EVID = 3.5


def _pf_asset_di(nome):
    for suf in _PF_SUFFISSI:
        if nome.endswith(suf):
            return nome[:-len(suf)]
    return None


def _pf_rgba(hex_col, alfa):
    h = hex_col.lstrip('#')
    return f'rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alfa})'


def _pf_colora_asset(fig, benchmark):
    """Un colore per asset, lo stesso in tutti e sette i grafici (computer e cellulare).
    Prima i grafici sotto prendevano il colore dal primo e, se l'asset lì non c'era,
    uno di ripiego che cambiava da grafico a grafico. Restituisce {asset: colore}."""
    colori = {}
    for tr in fig.data:
        asset = _pf_asset_di(tr.name or '')
        if asset is None:          # segnaposto trasparenti, «Zero Line (IR)»
            continue
        if asset not in colori:
            n_altri = sum(1 for k in colori if k != benchmark)
            colori[asset] = (_PF_COLORE_BENCH if asset == benchmark
                             else _PF_COLORI_CELL[n_altri % len(_PF_COLORI_CELL)])
        c = colori[asset]
        if tr.line.width == _PF_LARG_EVID:     # linea evidenziata col clic: resta rossa
            continue
        tr.line.color = c
        if tr.fill:
            tr.fillcolor = _pf_rgba(c, 0.10)
        tr.hoverlabel.bordercolor = c
    return colori


def _pf_corto(asset, max_car):
    return asset if len(asset) <= max_car else asset[:max_car - 1] + '…'


def _pf_nomi_legenda(asset):
    """Tutti i nomi di serie che appartengono a un asset (serie vere + segnaposto in
    legenda, nelle due lunghezze): servono a dimenticarlo in grafici_nascosti.json."""
    return ({asset + suf for suf in _PF_SUFFISSI}
            | {_pf_corto(asset, _PF_NOME_MAX), _pf_corto(asset, _PF_NOME_MAX_PC)})


def _pf_allinea_gruppi(fig):
    """Dopo _applica_nascosti: un asset è acceso o spento tutto insieme. La memoria può
    contenere serie spente una per una con le vecchie sette legende: se almeno una serie
    dell'asset è accesa si riaccende tutto, altrimenti si spegne anche la voce in legenda."""
    gruppi = {}
    for tr in fig.data:
        if tr.legendgroup:
            gruppi.setdefault(tr.legendgroup, []).append(tr)
    for tracce in gruppi.values():
        vere = [t for t in tracce if not t.showlegend]
        if not vere:
            continue
        spento = all(t.visible == 'legendonly' for t in vere)
        for t in tracce:
            t.visible = 'legendonly' if spento else True


def _pf_legenda_unica(fig, colori, larghezza, cell, larg_grafico=None):
    """Una sola legenda per i sette grafici, una voce per asset: un clic accende o
    spegne l'asset in tutti i grafici (cumulata e indicatori). In cima, su due colonne,
    sul computer e sul cellulare (nomi troncati a _PF_NOME_MAX_PC / _PF_NOME_MAX).
    Le serie vere restano col loro nome completo (lo usano il clic sulla linea, il
    tooltip e la memoria della legenda): in legenda vanno voci-segnaposto vuote, una
    per asset, nello stesso legendgroup delle sue serie. I segnaposto stanno in coda,
    quindi i curveNumber delle serie vere non cambiano."""
    for a in fig.layout.annotations:
        if a.text == 'CVaR (90% / 95%)':
            a.text = 'CVaR (continuo 90%, punteggiato 95%)'
    # Tutte le serie degli asset nella legenda unica: Plotly isola (doppio clic) e
    # accende/spegne solo le serie della legenda su cui si clicca, quindi lasciate
    # nelle vecchie legend2…7 gli indicatori restavano accesi col doppio clic. Le serie
    # di servizio (fondi trasparenti, «Zero Line (IR)») vanno in legend2, che senza
    # voci non si disegna: così il doppio clic non le spegne.
    for tr in fig.data:
        tr.showlegend = False
        asset = _pf_asset_di(tr.name or '')
        if asset is not None:
            tr.legendgroup = asset
            tr.legend = 'legend'
        else:
            tr.legend = 'legend2'
    for asset, c in colori.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='lines',
                                 name=_pf_corto(asset, _PF_NOME_MAX if cell else _PF_NOME_MAX_PC),
                                 legendgroup=asset, showlegend=True, legend='legend',
                                 line=dict(color=c, width=3), hoverinfo='skip'))
    # In cima su due colonne, sul computer come sul cellulare. La larghezza del grafico
    # si ricava da window.innerWidth (pf-larghezza): sul cellulare è tutta la pagina,
    # sul computer la colonna dei grafici ≈ 63,7% della finestra − 10 px (misurato a
    # 1000/1200/1400/1920 px). Si tolgono bordi e barre di scorrimento.
    # La legenda parte dal bordo sinistro della figura, non dall'asse y (x negativo in
    # frazione dell'area del grafico): partendo da x=0 Plotly ha solo l'area del grafico
    # e mette una voce per riga. Larghezza della voce in pixel, senza il simbolo
    # (~40 px); 'fraction' non funzionava. traceorder 'normal' perché con i legendgroup
    # Plotly lascerebbe 10 px fra una voce e l'altra.
    # Plotly mette due voci per riga solo se 2 × (entrywidth + ~40 px di simbolo) sta
    # nell'asse y + area del grafico: senza margine, nel browser da computer ristretto
    # le barre di scorrimento (~15 px l'una) toglievano quei pochi pixel e la legenda
    # tornava su una colonna. Da qui i 17 + 55 px di scorta.
    larghezza = int(larghezza or 1400)
    if cell:
        figura = larghezza - 23 - 17           # bordi della pagina + barre di scorrimento
        ml, mr, font, riga = 40, 10, 10, 19
    elif larg_grafico:
        # misurata dal browser (pf-larg-grafico): esatta anche con le barre di
        # scorrimento sovrapposte del Mac, che la stima sotto non conosce
        figura = int(larg_grafico)
        ml, mr, font, riga = 80, 20, 11, 21
    else:
        figura = int(larghezza * 0.637) - 10 - 17
        ml, mr, font, riga = 80, 20, 11, 21
    fig.update_layout(margin=dict(l=ml, r=mr, b=20))
    if cell:
        # Sul cellulare l'area del grafico è troppo stretta per due voci (da x=0 Plotly
        # ne mette una per riga): la legenda parte dal bordo sinistro della figura.
        area = max(150, figura - ml - mr - 26)
        voce_px = max(80, (figura - 20) // 2 - 55)
        x_leg = -(ml + 18) / area
    else:
        # Sul computer allineata all'area dei grafici sotto, dall'asse y al bordo destro:
        # ogni voce occupa entrywidth + ~46 px (simbolo, spazi, bordo), quindi due voci
        # = area. Plotly va a capo solo oltre il bordo della figura (x=0 + margine
        # destro di 20 px): quel margine è la scorta contro gli arrotondamenti.
        area = max(150, figura - ml - mr)
        voce_px = max(60, (area - 92) // 2)
        x_leg = 0
    # Sopra il titolo «Cumulative Returns» del primo grafico.
    fig.layout.legend = dict(orientation='h', entrywidthmode='pixels', entrywidth=voce_px,
                             traceorder='normal',
                             x=x_leg, xanchor='left', y=1.012, yanchor='bottom',
                             font=dict(size=font), bgcolor='rgba(255,255,255,0.85)',
                             bordercolor='#aed6f1', borderwidth=1)
    # Margine alto = barra di Plotly (~32 px: fotocamera, zoom…) + legenda + titolo:
    # con il solo margine automatico la legenda finiva sotto la barra e un tocco
    # sulla colonna destra premeva «Pan».
    righe = (len(colori) + 1) // 2
    fig.update_layout(margin=dict(t=32 + riga * righe + 14 + 28))


@app.callback(
    Output('controls-and-graph',        'figure'),
    Output('date-values',               'children'),
    Output('insufficient-data-tickers', 'value'),

    Input('update-portfolio-button', 'n_clicks'),
    Input('delete-column-button',    'n_clicks'),
    Input('controls-and-graph',      'clickData'),

    State('dr-start-tab1',           'date'),
    State('dr-end-tab1',             'date'),
    State('tab1-slider-store',       'data'),
    State('global-assets-selected',  'data'),
    State('benchmark-selector',      'value'),
    State('ir-window-input',         'value'),
    State('ak-ma-input',             'value'),
    State('weights-store-P1',        'data'),
    State('weights-store-P2',        'data'),
    State('weights-store-P3',        'data'),
    State('vol-window-input',        'value'),
    State('insufficient-data-store', 'data'),
    State('selected-column',         'value'),
    State('stock-data',              'data'),
    State('rebal-checkbox',          'value'),
    Input('pf-larghezza',            'data'),
    State('pf-larg-grafico',         'data'),
    prevent_initial_call=True,
)
def update_graph(update_clicks, delete_clicks, clickData, picker_start, picker_end, date_range, selected_assets,
                 benchmark_value, ir_window, ak_ma_window,
                 weights_p1_data, weights_p2_data, weights_p3_data, vol_window,
                 insufficient_data, selected_column, stock_data, rebal_value,
                 larghezza=None, larg_grafico=None):

    _cell = bool(larghezza) and larghezza <= _PF_CELL_MAX
    ctx = callback_context
    if not ctx.triggered:
        raise PreventUpdate

    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0]

    if not update_clicks and not delete_clicks and not clickData:
        raise PreventUpdate

    if not stock_data:
        with _DL_LOCK:
            buf = dict(_DL_BUFFER)
        cr = buf.get('close_returns')
        if cr is not None and not cr.empty:
            stock_data = cr.to_json(date_format='iso', orient='split')
        else:
            return {}, 'Nessun dato caricato — clicca ⟳ Aggiorna', ''

    # Tutti gli indicatori per ogni titolo spuntato in CH (prima c'era una spunta per
    # indicatore e per titolo). AKRatio e TEV del benchmark non esistono (contro sé
    # stesso): le serie mancano da df_plot e i cicli sotto le saltano.
    _sel = [a for a in (selected_assets or []) if a]
    selected_irs    = [f'{a}_InformationRatio' for a in _sel]
    selected_sharpe = [f'{a}_Sharpe'           for a in _sel]
    selected_tev    = [f'{a}_TEV'              for a in _sel]
    selected_dd     = [f'{a}_DD'               for a in _sel]
    selected_vol    = [f'{a}_Vol'              for a in _sel]
    selected_var90  = [f'{a}_VaR90'            for a in _sel]
    selected_var95  = [f'{a}_VaR95'            for a in _sel]

    vol_window = vol_window if (vol_window and vol_window > 0) else 30
    ir_window  = ir_window  if (ir_window  and ir_window  > 0) else 30

    close_returns = _get_df(stock_data)

    # Priorità ai valori diretti dei DatePicker (evita race condition con tab1-slider-store)
    if picker_start and picker_end:
        start_date  = pd.to_datetime(picker_start)
        end_date    = pd.to_datetime(picker_end)
        filtered_df = close_returns.loc[start_date:end_date]
    elif date_range and len(date_range) == 2:
        start_date  = pd.to_datetime(date_range[0], unit='s')
        end_date    = pd.to_datetime(date_range[1], unit='s')
        filtered_df = close_returns.loc[start_date:end_date]
    else:
        filtered_df = close_returns
        start_date  = close_returns.index.min()
        end_date    = close_returns.index.max()

    asset_columns      = list(filtered_df.columns)
    df_with_portfolios = filtered_df.copy()

    weights_data_map = {
        'Port1': weights_p1_data,
        'Port2': weights_p2_data,
        'Port3': weights_p3_data,
    }

    def calc_portfolio(df, name, weights_dict, asset_cols):
        weights_dict = weights_dict or {}
        total_w = sum(weights_dict.values())
        normalized = {}
        if total_w > 0:
            for a, w in weights_dict.items():
                if a in asset_cols and w and w > 0:
                    normalized[a] = w / 100.0
        port = pd.Series(0.0, index=df.index, name=name)
        if normalized:
            for a, w in normalized.items():
                if a in df.columns:
                    port += df[a] * w
        return port

    for p_name, w_dict in weights_data_map.items():
        df_with_portfolios[p_name] = calc_portfolio(
            df_with_portfolios, p_name, w_dict, asset_columns)

    if benchmark_value is None or benchmark_value not in df_with_portfolios.columns:
        benchmark_col = df_with_portfolios.columns[0] if not df_with_portfolios.empty else None
    else:
        benchmark_col = benchmark_value

    if benchmark_col is None:
        return {}, 'Nessun dato caricato', ''

    benchmark_returns = df_with_portfolios[benchmark_col]

    # Calcola IR/Sharpe/TEV solo per gli asset effettivamente selezionati
    _need_ir     = {s.replace('_InformationRatio', '') for s in selected_irs    if s}
    _need_sharpe = {si.replace('_Sharpe', '')          for si in selected_sharpe if si}
    _need_tev    = {ti.replace('_TEV', '')             for ti in selected_tev    if ti}

    _extra = {}
    for col in _need_ir:
        if col in df_with_portfolios.columns and col != benchmark_col:
            _extra[f'{col}_InformationRatio'] = calculate_rolling_information_ratio(
                df_with_portfolios[col], benchmark_returns, window=ir_window)
    for col in _need_sharpe:
        if col in df_with_portfolios.columns:
            _extra[f'{col}_SharpeRatio'] = calculate_rolling_sharpe_ratio(
                df_with_portfolios[col], window=ir_window)
    for col in _need_tev:
        if col in df_with_portfolios.columns and col != benchmark_col:
            _extra[f'{col}_TEV'] = calculate_tracking_error_volatility(
                df_with_portfolios[col], benchmark_returns, window=ir_window)

    if _extra:
        df_final = pd.concat([df_with_portfolios,
                               pd.DataFrame(_extra, index=df_with_portfolios.index)], axis=1)
    else:
        df_final = df_with_portfolios

    # Guardia: nessun dato nell'intervallo → grafico vuoto invece di errore
    if df_final is None or len(df_final.index) == 0:
        empty = go.Figure()
        empty.add_annotation(text='Nessun dato nell\'intervallo selezionato',
                             xref='paper', yref='paper', x=0.5, y=0.5,
                             showarrow=False, font=dict(size=13, color='#888'))
        empty.update_layout(paper_bgcolor='white', plot_bgcolor='#f8faff',
                            margin=dict(t=30, b=20, l=40, r=20))
        return empty, '', ''

    # Versione ridotta per il rendering (max 500 punti per trace)
    df_plot = _thin(df_final)

    # Sul cellulare un filo più di spazio: senza legende a destra i grafici si allargano.
    fig = make_subplots(
        rows=7, cols=1, shared_xaxes=False, vertical_spacing=0.04 if _cell else 0.03,
        row_heights=[0.26, 0.12, 0.12, 0.12, 0.12, 0.13, 0.13],
        specs=[[{"secondary_y": False}]] * 7,
        subplot_titles=('Cumulative Returns', 'AKRatio', 'Sharpe Ratio',
                        'TEV', 'DrawDown', 'Volatilità', 'CVaR (90% / 95%)')
    )

    for row in range(1, 8):
        fig.add_trace(
            go.Scatter(x=[df_final.index[0], df_final.index[-1]], y=[0, 0],
                       mode='lines', line=dict(color='rgba(0,0,0,0)'),
                       showlegend=False, hoverinfo='skip'),
            row=row, col=1)

    selected_assets = selected_assets or []

    # Subplot 1: Cumulative Returns
    # Portafogli con ribilanciamento annuale attivo (spunta per-portafoglio): {1,2,3}.
    # Senza spunta il portafoglio è Buy & Hold (comportamento STANDARD della curva).
    _rebal_set = {int(v[-1]) for v in (rebal_value or []) if v and v[-1].isdigit()}

    def _cum_for(col):
        """Cumulata di una colonna, calcolata SEMPRE allo stesso modo sia come curva
        normale sia come benchmark: per i portafogli Buy & Hold (o ribil. annuale se
        spuntato), per gli asset il semplice (1+r).cumprod()-1. Così un portafoglio
        scelto come benchmark mantiene ESATTAMENTE la stessa cumulata di quando è una
        curva normale (prima il benchmark usava un cumprod dei rendimenti pesati — un
        ribilanciamento giornaliero — e la sua curva cambiava forma)."""
        series = df_with_portfolios[col]
        if col.startswith('Port'):
            pnum   = int(col[-1])
            w_dict = {1: weights_p1_data, 2: weights_p2_data, 3: weights_p3_data}.get(pnum, {}) or {}
            active = [a for a, w in w_dict.items() if w and w > 0 and a in filtered_df.columns]
            if active:
                first_valid = filtered_df[active].dropna(how='any').index.min()
                if pd.notna(first_valid):
                    series = series.loc[first_valid:]
                    if pnum in _rebal_set:   # Ribilanciamento annuale (opzione spuntata)
                        bh_cum = _rebalanced_cum(filtered_df.loc[first_valid:, active],
                                                 {a: w_dict[a] for a in active})
                    else:                    # STANDARD: Buy & Hold (metodo B)
                        bh_cum = _buyhold_cum(filtered_df.loc[first_valid:, active],
                                              {a: w_dict[a] for a in active})
                    if bh_cum is not None:
                        return bh_cum
        return (1 + series).cumprod() - 1

    if benchmark_col in selected_assets:
        bench_name = f'{benchmark_col} Cum. Returns'
        is_sel = (selected_column == bench_name)
        bench_cum = _thin(_cum_for(benchmark_col))
        fig.add_trace(go.Scatter(x=bench_cum.index, y=bench_cum,
                                  name=bench_name,
                                  line=dict(color='red', width=_PF_LARG_EVID if is_sel else 2),
                                  legend='legend'), row=1, col=1)
        color_index = 1
    else:
        color_index = 0

    for col in selected_assets:
        if col in df_with_portfolios.columns and col != benchmark_col:
            cum_ret    = _thin(_cum_for(col))
            trace_name = f'{col} Cum. Returns'
            is_sel     = (selected_column == trace_name)
            if is_sel:
                line_dict = dict(color='red', width=_PF_LARG_EVID)
            else:
                tc = color_palette[color_index % len(color_palette)]
                line_dict = dict(color=tc)
                if col.startswith('Port'):
                    line_dict.update({'width': 4, 'dash': 'solid'})
            fig.add_trace(go.Scatter(x=cum_ret.index, y=cum_ret, name=trace_name,
                                      line=line_dict, legend='legend'), row=1, col=1)
            color_index += 1

    # Mappa colore per asset (evita scan O(n²) in ogni subplot successivo)
    _color_map = {}
    for _t in fig.data:
        _nm = _t.name or ''
        if ' Cum. Returns' in _nm:
            _asset = _nm.replace(' Cum. Returns', '')
            try:
                _c = _t.line.color
                if _c:
                    _color_map[_asset] = _c
            except AttributeError:
                pass

    # Subplot 2: AKRatio
    _ak_ma = int(ak_ma_window) if ak_ma_window and int(ak_ma_window) > 1 else 1
    color_index = 0
    for col_ir in selected_irs:
        if col_ir in df_plot.columns:
            orig = col_ir.replace('_InformationRatio', '')
            is_sel = (selected_column == col_ir)
            if is_sel:
                line_dict = dict(color='red', width=_PF_LARG_EVID)
            else:
                tc = _color_map.get(orig, color_palette[color_index % len(color_palette)])
                line_dict = dict(color=tc, width=4 if orig.startswith('Port') else 2.5)
            y_vals = df_plot[col_ir].rolling(_ak_ma, min_periods=1).mean() if _ak_ma > 1 else df_plot[col_ir]
            fig.add_trace(go.Scatter(x=df_plot.index, y=y_vals,
                                      name=col_ir.replace('_InformationRatio', '_AKRatio'),
                                      line=line_dict, legend='legend2'), row=2, col=1)
            color_index += 1
    if selected_irs:
        fig.add_trace(go.Scatter(x=df_plot.index, y=[0]*len(df_plot), name='Zero Line (IR)',
                                  line=dict(color='red', dash='solid', width=2),
                                  showlegend=True, legend='legend2'), row=2, col=1)

    # Subplot 3: Sharpe
    for si in selected_sharpe:
        if si:
            an = si.replace('_Sharpe', '')
            sc = f'{an}_SharpeRatio'
            if sc in df_plot.columns:
                tn    = f'{an} Sharpe Ratio'
                is_sel = (selected_column == tn)
                if is_sel:
                    line_dict = dict(color='red', width=_PF_LARG_EVID)
                else:
                    tc = _color_map.get(an, color_palette[color_index % len(color_palette)])
                    line_dict = dict(color=tc, dash='solid',
                                     width=4 if an.startswith('Port') else 2.5)
                y_vals = df_plot[sc].rolling(_ak_ma, min_periods=1).mean() if _ak_ma > 1 else df_plot[sc]
                fig.add_trace(go.Scatter(x=df_plot.index, y=y_vals, name=tn,
                                          line=line_dict, legend='legend3'), row=3, col=1)

    # Subplot 4: TEV
    for ti in selected_tev:
        if ti:
            an = ti.replace('_TEV', '')
            tc_nm = f'{an}_TEV'
            if tc_nm in df_plot.columns:
                tn    = f'{an} TEV'
                is_sel = (selected_column == tn)
                if is_sel:
                    line_dict = dict(color='red', width=_PF_LARG_EVID)
                else:
                    tc = _color_map.get(an, color_palette[color_index % len(color_palette)])
                    line_dict = dict(color=tc, dash='dash',
                                     width=4 if an.startswith('Port') else 2.5)
                y_vals = df_plot[tc_nm].rolling(_ak_ma, min_periods=1).mean() if _ak_ma > 1 else df_plot[tc_nm]
                fig.add_trace(go.Scatter(x=df_plot.index, y=y_vals, name=tn,
                                          line=line_dict, legend='legend4'), row=4, col=1)

    # Subplot 5: DrawDown
    for di in selected_dd:
        if di:
            an = di.replace('_DD', '')
            if an in df_with_portfolios.columns:
                dds   = _thin(calculate_drawdown(df_with_portfolios[an]))
                tn    = f'{an} DrawDown'
                is_sel = (selected_column == tn)
                if is_sel:
                    line_dict = dict(color='red', width=_PF_LARG_EVID)
                    fillcolor = 'rgba(200,0,0,0.08)'
                else:
                    tc = _color_map.get(an, color_palette[color_index % len(color_palette)])
                    line_dict = dict(color=tc, dash='dot',
                                     width=4 if an.startswith('Port') else 2.5)
                    fillcolor = (tc.replace('rgb', 'rgba').replace(')', ',0.10)')
                                 if tc and tc.startswith('rgb') else 'rgba(200,0,0,0.08)')
                fig.add_trace(go.Scatter(x=dds.index, y=dds, name=tn,
                                          line=line_dict, legend='legend5',
                                          fill='tozeroy', fillcolor=fillcolor), row=5, col=1)

    # Subplot 6: Volatilità
    for vi in selected_vol:
        if vi:
            an = vi.replace('_Vol', '')
            if an in df_with_portfolios.columns:
                vs    = _thin(_rolling_volatility(df_with_portfolios[an], vol_window))
                tn    = f'{an} Volatilità'
                is_sel = (selected_column == tn)
                if is_sel:
                    line_dict = dict(color='red', width=_PF_LARG_EVID)
                else:
                    tc = _color_map.get(an, color_palette[color_index % len(color_palette)])
                    line_dict = dict(color=tc, width=4 if an.startswith('Port') else 2.5)
                fig.add_trace(go.Scatter(x=vs.index, y=vs, name=tn,
                                          line=line_dict, legend='legend6'), row=6, col=1)

    # Subplot 7: CVaR (VaR condizionale, media della coda) a 90% e 95%
    for v90 in selected_var90:
        if v90:
            an = v90.replace('_VaR90', '')
            if an in df_with_portfolios.columns:
                vs    = _thin(calculate_historical_cvar(df_with_portfolios[an], vol_window, 0.10))
                tn    = f'{an} CVaR90'
                is_sel = (selected_column == tn)
                if is_sel:
                    line_dict = dict(color='red', width=_PF_LARG_EVID)
                else:
                    tc = _color_map.get(an, color_palette[color_index % len(color_palette)])
                    line_dict = dict(color=tc, width=4 if an.startswith('Port') else 2.5,
                                     dash='solid')
                fig.add_trace(go.Scatter(x=vs.index, y=vs, name=tn,
                                          line=line_dict, legend='legend7'), row=7, col=1)

    for v95 in selected_var95:
        if v95:
            an = v95.replace('_VaR95', '')
            if an in df_with_portfolios.columns:
                vs    = _thin(calculate_historical_cvar(df_with_portfolios[an], vol_window, 0.05))
                tn    = f'{an} CVaR95'
                is_sel = (selected_column == tn)
                if is_sel:
                    line_dict = dict(color='red', width=_PF_LARG_EVID)
                else:
                    tc = _color_map.get(an, color_palette[color_index % len(color_palette)])
                    line_dict = dict(color=tc, width=4 if an.startswith('Port') else 2.5,
                                     dash='dot')
                fig.add_trace(go.Scatter(x=vs.index, y=vs, name=tn,
                                          line=line_dict, legend='legend7'), row=7, col=1)

    # ── Tooltip personalizzato per ogni linea ────────────────────────────────
    # Riquadro con bordo del colore della linea, sfondo bianco, testo nero.
    # Riga 1: data + valore  |  Riga 2: nome serie per esteso.
    for _tr in fig.data:
        try:
            _lc = _tr.line.color
        except AttributeError:
            continue
        if not _lc or _lc == 'rgba(0,0,0,0)':
            continue
        _nm = _tr.name or ''
        if not _nm:
            continue
        _fmt = '.1%' if any(k in _nm for k in ('Cum. Returns', 'DrawDown', 'VaR')) else '.4f'
        _tr.update(
            hovertemplate=(
                f'%{{x|%d/%m/%Y}}   %{{y:{_fmt}}}<br>'
                f'{_nm}'
                '<extra></extra>'
            ),
            hoverlabel=dict(
                bgcolor='white',
                bordercolor=_lc,
                font=dict(color='black', size=11),
                namelength=0,
            ),
        )

    for row in range(1, 8):
        fig.update_xaxes(title_text='', row=row, col=1)
    fig.update_yaxes(title_text='Cumulative Returns', row=1, col=1)
    fig.update_yaxes(title_text='AKRatio',            row=2, col=1)
    fig.update_yaxes(title_text='Sharpe Ratio',       row=3, col=1)
    fig.update_yaxes(title_text='TEV',                row=4, col=1)
    fig.update_yaxes(title_text='DrawDown',           row=5, col=1)
    fig.update_yaxes(title_text='Volatilità (ann.)',  row=6, col=1)
    fig.update_yaxes(title_text='CVaR',               row=7, col=1)

    # uirevision legata alla STRUTTURA del grafico (nomi delle serie nell'ordine in cui
    # sono disegnate). Finché cambiano solo i dati (stesse selezioni) la chiave resta
    # uguale e Plotly conserva zoom/pan/visibilità. Se cambia la struttura — es. si
    # sceglie un portafoglio come benchmark, che sposta la sua curva in testa e riordina
    # tutte le altre — la chiave cambia e Plotly ridisegna da zero invece di riconciliare
    # le trace per posizione: evita il "morph" delle curve verso serie sbagliate (il tilt
    # che riattribuiva/ricreava le serie degli asset) e non lascia serie nascoste incastrate.
    _ui_key = '|'.join(_t.name or '' for _t in fig.data)

    fig.update_layout(
        uirevision=_ui_key,
        hovermode='closest',
        height=1900, showlegend=True,
        legend=dict(title=dict(text='<b>Asset</b>', font=dict(size=11)),
                    orientation='v', yanchor='top', y=1.0, xanchor='left', x=1.01,
                    bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        legend2=dict(title=dict(text='<b>AKRatio</b>', font=dict(size=11)),
                     orientation='v', yanchor='top', y=0.72, xanchor='left', x=1.01,
                     bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        legend3=dict(title=dict(text='<b>Sharpe Ratio</b>', font=dict(size=11)),
                     orientation='v', yanchor='top', y=0.58, xanchor='left', x=1.01,
                     bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        legend4=dict(title=dict(text='<b>TEV</b>', font=dict(size=11)),
                     orientation='v', yanchor='top', y=0.44, xanchor='left', x=1.01,
                     bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        legend5=dict(title=dict(text='<b>DrawDown</b>', font=dict(size=11)),
                     orientation='v', yanchor='top', y=0.30, xanchor='left', x=1.01,
                     bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        legend6=dict(title=dict(text='<b>Volatilità</b>', font=dict(size=11)),
                     orientation='v', yanchor='top', y=0.16, xanchor='left', x=1.01,
                     bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        legend7=dict(title=dict(text='<b>CVaR — (solido 90%, punteg. 95%)</b>', font=dict(size=11)),
                     orientation='v', yanchor='top', y=0.02, xanchor='left', x=1.01,
                     bgcolor='rgba(255,255,255,0.85)', bordercolor='#aed6f1', borderwidth=1),
        margin=dict(b=20, t=60, r=220),
        autosize=True,
        xaxis=dict(range=[start_date, end_date]),
        xaxis2=dict(range=[start_date, end_date]),
        xaxis3=dict(range=[start_date, end_date]),
        xaxis4=dict(range=[start_date, end_date]),
        xaxis5=dict(range=[start_date, end_date]),
        xaxis6=dict(range=[start_date, end_date]),
        xaxis7=dict(range=[start_date, end_date]),
    )

    date_values = (f"Intervallo di date: {start_date.strftime('%d-%m-%Y')} — "
                   f"{end_date.strftime('%d-%m-%Y')}")
    insuff_text = (f"Ticker con dati insufficienti: {', '.join(insufficient_data)}"
                   if insufficient_data else "")

    _colori_asset = _pf_colora_asset(fig, benchmark_col)
    _pf_legenda_unica(fig, _colori_asset, larghezza, _cell, larg_grafico)
    _applica_nascosti(fig, 'controls-and-graph')
    _pf_allinea_gruppi(fig)
    return fig, date_values, insuff_text


# ─────────────────────────────────────────────────────────────────────────────
# Callback: sessione — toggle pannello
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('session-panel', 'style'),
    Input('session-toggle-btn', 'n_clicks'),
    State('session-panel', 'style'),
    prevent_initial_call=True,
)
def toggle_session_panel(n, current_style):
    if current_style and current_style.get('display') == 'none':
        return {'display': 'block', 'position': 'absolute', 'top': '70px', 'right': '10px',
                'z-index': '1000', 'background': 'white', 'border': '1px solid #ccc',
                'border-radius': '8px', 'box-shadow': '0 4px 20px rgba(0,0,0,0.15)',
                'padding': '16px 20px', 'width': '720px', 'max-width': '95vw'}
    return {'display': 'none'}


# ─────────────────────────────────────────────────────────────────────────────
# Callback: sessione — aggiorna lista
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('session-list-container', 'children'),
    Input('session-refresh-btn',    'n_clicks'),
    Input('session-save-btn',       'n_clicks'),
    Input('session-delete-trigger', 'data'),
    Input('session-toggle-btn',     'n_clicks'),
    prevent_initial_call=False,
)
def refresh_session_list(*_):
    sessions = list_sessions()
    if not sessions:
        return html.Div('Nessuna sessione salvata.',
                        style={'font-size': '11px', 'color': '#aaa',
                               'padding': '10px', 'text-align': 'center'})
    return [_build_session_row(r) for r in sessions]


# ─────────────────────────────────────────────────────────────────────────────
# Callback: sessione — salva
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('session-save-status', 'children'),
    Output('session-save-status', 'style'),
    Input('session-save-btn', 'n_clicks'),
    State('session-name-input', 'value'),
    State('session-desc-input', 'value'),
    *[State(sid, 'data') for sid in CLIENT_SESSION_STORES],
    prevent_initial_call=True,
)
def save_session_cb(n_clicks, name, desc, *store_values):
    if not n_clicks:
        raise PreventUpdate
    store_data = {sid: val for sid, val in zip(CLIENT_SESSION_STORES, store_values)
                  if val is not None}
    if not store_data:
        return ('⚠ Nessun dato da salvare. Carica prima i dati.',
                {'color': '#e65100', 'font-size': '10px', 'margin-top': '5px'})
    rec = save_session(name=name or '', description=desc or '', store_data=store_data)
    return (f"✅ Salvata: \"{rec['name']}\" ({rec['size_kb']} KB)",
            {'color': '#1b7a34', 'font-size': '10px', 'margin-top': '5px'})


# ─────────────────────────────────────────────────────────────────────────────
# Callback: sessione — elimina
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('session-delete-trigger', 'data'),
    Input({'type': 'session-delete-btn', 'index': ALL}, 'n_clicks'),
    prevent_initial_call=True,
)
def delete_session_cb(all_clicks):
    ctx = callback_context
    if not ctx.triggered or not ctx.triggered[0]['value']:
        raise PreventUpdate
    tid = ctx.triggered_id
    if not isinstance(tid, dict):
        raise PreventUpdate
    session_id = tid['index']
    delete_session(session_id)
    return str(session_id)


# ─────────────────────────────────────────────────────────────────────────────
# Callback: sessione — seleziona per il caricamento
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('session-selected-id',  'data'),
    Output('session-load-trigger', 'data'),
    Input({'type': 'session-load-btn', 'index': ALL}, 'n_clicks'),
    prevent_initial_call=True,
)
def select_session(all_clicks):
    ctx = callback_context
    if not ctx.triggered or not ctx.triggered[0]['value']:
        raise PreventUpdate
    tid = ctx.triggered_id
    if not isinstance(tid, dict):
        raise PreventUpdate
    session_id = tid['index']
    return session_id, session_id


@app.callback(
    *[Output(sid, 'data', allow_duplicate=True) for sid in CLIENT_SESSION_STORES],
    Input('session-load-trigger', 'data'),
    prevent_initial_call=True,
)
def load_session_cb(session_id):
    if not session_id:
        raise PreventUpdate
    store_data = load_session(session_id)
    return tuple(store_data.get(sid, no_update) for sid in CLIENT_SESSION_STORES)


# ═════════════════════════════════════════════════════════════════════════════
# PANNELLO 📁 FILE — selettore default + file personali + salva con nome
# ═════════════════════════════════════════════════════════════════════════════

def _build_fp_row(f):
    """Riga di un file personale nella lista del pannello File."""
    fn   = f['filename']
    name = f.get('saved_name', fn)
    date = f.get('saved_at', '') or f.get('modified', '')
    size = f.get('size_kb', '?')
    btn = {'border': 'none', 'border-radius': '3px', 'cursor': 'pointer',
           'font-size': '10px', 'padding': '3px 8px', 'font-weight': 'bold'}
    return html.Div([
        html.Div([
            # Nome EDITABILE: modifica + ✏️ per rinominare (aggiorna l'etichetta)
            dcc.Input(id={'type': 'fp-name-input', 'index': fn}, type='text', value=name,
                      debounce=True,
                      style={'width': '100%', 'font-weight': 'bold', 'font-size': '11px',
                             'color': '#1a3a5c', 'border': '1px solid #e0e0e0',
                             'border-radius': '3px', 'padding': '2px 5px'}),
            html.Span(f'🕐 {date}  ·  {size} KB',
                      style={'font-size': '9px', 'color': '#888'}),
        ], style={'flex': '1', 'min-width': '0'}),
        html.Div([
            html.Button('✏️', id={'type': 'fp-rename-btn', 'index': fn}, n_clicks=0,
                        title='Rinomina',
                        style={**btn, 'background': '#e8e8e8', 'color': '#333',
                               'margin-right': '4px'}),
            html.Button('📂 Carica', id={'type': 'fp-load-btn', 'index': fn},
                        n_clicks=0,
                        style={**btn, 'background': '#1a3a5c', 'color': 'white',
                               'margin-right': '4px'}),
            html.Button('🗑', id={'type': 'fp-del-btn', 'index': fn}, n_clicks=0,
                        style={**btn, 'background': '#c0392b', 'color': 'white'}),
        ], style={'display': 'flex', 'align-items': 'center', 'flex-shrink': '0',
                  'margin-left': '10px'}),
    ], style={'display': 'flex', 'align-items': 'center', 'padding': '6px 8px',
              'border-bottom': '1px solid #eee', 'background': 'white',
              'border-radius': '3px', 'margin-bottom': '3px'})


# ── Toggle pannello ───────────────────────────────────────────────────────────
@app.callback(
    Output('file-panel', 'style'),
    Input('file-panel-btn', 'n_clicks'),
    Input('fp-close-btn',   'n_clicks'),
    State('file-panel', 'style'),
    prevent_initial_call=True,
)
def toggle_file_panel(n, n_close, cur):
    # Chiudi esplicito → nascondi
    if callback_context.triggered_id == 'fp-close-btn':
        return {'display': 'none'}
    if cur and cur.get('display') == 'none':
        return {'display': 'block', 'position': 'absolute', 'top': '70px', 'left': '10px',
                'z-index': '1000', 'background': 'white', 'border': '1px solid #ccc',
                'border-radius': '8px', 'box-shadow': '0 4px 20px rgba(0,0,0,0.15)',
                'padding': '16px 20px', 'width': '620px', 'max-width': '95vw'}
    return {'display': 'none'}


# ── Lista file personali ────────────────────────────────────────────────────
@app.callback(
    Output('fp-file-list', 'children'),
    Input('fp-refresh-btn',   'n_clicks'),
    Input('fp-save-btn',      'n_clicks'),
    Input('file-panel-btn',   'n_clicks'),
    Input('fp-delete-trigger', 'data'),
    prevent_initial_call=False,
)
def refresh_fp_list(*_):
    files = _sm.list_user_files(_get_username())
    if not files:
        return html.Div('Nessun file personale salvato.',
                        style={'font-size': '11px', 'color': '#aaa',
                               'padding': '10px', 'text-align': 'center'})
    return [_build_fp_row(f) for f in files]


# ── Salva con nome ──────────────────────────────────────────────────────────
@app.callback(
    Output('fp-save-status', 'children'),
    Output('fp-save-status', 'style'),
    Input('fp-save-btn',     'n_clicks'),
    State('fp-save-name',    'value'),
    *[State(sid, 'data') for sid in CLIENT_SESSION_STORES],
    prevent_initial_call=True,
)
def fp_save_named(n, name, *store_values):
    if not n:
        raise PreventUpdate
    _err = {'color': '#e65100', 'font-size': '10px', 'margin-top': '5px'}
    _ok  = {'color': '#1b7a34', 'font-size': '10px', 'margin-top': '5px'}
    if not (name and name.strip()):
        return '⚠ Inserisci un nome per il file.', _err

    _u = _get_username()
    stores = {sid: val for sid, val in zip(CLIENT_SESSION_STORES, store_values)}
    with _DL_LOCK:
        cr       = _DL_BUFFER.get('close_returns')
        op       = _DL_BUFFER.get('original_prices')
        tm       = dict(_DL_BUFFER.get('ticker_map', {}))
        vm       = dict(_DL_BUFFER.get('valuta_map', {}))
        saved_at = _DL_BUFFER.get('saved_at', '')
    # Fallback: ricostruisci cr dai 9 store se il buffer è vuoto
    if cr is None and stores.get('stock-data'):
        cr = _get_df(stores['stock-data'])   # accetta anche il gettone
    if cr is None:
        return '⚠ Nessun dato da salvare. Carica prima un file.', _err

    # Nel pkl ci va lo storico vero, mai il gettone: quello vale solo per il
    # processo che l'ha coniato, su disco è carta straccia. Al ripristino
    # `_ref_get` non lo troverebbe e ricostruirebbe da `current.json`, cioè dal
    # file di lavoro di ALLORA — restituendo dati che non sono quelli salvati qui.
    if _e_gettone(stores.get('stock-data')):
        stores['stock-data'] = cr.to_json(date_format='iso', orient='split')
    if _e_gettone(stores.get('original-prices-data')):
        stores['original-prices-data'] = (
            op.to_json(date_format='iso', orient='split') if op is not None else None)

    data = {
        'close_returns':   cr,
        'original_prices': op,
        'ticker_map':      tm,
        'valuta_map':      vm,
        'saved_at':        saved_at,
        '_stores':         stores,
    }
    path = _sm.save_named(_u, data, name.strip())
    return f'✅ Salvato: {path.name}', _ok


# ── Stage caricamento file (default o personale) con warning ─────────────────
@app.callback(
    Output('pending-fileload-store', 'data'),
    Output('fileload-modal-overlay', 'style'),
    Input({'type': 'fp-default-btn', 'index': ALL}, 'n_clicks'),
    Input({'type': 'fp-load-btn',    'index': ALL}, 'n_clicks'),
    prevent_initial_call=True,
)
def stage_file_load(default_clicks, load_clicks):
    ctx = callback_context
    if not ctx.triggered or not ctx.triggered[0]['value']:
        raise PreventUpdate
    # triggered_id è l'id GIÀ parsato (dict): niente split('.') che si rompe sui
    # nomi file con punti (es. "...@gmail.com_..._.pkl").
    id_dict = ctx.triggered_id
    if not isinstance(id_dict, dict):
        raise PreventUpdate
    kind = 'default' if id_dict.get('type') == 'fp-default-btn' else 'personal'
    needs_confirm = _sm.has_unsaved_changes(_get_username())
    payload = {'kind': kind, 'key': id_dict['index'],
               'await': needs_confirm, 'ts': time.time()}
    return payload, (_EDITOR_SHOWN if needs_confirm else _EDITOR_HIDDEN)


@app.callback(
    Output('pending-fileload-store', 'data', allow_duplicate=True),
    Output('fileload-modal-overlay', 'style', allow_duplicate=True),
    Input('fileload-no', 'n_clicks'),
    Input('fileload-x',  'n_clicks'),
    prevent_initial_call=True,
)
def cancel_file_load(n_no, n_x):
    if not (n_no or n_x):
        raise PreventUpdate
    return None, _EDITOR_HIDDEN


# Chiudi il modal al click di "Sì, carica" (il caricamento lo fa execute_file_load)
@app.callback(
    Output('fileload-modal-overlay', 'style', allow_duplicate=True),
    Input('fileload-yes', 'n_clicks'),
    prevent_initial_call=True,
)
def _close_fileload_modal(n):
    if not n:
        raise PreventUpdate
    return _EDITOR_HIDDEN


# ── Esegui caricamento file ──────────────────────────────────────────────────
@app.callback(
    Output('stock-data',              'data',     allow_duplicate=True),
    Output('original-prices-data',    'data',     allow_duplicate=True),
    Output('asset-checklist',         'data',     allow_duplicate=True),
    Output('ticker-map-store',        'data',     allow_duplicate=True),
    Output('data-last-updated',       'children', allow_duplicate=True),
    Output('upload-status',           'children', allow_duplicate=True),
    Output('weights-store-P1',        'data',     allow_duplicate=True),
    Output('weights-store-P2',        'data',     allow_duplicate=True),
    Output('weights-store-P3',        'data',     allow_duplicate=True),
    Output('global-assets-selected',  'data',     allow_duplicate=True),
    Output('insufficient-data-store', 'data',     allow_duplicate=True),
    Output('update-portfolio-button', 'n_clicks', allow_duplicate=True),
    Output('file-panel',              'style',    allow_duplicate=True),
    Output('main-tabs',               'value',    allow_duplicate=True),
    Input('pending-fileload-store',   'data'),
    Input('fileload-yes',             'n_clicks'),
    State('update-portfolio-button',  'n_clicks'),
    prevent_initial_call=True,
)
def execute_file_load(pending, submit_n, cur_clicks):
    ctx = callback_context
    trig_id = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else ''
    if not pending:
        raise PreventUpdate
    # Serviva conferma: non eseguire sul cambio dello store, attendi il click "Sì"
    if trig_id == 'pending-fileload-store' and pending.get('await'):
        raise PreventUpdate
    if trig_id == 'fileload-yes' and not submit_n:
        raise PreventUpdate

    _u   = _get_username()
    kind = pending.get('kind')
    key  = pending.get('key')
    _cl_clear(_u)
    _active_file_store['is_personale'] = (kind == 'personal')

    # ── Carica i dati ─────────────────────────────────────────────────────────
    if kind == 'default':
        data = _sm.load_default(key)
    else:
        data = _sm.load_named(_u, key)
    if not data:
        raise PreventUpdate

    cr     = data.get('close_returns')
    op     = data.get('original_prices')
    tm     = dict(data.get('ticker_map', {}))
    vm     = dict(data.get('valuta_map', {}))
    sa     = data.get('saved_at', '')
    stores = data.get('_stores', {}) or {}

    # Ricostruisci cr/op dai 9 store se mancano i DataFrame
    if cr is None and stores.get('stock-data'):
        cr = _get_df(stores['stock-data'])                    # gettone o JSON
    if op is None and stores.get('original-prices-data'):
        op = _get_prices(stores['original-prices-data'])
    if cr is None:
        raise PreventUpdate

    # Aggiorna buffer condiviso
    with _DL_LOCK:
        _DL_BUFFER.clear()
        _DL_BUFFER.update({'close_returns': cr, 'original_prices': op,
                           'ticker_map': tm, 'valuta_map': vm, 'saved_at': sa})

    # Output store: gettone, non lo storico serializzato. Non si riusa quello
    # eventualmente salvato dentro `_stores` (punterebbe ai dati di allora): se ne
    # conia uno nuovo sui DataFrame appena caricati, e il `_write_user_json` qui
    # sotto allinea current.json, così restano ricostruibili dopo un riavvio.
    _tok       = _ref_new(_u, cr, op)
    stock_json = _tok
    op_json    = _tok if op is not None else None
    options    = stores.get('asset-checklist') or [{'label': c, 'value': c} for c in cr.columns]
    tmap_out   = stores.get('ticker-map-store') or tm

    if kind == 'personal':
        p1 = stores.get('weights-store-P1', {}) or {}
        p2 = stores.get('weights-store-P2', {}) or {}
        p3 = stores.get('weights-store-P3', {}) or {}
        gsel  = stores.get('global-assets-selected', []) or []
        insuf = stores.get('insufficient-data-store', []) or []
        _write_user_json(cr, op, tm, vm, reset_state=True)
        _update_user_json(weights={'P1': p1, 'P2': p2, 'P3': p3}, username=_u)
        label = f'✓ {len(options)} asset — {pending.get("key")}'
    else:
        p1, p2, p3 = {}, {}, {}
        gsel, insuf = [], []
        _write_user_json(cr, op, tm, vm, reset_state=True)
        label = f'✓ {len(options)} asset — {key}'

    # Salva la nuova sessione di lavoro condivisa
    _sm.save_working(_u, {'close_returns': cr, 'original_prices': op,
                          'ticker_map': tm, 'valuta_map': vm, 'saved_at': sa,
                          '_stores': stores}, source=key)

    return (
        stock_json, op_json, options, tmap_out,
        f'Aggiornati: {sa}' if sa else '',
        html.Div(label, style={'color': '#007755', 'font-size': '11px'}),
        p1, p2, p3, gsel, insuf,
        (cur_clicks or 0) + 1,
        {'display': 'none'},   # chiudi il pannello File: così la griglia caricata è visibile
        'tab-portfolio',       # porta sul tab Analisi Portafoglio
    )


@app.callback(
    Output('fp-delete-trigger', 'data'),
    Input({'type': 'fp-del-btn', 'index': ALL}, 'n_clicks'),
    prevent_initial_call=True,
)
def delete_fp_file(all_clicks):
    ctx = callback_context
    if not ctx.triggered or not ctx.triggered[0]['value']:
        raise PreventUpdate
    tid = ctx.triggered_id   # id già parsato (no split('.') che rompe sui punti del nome)
    if not isinstance(tid, dict):
        raise PreventUpdate
    filename = tid['index']
    _sm.delete_user_file(_get_username(), filename)
    return f'{filename}:{time.time()}'


# ── Rinomina file (aggiorna l'etichetta mostrata) ────────────────────────────
@app.callback(
    Output('fp-delete-trigger', 'data', allow_duplicate=True),
    Input({'type': 'fp-rename-btn', 'index': ALL}, 'n_clicks'),
    State({'type': 'fp-name-input', 'index': ALL}, 'value'),
    State({'type': 'fp-name-input', 'index': ALL}, 'id'),
    prevent_initial_call=True,
)
def rename_fp_file(_clicks, values, ids):
    ctx = callback_context
    if not ctx.triggered or not ctx.triggered[0]['value']:
        raise PreventUpdate
    tid = ctx.triggered_id   # id già parsato (no split('.') che rompe sui punti del nome)
    if not isinstance(tid, dict):
        raise PreventUpdate
    fn = tid['index']
    new_name = next((v for v, i in zip(values, ids) if i.get('index') == fn), None)
    if not (new_name and new_name.strip()):
        raise PreventUpdate
    _sm.rename_user_file(_get_username(), fn, new_name.strip())
    return f'rename:{fn}:{time.time()}'


# ── Nome di default per il salvataggio: User_AAAAMMGG (precompilato, editabile) ─
@app.callback(
    Output('fp-save-name', 'value'),
    Input('file-panel-btn', 'n_clicks'),
    State('fp-save-name', 'value'),
    prevent_initial_call=True,
)
def fp_default_save_name(n, cur):
    if not n:
        raise PreventUpdate
    if cur and cur.strip():
        raise PreventUpdate   # non sovrascrivere ciò che hai già scritto
    u = _get_username()
    base = u.split('@')[0] if '@' in u else u
    return f"{base}_{datetime.now().strftime('%Y%m%d')}"


# ── Marca sessione modificata su cambio pesi (per il warning) ────────────────
@app.callback(
    Output('sm-dirty-sink', 'data'),
    Input('weights-store-P1', 'data'),
    Input('weights-store-P2', 'data'),
    Input('weights-store-P3', 'data'),
    prevent_initial_call=True,
)
def mark_session_dirty(p1, p2, p3):
    _sm.mark_modified(_get_username())
    return no_update


# ─────────────────────────────────────────────────────────────────────────────
# Startup: carica tutti i pkl esistenti, scarica in background quelli mancanti
# ─────────────────────────────────────────────────────────────────────────────
# Al boot i dataset condivisi si rifanno solo se serve. Finche' il controllo era
# "il pkl esiste?", una cache vecchia restava vecchia per sempre: nessun deploy la
# rimetteva in pari e i prezzi sul sito sono rimasti indietro di settimane, anche
# se il job notturno non girava. Qui si guardano eta' e completezza, come fa
# _prewarm_dati_utenti con i dati personali.
_DATASET_GIORNI_VECCHIO = 5    # soglia: assorbe weekend e festivi
_PAUSA_DATASET_BOOT     = 60   # secondi fra due dataset: Yahoo blocca le raffiche


def _dataset_da_rifare(filename, cache_pkl, giorni=_DATASET_GIORNI_VECCHIO):
    """(serve, motivo) per un dataset condiviso di Files/.

    Si riscarica se il pkl manca o e' illeggibile, se l'ultimo prezzo e' indietro
    di piu' di `giorni`, oppure se in Files/ c'e' un ticker che la cache non ha
    ancora (un ETF appena aggiunto al file). I ticker che Yahoo non trova restano
    fuori dal confronto: altrimenti uno di quelli farebbe ripartire il download a
    ogni riavvio.
    """
    if not Path(cache_pkl).exists():
        return True, 'cache assente'
    try:
        with open(cache_pkl, 'rb') as f:
            d = pickle.load(f)
    except Exception as e:
        return True, f'cache illeggibile ({e})'
    op = d.get('original_prices')
    if op is None or getattr(op, 'empty', True):
        return True, 'cache senza prezzi'

    ultima   = pd.Timestamp(op.index.max()).normalize()
    indietro = (pd.Timestamp.today().normalize() - ultima).days
    if indietro > giorni:
        return True, f"ultimo prezzo {ultima:%d/%m/%Y}, {indietro} giorni indietro"

    try:
        tickers, descr, _valuta = _build_ticker_list(filename)
    except Exception:
        return False, ''        # xlsx illeggibile: non e' un motivo per scaricare
    noti     = _introvabili_attivi()
    presenti = (set(str(v) for v in d.get('ticker_map', {}).values())
                | set(str(c) for c in op.columns))
    nuovi    = [str(t) for t, ds in zip(tickers, descr)
                if str(t) not in presenti and str(ds) not in presenti
                and str(t) not in noti]
    if nuovi:
        return True, (f"{len(nuovi)} ticker non ancora in cache: "
                      + ', '.join(nuovi[:4]) + (' ...' if len(nuovi) > 4 else ''))
    return False, ''


def _startup_load():
    global _DL_STATE, _DL_BUFFER

    # Carica ETF (file attivo di default) nel buffer principale
    if _MARKET_DATA_FILE.exists():
        try:
            with open(_MARKET_DATA_FILE, 'rb') as f:
                data = pickle.load(f)
            with _DL_LOCK:
                _DL_BUFFER.update(data)
                # Lo stato resta 'idle': qui non è stato scaricato niente, si è
                # solo riletto il pkl. Segnarlo 'done' faceva sì che una barra di
                # avanzamento rimasta aperta nel browser di qualcuno — perché il
                # container era morto durante il SUO download — al primo polling
                # dopo il riavvio leggesse questo 'done', pescasse i dati globali
                # e gli annunciasse "✓ dati pronti" per un download mai avvenuto.
                _DL_STATE['current'] = 1
                _DL_STATE['total']   = 1
            print(f"✓ Dati ETF caricati da disco — {data.get('saved_at', '?')}")
        except Exception as e:
            print(f"⚠ Lettura market_data.pkl fallita: {e}")

    # Carica ARIMA dal file separato (se esiste)
    _arima_pkl = _arima_cache_path('ETF.xlsx')
    if _arima_pkl.exists():
        try:
            with open(_arima_pkl, 'rb') as f:
                arima_data = pickle.load(f)
            with _DL_LOCK:
                if arima_data.get('arima'):
                    _DL_BUFFER['arima']             = arima_data['arima']
                    _DL_BUFFER['arima_computed_at'] = arima_data.get('arima_computed_at', '')
            print(f"✓ ARIMA caricato da {_arima_pkl.name}")
        except Exception as e:
            print(f"⚠ Lettura {_arima_pkl.name} fallita: {e}")

    # Scarica in background i dataset che mancano, sono vecchi o incompleti
    def _bg_all():
        start = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
        primo = True
        for xlsx_path in _dataset_ordinati():
            filename  = xlsx_path.name
            cache_pkl = _file_cache_path(filename)
            serve, motivo = _dataset_da_rifare(filename, cache_pkl)
            if not serve:
                print(f"✓ Cache {filename} aggiornata — nessun download al boot")
                continue
            if not primo:
                # Mezzo minuto fra un dataset e l'altro: quattro download di fila
                # senza pause erano la raffica che Yahoo bloccava.
                time.sleep(_PAUSA_DATASET_BOOT)
            primo = False
            try:
                print(f"▶ Download {filename} — {motivo}")
                tickers, descr, valuta = _build_ticker_list(filename)
                _do_download(tickers, descr, valuta, start, cache_file=cache_pkl,
                             update_buffer=(filename == 'ETF.xlsx'))
                print(f"✓ Download completato: {filename}")
            except Exception as e:
                print(f"⚠ Download {filename} fallito: {e}")

    threading.Thread(target=_bg_all, daemon=True).start()

_startup_load()



# ─────────────────────────────────────────────────────────────────────────────
# ARIMA+GARCH notturno: calcola mu/cov e li scrive in market_data.pkl['arima']
# Il formato è quello letto da frontiera-efficiente/app.py → _read_arima_cache()
# ─────────────────────────────────────────────────────────────────────────────
def _compute_arima_garch(returns_df, window=250):
    """ARIMA(p,0,q) best-AIC + GARCH(1,1). Restituisce (mu_series, cov_df) annualizzati."""
    import warnings
    try:
        from statsmodels.tsa.arima.model import ARIMA as _ARIMA
    except ImportError:
        print("⚠ statsmodels non installato — ARIMA saltato")
        return None, None
    try:
        from arch import arch_model as _arch
        _has_arch = True
    except ImportError:
        _has_arch = False

    cols = [c for c in returns_df.columns if returns_df[c].dropna().shape[0] >= 60]
    mu_d, sig_d, resid_d = {}, {}, {}

    for i, col in enumerate(cols):
        # Conversione a rendimenti logaritmici: più stazionari e normali
        s_arith = returns_df[col].dropna().tail(window)
        s = np.log1p(s_arith)  # ln(1 + r_aritm) = rendimento logaritmico giornaliero

        best_aic  = np.inf
        best_mu   = float(s.mean())
        best_resid = (s - s.mean()).values

        for p in range(3):
            for q in range(3):
                if p == 0 and q == 0:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        m = _ARIMA(s, order=(p, 0, q)).fit()
                    if m.aic < best_aic:
                        best_aic   = m.aic
                        best_resid = m.resid.values
                        # Usa la previsione a 252 passi (come il cono di previsione ARIMA):
                        # evita l'instabilità di const/(1-sum(AR)) per processi near unit root
                        fc = m.get_forecast(steps=252).predicted_mean
                        best_mu = float(fc.mean())
                except Exception:
                    pass
        mu_d[col]    = best_mu   # media logaritmica giornaliera incondizionata
        resid_d[col] = best_resid

        sig_fallback = float(np.std(best_resid)) or float(s.std())
        if _has_arch and len(best_resid) > 20:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    gm = _arch(best_resid * 100, vol='Garch', p=1, q=1, rescale=False)
                    gf = gm.fit(disp='off')
                    pr = gf.params
                    o, a, b = pr['omega'], pr['alpha[1]'], pr['beta[1]']
                    if a + b < 1.0:
                        sig_garch = float(np.sqrt(o / (1 - a - b))) / 100
                        # safeguard: rifiuta stime GARCH fuori range (< 1/10 o > 10x lo std storico)
                        sig_d[col] = sig_garch if sig_fallback / 10 < sig_garch < sig_fallback * 10 else sig_fallback
                    else:
                        sig_d[col] = sig_fallback
            except Exception:
                sig_d[col] = sig_fallback
        else:
            sig_d[col] = sig_fallback
        print(f"  [{i+1}/{len(cols)}] {col}: mu_log={mu_d[col]:.5f} vol_log={sig_d[col]:.5f}")

    if not mu_d:
        return None, None

    min_len = min(len(resid_d[c]) for c in cols)
    r_mat   = np.column_stack([resid_d[c][:min_len] for c in cols])
    corr    = np.nan_to_num(np.corrcoef(r_mat.T), nan=0.0)
    np.fill_diagonal(corr, 1.0)
    vols    = np.array([sig_d[c] for c in cols])
    D       = np.diag(vols)
    cov_d   = D @ corr @ D + 1e-8 * np.eye(len(cols))

    # Correzione di Jensen: converte rendimento log atteso in rendimento aritmetico atteso
    # E[R_aritm] = exp(mu_log * 252 + 0.5 * sigma_log^2 * 252) - 1
    def _jensen(mu_log, sig_log, s_arith_fallback):
        exp_arg = mu_log * 252 + 0.5 * sig_log**2 * 252
        if not np.isfinite(exp_arg) or exp_arg > 3.0:  # cap a ~1900% — oltre è numericamente rotto
            return float(s_arith_fallback.mean() * 252)
        return float(np.exp(exp_arg) - 1)

    mu_annual  = pd.Series(
        {c: _jensen(mu_d[c], sig_d[c], returns_df[c].dropna().tail(window)) for c in cols}
    )
    cov_annual = pd.DataFrame(cov_d * 252, index=cols, columns=cols)
    return mu_annual, cov_annual


def _save_arima_to_pkl(mu_series, cov_df, target_pkl=None):
    """Salva ARIMA nel file separato (NON dentro il pkl principale)."""
    ts = datetime.now().strftime('%d/%m/%Y %H:%M')
    arima_data = {
        'mu':          mu_series.to_dict(),
        'cov':         cov_df.to_dict(),
        'computed_at': ts,
    }
    # target_pkl qui è il percorso del FILE ARIMA separato (non il pkl principale)
    arima_pkl = Path(target_pkl) if target_pkl else _arima_cache_path('ETF.xlsx')
    try:
        existing = {}
        if arima_pkl.exists():
            with open(arima_pkl, 'rb') as f:
                existing = pickle.load(f)
        existing['arima']             = arima_data
        existing['arima_computed_at'] = ts
        _atomic_pkl_write(arima_pkl, existing)
        print(f"✓ ARIMA salvato in {arima_pkl.name} — {ts}")
    except Exception as e:
        print(f"⚠ Salvataggio ARIMA fallito ({arima_pkl.name}): {e}")
    # Aggiorna buffer in memoria (solo per il file ETF principale)
    if target_pkl is None or 'market_data_arima' in str(arima_pkl):
        with _DL_LOCK:
            _DL_BUFFER['arima']             = arima_data
            _DL_BUFFER['arima_computed_at'] = ts


# ─────────────────────────────────────────────────────────────────────────────
# Scheduler: dati alle 18:30 (lun-ven), ARIMA+GARCH a mezzanotte (lun-sab)
# ─────────────────────────────────────────────────────────────────────────────
def _scheduled_update_file(filename):
    """Aggiornamento notturno di UN dataset di Files/. Di notte ognuno ha il suo
    job a mezz'ora dal precedente: vedi _programma_job_notturni()."""
    start = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    active_file = _active_file_store.get('filename', 'ETF.xlsx')
    try:
        tickers, descr, valuta = _build_ticker_list(filename)
        cache = _file_cache_path(filename)
        print(f"⏰ Aggiornamento {filename}: {len(tickers)} ticker")
        _do_download(tickers, descr, valuta, start,
                     cache_file=cache, update_buffer=(filename == active_file))
    except Exception as e:
        print(f"⚠ Aggiornamento {filename} fallito: {e}")


def _scheduled_update():
    """Tutti i dataset di fila, uno dopo l'altro. Non e' piu' quello che gira di
    notte (Yahoo bloccava la raffica): resta per un aggiornamento a mano."""
    for xlsx_path in _dataset_xlsx_paths() or [Path(_XLSX)]:
        _scheduled_update_file(xlsx_path.name)


def _scheduled_arima_file(filename):
    """Calcolo ARIMA+GARCH notturno di UN dataset di Files/."""
    cache_pkl = _file_cache_path(filename)
    arima_pkl = _arima_cache_path(filename)
    try:
        if not Path(cache_pkl).exists():
            print(f"⚠ ARIMA {filename}: cache non trovata, skip")
            return
        with open(cache_pkl, 'rb') as f:
            cached = pickle.load(f)
        ret = cached.get('close_returns')
        if ret is None or (hasattr(ret, 'empty') and ret.empty):
            print(f"⚠ ARIMA {filename}: nessun dato disponibile")
            return
        print(f"🌙 ARIMA+GARCH {filename} — {len(ret.columns)} asset…")
        mu, cov = _compute_arima_garch(ret, window=250)
        if mu is not None:
            _save_arima_to_pkl(mu, cov, target_pkl=arima_pkl)
            print(f"✓ ARIMA+GARCH completato: {filename}")
        else:
            print(f"⚠ ARIMA {filename}: calcolo non riuscito")
    except Exception as e:
        print(f"⚠ ARIMA notturno {filename} fallito: {e}")


def _scheduled_arima():
    """ARIMA+GARCH su tutti i dataset, uno dopo l'altro: e' il job che gira di
    notte quando i download hanno finito il loro giro."""
    for xlsx_path in _dataset_xlsx_paths() or [Path(_XLSX)]:
        _scheduled_arima_file(xlsx_path.name)


# ─────────────────────────────────────────────────────────────────────────────
# Aggiornamento notturno dei dati PERSONALI (current.json + pkl utente)
#
# _scheduled_update() copre solo i dataset condivisi di Files/. Chi lavora con i
# propri ticker restava fermo all'ultimo download fatto a mano: current.json —
# che è la fonte unica di Portafoglio, Analisi Tattica, Rendimenti e Frontiera —
# non lo riscriveva nessuno. Regola di questi job: si aggiorna solo ciò che si
# riesce a riscaricare, il resto resta com'era. Un ticker che oggi fallisce non
# deve mai sparire dal portafoglio dell'utente.
# ─────────────────────────────────────────────────────────────────────────────
def _utenti_con_dati():
    """Utenti che hanno un current.json da tenere aggiornato."""
    base = _ROOT_DIR / 'sessions'
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir()
                  if d.is_dir() and (d / 'current.json').exists())


def _pkl_prezzi_utente(username):
    """I pkl che contengono prezzi di questo utente: le cache personali del
    Portafoglio e la sessione di lavoro."""
    paths = list(SESSIONS_DIR.glob(f'market_data_*_user_{username}.pkl'))
    working = _ROOT_DIR / 'sessions' / username / 'working.pkl'
    if working.exists():
        paths.append(working)
    return paths


def _aggiorna_current_json(username, op, cr, tm, vm=None):
    """Riscrive prezzi e rendimenti dentro current.json conservando tutto il resto
    (pesi P1/P2/P3, checked, _tipo) e gli asset non riscaricati.
    La valuta diventa quella con cui il download ha convertito i prezzi (la dice
    Yahoo): i prezzi sono in euro e l'etichetta dice da dove vengono."""
    path = _user_json_path(username)
    try:
        raw = json.load(open(path))
    except Exception as e:
        print(f"  ⚠ current.json illeggibile: {e}")
        return 0
    dates = [d.strftime('%Y-%m-%d') for d in op.index]
    n = 0
    for desc, v in raw.items():
        # Chiavi meta (_tipo) e asset non riscaricati: lasciati intatti.
        if not isinstance(v, dict) or desc not in op.columns:
            continue
        v['ticker']  = tm.get(desc, v.get('ticker', desc))
        if (vm or {}).get(desc):
            v['currency'] = vm[desc]
        v['dates']   = dates
        v['prices']  = [round(float(x), 4) if pd.notna(x) else None for x in op[desc]]
        v['returns'] = [round(float(x), 6) if pd.notna(x) else None for x in cr[desc]]
        n += 1
    if n:
        # Prezzi rifatti da un download nuovo: il file passa alle regole attuali
        # di conversione e al riavvio non viene piu' riscaricato per questo.
        raw['_versione_prezzi'] = dc.VERSIONE_PREZZI
    if n and not _atomic_json_write(path, raw):
        return 0
    return n


def _aggiorna_pkl_prezzi(path, op, cr, tm, vm=None):
    """Sostituisce nel pkl SOLO le colonne per cui abbiamo dati freschi (prezzi,
    ticker e valuta). Le altre chiavi (stato della sessione, salvataggi nominati)
    non si toccano: questi file sono il lavoro dell'utente, non una cache di sistema."""
    try:
        with open(path, 'rb') as f:
            d = pickle.load(f)
    except Exception as e:
        print(f"  ⚠ {path.name} illeggibile: {e}")
        return 0
    ex_op, ex_cr = d.get('original_prices'), d.get('close_returns')
    if ex_op is None or ex_cr is None:
        return 0
    comuni = [c for c in ex_op.columns if c in op.columns and c in cr.columns]
    if not comuni:
        return 0
    # L'indice passa a quello nuovo (più lungo). Le colonne che non abbiamo
    # riscaricato restano ai loro valori e sulle date nuove sono NaN: nessun
    # prezzo inventato.
    new_op, new_cr = ex_op.reindex(op.index), ex_cr.reindex(cr.index)
    for c in comuni:
        new_op[c] = op[c]
        new_cr[c] = cr[c]
    d['original_prices'] = new_op
    d['close_returns']   = new_cr
    d['ticker_map']      = {**d.get('ticker_map', {}),
                            **{k: v for k, v in tm.items() if k in comuni}}
    if vm:
        d['valuta_map'] = {**d.get('valuta_map', {}),
                           **{k: v for k, v in vm.items() if k in comuni}}
    if 'saved_at' in d and d.get('saved_at'):
        d['saved_at'] = datetime.now().strftime('%d/%m/%Y %H:%M')
    if 'date' in d:
        d['date'] = datetime.now().strftime('%Y-%m-%d')
    _atomic_pkl_write(Path(path), d)
    return len(comuni)


def _asset_solo_nei_pkl(username, gia):
    """{descrizione: (ticker, valuta)} degli asset che stanno nei pkl dell'utente ma
    non in current.json (gia'). Ticker da 'ticker_map', valuta da 'valuta_map' (vuota
    → la decide Yahoo, e la serie viene finalmente riportata in euro: prima un titolo
    come TSMN.MX restava in pesos). Il primo pkl che nomina un asset vince."""
    extra = {}
    for p in _pkl_prezzi_utente(username):
        try:
            with open(p, 'rb') as f:
                d = pickle.load(f)
        except Exception:
            continue
        op = d.get('original_prices')
        if op is None or getattr(op, 'empty', True):
            continue
        tm, vm = d.get('ticker_map') or {}, d.get('valuta_map') or {}
        for c in op.columns:
            t = str(tm.get(c) or '').strip()
            if c in gia or c in extra or not t:
                continue
            extra[c] = (t, vm.get(c) or '')
    return extra


def _refresh_dati_utente(username, start_date):
    """Riscarica i ticker di un utente (ticker e valuta li dà current.json) e
    propaga i prezzi nuovi a current.json, alle cache personali e alla sessione."""
    import tempfile
    try:
        raw = json.load(open(_user_json_path(username)))
    except Exception:
        return
    asset = {d: v for d, v in raw.items()
             if isinstance(v, dict) and str(v.get('ticker', '')).strip()}
    if not asset:
        print(f"  · {username}: nessun asset — skip")
        return

    descr   = list(asset)
    tickers = [asset[d]['ticker'] for d in descr]
    # La valuta del file: la conversione usa quella di Yahoo e questa solo se Yahoo
    # non risponde. Nel file resta com'e' (vedi _aggiorna_current_json).
    valute  = [asset[d].get('currency') or '' for d in descr]

    # File d'appoggio FUORI dalle cartelle sincronizzate, altrimenti finisce su R2.
    safe = _re_isin.sub(r'[^A-Za-z0-9_.@-]', '_', username)

    def _scarica(tk, ds, vl, nome):
        """_do_download in un pkl temporaneo → (dati o None, problemi)."""
        tmp = Path(tempfile.gettempdir()) / f'{nome}_{safe}.pkl'
        try:
            # Niente quotazioni alternative: di notte il ticker dell'utente non si
            # cambia. Se non risponde tiene i vecchi prezzi e lo dice il Controllo asset.
            pr = _do_download(tk, ds, vl, start_date, cache_file=tmp,
                              update_buffer=False, cerca_alternative=False) or []
            if not tmp.exists():
                return None, pr
            with open(tmp, 'rb') as f:
                return pickle.load(f), pr
        finally:
            try:
                tmp.unlink()
            except Exception:
                pass

    fresh, problemi = _scarica(tickers, descr, valute, 'refresh')
    if fresh is None:
        print(f"  ⚠ {username}: download fallito, dati invariati")
        _controlla_dopo_download(username, problemi, 'aggiornamento automatico',
                                 riscaricati=descr)
        return

    op, cr = fresh.get('original_prices'), fresh.get('close_returns')
    tm     = fresh.get('ticker_map', {})
    vm     = fresh.get('valuta_map', {})
    if op is None or cr is None or op.empty:
        print(f"  ⚠ {username}: nessun prezzo scaricato, dati invariati")
        _controlla_dopo_download(username, problemi, 'aggiornamento automatico',
                                 riscaricati=descr)
        return

    n_json = _aggiorna_current_json(username, op, cr, tm, vm)
    ultima = op.index.max().strftime('%d/%m/%Y')
    print(f"  ✓ {username}: {n_json}/{len(descr)} asset aggiornati al {ultima}")

    # Anche i titoli che stanno SOLO nei pkl dell'utente (es. un portafoglio
    # precedente salvato come market_data_CRIPTO_user_<u>.pkl). Prima restavano
    # fermi all'ultimo download a mano mentre 'saved_at' diceva «stanotte», e
    # Gestisci li riprende da li' come sorgente: prezzi vecchi di mesi spacciati
    # per freschi. Download A PARTE e poi riportati sulle date del portafoglio:
    # scaricati insieme, un titolo che quota nel weekend aggiungeva sabati e
    # domeniche (rendimento 0) a current.json. Non entrano in current.json, e i
    # loro problemi non vanno nel Controllo asset (che parla del portafoglio in uso).
    extra = _asset_solo_nei_pkl(username, set(descr))
    if extra:
        print(f"  · {username}: {len(extra)} asset presenti solo nei pkl")
        fx_, _ = _scarica([t for t, _ in extra.values()], list(extra),
                          [v for _, v in extra.values()], 'refresh_extra')
        opx = (fx_ or {}).get('original_prices')
        if opx is not None and not opx.empty:
            opx = opx.drop(columns=[c for c in opx.columns if c in op.columns])
            opx = opx.reindex(opx.index.union(op.index)).ffill().reindex(op.index)
            crx = opx.pct_change(fill_method=None).clip(-_MAX_DAILY_RET, _MAX_DAILY_RET)
            op, cr = op.join(opx), cr.join(crx)
            tm = {**tm, **{k: v for k, v in fx_.get('ticker_map', {}).items() if k in opx}}
            vm = {**vm, **{k: v for k, v in fx_.get('valuta_map', {}).items() if k in opx}}
        else:
            print(f"  ⚠ {username}: asset dei soli pkl non scaricati, restano com'erano")

    for p in _pkl_prezzi_utente(username):
        n = _aggiorna_pkl_prezzi(p, op, cr, tm, vm)
        if n:
            print(f"    ✓ {p.name}: {n} serie")
    _controlla_dopo_download(username, problemi, 'aggiornamento automatico', riscaricati=descr)


def _ultima_data_utente(username):
    """Data dell'ultimo prezzo presente in current.json (None se non calcolabile)."""
    try:
        raw = json.load(open(_user_json_path(username)))
    except Exception:
        return None
    date = [v['dates'][-1] for v in raw.values()
            if isinstance(v, dict) and v.get('dates')]
    if not date:
        return None
    try:
        return pd.Timestamp(max(date))
    except Exception:
        return None


def _prezzi_da_riconvertire(username):
    """True se il file dell'utente ha prezzi scritti con le regole vecchie, cioe'
    un titolo estero salvato nella sua valuta invece che in euro. Solo lettura del
    file, nessuna rete."""
    try:
        with open(_user_json_path(username)) as f:
            return dc.prezzi_da_riconvertire(json.load(f))
    except Exception:
        return False


def _prewarm_dati_utenti(giorni=5):
    """Al boot aggiorna i dati personali solo se sono davvero indietro. Serve dopo
    un deploy o un fermo prolungato: senza questo si aspetterebbe l'01:00. La
    soglia di 5 giorni assorbe weekend e festivi, quindi in condizioni normali
    (ultimo prezzo = venerdì) non parte nessun download."""
    def _lavora():
        try:
            vecchi, da_convertire = [], []
            for u in _utenti_con_dati():
                ultima = _ultima_data_utente(u)
                if ultima is None or (pd.Timestamp.today().normalize() - ultima).days > giorni:
                    vecchi.append((u, ultima))
                elif _prezzi_da_riconvertire(u):
                    # Dati freschi ma nella valuta sbagliata: un file scritto quando
                    # comandava la valuta scritta a mano. Si rifa' una volta sola,
                    # poi resta marcato (vedi _aggiorna_current_json).
                    da_convertire.append((u, ultima))
            if not vecchi and not da_convertire:
                print("✓ [dati utenti] tutti aggiornati — nessun download al boot")
                return
            if vecchi:
                print(f"⏳ [dati utenti] {len(vecchi)} utenti indietro: " +
                      ", ".join(f"{u} ({ultima:%d/%m/%Y})" if ultima is not None else f"{u} (?)"
                                for u, ultima in vecchi))
            if da_convertire:
                print(f"⏳ [dati utenti] {len(da_convertire)} utenti con prezzi da "
                      f"riportare in euro: " + ", ".join(u for u, _ in da_convertire))
            vecchi = vecchi + da_convertire
            start = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
            global _DL_STATE
            with _DL_LOCK:
                stato_prima = dict(_DL_STATE)
            try:
                for u, _ in vecchi:
                    try:
                        _refresh_dati_utente(u, start)
                    except Exception as e:
                        print(f"⚠ [dati utenti] {u} fallito: {e}")
            finally:
                with _DL_LOCK:
                    _DL_STATE = stato_prima
        except Exception as e:
            print(f"⚠ [dati utenti] prewarm fallito: {e}")

    # In un thread: il boot non deve mai aspettare la rete (health check di DO).
    threading.Thread(target=_lavora, daemon=True, name='prewarm-dati-utenti').start()


def _scheduled_update_utenti():
    """Aggiornamento notturno dei dati personali di ogni utente."""
    global _DL_STATE
    start  = (pd.Timestamp.today() - pd.DateOffset(years=10)).strftime('%Y-%m-%d')
    utenti = _utenti_con_dati()
    if not utenti:
        print("⏰ Nessun utente con dati personali — skip")
        return
    print(f"⏰ Aggiornamento dati personali — {len(utenti)} utenti")
    with _DL_LOCK:
        stato_prima = dict(_DL_STATE)
    try:
        for u in utenti:
            try:
                _refresh_dati_utente(u, start)
            except Exception as e:
                print(f"⚠ Aggiornamento {u} fallito: {e}")
    finally:
        # _do_download muove _DL_STATE: chi è collegato non deve vedere la barra
        # di avanzamento di un download che non ha chiesto lui.
        with _DL_LOCK:
            _DL_STATE = stato_prima


def _scheduled_arima_utenti():
    """ARIMA+GARCH notturno di ogni utente (sessions/<u>/arima_garch.json), su tutti
    gli asset di current.json appena aggiornati dal job dei dati utenti. Frontiera
    durante il giorno aggiunge soltanto gli asset che mancano."""
    try:
        import arima_utenti
    except Exception as e:
        print(f"⚠ ARIMA utenti: modulo non disponibile ({e})")
        return
    for u in _utenti_con_dati():
        try:
            cr, _op, tm = dc.build_dataset(u)
            if cr is None or cr.empty:
                continue
            assets = [a for a in cr.columns if cr[a].notna().any()]
            t0 = time.time()
            arima_utenti.aggiorna(u, cr, assets, tickers=tm)
            arima_utenti.ripulisci(u, list(cr.columns))
            print(f"✓ ARIMA {u}: {len(assets)} asset in {time.time() - t0:.0f} s")
        except Exception as e:
            print(f"⚠ ARIMA {u} fallito: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Callback: reset asset ai default
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('upload-status',           'children',  allow_duplicate=True),
    Output('asset-checklist',         'data',      allow_duplicate=True),
    Output('stock-data',              'data',      allow_duplicate=True),
    Output('original-prices-data',    'data',      allow_duplicate=True),
    Output('ticker-map-store',        'data',      allow_duplicate=True),
    Output('data-last-updated',       'children',  allow_duplicate=True),
    Output('weights-store-P1',        'data',      allow_duplicate=True),
    Output('weights-store-P2',        'data',      allow_duplicate=True),
    Output('weights-store-P3',        'data',      allow_duplicate=True),
    Output('update-portfolio-button', 'n_clicks',  allow_duplicate=True),
    Output('file-selector',           'options',   allow_duplicate=True),
    Output('file-selector',           'value',     allow_duplicate=True),
    Input('reset-default-btn',        'n_clicks'),
    State('update-portfolio-button',  'n_clicks'),
    prevent_initial_call=True,
)
def reset_to_default(n, cur_clicks):
    if not n:
        raise PreventUpdate
    _err = (no_update,) * 11
    if not _MARKET_DATA_FILE.exists():
        return ('⚠ File di default non trovato', *_err)
    try:
        with open(_MARKET_DATA_FILE, 'rb') as f:
            d = pickle.load(f)
        cr = d.get('close_returns')
        op = d.get('original_prices')
        tm = d.get('ticker_map', {})
        vm = d.get('valuta_map', {})
        saved_at = d.get('saved_at', '')
    except Exception as e:
        return (f'⚠ Errore: {e}', *_err)
    if cr is None or op is None:
        return ('⚠ Dati non trovati nel file di default', *_err)
    with _DL_LOCK:
        _DL_BUFFER.update({'close_returns': cr, 'original_prices': op,
                           'ticker_map': tm, 'valuta_map': vm, 'saved_at': saved_at})
    _write_user_json(cr, op, tm, vm, reset_state=True)
    _active_file_store['is_personale'] = False
    options  = [{'label': col, 'value': col} for col in cr.columns]
    last_upd = f'Aggiornati: {saved_at}' if saved_at else ''
    # Gettone: current.json è appena stato allineato a questi dati.
    _tok = _ref_new(_get_username(), cr, op)
    return (
        html.Div(f'✓ {len(options)} asset — file di default',
                 style={'color': '#007755', 'font-size': '11px'}),
        options,
        _tok,
        _tok,
        tm,
        last_upd,
        {}, {}, {},
        (cur_clicks or 0) + 1,
        _list_files(), 'ETF.xlsx',
    )


# ─────────────────────────────────────────────────────────────────────────────
# Callback: ripristina file-selector al caricamento pagina
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output('file-selector', 'options', allow_duplicate=True),
    Output('file-selector', 'value',   allow_duplicate=True),
    Input('nav-reload', 'data'),
    prevent_initial_call=True,
)
def restore_file_selector(nav_reload):
    # La selezione rispecchia il tipo del file di lavoro (un solo file: current.json):
    # 👤 Personale, oppure il dataset di default davvero caricato (ETF, COMMODITIES…).
    # Il layout è statico e nasce su 'ETF.xlsx': senza questo riallineamento il menu
    # mostrerebbe ETF con a schermo i dati di un altro dataset, e riselezionare ETF
    # (valore invariato) non farebbe scattare alcun callback → sembra bloccato.
    # Il cambio di valore riscatena on_file_selected, che però esce subito con
    # PreventUpdate quando il file è già quello di lavoro: nessun doppio caricamento.
    _u = _get_username()
    val = _file_di_lavoro(_u)
    opts = _list_files_with_personale() if val == '__personale__' else _list_files()
    return opts, val


# ─────────────────────────────────────────────────────────────────────────────
# Orari dei job notturni
#
# Prima i dataset condivisi partivano tutti insieme a mezzanotte dentro un unico
# job. Yahoo non regge la raffica: il giro si fermava dopo il primo o il secondo
# file e, girando una sola esecuzione per volta (max_instances=1), le notti dopo
# il job veniva saltato. Risultato: COMMODITIES e CRIPTO aggiornati, ETF e VALUTE
# — ultimi della fila — fermi da settimane.
# Adesso ogni dataset ha il suo job a mezz'ora dal precedente: le richieste a
# Yahoo sono distanti fra loro e un dataset che si pianta si porta via soltanto
# il proprio turno. ARIMA e dati utenti prendono gli slot dopo l'ultimo dataset,
# così restano sempre in coda anche se i dataset diventano cinque o sei.
# ─────────────────────────────────────────────────────────────────────────────
_PASSO_JOB_MIN = 30          # distanza fra un job notturno e il successivo


def _slot_job(indice):
    """(ora, minuto) dello slot numero `indice`, partendo da mezzanotte."""
    ore, minuti = divmod(indice * _PASSO_JOB_MIN, 60)
    return ore % 24, minuti


def _dataset_per_job():
    """I dataset nell'ordine del menu (_FILE_ORDER): il primo prende mezzanotte."""
    return [f.name for f in _dataset_ordinati()]


def _programma_job_notturni(scheduler):
    """Registra i job notturni (un dataset per slot, poi ARIMA, poi i dati degli
    utenti) e restituisce gli orari veri da stampare al boot."""
    nomi  = _dataset_per_job()
    righe = []

    def _aggiungi(func, indice, id_job, etichetta, args=None):
        ora, minuto = _slot_job(indice)
        scheduler.add_job(func, 'cron', args=args or [], id=id_job,
                          hour=ora, minute=minuto, day_of_week='mon-sat',
                          # meno di mezz'ora: dopo un riavvio si recupera al più
                          # il job dello slot appena passato, non tutta la fila
                          # insieme — che sarebbe di nuovo la raffica di prima
                          misfire_grace_time=1500, coalesce=True, max_instances=1)
        righe.append(f"{etichetta} {ora:02d}:{minuto:02d}")

    for i, nome in enumerate(nomi):
        _aggiungi(_scheduled_update_file, i, f"dati_{nome}", Path(nome).stem, [nome])
    _aggiungi(_scheduled_arima, len(nomi), 'arima', 'ARIMA')
    _aggiungi(_scheduled_update_utenti, len(nomi) + 1, 'dati_utenti', 'utenti')
    _aggiungi(_scheduled_arima_utenti, len(nomi) + 2, 'arima_utenti', 'ARIMA utenti')
    return ', '.join(righe)


try:
    from apscheduler.schedulers.background import BackgroundScheduler
    _scheduler = BackgroundScheduler(timezone='Europe/Rome')
    _orari_job = _programma_job_notturni(_scheduler)
    _scheduler.start()
    print(f"✓ Scheduler avviato (lun-sab) — {_orari_job}")
except ImportError:
    print("⚠ apscheduler non installato — aggiornamento automatico disabilitato")
    print("  pip install apscheduler")

# Fuori dal try: il recupero al boot non dipende da apscheduler.
_prewarm_dati_utenti()

# ─────────────────────────────────────────────────────────────────────────────
# Callbacks: Converti ISIN
# ─────────────────────────────────────────────────────────────────────────────

@app.callback(
    Output('isin-modal-overlay', 'style'),
    Input('isin-open-btn',  'n_clicks'),
    Input('isin-close-btn', 'n_clicks'),
    State('isin-modal-overlay', 'style'),
    prevent_initial_call=True,
)
def _toggle_isin_modal(open_n, close_n, style):
    _BASE = {'position': 'fixed', 'top': '0', 'left': '0', 'width': '100%', 'height': '100%',
             'z-index': '9000', 'background': 'rgba(0,0,0,0.45)',
             'align-items': 'center', 'justify-content': 'center'}
    tid = callback_context.triggered[0]['prop_id'].split('.')[0] if callback_context.triggered else ''
    return {**_BASE, 'display': 'flex'} if tid == 'isin-open-btn' else {**_BASE, 'display': 'none'}


app.clientside_callback(
    "function(ts){ return ts ? null : window.dash_clientside.no_update; }",
    Output('isin-upload', 'contents', allow_duplicate=True),
    Input('isin-req-id',  'data'),
    prevent_initial_call=True,
)

@app.callback(
    Output('isin-req-id',       'data'),
    Output('isin-poll',         'disabled'),
    Output('isin-progress-text','children'),
    Output('isin-dl-btn',       'style'),
    Output('isin-load-status',  'children'),
    Input('isin-upload',        'contents'),
    State('isin-upload',        'filename'),
    prevent_initial_call=True,
)
def _start_isin_conversion(contents, filename):
    if not contents:
        raise PreventUpdate
    import uuid, base64
    _u   = _get_username()
    rid  = str(uuid.uuid4())[:8]
    _, b64 = contents.split(',', 1)
    raw  = base64.b64decode(b64)
    with _ISIN_LOCK:
        _ISIN_STATE.update({
            'running': True, 'done': False, 'req_id': rid,
            'progress': 'Avvio conversione…', 'n_done': 0, 'n_total': 0,
            'result_bytes': None, 'excluded': [],
            'tickers': [], 'descr': [], 'valuta': [], 'pesi': [],
        })
    threading.Thread(target=_run_isin_conversion, args=(raw, _u, rid), daemon=True).start()
    _BTN_HIDE = {'display': 'none'}
    return rid, False, f'⏳ Avvio conversione {filename}…', _BTN_HIDE, ''


@app.callback(
    Output('isin-progress-text', 'children',     allow_duplicate=True),
    Output('isin-poll',          'disabled',     allow_duplicate=True),
    Output('isin-dl-btn',        'style',        allow_duplicate=True),
    Output('isin-load-status',   'children',     allow_duplicate=True),
    Output('stock-data',         'data',         allow_duplicate=True),
    Output('asset-checklist',    'data',         allow_duplicate=True),
    Output('update-portfolio-button', 'n_clicks', allow_duplicate=True),
    Input('isin-poll',           'n_intervals'),
    State('isin-req-id',         'data'),
    State('update-portfolio-button', 'n_clicks'),
    prevent_initial_call=True,
)
def _poll_isin(_, req_id, cur_clicks):
    _NU = no_update
    _BTN_SHOW = {'display': 'inline-block', 'font-size': '11px', 'padding': '6px 14px',
                 'background': '#1b7a34', 'color': 'white', 'border': 'none',
                 'border-radius': '4px', 'cursor': 'pointer',
                 'font-weight': 'bold', 'margin-right': '8px'}
    _BTN_HIDE = {'display': 'none'}

    if not req_id:
        raise PreventUpdate
    with _ISIN_LOCK:
        s = dict(_ISIN_STATE)
    if s.get('req_id') != req_id:
        raise PreventUpdate

    progress = s.get('progress', '')
    n_done   = s.get('n_done', 0)
    n_total  = s.get('n_total', 1)
    pct      = int(n_done / max(n_total, 1) * 100)
    txt      = f'{progress} ({pct}%)' if n_total > 0 else progress

    if not s.get('done'):
        return txt, False, _BTN_HIDE, '', _NU, _NU, _NU

    # Done
    load_msg = _NU
    new_stock = _NU
    new_opts  = _NU
    new_clicks = _NU

    tickers = s.get('tickers', [])
    if tickers:
        with _DL_LOCK:
            cr = _DL_BUFFER.get('close_returns')
        if cr is not None:
            new_stock  = cr.to_json(date_format='iso', orient='split')
            new_opts   = [{'label': c, 'value': c} for c in cr.columns]
            new_clicks = (cur_clicks or 0) + 1
        n_excl   = len(s.get('excluded', []))
        load_msg = (f'⏳ Download dati in corso per {len(tickers)} ticker…'
                    if cr is None else
                    f'✓ Dati caricati — {len(tickers)} titoli'
                    + (f', {n_excl} esclusi' if n_excl else ''))
    else:
        load_msg = s.get('progress', '')

    return txt, True, _BTN_SHOW, load_msg, new_stock, new_opts, new_clicks


@app.callback(
    Output('isin-download-data', 'data'),
    Input('isin-dl-btn', 'n_clicks'),
    State('isin-req-id', 'data'),
    prevent_initial_call=True,
)
def _download_isin_excel(n, req_id):
    if not n or not req_id:
        raise PreventUpdate
    with _ISIN_LOCK:
        s = dict(_ISIN_STATE)
    if s.get('req_id') != req_id or not s.get('result_bytes'):
        raise PreventUpdate
    return dcc.send_bytes(s['result_bytes'], 'portafoglio_convertito.xlsx')


register_style_analysis_callbacks(app)

# ─────────────────────────────────────────────────────────────────────────────
server = app.server   # esposto per gunicorn

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8051))
    app.run(debug=False, port=port, host='0.0.0.0')
