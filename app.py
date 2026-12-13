import os
import io
import zipfile
import requests
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import yfinance as yf

st.set_page_config(page_title="Terminal Gamma Dólar WDO", page_icon="💵", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .stApp { background-color: #090C10; color: #E2E8F0; }
    label[data-testid="stWidgetLabel"] p { color: #E2E8F0 !important; font-weight: 600 !important; }
    .kpi-card {
        background-color: #11161D;
        border: 1px solid #232A34;
        border-radius: 8px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-title { color: #8B949E; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-main { color: #FFFFFF; font-size: 1.50rem; font-weight: 800; margin: 4px 0; }
    .kpi-pill { display: inline-block; background-color: #1B2838; color: #58A6FF; padding: 3px 10px; border-radius: 12px; font-size: 0.80rem; font-weight: 600; }
    .kpi-pill-green { background-color: #122B22; color: #3FB950; }
    .kpi-pill-red { background-color: #2D1619; color: #F85149; }
</style>
""", unsafe_allow_html=True)

def preco_bs(S, K, T, r, sigma, tipo):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if tipo == "Call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def calcular_gregas_wdo(premio_pts, S_pts, K_pts, T, r_diff, tipo, iv_fb=0.145):
    T = max(T, 1e-4)
    try:
        iv = brentq(lambda x: preco_bs(S_pts, K_pts, T, r_diff, x, tipo) - premio_pts, 0.03, 1.5, maxiter=40)
    except Exception:
        iv = iv_fb
    d1 = (np.log(S_pts / K_pts) + (r_diff + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    d2 = d1 - iv * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (S_pts * iv * np.sqrt(T))
    delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
    vanna = -pdf_d1 * (d2 / iv)
    return iv, delta, gamma, vanna

@st.cache_data(ttl=180)
def buscar_dolar_ao_vivo():
    token_brapi = st.secrets.get("BRAPI_TOKEN", "").strip()
    if token_brapi:
        try:
            url_usd = "/".join(["https://brapi.dev", "api", "v2", "currency"])
            r = requests.get(f"{url_usd}?currency=USD-BRL&token={token_brapi}", timeout=5)
            if r.status_code == 200:
                cur = r.json().get("currency", [])
                if cur and float(cur[0].get("bidPrice") or 0) > 3.0:
                    return round(float(cur[0]["bidPrice"]) * 1000.0, 1)
        except Exception:
            pass
    try:
        hist = yf.Ticker("USDBRL=X").history(period="1d")
        if not hist.empty and float(hist["Close"].iloc[-1]) > 3.0:
            return round(float(hist["Close"].iloc[-1]) * 1000.0, 1)
    except Exception:
        pass
    return 5785.0

def formatar_valor_fin(val_milhoes):
    val_reais = val_milhoes * 1e6
    if abs(val_reais) >= 1e6:
        return f"{val_milhoes:+.2f}M".replace(".", ",")
    elif abs(val_reais) >= 1e3:
        return f"{val_reais / 1e3:+.1f}K".replace(".", ",")
    return f"{val_reais:+.0f}"
def processar_zip_b3_wdo(arquivo_zip, spot_live_pts, cupom_diff):
    registros = list()
    with zipfile.ZipFile(io.BytesIO(arquivo_zip.read())) as z:
        nome_txt = [f for f in z.namelist() if f.upper().endswith(".TXT")][0]
        linhas = z.open(nome_txt).read().decode("latin1").splitlines()

    data_arq = "B3"
    hoje = pd.Timestamp.today().normalize()

    for linha in linhas:
        if linha.startswith("00"):
            data_arq = f"{linha[23:31]}"
        if not linha.startswith("01"):
            continue
        ticker = linha[12:24].strip()
        tp_merc = linha[24:27].strip()
        if tp_merc in ("070", "080") and ticker.startswith("DOL"):
            premio_pts = int(linha[108:121]) / 100.0
            vol_contratos = int(linha[152:170])
            strike_pts = int(linha[188:201]) / 100.0
            vencimento = pd.to_datetime(linha[202:210].strip(), format="%Y%m%d")

            if vol_contratos <= 0 or strike_pts < 3000:
                continue

            dte = max(int(np.busday_count(hoje.date(), vencimento.date())), 1)
            T = dte / 252.0
            horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Mensal (6-22 DTE)" if dte <= 22 else "Longo Prazo (>22 DTE)")
            dist_pct = ((strike_pts / spot_live_pts) - 1.0) * 100.0
            if abs(dist_pct) > 8.0:
                continue

            tipo = "Call" if tp_merc == "070" else "Put"
            iv, delta, gamma, vanna = calcular_gregas_wdo(max(premio_pts, 0.5), spot_live_pts, strike_pts, T, cupom_diff, tipo)
            sinal = 1 if tipo == "Call" else -1
            fator_g = gamma * (spot_live_pts ** 2) * 0.01 * 10.0 / 1e6
            fator_d = delta * spot_live_pts * 10.0 / 1e6
            fator_v = vanna * spot_live_pts * 0.01 * 10.0 / 1e6

            registros.append({
                "Tipo": tipo, "DTE": dte, "Horizonte": horizonte,
                "Dist_%": dist_pct, "OI": vol_contratos, "Vol": vol_contratos, "IV_%": iv * 100.0,
                "DEX_OI": vol_contratos * fator_d, "DEX_Vol": vol_contratos * fator_d,
                "GEX_OI": sinal * vol_contratos * fator_g, "GEX_Vol": sinal * vol_contratos * fator_g,
                "Vanna_OI": vol_contratos * fator_v, "Vanna_Vol": vol_contratos * fator_v
            })

    return pd.DataFrame(registros), spot_live_pts, f"B3 Oficial ZIP ({data_arq})"

def carregar_dados_wdo(cupom_diff, arquivo_upload=None):
    spot_live_pts = buscar_dolar_ao_vivo()
    if arquivo_upload is not None:
        df_up, w_up, txt_up = processar_zip_b3_wdo(arquivo_upload, spot_live_pts, cupom_diff)
        if not df_up.empty:
            return df_up, w_up, txt_up

    if os.path.exists("cadeia_wdo_b3.parquet"):
        df_b3 = pd.read_parquet("cadeia_wdo_b3.parquet")
        data_ref = df_b3["Data_Ref"].iloc[0] if "Data_Ref" in df_b3.columns else "B3"
        hoje = pd.Timestamp.today().normalize()
        registros = []
        for _, row in df_b3.iterrows():
            dte = max(int(np.busday_count(hoje.date(), pd.to_datetime(row["Vencimento"]).date())), 1)
            T = dte / 252.0
            horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Mensal (6-22 DTE)" if dte <= 22 else "Longo Prazo (>22 DTE)")
            strike_pts = float(row["Strike_Pts"])
            dist_pct = ((strike_pts / float(row["Spot_Pts"])) - 1.0) * 100.0
            if abs(dist_pct) > 7.0:
                continue
            iv, delta, gamma, vanna = calcular_gregas_wdo(float(row["Premio_Pts"]), float(row["Spot_Pts"]), strike_pts, T, cupom_diff, row["Tipo"])
            oi = int(row["OI_Contratos"])
            vol_dia = int(row.get("Volume_Dia", max(int(oi * 0.4), 1)))
            sinal = 1 if row["Tipo"] == "Call" else -1
            fator_g = gamma * (spot_live_pts ** 2) * 0.01 * 10.0 / 1e6
            fator_d = delta * spot_live_pts * 10.0 / 1e6
            fator_v = vanna * spot_live_pts * 0.01 * 10.0 / 1e6
            registros.append({
                "Tipo": row["Tipo"], "DTE": dte, "Horizonte": horizonte,
                "Dist_%": dist_pct, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100.0,
                "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
                "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
                "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
            })
        if registros:
            return pd.DataFrame(registros), spot_live_pts, f"B3 Oficial ({data_ref})"

    np.random.seed(99)
    registros = []
    for dte in (3, 10, 18, 30):
        T = dte / 252.0
        horizonte = "Curto Prazo (0-5 DTE)" if dte <= 5 else ("Mensal (6-22 DTE)" if dte <= 22 else "Longo Prazo (>22 DTE)")
        for diff_pts in range(-220, 230, 10):
            m = diff_pts / spot_live_pts
            iv = np.clip(0.145 + 0.45 * m + 1.2 * (m ** 2), 0.08, 0.45)
            strike_sim = round((spot_live_pts + diff_pts) / 10.0) * 10.0
            mult_redondo = 1.65 if (strike_sim % 50 == 0) else (1.35 if (strike_sim % 25 == 0) else 1.0)
            liq = np.exp(-380 * (m ** 2)) * 2200 * mult_redondo
            for tipo, mult in (("Call", 1.3 if m >= 0 else 0.55), ("Put", 1.2 if m <= 0 else 0.55)):
                oi = int(np.random.poisson(liq * mult))
                if oi == 0:
                    continue
                vol_dia = int(oi * np.random.uniform(0.25, 1.4))
                d1 = (np.log(spot_live_pts / strike_sim) + (cupom_diff + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
                d2 = d1 - iv * np.sqrt(T)
                gamma = norm.pdf(d1) / (spot_live_pts * iv * np.sqrt(T))
                delta = norm.cdf(d1) if tipo == "Call" else norm.cdf(d1) - 1.0
                vanna = -norm.pdf(d1) * (d2 / iv)
                sinal = 1 if tipo == "Call" else -1
                fator_g = gamma * (spot_live_pts ** 2) * 0.01 * 10.0 / 1e6
                fator_d = delta * spot_live_pts * 10.0 / 1e6
                fator_v = vanna * spot_live_pts * 0.01 * 10.0 / 1e6
                registros.append({
                    "Tipo": tipo, "DTE": dte, "Horizonte": horizonte,
                    "Dist_%": m * 100.0, "OI": oi, "Vol": vol_dia, "IV_%": iv * 100.0,
                    "DEX_OI": oi * fator_d, "DEX_Vol": vol_dia * fator_d,
                    "GEX_OI": sinal * oi * fator_g, "GEX_Vol": sinal * vol_dia * fator_g,
                    "Vanna_OI": oi * fator_v, "Vanna_Vol": vol_dia * fator_v
                })
    return pd.DataFrame(registros), spot_live_pts, "Sintetico + Live"
st.sidebar.header("💵 Filtros Dólar WDO")
horizontes = st.sidebar.multiselect("Vencimentos:", ("Curto Prazo (0-5 DTE)", "Mensal (6-22 DTE)", "Longo Prazo (>22 DTE)"), default=("Curto Prazo (0-5 DTE)", "Mensal (6-22 DTE)"))
cupom = st.sidebar.slider("Diferencial Juros (Selic - Fed %):", 3.0, 12.0, 7.5, 0.25) / 100.0
if st.sidebar.button("Atualizar Dolar"):
    st.cache_data.clear()

with st.expander("📂 Subir Arquivo Oficial da B3 (COTAHIST_D...ZIP) — Opcoes Reais de Dolar DOL/WDO", expanded=False):
    arq_b3_zip = st.file_uploader("Arraste ou selecione o arquivo .ZIP baixado do site da B3:", type=["zip"], key="up_b3_wdo_topo")

df_raw, wdo_auto, fonte_txt = carregar_dados_wdo(cupom, arq_b3_zip)

top1, top2, top3 = st.columns((1.1, 1.1, 2.2))
with top1:
    wdo_input = st.number_input("Cotacao Atual WDO Futuro (Pts)", min_value=3000.0, max_value=9000.0, value=float(round(wdo_auto, 1)), step=2.5)
wdo_ref = wdo_input

df_raw["Nivel_WDO"] = ((wdo_ref * (1 + df_raw["Dist_%"] / 100.0)) / 10.0).round(0).astype(int) * 10
df_horiz = df_raw[df_raw["Horizonte"].isin(horizontes)].copy()

niveis_unicos = sorted(df_horiz["Nivel_WDO"].unique())
spot_10 = int(round(wdo_ref / 10.0)) * 10
niveis_acima = [n for n in niveis_unicos if n > spot_10][:19]
niveis_abaixo = [n for n in niveis_unicos if n < spot_10][-19:]
niveis_alvo = set(niveis_acima + niveis_abaixo + ([spot_10] if spot_10 in niveis_unicos else []))

df = df_horiz[df_horiz["Nivel_WDO"].isin(niveis_alvo)]

if df.empty:
    st.warning("Selecione pelo menos um horizonte na barra lateral.")
    st.stop()

grp = df.groupby("Nivel_WDO").agg(
    DEX_OI=("DEX_OI", "sum"), DEX_Vol=("DEX_Vol", "sum"),
    GEX_OI=("GEX_OI", "sum"), GEX_Vol=("GEX_Vol", "sum"),
    Vanna_OI=("Vanna_OI", "sum"), Vanna_Vol=("Vanna_Vol", "sum"),
    OI=("OI", "sum"), Vol=("Vol", "sum")
).sort_index()

net_gex = grp["GEX_OI"].sum()
net_dex = grp["DEX_OI"].sum()
cw_pts = int(df[df["Tipo"] == "Call"].groupby("Nivel_WDO")["GEX_OI"].sum().idxmax())
pw_pts = int(df[df["Tipo"] == "Put"].groupby("Nivel_WDO")["GEX_OI"].sum().idxmin())
gf_pts = int(grp["GEX_OI"].abs().idxmin())

with top2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">SPOT / WDO REFERENCIA</div>
        <div class="kpi-main">{wdo_ref:,.1f} pts</div>
        <span class="kpi-pill kpi-pill-green">Fonte: {fonte_txt}</span>
    </div>
    """, unsafe_allow_html=True)

with top3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">NIVEIS INSTITUCIONAIS DOLAR (19 ACIMA + 19 ABAIXO • 10 EM 10 PTS)</div>
        <div style="font-size:1.10rem; font-weight:700; color:#F8FAFC; margin-top:8px;">
            Gamma Flip: <span style="color:#00E5FF;">{gf_pts} pts</span> &nbsp;|&nbsp;
            Call Wall: <span style="color:#00E676;">{cw_pts} pts</span> &nbsp;|&nbsp;
            Put Wall: <span style="color:#FF9100;">{pw_pts} pts</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

r1, r2 = st.columns(2)
with r1:
    regime_g = "MM LONGO (Dólar Travado)" if net_gex >= 0 else "MM CURTO (Dólar Direcional)"
    pill_g = "kpi-pill-green" if net_gex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">REGIME GAMA DOLAR</div>
        <div class="kpi-main">{regime_g}</div>
        <span class="kpi-pill {pill_g}">GEX liquido: R$ {net_gex:,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)

with r2:
    regime_d = "FLUXO COMPRADOR (Alta WDO)" if net_dex >= 0 else "FLUXO VENDEDOR (Queda WDO)"
    pill_d = "kpi-pill-green" if net_dex >= 0 else "kpi-pill-red"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">FLUXO DELTA DOLAR</div>
        <div class="kpi-main">{regime_d}</div>
        <span class="kpi-pill {pill_d}">DEX liquido: R$ {net_dex:,.1f} M</span>
    </div>
    """, unsafe_allow_html=True)
st.markdown("### 🎯 MAPA DE PRESSAO TRIPLA — DOLAR FUTURO (19 ACIMA + 19 ABAIXO • 10 EM 10 PTS)")

y_vals = [f"{p}" for p in grp.index]
spot_idx = int(np.abs(grp.index - wdo_ref).argmin())
spot_txt = f"WDO: {wdo_ref:.1f}"

def fmt_val_wdo(v):
    return f"{v:+.1f}M".replace(".", ",") if abs(v) >= 0.5 else f"{v*1000:+.0f}K"

def montar_anotacoes_wdo(col_vol, col_oi, max_eixo):
    anotacoes = []
    for idx_y, (vv, vo) in enumerate(zip(grp[col_vol], grp[col_oi])):
        ponta = vv if abs(vv) >= abs(vo) else vo
        lado_pos = ponta >= 0
        texto = f"<b>{fmt_val_wdo(vv)} <span style='color:#CBD5E1;'>({fmt_val_wdo(vo)})</span></b>"
        offset_x = ponta + (max_eixo * 0.03) if lado_pos else ponta - (max_eixo * 0.03)
        anotacoes.append(dict(
            x=offset_x, y=idx_y, text=texto,
            xanchor="left" if lado_pos else "right",
            yanchor="middle", showarrow=False,
            font=dict(size=12, color="#FFFFFF")
        ))
    return anotacoes

max_d = max(grp["DEX_OI"].abs().max(), grp["DEX_Vol"].abs().max(), 1.0) * 2.45
max_g = max(grp["GEX_OI"].abs().max(), grp["GEX_Vol"].abs().max(), 1.0) * 2.45
max_v = max(grp["Vanna_OI"].abs().max(), grp["Vanna_Vol"].abs().max(), 0.5) * 2.50

layout_base = dict(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117", font=dict(color="#F8FAFC", size=12),
    barmode="overlay", showlegend=False, height=920,
    yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=11, color="#FFFFFF")),
    margin=dict(l=55, r=20, t=45, b=25)
)

col_d, col_g, col_v = st.columns(3)
with col_d:
    fig_d = go.Figure()
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 145, 0, 0.25)" for v in grp["DEX_OI"]]))
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF9100" for v in grp["DEX_Vol"]], width=0.45))
    fig_d.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_d.update_layout(title=dict(text="DELTA FLOW (DEX) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_d, max_d], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_wdo("DEX_Vol", "DEX_OI", max_d), **layout_base)
    st.plotly_chart(fig_d, use_container_width=True)

with col_g:
    fig_g = go.Figure()
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_OI"], orientation="h", marker_color=["rgba(170, 0, 255, 0.28)" if v >= 0 else "rgba(255, 145, 0, 0.28)" for v in grp["GEX_OI"]]))
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_Vol"], orientation="h", marker_color=["#AA00FF" if v >= 0 else "#FF9100" for v in grp["GEX_Vol"]], width=0.45))
    fig_g.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_g.update_layout(title=dict(text="EXPOSICAO GAMA (GEX) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_g, max_g], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_wdo("GEX_Vol", "GEX_OI", max_g), **layout_base)
    st.plotly_chart(fig_g, use_container_width=True)

with col_v:
    fig_v = go.Figure()
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 23, 68, 0.25)" for v in grp["Vanna_OI"]]))
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF1744" for v in grp["Vanna_Vol"]], width=0.45))
    fig_v.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_position="top left", annotation_font=dict(color="#00E5FF", size=11))
    fig_v.update_layout(title=dict(text="VANNA (dDelta/dVol) • Hoje (Acum.)", font=dict(size=14, color="#FFFFFF")), xaxis=dict(range=[-max_v, max_v], gridcolor="#1C2128", zerolinecolor="#475569"), annotations=montar_anotacoes_wdo("Vanna_Vol", "Vanna_OI", max_v), **layout_base)
    st.plotly_chart(fig_v, use_container_width=True)

l1, l2, l3 = st.columns(3)
with l1:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #00E676; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#00E676;">▲ DELTA FLOW DOLAR (DEX)</b><br>
    • <b>1º Numero (Branco) & Barra Clara:</b> <b>Fluxo de Hoje (Vol)</b>.<br>
    • <b>2º Numero (Parenteses) & Barra Escura:</b> <b>Acumulado (OI)</b>.<br>
    • <b>Verde (+ Direita):</b> Compra de WDO. <b>Laranja (- Esquerda):</b> Venda.
    </div>""", unsafe_allow_html=True)
with l2:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #AA00FF; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#D500F9;">● EXPOSICAO GAMA (GEX)</b><br>
    • <b>Formato na ponta:</b> <b>Hoje (Acumulado)</b> fora das barras.<br>
    • <b>Roxo (+ Direita):</b> <i>Long Gamma</i> (bancos travam o dolar na faixa).<br>
    • <b>Laranja (- Esquerda):</b> <i>Short Gamma</i> (bancos aceleram rompimentos).
    </div>""", unsafe_allow_html=True)
with l3:
    st.markdown("""<div style="background-color:#11161D; border:1px solid #FFD600; border-radius:8px; padding:12px; font-size:0.82rem; height:100%;">
    <b style="color:#FFD600;">⚡ VANNA (Cupom / Volatilidade)</b><br>
    • <b>Formato na ponta:</b> <b>Hoje (Acumulado)</b> fora das barras.<br>
    • <b>Verde (+ Direita):</b> Alta da IV gera compra de WDO.<br>
    • <b>Vermelho (- Esquerda):</b> Queda da IV (pos-PTAX) gera venda de WDO.
    </div>""", unsafe_allow_html=True)
st.write("")
st.markdown("### 🔥 MOMENTUM REAL WDO — VOL/OI RATIO (URGENCIA POR STRIKE)")

df_calls_w = df[df["Tipo"] == "Call"].groupby("Nivel_WDO").agg(Vol=("Vol", "sum"), OI=("OI", "sum"))
df_puts_w = df[df["Tipo"] == "Put"].groupby("Nivel_WDO").agg(Vol=("Vol", "sum"), OI=("OI", "sum"))
rat_c = (df_calls_w["Vol"] / df_calls_w["OI"].replace(0, 1)).fillna(0)
rat_p = (df_puts_w["Vol"] / df_puts_w["OI"].replace(0, 1)).fillna(0)

fig_mom_w = go.Figure()
fig_mom_w.add_trace(go.Bar(x=[str(p) for p in rat_c.index], y=rat_c.values, name="CALL Vol/OI (Alta)", marker_color="#00E676"))
fig_mom_w.add_trace(go.Bar(x=[str(p) for p in rat_p.index], y=rat_p.values, name="PUT Vol/OI (Queda)", marker_color="#FF1744"))
fig_mom_w.add_hline(y=2.5, line_dash="dot", line_color="#FFD600", annotation_text="FLUXO ELEVADO (2.5x)")
fig_mom_w.update_layout(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117", font=dict(color="#F8FAFC", size=12),
    barmode="group", height=320, yaxis_title="Vol/OI Ratio",
    xaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=10, color="#FFFFFF")),
    yaxis=dict(gridcolor="#1C2128", tickfont=dict(size=12, color="#CBD5E1")),
    margin=dict(l=15, r=15, t=35, b=20)
)
st.plotly_chart(fig_mom_w, use_container_width=True)

st.write("")
st.markdown("### 🏦 MATRIZ ACUMULADA POR NIVEL DO WDO (19 ACIMA + 19 ABAIXO • 10 EM 10 PTS)")

linhas_wdo_tab = list()
for nv_w in sorted(df["Nivel_WDO"].unique(), reverse=True):
    sub_w = df[df["Nivel_WDO"] == nv_w]
    sc = sub_w[sub_w["Tipo"] == "Call"]
    sp = sub_w[sub_w["Tipo"] == "Put"]

    oic, oip = int(sc["OI"].sum()), int(sp["OI"].sum())
    vc, vp = int(sc["Vol"].sum()), int(sp["Vol"].sum())
    ng, nd = float(sub_w["GEX_OI"].sum()), float(sub_w["DEX_OI"].sum())
    iv_m = float(sub_w["IV_%"].mean())

    ratio_w = (vc + vp) / max(oic + oip, 1)
    dist_w = abs((nv_w / wdo_ref) - 1.0) * 100.0

    if ratio_w > 0.95 and dist_w <= 1.2 and vc > vp:
        st_w = "🟢 Abertura Call (Alta)"
    elif ratio_w > 0.95 and dist_w <= 1.2 and vp >= vc:
        st_w = "🔴 Abertura Put (Queda)"
    elif ratio_w <= 0.45:
        st_w = "🔵 Muro Passivo (Defesa)"
    else:
        st_w = "🟡 Realizacao / Giro"

    linhas_wdo_tab.append({
        "Nivel_WDO": int(nv_w), "Status_Fluxo": st_w,
        "OI_Call": oic, "OI_Put": oip, "Vol_Call": vc, "Vol_Put": vp,
        "Net_GEX": ng, "Net_DEX": nd, "IV_%": iv_m
    })

df_tab_wdo = pd.DataFrame(linhas_wdo_tab)
df_tab_wdo["GEX_Acumulado"] = df_tab_wdo["Net_GEX"].cumsum()

st.dataframe(
    df_tab_wdo[["Nivel_WDO", "Status_Fluxo", "OI_Call", "OI_Put", "Vol_Call", "Vol_Put", "Net_GEX", "GEX_Acumulado", "Net_DEX", "IV_%"]].style.format({
        "Nivel_WDO": "{:.0f} pts", "OI_Call": "{:,.0f}", "OI_Put": "{:,.0f}",
        "Vol_Call": "{:,.0f}", "Vol_Put": "{:,.0f}",
        "Net_GEX": "R$ {:+.2f} M", "GEX_Acumulado": "R$ {:+.2f} M",
        "Net_DEX": "R$ {:+.2f} M", "IV_%": "{:.1f}%"
    }),
    use_container_width=True, hide_index=True, height=560
)

st.markdown(f"""
<div style="background-color:#11161D; border:1px solid #232A34; border-radius:8px; padding:14px 18px; margin-top:10px; font-size:0.84rem; line-height:1.55;">
<b style="color:#00E5FF; font-size:0.95rem;">📖 O QUE ACONTECE QUANDO O PRECO CHEGA EM CADA REGIAO DA TABELA ACIMA:</b><br><br>
<table style="width:100%; border-collapse:collapse; color:#E2E8F0;">
  <tr style="border-bottom:1px solid #232A34; text-align:left; color:#8B949E;">
    <th style="padding:7px; width:24%;">Regiao / Status na Tabela</th>
    <th style="padding:7px; width:40%;">O que Acontece nos Bastidores (Bancos/Dealers)</th>
    <th style="padding:7px; width:36%;">Possivel Acao ao Tocar o Nivel</th>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🟢 Abertura Call (Alta)</b><br><span style="color:#3FB950; font-size:0.78rem;">Ex: Acima do Spot ate {cw_pts} pts</span></td>
    <td style="padding:7px;">Players entrando agora comprando Calls ou montando trava de alta. Os bancos precisam comprar WDO futuro para cobrir o risco (<i>Delta Hedge</i>).</td>
    <td style="padding:7px;"><b>Impulso de Alta:</b> Se romper o nivel com volume, tende a acelerar ate o <b>Call Wall ({cw_pts} pts)</b>. Evite vender na frente sem sinal de exaustao.</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🔴 Abertura Put (Queda)</b><br><span style="color:#F85149; font-size:0.78rem;">Ex: Abaixo do Spot ate {pw_pts} pts</span></td>
    <td style="padding:7px;">Players montando protecao ou aposta na queda. Os bancos vendem WDO futuro para equilibrar a carteira, empurrando a cotacao para baixo.</td>
    <td style="padding:7px;"><b>Pressao Vendedora:</b> Perder o nivel com candle cheio abre espaco rapido ate o <b>Put Wall ({pw_pts} pts)</b>.</td>
  </tr>
  <tr style="border-bottom:1px solid #1C2128;">
    <td style="padding:7px;"><b>🔵 Muro Passivo (Defesa)</b><br><span style="color:#58A6FF; font-size:0.78rem;">OI muito alto + Volume baixo</span></td>
    <td style="padding:7px;">Grande estoque de contratos antigos sem giro novo. Tesourarias defendem a faixa vendendo na maxima e comprando na minima.</td>
    <td style="padding:7px;"><b>Rejeicao / Lateralizacao:</b> Alta chance de deixar pavio e voltar para o meio do canal. Bom ponto para <b>operacoes de reversao</b>.</td>
  </tr>
  <tr>
    <td style="padding:7px;"><b>🟡 Realizacao / Giro</b><br><span style="color:#FFD600; font-size:0.78rem;">Niveis extremos (&gt; 1,2% do Spot)</span></td>
    <td style="padding:7px;">Quem comprou opcoes antes esta vendendo no alvo para embolsar lucro. O <i>Market Maker</i> desfaz o hedge contrario.</td>
    <td style="padding:7px;"><b>Exaustao de Movimento:</b> Ponto ideal para <b>zerar operacoes a favor da tendencia</b> e aguardar confirmacao antes de novas entradas.</td>
  </tr>
</table>
</div>
""", unsafe_allow_html=True)

st.write("")
st.markdown("### 📟 GERADORES PARA O PROFIT PRO — WDO / DOL (TECNICO + SIMPLIFICADO)")

df_exp = grp.reset_index().copy()
df_exp["Vol_Pos"] = df[df["Tipo"] == "Call"].groupby("Nivel_WDO")["Vol"].sum().reindex(df_exp["Nivel_WDO"]).fillna(0).values
df_exp["Vol_Neg"] = -df[df["Tipo"] == "Put"].groupby("Nivel_WDO")["Vol"].sum().reindex(df_exp["Nivel_WDO"]).fillna(0).values
df_exp["Forca"] = df_exp["GEX_OI"].abs() * 10 + df_exp["DEX_OI"].abs() + (df_exp["Vol_Pos"] + df_exp["Vol_Neg"].abs()) / 50000.0

spot_int = int(round(wdo_ref))
acima_9 = df_exp[df_exp["Nivel_WDO"] > spot_int].sort_values("Nivel_WDO", ascending=True).head(9)
abaixo_9 = df_exp[df_exp["Nivel_WDO"] < spot_int].sort_values("Nivel_WDO", ascending=False).head(9)
grade_18 = pd.concat([acima_9, abaixo_9]).sort_values("Nivel_WDO", ascending=False)
max_f = max(grade_18["Forca"].max(), 0.001) if not grade_18.empty else 1.0

def gerar_ntsl_wdo(simplificado=False):
    linhas = ""
    for _, r in grade_18.iterrows():
        nv = int(r["Nivel_WDO"])
        gv, dv = float(r["GEX_OI"]), float(r["DEX_OI"])
        vpc, vnc = int(round(r["Vol_Pos"] / 1000.0)), int(round(abs(r["Vol_Neg"]) / 1000.0))
        esp = int(np.clip(round((r["Forca"] / max_f) * 4), 1, 4))
        est = 0 if esp >= 3 else 1
        g_txt, d_txt = formatar_valor_fin(gv), formatar_valor_fin(dv)

        if simplificado:
            if nv == cw_pts:
                tag, cor = "TETO FORTE (Rejeicao)", "clLime"
            elif nv == pw_pts:
                tag, cor = "PISO FORTE (Suporte)", "clRed"
            elif nv == gf_pts:
                tag, cor = "PONTO DE VIRADA", "clAqua"
            elif gv >= 0:
                tag, cor = "FREIO (Travado)", "clFuchsia"
            else:
                tag, cor = "ACELERADOR (Volatil)", "clYellow"
            dir_txt = "COMPRA" if dv >= 0 else "VENDA"
            rot = f"{tag} | Forca: {g_txt} | Pressao: {dir_txt} | {vpc}k Compra x {vnc}k Venda"
        else:
            if nv == cw_pts:
                tag, cor = "CALL WALL", "clLime"
            elif nv == pw_pts:
                tag, cor = "PUT WALL", "clRed"
            elif nv == gf_pts:
                tag, cor = "GAMMA FLIP", "clAqua"
            elif gv >= 0:
                tag, cor = "LONG GEX (+)", "clFuchsia"
            else:
                tag, cor = "SHORT GEX (-)", "clYellow"
            rot = f"{tag} | GEX: {g_txt} | DEX: {d_txt} | Vol: +{vpc}k / -{vnc}k"

        linhas += f'    HorizontalLineCustom({nv}.0, {cor}, {esp}, {est}, "{rot}", 8, tpTopRight, 0, 0, 0, 900, 1900);\n'

    return f"""// TERMINAL GAMMA WDO - 9 NIVEIS ACIMA + 9 ABAIXO (PROFIT PRO)
var
  linesDrawn : boolean;

begin
  Plot({spot_int}.0);
  SetPlotColor(1, clAqua);
  SetPlotWidth(1, 2);

  if (not linesDrawn) then
  begin
{linhas}    linesDrawn := true;
  end;
end;"""

ntsl_tec = gerar_ntsl_wdo(simplificado=False)
ntsl_sim = gerar_ntsl_wdo(simplificado=True)

g1, g2 = st.columns(2)
with g1:
    st.markdown("#### 📊 1. Indicador WDO Técnico (GEX / DEX / Vol)")
    st.download_button("📥 Baixar WDO Técnico (.txt)", ntsl_tec, "Indicador_WDO_Tecnico.txt", "text/plain", key="dl_wdo_t")
    st.code(ntsl_tec, language="text")
with g2:
    st.markdown("#### ⚡ 2. Indicador WDO Simplificado (Pregão)")
    st.download_button("📥 Baixar WDO Simplificado (.txt)", ntsl_sim, "Indicador_WDO_Simples.txt", "text/plain", key="dl_wdo_s")
    st.code(ntsl_sim, language="text")
