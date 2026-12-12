import os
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

@st.cache_data(ttl=300)
def buscar_dolar_ao_vivo():
    try:
        hist = yf.Ticker("USDBRL=X").history(period="1d")
        if not hist.empty and float(hist["Close"].iloc[-1]) > 3.0:
            return round(float(hist["Close"].iloc[-1]) * 1000.0, 1)
    except Exception:
        pass
    return 5850.0

def carregar_dados_wdo(cupom_diff):
    spot_live_pts = buscar_dolar_ao_vivo()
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
            # Cada contrato WDO = R$ 10 por ponto (US$ 10.000 nocional)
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
        for m in np.arange(-0.05, 0.055, 0.004):
            iv = np.clip(0.145 + 0.45 * m + 1.2 * (m ** 2), 0.08, 0.45)
            liq = np.exp(-320 * (m ** 2)) * 4500
            for tipo, mult in (("Call", 1.3 if m >= 0 else 0.55), ("Put", 1.2 if m <= 0 else 0.55)):
                oi = int(np.random.poisson(liq * mult))
                if oi == 0:
                    continue
                vol_dia = int(oi * np.random.uniform(0.25, 1.4))
                strike_sim = spot_live_pts * (1 + m)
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

def formatar_valor_fin(val_milhoes):
    val_reais = val_milhoes * 1e6
    if abs(val_reais) >= 1e6:
        return f"{val_milhoes:+.2f}M".replace(".", ",")
    elif abs(val_reais) >= 1e3:
        return f"{val_reais / 1e3:+.1f}K".replace(".", ",")
    return f"{val_reais:+.0f}"
st.sidebar.header("💵 Filtros Dólar WDO")
horizontes = st.sidebar.multiselect("Vencimentos:", ("Curto Prazo (0-5 DTE)", "Mensal (6-22 DTE)", "Longo Prazo (>22 DTE)"), default=("Curto Prazo (0-5 DTE)", "Mensal (6-22 DTE)"))
cupom = st.sidebar.slider("Diferencial Juros (Selic - Fed %):", 3.0, 12.0, 7.5, 0.25) / 100.0
if st.sidebar.button("Atualizar Dolar"):
    st.cache_data.clear()

df_raw, wdo_auto, fonte_txt = carregar_dados_wdo(cupom)

top1, top2, top3 = st.columns((1.1, 1.1, 2.2))
with top1:
    wdo_input = st.number_input("Cotacao Atual WDO Futuro (Pts)", min_value=3000.0, max_value=9000.0, value=float(round(wdo_auto, 1)), step=2.5)
wdo_ref = wdo_input

# Projeta nos strikes redondos de 25 em 25 pontos do WDO (ex: 5800, 5825, 5850)
df_raw["Nivel_WDO"] = ((wdo_ref * (1 + df_raw["Dist_%"] / 100.0)) / 25.0).round(0).astype(int) * 25
df = df_raw[(df_raw["Horizonte"].isin(horizontes)) & (df_raw["Nivel_WDO"].between(wdo_ref - 300, wdo_ref + 300))]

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
        <div class="kpi-title">NIVEIS INSTITUCIONAIS DOLAR (WDO / DOL)</div>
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

st.markdown("### 🎯 MAPA DE PRESSAO TRIPLA — DOLAR FUTURO (WDO)")

y_vals = [f"{p}" for p in grp.index]
spot_idx = int(np.abs(grp.index - wdo_ref).argmin())
spot_txt = f"WDO: {wdo_ref:.1f}"

layout_triplo = dict(
    paper_bgcolor="#090C10", plot_bgcolor="#0D1117", font=dict(color="#F8FAFC", size=13),
    barmode="overlay", showlegend=False, height=540,
    xaxis=dict(gridcolor="#1C2128", zerolinecolor="#475569", tickfont=dict(size=12, color="#CBD5E1")),
    yaxis=dict(gridcolor="#1C2128", type="category", tickfont=dict(size=13, color="#FFFFFF")),
    margin=dict(l=65, r=15, t=45, b=25)
)

col_d, col_g, col_v = st.columns(3)
with col_d:
    fig_d = go.Figure()
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 145, 0, 0.25)" for v in grp["DEX_OI"]]))
    fig_d.add_trace(go.Bar(y=y_vals, x=grp["DEX_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF9100" for v in grp["DEX_Vol"]], width=0.45))
    fig_d.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_font=dict(color="#00E5FF", size=12))
    fig_d.update_layout(title=dict(text="DELTA FLOW (DEX) • OI + Vol", font=dict(size=14, color="#FFFFFF")), **layout_triplo)
    st.plotly_chart(fig_d, use_container_width=True)

with col_g:
    fig_g = go.Figure()
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_OI"], orientation="h", marker_color=["rgba(170, 0, 255, 0.28)" if v >= 0 else "rgba(255, 145, 0, 0.28)" for v in grp["GEX_OI"]]))
    fig_g.add_trace(go.Bar(y=y_vals, x=grp["GEX_Vol"], orientation="h", marker_color=["#AA00FF" if v >= 0 else "#FF9100" for v in grp["GEX_Vol"]], width=0.45))
    fig_g.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_font=dict(color="#00E5FF", size=12))
    fig_g.update_layout(title=dict(text="EXPOSICAO GAMA (GEX) • OI + Vol", font=dict(size=14, color="#FFFFFF")), **layout_triplo)
    st.plotly_chart(fig_g, use_container_width=True)

with col_v:
    fig_v = go.Figure()
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_OI"], orientation="h", marker_color=["rgba(0, 230, 118, 0.25)" if v >= 0 else "rgba(255, 23, 68, 0.25)" for v in grp["Vanna_OI"]]))
    fig_v.add_trace(go.Bar(y=y_vals, x=grp["Vanna_Vol"], orientation="h", marker_color=["#00E676" if v >= 0 else "#FF1744" for v in grp["Vanna_Vol"]], width=0.45))
    fig_v.add_hline(y=spot_idx, line_dash="dash", line_color="#00E5FF", line_width=2, annotation_text=spot_txt, annotation_font=dict(color="#00E5FF", size=12))
    fig_v.update_layout(title=dict(text="VANNA (dDelta/dVol) • OI + Vol", font=dict(size=14, color="#FFFFFF")), **layout_triplo)
    st.plotly_chart(fig_v, use_container_width=True)

st.write("")
st.markdown("### 📟 GERADORES PARA O PROFIT PRO — WDO / DOL (TECNICO + SIMPLIFICADO)")

df_raw["Vol_Pos"] = np.where(df_raw["Tipo"] == "Call", df_raw["Vol"], 0)
df_raw["Vol_Neg"] = np.where(df_raw["Tipo"] == "Put", -df_raw["Vol"], 0)
df_exp = df_raw.groupby("Nivel_WDO").agg(DEX_OI=("DEX_OI", "sum"), GEX_OI=("GEX_OI", "sum"), Vol_Pos=("Vol_Pos", "sum"), Vol_Neg=("Vol_Neg", "sum")).reset_index().sort_values("Nivel_WDO")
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
            if nv == cw_pts: tag, cor = "TETO FORTE (Rejeicao)", "clLime"
            elif nv == pw_pts: tag, cor = "PISO FORTE (Suporte)", "clRed"
            elif nv == gf_pts: tag, cor = "PONTO DE VIRADA", "clAqua"
            elif gv >= 0: tag, cor = "FREIO (Travado)", "clFuchsia"
            else: tag, cor = "ACELERADOR (Volatil)", "clYellow"
            dir_txt = "COMPRA" if dv >= 0 else "VENDA"
            rot = f"{tag} | Forca: {g_txt} | Pressao: {dir_txt} | {vpc}k Compra x {vnc}k Venda"
        else:
            if nv == cw_pts: tag, cor = "CALL WALL", "clLime"
            elif nv == pw_pts: tag, cor = "PUT WALL", "clRed"
            elif nv == gf_pts: tag, cor = "GAMMA FLIP", "clAqua"
            elif gv >= 0: tag, cor = "LONG GEX (+)", "clFuchsia"
            else: tag, cor = "SHORT GEX (-)", "clYellow"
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
