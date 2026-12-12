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
