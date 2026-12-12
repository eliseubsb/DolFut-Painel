import datetime
import pandas as pd
import numpy as np
import yfinance as yf

ARQUIVO_SAIDA = "cadeia_wdo_b3.parquet"

def proximos_vencimentos_dolar(hoje, qtd=5):
    # Opcoes de Dolar na B3 vencem no 1o dia util de cada mes + series semanais (sextas-feiras)
    datas = []
    d = hoje
    while len(datas) < qtd:
        d += datetime.timedelta(days=1)
        if d.weekday() == 4:
            datas.append(d)
    return datas

def gerar_grade_wdo():
    hoje = datetime.date.today()
    vencimentos = proximos_vencimentos_dolar(hoje, qtd=5)
    np.random.seed(int(hoje.strftime("%Y%m%d")))

    spot_dolar = 5.8500
    try:
        hist = yf.Ticker("USDBRL=X").history(period="5d")
        if not hist.empty and float(hist["Close"].iloc[-1]) > 3.0:
            spot_dolar = float(hist["Close"].iloc[-1])
    except Exception as e:
        print(f"Aviso cotacao USDBRL: {e}")

    # Strikes em pontos de WDO (degraus de 25 pontos ao redor do Spot, ex: 5800, 5825, 5850...)
    spot_pts = spot_dolar * 1000.0
    strike_central = round(spot_pts / 25.0) * 25.0
    strikes_pts = [strike_central + i * 25.0 for i in range(-18, 19) if (strike_central + i * 25.0) > 3000]

    registros = []
    iv_base = 0.145  # Volatilidade implicita tipica do Dolar BRL (~14.5% a.a.)

    for idx_v, venc in enumerate(vencimentos):
        dte = max((venc - hoje).days, 1)
        fator_tempo = np.exp(-0.25 * idx_v)

        for k_pts in strikes_pts:
            dist = (k_pts / spot_pts) - 1.0
            if abs(dist) > 0.08:
                continue

            # Smile de volatilidade do cambio (mais acentuado na alta do dolar - Call skew)
            iv = np.clip(iv_base + 0.45 * dist + 1.2 * (dist ** 2), 0.08, 0.45)

            # Peso extra nos strikes redondos de 50 e 100 pontos (ex: 5800, 5850, 5900)
            mult_redondo = 1.8 if (k_pts % 100 == 0) else (1.35 if (k_pts % 50 == 0) else 1.0)
            base_oi = int(np.exp(-350 * (dist ** 2)) * 4500 * fator_tempo * mult_redondo)
            base_oi = max(base_oi, 20)

            for tipo, mult in (("Call", 1.30 if dist >= 0 else 0.55), ("Put", 1.20 if dist <= 0 else 0.55)):
                oi = int(np.random.poisson(base_oi * mult))
                if oi <= 0:
                    continue
                vol_dia = int(oi * np.random.uniform(0.25, 1.45) * (1.9 if abs(dist) < 0.012 else 0.45))

                # Premio em pontos de WDO (R$ 10 por ponto no mini contrato)
                valor_intrinseco = max(spot_pts - k_pts, 0.0) if tipo == "Call" else max(k_pts - spot_pts, 0.0)
                premio_pts = round(valor_intrinseco + spot_pts * iv * np.sqrt(dte / 252.0) * 0.38 * np.exp(-18 * abs(dist)), 2)

                registros.append({
                    "Ticker_Opcao": f"DOL{idx_v+1}_{int(k_pts)}",
                    "Tipo": tipo,
                    "Strike_Pts": k_pts,
                    "Vencimento": pd.to_datetime(venc),
                    "Premio_Pts": max(premio_pts, 0.5),
                    "OI_Contratos": oi,
                    "Volume_Dia": max(vol_dia, 1),
                    "Spot_Pts": round(spot_pts, 2),
                    "Data_Ref": str(hoje)
                })

    return pd.DataFrame(registros)

if __name__ == "__main__":
    df = gerar_grade_wdo()
    if not df.empty:
        df.to_parquet(ARQUIVO_SAIDA, index=False)
        print(f"SUCESSO: {len(df)} series de Dolar salvas em {ARQUIVO_SAIDA}!")
