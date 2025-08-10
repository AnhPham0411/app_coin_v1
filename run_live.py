import os
import time
import math
import ccxt
import ta
import numpy as np
import pandas as pd
import platform
import subprocess
import torch as th
from stable_baselines3 import DQN
from datetime import datetime
import pandas as pd


SYMBOL = "SUI/USDT"
TIMEFRAMES = ["15m", "1h", "4h"]
LIMIT = 1000
EXCHANGE = ccxt.binance({"enableRateLimit": True})

MODEL_DQN_BASE = "models_1/dqn_trading_agent_SUI_USDT_15m_v2.zip"
MODEL_DQN_FT = ""

ENSEMBLE = True
W_FT = 0.7
W_BASE = 0.3
TEMP = 1.0

# ==== OB/FVG & Feature Engineering ====
#Phát hiện vùng Fair Value Gap (FVG) — nơi giá "nhảy" qua một khoảng không có giao dịch (liquidity void).
def add_fvg_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['fvg_bull'] = False
    df['fvg_bear'] = False
    df['fvg_low'] = np.nan
    df['fvg_high'] = np.nan
    for i in range(2, len(df)):
        hi_2 = df['high'].iloc[i-2]
        lo_2 = df['low'].iloc[i-2]
        hi = df['high'].iloc[i]
        lo = df['low'].iloc[i]
        if lo > hi_2:
            df.at[df.index[i], 'fvg_bull'] = True
            df.at[df.index[i], 'fvg_low'] = hi_2
            df.at[df.index[i], 'fvg_high'] = lo
        elif hi < lo_2:
            df.at[df.index[i], 'fvg_bear'] = True
            df.at[df.index[i], 'fvg_low'] = hi
            df.at[df.index[i], 'fvg_high'] = lo_2
    return df

#Nhận diện các Order Blocks — vùng giá mà lực mua/bán mạnh đã xuất hiện.
def add_ob_features(df: pd.DataFrame, atr_len: int = 14, disp_k: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    tr1 = (df['high'] - df['low']).abs()
    tr2 = (df['high'] - df['close'].shift(1)).abs()
    tr3 = (df['low'] - df['close'].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    df['ob_bull'] = False
    df['ob_bear'] = False
    df['ob_low'] = np.nan
    df['ob_high'] = np.nan
    last_red_idx = None
    last_green_idx = None
    for i in range(1, len(df)):
        prev_close = df['close'].iloc[i-1]
        cur_close = df['close'].iloc[i]
        rng = (df['high'].iloc[i] - df['low'].iloc[i])
        if df['close'].iloc[i-1] < df['open'].iloc[i-1]:
            last_red_idx = i-1
        elif df['close'].iloc[i-1] > df['open'].iloc[i-1]:
            last_green_idx = i-1
        if pd.notna(atr.iloc[i]) and rng > disp_k * atr.iloc[i] and cur_close > prev_close:
            if last_red_idx is not None:
                ob_low = df['low'].iloc[last_red_idx]
                ob_high = df['high'].iloc[last_red_idx]
                df.at[df.index[i], 'ob_bull'] = True
                df.at[df.index[i], 'ob_low'] = ob_low
                df.at[df.index[i], 'ob_high'] = ob_high
        if pd.notna(atr.iloc[i]) and rng > disp_k * atr.iloc[i] and cur_close < prev_close:
            if last_green_idx is not None:
                ob_low = df['low'].iloc[last_green_idx]
                ob_high = df['high'].iloc[last_green_idx]
                df.at[df.index[i], 'ob_bear'] = True
                df.at[df.index[i], 'ob_low'] = ob_low
                df.at[df.index[i], 'ob_high'] = ob_high
    return df

#Kết hợp cả hai công cụ nhận diện OB và FVG, sau đó kiểm tra xem giá hiện tại (close) có đang nằm trong các vùng này không.
def add_ob_fvg_all(df: pd.DataFrame) -> pd.DataFrame:
    df2 = add_fvg_features(df)
    df2 = add_ob_features(df2)
    price = df2['close']
    df2['in_fvg'] = df2['fvg_low'].notna() & df2['fvg_high'].notna() & (price.between(df2['fvg_low'], df2['fvg_high']))
    df2['in_ob'] = df2['ob_low'].notna() & df2['ob_high'].notna() & (price.between(df2['ob_low'], df2['ob_high']))
    return df2

#Thêm toàn bộ chỉ báo kỹ thuật, nhận diện OB/FVG và chuẩn hóa đầu vào cho mô hình.
def add_full_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['rsi'] = ta.momentum.RSIIndicator(df['close']).rsi()
    df['ema20'] = ta.trend.EMAIndicator(df['close'], window=20).ema_indicator()
    df['ema50'] = ta.trend.EMAIndicator(df['close'], window=50).ema_indicator()
    boll = ta.volatility.BollingerBands(df['close'])
    df['boll_lower'] = boll.bollinger_lband()
    df['boll_upper'] = boll.bollinger_hband()
    macd = ta.trend.MACD(df['close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['adx'] = ta.trend.ADXIndicator(df['high'], df['low'], df['close']).adx()
    df['atr'] = ta.volatility.AverageTrueRange(df['high'], df['low'], df['close']).average_true_range()
    df['price_change'] = df['close'].pct_change()
    df = add_ob_fvg_all(df)
    df['bias_ema20'] = df['close'] / df['ema20'] - 1.0
    eps = 1e-9
    df['rsi_n'] = (df['rsi'] - 50.0) / 50.0
    df['macd_n'] = (df['macd'] - df['macd_signal'])
    df['adx_n'] = (df['adx'] - 25.0) / 25.0
    df['atr_n'] = (df['atr'] / (df['close'] + eps))
    df['pc_n']  = df['price_change'].clip(-0.1, 0.1)
    df['boll_w'] = (df['boll_upper'] - df['boll_lower']) / (df['close'] + eps)
    df['bias_n'] = df['bias_ema20'].clip(-0.2, 0.2)
    df['vol_n']  = (df['volume'] - df['volume'].rolling(50).mean()) / (df['volume'].rolling(50).std() + eps)
    df['vol_n']  = df['vol_n'].fillna(0.0).clip(-5.0, 5.0)
    for c in ['in_ob', 'in_fvg', 'ob_bull', 'ob_bear', 'fvg_bull', 'fvg_bear']:
        df[c] = df[c].astype(float)
    df['ret'] = df['close'].pct_change().fillna(0.0)  # <-- THÊM DÒNG NÀY
    df = df.dropna().reset_index(drop=True)
    return df

#Trích thông tin từ một dòng dữ liệu thành vector đầu vào (state) cho mô hình học tăng cường.
def row_to_state(row: pd.Series, obs_dim: int = 19) -> np.ndarray:
    vec = np.array([
        row["close"],        # 1
        row["rsi_n"],        # 2
        row["ema20"],        # 3
        row["ema50"],        # 4
        row["boll_w"],       # 5
        row["macd_n"],       # 6
        row["adx_n"],        # 7
        row["atr_n"],        # 8
        row["pc_n"],         # 9
        row["bias_n"],       # 10
        row["vol_n"],        # 11
        row["boll_lower"],   # 12
        row["boll_upper"],   # 13
        row["in_ob"],        # 14
        row["in_fvg"],       # 15
        row["ob_bull"],      # 16
        row["ob_bear"],      # 17
        row["fvg_bull"],     # 18
        row["fvg_bear"],     # 19
    ], dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec[:obs_dim]

#Lấy dữ liệu nến OHLCV từ sàn (qua ccxt) và định dạng thành DataFrame có timezone phù hợp
def fetch_ohlcv(tf: str, limit: int = LIMIT) -> pd.DataFrame:
    ohlcv = EXCHANGE.fetch_ohlcv(SYMBOL, timeframe=tf, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    return df

#Thêm các chỉ báo kỹ thuật phổ biến vào dữ liệu OHLCV.
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rsi"] = ta.momentum.RSIIndicator(df["close"]).rsi()
    df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    df["ema50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
    boll = ta.volatility.BollingerBands(df["close"])
    df["boll_lower"] = boll.bollinger_lband()
    df["boll_upper"] = boll.bollinger_hband()
    macd = ta.trend.MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    adx = ta.trend.ADXIndicator(df["high"], df["low"], df["close"])
    df["adx"] = adx.adx()
    atr = ta.volatility.AverageTrueRange(df["high"], df["low"], df["close"])
    df["atr"] = atr.average_true_range()
    df["ret"] = df["close"].pct_change().fillna(0.0)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

#Đánh giá xu hướng thị trường hiện tại (Uptrend / Downtrend / Sideways)
def detect_trend(df: pd.DataFrame) -> dict:
    row = df.iloc[-1]
    slope_ema20 = (df["ema20"].iloc[-1] - df["ema20"].iloc[-5]) / max(1e-9, df["ema20"].iloc[-5])
    slope_ema50 = (df["ema50"].iloc[-1] - df["ema50"].iloc[-5]) / max(1e-9, df["ema50"].iloc[-5])
    macd_now = row["macd"]
    macd_sig = row["macd_signal"]
    adx_now = row["adx"]
    rsi_now = row["rsi"]

    up_score = 0
    up_score += 1 if row["ema20"] > row["ema50"] else 0
    up_score += 1 if slope_ema20 > 0 else 0
    up_score += 1 if macd_now > macd_sig else 0

    down_score = 0
    down_score += 1 if row["ema20"] < row["ema50"] else 0
    down_score += 1 if slope_ema20 < 0 else 0
    down_score += 1 if macd_now < macd_sig else 0

    if up_score >= 2 and adx_now >= 18:
        label = "Uptrend"
    elif down_score >= 2 and adx_now >= 18:
        label = "Downtrend"
    else:
        label = "Sideways"

    return {
        "label": label,
        "ema20": float(row["ema20"]),
        "ema50": float(row["ema50"]),
        "macd": float(macd_now),
        "macd_signal": float(macd_sig),
        "adx": float(adx_now),
        "rsi": float(rsi_now),
        "slope_ema20": float(slope_ema20),
        "slope_ema50": float(slope_ema50),
    }

#Dự báo giá mở cửa và đóng cửa tiếp theo + độ tin cậy
def forecast_next_open_close(df: pd.DataFrame, timeframe: str = "15m") -> dict:
    import numpy as np
    if len(df) < 10:
        price = float(df["close"].iloc[-1])
        return {"timeframe": timeframe, "open": price, "close": price, "confidence": 0.4}

    row = df.iloc[-1]
    close = float(row["close"])
    ema20 = float(row["ema20"])
    ema50 = float(row["ema50"])
    atr = float(row["atr"])
    adx = float(row["adx"])

    open_pred = close
    bias = (ema20 - ema50) * 0.25
    slope = ema20 - df["ema20"].iloc[-2]

    raw_close = close + slope + bias
    k = 1.2 if adx >= 25 else 0.8
    close_pred = float(np.clip(raw_close, close - k * atr, close + k * atr))

    base_conf = 0.45
    if adx >= 25:
        base_conf += 0.1
    if np.sign(bias) == np.sign(slope):
        base_conf += 0.05
    conf = float(max(0.35, min(0.85, base_conf)))

    return {
        "timeframe": timeframe,
        "open": open_pred,
        "close": close_pred,
        "confidence": conf
    }

#Chuyển vector điểm số thành phân phối xác suất.
def softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    x = x / max(1e-8, temp)
    x = x - np.max(x)
    e = np.exp(x)
    p = e / np.sum(e)
    return p

#Tải mô hình DQN từ đường dẫn MODEL_DQN_BASE nếu có.
def load_models():
    models = {"dqn_base": None}
    if os.path.exists(MODEL_DQN_BASE):
        try:
            models["dqn_base"] = DQN.load(MODEL_DQN_BASE)
        except Exception as e:
            print(f"[WARN] Không load được DQN base: {e}")
    
    return models

#Chức năng: Dự đoán hành động từ mô hình DQN và tính toán xác suất lựa chọn.
#Nếu mô hình None, trả về hành động mặc định và xác suất đều nhau.
#Chuyển đổi trạng thái sang tensor và chạy qua mạng nơron để lấy Q-values.
#Xử lý các trường hợp output có 3 giá trị hoặc chỉ có 1 action ID.
#Chuyển Q-values thành xác suất bằng softmax có tham số nhiệt độ TEMP.
#Trả về action có Q-value cao nhất và xác suất tương ứng.
#💡 Dùng để quyết định "nên mua, bán hay giữ" với độ tin cậy theo xác suất.
def dqn_action_and_probs(model: DQN, state_19: np.ndarray):
    default_action = 0
    default_probs = np.array([0.34, 0.33, 0.33], dtype=np.float32)

    if model is None:
        return default_action, default_probs

    try:
        device = model.policy.device
        obs = th.as_tensor(state_19, dtype=th.float32, device=device).unsqueeze(0)

        with th.no_grad():
            # Ép dùng forward để lấy Q-values, tránh __call__ bị override
            out = model.policy.forward(obs)

        out_np = out.detach().cpu().numpy()

        # Chuẩn hóa về vector 1D
        if out_np.ndim == 2 and out_np.shape[0] == 1:
            vec = out_np[0]
        else:
            vec = out_np.reshape(-1)

        # Các trường hợp hợp lệ
        if vec.size == 3:
            q_values = vec.astype(np.float32)
        elif vec.size == 1 and int(vec[0]) in (0, 1, 2):
            # Model trả về action id → dựng pseudo Q-values để suy ra probs
            action_id = int(vec[0])
            q_values = np.full(3, -10.0, dtype=np.float32)
            q_values[action_id] = 10.0
        else:
            print(f"[WARN] Invalid model output shape: {out_np.shape}, values={vec}")
            return default_action, default_probs

        # Softmax với nhiệt độ TEMP (đảm bảo TEMP > 0)
        probs = softmax(q_values, temp=TEMP)
        action = int(np.argmax(q_values))
        return action, probs.astype(np.float32)

    except Exception as e:
        print(f"[WARN] DQN probs fallback: {e}")
        return default_action, default_probs


#Chức năng: Gộp nhiều xác suất từ các mô hình con (ensemble) theo trọng số.
#Duyệt qua từng bộ xác suất pi với trọng số wi, rồi cộng dồn có trọng số.
#Chuẩn hóa vector kết quả về tổng = 1.
#💡 Dùng để tạo ra quyết định cuối cùng từ nhiều mô hình nhỏ — khôn ngoan như hội đồng chuyên gia vậy 😄.
def ensemble_probs_fn(p_list, w_list):
    p = np.zeros_like(p_list[0])
    for pi, wi in zip(p_list, w_list):
        p += wi * pi
    p = p / max(1e-9, p.sum())
    return p


#Chức năng: Đề xuất thông số giao dịch gồm TP, SL, RR, và xác suất khớp lệnh.
#Tính toán TP/SL dựa vào ATR và chiều giao dịch.
#Ước lượng xu hướng (drift) từ dữ liệu gần nhất (ret).
#Tính độ biến động (atr_pct) và độ mạnh xu hướng (adx_norm).
#Tính điểm score để xác định fill_prob: xác suất khớp lệnh kỳ vọng.
#Tính RR (Risk/Reward ratio).
#💡 Đây là bộ óc chiến lược của bot — đưa ra kịch bản giao dịch hợp lý tùy tình huống thị trường.
def propose_order(side: str, price: float, atr: float, adx: float, df: pd.DataFrame) -> dict:
    atr_mult_tp = 1.0
    atr_mult_sl = 1.0
    tp = price + atr_mult_tp * atr if side == "BUY" else price - atr_mult_tp * atr
    sl = price - atr_mult_sl * atr if side == "BUY" else price + atr_mult_sl * atr

    k = min(20, len(df) - 1)
    drift = float(df["ret"].iloc[-k:].mean()) if k > 0 else 0.0
    atr_pct = atr / max(1e-9, price)
    adx_norm = min(1.0, adx / 35.0)

    tp_dist = abs(tp - price) / price
    sl_dist = abs(price - sl) / price

    score = 0.0
    score += (drift / max(1e-6, atr_pct)) * (0.6 if side == "BUY" else -0.6)
    score += (sl_dist - tp_dist) * 10.0
    score += adx_norm * 1.0
    fill_prob = 1.0 / (1.0 + math.exp(-score))
    fill_prob = float(max(0.1, min(0.9, fill_prob)))

    rr = tp_dist / max(1e-9, sl_dist)
    return {"side": side, "entry": price, "tp": tp, "sl": sl, "rr": rr, "fill_prob": fill_prob}


#Chức năng: Chuẩn hóa giá thành chuỗi 4 chữ số thập phân ('%.4f')
def format_price(x: float) -> str:
    return f"{x:.4f}"

def is_near_level(price, level, atr, k_near=0.35):
    if level is None:
        return False
    return abs(price - level) <= max(1e-9, k_near * atr)

def breakout_ready(price, last_high, last_low, level, atr, adx, side, k_near=0.35, adx_min=25.0):
    if level is None or atr <= 0:
        return False
    near = is_near_level(price, level, atr, k_near)
    strong = adx >= adx_min
    if side == "BUY":
        touch = last_high >= level - 0.05 * atr
    else:
        touch = last_low <= level + 0.05 * atr
    return near and strong and touch

def plan_breakout_order(
    price, last_close, last_high, last_low, atr, adx,
    trend_label, ema20, ema50, support=None, resistance=None,
    mode="auto"
):
    assert mode in ("auto", "break", "retest", "off")
    if mode == "off":
        return None

    is_buy_bias = (trend_label == "Uptrend") or (trend_label not in ("Uptrend", "Downtrend") and ema20 > ema50)
    side_buy_ok = resistance and breakout_ready(price, last_high, last_low, resistance, atr, adx, "BUY")
    side_sell_ok = support and breakout_ready(price, last_high, last_low, support, atr, adx, "SELL")

    chosen = None
    if mode == "break":
        chosen = "break"
    elif mode == "retest":
        chosen = "retest"
    else:
        if side_buy_ok and last_close > resistance + 0.05 * atr:
            chosen = "retest"
        elif side_sell_ok and last_close < support - 0.05 * atr:
            chosen = "retest"
        else:
            chosen = "break"

    side, level = None, None
    if side_buy_ok and (is_buy_bias or not side_sell_ok):
        side, level = "BUY", resistance
    elif side_sell_ok:
        side, level = "SELL", support
    else:
        return None

    trigger_buf = max(0.05 * atr, 0.2 * atr if adx < 25 else 0.05 * atr)
    slip_buf = 0.05 * atr
    retest_pad = 0.02 * atr
    max_offset_pct = 0.05

    order = {"side": side}

    if chosen == "break":
        trigger = level + trigger_buf if side == "BUY" else level - trigger_buf
        limit = trigger + slip_buf if side == "BUY" else trigger - slip_buf
        base_price = trigger
    else:
        entry = level + retest_pad if side == "BUY" else level - retest_pad
        base_price = entry

    tp, sl, rr = dynamic_tp_sl(
        price=base_price, atr=atr, trend_label=trend_label, adx=adx,
        ema20=ema20, ema50=ema50, support=None, resistance=None
    )

    tp = min(tp, base_price + max_offset_pct * base_price) if side == "BUY" else max(tp, base_price - max_offset_pct * base_price)
    sl = max(sl, base_price - max_offset_pct * base_price) if side == "BUY" else min(sl, base_price + max_offset_pct * base_price)

    valid = (tp > base_price and sl < base_price) if side == "BUY" else (tp < base_price and sl > base_price)
    rr_real = (tp - base_price) / max(base_price - sl, 1e-9) if side == "BUY" else (base_price - tp) / max(sl - base_price, 1e-9)

    if not valid or rr_real < 1.2:
        return None

    if chosen == "break":
        order.update({
            "type": "STOP_LIMIT",
            "trigger": round(trigger, 6),
            "limit": round(limit, 6),
            "entry": round(base_price, 6),
            "tp": round(tp, 6),
            "sl": round(sl, 6),
            "rr": float(round(rr_real, 2))
        })
    else:
        order.update({
            "type": "LIMIT_RETEST",
            "entry": round(base_price, 6),
            "tp": round(tp, 6),
            "sl": round(sl, 6),
            "rr": float(round(rr_real, 2))
        })
    return order

def build_order(
    price, last_close, last_high, last_low, atr, adx, trend_label, ema20, ema50,
    support=None, resistance=None, breakout_mode="auto"
):
    bo = plan_breakout_order(
        price, last_close, last_high, last_low, atr, adx,
        trend_label, ema20, ema50, support, resistance, mode=breakout_mode
    )
    if bo:
        return bo

    tp, sl, rr = dynamic_tp_sl(
        price=price, atr=atr, trend_label=trend_label, adx=adx,
        ema20=ema20, ema50=ema50, support=support, resistance=resistance
    )
    side = "BUY" if (trend_label == "Uptrend" or (trend_label not in ("Uptrend", "Downtrend") and ema20 > ema50)) else "SELL"
    entry = price

    valid = tp > entry and sl < entry if side == "BUY" else tp < entry and sl > entry
    rr_real = (tp - entry) / max(entry - sl, 1e-9) if side == "BUY" else (entry - tp) / max(sl - entry, 1e-9)

    if not valid or rr_real < 1.2:
        return None

    return {
        "type": "MARKET",
        "side": side,
        "entry": round(entry, 6),
        "tp": round(tp, 6),
        "sl": round(sl, 6),
        "rr": float(round(rr_real, 2))
    }


#tính rr
def compute_rr(adx: float, atr_pct: float, bias: float, slope: float) -> float:
    rr = 1.5  # nền tảng
    if adx >= 25:
        rr += 0.3
    if atr_pct < 0.02:  # biến động hẹp → có thể đặt SL chặt hơn
        rr += 0.3
    if (bias * slope) > 0:  # động lượng đồng pha
        rr += 0.2
    return float(max(1.2, min(3.0, round(rr, 2))))


#Chức năng: Tính toán TP (Take Profit), SL (Stop Loss) và tỷ lệ RR dựa trên ATR, ADX và xu hướng hiện tại.
#✅ Có điều chỉnh theo vùng hỗ trợ/kháng cự để tránh chốt lời quá xa.
def dynamic_tp_sl(price, atr, trend_label, adx, ema20, ema50, support=None, resistance=None):
    atr_pct = atr / max(price, 1e-9)
    bias = ema20 - ema50
    slope = bias  # có thể thay bằng (ema20_now - ema20_prev) nếu dùng chuỗi
    rr_ratio = compute_rr(adx=adx, atr_pct=atr_pct, bias=bias, slope=slope)

    tp_dist = atr * (1.2 if adx >= 25 else 0.8)
    sl_dist = max(tp_dist / rr_ratio, 0.25 * atr)  # đảm bảo SL không quá gần

    # Chiều lệnh BUY/SELL
    is_buy = (
        trend_label == "Uptrend" or
        (trend_label == "Neutral" and ema20 > ema50)
    )

    # TP/SL sơ bộ
    if is_buy:
        tp = price + tp_dist
        sl = price - sl_dist
    else:
        tp = price - tp_dist
        sl = price + sl_dist

    # Buffer quanh resistance/support
    buffer = 0.1 * atr
    if is_buy and resistance:
        tp = min(tp, resistance - buffer)
    if not is_buy and support:
        tp = max(tp, support + buffer)

    # Giới hạn biên độ an toàn
    max_offset = price * 0.05
    tp = min(tp, price + max_offset) if is_buy else max(tp, price - max_offset)
    sl = max(sl, price - max_offset) if is_buy else min(sl, price + max_offset)

    # Đảm bảo TP/SL tối thiểu sau kẹp
    tp_min = price + 0.25 * atr if is_buy else price - 0.25 * atr
    tp = max(tp, tp_min) if is_buy else min(tp, tp_min)

    # RR thực tế
    rr_real = (tp - price) / max(price - sl, 1e-9) if is_buy else (price - tp) / max(sl - price, 1e-9)

    return round(tp, 6), round(sl, 6), round(rr_real, 2)


#Chức năng: Trích vùng hỗ trợ và kháng cự từ 20 nến gần nhất dựa vào giá cao/thấp.
def detect_support_resistance(df, lookback=20):
    recent = df.tail(lookback)
    support = recent["low"].min()
    resistance = recent["high"].max()
    return support, resistance

def timeframe_to_seconds(tf: str) -> int:
    unit = tf[-1].lower()
    n = int(tf[:-1])
    if unit == 'm':
        return n * 60
    if unit == 'h':
        return n * 3600
    if unit == 'd':
        return n * 86400
    return 900  # mặc định 15m

def run():
    init_log()
    models = load_models()
    print(f"[INFO] Loaded models: DQN_base={models['dqn_base'] is not None}")
    import pandas as pd
    actions_map = {0: "HOLD", 1: "BUY", 2: "SELL"}
    open_order = None       # vị thế đang mở
    pending_order = None    # lệnh chờ khớp (breakout/retest)
    now = datetime.now()
    while True:
        try:
            ticker = EXCHANGE.fetch_ticker(SYMBOL)
            now_dt_utc = pd.to_datetime(ticker["datetime"])
            now = now_dt_utc.tz_convert("Asia/Ho_Chi_Minh")
            now_str = now.strftime('%Y-%m-%d %H:%M:%S %Z')
            last_price = float(ticker["last"])

            dfs, trends, forecasts = {}, {}, {}
            for tf in TIMEFRAMES:
                df_raw = fetch_ohlcv(tf)
                if tf == "15m":
                    df = add_full_features(df_raw)
                else:
                    df = add_indicators(df_raw)
                if len(df) < 30:
                    raise RuntimeError(f"Not enough data for {tf}")
                dfs[tf] = df
                trends[tf] = detect_trend(df)
                forecasts[tf] = forecast_next_open_close(df, tf)

            # --- STATE 19 chiều cho DQN ---
            row = dfs["15m"].iloc[-1]
            state_19 = row_to_state(row, obs_dim=19)

            # --- Predict DQN ---
            a_base, p_base = dqn_action_and_probs(models["dqn_base"], state_19)

            if ENSEMBLE and (models["dqn_base"] is not None):
                p_list, w_list = [], []
                if models["dqn_base"] is not None:
                    p_list.append(np.array([p_base[0], p_base[1], p_base[2]])); w_list.append(W_BASE)
                p_ens = ensemble_probs_fn(p_list, w_list)
                a_ens = int(np.argmax(p_ens))
                action_label = actions_map[a_ens]
                probs_to_show = {"hold": float(p_ens[0]), "buy": float(p_ens[1]), "sell": float(p_ens[2])}
                source = "Ensemble(DQN_ft/base)"
            elif models["dqn_base"] is not None:
                action_label = actions_map[a_base]
                probs_to_show = {"hold": float(p_base[0]), "buy": float(p_base[1]), "sell": float(p_base[2])}
                source = "DQN_base"
            else:
                action_label = "HOLD"
                probs_to_show = {"hold": 0.34, "buy": 0.33, "sell": 0.33}
                source = "Fallback"

            # --- S/R 15m và giá trị nến gần nhất ---
            support, resistance = detect_support_resistance(dfs["15m"], lookback=20)
            row15 = dfs["15m"].iloc[-1]
            last_close_15 = float(row15["close"])
            last_high_15 = float(row15["high"])
            last_low_15 = float(row15["low"])

            # --- Quyết định lệnh ---
            order = None  # đề xuất lệnh mới (nếu có)
            if (action_label != "HOLD") and (open_order is None) and (pending_order is None):
                # Ưu tiên breakout/retest
                bo = build_order(
                    price=last_price,
                    last_close=last_close_15,
                    last_high=last_high_15,
                    last_low=last_low_15,
                    atr=float(row15["atr"]),
                    adx=float(row15["adx"]),
                    trend_label=trends["15m"]["label"],
                    ema20=float(row15["ema20"]),
                    ema50=float(row15["ema50"]),
                    support=support,
                    resistance=resistance,
                    breakout_mode="auto"  # "auto" | "break" | "retest" | "off"
                )

                # Chỉ nhận breakout nếu cùng chiều với action của DQN
                if bo and bo.get("side") == action_label:
                    order = bo
                    # gán xác suất khớp tham khảo
                    order["fill_prob"] = 0.45 if order["type"] == "STOP_LIMIT" else 0.35
                else:
                    # Fallback: tạo lệnh MARKET nếu breakout không hợp lệ hoặc khác chiều DQN
                    order = build_order(
                        price=last_price,
                        last_close=last_close_15,
                        last_high=last_high_15,
                        last_low=last_low_15,
                        atr=float(row15["atr"]),
                        adx=float(row15["adx"]),
                        trend_label=trends["15m"]["label"],
                        ema20=float(row15["ema20"]),
                        ema50=float(row15["ema50"]),
                        support=support,
                        resistance=resistance,
                        breakout_mode="off"  # ép dùng MARKET trực tiếp, không breakout nữa
                    )
                        # Đảm bảo chỉ nhận lệnh nếu đúng chiều dự đoán của DQN
                    if order and order["side"] != action_label:
                        order = None


            # --- Xử lý tạo lệnh: pending vs open ---
            if order:
                if order["type"] == "MARKET" and open_order is None:
                    # Mở vị thế ngay
                    open_order = {
                        "type": order["type"],
                        "side": order["side"],
                        "timeframe": "15m",
                        "source": source,
                        "entry_time": now_str,
                        "entry": float(order["entry"]),
                        "tp": float(order["tp"]),
                        "sl": float(order["sl"]),
                        "rr": float(order["rr"]),
                        "probs": probs_to_show,
                        "fill_prob": float(order["fill_prob"])
                    }
                    log_open(
                        side=open_order["side"],
                        timeframe=open_order["timeframe"],
                        source=open_order["source"],
                        entry_time=open_order["entry_time"],
                        entry=open_order["entry"],
                        tp=open_order["tp"],
                        sl=open_order["sl"],
                        rr=open_order["rr"],
                        probs=open_order["probs"],
                        fill_prob=open_order["fill_prob"]
                    )
                elif order["type"] in ("STOP_LIMIT", "LIMIT_RETEST") and (pending_order is None) and (open_order is None):
                    # Tạo lệnh chờ khớp
                    pending_order = dict(order)
                    pending_order["created_time"] = now_str
                    pending_order["source"] = source
                    pending_order["timeframe"] = "15m"
                    pending_order["probs"] = probs_to_show
            # =================== INSERT START: pre-fill invalidation ===================
            # Hủy lệnh chờ nếu mất hiệu lực trước khi khớp (SL/TP chạm trước, drift, timeout)
            if (pending_order is not None) and (open_order is None):
                p = pending_order
                side = str(p.get("side", "")).upper()            # "BUY" / "SELL"
                tf = p.get("timeframe", "15m")                   # ví dụ "15m"
                typ = p.get("type", "STOP_LIMIT")                # "STOP_LIMIT" / "LIMIT_RETEST"

                # Chuẩn hoá dữ liệu cốt lõi
                entry = float(p.get("entry"))
                sl = float(p.get("sl") or p.get("SL"))
                tp = float(p.get("tp") or p.get("TP"))

                # 1) Vi phạm SL trước khi khớp
                breached_sl = (side == "BUY" and float(last_price) <= sl) or (side == "SELL" and float(last_price) >= sl)

                # 2) Chạm TP trước khi khớp (cơ hội đã qua)
                touched_tp_now = (side == "BUY" and float(last_price) >= tp) or (side == "SELL" and float(last_price) <= tp)

                # 3) Drift > 1.5×ATR (dùng ATR 15m; fallback nhỏ để tránh 0)
                try:
                    atr_now = float(row15["atr"])
                except Exception:
                    atr_now = 0.05
                drift_points = abs(float(last_price) - entry)
                too_far = (atr_now > 0) and (drift_points > 1.5 * atr_now)

                # 4) Timeout: quá 4 nến theo timeframe
                import pandas as pd
                created_ts = pd.to_datetime(p.get("created_time") or p.get("entry_time"), errors="coerce")
                now_ts = pd.to_datetime(now_str)  # dùng now_str có sẵn để đồng bộ thời gian
                elapsed_sec = float((now_ts - created_ts).total_seconds()) if isinstance(created_ts, pd.Timestamp) else 0.0
                max_wait_sec = 4 * timeframe_to_seconds(tf)
                timeout = elapsed_sec > max_wait_sec

                # Tổng hợp lý do
                reason = None
                if breached_sl:
                 reason = "prefill SL breached"
                elif touched_tp_now:
                    reason = "prefill TP touched"
                elif too_far:
                    reason = f"drift too far ({drift_points:.4f} > 1.5×ATR={1.5*atr_now:.4f})"
                elif timeout:
                    reason = f"timeout ({elapsed_sec:.0f}s > {max_wait_sec:.0f}s)"

                if reason:
                    print(f"[CANCEL] Pending {typ} {side} cancelled: {reason}")
                    # Nếu bạn có hàm log_cancel(...) thì gọi tại đây
                    pending_order = None
            # =================== INSERT END: pre-fill invalidation ===================

            #            --- Kiểm tra khớp lệnh pending ---
            if pending_order and open_order is None:
                p = pending_order
                side = p["side"]
                if p["type"] == "STOP_LIMIT":
                    # Trigger khi vượt ngưỡng
                    if (side == "BUY" and last_price >= p["trigger"]) or (side == "SELL" and last_price <= p["trigger"]):
                        entry = float(p["entry"])  # dùng trigger làm entry
                        open_order = {
                            "type": p["type"],
                            "side": side,
                            "timeframe": p["timeframe"],
                            "source": p["source"],
                            "entry_time": now_str,
                            "entry": entry,
                            "tp": float(p["tp"]),
                            "sl": float(p["sl"]),
                            "rr": float(p["rr"]),
                            "probs": p["probs"],
                            "fill_prob": float(p.get("fill_prob", 0.45))
                        }
                        log_open(
                            side=open_order["side"],
                            timeframe=open_order["timeframe"],
                            source=open_order["source"],
                            entry_time=open_order["entry_time"],
                            entry=open_order["entry"],
                            tp=open_order["tp"],
                            sl=open_order["sl"],
                            rr=open_order["rr"],
                            probs=open_order["probs"],
                            fill_prob=open_order["fill_prob"]
                        )
                        pending_order = None

                elif p["type"] == "LIMIT_RETEST":
                    # Trigger khi giá hồi về entry
                    entry_hit = (last_price <= p["entry"]) if side == "BUY" else (last_price >= p["entry"])
                    if entry_hit:
                        entry = float(p["entry"])
                        open_order = {
                            "type": p["type"],
                            "side": side,
                            "timeframe": p["timeframe"],
                            "source": p["source"],
                            "entry_time": now_str,
                            "entry": entry,
                            "tp": float(p["tp"]),
                            "sl": float(p["sl"]),
                            "rr": float(p["rr"]),
                            "probs": p["probs"],
                            "fill_prob": float(p.get("fill_prob", 0.35))
                        }
                        log_open(
                            side=open_order["side"],
                            timeframe=open_order["timeframe"],
                            source=open_order["source"],
                            entry_time=open_order["entry_time"],
                            entry=open_order["entry"],
                            tp=open_order["tp"],
                            sl=open_order["sl"],
                            rr=open_order["rr"],
                            probs=open_order["probs"],
                            fill_prob=open_order["fill_prob"]
                        )
                        pending_order = None

            # --- Quản trị vị thế mở (TP/SL) ---
            if open_order is not None:
                side = open_order["side"]
                entry = open_order["entry"]
                tp = open_order["tp"]
                sl = open_order["sl"]

                hit = None
                exit_price = None
                if side == "BUY":
                    if last_price >= tp:
                        hit = "TP reached"; exit_price = tp
                    elif last_price <= sl:
                        hit = "SL reached"; exit_price = sl
                elif side == "SELL":
                    if last_price <= tp:
                        hit = "TP reached"; exit_price = tp
                    elif last_price >= sl:
                        hit = "SL reached"; exit_price = sl

                if hit is not None:
                    if side == "BUY":
                        profit_pct = (exit_price - entry) / entry * 100.0
                    else:
                        profit_pct = (entry - exit_price) / entry * 100.0

                    log_close(
                        side=open_order["side"],
                        timeframe=open_order["timeframe"],
                        source=open_order["source"],
                        entry_time=open_order["entry_time"],
                        entry=open_order["entry"],
                        tp=open_order["tp"],
                        sl=open_order["sl"],
                        rr=open_order["rr"],
                        probs=open_order["probs"],
                        fill_prob=open_order["fill_prob"],
                        exit_time=now_str,
                        exit_price=float(exit_price),
                        outcome=hit,
                        profit_pct=float(profit_pct)
                    )
                    open_order = None
                    pending_order = None
                    
            # --- In console ---
            print("\n" + "=" * 80)
            print(f"Thời gian: {now_str}")
            print(f"Model nguồn: {source}")
            print(f"Symbol: {SYMBOL} | Giá hiện tại: {format_price(last_price)}")
            print("-" * 80)

            for tf in TIMEFRAMES:
                tr = trends[tf]
                print(f"[{tf}] Xu thế: {tr['label']} | ADX: {tr['adx']:.1f} | RSI: {tr['rsi']:.1f} "
                      f"| EMA20:{tr['ema20']:.4f} EMA50:{tr['ema50']:.4f} "
                      f"| slope20:{tr['slope_ema20']:.4f} slope50:{tr['slope_ema50']:.4f}")

            print("-" * 80)
            print("Dự đoán nến kế tiếp (ước lượng):")
            for tf in TIMEFRAMES:
                fc = forecasts[tf]
                print(f"  {tf}: Open≈{format_price(fc['open'])} | Close≈{format_price(fc['close'])} "
                      f"| Độ tin cậy≈{fc['confidence']*100:.1f}%")

            print("-" * 80)
            print(f"Dự đoán hành động: {action_label} | "
                  f"P(HOLD)={probs_to_show['hold']:.2f} P(BUY)={probs_to_show['buy']:.2f} P(SELL)={probs_to_show['sell']:.2f}")

            if order:
                if order["type"] == "MARKET":
                    print(f"Lệnh đề xuất [15m]: {order['side']} "
                          f"| Entry={format_price(order['entry'])} "
                          f"| TP={format_price(order['tp'])} "
                          f"| SL={format_price(order['sl'])} "
                          f"| RR={order['rr']:.2f} "
                          f"| Xác suất khớp≈{order['fill_prob']*100:.1f}%")
                elif order["type"] == "STOP_LIMIT":
                    print(f"Lệnh đề xuất [15m]: {order['side']} (BREAKOUT STOP-LIMIT) "
                          f"| Trigger={format_price(order['trigger'])} "
                          f"| Limit={format_price(order['limit'])} "
                          f"| Entry≈{format_price(order['entry'])} "
                          f"| TP={format_price(order['tp'])} "
                          f"| SL={format_price(order['sl'])} "
                          f"| RR={order['rr']:.2f} "
                          f"| Xác suất khớp≈{order['fill_prob']*100:.1f}%")
                elif order["type"] == "LIMIT_RETEST":
                    print(f"Lệnh đề xuất [15m]: {order['side']} (RETEST LIMIT) "
                          f"| Entry={format_price(order['entry'])} "
                          f"| TP={format_price(order['tp'])} "
                          f"| SL={format_price(order['sl'])} "
                          f"| RR={order['rr']:.2f} "
                          f"| Xác suất khớp≈{order['fill_prob']*100:.1f}%")
            else:
                # Nếu không có đề xuất mới, nhưng có pending thì vẫn in
                if pending_order:
                    p = pending_order
                    if p["type"] == "STOP_LIMIT":
                        print(f"Lệnh chờ khớp [15m]: {p['side']} (BREAKOUT STOP-LIMIT) "
                              f"| Trigger={format_price(p['trigger'])} "
                              f"| Limit={format_price(p['limit'])} "
                              f"| Entry≈{format_price(p['entry'])} "
                              f"| TP={format_price(p['tp'])} "
                              f"| SL={format_price(p['sl'])} "
                              f"| RR={p['rr']:.2f} "
                              f"| Xác suất khớp≈{p.get('fill_prob', 0.45)*100:.1f}%")
                    elif p["type"] == "LIMIT_RETEST":
                        print(f"Lệnh chờ khớp [15m]: {p['side']} (RETEST LIMIT) "
                              f"| Entry={format_price(p['entry'])} "
                              f"| TP={format_price(p['tp'])} "
                              f"| SL={format_price(p['sl'])} "
                              f"| RR={p['rr']:.2f} "
                              f"| Xác suất khớp≈{p.get('fill_prob', 0.35)*100:.1f}%")
                else:
                    print("Không đề xuất lệnh (HOLD).")

            print("=" * 80)
            time.sleep(5)

        except Exception as e:
            print(f"[ERROR] {e}")
            time.sleep(5)

LOG_FILE = "trade_log.csv"

def init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            f.write("type,timeframe,source,entry_time,entry,TP,SL,rr,probs_hold,probs_buy,probs_sell,fill_prob,exit_time,exit_price,outcome,profit_pct\n")

def log_open(side, timeframe, source, entry_time, entry, tp, sl, rr, probs, fill_prob):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{side},{timeframe},{source},{entry_time},{entry:.6f},{tp:.6f},{sl:.6f},{rr:.3f},"
                f"{probs.get('hold',0):.4f},{probs.get('buy',0):.4f},{probs.get('sell',0):.4f},{fill_prob:.4f},,,,\n")

def log_close(side, timeframe, source, entry_time, entry, tp, sl, rr, probs, fill_prob, exit_time, exit_price, outcome, profit_pct):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{side},{timeframe},{source},{entry_time},{entry:.6f},{tp:.6f},{sl:.6f},{rr:.3f},"
                f"{probs.get('hold',0):.4f},{probs.get('buy',0):.4f},{probs.get('sell',0):.4f},{fill_prob:.4f},"
                f"{exit_time},{exit_price:.6f},{outcome},{profit_pct:.4f}\n")

if __name__ == "__main__":
    run()