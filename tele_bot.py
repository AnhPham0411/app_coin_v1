import csv
import time
from pathlib import Path
import requests
import argparse
from typing import Dict, Optional
#python tele_bot.py --token "7039597450:AAFiYjGwLpI2S5ppULTScq00IHAwUzGe5dM" --chat "1810030057"
#-4989515979
#https://api.telegram.org/bot7039597450:AAFiYjGwLpI2S5ppULTScq00IHAwUzGe5dM/getUpdates
# ============== HÀM TIỆN ÍCH ==============
def try_float(x: Optional[str]) -> Optional[float]:
    if x is None: 
        return None
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except:
        return None

def load_sent_set(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

def append_sent(path: Path, key: str):
    with open(path, "a", encoding="utf-8") as f:
        f.write(key + "\n")

def make_open_key(row: Dict) -> str:
    side = row.get("type", "").upper().strip()
    dt = row.get("entry_time", "").strip()
    entry = try_float(row.get("entry"))
    tp = try_float(row.get("TP"))
    sl = try_float(row.get("SL"))
    entry_s = f"{entry:.6f}" if entry is not None else "none"
    tp_s = f"{tp:.6f}" if tp is not None else "none"
    sl_s = f"{sl:.6f}" if sl is not None else "none"
    return f"{side}_{entry_s}_{tp_s}_{sl_s}_{dt}"

def make_close_key(row: Dict) -> str:
    side = row.get("type", "").upper().strip()
    dt = row.get("entry_time", "").strip()
    exit_time = (row.get("exit_time") or "").strip()
    exit_price = try_float(row.get("exit_price"))
    exit_s = f"{exit_price:.6f}" if exit_price is not None else "none"
    return f"{side}_{dt}_{exit_time}_{exit_s}"

def format_open_message(row: Dict) -> str:
    side = row.get("type", "").upper()
    entry_time = row.get("entry_time", "")
    entry = try_float(row.get("entry"))
    tp = try_float(row.get("TP"))
    sl = try_float(row.get("SL"))
    rr = try_float(row.get("rr"))
    fill_prob = try_float(row.get("fill_prob"))
    tf = row.get("timeframe", "")
    src = row.get("source", "")
    arrow = "🟢 BUY" if side == "BUY" else "🔴 SELL"
    lines = [
        f"🔔 Tín hiệu mới",
        f"{arrow} | TF: {tf} | Src: {src}",
        f"⏱ {entry_time}",
        f"📌 Entry: {entry:.6f}" if entry is not None else "📌 Entry: —",
        f"🎯 TP: {tp:.6f}" if tp is not None else "🎯 TP: —",
        f"🛑 SL: {sl:.6f}" if sl is not None else "🛑 SL: —",
    ]
    if rr is not None:
        lines.append(f"📊 R:R: {rr:.2f}")
    if fill_prob is not None:
        lines.append(f"📈 Fill Prob: {fill_prob:.2%}")
    return "\n".join(lines)

def format_close_message(row: Dict) -> str:
    side = row.get("type", "").upper()
    entry_time = row.get("entry_time", "")
    exit_time = row.get("exit_time", "")
    entry = try_float(row.get("entry"))
    exit_price = try_float(row.get("exit_price"))
    outcome = row.get("outcome", "") or "closed"
    pct = try_float(row.get("profit_pct"))
    tf = row.get("timeframe", "")
    src = row.get("source", "")
    arrow = "🟢 BUY" if side == "BUY" else "🔴 SELL"
    lines = [
        f"🔔 Cập nhật lệnh",
        f"{arrow} | TF: {tf} | Src: {src}",
        f"⏱ {entry_time} → {exit_time}",
        f"💠 Entry: {entry:.6f}" if entry is not None else "💠 Entry: —",
        f"🏁 Exit: {exit_price:.6f}" if exit_price is not None else "🏁 Exit: —",
        f"📌 Outcome: {outcome}",
    ]
    if pct is not None:
        lines.append(f"💹 PnL: {pct:.4f}%")
    return "\n".join(lines)

def send_telegram(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            return True
        print("[ERROR] Telegram response:", r.status_code, r.text)
        return False
    except Exception as e:
        print("[ERROR] Telegram send failed:", e)
        return False

# ============== LOOP CHÍNH ==============
def monitor_csv(csv_path: str, token: str, chat_id: str):
    STATE_DIR = Path("./state")
    STATE_DIR.mkdir(exist_ok=True)
    SENT_NEW_FILE = STATE_DIR / "sent_new_ids.txt"
    SENT_CLOSE_FILE = STATE_DIR / "sent_close_ids.txt"

    sent_new = load_sent_set(SENT_NEW_FILE)
    sent_close = load_sent_set(SENT_CLOSE_FILE)

    print(f"[*] Watching CSV: {Path(csv_path).resolve()}")
    print(f"[*] Sent (open): {len(sent_new)} | Sent (close): {len(sent_close)}")

    while True:
        try:
            if not Path(csv_path).exists():
                time.sleep(2.0)
                continue

            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            if not rows:
                time.sleep(2.0)
                continue

            rows = rows[-200:]  # chỉ lấy dòng mới nhất

            for row in rows:
                exit_time = (row.get("exit_time") or "").strip()
                if exit_time == "":
                    key = make_open_key(row)
                    if key not in sent_new:
                        msg = format_open_message(row)
                        ok = send_telegram(token, chat_id, msg)
                        if ok:
                            append_sent(SENT_NEW_FILE, key)
                            sent_new.add(key)
                            print(f"[OPEN] Sent: {key}")
                else:
                    key = make_close_key(row)
                    if key not in sent_close:
                        msg = format_close_message(row)
                        ok = send_telegram(token, chat_id, msg)
                        if ok:
                            append_sent(SENT_CLOSE_FILE, key)
                            sent_close.add(key)
                            print(f"[CLOSE] Sent: {key}")

        except KeyboardInterrupt:
            print("\n[*] Stopped.")
            break
        except Exception as e:
            print("[ERROR] loop:", e)

        time.sleep(2.0)

# ============== ENTRYPOINT ==============
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSV → Telegram signal bot")
    parser.add_argument("--csv", default="trade_log.csv", help="Đường dẫn file CSV tín hiệu")
    parser.add_argument("--token", required=True, help="Telegram bot token")
    parser.add_argument("--chat", required=True, help="Telegram chat id")
    args = parser.parse_args()

    monitor_csv(args.csv, args.token, args.chat)
