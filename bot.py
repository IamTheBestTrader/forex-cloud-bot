import os
import json
import time
import traceback
import requests
import pandas as pd
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# =========================================================
# SETTINGS
# =========================================================

INSTRUMENT = "EUR_USD"
GRANULARITY = "H1"

RISK_PCT = 0.01          # 1% account risk per trade
DAILY_STOP = 0.03        # stop new trades after 3% daily loss
MAX_DD = 0.10            # halt bot after 10% drawdown from peak
MAX_UNITS = 10000        # hard safety cap for demo trade size

EMA_PERIOD = 100
RSI_PERIOD = 14
ATR_PERIOD = 14
RSI_BUY_LEVEL = 40
ATR_STOP = 1.5
ATR_TARGET = 2.5
MAX_HOURS_IN_TRADE = 48

CHECK_EVERY_MINUTES = 15
DAILY_REPORT_HOUR_IST = 22       # 10 PM IST
MAX_SPREAD_PIPS = 2.5
SEND_HEARTBEAT = False

DATA_DIR = os.getenv("DATA_DIR", "data")
os.makedirs(DATA_DIR, exist_ok=True)

STATE_FILE = os.path.join(DATA_DIR, "state.json")
TRADES_FILE = os.path.join(DATA_DIR, "trades.csv")
SIGNALS_FILE = os.path.join(DATA_DIR, "signals.csv")
STOP_FILE = os.path.join(DATA_DIR, "STOP")

OANDA_URL = "https://api-fxpractice.oanda.com/v3"

IST = ZoneInfo("Asia/Kolkata")


# =========================================================
# BASIC HELPERS
# =========================================================

def now_utc():
    return datetime.now(timezone.utc)


def now_ist():
    return datetime.now(IST)


def oanda_headers():
    return {
        "Authorization": f"Bearer {os.environ['OANDA_TOKEN']}",
        "Content-Type": "application/json"
    }


def account_id():
    return os.environ["OANDA_ACCOUNT"]


def alert(message, telegram=True):
    stamp = now_ist().strftime("%Y-%m-%d %H:%M IST")
    final = f"[{stamp}] {message}"
    print(final, flush=True)

    if not telegram:
        return

    token = os.getenv("TG_TOKEN")
    chat = os.getenv("TG_CHAT")

    if not token or not chat:
        print("Telegram token/chat missing", flush=True)
        return

    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat, "text": final},
            timeout=15
        )
    except Exception as e:
        print("Telegram error:", e, flush=True)


def api(method, path, **kwargs):
    url = OANDA_URL + path
    r = requests.request(method, url, headers=oanda_headers(), timeout=25, **kwargs)

    if r.status_code >= 400:
        raise RuntimeError(f"OANDA API error {r.status_code}: {r.text[:500]}")

    if r.text.strip():
        return r.json()
    return {}


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)

    return {
        "bot_started_at": now_utc().isoformat(),
        "peak_nav": None,
        "day": None,
        "day_start_nav": None,
        "last_report_day": None,
        "last_signal_bar": None,
        "trade_id": None,
        "entry": None,
        "stop": None,
        "target": None,
        "units": 0,
        "opened_at": None,
        "halted": False,
        "closed_trades_count": 0,
        "last_heartbeat": None
    }


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def append_csv(path, row):
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not os.path.exists(path),
        index=False
    )


# =========================================================
# MARKET + ACCOUNT
# =========================================================

def market_closed():
    n = now_utc()
    wd = n.weekday()
    hr = n.hour

    if wd == 5:
        return True
    if wd == 6 and hr < 21:
        return True
    if wd == 4 and hr >= 21:
        return True

    return False


def get_account_summary():
    data = api("GET", f"/accounts/{account_id()}/summary")
    acc = data["account"]

    return {
        "balance": float(acc["balance"]),
        "nav": float(acc["NAV"]),
        "currency": acc["currency"],
        "open_trade_count": int(acc["openTradeCount"])
    }


def get_pricing():
    data = api(
        "GET",
        f"/accounts/{account_id()}/pricing",
        params={"instruments": INSTRUMENT}
    )

    price = data["prices"][0]
    bid = float(price["bids"][0]["price"])
    ask = float(price["asks"][0]["price"])
    spread_pips = (ask - bid) * 10000

    return bid, ask, spread_pips


def get_candles(count=300):
    data = api(
        "GET",
        f"/instruments/{INSTRUMENT}/candles",
        params={
            "count": count,
            "granularity": GRANULARITY,
            "price": "M"
        }
    )

    rows = []

    for c in data["candles"]:
        if not c["complete"]:
            continue

        rows.append({
            "time": c["time"],
            "open": float(c["mid"]["o"]),
            "high": float(c["mid"]["h"]),
            "low": float(c["mid"]["l"]),
            "close": float(c["mid"]["c"])
        })

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError("No complete candles returned from OANDA")

    df = df.set_index("time")

    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema"] = close.ewm(span=EMA_PERIOD).mean()
    df["atr"] = (high - low).rolling(ATR_PERIOD).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(RSI_PERIOD).mean()
    loss = (-delta.clip(upper=0)).rolling(RSI_PERIOD).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, float("nan")))

    return df


# =========================================================
# TRADES
# =========================================================

def get_trade_details(trade_id):
    return api("GET", f"/accounts/{account_id()}/trades/{trade_id}")["trade"]


def close_trade(state, reason):
    if not state.get("trade_id"):
        return

    trade_id = state["trade_id"]

    try:
        api("PUT", f"/accounts/{account_id()}/trades/{trade_id}/close")
        alert(f"Closing trade from bot\nReason: {reason}\nTrade ID: {trade_id}")
    except Exception as e:
        alert(f"Could not close trade\nTrade ID: {trade_id}\nError: {e}")


def clear_trade_state(state):
    state["trade_id"] = None
    state["entry"] = None
    state["stop"] = None
    state["target"] = None
    state["units"] = 0
    state["opened_at"] = None


def reconcile_trade(state):
    trade_id = state.get("trade_id")

    if not trade_id:
        return

    try:
        trade = get_trade_details(trade_id)
    except Exception as e:
        alert(f"Could not check trade status\nTrade ID: {trade_id}\nError: {e}")
        return

    if trade.get("state") == "OPEN":
        return

    pnl = float(trade.get("realizedPL", 0))
    exit_price = trade.get("averageClosePrice", "")
    close_time = trade.get("closeTime", now_utc().isoformat())

    append_csv(TRADES_FILE, {
        "closed_ist": now_ist().strftime("%Y-%m-%d %H:%M"),
        "closed_utc": close_time,
        "trade_id": trade_id,
        "instrument": INSTRUMENT,
        "side": "BUY",
        "units": state.get("units"),
        "entry": state.get("entry"),
        "exit": exit_price,
        "stop": state.get("stop"),
        "target": state.get("target"),
        "pnl": round(pnl, 2)
    })

    state["closed_trades_count"] += 1

    mark = "WIN" if pnl > 0 else "LOSS"

    alert(
        f"TRADE CLOSED - {mark}\n"
        f"Pair: {INSTRUMENT}\n"
        f"Trade ID: {trade_id}\n"
        f"Entry: {state.get('entry')}\n"
        f"Exit: {exit_price}\n"
        f"P&L: {round(pnl, 2)} USD\n"
        f"Total closed trades: {state['closed_trades_count']}"
    )

    clear_trade_state(state)


def place_buy_trade(state, units, stop, target, reason_text, rsi, atr, spread_pips):
    order = {
        "order": {
            "type": "MARKET",
            "instrument": INSTRUMENT,
            "units": str(int(units)),
            "stopLossOnFill": {"price": f"{stop:.5f}"},
            "takeProfitOnFill": {"price": f"{target:.5f}"}
        }
    }

    result = api("POST", f"/accounts/{account_id()}/orders", json=order)
    fill = result.get("orderFillTransaction")

    if not fill or "tradeOpened" not in fill:
        alert(f"Order not filled\nResult: {str(result)[:500]}")
        return False

    trade_id = fill["tradeOpened"]["tradeID"]
    entry = float(fill["price"])

    state["trade_id"] = trade_id
    state["entry"] = entry
    state["stop"] = stop
    state["target"] = target
    state["units"] = int(units)
    state["opened_at"] = now_utc().isoformat()

    approx_risk = abs(entry - stop) * units

    append_csv(SIGNALS_FILE, {
        "time_ist": now_ist().strftime("%Y-%m-%d %H:%M"),
        "action": "TRADE_OPENED",
        "instrument": INSTRUMENT,
        "entry": entry,
        "stop": stop,
        "target": target,
        "units": units,
        "rsi": round(rsi, 2),
        "atr": round(atr, 6),
        "spread_pips": round(spread_pips, 2),
        "reason": reason_text
    })

    alert(
        f"DEMO TRADE OPENED\n"
        f"Pair: {INSTRUMENT}\n"
        f"Side: BUY\n"
        f"Units: {int(units)}\n"
        f"Entry: {entry:.5f}\n"
        f"Stop-loss: {stop:.5f}\n"
        f"Target: {target:.5f}\n"
        f"Approx max risk: {round(approx_risk, 2)} USD\n"
        f"RSI: {round(rsi, 1)}\n"
        f"Spread: {round(spread_pips, 2)} pips\n"
        f"Reason: {reason_text}"
    )

    return True


# =========================================================
# REPORTS
# =========================================================

def read_trades_today():
    if not os.path.exists(TRADES_FILE):
        return pd.DataFrame()

    df = pd.read_csv(TRADES_FILE)

    if df.empty or "closed_ist" not in df.columns:
        return pd.DataFrame()

    today = now_ist().strftime("%Y-%m-%d")
    return df[df["closed_ist"].astype(str).str.startswith(today)].copy()


def send_daily_report(state, force=False):
    ist_now = now_ist()
    today = ist_now.strftime("%Y-%m-%d")

    if not force:
        if ist_now.hour != DAILY_REPORT_HOUR_IST:
            return
        if state.get("last_report_day") == today:
            return

    acc = get_account_summary()
    nav = acc["nav"]
    day_start = state.get("day_start_nav") or nav
    today_pnl = nav - day_start
    today_pnl_pct = (today_pnl / day_start) * 100 if day_start else 0

    trades_today = read_trades_today()

    if trades_today.empty:
        trade_lines = "No closed trades today."
        win_rate = "N/A"
        total_closed = 0
    else:
        lines = []
        for i, row in trades_today.reset_index(drop=True).iterrows():
            pnl = float(row["pnl"])
            result = "WIN" if pnl > 0 else "LOSS"
            lines.append(f"{i+1}. {row['instrument']} BUY | {result} | {round(pnl, 2)} USD")
        trade_lines = "\n".join(lines)
        total_closed = len(trades_today)
        win_rate = f"{round((trades_today['pnl'] > 0).mean() * 100)}%"

    open_trade = "Yes" if state.get("trade_id") else "No"

    report = (
        f"DAILY REPORT - 10 PM IST\n\n"
        f"Mode: OANDA DEMO\n"
        f"Pair: {INSTRUMENT}\n"
        f"Balance/NAV: {round(nav, 2)} {acc['currency']}\n"
        f"Today P&L: {round(today_pnl, 2)} {acc['currency']}\n"
        f"Today P&L %: {round(today_pnl_pct, 2)}%\n"
        f"Open trade: {open_trade}\n"
        f"Bot halted: {'Yes' if state.get('halted') else 'No'}\n\n"
        f"Trades closed today: {total_closed}\n"
        f"Win rate today: {win_rate}\n\n"
        f"Trade list:\n"
        f"{trade_lines}"
    )

    alert(report)

    state["last_report_day"] = today
    save_state(state)


# =========================================================
# MAIN BOT LOGIC
# =========================================================

def reset_daily_tracker_if_needed(state, nav):
    today = now_ist().strftime("%Y-%m-%d")

    if state.get("day") != today:
        state["day"] = today
        state["day_start_nav"] = nav


def drawdown_guard(state, nav):
    if state.get("peak_nav") is None:
        state["peak_nav"] = nav

    state["peak_nav"] = max(float(state["peak_nav"]), nav)

    if nav < float(state["peak_nav"]) * (1 - MAX_DD):
        close_trade(state, "10% drawdown limit hit")
        state["halted"] = True
        alert(
            f"DRAWDOWN LIMIT HIT\n"
            f"Current NAV: {round(nav, 2)}\n"
            f"Peak NAV: {round(float(state['peak_nav']), 2)}\n"
            f"Bot is halted."
        )
        return True

    return False


def daily_loss_guard(state, nav):
    day_start = state.get("day_start_nav")

    if not day_start:
        return False

    loss_pct = (float(day_start) - nav) / float(day_start)

    if loss_pct >= DAILY_STOP:
        print(f"Daily loss limit hit: {round(loss_pct * 100, 2)}%", flush=True)
        return True

    return False


def weekend_close_guard(state):
    n = now_utc()

    if state.get("trade_id") and n.weekday() == 4 and n.hour >= 20:
        close_trade(state, "weekend approaching")


def time_exit_guard(state):
    if not state.get("trade_id") or not state.get("opened_at"):
        return

    opened = datetime.fromisoformat(state["opened_at"])
    hours = (now_utc() - opened).total_seconds() / 3600

    if hours >= MAX_HOURS_IN_TRADE:
        close_trade(state, f"time exit after {MAX_HOURS_IN_TRADE} hours")


def maybe_send_heartbeat(state, nav):
    if not SEND_HEARTBEAT:
        return

    current_hour = now_ist().strftime("%Y-%m-%d %H")

    if state.get("last_heartbeat") == current_hour:
        return

    alert(
        f"Bot running\n"
        f"NAV: {round(nav, 2)}\n"
        f"Open trade: {'Yes' if state.get('trade_id') else 'No'}"
    )

    state["last_heartbeat"] = current_hour


def tick():
    state = load_state()

    try:
        send_daily_report(state)
    except Exception as e:
        print("Daily report error:", e, flush=True)

    if os.path.exists(STOP_FILE):
        print("STOP file found. Bot paused.", flush=True)
        return

    if state.get("halted"):
        print("Bot halted. Not trading.", flush=True)
        return

    acc = get_account_summary()

    if acc["currency"] != "USD":
        alert(
            f"Account currency is {acc['currency']}, not USD.\n"
            f"Bot will not trade until code is adjusted."
        )
        return

    nav = acc["nav"]

    reset_daily_tracker_if_needed(state, nav)

    if drawdown_guard(state, nav):
        save_state(state)
        return

    reconcile_trade(state)
    weekend_close_guard(state)
    time_exit_guard(state)

    if market_closed():
        save_state(state)
        print("Market closed. Sleeping.", flush=True)
        return

    if daily_loss_guard(state, nav):
        save_state(state)
        return

    if state.get("trade_id"):
        maybe_send_heartbeat(state, nav)
        save_state(state)
        return

    df = get_candles()
    last = df.iloc[-1]
    bar_time = df.index[-1]

    if state.get("last_signal_bar") == bar_time:
        maybe_send_heartbeat(state, nav)
        save_state(state)
        return

    close = float(last["close"])
    ema = float(last["ema"])
    rsi = float(last["rsi"])
    atr = float(last["atr"])

    if pd.isna(rsi) or pd.isna(atr) or pd.isna(ema):
        save_state(state)
        return

    signal = close > ema and rsi < RSI_BUY_LEVEL

    if not signal:
        maybe_send_heartbeat(state, nav)
        save_state(state)
        return

    state["last_signal_bar"] = bar_time

    bid, ask, spread_pips = get_pricing()

    reason_text = f"Trend up: close above EMA{EMA_PERIOD}, RSI below {RSI_BUY_LEVEL}"

    if spread_pips > MAX_SPREAD_PIPS:
        append_csv(SIGNALS_FILE, {
            "time_ist": now_ist().strftime("%Y-%m-%d %H:%M"),
            "action": "SKIPPED_SPREAD",
            "instrument": INSTRUMENT,
            "entry": "",
            "stop": "",
            "target": "",
            "units": 0,
            "rsi": round(rsi, 2),
            "atr": round(atr, 6),
            "spread_pips": round(spread_pips, 2),
            "reason": "Spread too high"
        })

        alert(
            f"Signal skipped\n"
            f"Reason: spread too high\n"
            f"Spread: {round(spread_pips, 2)} pips"
        )

        save_state(state)
        return

    stop = round(ask - ATR_STOP * atr, 5)
    target = round(ask + ATR_TARGET * atr, 5)

    risk_per_unit = ask - stop

    if risk_per_unit <= 0:
        alert("Signal skipped: invalid risk calculation.")
        save_state(state)
        return

    risk_budget = nav * RISK_PCT
    units = min(int(risk_budget / risk_per_unit), MAX_UNITS)

    if units < 1:
        alert("Signal skipped: calculated units below 1.")
        save_state(state)
        return

    place_buy_trade(state, units, stop, target, reason_text, rsi, atr, spread_pips)

    save_state(state)


def startup_checks():
    needed = ["OANDA_TOKEN", "OANDA_ACCOUNT", "TG_TOKEN", "TG_CHAT"]
    missing = [x for x in needed if not os.getenv(x)]

    if missing:
        raise RuntimeError(f"Missing environment variables: {missing}")

    acc = get_account_summary()

    alert(
        f"BOT STARTED\n"
        f"Mode: OANDA DEMO\n"
        f"Pair: {INSTRUMENT}\n"
        f"Account currency: {acc['currency']}\n"
        f"NAV: {round(acc['nav'], 2)}\n"
        f"Checks: every {CHECK_EVERY_MINUTES} minutes\n"
        f"Daily report: 10 PM IST\n"
        f"Risk per trade: {round(RISK_PCT * 100, 2)}%\n"
        f"Max units: {MAX_UNITS}\n"
        f"Status: Running"
    )


def main():
    startup_checks()

    while True:
        try:
            tick()
        except Exception as e:
            traceback.print_exc()
            alert(f"BOT ERROR\nThe bot keeps running.\nError: {str(e)[:400]}")

        time.sleep(CHECK_EVERY_MINUTES * 60)


if __name__ == "__main__":
    main()
