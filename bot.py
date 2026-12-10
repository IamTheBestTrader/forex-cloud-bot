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
GRANULARITY = "M15"              # 15-minute candles, more opportunities

# Risk settings
RISK_PCT = 0.005                 # 0.5% risk per trade (smaller because more trades)
DAILY_STOP = 0.03                # pause new trades after 3% daily loss
MAX_DD = 0.10                    # halt bot after 10% drawdown from peak
MAX_UNITS = 10000                # hard safety cap per trade
MAX_TRADES_PER_DAY = 6           # safety cap

# Strategy settings
EMA_FAST = 20
EMA_SLOW = 50
RSI_PERIOD = 14
ATR_PERIOD = 14
RSI_LONG_MAX = 55                # buy when RSI below this
RSI_SHORT_MIN = 45               # sell when RSI above this
ATR_STOP = 1.5
ATR_TARGET = 2.0
MAX_HOURS_IN_TRADE = 24
MIN_ATR_PIPS = 2.0               # skip if market is too flat
COOLDOWN_MINUTES = 30            # wait after a trade closes

# Operating settings
CHECK_EVERY_MINUTES = 5          # check every 5 minutes
DAILY_REPORT_HOUR_IST = 22
MAX_SPREAD_PIPS = 2.5
ERROR_ALERT_AFTER = 12           # alert after ~1 hour of failures

DATA_DIR = os.getenv("DATA_DIR", "data")
os.makedirs(DATA_DIR, exist_ok=True)

STATE_FILE = os.path.join(DATA_DIR, "state.json")
TRADES_FILE = os.path.join(DATA_DIR, "trades.csv")
SIGNALS_FILE = os.path.join(DATA_DIR, "signals.csv")
STOP_FILE = os.path.join(DATA_DIR, "STOP")

OANDA_URL = "https://api-fxpractice.oanda.com/v3"
IST = ZoneInfo("Asia/Kolkata")


# =========================================================
# HELPERS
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
    """
    Retries GET requests only. Never retries POST (would risk double trades).
    """
    url = OANDA_URL + path
    last_error = "unknown"
    max_tries = 4 if method == "GET" else 1
    waits = [5, 15, 30]

    for attempt in range(max_tries):
        try:
            r = requests.request(
                method, url,
                headers=oanda_headers(),
                timeout=25,
                **kwargs
            )
        except requests.exceptions.RequestException as e:
            last_error = f"network: {str(e)[:150]}"
        else:
            if r.status_code < 400:
                if r.text.strip():
                    return r.json()
                return {}
            if r.status_code in (429, 500, 502, 503, 504):
                last_error = f"OANDA busy ({r.status_code})"
            else:
                raise RuntimeError(
                    f"OANDA API error {r.status_code}: {r.text[:300]}"
                )

        if attempt < max_tries - 1:
            time.sleep(waits[attempt])

    raise RuntimeError(last_error)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)

    return {
        "bot_started_at": now_utc().isoformat(),
        "peak_nav": None,
        "day": None,
        "day_start_nav": None,
        "trades_today": 0,
        "last_report_day": None,
        "last_signal_bar": None,
        "trade_id": None,
        "side": None,
        "entry": None,
        "stop": None,
        "target": None,
        "units": 0,
        "opened_at": None,
        "last_closed_at": None,
        "halted": False,
        "closed_trades_count": 0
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
    wd, hr = n.weekday(), n.hour
    if wd == 5:
        return True
    if wd == 6 and hr < 21:
        return True
    if wd == 4 and hr >= 21:
        return True
    return False


def get_account_summary():
    acc = api("GET", f"/accounts/{account_id()}/summary")["account"]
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
    p = data["prices"][0]
    bid = float(p["bids"][0]["price"])
    ask = float(p["asks"][0]["price"])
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

    df = pd.DataFrame(rows).set_index("time")
    close = df["close"]
    high = df["high"]
    low = df["low"]

    df["ema_fast"] = close.ewm(span=EMA_FAST).mean()
    df["ema_slow"] = close.ewm(span=EMA_SLOW).mean()

    # ATR
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()

    # RSI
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


def clear_trade_state(state):
    state["trade_id"] = None
    state["side"] = None
    state["entry"] = None
    state["stop"] = None
    state["target"] = None
    state["units"] = 0
    state["opened_at"] = None


def close_trade(state, reason):
    if not state.get("trade_id"):
        return
    try:
        api("PUT", f"/accounts/{account_id()}/trades/{state['trade_id']}/close")
        alert(f"Bot closing trade\nReason: {reason}")
    except Exception as e:
        alert(f"Could not close trade: {str(e)[:150]}")


def reconcile_trade(state):
    trade_id = state.get("trade_id")
    if not trade_id:
        return

    try:
        trade = get_trade_details(trade_id)
    except Exception:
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
        "side": state.get("side"),
        "units": state.get("units"),
        "entry": state.get("entry"),
        "exit": exit_price,
        "stop": state.get("stop"),
        "target": state.get("target"),
        "pnl": round(pnl, 2)
    })

    state["closed_trades_count"] += 1
    state["last_closed_at"] = now_utc().isoformat()

    mark = "WIN" if pnl > 0 else "LOSS"
    alert(
        f"TRADE CLOSED - {mark}\n"
        f"Side: {state.get('side')}\n"
        f"Entry: {state.get('entry')}\n"
        f"Exit: {exit_price}\n"
        f"P&L: {round(pnl, 2)} USD\n"
        f"Total closed: {state['closed_trades_count']}"
    )

    clear_trade_state(state)


def place_trade(state, side, units, stop, target, reason_text, rsi, atr, spread_pips):
    direction = 1 if side == "BUY" else -1
    units_signed = int(units * direction)

    order = {
        "order": {
            "type": "MARKET",
            "instrument": INSTRUMENT,
            "units": str(units_signed),
            "stopLossOnFill": {"price": f"{stop:.5f}"},
            "takeProfitOnFill": {"price": f"{target:.5f}"}
        }
    }

    try:
        result = api("POST", f"/accounts/{account_id()}/orders", json=order)
    except Exception as e:
        alert(f"Order failed: {str(e)[:200]}")
        return False

    fill = result.get("orderFillTransaction")
    if not fill or "tradeOpened" not in fill:
        alert(f"Order not filled: {str(result)[:300]}")
        return False

    trade_id = fill["tradeOpened"]["tradeID"]
    entry = float(fill["price"])

    state["trade_id"] = trade_id
    state["side"] = side
    state["entry"] = entry
    state["stop"] = stop
    state["target"] = target
    state["units"] = int(units)
    state["opened_at"] = now_utc().isoformat()
    state["trades_today"] = state.get("trades_today", 0) + 1

    approx_risk = abs(entry - stop) * units

    append_csv(SIGNALS_FILE, {
        "time_ist": now_ist().strftime("%Y-%m-%d %H:%M"),
        "action": f"TRADE_OPENED_{side}",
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
        f"Side: {side}\n"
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
# STRATEGY
# =========================================================

def find_signal(last):
    """
    Returns 'BUY', 'SELL' or None.
    BUY: fast EMA above slow EMA (uptrend), price pulled back near fast EMA, RSI not overbought.
    SELL: fast EMA below slow EMA (downtrend), price pulled up near fast EMA, RSI not oversold.
    """
    close = float(last["close"])
    ema_fast = float(last["ema_fast"])
    ema_slow = float(last["ema_slow"])
    rsi = float(last["rsi"])
    atr = float(last["atr"])

    if pd.isna(ema_fast) or pd.isna(ema_slow) or pd.isna(rsi) or pd.isna(atr):
        return None, "indicators not ready"

    uptrend = ema_fast > ema_slow
    downtrend = ema_fast < ema_slow

    # distance from fast EMA, in ATRs
    distance = abs(close - ema_fast) / atr if atr > 0 else 999

    if uptrend and close > ema_slow and distance < 0.8 and rsi < RSI_LONG_MAX:
        return "BUY", (
            f"Uptrend (EMA{EMA_FAST}>EMA{EMA_SLOW}), "
            f"price near fast EMA, RSI {round(rsi,1)}"
        )

    if downtrend and close < ema_slow and distance < 0.8 and rsi > RSI_SHORT_MIN:
        return "SELL", (
            f"Downtrend (EMA{EMA_FAST}<EMA{EMA_SLOW}), "
            f"price near fast EMA, RSI {round(rsi,1)}"
        )

    reason = "no signal"
    if not uptrend and not downtrend:
        reason = "no clear trend"
    elif uptrend and rsi >= RSI_LONG_MAX:
        reason = f"uptrend but RSI {round(rsi,1)} too high"
    elif downtrend and rsi <= RSI_SHORT_MIN:
        reason = f"downtrend but RSI {round(rsi,1)} too low"
    elif distance >= 0.8:
        reason = "price too far from fast EMA"
    return None, reason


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


def send_daily_report(state):
    ist = now_ist()
    today = ist.strftime("%Y-%m-%d")

    if ist.hour != DAILY_REPORT_HOUR_IST:
        return
    if state.get("last_report_day") == today:
        return

    try:
        acc = get_account_summary()
    except Exception:
        return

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
            lines.append(
                f"{i+1}. {row.get('side','?')} | {result} | "
                f"{round(pnl, 2)} USD"
            )
        trade_lines = "\n".join(lines)
        total_closed = len(trades_today)
        win_rate = f"{round((trades_today['pnl'] > 0).mean() * 100)}%"

    # market diagnostic
    try:
        df = get_candles()
        last = df.iloc[-1]
        side, reason = find_signal(last)
        market_text = (
            f"\nLatest market snapshot:\n"
            f"Price: {float(last['close']):.5f}\n"
            f"EMA{EMA_FAST}: {float(last['ema_fast']):.5f}\n"
            f"EMA{EMA_SLOW}: {float(last['ema_slow']):.5f}\n"
            f"RSI: {round(float(last['rsi']),1)}\n"
            f"Signal: {side if side else 'None'} ({reason})"
        )
    except Exception as e:
        market_text = f"\nMarket snapshot unavailable: {str(e)[:100]}"

    open_trade = "Yes" if state.get("trade_id") else "No"
    report = (
        f"DAILY REPORT - 10 PM IST\n\n"
        f"Mode: OANDA DEMO\n"
        f"Pair: {INSTRUMENT}\n"
        f"NAV: {round(nav, 2)} {acc['currency']}\n"
        f"Today P&L: {round(today_pnl, 2)} {acc['currency']}\n"
        f"Today P&L %: {round(today_pnl_pct, 2)}%\n"
        f"Open bot trade: {open_trade}\n"
        f"Bot halted: {'Yes' if state.get('halted') else 'No'}\n\n"
        f"Trades closed today: {total_closed}\n"
        f"Win rate today: {win_rate}\n\n"
        f"Trade list:\n"
        f"{trade_lines}\n"
        f"{market_text}"
    )

    alert(report)
    state["last_report_day"] = today
    save_state(state)


# =========================================================
# MAIN
# =========================================================

def reset_daily_tracker_if_needed(state, nav):
    today = now_ist().strftime("%Y-%m-%d")
    if state.get("day") != today:
        state["day"] = today
        state["day_start_nav"] = nav
        state["trades_today"] = 0


def drawdown_guard(state, nav):
    if state.get("peak_nav") is None:
        state["peak_nav"] = nav
    state["peak_nav"] = max(float(state["peak_nav"]), nav)

    if nav < float(state["peak_nav"]) * (1 - MAX_DD):
        close_trade(state, "10% drawdown halt")
        state["halted"] = True
        alert(
            f"DRAWDOWN LIMIT HIT\n"
            f"NAV: {round(nav, 2)}\n"
            f"Peak: {round(float(state['peak_nav']), 2)}\n"
            f"Bot halted. Reset needed."
        )
        return True
    return False


def daily_loss_guard(state, nav):
    ds = state.get("day_start_nav")
    if not ds:
        return False
    loss = (float(ds) - nav) / float(ds)
    return loss >= DAILY_STOP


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
        close_trade(state, f"time exit {MAX_HOURS_IN_TRADE}h")


def in_cooldown(state):
    last = state.get("last_closed_at")
    if not last:
        return False
    secs = (now_utc() - datetime.fromisoformat(last)).total_seconds()
    return secs < COOLDOWN_MINUTES * 60


def tick():
    state = load_state()

    try:
        send_daily_report(state)
    except Exception as e:
        print("Report error:", e, flush=True)

    if os.path.exists(STOP_FILE):
        print("PAUSED: STOP file exists in data folder.", flush=True)
        return

    if state.get("halted"):
        print("HALTED: bot is halted. Reset needed.", flush=True)
        return

    acc = get_account_summary()

    if acc["currency"] != "USD":
        print(f"STOPPED: account currency is {acc['currency']}, not USD.", flush=True)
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
        print("MARKET CLOSED: sleeping.", flush=True)
        save_state(state)
        return

    if acc["open_trade_count"] > 0 and not state.get("trade_id"):
        print(
            f"BLOCKED: OANDA has {acc['open_trade_count']} open trade(s) "
            f"not opened by this bot. Close them to allow bot trades.",
            flush=True
        )
        save_state(state)
        return

    if state.get("trade_id"):
        print(
            f"IN TRADE: {state.get('side')} {state.get('units')} units, "
            f"entry {state.get('entry')}. Watching it.",
            flush=True
        )
        save_state(state)
        return

    if daily_loss_guard(state, nav):
        print(f"DAILY LOSS LIMIT: no new trades today. NAV={round(nav, 2)}", flush=True)
        save_state(state)
        return

    if state.get("trades_today", 0) >= MAX_TRADES_PER_DAY:
        print(f"DAILY TRADE LIMIT: already made {MAX_TRADES_PER_DAY} trades today.", flush=True)
        save_state(state)
        return

    if in_cooldown(state):
        last_close = state.get("last_closed_at", "unknown")
        print(f"COOLDOWN: waiting {COOLDOWN_MINUTES} min after last close at {last_close}", flush=True)
        save_state(state)
        return

    df = get_candles()
    last = df.iloc[-1]
    bar_time = df.index[-1]

    if state.get("last_signal_bar") == bar_time:
        print("WAITING: same candle as last check. Next decision on the new 15-minute candle.", flush=True)
        save_state(state)
        return

    side, reason = find_signal(last)

    if side is None:
        state["last_signal_bar"] = bar_time
        close_val = float(last["close"])
        ema_f = float(last["ema_fast"])
        ema_s = float(last["ema_slow"])
        rsi_val = float(last["rsi"])
        atr_val = float(last["atr"])
        trend = "UP" if ema_f > ema_s else "DOWN" if ema_f < ema_s else "FLAT"
        dist = abs(close_val - ema_f) / atr_val if atr_val > 0 else 999
        print(
            f"NO SIGNAL | trend={trend} | "
            f"price={close_val:.5f} | "
            f"EMA20={ema_f:.5f} | "
            f"EMA50={ema_s:.5f} | "
            f"RSI={round(rsi_val, 1)} | "
            f"ATR={round(atr_val * 10000, 1)}pips | "
            f"dist={round(dist, 2)}ATR | "
            f"reason={reason}",
            flush=True
        )
        save_state(state)
        return

    state["last_signal_bar"] = bar_time

    atr = float(last["atr"])
    atr_pips = atr * 10000

    if atr_pips < MIN_ATR_PIPS:
        print(f"SIGNAL SKIPPED ({side}): market too flat, ATR only {round(atr_pips, 2)} pips.", flush=True)
        append_csv(SIGNALS_FILE, {
            "time_ist": now_ist().strftime("%Y-%m-%d %H:%M"),
            "action": f"SKIP_LOWVOL_{side}",
            "rsi": round(float(last["rsi"]), 2),
            "atr": round(atr, 6),
            "reason": f"ATR only {round(atr_pips, 2)} pips"
        })
        save_state(state)
        return

    bid, ask, spread_pips = get_pricing()

    if spread_pips > MAX_SPREAD_PIPS:
        print(f"SIGNAL SKIPPED ({side}): spread too high, {round(spread_pips, 2)} pips.", flush=True)
        append_csv(SIGNALS_FILE, {
            "time_ist": now_ist().strftime("%Y-%m-%d %H:%M"),
            "action": f"SKIP_SPREAD_{side}",
            "rsi": round(float(last["rsi"]), 2),
            "atr": round(atr, 6),
            "spread_pips": round(spread_pips, 2),
            "reason": "spread too high"
        })
        save_state(state)
        return

    if side == "BUY":
        entry_est = ask
        stop = round(entry_est - ATR_STOP * atr, 5)
        target = round(entry_est + ATR_TARGET * atr, 5)
    else:
        entry_est = bid
        stop = round(entry_est + ATR_STOP * atr, 5)
        target = round(entry_est - ATR_TARGET * atr, 5)

    risk_per_unit = abs(entry_est - stop)
    if risk_per_unit <= 0:
        print("SIGNAL SKIPPED: risk calculation was zero.", flush=True)
        save_state(state)
        return

    budget = nav * RISK_PCT
    units = min(int(budget / risk_per_unit), MAX_UNITS)

    if units < 1:
        print("SIGNAL SKIPPED: calculated trade size below 1 unit.", flush=True)
        save_state(state)
        return

    print(f"SIGNAL FOUND: {side}. Placing order now.", flush=True)

    place_trade(
        state, side, units, stop, target,
        reason, float(last["rsi"]), atr, spread_pips
    )
    save_state(state)



def startup_checks():
    needed = ["OANDA_TOKEN", "OANDA_ACCOUNT", "TG_TOKEN", "TG_CHAT"]
    missing = [x for x in needed if not os.getenv(x)]
    if missing:
        raise RuntimeError(f"Missing variables: {missing}")

    acc = get_account_summary()
    alert(
        f"BOT STARTED (v2)\n"
        f"Mode: OANDA DEMO\n"
        f"Pair: {INSTRUMENT}\n"
        f"Candles: {GRANULARITY}\n"
        f"Currency: {acc['currency']}\n"
        f"NAV: {round(acc['nav'], 2)}\n"
        f"Checks: every {CHECK_EVERY_MINUTES} min\n"
        f"Trades allowed per day: {MAX_TRADES_PER_DAY}\n"
        f"Risk per trade: {round(RISK_PCT*100,2)}%\n"
        f"Daily loss stop: {round(DAILY_STOP*100,1)}%\n"
        f"Drawdown halt: {round(MAX_DD*100,1)}%\n"
        f"Direction: Both BUY and SELL\n"
        f"Daily report: 10 PM IST\n"
        f"Status: Running"
    )
def apply_requested_reset():
    """
    Performs a one-time reset when Railway variable RESET_BOT=true.
    It refuses to reset if OANDA has any open trades.
    """
    if os.getenv("RESET_BOT", "").strip().lower() != "true":
        return

    acc = get_account_summary()

    if acc["open_trade_count"] > 0:
        alert(
            "RESET REFUSED\n"
            "OANDA still has one or more open trades.\n"
            "Close all trades, then redeploy."
        )
        return

    state = load_state()

    state["halted"] = False
    state["peak_nav"] = None
    state["day_start_nav"] = None
    state["day"] = None
    state["trades_today"] = 0

    state["trade_id"] = None
    state["side"] = None
    state["entry"] = None
    state["stop"] = None
    state["target"] = None
    state["units"] = 0
    state["opened_at"] = None

    save_state(state)

    alert(
        "BOT RESET COMPLETED\n"
        "Halted status removed.\n"
        "New drawdown tracking will start from the current NAV.\n"
        "Now remove RESET_BOT from Railway Variables."
    )
def place_test_trade():
    """One-time proof test. Set FORCE_TEST_TRADE=true in Railway.
    Opens a tiny 100-unit BUY so you can see the whole system work.
    This is NOT a strategy signal."""
    if os.getenv("FORCE_TEST_TRADE", "").strip().lower() != "true":
        return

    if market_closed():
        alert("TEST TRADE SKIPPED: forex market is closed right now.")
        return

    acc = get_account_summary()
    if acc["open_trade_count"] > 0:
        alert("TEST TRADE SKIPPED: account already has an open trade.")
        return

    state = load_state()
    if state.get("trade_id"):
        alert("TEST TRADE SKIPPED: bot is already tracking a trade.")
        return

    df = get_candles()
    last = df.iloc[-1]
    atr = float(last["atr"])
    bid, ask, spread_pips = get_pricing()

    stop = round(ask - ATR_STOP * atr, 5)
    target = round(ask + ATR_TARGET * atr, 5)

    alert("TEST TRADE: placing a small 100-unit BUY to prove the system works.")

    place_trade(
        state, "BUY", 100, stop, target,
        "MANUAL TEST TRADE (not a strategy signal)",
        float(last["rsi"]), atr, spread_pips
    )
    save_state(state)
def main():
    startup_checks()
    apply_requested_reset()
    place_test_trade()
    error_streak = 0

    while True:
        try:
            tick()
            if error_streak >= ERROR_ALERT_AFTER:
                alert("BOT RECOVERED. Connection back to normal.")
            error_streak = 0
        except Exception as e:
            traceback.print_exc()
            error_streak += 1
            print(f"Error streak {error_streak}: {e}", flush=True)
            if error_streak == ERROR_ALERT_AFTER:
                alert(
                    f"BOT ERROR (OANDA not responding for ~1 hour)\n"
                    f"Last error: {str(e)[:200]}\n"
                    f"Bot keeps retrying."
                )

        time.sleep(CHECK_EVERY_MINUTES * 60)


if __name__ == "__main__":
    main()
