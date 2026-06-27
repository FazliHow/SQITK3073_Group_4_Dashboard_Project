import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import requests
import re
import sqlite3
import plotly.graph_objects as go
import plotly.express as px
from scipy.optimize import minimize
import traceback
try:
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_AVAILABLE = True
except Exception:
    STATSMODELS_AVAILABLE = False

st.set_page_config(page_title="Portfolio Analyzer", layout="wide", initial_sidebar_state="expanded")

# Custom styling
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
    }
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 600;
    }
    [data-testid="stMetricLabel"] {
        font-size: 14px;
        color: #666;
    }
    h1 {
        color: #1f77b4;
        margin-bottom: 8px;
    }
    h2 {
        color: #333;
        margin-top: 24px;
        margin-bottom: 16px;
        font-weight: 600;
    }
    h3 {
        color: #555;
        margin-top: 16px;
        margin-bottom: 12px;
        font-weight: 500;
    }
    .block-container {
        padding-top: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 14px;
        padding: 12px 24px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Portfolio Analyzer")

@st.cache_data
def search_tickers(query):
    if not query:
        return []
    try:
        response = requests.get(
            "https://query2.finance.yahoo.com/v1/finance/search",
            params={"q": query, "quotesCount": 25, "newsCount": 0},
            timeout=10,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
                "Referer": "https://finance.yahoo.com"
            }
        )
        response.raise_for_status()
        data = response.json()
    except Exception:
        return []

    results = []
    for item in data.get("quotes", []):
        symbol = item.get("symbol")
        if not symbol:
            continue
        name = item.get("shortname") or item.get("longname") or item.get("exchange") or symbol
        results.append({"symbol": symbol, "name": name})
    return results

@st.cache_data(ttl=24*3600)
def get_ticker_name(ticker):
    try:
        info = yf.Ticker(ticker).info
        return info.get("shortName") or info.get("longName") or info.get("symbol") or ticker
    except Exception:
        return ticker

@st.cache_data(ttl=24*3600)
def get_ticker_info(ticker):
    try:
        info = yf.Ticker(ticker).info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def asset_cagr(prices: pd.Series):
    prices = prices.dropna().astype(float)
    if len(prices) < 2:
        return np.nan
    years = len(prices) / 252.0
    if years <= 0:
        return np.nan
    try:
        return (prices.iloc[-1] / prices.iloc[0]) ** (1.0 / years) - 1.0
    except Exception:
        return np.nan


def asset_ann_vol(prices: pd.Series):
    prices = prices.dropna().astype(float)
    if len(prices) < 2:
        return np.nan
    returns = prices.pct_change().dropna()
    if returns.empty:
        return np.nan
    return returns.std() * np.sqrt(252)


def asset_max_drawdown_from_prices(prices: pd.Series):
    prices = prices.dropna().astype(float)
    if len(prices) < 2:
        return np.nan
    cumulative = prices / prices.iloc[0]
    running_max = cumulative.cummax()
    drawdown = (running_max - cumulative) / running_max
    return drawdown.max()


def supports_fractional_shares(info):
    if not isinstance(info, dict):
        return False

    exchange = str(info.get("exchange", "")).upper()
    market = str(info.get("market", "")).lower()
    quote_type = str(info.get("quoteType", "")).lower()
    currency = str(info.get("currency", "")).upper()

    us_exchanges = {"NMS", "NYQ", "ASE", "PCX", "IEX", "BTS", "AMX", "NGM", "NCM", "ARC", "AQS", "PNK"}
    if exchange in us_exchanges or market in {"us_market", "us", "usa"}:
        return True

    if exchange in {"KLSM", "KLSE", "KUL", "BURSA MALAYSIA", "BMS"} or market in {"klsm", "malaysia", "myx"}:
        return False

    if quote_type in {"etf", "mutualfund", "fund"}:
        return False

    if currency in {"MYR", "SGD", "HKD", "EUR", "GBP", "JPY"}:
        return False

    return False


def classify_holding_period(ticker, info, cagr, ann_vol, max_dd):
    blob_fields = []
    for field in ["longName", "shortName", "category", "fundFamily", "quoteType", "description"]:
        try:
            value = info.get(field, "")
            if isinstance(value, str):
                blob_fields.append(value)
        except Exception:
            continue
    blob = " ".join(blob_fields).lower()
    leveraged_keywords = [
        "inverse", "ultrashort", "ultrapro short", "ultra pro short", "ultra pro", "ultra",
        "bear", "leveraged", "2x", "3x", "direxion daily", "proshares ultra", "short-term", "short term",
        "inverse etf", "bear fund", "leveraged etf"
    ]
    for keyword in leveraged_keywords:
        if keyword in blob:
            return (
                "Short-term (tactical; days–weeks)",
                "Appears to be leveraged/inverse or daily-reset exposure, which is generally not suitable for long-term holding due to volatility decay."
            )
    high_vol = False
    high_mdd = False
    try:
        high_vol = not np.isnan(ann_vol) and ann_vol > 0.60
    except Exception:
        high_vol = False
    try:
        high_mdd = not np.isnan(max_dd) and max_dd > 0.70
    except Exception:
        high_mdd = False
    if high_vol or high_mdd:
        rationale_parts = []
        if high_vol:
            rationale_parts.append(f"high realized annual volatility ({ann_vol:.2f})")
        if high_mdd:
            rationale_parts.append(f"significant drawdown ({max_dd:.2f})")
        rationale = " and ".join(rationale_parts) if rationale_parts else "high risk characteristics in the selected history."
        return (
            "Short–medium term (weeks–months)",
            f"Volatility/drawdown profile suggests a shorter tactical holding period ({rationale})."
        )
    return (
        "Long-term (core; 1y+)",
        "No strong leveraged/inverse indicators were detected and historical risk metrics are not extreme."
    )

# ==========================================
# USER INPUT
# ==========================================

st.sidebar.markdown("### Configuration")

CURRENCY_RATES = {
    "USD": 1.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "JPY": 156.0,
    "MYR": 4.40,
    "SGD": 1.35,
    "HKD": 7.80,
    "AUD": 1.50,
    "CAD": 1.36,
}
CURRENCY_SYMBOLS = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "MYR": "RM",
    "SGD": "S$",
    "HKD": "HK$",
    "AUD": "A$",
    "CAD": "C$",
}


def convert_to_display_currency(amount_usd, currency_code="USD"):
    rate = CURRENCY_RATES.get(currency_code, 1.0)
    return float(amount_usd) * rate


def format_currency(amount_usd, currency_code="USD"):
    if amount_usd is None or (isinstance(amount_usd, float) and np.isnan(amount_usd)):
        return ""
    value = convert_to_display_currency(float(amount_usd), currency_code)
    symbol = CURRENCY_SYMBOLS.get(currency_code, currency_code)
    if currency_code == "JPY":
        return f"{symbol}{value:,.0f}"
    return f"{symbol}{value:,.2f}"

if 'selected_tickers' not in st.session_state:
    st.session_state['selected_tickers'] = []
if 'search_results' not in st.session_state:
    st.session_state['search_results'] = []
if 'search_executed' not in st.session_state:
    st.session_state['search_executed'] = False


def perform_search():
    query = st.session_state.get('search_query', '').strip()
    if query:
        st.session_state['search_results'] = search_tickers(query)
        st.session_state['search_executed'] = True
    else:
        st.session_state['search_results'] = []
        st.session_state['search_executed'] = False

search_query = st.sidebar.text_input(
    "Find company or ticker",
    value="",
    help="Search by company name, ticker symbol, or keyword",
    key="search_query",
    on_change=perform_search
)

if st.sidebar.button("Refresh search", key="search_button") and search_query:
    st.session_state['search_results'] = search_tickers(search_query)
    st.session_state['search_executed'] = True

if st.session_state['search_results']:
    st.sidebar.markdown("**Search results**")
    search_display = [f"{item['symbol']} - {item['name']}" for item in st.session_state['search_results']]
    selected_search = st.sidebar.multiselect("Choose result(s) to add", search_display, key="search_select")
    if st.sidebar.button("Add selected tickers", key="add_selected_tickers"):
        existing = [ticker.strip().upper() for ticker in st.session_state.get("stock_tickers_input", "").split(",") if ticker.strip()]
        for entry in selected_search:
            selected_symbol = entry.split(" - ")[0]
            if selected_symbol and selected_symbol not in existing:
                existing.append(selected_symbol)
        st.session_state["stock_tickers_input"] = ", ".join(existing)

    if st.sidebar.button("Clear selected tickers", key="clear_selected_tickers"):
        st.session_state["stock_tickers_input"] = ""

    st.sidebar.markdown("Currently selected from search:")
    st.sidebar.write(st.session_state.get("stock_tickers_input", "") or "None")
elif st.session_state.get('search_executed', False):
    st.sidebar.info("No search results found. Try another name or ticker.")

st.sidebar.markdown("---")

tickers_input = st.sidebar.text_input(
    "Stock Tickers",
    value="",
    help="Enter comma-separated stock symbols",
    key="stock_tickers_input"
)

display_currency = st.sidebar.selectbox(
    "Display Currency",
    options=list(CURRENCY_RATES.keys()),
    index=0,
    key="display_currency"
)

capital_amount_input = st.sidebar.number_input(
    f"Capital Amount ({display_currency})",
    min_value=0.0,
    value=10000.0,
    step=100.0,
    format="%.2f",
    help=f"Total capital to allocate across the portfolio in {display_currency}"
)

capital_amount_usd = float(capital_amount_input) / CURRENCY_RATES.get(display_currency, 1.0)
capital_amount = capital_amount_usd

start_date = pd.to_datetime("2020-01-01")
end_date = pd.to_datetime("today")

manual_tickers = [ticker.strip().upper() for ticker in st.session_state.get("stock_tickers_input", "").split(",") if ticker.strip()]
tickers = list(dict.fromkeys(manual_tickers))

# ==========================================
# DATA RETRIEVAL
# ==========================================

@st.cache_data
def load_data(tickers, start_date, end_date):
    if not tickers:
        return pd.DataFrame()

    raw_data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    if raw_data.empty:
        return pd.DataFrame()

    if isinstance(raw_data.columns, pd.MultiIndex):
        level0 = raw_data.columns.get_level_values(0)
        level1 = raw_data.columns.get_level_values(1)

        if "Adj Close" in level0:
            data = raw_data.xs("Adj Close", axis=1, level=0)
        elif "Adj Close" in level1:
            data = raw_data.xs("Adj Close", axis=1, level=1)
        elif "Close" in level0:
            data = raw_data.xs("Close", axis=1, level=0)
        elif "Close" in level1:
            data = raw_data.xs("Close", axis=1, level=1)
        else:
            data = raw_data
    else:
        if "Adj Close" in raw_data.columns:
            data = raw_data["Adj Close"]
        elif "Close" in raw_data.columns:
            data = raw_data["Close"]
        else:
            data = raw_data

    if isinstance(data, pd.Series):
        data = data.to_frame(name=tickers[0] if tickers else data.name)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = ["_".join(map(str, col)).strip() for col in data.columns]

    if data.columns.duplicated().any():
        data = data.loc[:, ~data.columns.duplicated()]

    data = data.dropna(how="all")
    if data.empty:
        return pd.DataFrame()

    return data

data = load_data(tickers, start_date, end_date)

# Robust safety check
if data is None or len(data) == 0 or (hasattr(data, 'shape') and (data.shape[0] == 0 or data.shape[1] < 2)):
    st.warning("Please enter at least two valid stock tickers with available historical adjusted close data.")
    st.stop()

tickers = list(data.columns)
if len(tickers) < 2:
    st.warning("Please enter at least two valid stock tickers with available historical adjusted close data.")
    st.stop()

ticker_name_map = {ticker: get_ticker_name(ticker) for ticker in tickers}

ticker_info_map = {ticker: get_ticker_info(ticker) for ticker in tickers}

horizon_rows = []
for ticker in tickers:
    series = data[ticker].dropna()
    cagr = asset_cagr(series)
    ann_vol = asset_ann_vol(series)
    max_dd = asset_max_drawdown_from_prices(series)
    holding_period, rationale = classify_holding_period(ticker, ticker_info_map.get(ticker, {}), cagr, ann_vol, max_dd)
    horizon_rows.append({
        "Ticker": ticker,
        "Suggested Holding Period": holding_period,
        "Rationale": rationale
    })

horizon_df = pd.DataFrame(horizon_rows)

# ==========================================
# STORE DATA IN SQLITE (BONUS MARK)
# ==========================================

with sqlite3.connect("portfolio.db") as conn:
    data.to_sql("stock_prices", conn, if_exists="replace", index=True)

# ==========================================
# CALCULATIONS
# ==========================================

returns = data.pct_change().dropna()

if len(returns) == 0:
    st.error("Insufficient data for analysis. Please try different tickers or longer time periods.")
    st.stop()

mean_returns = returns.mean() * 252
cov_matrix = returns.cov() * 252
num_assets = len(tickers)

if num_assets < 2:
    st.error("At least 2 assets required. Please enter at least two valid stock tickers.")
    st.stop()


def portfolio_performance(weights):
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return portfolio_return, portfolio_volatility


def portfolio_max_drawdown(weights):
    port_returns = returns.dot(weights)
    cumulative = (1 + port_returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (running_max - cumulative) / running_max
    max_drawdown = drawdown.max()
    return max_drawdown


def romad(weights):
    p_return, _ = portfolio_performance(weights)
    max_dd = portfolio_max_drawdown(weights)
    if max_dd == 0 or np.isnan(max_dd):
        return -np.inf
    return p_return / max_dd


def negative_romad(weights):
    return -romad(weights)


def sharpe_ratio_zero_rfr(weights):
    p_return, p_volatility = portfolio_performance(weights)
    return p_return / p_volatility if p_volatility > 0 else 0.0


def minimize_volatility(weights):
    return portfolio_performance(weights)[1]


# ==========================================
# OPTIMIZATION
# ==========================================

try:
    if num_assets < 2:
        raise ValueError("At least 2 assets required for optimization.")
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0, 1) for asset in range(num_assets))
    
    if num_assets <= 0:
        raise ValueError("num_assets must be greater than 0")
    
    initial_weights = num_assets * [1. / num_assets]

    max_romad = minimize(
        negative_romad,
        initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )

    min_vol = minimize(
        minimize_volatility,
        initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )

    if not max_romad.success or not min_vol.success:
        st.error("Optimization failed. Please check your tickers and try again.")
        if not max_romad.success:
            st.write("Max RoMaD optimization message:", max_romad.message)
        if not min_vol.success:
            st.write("Min volatility optimization message:", min_vol.message)
        st.stop()

    optimal_weights = max_romad.x
    min_vol_weights = min_vol.x

    opt_return, opt_vol = portfolio_performance(optimal_weights)
    min_return, min_volatility = portfolio_performance(min_vol_weights)
    expected_return_amount = capital_amount * opt_return
    projected_portfolio_value = capital_amount * (1 + opt_return)
    
except (ZeroDivisionError, ValueError) as e:
    st.error(f"Optimization error: {str(e)}. Please ensure you have at least 2 valid stocks with sufficient data.")
    st.stop()

# ==========================================
# EFFICIENT FRONTIER
# ==========================================

# ==========================================
# MACHINE LEARNING PREDICTION (ENHANCED)
# ==========================================
def create_time_features(df, date_col='Date'):
    df['dayofweek'] = df[date_col].dt.dayofweek
    df['month'] = df[date_col].dt.month
    return df

def make_supervised(series, lags=(1,2,3,7,14), roll_windows=(7,14)):
    df = series.to_frame().copy()
    df = df.reset_index()
    df.rename(columns={df.columns[0]: 'Date', df.columns[1]: 'y'}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    for lag in lags:
        df[f'lag_{lag}'] = df['y'].shift(lag)
    for w in roll_windows:
        df[f'roll_{w}'] = df['y'].shift(1).rolling(window=w, min_periods=1).mean()
    df = create_time_features(df, 'Date')
    df = df.dropna().reset_index(drop=True)
    return df


def forecast_simple_drift(series, horizon):
    series = series.dropna()
    if len(series) < 2:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    slope = (series.iloc[-1] - series.iloc[0]) / max(len(series) - 1, 1)
    fitted = pd.Series(
        [series.iloc[0] + slope * i for i in range(len(series))],
        index=series.index
    )
    future_dates = [
        series.index.max() + pd.Timedelta(days=i)
        for i in range(1, horizon + 1)
    ]
    future = pd.Series(
        [series.iloc[-1] + slope * i for i in range(1, horizon + 1)],
        index=future_dates
    )
    return fitted, future


def forecast_moving_average(series, horizon, window=14):
    series = series.dropna()
    if len(series) < window + 2:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    window = min(max(window, 1), len(series) - 1)
    fitted = series.rolling(window=window, min_periods=1).mean()

    # Compute drift and volatility from recent returns
    returns = series.pct_change().dropna()
    lookback = min(window, len(returns))
    mu = returns.tail(lookback).mean()
    sigma = returns.tail(lookback).std()
    mu = 0.0 if np.isnan(mu) else mu
    sigma = 0.0 if np.isnan(sigma) else sigma

    # Anchor GBM to the last fitted MA value
    last_level = fitted.iloc[-1]
    start_date = series.index.max()

    future_dates = [
        start_date + pd.Timedelta(days=i)
        for i in range(1, horizon + 1)
    ]

    # Deterministic seed so chart does not flicker on rerender
    seed = int(start_date.strftime('%Y%m%d')) + window
    rng = np.random.default_rng(seed)

    dt = 1 / 252
    drift = mu - 0.5 * sigma ** 2

    # Correct GBM: pure N(0,1) shock scaled by sigma*sqrt(dt)
    # drift is a separate deterministic component — not inside the normal mean
    shocks = rng.normal(0, 1, size=horizon)
    log_returns = drift * dt + sigma * np.sqrt(dt) * shocks
    future_path = last_level * np.exp(np.cumsum(log_returns))

    future = pd.Series(future_path, index=future_dates)
    return fitted, future


def forecast_exponential_smoothing(series, horizon, alpha=0.2):
    series = series.dropna()
    if len(series) < 10:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    fitted = series.ewm(alpha=alpha, adjust=False).mean()

    # Use a 60-day lookback for broader volatility capture
    returns = series.pct_change().dropna()
    lookback = min(60, len(returns))
    mu = returns.tail(lookback).mean()
    sigma = returns.tail(lookback).std()
    mu = 0.0 if np.isnan(mu) else mu
    sigma = 0.0 if np.isnan(sigma) else sigma

    # Anchor GBM to the last EWM fitted value
    last_level = fitted.iloc[-1]
    start_date = series.index.max()

    future_dates = [
        start_date + pd.Timedelta(days=i)
        for i in range(1, horizon + 1)
    ]

    seed = int(start_date.strftime('%Y%m%d')) + int(alpha * 1000)
    rng = np.random.default_rng(seed)

    dt = 1 / 252
    drift = mu - 0.5 * sigma ** 2

    # Correct GBM: pure N(0,1) shock — drift applied separately
    shocks = rng.normal(0, 1, size=horizon)
    log_returns = drift * dt + sigma * np.sqrt(dt) * shocks
    future_path = last_level * np.exp(np.cumsum(log_returns))

    future = pd.Series(future_path, index=future_dates)
    return fitted, future


def forecast_arima(series, horizon, order=(2, 1, 2)):
    series = series.dropna()
    if not STATSMODELS_AVAILABLE or len(series) < 30:
        return None, None
    try:
        series = series.copy()
        series.index = pd.DatetimeIndex(series.index)

        model = ARIMA(series, order=order)
        fitted_model = model.fit()

        # Use the index statsmodels already attached — do not manually slice
        fitted = fitted_model.fittedvalues

        # Generate future dates on business-day frequency
        last_date = series.index[-1]
        future_dates = pd.date_range(
            start=last_date + pd.offsets.BDay(1),
            periods=horizon,
            freq="B"
        )

        # Step 1: ARIMA conditional mean path
        # ARIMA(2,1,2) stays curved for ~5-10 steps before flattening,
        # much better than (1,1,1) which goes flat after step 1
        arima_forecast = fitted_model.forecast(steps=horizon)
        arima_path = pd.Series(arima_forecast.values, index=future_dates)

        # Step 2: compute noise scale from two sources
        residuals = fitted_model.resid.dropna()
        sigma_resid = residuals.std()
        sigma_resid = 0.0 if np.isnan(sigma_resid) else sigma_resid

        returns = series.pct_change().dropna()
        lookback = min(60, len(returns))
        mu = returns.tail(lookback).mean()
        sigma_ret = returns.tail(lookback).std()
        mu = 0.0 if np.isnan(mu) else mu
        sigma_ret = 0.0 if np.isnan(sigma_ret) else sigma_ret

        last_price = float(series.iloc[-1])
        sigma_resid_pct = (sigma_resid / last_price) if last_price > 0 else sigma_ret
        sigma_pct = max(sigma_resid_pct, sigma_ret)

        # Step 3: GBM noise anchored to ARIMA drift
        seed = int(last_date.strftime('%Y%m%d')) + sum(order)
        rng = np.random.default_rng(seed)

        dt = 1 / 252
        drift = mu - 0.5 * sigma_pct ** 2

        gbm_path = np.empty(horizon)
        for i in range(horizon):
            arima_step = float(arima_path.iloc[i])
            shock = rng.normal(0, 1)
            noise = drift * dt + sigma_pct * np.sqrt(dt) * shock
            gbm_path[i] = arima_step * np.exp(noise)

        future = pd.Series(gbm_path, index=future_dates)
        return fitted, future

    except Exception as e:
        st.warning(
            f"ARIMA model failed: {e}. "
            f"Try a different ticker or more data."
        )
        return None, None


@st.cache_data
def generate_monte_carlo(mean_rets, cov_mat, _returns, num_assets_val):
    res = []
    for _ in range(5000):
        w = np.random.random(num_assets_val)
        w /= np.sum(w)
        p_ret = np.dot(w, mean_rets)
        p_vol = np.sqrt(np.dot(w.T, np.dot(cov_mat, w)))

        # Calculate max drawdown
        port_returns = _returns.dot(w)
        cumulative = (1 + port_returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (running_max - cumulative) / running_max
        max_dd = drawdown.max()

        romad_val = p_ret / max_dd if max_dd > 0 else np.nan
        res.append([p_ret, p_vol, romad_val])
    return pd.DataFrame(res, columns=["Return", "Volatility", "RoMaD"])

results = generate_monte_carlo(mean_returns, cov_matrix, returns, num_assets)

if results.empty:
    st.error("Failed to generate portfolio results. Please try again.")
    st.stop()

# ==========================================
# DASHBOARD LAYOUT
# ==========================================

tab_opt, tab_mkt, tab_fcst, tab_data = st.tabs([
    "📊 Optimal Portfolio",
    "📈 Market Overview",
    "🔮 Forecasting",
    "🗃️ Data Summary"
])

with tab_mkt:
    st.markdown("### Market Overview")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Cumulative Returns (Base $100)**")
        with st.popover("How to read this chart"):
            st.write("This shows how a starting value of $100 in each asset would grow over time. A steeper line means stronger growth, while flatter lines indicate weaker performance.")
        st.caption("Interpretation: this shows how each asset’s value would grow from $100 over time, making it easier to compare relative performance.")
        cumulative_returns = (1 + returns).cumprod() * 100
        if not cumulative_returns.empty:
            cumulative_returns.iloc[0] = 100
        fig_price = px.line(cumulative_returns, title=None, labels={"value": "Value ($)", "Date": "Date"})
        for trace in fig_price.data:
            trace.name = ticker_name_map.get(trace.name, trace.name)
        fig_price.update_layout(hovermode='x unified', height=400, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig_price, width='stretch')

    with col2:
        st.markdown("**Correlation Matrix**")
        with st.popover("How to read this chart"):
            st.write("This matrix shows how strongly asset returns move together. High positive values indicate similar movement, negative values indicate opposite movement, and values near zero suggest little relationship.")
        st.caption("Interpretation: values near +1 mean assets move together, near -1 mean they often move oppositely, and near 0 mean little relationship.")
        corr = returns.corr()
        if corr is None or corr.empty or corr.isna().all().all():
            st.warning("Unable to calculate correlation matrix. Data may be insufficient or constant.")
        else:
            corr_display = corr.copy()
            corr_display.index = [ticker_name_map.get(t, t) for t in corr.index]
            corr_display.columns = [ticker_name_map.get(t, t) for t in corr.columns]
            fig_corr = px.imshow(corr_display, text_auto=True, aspect="auto",
                                 color_continuous_scale='RdBu_r',
                                 title=None)
            fig_corr.update_layout(height=400, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig_corr, use_container_width=True)

with tab_opt:
    st.markdown("### Optimal Portfolio Analysis")
    col3, col4, col5 = st.columns(3)

    with col3:
        st.metric("📊 Annual Return", f"{opt_return:.2%}", help="This is the expected annualized return of the optimized portfolio.")
        st.metric("💰 Expected Return", format_currency(expected_return_amount, display_currency), help="This estimates the portfolio’s gain over the chosen capital amount.")
    with col4:
        st.metric("⚠️ Volatility", f"{opt_vol:.2%}", help="This is the portfolio’s annualized risk; higher values mean more price fluctuation.")
        st.metric("📈 Projected Value", format_currency(projected_portfolio_value, display_currency), help="This estimates the portfolio value after applying the expected return.")
    with col5:
        st.metric("⭐ RoMaD", f"{romad(optimal_weights):.2f}", help="RoMaD compares return to maximum drawdown; higher values indicate stronger return per downside risk.")
        st.metric("📐 Sharpe (0% RFR)", f"{sharpe_ratio_zero_rfr(optimal_weights):.2f}", help="This shows return per unit of volatility assuming a 0% risk-free rate.")

    col_alloc, col_ef = st.columns(2)

    with col_alloc:
        st.markdown("**Portfolio Weights**")
        st.caption("Interpretation: this shows the target weight of each stock in the optimized portfolio and the suggested dollar amount to allocate.")
        if len(tickers) == len(optimal_weights) and not np.isnan(optimal_weights).any():
            allocation = pd.DataFrame({
                "Ticker": tickers,
                "Stock": [ticker_name_map.get(t, t) for t in tickers],
                "Weight": np.array(optimal_weights, dtype=float)
            })
            allocation = allocation[allocation["Weight"] > 1e-8].copy()
            if allocation.empty:
                st.warning("Unable to display portfolio weights because all allocations are negligible.")
            else:
                allocation["Weight"] = allocation["Weight"] / allocation["Weight"].sum()
                allocation["Amount ($)"] = allocation["Weight"] * capital_amount
                allocation = allocation.sort_values("Weight", ascending=False)
                with st.popover("How to read this allocation"):
                    st.write("The pie chart shows the portfolio’s target weight per stock. The table below translates that weight into an estimated dollar amount and a buy plan using whole shares plus any fractional shares if your broker supports them.")
                fig_pie = px.pie(allocation, names="Stock", values="Weight", title=None)
                fig_pie.update_traces(textposition='inside', textinfo='percent+label', insidetextorientation='radial')
                fig_pie.update_layout(height=350, margin=dict(l=0, r=0, t=20, b=0))
                st.plotly_chart(fig_pie, use_container_width=True)
                st.markdown("**Investment allocation by amount**")
                allocation_display = allocation.copy()
                allocation_display = allocation_display.merge(horizon_df, on="Ticker", how="left")
                amount_display_col = f"Amount ({display_currency})"
                allocation_display["Allocation Ratio"] = allocation_display["Weight"]
                allocation_display["Weight"] = allocation_display["Weight"].map("{:.2%}".format)
                allocation_display[amount_display_col] = allocation_display["Amount ($)"].map(lambda v: format_currency(v, display_currency))

                latest_prices = data.iloc[-1]
                share_rows = []
                for _, row in allocation_display.iterrows():
                    ticker = row["Ticker"]
                    amount_dollars = row["Amount ($)"]
                    if isinstance(amount_dollars, str):
                        amount_dollars = float(amount_dollars.replace("$", "").replace(",", ""))
                    else:
                        amount_dollars = float(amount_dollars)
                    latest_price = float(latest_prices[ticker]) if ticker in latest_prices.index else np.nan
                    info = ticker_info_map.get(ticker, {})
                    fractional_allowed = supports_fractional_shares(info)
                    if pd.notna(latest_price) and latest_price > 0:
                        whole_shares = int(amount_dollars // latest_price)
                        fractional_amount = amount_dollars / latest_price - whole_shares
                        share_rows.append({
                            "Ticker": ticker,
                            "Stock": row["Stock"],
                            "Whole Shares": whole_shares,
                            "Fractional Shares": fractional_amount if fractional_allowed else 0.0,
                            "Fractional Allowed": fractional_allowed,
                            "Approx. Price": latest_price,
                        })

                share_df = pd.DataFrame(share_rows, columns=["Ticker", "Stock", "Whole Shares", "Fractional Shares", "Fractional Allowed", "Approx. Price"])
                if not share_df.empty:
                    share_df["Approx. Price"] = share_df["Approx. Price"].map(lambda x: f"${x:,.2f}" if pd.notna(x) else "")
                    share_df["Fractional Shares"] = share_df["Fractional Shares"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
                    share_df["Fractional Allowed"] = share_df["Fractional Allowed"].map(lambda x: "Yes" if x else "No")
                else:
                    share_df["Whole Shares"] = pd.Series([0] * len(allocation_display), dtype="Int64")
                    share_df["Fractional Shares"] = pd.Series(["0.0000"] * len(allocation_display), dtype=object)
                    share_df["Fractional Allowed"] = pd.Series(["No"] * len(allocation_display), dtype=object)
                    share_df["Approx. Price"] = pd.Series([""] * len(allocation_display), dtype=object)

                allocation_display = allocation_display.merge(share_df[["Ticker", "Whole Shares", "Fractional Shares", "Fractional Allowed", "Approx. Price"]], on="Ticker", how="left")
                st.dataframe(
                    allocation_display[[
                        "Ticker",
                        "Stock",
                        "Allocation Ratio",
                        amount_display_col,
                        "Whole Shares",
                        "Fractional Shares",
                        "Fractional Allowed",
                        "Approx. Price"
                    ]],
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("**Suggested Holding Period**")
                st.dataframe(
                    allocation_display[[
                        "Ticker",
                        "Stock",
                        "Suggested Holding Period",
                        "Rationale"
                    ]],
                    use_container_width=True,
                    hide_index=True
                )
        else:
            st.warning("Unable to display portfolio weights. Invalid data.")

    with col_ef:
        st.markdown("**Efficient Frontier**")
        with st.popover("How to read this chart"):
            st.write("Each dot represents a simulated portfolio. The frontier highlights the best return you can expect for each level of risk, and the highlighted point shows the optimized choice.")
        st.caption("Interpretation: each dot is a simulated portfolio; the frontier shows the trade-off between expected return and risk.")
        if results.empty or results['Volatility'].isna().all():
            st.warning("Unable to generate Efficient Frontier. Insufficient data.")
        else:
            fig_ef = go.Figure()

            fig_ef.add_trace(go.Scatter(
                x=results["Volatility"],
                y=results["Return"],
                mode='markers',
                marker=dict(
                    size=5,
                    color=results["RoMaD"],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="RoMaD")
                ),
                name="Portfolios"
            ))

            fig_ef.add_trace(go.Scatter(
                x=[opt_vol],
                y=[opt_return],
                mode='markers+text',
                marker=dict(color='red', size=12),
                text=["Optimal"],
                textposition="top center",
                name="Optimal"
            ))

            fig_ef.add_trace(go.Scatter(
                x=[min_volatility],
                y=[min_return],
                mode='markers+text',
                marker=dict(color='blue', size=12),
                text=["Min Vol"],
                textposition="top center",
                name="Min Vol"
            ))

            fig_ef.update_layout(
                xaxis_title="Risk (Volatility)",
                yaxis_title="Return",
                height=380,
                hovermode='closest',
                margin=dict(l=10, r=10, t=40, b=20),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    bgcolor="rgba(255,255,255,0.75)",
                    borderwidth=0
                ),
                xaxis=dict(title=dict(standoff=8)),
                yaxis=dict(title=dict(standoff=8))
            )
            st.plotly_chart(fig_ef, use_container_width=True)

with tab_fcst:
    try:
        st.markdown("### Forecasting")
        st.write("Choose forecasting methods for stock price projections.")
        with st.popover("How to read this chart"):
            st.write(
                "The candlestick chart shows real historical OHLC price data. "
                "Each forecast line starts from its earliest fitted value and extends "
                "through the full forecast horizon. You can toggle each model on/off "
                "in the legend."
            )
        st.caption(
            "Interpretation: candlesticks show real open/high/low/close prices. "
            "Forecast lines overlay the historical fit and project into the future."
        )

        forecast_horizon = st.number_input(
            "Forecast horizon (days)",
            min_value=7, max_value=365, value=30,
            key="forecast_horizon"
        )
        forecast_frequency = st.selectbox(
            "Candlestick frequency",
            ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"],
            index=0, key="forecast_frequency"
        )

        target_options = list(data.columns) + ["Overall (Normalized)"]
        target_stock = st.selectbox(
            "Target stock for forecast",
            target_options, index=0, key="target_stock"
        )

        freq_map = {
            "Daily":     "D",
            "Weekly":    "W",
            "Monthly":   "ME",
            "Quarterly": "QE",
            "Yearly":    "YE"
        }
        freq_code = freq_map[forecast_frequency]

        ohlc_df = None

        if target_stock == "Overall (Normalized)":
            # Compute per-ticker cumulative returns normalised to base 100
            # identical to how the Market Overview chart works
            per_ticker_cumret = (1 + returns).cumprod() * 100

            # Sum across all tickers to get a single combined portfolio index
            combined_series = per_ticker_cumret.sum(axis=1)
            series = combined_series.dropna()

            # Synthesise OHLC from the normalised index
            # Real OHLC cannot be downloaded because this is a constructed index
            if len(series) > 0:
                ohlc_df = pd.DataFrame({
                    "open":  series.shift(1).fillna(series.iloc[0]),
                    "high":  series,
                    "low":   series,
                    "close": series
                }, index=series.index).dropna()
            else:
                ohlc_df = None
        else:
            raw_ohlc = yf.download(
                target_stock,
                start=start_date, end=end_date,
                progress=False,
                auto_adjust=False
            )
            if not raw_ohlc.empty:
                if isinstance(raw_ohlc.columns, pd.MultiIndex):
                    raw_ohlc.columns = raw_ohlc.columns.droplevel(1)
                if {"Open", "High", "Low", "Close"}.issubset(raw_ohlc.columns):
                    ohlc_df = raw_ohlc[["Open", "High", "Low", "Close"]].copy()
                    ohlc_df.columns = ["open", "high", "low", "close"]
                    ohlc_df = ohlc_df.dropna()

            if ohlc_df is not None and not ohlc_df.empty:
                series = ohlc_df["close"].dropna()
            else:
                series = data[target_stock].dropna()

        if ohlc_df is None or ohlc_df.empty:
            st.info(
                "Real OHLC data unavailable — candlesticks synthesised from closing prices."
            )
            ohlc_df = pd.DataFrame({
                "open":  series.shift(1).fillna(series.iloc[0]),
                "high":  series,
                "low":   series,
                "close": series
            }, index=series.index).dropna()

        if len(series) < 10:
            st.info(
                "Not enough historical points for forecasting "
                "(need >= 10 observations)."
            )
        else:
            method_options = (
                ["Naive Drift", "Moving Average", "Exponential Smoothing"]
                + (["ARIMA"] if STATSMODELS_AVAILABLE else [])
            )
            active_methods = st.multiselect(
                "Active forecast models",
                options=method_options,
                default=["Naive Drift"],
                key="active_methods"
            )

            col_ma, col_ew = st.columns(2)
            with col_ma:
                ma_window = st.slider(
                    "Moving Average window",
                    min_value=3, max_value=60, value=14,
                    key="ma_window"
                )
            with col_ew:
                ewm_alpha = st.slider(
                    "EWM alpha",
                    min_value=0.01, max_value=0.50,
                    value=0.20, step=0.01,
                    key="ewm_alpha"
                )

            vol_mult = st.slider(
                "Randomness (vol multiplier)",
                min_value=0.0, max_value=10.0, value=1.0, step=0.1,
                key="vol_mult"
            )
            heavy_tails = st.checkbox(
                "Heavier tails (more realistic swings)",
                value=True,
                key="heavy_tails"
            )

            if forecast_frequency != "Daily":
                ohlc_plot = (
                    ohlc_df
                    .resample(freq_code)
                    .agg({
                        "open":  "first",
                        "high":  "max",
                        "low":   "min",
                        "close": "last"
                    })
                    .dropna()
                )
            else:
                ohlc_plot = ohlc_df.copy()

            sigma_series = ohlc_plot["close"].pct_change().dropna()
            vol_lookback = min(60, len(sigma_series))
            sigma = sigma_series.tail(vol_lookback).std() if len(sigma_series) > 1 else 0.0
            sigma = 0.0 if np.isnan(sigma) else sigma

            def add_brownian_variability(
                baseline_future: pd.Series,
                last_close: float,
                sigma: float,
                vol_mult: float = 1.0,
                seed: int | None = None,
                clip_z: float | None = 5.0,
                heavy_tails: bool = True,
                t_df: int = 5
            ) -> pd.Series:
                baseline_future = baseline_future.dropna().astype(float)
                if baseline_future.empty:
                    return baseline_future

                h = len(baseline_future)
                sigma_eff = float(sigma) * float(vol_mult)

                rng = np.random.default_rng(seed)

                if heavy_tails:
                    z = rng.standard_t(df=t_df, size=h) * np.sqrt((t_df - 2) / t_df)
                else:
                    z = rng.standard_normal(h)

                if clip_z is not None:
                    z = np.clip(z, -float(clip_z), float(clip_z))

                eps = np.zeros(h)
                for i in range(1, h):
                    eps[i] = eps[i - 1] + sigma_eff * z[i]

                base0 = float(baseline_future.iloc[0])
                rel = baseline_future.values / base0 if base0 != 0 else np.ones(h)

                noisy = last_close * rel * np.exp(eps)
                noisy[0] = last_close
                return pd.Series(noisy, index=baseline_future.index)

            model_results = {}

            for method in active_methods:
                if method == "Naive Drift":
                    f, fut = forecast_simple_drift(series, forecast_horizon)
                elif method == "Moving Average":
                    f, fut = forecast_moving_average(
                        series, forecast_horizon, window=ma_window
                    )
                elif method == "Exponential Smoothing":
                    f, fut = forecast_exponential_smoothing(
                        series, forecast_horizon, alpha=ewm_alpha
                    )
                elif method == "ARIMA":
                    f, fut = forecast_arima(series, forecast_horizon)
                    if fut is None:
                        continue
                else:
                    continue

                if fut is not None and not fut.empty:
                    model_results[method] = (f, fut)

            model_palette = {
                "Naive Drift":           "#f5a623",
                "Moving Average":        "#4a90d9",
                "Exponential Smoothing": "#e040fb",
                "ARIMA":                 "#00bcd4",
            }

            fig_forecast = go.Figure()

            fig_forecast.add_trace(go.Candlestick(
                x=ohlc_plot.index,
                open=ohlc_plot["open"],
                high=ohlc_plot["high"],
                low=ohlc_plot["low"],
                close=ohlc_plot["close"],
                name="Historical Price",
                increasing_line_color="#26a69a",
                decreasing_line_color="#ef5350",
                whiskerwidth=0.3,
            ))

            last_hist_date = ohlc_plot.index[-1]
            last_close = float(ohlc_plot["close"].iloc[-1])

            for method_index, (method, (fitted, future)) in enumerate(model_results.items()):
                colour = model_palette.get(method, "#ffffff")

                if fitted is not None and not fitted.empty:
                    if forecast_frequency != "Daily":
                        fitted_plot = fitted.resample(freq_code).mean().dropna()
                    else:
                        fitted_plot = fitted.dropna()
                    fitted_plot = fitted_plot[fitted_plot.index <= last_hist_date]

                    if not fitted_plot.empty:
                        fig_forecast.add_trace(go.Scatter(
                            x=fitted_plot.index,
                            y=fitted_plot.values,
                            mode="lines",
                            name=f"{method} (fitted)",
                            line=dict(color=colour, width=1.5, dash="dot"),
                            legendgroup=method,
                            showlegend=True,
                            opacity=0.75,
                        ))

                if forecast_frequency != "Daily":
                    future_plot = future.resample(freq_code).mean().dropna()
                else:
                    future_plot = future.dropna()

                if future_plot.empty:
                    continue

                if method == "Naive Drift":
                    noisy_future_plot = future_plot
                else:
                    noisy_future_plot = add_brownian_variability(
                        baseline_future=future_plot,
                        last_close=last_close,
                        sigma=sigma,
                        vol_mult=vol_mult,
                        seed=int(last_hist_date.strftime("%Y%m%d")) + (method_index + 1) * 37,
                        clip_z=5.0,
                        heavy_tails=heavy_tails,
                        t_df=5
                    )

                future_plot = noisy_future_plot

                fig_forecast.add_trace(go.Scatter(
                    x=[last_hist_date, future_plot.index[0]],
                    y=[last_close, future_plot.iloc[0]],
                    mode="lines",
                    line=dict(color=colour, width=2),
                    legendgroup=method,
                    showlegend=False,
                    hoverinfo="skip",
                ))

                fig_forecast.add_trace(go.Scatter(
                    x=future_plot.index,
                    y=future_plot.values,
                    mode="lines",
                    name=f"{method} (forecast)",
                    line=dict(color=colour, width=2.5),
                    legendgroup=method,
                    showlegend=True,
                ))

            fig_forecast.add_vline(
                x=last_hist_date,
                line_width=1.5,
                line_dash="dash",
                line_color="rgba(255,255,255,0.4)",
                annotation_text="Forecast start",
                annotation_position="top right",
                annotation_font_color="rgba(255,255,255,0.7)",
            )

            fig_forecast.update_layout(
                title=dict(
                    text=(
                        f"{target_stock} — {forecast_frequency} Candlesticks "
                        f"+ Forecast ({forecast_horizon}d horizon)"
                    ),
                    font=dict(size=15),
                    x=0.05,
                    y=0.995,
                ),
                xaxis_title="Date",
                yaxis_title=(
                    "Index Value (Σ Base 100)"
                    if target_stock == "Overall (Normalized)"
                    else "Price ($)"
                ),
                hovermode="x unified",
                height=560,
                margin=dict(l=10, r=10, t=90, b=20),
                xaxis_rangeslider_visible=False,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.12,
                    xanchor="left",
                    x=0,
                    font=dict(size=11),
                    bgcolor="rgba(255,255,255,0.75)",
                    borderwidth=0,
                ),
                xaxis=dict(title=dict(standoff=8)),
                yaxis=dict(title=dict(standoff=8)),
            )

            st.plotly_chart(fig_forecast, use_container_width=True)

            if model_results:
                st.markdown("**Projected values at end of horizon**")
                proj_rows = []
                for method, (_, future) in model_results.items():
                    proj_rows.append({
                        "Model":                method,
                        "Forecast End Date":    future.index[-1].date(),
                        f"Projected Price ({display_currency})":  format_currency(future.iloc[-1], display_currency),
                        "Change vs Last Close": (
                            f"{(future.iloc[-1] / last_close - 1):.2%}"
                        ),
                    })
                st.dataframe(
                    pd.DataFrame(proj_rows),
                    use_container_width=True,
                    hide_index=True
                )

    except Exception:
        st.error("An error occurred in the forecasting section.")
        st.exception(traceback.format_exc())

with tab_data:
    st.markdown("### Data Summary & Asset Statistics")

    summary_rows = []
    for ticker_sym in tickers:
        series = data[ticker_sym].dropna()
        summary_rows.append({
            "Ticker": ticker_sym,
            "Name": ticker_name_map.get(ticker_sym, ticker_sym),
            "Latest Price": series.iloc[-1] if not series.empty else np.nan,
            "CAGR": asset_cagr(series),
            "Ann. Volatility": asset_ann_vol(series),
            "Max Drawdown": asset_max_drawdown_from_prices(series)
        })

    summary_df = pd.DataFrame(summary_rows)
    display_summary = summary_df.copy()
    display_summary["Latest Price"] = display_summary["Latest Price"].map(lambda x: format_currency(x, display_currency) if pd.notna(x) else "")
    display_summary["CAGR"] = display_summary["CAGR"].map("{:.2%}".format)
    display_summary["Ann. Volatility"] = display_summary["Ann. Volatility"].map("{:.2%}".format)
    display_summary["Max Drawdown"] = display_summary["Max Drawdown"].map("{:.2%}".format)

    st.markdown("**Asset Performance Metrics (Historical)**")
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

    col_raw, col_dl = st.columns([3, 1])
    with col_raw:
        with st.expander("View Recent Raw Price Data", expanded=False):
            st.dataframe(data.tail(15).sort_index(ascending=False), use_container_width=True)

    with col_dl:
        csv = data.to_csv().encode('utf-8')
        st.download_button(
            label="📥 Download Historical Data (CSV)",
            data=csv,
            file_name='portfolio_historical_prices.csv',
            mime='text/csv',
        )

st.markdown("Portfolio analysis completed.")