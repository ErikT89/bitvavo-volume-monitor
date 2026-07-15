from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import websocket


BITVAVO_REST = "https://api.bitvavo.com/v2"
BITVAVO_WS = "wss://ws.bitvavo.com/v2"


@dataclass
class ConnectionStatus:
    connected: bool = False
    last_message_at: float | None = None
    last_candle_at: float | None = None
    candle_events_received: int = 0
    history_markets_loaded: int = 0
    history_markets_total: int = 0
    last_event_type: str | None = None
    error: str | None = None


class BitvavoCollector:
    """Collecteert openbare 1-minuutcandles en 24-uursgegevens van Bitvavo."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.started_at = time.time()

        self.markets: list[str] = []
        self.candles: dict[str, dict[int, float]] = defaultdict(dict)
        self.prices: dict[str, dict[int, float]] = defaultdict(dict)
        self.ticker24h: dict[str, dict[str, float]] = {}
        self.status = ConnectionStatus()

        self._load_markets()
        self._refresh_tickers()

        with self.lock:
            self.status.history_markets_total = len(self.markets)

        threading.Thread(target=self._seed_recent_history, daemon=True).start()
        threading.Thread(target=self._ticker_loop, daemon=True).start()
        threading.Thread(target=self._websocket_loop, daemon=True).start()

    def _load_markets(self) -> None:
        response = requests.get(f"{BITVAVO_REST}/markets", timeout=20)
        response.raise_for_status()
        data = response.json()

        markets = [
            item["market"]
            for item in data
            if item.get("quote") == "EUR"
            and item.get("status") == "trading"
        ]

        if not markets:
            raise RuntimeError("Geen actieve EUR-markten gevonden.")

        self.markets = sorted(markets)

    def _refresh_tickers(self) -> None:
        response = requests.get(f"{BITVAVO_REST}/ticker/24h", timeout=20)
        response.raise_for_status()
        data = response.json()

        allowed = set(self.markets)
        new_tickers: dict[str, dict[str, float]] = {}

        for item in data:
            market = item.get("market")
            if market not in allowed:
                continue

            try:
                open_price = float(item.get("open") or 0)
                last_price = float(item.get("last") or 0)
                volume_quote = float(item.get("volumeQuote") or 0)
            except (TypeError, ValueError):
                continue

            price_change = (
                ((last_price / open_price) - 1) * 100
                if open_price > 0 and last_price > 0
                else 0.0
            )

            new_tickers[market] = {
                "volume_24h_eur": volume_quote,
                "last_price": last_price,
                "price_change_24h_pct": price_change,
            }

        with self.lock:
            self.ticker24h = new_tickers

    def _fetch_market_history(self, market: str) -> tuple[str, list[list[Any]]]:
        response = requests.get(
            f"{BITVAVO_REST}/{market}/candles",
            params={"interval": "1m", "limit": 120},
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return market, data if isinstance(data, list) else []

    def _seed_recent_history(self) -> None:
        """Laadt recente candles zodat 1u-koers en volumes snel beschikbaar zijn."""
        try:
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = {
                    executor.submit(self._fetch_market_history, market): market
                    for market in self.markets
                }

                for future in as_completed(futures):
                    market = futures[future]

                    try:
                        _, candle_rows = future.result()

                        with self.lock:
                            for row in candle_rows:
                                try:
                                    timestamp_ms = int(row[0])
                                    close_price = float(row[4])
                                    base_volume = float(row[5])
                                except (IndexError, TypeError, ValueError):
                                    continue

                                self.candles[market][timestamp_ms] = (
                                    close_price * base_volume
                                )
                                self.prices[market][timestamp_ms] = close_price

                    except Exception:
                        # Eén probleemmarkt mag de rest van de monitor niet blokkeren.
                        pass
                    finally:
                        with self.lock:
                            self.status.history_markets_loaded += 1

        except Exception as exc:
            with self.lock:
                self.status.error = f"Historische candles: {exc}"

    def _ticker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._refresh_tickers()
            except Exception as exc:
                with self.lock:
                    self.status.error = f"24-uursdata: {exc}"
            self.stop_event.wait(60)

    def _websocket_loop(self) -> None:
        while not self.stop_event.is_set():
            ws = websocket.WebSocketApp(
                BITVAVO_WS,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
                on_close=self._on_close,
            )

            try:
                ws.run_forever(
                    ping_interval=20,
                    ping_timeout=10,
                    skip_utf8_validation=True,
                )
            except Exception as exc:
                with self.lock:
                    self.status.error = f"WebSocket: {exc}"
                    self.status.connected = False

            if not self.stop_event.is_set():
                time.sleep(5)

    def _on_open(self, ws: websocket.WebSocketApp) -> None:
        subscription = {
            "action": "subscribe",
            "channels": [
                {
                    "name": "candles",
                    "markets": self.markets,
                    "interval": ["1m"],
                }
            ],
        }
        ws.send(json.dumps(subscription))

        with self.lock:
            self.status.connected = True
            self.status.error = None

    def _on_message(self, _ws: websocket.WebSocketApp, raw_message: str) -> None:
        try:
            message: dict[str, Any] = json.loads(raw_message)
        except json.JSONDecodeError:
            return

        event_type = str(message.get("event") or "").strip().lower()

        with self.lock:
            self.status.last_message_at = time.time()
            self.status.last_event_type = event_type or "onbekend"

        # Bitvavo-documentatie en officiële SDK-voorbeelden gebruiken
        # niet overal dezelfde schrijfwijze. Accepteer daarom beide.
        if event_type not in {"candle", "candles"}:
            return

        market = message.get("market")
        candle_rows = message.get("candle") or []
        if not market or not candle_rows:
            return

        # Normale vorm: [[timestamp, open, high, low, close, volume]]
        # Accepteer ook een eventuele platte vorm.
        latest = candle_rows[-1]
        if latest and not isinstance(latest, (list, tuple)):
            latest = candle_rows

        try:
            timestamp_ms = int(latest[0])
            close_price = float(latest[4])
            base_volume = float(latest[5])
            quote_volume_eur = close_price * base_volume
        except (IndexError, TypeError, ValueError):
            return

        cutoff_ms = int((time.time() - 130 * 60) * 1000)

        with self.lock:
            self.candles[market][timestamp_ms] = quote_volume_eur
            self.prices[market][timestamp_ms] = close_price
            self.status.last_candle_at = time.time()
            self.status.candle_events_received += 1

            old_timestamps = [
                ts for ts in self.candles[market]
                if ts < cutoff_ms
            ]
            for ts in old_timestamps:
                del self.candles[market][ts]
                self.prices[market].pop(ts, None)

    def _on_error(self, _ws: websocket.WebSocketApp, error: Any) -> None:
        with self.lock:
            self.status.error = str(error)
            self.status.connected = False

    def _on_close(
        self,
        _ws: websocket.WebSocketApp,
        _status_code: int | None,
        _message: str | None,
    ) -> None:
        with self.lock:
            self.status.connected = False

    def snapshot(self) -> tuple[pd.DataFrame, ConnectionStatus]:
        now_ms = int(time.time() * 1000)
        cutoffs = {
            "volume_1m_eur": now_ms - 1 * 60 * 1000,
            "volume_5m_eur": now_ms - 5 * 60 * 1000,
            "volume_15m_eur": now_ms - 15 * 60 * 1000,
            "volume_60m_eur": now_ms - 60 * 60 * 1000,
        }

        rows: list[dict[str, float | str]] = []

        with self.lock:
            ticker_copy = dict(self.ticker24h)
            candles_copy = {
                market: dict(values)
                for market, values in self.candles.items()
            }
            prices_copy = {
                market: dict(values)
                for market, values in self.prices.items()
            }
            status_copy = ConnectionStatus(
                connected=self.status.connected,
                last_message_at=self.status.last_message_at,
                last_candle_at=self.status.last_candle_at,
                candle_events_received=self.status.candle_events_received,
                history_markets_loaded=self.status.history_markets_loaded,
                history_markets_total=self.status.history_markets_total,
                last_event_type=self.status.last_event_type,
                error=self.status.error,
            )

        for market in self.markets:
            ticker = ticker_copy.get(market, {})
            minute_values = candles_copy.get(market, {})
            price_values = prices_copy.get(market, {})

            calculated: dict[str, float] = {}
            for column, cutoff in cutoffs.items():
                calculated[column] = sum(
                    value
                    for timestamp, value in minute_values.items()
                    if timestamp >= cutoff
                )

            volume_24h = float(ticker.get("volume_24h_eur", 0.0))
            expected_1m = volume_24h / 1440 if volume_24h > 0 else 0.0
            expected_5m = volume_24h / 288 if volume_24h > 0 else 0.0
            expected_15m = volume_24h / 96 if volume_24h > 0 else 0.0

            ratio_1m = (
                calculated["volume_1m_eur"] / expected_1m
                if expected_1m > 0 else 0.0
            )
            ratio_5m = (
                calculated["volume_5m_eur"] / expected_5m
                if expected_5m > 0 else 0.0
            )
            ratio_15m = (
                calculated["volume_15m_eur"] / expected_15m
                if expected_15m > 0 else 0.0
            )

            explosion_score = max(
                ratio_1m,
                ratio_5m * 0.9,
                ratio_15m * 0.8,
            )

            current_price = float(ticker.get("last_price", 0.0))
            if current_price <= 0 and price_values:
                current_price = price_values[max(price_values)]

            one_hour_target_ms = now_ms - 60 * 60 * 1000
            baseline_candidates = [
                (timestamp, price)
                for timestamp, price in price_values.items()
                if timestamp <= one_hour_target_ms and price > 0
            ]

            if current_price > 0 and baseline_candidates:
                _, one_hour_price = max(
                    baseline_candidates,
                    key=lambda item: item[0],
                )
                price_change_1h = (
                    ((current_price / one_hour_price) - 1) * 100
                    if one_hour_price > 0
                    else float("nan")
                )
            else:
                price_change_1h = float("nan")

            rows.append(
                {
                    "market": market,
                    "coin": market.removesuffix("-EUR"),
                    **calculated,
                    "volume_24h_eur": volume_24h,
                    "ratio_1m": ratio_1m,
                    "ratio_5m": ratio_5m,
                    "ratio_15m": ratio_15m,
                    "explosion_score": explosion_score,
                    "price_change_1h_pct": price_change_1h,
                    "price_change_24h_pct": float(
                        ticker.get("price_change_24h_pct", 0.0)
                    ),
                    "last_price": current_price,
                }
            )

        return pd.DataFrame(rows), status_copy


@st.cache_resource
def get_collector() -> BitvavoCollector:
    return BitvavoCollector()


def euro(value: float) -> str:
    if value >= 1_000_000:
        return (
            f"€{value / 1_000_000:,.2f} mln"
            .replace(",", "X")
            .replace(".", ",")
            .replace("X", ".")
        )
    if value >= 1_000:
        return (
            f"€{value / 1_000:,.1f}k"
            .replace(",", "X")
            .replace(".", ",")
            .replace("X", ".")
        )
    return (
        f"€{value:,.0f}"
        .replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )


st.set_page_config(
    page_title="Bitvavo Volume Monitor",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Bitvavo Volume Monitor")
st.caption(
    "Live ranglijst van actieve EUR-markten op Bitvavo. "
    "De explosiescore vergelijkt recent volume met het gemiddelde 24-uursvolume."
)

collector = get_collector()

with st.sidebar:
    st.header("Instellingen")
    top_n = st.slider("Aantal munten in beeld", 10, 50, 20, 5)
    minimum_24h = st.number_input(
        "Minimaal 24-uursvolume (€)",
        min_value=0,
        value=25_000,
        step=25_000,
    )
    sort_option = st.selectbox(
        "Rangschikken op",
        [
            "Explosiescore",
            "Volume laatste minuut",
            "Volume laatste 5 minuten",
            "Volume laatste 15 minuten",
            "24-uursvolume",
            "Koersverandering 1 uur",
            "Koersverandering 24 uur",
        ],
    )
    st.info(
        "De 1-minuutmeter werkt vrijwel direct. "
        "De 5- en 15-minutenmeters bouwen vanaf het starten historie op."
    )

sort_columns = {
    "Explosiescore": "explosion_score",
    "Volume laatste minuut": "volume_1m_eur",
    "Volume laatste 5 minuten": "volume_5m_eur",
    "Volume laatste 15 minuten": "volume_15m_eur",
    "24-uursvolume": "volume_24h_eur",
    "Koersverandering 1 uur": "price_change_1h_pct",
    "Koersverandering 24 uur": "price_change_24h_pct",
}


@st.fragment(run_every="2s")
def live_dashboard() -> None:
    df, status = collector.snapshot()

    if df.empty:
        st.warning("Nog geen gegevens ontvangen.")
        return

    filtered = df[df["volume_24h_eur"] >= minimum_24h].copy()
    selected_column = sort_columns[sort_option]

    if selected_column == "price_change_1h_pct":
        ranked = filtered.assign(
            _sort_value=filtered[selected_column].fillna(float("-inf"))
        )
        top = (
            ranked.nlargest(top_n, "_sort_value")
            .drop(columns="_sort_value")
            .copy()
        )
    else:
        top = filtered.nlargest(top_n, selected_column).copy()

    cols = st.columns(6)

    cols[0].metric(
        "Verbinding",
        "Live" if status.connected else "Opnieuw verbinden…",
    )
    cols[1].metric("Actieve EUR-markten", len(df))

    if status.last_candle_at:
        candle_age = time.time() - status.last_candle_at
        candle_text = f"{candle_age:.1f} sec geleden"
    else:
        candle_text = "Nog niet ontvangen"

    cols[2].metric("Laatste candle", candle_text)
    cols[3].metric("Candlemetingen", f"{status.candle_events_received:,}".replace(",", "."))

    history_total = max(status.history_markets_total, 1)
    history_pct = (status.history_markets_loaded / history_total) * 100
    cols[4].metric(
        "Historie geladen",
        f"{status.history_markets_loaded}/{status.history_markets_total}",
        f"{history_pct:.0f}%",
    )

    uptime_minutes = (time.time() - collector.started_at) / 60
    cols[5].metric("Monitor actief", f"{uptime_minutes:.1f} min")

    if status.error:
        st.warning(f"Tijdelijke verbindingsmelding: {status.error}")

    if status.candle_events_received == 0 and uptime_minutes > 0.5:
        st.error(
            "Er komen nog geen herkenbare candlemetingen binnen. "
            f"Laatste type bericht: {status.last_event_type or 'onbekend'}."
        )

    if top.empty:
        st.info("Geen munten voldoen aan het ingestelde minimumvolume.")
        return

    plot_data = top.sort_values(selected_column, ascending=True).copy()

    if selected_column == "explosion_score":
        plot_data["label"] = plot_data["explosion_score"].map(
            lambda value: f"{value:.1f}× normaal"
        )
        x_title = "Volume ten opzichte van normaal"
    elif selected_column in {"price_change_1h_pct", "price_change_24h_pct"}:
        plot_data["label"] = plot_data[selected_column].map(
            lambda value: f"{value:+.2f}%" if pd.notna(value) else "—"
        )
        x_title = "Koersverandering in procenten"
    else:
        plot_data["label"] = plot_data[selected_column].map(euro)
        x_title = "Handelsvolume in euro"

    fig = px.bar(
        plot_data,
        x=selected_column,
        y="coin",
        orientation="h",
        text="label",
        hover_data={
            "market": True,
            "volume_1m_eur": ":,.0f",
            "volume_5m_eur": ":,.0f",
            "volume_15m_eur": ":,.0f",
            "volume_24h_eur": ":,.0f",
            "price_change_1h_pct": ":.2f",
            "price_change_24h_pct": ":.2f",
            "ratio_1m": ":.2f",
            "ratio_5m": ":.2f",
            "ratio_15m": ":.2f",
            selected_column: False,
        },
        height=max(520, len(plot_data) * 30),
    )

    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title=None,
        margin=dict(l=20, r=120, t=20, b=20),
        transition_duration=500,
    )

    st.plotly_chart(fig, use_container_width=True, key="live_volume_chart")

    table = top[
        [
            "coin",
            "explosion_score",
            "volume_1m_eur",
            "volume_5m_eur",
            "volume_15m_eur",
            "volume_24h_eur",
            "price_change_1h_pct",
            "price_change_24h_pct",
        ]
    ].copy()

    table.columns = [
        "Munt",
        "Explosiescore",
        "Volume 1m (€)",
        "Volume 5m (€)",
        "Volume 15m (€)",
        "Volume 24u (€)",
        "Koers 1u (%)",
        "Koers 24u (%)",
    ]

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Explosiescore": st.column_config.NumberColumn(format="%.2f×"),
            "Volume 1m (€)": st.column_config.NumberColumn(format="€ %.0f"),
            "Volume 5m (€)": st.column_config.NumberColumn(format="€ %.0f"),
            "Volume 15m (€)": st.column_config.NumberColumn(format="€ %.0f"),
            "Volume 24u (€)": st.column_config.NumberColumn(format="€ %.0f"),
            "Koers 1u (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Koers 24u (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    st.caption(
        "Dit dashboard is een technisch signaleringshulpmiddel en geen "
        "financieel advies. Een hoge score kan ook ontstaan door één grote "
        "transactie in een minder liquide munt."
    )


live_dashboard()
