"""Shared, source-dated weather; no network I/O on dialogue or camera reads."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import aiohttp

from . import persistence

log = logging.getLogger(__name__)
LOCAL_TZ = timezone(timedelta(hours=8))
WMO = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Freezing fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    56: "Freezing drizzle",
    57: "Heavy freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Rain showers",
    81: "Rain showers",
    82: "Heavy rain showers",
    85: "Snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    97: "Heavy thunderstorm",
    99: "Thunderstorm with heavy hail",
}


class WeatherUnavailable(RuntimeError):
    pass


def category(description: str) -> str:
    text = description.lower()
    if any(word in text for word in ("thunder", "hail")):
        return "stormy"
    if any(word in text for word in ("snow", "sleet", "ice pellet", "blizzard")):
        return "snowy"
    if any(word in text for word in ("rain", "drizzle")):
        return "rainy"
    if any(word in text for word in ("haze", "smok", "dust", "sand")):
        return "hazy"
    if any(word in text for word in ("fog", "mist")):
        return "foggy"
    if any(word in text for word in ("cloud", "overcast")):
        return "cloudy"
    if any(word in text for word in ("clear", "sunny")):
        return "sunny"
    raise ValueError(f"Unrecognized provider weather description: {description!r}")


def stamp(value: str) -> float:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (dt if dt.tzinfo else dt.replace(tzinfo=LOCAL_TZ)).timestamp()


def _daylight(day: dict, at: float) -> bool:
    return stamp(day["sunrise"]) <= at < stamp(day["sunset"])


def parse_open_meteo(data: dict, fetched: float) -> dict:
    daily = data["daily"]
    days = [
        {
            "date": date,
            "sunrise": daily["sunrise"][i],
            "sunset": daily["sunset"][i],
            "condition": WMO[int(daily["weather_code"][i])],
            "rain_probability": daily["precipitation_probability_max"][i],
        }
        for i, date in enumerate(daily["time"])
    ]
    current = data["current"]
    condition = WMO[int(current["weather_code"])]
    hourly = data["hourly"]
    forecasts = []
    for i, date in enumerate(hourly["time"]):
        description = WMO[int(hourly["weather_code"][i])]
        at = stamp(date)
        day = next(item for item in days if item["date"] == date[:10])
        forecasts.append(
            {
                "valid_at": at,
                "condition": description,
                "category": category(description),
                "temperature_c": float(hourly["temperature_2m"][i]),
                "cloud_cover_pct": float(hourly["cloud_cover"][i]),
                "precipitation_mm": float(hourly["precipitation"][i]),
                "rain_probability": hourly["precipitation_probability"][i],
                "is_day": _daylight(day, at),
            }
        )
    return {
        "source": "Open-Meteo",
        "kind": "model_current",
        "fetched_at": fetched,
        "current": {
            "valid_at": stamp(current["time"]),
            "condition": condition,
            "category": category(condition),
            "temperature_c": float(current["temperature_2m"]),
            "feels_like_c": float(current["apparent_temperature"]),
            "cloud_cover_pct": float(current["cloud_cover"]),
            "precipitation_mm": float(current["precipitation"]),
            "wind_kmh": float(current["wind_speed_10m"]),
            "is_day": bool(current["is_day"]),
        },
        "days": days,
        "hourly": forecasts,
    }


def parse_wttr(data: dict, fetched: float) -> dict:
    current = data["current_condition"][0]
    description = current["weatherDesc"][0]["value"]
    if current.get("localObsDateTime"):
        value = current["localObsDateTime"]
        try:
            observed = stamp(value)
        except ValueError:
            observed = (
                datetime.strptime(value, "%Y-%m-%d %I:%M %p")
                .replace(tzinfo=LOCAL_TZ)
                .timestamp()
            )
    else:
        clock = datetime.strptime(current["observation_time"], "%I:%M %p").time()
        utc = datetime.fromtimestamp(fetched, UTC)
        candidates = [
            datetime.combine((utc + timedelta(days=d)).date(), clock, UTC).timestamp()
            for d in (-1, 0, 1)
        ]
        observed = min(candidates, key=lambda at: abs(at - fetched))
    days = []
    for item in data["weather"]:
        astronomy = item["astronomy"][0]

        def local_sun(field):
            clock = datetime.strptime(astronomy[field], "%I:%M %p").time()
            return datetime.combine(
                datetime.fromisoformat(item["date"]).date(), clock, LOCAL_TZ
            ).isoformat()

        afternoon = [
            h for h in item["hourly"] if h.get("time") in ("1200", "1500", "1800")
        ]
        days.append(
            {
                "date": item["date"],
                "sunrise": local_sun("sunrise"),
                "sunset": local_sun("sunset"),
                "condition": afternoon[len(afternoon) // 2]["weatherDesc"][0]["value"],
                "rain_probability": max(int(h["chanceofrain"]) for h in afternoon),
            }
        )
    day = next(
        item
        for item in days
        if item["date"] == datetime.fromtimestamp(observed, LOCAL_TZ).date().isoformat()
    )
    return {
        "source": "wttr.in",
        "kind": "observation",
        "fetched_at": fetched,
        "current": {
            "valid_at": observed,
            "condition": description,
            "category": category(description),
            "temperature_c": float(current["temp_C"]),
            "feels_like_c": float(current["FeelsLikeC"]),
            "cloud_cover_pct": float(current["cloudcover"]),
            "precipitation_mm": float(current["precipMM"]),
            "wind_kmh": float(current["windspeedKmph"]),
            "is_day": _daylight(day, observed),
        },
        "days": days,
        "hourly": [],
    }


class WeatherService:
    def __init__(self, config=None, *, cache_path: Path | None = None):
        cfg = config or {}
        # Unconfigured when the location is empty, or latitude/longitude are
        # both 0 (the template defaults). A single 0 coordinate can still be
        # legitimate (equator / prime meridian); only the pair means unset.
        # Code defaults never fall back to any real place: unconfigured
        # simply means unconfigured, never a silent query for somewhere else.
        self.location = str(cfg.get("weather_location", "") or "").strip()
        try:
            self.latitude = float(cfg.get("weather_latitude", 0.0) or 0.0)
            self.longitude = float(cfg.get("weather_longitude", 0.0) or 0.0)
        except (TypeError, ValueError):
            self.latitude = 0.0
            self.longitude = 0.0
        self.configured = bool(self.location) and not (
            self.latitude == 0.0 and self.longitude == 0.0
        )
        if self.configured and not (
            -90 <= self.latitude <= 90 and -180 <= self.longitude <= 180
        ):
            log.warning(
                "[LifeWeather] Weather coordinates outside valid range (%s, %s); "
                "weather disabled until configured",
                self.latitude,
                self.longitude,
            )
            self.configured = False
        self.proxy = str(cfg.get("weather_proxy", "") or "").strip()
        self.cache_path = cache_path or persistence.DATA_DIR / "weather_cache.json"
        self.records = {}
        self.errors = {}
        self.next_refresh = 0.0
        self.task = None
        self._lock = asyncio.Lock()
        if not self.configured:
            log.info("[LifeWeather] Weather not configured; weather features disabled")
        elif self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if cached.get("location_key") == self.location_key:
                    records = cached["records"]
                    if not isinstance(records, dict):
                        raise ValueError("Invalid weather cache records")
                    for record in records.values():
                        float(record["current"]["valid_at"])
                        float(record["fetched_at"])
                        category(record["current"]["condition"])
                        if not isinstance(record["days"], list):
                            raise ValueError("Invalid weather cache forecast")
                    self.records = records
            except (OSError, ValueError, KeyError, TypeError):
                log.exception(
                    "[LifeWeather] Weather cache cannot be read: %s", self.cache_path
                )

    @property
    def location_key(self):
        return [self.location, self.latitude, self.longitude]

    def _requests(self):
        return {
            "wttr.in": (
                f"https://wttr.in/{self.latitude},{self.longitude}",
                {"format": "j1", "lang": "zh"},
                parse_wttr,
            ),
            "Open-Meteo": (
                "https://api.open-meteo.com/v1/forecast",
                {
                    "latitude": self.latitude,
                    "longitude": self.longitude,
                    "timezone": "Asia/Shanghai",
                    "forecast_days": 3,
                    "current": "temperature_2m,apparent_temperature,is_day,precipitation,weather_code,cloud_cover,wind_speed_10m",
                    "hourly": "temperature_2m,weather_code,cloud_cover,precipitation,precipitation_probability",
                    "daily": "weather_code,precipitation_probability_max,sunrise,sunset",
                },
                parse_open_meteo,
            ),
        }

    async def _fetch(self, source, request):
        url, params, parser = request
        failures = []
        routes = [None] + ([self.proxy] if self.proxy else [])
        for proxy in routes:
            try:
                async with aiohttp.ClientSession(trust_env=False) as session:
                    async with session.get(
                        url,
                        params=params,
                        proxy=proxy,
                        timeout=aiohttp.ClientTimeout(total=8),
                    ) as response:
                        response.raise_for_status()
                        data = await response.json(content_type=None)
                record = parser(data, time.time())
                age = time.time() - record["current"]["valid_at"]
                if not -600 <= age <= 5400:
                    raise ValueError(f"Provider current data age invalid: {age:.0f}s")
                record["transport"] = "proxy" if proxy else "direct"
                return record
            except (
                aiohttp.ClientError,
                TimeoutError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                failures.append(
                    f"{'proxy' if proxy else 'direct'}:{type(exc).__name__}:{exc}"
                )
        raise WeatherUnavailable(f"{source}: {'; '.join(failures)}")

    async def refresh(self):
        if not self.configured:
            raise WeatherUnavailable(
                "Weather not configured: set weather_location and "
                "weather_latitude/weather_longitude"
            )
        async with self._lock:
            results = await asyncio.gather(
                *(
                    self._fetch(source, request)
                    for source, request in self._requests().items()
                ),
                return_exceptions=True,
            )
            self.errors = {}
            successes = 0
            for source, result in zip(self._requests(), results):
                if isinstance(result, BaseException):
                    self.errors[source] = str(result)
                    log.warning(
                        "[LifeWeather] Source failed, independent source/cache retained: %s",
                        result,
                    )
                else:
                    self.records[source] = result
                    successes += 1
            self.next_refresh = time.time() + (1200 if successes == 2 else 180)
            if successes and not persistence.save_json(
                self.cache_path,
                {
                    "version": 1,
                    "location_key": self.location_key,
                    "records": self.records,
                },
            ):
                raise OSError(f"Cannot persist weather cache: {self.cache_path}")
            snapshot = self.snapshot()
            if snapshot is None:
                raise WeatherUnavailable(
                    f"All weather sources unavailable: {self.errors}"
                )
            log.info(
                "[LifeWeather] location=%s source=%s condition=%s temperature=%s quality=%s",
                self.location,
                snapshot["source"],
                snapshot["condition"],
                snapshot["temperature_c"],
                snapshot["quality"],
            )
            return snapshot

    def kick(self):
        if not self.configured:
            return
        if time.time() < self.next_refresh or (self.task and not self.task.done()):
            return
        self.task = asyncio.create_task(self.refresh())
        self.task.add_done_callback(self._finished)

    def _finished(self, task):
        if task.cancelled():
            return
        if exc := task.exception():
            self.next_refresh = time.time() + 180
            log.error("[LifeWeather] WEATHER_REFRESH_FAILED: %s", exc, exc_info=exc)

    async def close(self):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    async def ensure(self):
        if not self.configured:
            raise WeatherUnavailable(
                "Weather not configured: set weather_location and "
                "weather_latitude/weather_longitude"
            )
        if self.snapshot() is None:
            self.kick()
            if self.task:
                await asyncio.shield(self.task)
        result = self.snapshot()
        if result is None:
            raise WeatherUnavailable("No dated weather available after source retries")
        return result

    def snapshot(self, at=None):
        now = time.time() if at is None else at
        candidates = []
        for record in self.records.values():
            current = record["current"]
            age = now - current["valid_at"]
            if -600 <= age <= 5400:
                candidates.append(
                    (
                        0 if record["kind"] == "observation" else 1,
                        current,
                        record,
                        record["kind"],
                    )
                )
            elif 0 <= now - record["fetched_at"] <= 36 * 3600:
                for forecast in record.get("hourly", []):
                    if 0 <= now - forecast["valid_at"] < 3600:
                        candidates.append((2, forecast, record, "cached_forecast"))
        if not candidates:
            return None
        _, current, record, quality = min(
            candidates, key=lambda item: (item[0], -item[1]["valid_at"])
        )
        result = {
            **copy.deepcopy(current),
            "location": self.location,
            "coordinates": [self.latitude, self.longitude],
            "source": record["source"],
            "quality": quality,
            "fetched_at": record["fetched_at"],
            "valid_time": datetime.fromtimestamp(
                current["valid_at"], LOCAL_TZ
            ).isoformat(),
            "unavailable_sources": sorted(self.errors),
        }
        today = datetime.fromtimestamp(now, LOCAL_TZ).date().isoformat()
        day = next((d for d in record["days"] if d["date"] == today), None)
        if day:
            result["is_day"] = _daylight(day, now)
            result["sunrise"], result["sunset"] = day["sunrise"], day["sunset"]
        return result

    def appointment_weather(self, date):
        if not self.configured:
            raise WeatherUnavailable(
                "Weather not configured: set weather_location and "
                "weather_latitude/weather_longitude"
            )
        now = time.time()
        for record in sorted(self.records.values(), key=lambda r: -r["fetched_at"]):
            if not 0 <= now - record["fetched_at"] <= 36 * 3600:
                continue
            day = next((d for d in record["days"] if d["date"] == date), None)
            if day:
                state = category(day["condition"])
                if state in {"rainy", "snowy", "stormy"}:
                    return state
                if float(day["rain_probability"] or 0) >= 60:
                    return "rainy"
                return state
        raise WeatherUnavailable(f"No dated appointment forecast for {date}")

    def context_note(self):
        if not self.configured:
            return "[Dog weather is not configured; do not invent weather facts.]"
        value = self.snapshot()
        if value is None:
            return "[Dog weather refresh in progress; do not invent clear skies or claim weather facts.]"
        return (
            "[DOG local weather evidence, background not a topic or a speaking template] "
            + json.dumps(value, ensure_ascii=False)
            + " Weather belongs to the configured DOG location, not the human. Respect dated conditions and day/night; "
            "model_current/cached_forecast are estimates, not fresh observations. Do not force weather reports, "
            "sunbeams, window scenes, outfit changes or location changes. Indoor artificial lighting remains possible."
        )
