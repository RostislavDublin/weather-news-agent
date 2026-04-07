"""
Weather MCP Server (stdio transport).

Uses the Open-Meteo API - free, no API key required.
Run as a subprocess: python server.py

Tools:
  get_current_weather(city)                       - current conditions
  get_weather_byDateTimeRange(city, start, end)   - daily forecast/history
  get_air_quality(city)                           - AQI, PM2.5, PM10
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("open-meteo-weather")

# ---------------------------------------------------------------------------
# Open-Meteo API helpers
# ---------------------------------------------------------------------------

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Icy fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    77: "Snow grains",
    80: "Slight showers", 81: "Moderate showers", 82: "Violent showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


async def _geocode(city: str) -> tuple[float, float, str]:
    """Return (lat, lon, resolved_name). Raises ValueError if not found."""
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(GEO_URL, params={"name": city, "count": 1, "language": "en", "format": "json"})
        r.raise_for_status()
        data = r.json()
    results = data.get("results")
    if not results:
        raise ValueError(f"City not found: {city!r}")
    loc = results[0]
    return loc["latitude"], loc["longitude"], loc.get("name", city)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def get_current_weather(city: str) -> str:
    """
    Get current weather for a city (global coverage).
    Uses the Open-Meteo API - no API key required.

    Args:
        city: City name in English (e.g. "Dublin", "Tokyo", "New York")
    """
    try:
        lat, lon, name = await _geocode(city)
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code,apparent_temperature",
            "wind_speed_unit": "kmh",
            "timezone": "auto",
        }
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(WEATHER_URL, params=params)
            r.raise_for_status()
            data = r.json()
        cur = data["current"]
        code = cur.get("weather_code", cur.get("weathercode", 0))
        result = {
            "city": name,
            "latitude": lat,
            "longitude": lon,
            "temperature_c": cur.get("temperature_2m"),
            "feels_like_c": cur.get("apparent_temperature"),
            "humidity_pct": cur.get("relative_humidity_2m"),
            "wind_speed_kmh": cur.get("wind_speed_10m"),
            "weather_code": code,
            "description": WMO_CODES.get(code, f"Code {code}"),
            "time": cur.get("time"),
            "timezone": data.get("timezone"),
        }
        return json.dumps(result)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": f"Weather API error: {e}"})


@mcp.tool()
async def get_weather_byDateTimeRange(
    city: str,
    start_date: str,
    end_date: str,
) -> str:
    """
    Get historical or forecast weather for a city over a date range.
    Uses the Open-Meteo API - no API key required.

    Args:
        city: City name in English
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format (up to 16 days ahead for forecast,
                  or historical data back to 1940)
    """
    try:
        lat, lon, name = await _geocode(city)
        today = datetime.now(timezone.utc).date().isoformat()
        # Use forecast or archive endpoint based on dates
        if start_date <= today:
            base = "https://archive-api.open-meteo.com/v1/archive"
        else:
            base = WEATHER_URL
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,weather_code,precipitation_sum,wind_speed_10m_max",
            "start_date": start_date,
            "end_date": end_date,
            "timezone": "auto",
        }
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(base, params=params)
            r.raise_for_status()
            data = r.json()
        daily = data.get("daily", {})
        dates = daily.get("time", [])
        result = {
            "city": name,
            "latitude": lat,
            "longitude": lon,
            "timezone": data.get("timezone"),
            "days": [
                {
                    "date": dates[i],
                    "temp_max_c": daily.get("temperature_2m_max", [])[i] if i < len(daily.get("temperature_2m_max", [])) else None,
                    "temp_min_c": daily.get("temperature_2m_min", [])[i] if i < len(daily.get("temperature_2m_min", [])) else None,
                    "precipitation_mm": daily.get("precipitation_sum", [])[i] if i < len(daily.get("precipitation_sum", [])) else None,
                    "wind_max_kmh": daily.get("wind_speed_10m_max", [])[i] if i < len(daily.get("wind_speed_10m_max", [])) else None,
                    "description": WMO_CODES.get(
                        daily.get("weather_code", daily.get("weathercode", []))[i]
                        if i < len(daily.get("weather_code", daily.get("weathercode", []))) else 0,
                        "Unknown"
                    ),
                }
                for i in range(len(dates))
            ],
        }
        return json.dumps(result)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": f"Weather API error: {e}"})


@mcp.tool()
async def get_air_quality(city: str) -> str:
    """
    Get current air quality (AQI, PM2.5, PM10, ozone) for a city.
    Uses the Open-Meteo Air Quality API - no API key required.

    Args:
        city: City name in English
    """
    try:
        lat, lon, name = await _geocode(city)
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "european_aqi,pm10,pm2_5,ozone,nitrogen_dioxide",
            "timezone": "auto",
        }
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(AIR_URL, params=params)
            r.raise_for_status()
            data = r.json()
        cur = data.get("current", {})
        aqi = cur.get("european_aqi")
        if aqi is not None:
            if aqi <= 20: level = "Good"
            elif aqi <= 40: level = "Fair"
            elif aqi <= 60: level = "Moderate"
            elif aqi <= 80: level = "Poor"
            elif aqi <= 100: level = "Very Poor"
            else: level = "Extremely Poor"
        else:
            level = "Unknown"
        result = {
            "city": name,
            "european_aqi": aqi,
            "aqi_level": level,
            "pm2_5_ugm3": cur.get("pm2_5"),
            "pm10_ugm3": cur.get("pm10"),
            "ozone_ugm3": cur.get("ozone"),
            "no2_ugm3": cur.get("nitrogen_dioxide"),
            "time": cur.get("time"),
        }
        return json.dumps(result)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        return json.dumps({"error": f"Air quality API error: {e}"})


if __name__ == "__main__":
    mcp.run(transport="stdio")
