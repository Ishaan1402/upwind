from typing import Optional, Dict, Any
import httpx
from datetime import datetime, timezone
from backend.config import get_aqi_category

OPENMETEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPENMETEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


# us_aqi is the max of these sub-indices, so the primary pollutant is the
# largest one. Comparing raw concentrations mixes units and mislabels ozone.
OPENMETEO_COMPONENT_AQI = {
    "PM2.5": "us_aqi_pm2_5",
    "PM10": "us_aqi_pm10",
    "O3": "us_aqi_ozone",
    "NO2": "us_aqi_nitrogen_dioxide",
    "SO2": "us_aqi_sulphur_dioxide",
    "CO": "us_aqi_carbon_monoxide",
}


def primary_from_component_aqi(current: Dict[str, Any]) -> str:
    """Pollutant with the highest sub-index. Ties and missing data keep PM2.5."""
    best, best_value = "PM2.5", None
    for name, key in OPENMETEO_COMPONENT_AQI.items():
        value = current.get(key)
        if value is None:
            continue
        if best_value is None or float(value) > best_value:
            best, best_value = name, float(value)
    return best


def _current_time_as_of(current: Dict[str, Any]) -> Optional[str]:
    """
    Open-Meteo current.time (ISO-8601, no timezone suffix; the API's default
    timezone is GMT) as a UTC ISO-8601 string. None when missing/unparseable,
    so callers only attach as_of when the feed exposed a real timestamp.
    """
    raw = current.get("time")
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


async def fetch_openmeteo_aqi(lat: float, lon: float) -> Optional[Dict[str, Any]]:
    """
    Fallback AQI fetch using Open-Meteo Air Quality API, including Aerosol Optical Depth (AOD).
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "us_aqi,pm2_5,pm10,ozone,aerosol_optical_depth," + ",".join(OPENMETEO_COMPONENT_AQI.values()),
    }

    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(OPENMETEO_AQ_URL, params=params)
            if resp.status_code != 200:
                print(f"[Open-Meteo Service Error]: HTTP {resp.status_code} - {resp.text}")
                return None
            
            data = resp.json()
            current = data.get("current", {})
            
            us_aqi = current.get("us_aqi")
            if us_aqi is None:
                return None

            us_aqi = int(us_aqi)
            pm25 = float(current.get("pm2_5") or 0)
            pm10 = float(current.get("pm10") or 0)
            o3 = float(current.get("ozone") or 0)
            aod = current.get("aerosol_optical_depth")

            primary_pollutant = primary_from_component_aqi(current)

            cat = get_aqi_category(us_aqi)

            result = {
                "source": "Open-Meteo",
                "aqi": us_aqi,
                "primary_pollutant": primary_pollutant,
                "category": cat["label"],
                "category_color": cat["color"],
                "category_text_color": cat["textColor"],
                "category_description": cat["description"],
                "reporting_area": f"Coordinates ({lat:.2f}, {lon:.2f})",
                "pollutants": {
                    "PM2.5": round(pm25, 1) if pm25 > 0 else None,
                    "PM10": round(pm10, 1) if pm10 > 0 else None,
                    "OZONE": round(o3, 1) if o3 > 0 else None
                },
                "aerosol_optical_depth": round(float(aod), 2) if aod is not None else None,
            }
            # Real forecast valid time from the feed, not wall-clock time.
            as_of = _current_time_as_of(current)
            if as_of is not None:
                result["as_of"] = as_of
            return result
    except Exception as e:
        print(f"[Open-Meteo Service Error]: {e}")
        return None

async def fetch_openmeteo_weather(lat: float, lon: float) -> Optional[Dict[str, Any]]:
    """
    Fetch current temperature (°F), 10m wind direction & speed (mph), 10m wind
    gust (mph), boundary layer height (m), and the past-30-day precipitation
    sum (inches) from Open-Meteo in one call.
    """
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,wind_speed_10m,wind_direction_10m,wind_gusts_10m,boundary_layer_height",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "daily": "precipitation_sum",
        "past_days": 30,
    }

    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(OPENMETEO_WEATHER_URL, params=params)
            if resp.status_code != 200:
                print(f"[Open-Meteo Weather Error]: HTTP {resp.status_code} - {resp.text}")
                return None
            
            data = resp.json()
            current = data.get("current", {})

            # Daily precipitation (mm) for today plus the past 30 days. The last
            # 30 entries are today + 29 prior days, matching the Lamar rule's
            # "30-day antecedent precipitation" window; missing days count as 0.
            daily = data.get("daily", {})
            precip_mm = daily.get("precipitation_sum")
            precip_30d_in = None
            if precip_mm:
                total_mm = sum(v for v in precip_mm[-30:] if v is not None)
                precip_30d_in = round(total_mm / 25.4, 2)

            result = {
                "temperature_f": current.get("temperature_2m"),
                "wind_speed_mph": current.get("wind_speed_10m"),
                "wind_direction_deg": current.get("wind_direction_10m"),
                "wind_gust_mph": current.get("wind_gusts_10m"),
                "boundary_layer_height_m": current.get("boundary_layer_height"),
                "precip_30d_in": precip_30d_in,
            }
            # Real forecast valid time from the feed, used for staleness tracking.
            as_of = _current_time_as_of(current)
            if as_of is not None:
                result["as_of"] = as_of
            return result
    except Exception as e:
        print(f"[Open-Meteo Weather Error]: {e}")
        return None
