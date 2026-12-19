"""Open-Meteo primary pollutant comes from the US AQI sub-indices."""

from backend.services.openmeteo import primary_from_component_aqi


def test_ozone_leads_when_its_sub_index_is_highest():
    # Rimrock, AZ on 2026-12-18 07:00 UTC: us_aqi 36, PM2.5 33, ozone 36.
    current = {"us_aqi": 36, "us_aqi_pm2_5": 33, "us_aqi_pm10": 7, "us_aqi_ozone": 36}
    assert primary_from_component_aqi(current) == "O3"


def test_pm25_leads_even_when_ozone_concentration_is_larger():
    # Ozone 42 ug/m3 vs PM2.5 sub-index 75: concentrations are not comparable.
    current = {"us_aqi_pm2_5": 75, "us_aqi_ozone": 42, "ozone": 90.0, "pm2_5": 24.0}
    assert primary_from_component_aqi(current) == "PM2.5"


def test_missing_sub_indices_and_ties_keep_pm25():
    assert primary_from_component_aqi({}) == "PM2.5"
    assert primary_from_component_aqi({"us_aqi_pm2_5": 20, "us_aqi_ozone": 20}) == "PM2.5"
