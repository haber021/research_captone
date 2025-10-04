import requests
import os
import streamlit as st
from datetime import datetime, timedelta
import json
try:
    import pytz
    PYTZ_AVAILABLE = True
except ImportError:
    PYTZ_AVAILABLE = False

class WeatherService:
    def __init__(self):
        # Google Weather API integration
        self.api_key = os.environ.get("GOOGLE_WEATHER_API_KEY", "demo_key")
        self.base_url = "https://weather.googleapis.com/v1"
        self.default_location = {"latitude": 14.5547, "longitude": 121.0244}  # Manila, Philippines (rice growing area)
    
    @st.cache_data(ttl=600)  # Cache for 10 minutes
    def get_current_weather(_self, latitude=None, longitude=None):
        """Get current weather conditions from Google Weather API"""
        if _self.api_key == "demo_key":
            # Fallback to demo data if no API key provided
            return _self._get_demo_weather()
        
        try:
            lat = latitude or _self.default_location["latitude"]
            lon = longitude or _self.default_location["longitude"]
            
            url = f"{_self.base_url}/currentConditions:lookup"
            params = {
                'key': _self.api_key,
                'location.latitude': lat,
                'location.longitude': lon,
                'requests': 'currentConditions,forecastDaily,alerts'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Extract relevant data from Google Weather API response
            current = data.get('currentConditions', {})
            daily_forecasts = data.get('dailyForecasts', [])
            
            # Handle timezone conversion for observation time
            observation_time_utc_str = current.get('observationTime')
            forecast_text = daily_forecasts[0].get('shortForecast', 'Partly Cloudy') if daily_forecasts else "Partly Cloudy"

            if observation_time_utc_str and PYTZ_AVAILABLE:
                utc_time = datetime.fromisoformat(observation_time_utc_str.replace('Z', '+00:00'))
                manila_tz = pytz.timezone('Asia/Manila')
                manila_time = utc_time.astimezone(manila_tz)
                # The original forecast text was a bit long, simplifying to just the forecast
                # forecast_text = f"{forecast_text} at {manila_time.strftime('%I:%M %p')}"
            
            return {
                "temperature": current.get('temperature', {}).get('value', 32),
                "humidity": current.get('humidity', 82),
                "pressure": current.get('pressure', {}).get('value', 1013),
                "wind_speed": current.get('wind', {}).get('speed', {}).get('value', 5.2),
                "wind_direction": current.get('wind', {}).get('direction', "SW"),
                "forecast": forecast_text,
                "uv_index": current.get('uvIndex', 8),
                "visibility": current.get('visibility', {}).get('value', 10),
                "conditions": current.get('weatherText', "Partly Cloudy")
            }
        except Exception as e:
            print(f"Weather API error: {e}")
            # Fallback to demo data on error
            return _self._get_demo_weather()
    
    def _get_demo_weather(self):
        """Fallback demo weather data"""
        return {
            "temperature": 29,
            "humidity": 78,
            "pressure": 1013,
            "wind_speed": 5.2,
            "wind_direction": "SW",
            "forecast": "Demo Mode: Partly Cloudy",
            "uv_index": 8,
            "visibility": 10,
            "conditions": "Demo data - check API key"
        }
    
    def get_weather_forecast(self, days=7, latitude=None, longitude=None):
        """Get weather forecast from Google Weather API"""
        if self.api_key == "demo_key" or days > 10:
            # Fallback to demo data if no API key or requesting more than 10 days
            return self._get_demo_forecast(days)
        
        try:
            lat = latitude or self.default_location["latitude"]
            lon = longitude or self.default_location["longitude"]
            
            url = f"{self.base_url}/forecast/days:lookup"
            params = {
                'key': self.api_key,
                'location.latitude': lat,
                'location.longitude': lon,
                'days': min(days, 10),  # Google Weather API supports up to 10 days
                'units_system': 'METRIC'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            forecast = []
            
            for day_data in data.get('dailyForecasts', []):
                date = datetime.fromisoformat(day_data.get('date', '')).date()
                forecast.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "day": date.strftime("%A"),
                    "temperature_high": day_data.get('temperature', {}).get('high', {}).get('value', 32),
                    "temperature_low": day_data.get('temperature', {}).get('low', {}).get('value', 24),
                    "humidity": day_data.get('humidity', 80),
                    "precipitation_chance": day_data.get('precipitationProbability', 30),
                    "precipitation_amount": day_data.get('totalPrecipitation', {}).get('value', 0),
                    "conditions": day_data.get('narrative', 'Partly Cloudy'),
                    "wind_speed": day_data.get('wind', {}).get('speed', {}).get('value', 5)
                })
            
            return forecast
        except Exception as e:
            print(f"Weather forecast API error: {e}")
            return self._get_demo_forecast(days)
    
    def _get_demo_forecast(self, days=7):
        """Fallback demo forecast data"""
        forecast = []
        base_date = datetime.now()
        
        for i in range(days):
            date = base_date + timedelta(days=i)
            forecast.append({
                "date": date.strftime("%Y-%m-%d"),
                "day": date.strftime("%A"),
                "temperature_high": 32 + (i % 3) - 1,
                "temperature_low": 24 + (i % 2),
                "humidity": 80 + (i % 10),
                "precipitation_chance": 30 + (i * 5) % 60,
                "precipitation_amount": 0.5 + (i * 0.3) % 3,
                "conditions": ["Sunny", "Partly Cloudy", "Cloudy", "Light Rain"][i % 4],
                "wind_speed": 3 + (i % 5)
            })
        
        return forecast
    
    def get_historical_weather(self, days_back=30):
        """Get historical weather data"""
        historical = []
        base_date = datetime.now()
        
        for i in range(days_back, 0, -1):
            date = base_date - timedelta(days=i)
            historical.append({
                "date": date.strftime("%Y-%m-%d"),
                "temperature_avg": 28 + (i % 8),
                "temperature_high": 33 + (i % 5),
                "temperature_low": 23 + (i % 4),
                "humidity": 75 + (i % 15),
                "rainfall": max(0, 2.5 + (i % 7) - 3),
                "solar_radiation": 15 + (i % 10),
                "wind_speed": 4 + (i % 6)
            })
        
        return historical
    
    def get_growing_degree_days(self, base_temp=10):
        """Calculate growing degree days"""
        historical = self.get_historical_weather(30)
        gdd_total = 0
        
        for day in historical:
            daily_avg = (day['temperature_high'] + day['temperature_low']) / 2
            gdd = max(0, daily_avg - base_temp)
            gdd_total += gdd
        
        return {
            "total_gdd": round(gdd_total, 1),
            "average_daily_gdd": round(gdd_total / 30, 1),
            "base_temperature": base_temp
        }
    
    def get_weather_alerts(self):
        """Get weather alerts and warnings"""
        # Simulate weather alerts
        alerts = []
        
        # Example alerts based on conditions
        current = self.get_current_weather()
        
        if current['humidity'] > 85:
            alerts.append({
                "type": "High Humidity Warning",
                "severity": "medium",
                "message": "High humidity levels may promote fungal diseases",
                "recommendation": "Ensure good air circulation and consider fungicide application"
            })
        
        if current['temperature'] > 35:
            alerts.append({
                "type": "Heat Stress Warning",
                "severity": "high",
                "message": "Extreme temperatures may stress crops",
                "recommendation": "Increase irrigation frequency and provide shade if possible"
            })
        
        return alerts
    
    def calculate_irrigation_needs(self):
        """Calculate irrigation requirements based on weather"""
        forecast = self.get_weather_forecast(7)
        
        total_precipitation = sum(day['precipitation_amount'] for day in forecast)
        avg_temperature = sum(day['temperature_high'] for day in forecast) / 7
        avg_humidity = sum(day['humidity'] for day in forecast) / 7
        
        # Simple irrigation calculation
        base_water_need = 25  # mm per week for rice
        
        # Adjust for temperature
        temp_factor = 1 + (avg_temperature - 28) * 0.02
        
        # Adjust for humidity
        humidity_factor = 1 - (avg_humidity - 70) * 0.005
        
        water_need = base_water_need * temp_factor * humidity_factor
        irrigation_need = max(0, water_need - total_precipitation)
        
        return {
            "total_water_need": round(water_need, 1),
            "expected_precipitation": round(total_precipitation, 1),
            "irrigation_required": round(irrigation_need, 1),
            "irrigation_frequency": "Every 3 days" if irrigation_need > 10 else "Weekly",
            "next_irrigation": datetime.now() + timedelta(days=2 if irrigation_need > 10 else 7)
        }
