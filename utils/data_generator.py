import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class DataGenerator:
    def __init__(self):
        self.current_date = datetime.now()
        random.seed(42)
        np.random.seed(42)
    
    def generate_yield_history(self, years=3):
        """Generate historical yield data"""
        data = []
        base_yield = 4.5
        
        for year in range(years):
            year_date = self.current_date.replace(year=self.current_date.year - year)
            
            # Seasonal variation
            seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * year / 12)
            
            # Random variation
            random_factor = np.random.normal(1, 0.1)
            
            # Technology improvement over time
            tech_factor = 1 + (years - year) * 0.02
            
            actual_yield = base_yield * seasonal_factor * random_factor * tech_factor
            predicted_yield = actual_yield * np.random.normal(1, 0.05)
            
            data.append({
                'date': year_date,
                'year': year_date.year,
                'predicted_yield': round(predicted_yield, 2),
                'actual_yield': round(actual_yield, 2),
                'accuracy': round(100 - abs(predicted_yield - actual_yield) / actual_yield * 100, 1)
            })
        
        return pd.DataFrame(data)
    
    def generate_treatment_history(self):
        """Generate treatment effectiveness history"""
        treatments = [
            {
                'date': '2024-10-15',
                'treatment': 'Leafhopper Control',
                'method': 'Buprofezin insecticide',
                'effectiveness': 95,
                'cost': 1500,
                'area_treated': 2.3,
                'pest_reduction': 90
            },
            {
                'date': '2024-08-20',
                'treatment': 'Fungal Disease Control',
                'method': 'Copper-based fungicide',
                'effectiveness': 87,
                'cost': 1200,
                'area_treated': 2.3,
                'disease_reduction': 85
            },
            {
                'date': '2024-06-10',
                'treatment': 'Nutrient Deficiency',
                'method': 'NPK fertilizer application',
                'effectiveness': 92,
                'cost': 2000,
                'area_treated': 2.3,
                'yield_increase': 8
            }
        ]
        
        return pd.DataFrame(treatments)
    
    def generate_sensor_data(self, days=30):
        """Generate sensor data for the last N days"""
        data = []
        base_date = self.current_date
        
        for i in range(days):
            date = base_date - timedelta(days=i)
            
            # Simulate realistic sensor readings
            soil_moisture = 45 + 10 * np.sin(2 * np.pi * i / 7) + np.random.normal(0, 3)
            soil_temp = 26 + 5 * np.sin(2 * np.pi * i / 365) + np.random.normal(0, 1)
            ph_level = 6.2 + np.random.normal(0, 0.1)
            
            data.append({
                'date': date,
                'soil_moisture': max(20, min(60, soil_moisture)),
                'soil_temperature': max(20, min(35, soil_temp)),
                'ph_level': max(5.5, min(7.5, ph_level)),
                'electrical_conductivity': np.random.normal(1.2, 0.2),
                'nitrogen_level': np.random.normal(120, 15),
                'phosphorus_level': np.random.normal(40, 5),
                'potassium_level': np.random.normal(80, 10)
            })
        
        return pd.DataFrame(data)
    
    def generate_pest_incidents(self):
        """Generate pest incident data"""
        incidents = [
            {
                'date': '2024-10-25',
                'pest_type': 'Rice Leafhopper',
                'severity': 'High',
                'affected_area': 30,
                'detection_method': 'AI Image Analysis',
                'confidence': 92,
                'treatment_applied': 'Buprofezin',
                'status': 'Active'
            },
            {
                'date': '2024-09-15',
                'pest_type': 'Brown Planthopper',
                'severity': 'Medium',
                'affected_area': 15,
                'detection_method': 'Manual Inspection',
                'confidence': 85,
                'treatment_applied': 'Neem Oil',
                'status': 'Resolved'
            },
            {
                'date': '2024-08-20',
                'pest_type': 'Rice Stem Borer',
                'severity': 'Low',
                'affected_area': 8,
                'detection_method': 'Pheromone Trap',
                'confidence': 78,
                'treatment_applied': 'Biological Control',
                'status': 'Resolved'
            }
        ]
        
        return pd.DataFrame(incidents)
    
    def generate_weather_correlation_data(self):
        """Generate data showing weather impact on yield"""
        data = []
        
        for i in range(50):
            temperature = np.random.normal(28, 3)
            rainfall = np.random.exponential(5)
            humidity = np.random.normal(75, 10)
            
            # Calculate yield impact
            temp_impact = 1 - 0.02 * abs(temperature - 28)
            rain_impact = min(1, rainfall / 8)
            humid_impact = 1 - 0.005 * abs(humidity - 75)
            
            yield_impact = temp_impact * rain_impact * humid_impact * 4.5
            
            data.append({
                'temperature': temperature,
                'rainfall': rainfall,
                'humidity': humidity,
                'yield': yield_impact + np.random.normal(0, 0.2)
            })
        
        return pd.DataFrame(data)
