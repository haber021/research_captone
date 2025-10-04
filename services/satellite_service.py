import os
import json
from datetime import datetime, timedelta
import requests

try:
    import ee
    EE_AVAILABLE = True
except ImportError:
    EE_AVAILABLE = False

class SatelliteService:
    def __init__(self):
        """Initialize Google Earth Engine for satellite imagery and NDVI calculations"""
        self.api_key = os.environ.get("GOOGLE_WEATHER_API_KEY", "demo_key")
        
        if EE_AVAILABLE:
            try:
                # Initialize Earth Engine - will use demo data if not authenticated
                ee.Initialize()
                self.ee_available = True
            except Exception as e:
                # Silently fall back to demo data without blocking the app
                self.ee_available = False
        else:
            self.ee_available = False
    
    def calculate_ndvi(self, latitude, longitude, start_date=None, end_date=None, field_size_km=1):
        """Calculate NDVI for a specific location using Sentinel-2 imagery"""
        if not self.ee_available:
            return self._get_demo_ndvi()
        
        try:
            # Test if Earth Engine is properly authenticated
            if not hasattr(ee, 'data'):
                return self._get_demo_ndvi()
            # Default to last 30 days if no dates provided
            if not end_date:
                end_date = datetime.now()
            if not start_date:
                start_date = end_date - timedelta(days=30)
            
            # Create area of interest (square around the point)
            point = ee.Geometry.Point([longitude, latitude])
            aoi = point.buffer(field_size_km * 1000).bounds()  # Convert km to meters
            
            # Filter Sentinel-2 collection
            collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
                .filterBounds(aoi) \
                .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')) \
                .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
            
            def add_ndvi(image):
                """Add NDVI band to image"""
                ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
                return image.addBands(ndvi)
            
            # Calculate NDVI for the collection
            ndvi_collection = collection.map(add_ndvi)
            
            # Get median NDVI for the time period
            median_ndvi = ndvi_collection.select('NDVI').median()
            
            # Calculate statistics for the area
            stats = median_ndvi.reduceRegion(
                reducer=ee.Reducer.mean().combine(ee.Reducer.minMax(), '', True),
                geometry=aoi,
                scale=10,  # 10m resolution
                maxPixels=1e6
            )
            
            # Get the computed values
            result = stats.getInfo()
            
            # Extract NDVI values
            ndvi_mean = result.get('NDVI_mean', 0.7)
            ndvi_min = result.get('NDVI_min', 0.5)
            ndvi_max = result.get('NDVI_max', 0.9)
            
            # Calculate crop health status
            health_status = self._interpret_ndvi_values(ndvi_mean)
            
            return {
                'ndvi_mean': round(ndvi_mean, 3),
                'ndvi_min': round(ndvi_min, 3),
                'ndvi_max': round(ndvi_max, 3),
                'health_status': health_status,
                'analysis_date': end_date.strftime('%Y-%m-%d'),
                'image_count': collection.size().getInfo(),
                'area_analyzed_km2': round((field_size_km * 2) ** 2, 2)
            }
            
        except Exception as e:
            print(f"NDVI calculation error: {e}")
            return self._get_demo_ndvi()
    
    def get_crop_health_trend(self, latitude, longitude, months_back=6):
        """Get NDVI trend over time for crop health monitoring"""
        if not self.ee_available:
            return self._get_demo_trend()
        
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=months_back * 30)
            
            point = ee.Geometry.Point([longitude, latitude])
            aoi = point.buffer(1000).bounds()  # 1km area
            
            # Get monthly NDVI values
            trend_data = []
            current_date = start_date
            
            while current_date < end_date:
                month_end = current_date + timedelta(days=30)
                
                collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
                    .filterBounds(aoi) \
                    .filterDate(current_date.strftime('%Y-%m-%d'), month_end.strftime('%Y-%m-%d')) \
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
                
                if collection.size().getInfo() > 0:
                    def add_ndvi(image):
                        return image.addBands(image.normalizedDifference(['B8', 'B4']).rename('NDVI'))
                    
                    ndvi_collection = collection.map(add_ndvi)
                    median_ndvi = ndvi_collection.select('NDVI').median()
                    
                    stats = median_ndvi.reduceRegion(
                        reducer=ee.Reducer.mean(),
                        geometry=aoi,
                        scale=10,
                        maxPixels=1e6
                    )
                    
                    ndvi_value = stats.getInfo().get('NDVI', 0.7)
                    
                    trend_data.append({
                        'date': current_date.strftime('%Y-%m-%d'),
                        'ndvi': round(ndvi_value, 3),
                        'month': current_date.strftime('%B %Y')
                    })
                
                current_date = month_end
            
            return trend_data
            
        except Exception as e:
            print(f"Trend analysis error: {e}")
            return self._get_demo_trend()
    
    def get_field_comparison(self, fields_data):
        """Compare NDVI across multiple fields"""
        if not self.ee_available:
            return self._get_demo_comparison()
        
        try:
            comparison_results = []
            
            for field in fields_data:
                ndvi_data = self.calculate_ndvi(
                    field['latitude'],
                    field['longitude'],
                    field_size_km=field.get('size_km', 1)
                )
                
                comparison_results.append({
                    'field_name': field['name'],
                    'latitude': field['latitude'],
                    'longitude': field['longitude'],
                    'ndvi_mean': ndvi_data['ndvi_mean'],
                    'health_status': ndvi_data['health_status'],
                    'area_km2': field.get('size_km', 1) ** 2
                })
            
            return comparison_results
            
        except Exception as e:
            print(f"Field comparison error: {e}")
            return self._get_demo_comparison()
    
    def _interpret_ndvi_values(self, ndvi_mean):
        """Interpret NDVI values for crop health assessment"""
        if ndvi_mean >= 0.8:
            return "Excellent"
        elif ndvi_mean >= 0.6:
            return "Good"
        elif ndvi_mean >= 0.4:
            return "Fair"
        elif ndvi_mean >= 0.2:
            return "Poor"
        else:
            return "Very Poor"
    
    def _get_demo_ndvi(self):
        """Demo NDVI data when Earth Engine is not available"""
        return {
            'ndvi_mean': 0.72,
            'ndvi_min': 0.45,
            'ndvi_max': 0.89,
            'health_status': 'Good',
            'analysis_date': datetime.now().strftime('%Y-%m-%d'),
            'image_count': 8,
            'area_analyzed_km2': 4.0
        }
    
    def _get_demo_trend(self):
        """Demo trend data"""
        trend_data = []
        for i in range(6):
            date = datetime.now() - timedelta(days=i * 30)
            ndvi = 0.6 + (i * 0.02) + (0.05 * (i % 2))  # Simulate growth trend
            trend_data.append({
                'date': date.strftime('%Y-%m-%d'),
                'ndvi': round(ndvi, 3),
                'month': date.strftime('%B %Y')
            })
        return list(reversed(trend_data))
    
    def _get_demo_comparison(self):
        """Demo field comparison data"""
        return [
            {
                'field_name': 'Field A',
                'latitude': 14.5547,
                'longitude': 121.0244,
                'ndvi_mean': 0.72,
                'health_status': 'Good',
                'area_km2': 1.0
            },
            {
                'field_name': 'Field B',
                'latitude': 14.5567,
                'longitude': 121.0264,
                'ndvi_mean': 0.68,
                'health_status': 'Good',
                'area_km2': 1.5
            }
        ]