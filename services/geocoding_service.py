import os
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable

class GeocodingService:
    def __init__(self):
        """Initialize the Geocoding service using Nominatim."""
        self.geolocator = Nominatim(user_agent=os.environ.get("GEOCODING_USER_AGENT", "crop-forecast-ai"))

    def get_location_from_coords(self, latitude, longitude):
        """
        Get a human-readable address from latitude and longitude (reverse geocoding).
        Returns a simplified address or a fallback string.
        """
        try:
            location = self.geolocator.reverse((latitude, longitude), exactly_one=True, timeout=10)
            if location:
                # You can customize the address format here
                return location.address
            return f"Location at {latitude:.4f}, {longitude:.4f}"
        except (GeocoderTimedOut, GeocoderUnavailable):
            return f"Location at {latitude:.4f}, {longitude:.4f} (Geocoder unavailable)"
        except Exception:
            return f"Location at {latitude:.4f}, {longitude:.4f}"