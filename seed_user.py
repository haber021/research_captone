#!/usr/bin/env python3
"""
Seed database with a default admin user
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.database import DatabaseManager
from utils.data_generator import DataGenerator

def seed_user():
    """Add a default user for testing"""
    db = DatabaseManager()

    # Register a default user
    success = db.register_user("admin", "password", "admin@example.com", "admin")
    if success:
        # Get user_id
        user_row = db.query_one('SELECT id FROM users WHERE username = ?', ("admin",))
        user_id = user_row['id']
        # Create profile
        db.create_or_update_user_profile(user_id, full_name="Administrator", field_location="Barangay 5 • South Field • 2.3 Hectares", latitude=14.5547, longitude=121.0244)
        print("Default user created: username=admin, password=password")
    else:
        print("User already exists or error occurred")

    # Seed database with sample data
    print("Seeding database with sample data...")
    data_gen = DataGenerator()
    yield_history_df = data_gen.generate_yield_history()
    treatment_history_df = data_gen.generate_treatment_history()
    sensor_data_df = data_gen.generate_sensor_data()
    pest_incidents_df = data_gen.generate_pest_incidents()
    weather_correlation_df = data_gen.generate_weather_correlation_data()

    # Convert date columns to string for SQLite compatibility
    yield_history_df['date'] = yield_history_df['date'].astype(str)
    sensor_data_df['date'] = sensor_data_df['date'].astype(str)

    # Save dataframes to database
    db.save_dataframe(yield_history_df, 'yield_history')
    db.save_dataframe(treatment_history_df, 'treatment_history')
    db.save_dataframe(sensor_data_df, 'sensor_data')
    db.save_dataframe(pest_incidents_df, 'pest_incidents')
    db.save_dataframe(weather_correlation_df, 'weather_correlation')
    print("Sample data seeded successfully.")

    db.close()

if __name__ == "__main__":
    seed_user()
