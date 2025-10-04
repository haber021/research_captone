import sqlite3
import os
import bcrypt
from datetime import datetime, timedelta
import secrets
import threading
from typing import Optional, Any, Iterable
import pandas as pd

class DatabaseManager:
    def __init__(self, db_path='docuinsight.db'):
        self.db_path = db_path
        # Allow connection usage across threads; guard with a lock for safety
        self.connection = sqlite3.connect(
            self.db_path,
            check_same_thread=False,  # key change to fix the ProgrammingError
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            timeout=15,
        )
        self.connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()

        # Optional: improve concurrency
        with self._lock:
            try:
                self.connection.execute("PRAGMA journal_mode=WAL;")
                self.connection.execute("PRAGMA foreign_keys=ON;")
            except sqlite3.DatabaseError:
                pass
        
        self.create_database()

    def execute(self, sql: str, params: Optional[Iterable[Any]] = None):
        with self._lock:
            self.connection.execute(sql, params or [])
            self.connection.commit()

    def query_one(self, sql: str, params: Optional[Iterable[Any]] = None):
        with self._lock:
            return self.connection.execute(sql, params or []).fetchone()

    def query_all(self, sql: str, params: Optional[Iterable[Any]] = None):
        with self._lock:
            return self.connection.execute(sql, params or []).fetchall()

    def create_database(self):
        """Create the SQLite database and tables if they don't exist"""
        with self._lock:
            cursor = self.connection.cursor()

            # Create yield_history table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS yield_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    predicted_yield REAL NOT NULL,
                    actual_yield REAL NOT NULL,
                    accuracy REAL NOT NULL
                )
            ''')

            # Create treatment_history table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS treatment_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    treatment TEXT NOT NULL,
                    method TEXT NOT NULL,
                    effectiveness REAL NOT NULL,
                    cost REAL NOT NULL,
                    area_treated REAL NOT NULL,
                    pest_reduction REAL,
                    disease_reduction REAL,
                    yield_increase REAL
                )
            ''')

            # Create sensor_data table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sensor_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    soil_moisture REAL NOT NULL,
                    soil_temperature REAL NOT NULL,
                    ph_level REAL NOT NULL,
                    electrical_conductivity REAL NOT NULL,
                    nitrogen_level REAL NOT NULL,
                    phosphorus_level REAL NOT NULL,
                    potassium_level REAL NOT NULL
                )
            ''')

            # Create pest_incidents table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS pest_incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    pest_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    affected_area REAL NOT NULL,
                    detection_method TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    treatment_applied TEXT,
                    status TEXT NOT NULL
                )
            ''')

            # Create weather_correlation table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS weather_correlation (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    temperature REAL NOT NULL,
                    rainfall REAL NOT NULL,
                    humidity REAL NOT NULL,
                    yield REAL NOT NULL
                )
            ''')

            # Create users table for authentication
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                )
            ''')

            # Create sessions table for session management with expiration support
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    token TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')

            # Create user_profiles table for additional user data
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER UNIQUE NOT NULL,
                    full_name TEXT,
                    field_location TEXT,
                    latitude REAL,
                    longitude REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')

            # Add latitude and longitude columns if they don't exist (for existing databases)
            try:
                cursor.execute('ALTER TABLE user_profiles ADD COLUMN latitude REAL')
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                cursor.execute('ALTER TABLE user_profiles ADD COLUMN longitude REAL')
            except sqlite3.OperationalError: # This was missing
                pass  # Column already exists
            try:
                cursor.execute("ALTER TABLE sessions ADD COLUMN expires_at TEXT")
            except sqlite3.OperationalError:
                pass # Column already exists
            try:
                pass # No longer dropping expires_at, it's required
            except: pass

            self.connection.commit()

    def save_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = "append", index: bool = False):
        # Pandas uses the given connection; guard with lock to serialize writes
        with self._lock:
            df.to_sql(table_name, self.connection, if_exists=if_exists, index=index)

    def close(self):
        """Close the database connection"""
        with self._lock:
            if self.connection:
                self.connection.close()

    def hash_password(self, password):
        """Hash a password using bcrypt"""
        return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

    def verify_password(self, password, hashed):
        """Verify a password against its hash"""
        return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))

    def register_user(self, username, password, email, role='user'):
        """Register a new user"""
        hashed = self.hash_password(password)
        created_at = datetime.now().isoformat()
        sql = 'INSERT INTO users (username, password_hash, email, role, created_at) VALUES (?, ?, ?, ?, ?)'
        try:
            self.execute(sql, (username, hashed, email, role, created_at))
            return True
        except sqlite3.IntegrityError:
            return False  # Username or email already exists

    def authenticate_user(self, username, password):
        """Authenticate a user"""
        sql = 'SELECT id, password_hash, role FROM users WHERE username = ?'
        user_row = self.query_one(sql, (username,))
        if user_row and self.verify_password(password, user_row['password_hash']):
            return {'authenticated': True, 'role': user_row['role'], 'user_id': user_row['id']}
        return {'authenticated': False}

    def generate_token(self, length=32):
        """Generate a secure random token"""
        return secrets.token_hex(length)

    def create_session(self, user_id, duration_hours=24):
        """Create a new session for a user with expiration"""
        token = self.generate_token()
        created_at = datetime.now()
        expires_at = created_at + timedelta(hours=duration_hours)
        sql = 'INSERT INTO sessions (user_id, token, created_at, expires_at) VALUES (?, ?, ?, ?)'
        self.execute(sql, (user_id, token, created_at.isoformat(), expires_at.isoformat()))
        return token

    def verify_session(self, token):
        """Verify if a session token is valid and not expired"""
        if not token:
            return {'valid': False}
        
        sql = 'SELECT user_id, expires_at FROM sessions WHERE token = ?'
        session_row = self.query_one(sql, (token,))
        if session_row:
            if not session_row['expires_at']:
                self.logout(token)
                return {'valid': False}
            expires_at = datetime.fromisoformat(session_row['expires_at'])
            if datetime.now() < expires_at:
                return {'valid': True, 'user_id': session_row['user_id']}
            else:
                # Session expired, clean it up
                self.logout(token)
        return {'valid': False}

    def logout(self, token):
        """Invalidate a session token"""
        sql = 'DELETE FROM sessions WHERE token = ?'
        self.execute(sql, (token,))
    def get_user_profile(self, user_id):
        """Get user profile data"""
        sql = 'SELECT full_name, field_location, latitude, longitude FROM user_profiles WHERE user_id = ?'
        profile_row = self.query_one(sql, (user_id,))
        if profile_row:
            return dict(profile_row)
        return None

    def cleanup_expired_sessions(self):
        """Remove all expired sessions from the database"""
        now = datetime.now().isoformat()
        sql = 'DELETE FROM sessions WHERE expires_at < ?'
        self.execute(sql, (now,))
        return True

    def create_or_update_user_profile(self, user_id, full_name=None, field_location=None, latitude=None, longitude=None):
        """Create or update user profile"""
        now = datetime.now().isoformat()
        # Check if profile exists
        exists = self.query_one('SELECT id FROM user_profiles WHERE user_id = ?', (user_id,))
        if exists:
            # Update
            sql = 'UPDATE user_profiles SET full_name = ?, field_location = ?, latitude = ?, longitude = ?, updated_at = ? WHERE user_id = ?'
            self.execute(sql, (full_name, field_location, latitude, longitude, now, user_id))
        else:
            # Create
            sql = 'INSERT INTO user_profiles (user_id, full_name, field_location, latitude, longitude, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)'
            self.execute(sql, (user_id, full_name, field_location, latitude, longitude, now, now))
        return True

    def get_recommendations(self):
        """Get AI-powered recommendations (currently sample data)"""
        return [
            {
                'action': 'Reduce irrigation by 10%',
                'completed': True,
                'priority': 'medium',
                'details': 'Completed Oct 20 - Soil moisture optimal'
            },
            {
                'action': 'Apply nitrogen mix',
                'completed': True,
                'priority': 'medium',
                'details': 'Completed Oct 25 - Growth response positive'
            },
            {
                'action': 'Apply Buprofezin insecticide',
                'completed': False,
                'priority': 'critical',
                'details': 'NEW - Critical pest pressure detected'
            },
            {
                'action': 'Inspect for beneficial insects in 7 days',
                'completed': False,
                'priority': 'medium',
                'details': 'NEW - Monitor biological control effectiveness'
            }
        ]

    def get_field_stats(self):
        """Get current field statistics (currently sample data)"""
        return {
            'soil_moisture': 45,
            'ph_level': 6.2,
            'ndvi': 0.72,
            'days_to_harvest': 45
        }