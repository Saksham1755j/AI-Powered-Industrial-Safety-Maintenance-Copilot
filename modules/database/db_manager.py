"""
Database Manager for SQLite Incident Persistence
"""

import sqlite3
import os
import datetime
from typing import List, Dict, Any, Optional
from config.settings import DATABASE_PATH
from modules.database.models import Incident

class DatabaseManager:
    def __init__(self, db_path: str = DATABASE_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    incident_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    category TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    violation_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    evidence_path TEXT,
                    description TEXT NOT NULL,
                    preventive_action TEXT NOT NULL,
                    status TEXT DEFAULT 'OPEN',
                    location_zone TEXT DEFAULT 'Main Floor',
                    worker_id TEXT DEFAULT 'WORKER-01'
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON incidents(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_severity ON incidents(severity)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_category ON incidents(category)")
            conn.commit()
        finally:
            conn.close()

    def insert_incident(self, incident: Incident) -> bool:
        """Inserts a new incident into SQLite."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO incidents (
                    incident_id, timestamp, category, severity, violation_type,
                    confidence, evidence_path, description, preventive_action,
                    status, location_zone, worker_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                incident.incident_id,
                incident.timestamp,
                incident.category,
                incident.severity,
                incident.violation_type,
                round(float(incident.confidence), 4),
                incident.evidence_path,
                incident.description,
                incident.preventive_action,
                incident.status,
                incident.location_zone,
                incident.worker_id
            ))
            conn.commit()
            return True
        except Exception as e:
            print(f"Error inserting incident {incident.incident_id}: {e}")
            return False
        finally:
            conn.close()

    def get_all_incidents(self) -> List[Dict[str, Any]]:
        """Retrieves all incidents sorted by timestamp descending."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM incidents ORDER BY timestamp DESC")
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def filter_incidents(
        self,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        search_query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Filters incidents with dynamic SQL conditions."""
        query = "SELECT * FROM incidents WHERE 1=1"
        params = []

        if severity and severity != "ALL":
            query += " AND severity = ?"
            params.append(severity)

        if category and category != "ALL":
            query += " AND category = ?"
            params.append(category)

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        if search_query:
            query += " AND (description LIKE ? OR violation_type LIKE ? OR worker_id LIKE ? OR incident_id LIKE ?)"
            wildcard = f"%{search_query}%"
            params.extend([wildcard, wildcard, wildcard, wildcard])

        query += " ORDER BY timestamp DESC"

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_statistics(self) -> Dict[str, Any]:
        """Calculates aggregated metrics for SCADA overview dashboard."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # Total count
            cursor.execute("SELECT COUNT(*) FROM incidents")
            total_incidents = cursor.fetchone()[0]

            # Critical count
            cursor.execute("SELECT COUNT(*) FROM incidents WHERE severity = 'CRITICAL'")
            critical_incidents = cursor.fetchone()[0]

            # Severity distribution
            cursor.execute("SELECT severity, COUNT(*) FROM incidents GROUP BY severity")
            severity_counts = {row[0]: row[1] for row in cursor.fetchall()}

            # Category distribution
            cursor.execute("SELECT category, COUNT(*) FROM incidents GROUP BY category")
            category_counts = {row[0]: row[1] for row in cursor.fetchall()}

            # Daily trend (last 14 days)
            cursor.execute("""
                SELECT substr(timestamp, 1, 10) as day, COUNT(*)
                FROM incidents
                GROUP BY day
                ORDER BY day DESC
                LIMIT 14
            """)
            daily_trend = {row[0]: row[1] for row in cursor.fetchall()}

            return {
                "total_incidents": total_incidents,
                "critical_incidents": critical_incidents,
                "severity_counts": severity_counts,
                "category_counts": category_counts,
                "daily_trend": daily_trend
            }
        finally:
            conn.close()

    def update_incident_status(self, incident_id: str, new_status: str) -> bool:
        """Updates the operational status of an incident."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("UPDATE incidents SET status = ? WHERE incident_id = ?", (new_status, incident_id))
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def clear_all(self):
        """Clears all records for testing."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM incidents")
            conn.commit()
        finally:
            conn.close()
