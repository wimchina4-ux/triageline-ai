"""SQLite persistence layer for TriageLine AI.

Manages calls, conversation transcripts (messages), clinic calendar slots,
booked appointments, and critical ER escalations using stdlib sqlite3 with
thread-safe WAL journaling and automatic schema + mock-slot initialization.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

_DB_LOCK = threading.RLock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_db_path() -> str:
    return os.getenv("SQLITE_DB_PATH", "triageline.db")


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    parent_dir = os.path.dirname(os.path.abspath(db_path))
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    """Create tables if missing and seed realistic clinic slots once."""
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calls (
                    call_sid TEXT PRIMARY KEY,
                    caller_number TEXT,
                    patient_name TEXT,
                    urgency_level TEXT NOT NULL DEFAULT 'PENDING',
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    summary TEXT,
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    ended_at TEXT
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tool_name TEXT,
                    interrupted INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (call_sid) REFERENCES calls (call_sid) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS clinic_slots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slot_time TEXT UNIQUE NOT NULL,
                    display_time TEXT NOT NULL,
                    urgency_type TEXT NOT NULL,
                    provider_name TEXT NOT NULL,
                    is_booked INTEGER NOT NULL DEFAULT 0,
                    booked_call_sid TEXT
                );

                CREATE TABLE IF NOT EXISTS appointments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT,
                    patient_name TEXT NOT NULL,
                    callback_number TEXT NOT NULL,
                    symptom_summary TEXT NOT NULL,
                    slot_time TEXT NOT NULL,
                    display_time TEXT NOT NULL,
                    provider_name TEXT NOT NULL,
                    urgency_level TEXT NOT NULL,
                    sms_patient_status TEXT NOT NULL DEFAULT 'pending',
                    sms_clinic_status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS er_escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT,
                    patient_name TEXT,
                    callback_number TEXT,
                    reason TEXT NOT NULL,
                    directive TEXT NOT NULL,
                    sms_clinic_status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_call_sid
                    ON messages (call_sid, id);
                CREATE INDEX IF NOT EXISTS idx_slots_urgency_booked
                    ON clinic_slots (urgency_type, is_booked, slot_time);
                """
            )

            existing = conn.execute("SELECT COUNT(*) FROM clinic_slots").fetchone()[0]
            if existing == 0:
                _seed_clinic_slots(conn)

            conn.commit()
        finally:
            conn.close()


def _seed_clinic_slots(conn: sqlite3.Connection) -> None:
    """Seed realistic urgent and routine dental clinic slots relative to today."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)

    seed_definitions = [
        # URGENT: same-day & next-morning emergency slots
        (0, 14, 0, "URGENT", "Dr. Maya Patel"),
        (0, 15, 30, "URGENT", "Dr. Maya Patel"),
        (0, 17, 0, "URGENT", "Dr. Liam O'Connor"),
        (1, 8, 30, "URGENT", "Dr. Maya Patel"),
        (1, 9, 45, "URGENT", "Dr. Liam O'Connor"),
        # ROUTINE: standard upcoming appointments
        (2, 10, 0, "ROUTINE", "Dr. Priya Nair"),
        (2, 13, 30, "ROUTINE", "Dr. Liam O'Connor"),
        (3, 9, 0, "ROUTINE", "Dr. Priya Nair"),
        (3, 11, 15, "ROUTINE", "Dr. Elena Rostova"),
        (4, 14, 0, "ROUTINE", "Dr. Elena Rostova"),
        (5, 10, 30, "ROUTINE", "Dr. Priya Nair"),
    ]

    rows = []
    for day_offset, hour, minute, urgency_type, provider in seed_definitions:
        dt = today + timedelta(days=day_offset, hours=hour, minutes=minute)
        slot_time = dt.strftime("%Y-%m-%dT%H:%M")
        if day_offset == 0:
            day_label = "Today"
        elif day_offset == 1:
            day_label = "Tomorrow"
        else:
            day_label = dt.strftime("%A, %b %d")
        display_time = f"{day_label} at {dt.strftime('%-I:%M %p') if os.name != 'nt' else dt.strftime('%I:%M %p').lstrip('0')}"
        rows.append((slot_time, display_time, urgency_type, provider, 0, None))

    conn.executemany(
        """
        INSERT OR IGNORE INTO clinic_slots
            (slot_time, display_time, urgency_type, provider_name, is_booked, booked_call_sid)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def upsert_call(
    call_sid: str,
    caller_number: Optional[str] = None,
    status: str = "ACTIVE",
    urgency_level: Optional[str] = None,
) -> Dict[str, Any]:
    now = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute("SELECT * FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO calls
                        (call_sid, caller_number, urgency_level, status, started_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        call_sid,
                        caller_number or "Unknown",
                        urgency_level or "PENDING",
                        status,
                        now,
                        now,
                    ),
                )
            else:
                new_caller = caller_number or row["caller_number"]
                new_urgency = urgency_level or row["urgency_level"]
                conn.execute(
                    """
                    UPDATE calls
                    SET caller_number = ?, urgency_level = ?, status = ?, updated_at = ?
                    WHERE call_sid = ?
                    """,
                    (new_caller, new_urgency, status, now, call_sid),
                )
            conn.commit()
            updated = conn.execute("SELECT * FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            return dict(updated)
        finally:
            conn.close()


def update_call_metadata(
    call_sid: str,
    urgency_level: Optional[str] = None,
    status: Optional[str] = None,
    summary: Optional[str] = None,
    patient_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    now = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute("SELECT * FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            if row is None:
                return None

            # Never downgrade a CRITICAL call to URGENT/ROUTINE
            current_urgency = row["urgency_level"]
            if urgency_level is None:
                new_urgency = current_urgency
            elif current_urgency == "CRITICAL":
                new_urgency = "CRITICAL"
            else:
                new_urgency = urgency_level

            conn.execute(
                """
                UPDATE calls
                SET urgency_level = ?,
                    status = ?,
                    summary = ?,
                    patient_name = ?,
                    updated_at = ?
                WHERE call_sid = ?
                """,
                (
                    new_urgency,
                    status or row["status"],
                    summary if summary is not None else row["summary"],
                    patient_name if patient_name is not None else row["patient_name"],
                    now,
                    call_sid,
                ),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            return dict(updated)
        finally:
            conn.close()


def complete_call(call_sid: str) -> None:
    now = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE calls
                SET status = CASE WHEN status = 'ACTIVE' THEN 'COMPLETED' ELSE status END,
                    ended_at = ?,
                    updated_at = ?
                WHERE call_sid = ?
                """,
                (now, now, call_sid),
            )
            conn.commit()
        finally:
            conn.close()


def add_message(
    call_sid: str,
    role: str,
    content: str,
    tool_name: Optional[str] = None,
    interrupted: bool = False,
) -> Dict[str, Any]:
    now = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            # Ensure parent call exists for referential integrity
            exists = conn.execute("SELECT 1 FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            if not exists:
                conn.execute(
                    """
                    INSERT INTO calls (call_sid, caller_number, urgency_level, status, started_at, updated_at)
                    VALUES (?, 'Unknown', 'PENDING', 'ACTIVE', ?, ?)
                    """,
                    (call_sid, now, now),
                )
            cursor = conn.execute(
                """
                INSERT INTO messages (call_sid, role, content, tool_name, interrupted, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (call_sid, role, content, tool_name, int(interrupted), now),
            )
            conn.execute("UPDATE calls SET updated_at = ? WHERE call_sid = ?", (now, call_sid))
            conn.commit()
            return {
                "id": cursor.lastrowid,
                "call_sid": call_sid,
                "role": role,
                "content": content,
                "tool_name": tool_name,
                "interrupted": bool(interrupted),
                "created_at": now,
            }
        finally:
            conn.close()


def truncate_last_assistant_message(call_sid: str, spoken_text: str) -> None:
    """Record what was actually spoken before a caller interrupt event."""
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                """
                SELECT id FROM messages
                WHERE call_sid = ? AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (call_sid,),
            ).fetchone()
            cleaned = (spoken_text or "").strip()
            if row:
                conn.execute(
                    "UPDATE messages SET content = ?, interrupted = 1 WHERE id = ?",
                    (cleaned or "[interrupted]", row["id"]),
                )
            elif cleaned:
                conn.execute(
                    """
                    INSERT INTO messages (call_sid, role, content, interrupted, created_at)
                    VALUES (?, 'assistant', ?, 1, ?)
                    """,
                    (call_sid, cleaned, _utc_now_iso()),
                )
            conn.commit()
        finally:
            conn.close()


def get_available_slots(urgency_level: str) -> List[Dict[str, Any]]:
    normalized = urgency_level.strip().upper()
    if normalized == "CRITICAL":
        return []
    with _DB_LOCK:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT id, slot_time, display_time, urgency_type, provider_name
                FROM clinic_slots
                WHERE urgency_type = ? AND is_booked = 0
                ORDER BY slot_time ASC
                """,
                (normalized,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def reserve_slot_and_create_appointment(
    patient_name: str,
    callback_number: str,
    symptom_summary: str,
    slot_time: str,
    urgency_level: str,
    call_sid: Optional[str] = None,
    sms_patient_status: str = "pending",
    sms_clinic_status: str = "pending",
) -> Dict[str, Any]:
    """Atomically reserve an available clinic slot and insert the appointment."""
    normalized_urgency = urgency_level.strip().upper()
    now = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            slot = conn.execute(
                "SELECT * FROM clinic_slots WHERE slot_time = ?",
                (slot_time.strip(),),
            ).fetchone()

            if slot is None:
                # Try fuzzy match on display_time in case LLM passes display text
                slot = conn.execute(
                    "SELECT * FROM clinic_slots WHERE LOWER(display_time) = LOWER(?)",
                    (slot_time.strip(),),
                ).fetchone()

            if slot is None:
                raise ValueError(
                    f"Slot '{slot_time}' was not found. Call check_available_slots first to get valid slot_time values."
                )

            if slot["is_booked"]:
                raise ValueError(
                    f"Slot '{slot['display_time']}' is already booked. Please choose another available slot."
                )

            conn.execute(
                "UPDATE clinic_slots SET is_booked = 1, booked_call_sid = ? WHERE id = ?",
                (call_sid, slot["id"]),
            )
            cursor = conn.execute(
                """
                INSERT INTO appointments (
                    call_sid, patient_name, callback_number, symptom_summary,
                    slot_time, display_time, provider_name, urgency_level,
                    sms_patient_status, sms_clinic_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_sid,
                    patient_name.strip(),
                    callback_number.strip(),
                    symptom_summary.strip(),
                    slot["slot_time"],
                    slot["display_time"],
                    slot["provider_name"],
                    normalized_urgency,
                    sms_patient_status,
                    sms_clinic_status,
                    now,
                ),
            )
            if call_sid:
                conn.execute(
                    """
                    UPDATE calls
                    SET urgency_level = CASE WHEN urgency_level = 'CRITICAL' THEN 'CRITICAL' ELSE ? END,
                        patient_name = ?,
                        summary = ?,
                        status = 'BOOKED',
                        updated_at = ?
                    WHERE call_sid = ?
                    """,
                    (normalized_urgency, patient_name.strip(), symptom_summary.strip(), now, call_sid),
                )
            conn.commit()
            return {
                "appointment_id": cursor.lastrowid,
                "call_sid": call_sid,
                "patient_name": patient_name.strip(),
                "callback_number": callback_number.strip(),
                "symptom_summary": symptom_summary.strip(),
                "slot_time": slot["slot_time"],
                "display_time": slot["display_time"],
                "provider_name": slot["provider_name"],
                "urgency_level": normalized_urgency,
                "sms_patient_status": sms_patient_status,
                "sms_clinic_status": sms_clinic_status,
                "created_at": now,
            }
        finally:
            conn.close()


def update_appointment_sms_statuses(
    appointment_id: int, sms_patient_status: str, sms_clinic_status: str
) -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE appointments
                SET sms_patient_status = ?, sms_clinic_status = ?
                WHERE id = ?
                """,
                (sms_patient_status, sms_clinic_status, appointment_id),
            )
            conn.commit()
        finally:
            conn.close()


def create_er_escalation(
    reason: str,
    directive: str,
    call_sid: Optional[str] = None,
    callback_number: Optional[str] = None,
    patient_name: Optional[str] = None,
    sms_clinic_status: str = "pending",
) -> Dict[str, Any]:
    now = _utc_now_iso()
    with _DB_LOCK:
        conn = _connect()
        try:
            cursor = conn.execute(
                """
                INSERT INTO er_escalations (
                    call_sid, patient_name, callback_number, reason, directive, sms_clinic_status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_sid,
                    patient_name.strip() if patient_name else None,
                    callback_number.strip() if callback_number else None,
                    reason.strip(),
                    directive.strip(),
                    sms_clinic_status,
                    now,
                ),
            )
            if call_sid:
                conn.execute(
                    """
                    UPDATE calls
                    SET urgency_level = 'CRITICAL',
                        status = 'ESCALATED_ER',
                        summary = ?,
                        patient_name = COALESCE(?, patient_name),
                        updated_at = ?
                    WHERE call_sid = ?
                    """,
                    (reason.strip(), patient_name.strip() if patient_name else None, now, call_sid),
                )
            conn.commit()
            return {
                "escalation_id": cursor.lastrowid,
                "call_sid": call_sid,
                "patient_name": patient_name,
                "callback_number": callback_number,
                "reason": reason.strip(),
                "directive": directive.strip(),
                "sms_clinic_status": sms_clinic_status,
                "created_at": now,
            }
        finally:
            conn.close()


def update_escalation_sms_status(escalation_id: int, sms_clinic_status: str) -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE er_escalations SET sms_clinic_status = ? WHERE id = ?",
                (sms_clinic_status, escalation_id),
            )
            conn.commit()
        finally:
            conn.close()


def get_dashboard_state(limit_calls: int = 25) -> Dict[str, Any]:
    """Return full real-time state snapshot for GET /api/state and WS /ws/dashboard."""
    with _DB_LOCK:
        conn = _connect()
        try:
            call_rows = conn.execute(
                "SELECT * FROM calls ORDER BY updated_at DESC LIMIT ?",
                (limit_calls,),
            ).fetchall()

            calls: List[Dict[str, Any]] = []
            for row in call_rows:
                call_dict = dict(row)
                msg_rows = conn.execute(
                    """
                    SELECT id, role, content, tool_name, interrupted, created_at
                    FROM messages
                    WHERE call_sid = ?
                    ORDER BY id ASC
                    """,
                    (row["call_sid"],),
                ).fetchall()
                call_dict["messages"] = [
                    {**dict(m), "interrupted": bool(m["interrupted"])} for m in msg_rows
                ]
                calls.append(call_dict)

            appointments = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM appointments ORDER BY id DESC LIMIT 50"
                ).fetchall()
            ]

            er_escalations = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM er_escalations ORDER BY id DESC LIMIT 50"
                ).fetchall()
            ]

            slots = [
                {**dict(r), "is_booked": bool(r["is_booked"])}
                for r in conn.execute(
                    "SELECT * FROM clinic_slots ORDER BY slot_time ASC"
                ).fetchall()
            ]

            total_calls = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
            critical_count = conn.execute(
                "SELECT COUNT(*) FROM er_escalations"
            ).fetchone()[0]
            urgent_count = conn.execute(
                "SELECT COUNT(*) FROM appointments WHERE urgency_level = 'URGENT'"
            ).fetchone()[0]
            routine_count = conn.execute(
                "SELECT COUNT(*) FROM appointments WHERE urgency_level = 'ROUTINE'"
            ).fetchone()[0]

            available_urgent = sum(
                1 for s in slots if s["urgency_type"] == "URGENT" and not s["is_booked"]
            )
            available_routine = sum(
                1 for s in slots if s["urgency_type"] == "ROUTINE" and not s["is_booked"]
            )

            return {
                "stats": {
                    "total_calls": total_calls,
                    "critical_er_escalations": critical_count,
                    "urgent_same_day": urgent_count,
                    "routine_booked": routine_count,
                    "available_urgent_slots": available_urgent,
                    "available_routine_slots": available_routine,
                },
                "calls": calls,
                "appointments": appointments,
                "er_escalations": er_escalations,
                "slots": slots,
                "generated_at": _utc_now_iso(),
            }
        finally:
            conn.close()
