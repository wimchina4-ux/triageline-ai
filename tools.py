"""TriageLine AI tool definitions and execution handlers.

Provides OpenAI function-calling schemas and concrete implementations for:
1. check_available_slots(urgency_level)
2. book_appointment(patient_name, callback_number, symptom_summary, slot_time, urgency_level)
3. flag_er_escalation(reason, call_sid=None, callback_number=None, patient_name=None)

Includes graceful dry-run logging when Twilio SMS credentials are not configured
so local demos and tests run cleanly without crashing.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional

from twilio.base.exceptions import TwilioRestException
from twilio.rest import Client

import db

logger = logging.getLogger("triageline.tools")

ER_DIRECTIVE_TEXT = (
    "These symptoms require immediate emergency medical attention. "
    "Please hang up and call 911 or go to the nearest emergency room right away. "
    "Do not wait for a dental office callback."
)


def _is_real_config_value(value: Optional[str]) -> bool:
    if not value:
        return False
    lowered = value.strip().lower()
    if not lowered:
        return False
    placeholder_tokens = ("xxxx", "your_", "your-", "placeholder", "example")
    return not any(token in lowered for token in placeholder_tokens)


def twilio_is_configured() -> bool:
    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_PHONE_NUMBER")
    return (
        _is_real_config_value(sid)
        and _is_real_config_value(token)
        and _is_real_config_value(from_number)
    )


def _normalize_phone(number: str) -> str:
    cleaned = re.sub(r"[^\d+]", "", (number or "").strip())
    if cleaned.startswith("+"):
        return cleaned
    digits = re.sub(r"\D", "", cleaned)
    if len(digits) == 10:
        return f"+1{digits}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    return cleaned or number


def send_twilio_sms(to_number: Optional[str], body: str) -> Dict[str, Any]:
    """Send an SMS via Twilio REST API, falling back to safe dry-run logging."""
    if not to_number or not _is_real_config_value(to_number):
        logger.info("[SMS DRY-RUN] Missing/placeholder recipient. Body: %s", body)
        return {"sent": False, "status": "dry_run_no_recipient", "to": to_number or ""}

    normalized_to = _normalize_phone(to_number)
    if not twilio_is_configured():
        logger.info("[SMS DRY-RUN] To=%s | Body=%s", normalized_to, body)
        return {"sent": False, "status": "dry_run", "to": normalized_to}

    try:
        client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
        msg = client.messages.create(
            body=body,
            from_=os.getenv("TWILIO_PHONE_NUMBER"),
            to=normalized_to,
        )
        logger.info("[SMS SENT] SID=%s To=%s Status=%s", msg.sid, normalized_to, msg.status)
        return {"sent": True, "status": msg.status or "sent", "sid": msg.sid, "to": normalized_to}
    except TwilioRestException as exc:
        logger.error("[SMS ERROR] Twilio API failed for %s: %s", normalized_to, exc)
        return {"sent": False, "status": f"error: {exc.code}", "to": normalized_to}
    except Exception as exc:
        logger.error("[SMS ERROR] Unexpected error sending SMS to %s: %s", normalized_to, exc)
        return {"sent": False, "status": "error", "to": normalized_to}


def check_available_slots(urgency_level: str, call_sid: Optional[str] = None) -> Dict[str, Any]:
    """Return clinic appointment slots filtered by triaged urgency level."""
    normalized = (urgency_level or "").strip().upper()
    if normalized not in {"CRITICAL", "URGENT", "ROUTINE"}:
        return {
            "ok": False,
            "error": "urgency_level must be one of CRITICAL, URGENT, or ROUTINE.",
            "slots": [],
        }

    if call_sid:
        db.update_call_metadata(call_sid, urgency_level=normalized)

    if normalized == "CRITICAL":
        return {
            "ok": True,
            "urgency_level": "CRITICAL",
            "slots": [],
            "directive": ER_DIRECTIVE_TEXT,
            "message": (
                "No dental clinic slots are appropriate for CRITICAL red-flag symptoms. "
                "Call flag_er_escalation immediately and direct the caller to call 911 or visit the ER."
            ),
        }

    slots = db.get_available_slots(normalized)
    return {
        "ok": True,
        "urgency_level": normalized,
        "slot_count": len(slots),
        "slots": slots,
        "message": (
            f"Found {len(slots)} open {normalized} slot(s)."
            if slots
            else f"No {normalized} slots are currently open; take the caller's details for a priority callback."
        ),
    }


def book_appointment(
    patient_name: str,
    callback_number: str,
    symptom_summary: str,
    slot_time: str,
    urgency_level: str,
    call_sid: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate inputs, reserve a clinic slot in SQLite, and send patient + clinic SMS."""
    clinic_name = os.getenv("CLINIC_NAME", "Harbourview Dental Clinic")
    clinic_alert_phone = os.getenv("CLINIC_ALERT_PHONE_NUMBER")

    if not patient_name or not patient_name.strip():
        return {"ok": False, "error": "patient_name is required."}
    if not callback_number or not callback_number.strip():
        return {"ok": False, "error": "callback_number is required."}
    if not symptom_summary or not symptom_summary.strip():
        return {"ok": False, "error": "symptom_summary is required."}
    if not slot_time or not slot_time.strip():
        return {"ok": False, "error": "slot_time is required."}

    normalized_urgency = (urgency_level or "").strip().upper()
    if normalized_urgency == "CRITICAL":
        return {
            "ok": False,
            "error": (
                "Cannot book a clinic appointment for CRITICAL red-flag symptoms. "
                "Call flag_er_escalation instead and advise 911 / ER immediately."
            ),
        }
    if normalized_urgency not in {"URGENT", "ROUTINE"}:
        return {"ok": False, "error": "urgency_level must be URGENT or ROUTINE."}

    try:
        appointment = db.reserve_slot_and_create_appointment(
            patient_name=patient_name,
            callback_number=_normalize_phone(callback_number),
            symptom_summary=symptom_summary,
            slot_time=slot_time,
            urgency_level=normalized_urgency,
            call_sid=call_sid,
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    patient_sms_body = (
        f"{clinic_name} Confirmation: Hi {appointment['patient_name']}, your "
        f"{normalized_urgency} appointment is confirmed for {appointment['display_time']} "
        f"with {appointment['provider_name']}. If symptoms worsen, swelling spreads, or "
        f"breathing becomes difficult, call 911 immediately."
    )
    clinic_sms_body = (
        f"[TriageLine {normalized_urgency}] New Booking\n"
        f"Patient: {appointment['patient_name']}\n"
        f"Callback: {appointment['callback_number']}\n"
        f"Slot: {appointment['display_time']} ({appointment['provider_name']})\n"
        f"Symptoms: {appointment['symptom_summary']}"
    )

    patient_sms = send_twilio_sms(appointment["callback_number"], patient_sms_body)
    clinic_sms = send_twilio_sms(clinic_alert_phone, clinic_sms_body)

    db.update_appointment_sms_statuses(
        appointment["appointment_id"],
        sms_patient_status=patient_sms["status"],
        sms_clinic_status=clinic_sms["status"],
    )
    appointment["sms_patient_status"] = patient_sms["status"]
    appointment["sms_clinic_status"] = clinic_sms["status"]

    return {
        "ok": True,
        "appointment": appointment,
        "sms_patient": patient_sms,
        "sms_clinic": clinic_sms,
        "message": (
            f"Confirmed {normalized_urgency} appointment for {appointment['patient_name']} on "
            f"{appointment['display_time']} with {appointment['provider_name']}."
        ),
    }


def flag_er_escalation(
    reason: str,
    call_sid: Optional[str] = None,
    callback_number: Optional[str] = None,
    patient_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Log a CRITICAL ER escalation in SQLite, alert clinic via SMS, and return 911 directive."""
    if not reason or not reason.strip():
        return {"ok": False, "error": "reason is required."}

    normalized_callback = _normalize_phone(callback_number) if callback_number else None
    escalation = db.create_er_escalation(
        reason=reason,
        directive=ER_DIRECTIVE_TEXT,
        call_sid=call_sid,
        callback_number=normalized_callback,
        patient_name=patient_name,
    )

    clinic_alert_phone = os.getenv("CLINIC_ALERT_PHONE_NUMBER")
    alert_sms_body = (
        f"[CRITICAL ER ESCALATION] TriageLine AI\n"
        f"Reason: {escalation['reason']}\n"
        f"Patient: {patient_name or 'Unknown'}\n"
        f"Callback: {normalized_callback or 'Unknown'}\n"
        f"Call SID: {call_sid or 'N/A'}\n"
        f"Action: Caller instructed to hang up and call 911 / go to nearest ER."
    )
    clinic_sms = send_twilio_sms(clinic_alert_phone, alert_sms_body)
    db.update_escalation_sms_status(escalation["escalation_id"], clinic_sms["status"])
    escalation["sms_clinic_status"] = clinic_sms["status"]

    return {
        "ok": True,
        "urgency_level": "CRITICAL",
        "escalation": escalation,
        "directive": ER_DIRECTIVE_TEXT,
        "sms_clinic": clinic_sms,
        "message": (
            "CRITICAL escalation logged and clinic alerted. "
            "Speak the ER/911 directive immediately in a calm, clear voice."
        ),
    }


OPENAI_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "check_available_slots",
            "description": (
                "Check available dental clinic appointment slots filtered by triaged urgency level. "
                "Use URGENT for same-day/next-morning dental emergencies (e.g., knocked-out tooth, "
                "severe throbbing pain) and ROUTINE for standard non-urgent issues (e.g., lost filling, "
                "chipped tooth without pain, cleaning). CRITICAL returns no clinic slots."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "urgency_level": {
                        "type": "string",
                        "enum": ["CRITICAL", "URGENT", "ROUTINE"],
                        "description": "The triaged clinical urgency classification.",
                    }
                },
                "required": ["urgency_level"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": (
                "Book an available clinic appointment slot in the database and send SMS confirmation "
                "to the caller plus a structured intake summary to the clinic alert line. "
                "Never use for CRITICAL red-flag symptoms."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_name": {
                        "type": "string",
                        "description": "Full name of the patient.",
                    },
                    "callback_number": {
                        "type": "string",
                        "description": "Confirmed callback phone number for SMS confirmation.",
                    },
                    "symptom_summary": {
                        "type": "string",
                        "description": "Concise clinical summary of reported symptoms and duration.",
                    },
                    "slot_time": {
                        "type": "string",
                        "description": "Exact slot_time ISO string returned by check_available_slots (e.g., 2026-12-17T14:00).",
                    },
                    "urgency_level": {
                        "type": "string",
                        "enum": ["URGENT", "ROUTINE"],
                        "description": "Appointment urgency classification.",
                    },
                },
                "required": [
                    "patient_name",
                    "callback_number",
                    "symptom_summary",
                    "slot_time",
                    "urgency_level",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flag_er_escalation",
            "description": (
                "Immediately flag a CRITICAL medical/dental emergency (facial swelling spreading to "
                "the eye or neck, fever with swelling, difficulty breathing or swallowing, uncontrolled "
                "bleeding). Logs the escalation, alerts the clinic, and returns an immediate 911/ER directive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Specific red-flag symptoms triggering emergency escalation.",
                    },
                    "call_sid": {
                        "type": "string",
                        "description": "Active Twilio CallSid, if available.",
                    },
                    "callback_number": {
                        "type": "string",
                        "description": "Caller's phone number, if available.",
                    },
                    "patient_name": {
                        "type": "string",
                        "description": "Caller's name, if already collected.",
                    },
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
]


def execute_tool(
    name: str,
    arguments: Dict[str, Any],
    call_sid: Optional[str] = None,
    caller_number: Optional[str] = None,
) -> Dict[str, Any]:
    """Dispatch an LLM tool call by name with safe defaults for call context."""
    args = dict(arguments or {})
    if name == "check_available_slots":
        return check_available_slots(
            urgency_level=str(args.get("urgency_level", "")),
            call_sid=call_sid,
        )
    if name == "book_appointment":
        return book_appointment(
            patient_name=str(args.get("patient_name", "")),
            callback_number=str(args.get("callback_number") or caller_number or ""),
            symptom_summary=str(args.get("symptom_summary", "")),
            slot_time=str(args.get("slot_time", "")),
            urgency_level=str(args.get("urgency_level", "")),
            call_sid=call_sid,
        )
    if name == "flag_er_escalation":
        return flag_er_escalation(
            reason=str(args.get("reason", "")),
            call_sid=args.get("call_sid") or call_sid,
            callback_number=args.get("callback_number") or caller_number,
            patient_name=args.get("patient_name"),
        )
    return {"ok": False, "error": f"Unknown tool: {name}"}
