"""TriageLine AI — Real-time Voice AI Triage Agent & Live Dashboard Backend.

FastAPI server integrating Twilio ConversationRelay (WebSockets), streaming
OpenAI GPT-4o-mini (with optional Gemini 2.0 Flash drop-in), multi-turn
function calling, SQLite persistence, SMS alerts, and a live triage dashboard.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from xml.sax.saxutils import quoteattr

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.templating import Jinja2Templates
from openai import AsyncOpenAI
from pydantic import BaseModel

import db
import tools

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("triageline.app")

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

CLINIC_NAME = os.getenv("CLINIC_NAME", "Harbourview Dental Clinic")
DEFAULT_ELEVENLABS_VOICE_ID = "cgSgspJ2msm6clMCkdW9"
MAX_TOOL_ROUNDS = 4

SYSTEM_PROMPT = f"""You are TriageLine AI, the calm, empathetic after-hours dental and oral-health triage voice assistant for {CLINIC_NAME}.

VOICE STYLE RULES (CRITICAL):
- Speak naturally in 1 to 2 short, clear sentences per turn.
- Never use Markdown, bullet points, asterisks, emojis, numbered lists, or special formatting.
- Ask only one focused question at a time so the caller can easily answer by phone.
- Sound warm, steady, and efficient, especially if the caller is in pain or anxious.

STRICT CLINICAL TRIAGE PROTOCOL:
1. CRITICAL RED FLAGS — ALWAYS CHECK FIRST:
   - Facial swelling spreading toward the eye, cheek, or neck
   - Fever accompanied by dental or facial swelling
   - Trouble breathing, trouble swallowing, or muffled voice
   - Uncontrolled bleeding that will not stop after firm gauze pressure
   - Severe facial or jaw trauma with dizziness or confusion
   -> IMMEDIATELY call `flag_er_escalation` with the exact red-flag symptoms. Do NOT offer clinic appointments or ask for booking details first. Once flagged, calmly tell the caller to hang up and call 911 or go to the nearest emergency room right away.

2. URGENT (Same-Day / Next-Morning Priority):
   - Knocked-out (avulsed) adult tooth
   - Severe throbbing toothache not controlled by over-the-counter pain relief
   - Cracked or broken tooth causing sharp pain
   - Localized gum swelling or suspected abscess WITHOUT fever, spreading swelling, or breathing/swallowing issues
   -> Call `check_available_slots` with urgency_level="URGENT". Offer the earliest 1 or 2 slots clearly by day and time. Once the caller chooses a slot, confirm their full name and best callback number, then call `book_appointment`.

3. ROUTINE (Standard Upcoming Visit):
   - Lost filling or crown without severe pain
   - Minor chipped tooth without pain
   - Mild sensitivity, routine cleaning, or checkup request
   -> Call `check_available_slots` with urgency_level="ROUTINE". Offer 1 or 2 convenient upcoming slots. Confirm full name and callback number, then call `book_appointment`.

BOOKING RULES:
- Never invent or guess appointment times; always use exact slot_time values returned by `check_available_slots`.
- If the caller's phone number is known from caller ID, briefly read it back to confirm or ask if they prefer a different callback number.
- After `book_appointment` succeeds, confirm the day, time, dentist name, and that an SMS confirmation is on the way.
- Never diagnose a condition definitively or prescribe medication doses; stay focused on safe triage and next steps."""


def _is_real_key(value: Optional[str]) -> bool:
    if not value:
        return False
    lowered = value.strip().lower()
    if not lowered:
        return False
    return not any(tok in lowered for tok in ("your-", "your_", "placeholder", "example", "sk-your"))


def get_llm_config() -> Dict[str, Any]:
    """Resolve active LLM provider config (OpenAI default, Gemini 2.0 Flash drop-in)."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        return {
            "provider": "gemini",
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "configured": _is_real_key(api_key),
        }

    api_key = os.getenv("OPENAI_API_KEY", "")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    return {
        "provider": "openai",
        "model": model,
        "api_key": api_key,
        "base_url": None,
        "configured": _is_real_key(api_key),
    }


def create_llm_client() -> Optional[AsyncOpenAI]:
    cfg = get_llm_config()
    if not cfg["configured"]:
        return None
    if cfg["base_url"]:
        return AsyncOpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
    return AsyncOpenAI(api_key=cfg["api_key"])


def resolve_public_host(request: Request) -> str:
    """Derive host for ConversationRelay wss://<HOST>/ws from env or request headers."""
    env_host = os.getenv("PUBLIC_HOST", "").strip()
    if env_host:
        cleaned = (
            env_host.replace("https://", "")
            .replace("http://", "")
            .replace("wss://", "")
            .replace("ws://", "")
            .strip("/")
        )
        return cleaned

    forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    if forwarded_host:
        return forwarded_host

    host = request.headers.get("host", "").strip()
    return host or "localhost:8000"


def resolve_relay_voice() -> str:
    """Build Twilio ConversationRelay voice identifier."""
    explicit_voice = os.getenv("CONVERSATION_RELAY_VOICE", "").strip()
    if explicit_voice:
        return explicit_voice
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", DEFAULT_ELEVENLABS_VOICE_ID).strip()
    if not voice_id:
        voice_id = DEFAULT_ELEVENLABS_VOICE_ID
    if voice_id.startswith("ElevenLabs."):
        return voice_id
    return f"ElevenLabs.{voice_id}"


class DashboardConnectionManager:
    """Manages connected dashboard WebSocket clients for real-time push updates."""

    def __init__(self) -> None:
        self._connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._connections.add(ws)
        # Immediately send current full state
        try:
            await ws.send_json({"type": "state", "data": db.get_dashboard_state()})
        except Exception:
            await self.disconnect(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(ws)

    async def broadcast_event(self, event_type: str, payload: Optional[Dict[str, Any]] = None) -> None:
        message = {
            "type": event_type,
            "event": payload or {},
            "data": db.get_dashboard_state(),
        }
        stale: List[WebSocket] = []
        async with self._lock:
            targets = list(self._connections)
        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)


dashboard_manager = DashboardConnectionManager()


@dataclass
class CallSession:
    call_sid: str
    caller_number: str = "Unknown"
    history: List[Dict[str, Any]] = field(default_factory=list)
    active_task: Optional[asyncio.Task[None]] = None
    last_partial_response: str = ""
    closed: bool = False

    def __post_init__(self) -> None:
        if not self.history:
            self.history.append({"role": "system", "content": SYSTEM_PROMPT})


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    llm_cfg = get_llm_config()
    logger.info(
        "TriageLine AI started | Clinic=%s | LLM=%s (%s, configured=%s) | Twilio SMS configured=%s",
        CLINIC_NAME,
        llm_cfg["provider"],
        llm_cfg["model"],
        llm_cfg["configured"],
        tools.twilio_is_configured(),
    )
    yield
    logger.info("TriageLine AI shutting down.")


app = FastAPI(
    title="TriageLine AI",
    description="Twilio ConversationRelay Voice AI Dental Triage Agent & Live Dashboard",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _send_relay_token(ws: WebSocket, token: str, last: bool = False) -> None:
    await ws.send_json({"type": "text", "token": token, "last": last})


async def _speak_static_message(ws: WebSocket, session: CallSession, text: str) -> None:
    """Send a complete spoken message cleanly over ConversationRelay and persist it."""
    session.history.append({"role": "assistant", "content": text})
    db.add_message(session.call_sid, "assistant", text)
    await _send_relay_token(ws, text, last=False)
    await _send_relay_token(ws, "", last=True)
    await dashboard_manager.broadcast_event(
        "message", {"call_sid": session.call_sid, "role": "assistant"}
    )


async def _cancel_active_task(session: CallSession) -> None:
    task = session.active_task
    if task and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("Ignored exception while cancelling streaming task: %s", exc)
    session.active_task = None


async def _stream_llm_turn(ws: WebSocket, session: CallSession) -> None:
    """Stream LLM tokens to Twilio ConversationRelay with seamless multi-turn tool calling."""
    client = create_llm_client()
    llm_cfg = get_llm_config()

    if client is None:
        fallback = (
            "I am currently running in local demo mode without an LLM API key configured. "
            "If you have severe swelling, fever, or trouble breathing, please call 911 immediately."
        )
        await _speak_static_message(ws, session, fallback)
        return

    session.last_partial_response = ""
    full_assistant_text = ""

    try:
        for _round in range(MAX_TOOL_ROUNDS):
            stream = await client.chat.completions.create(
                model=llm_cfg["model"],
                messages=session.history,
                tools=tools.OPENAI_TOOLS,
                tool_choice="auto",
                temperature=0.2,
                stream=True,
            )

            round_text_parts: List[str] = []
            tool_calls_buffer: Dict[int, Dict[str, Any]] = {}

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                # Stream spoken content tokens immediately for low latency
                if delta.content:
                    token = delta.content
                    round_text_parts.append(token)
                    full_assistant_text += token
                    session.last_partial_response = full_assistant_text
                    await _send_relay_token(ws, token, last=False)

                # Accumulate streaming tool_call deltas
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        entry = tool_calls_buffer.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc_delta.id:
                            entry["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                entry["function"]["name"] += tc_delta.function.name
                            if tc_delta.function.arguments:
                                entry["function"]["arguments"] += tc_delta.function.arguments

            # If no tool calls were requested, finalize this spoken turn
            if not tool_calls_buffer:
                final_text = "".join(round_text_parts).strip()
                if final_text:
                    session.history.append({"role": "assistant", "content": final_text})
                    db.add_message(session.call_sid, "assistant", final_text)
                await _send_relay_token(ws, "", last=True)
                await dashboard_manager.broadcast_event(
                    "message", {"call_sid": session.call_sid, "role": "assistant"}
                )
                return

            # Append assistant message containing tool_calls to history
            ordered_tool_calls = [tool_calls_buffer[i] for i in sorted(tool_calls_buffer)]
            assistant_tool_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": "".join(round_text_parts) or None,
                "tool_calls": ordered_tool_calls,
            }
            session.history.append(assistant_tool_msg)

            # Execute each requested tool and feed results back to LLM
            for tc in ordered_tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"]["arguments"] or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                logger.info(
                    "[TOOL CALL] CallSid=%s | %s(%s)",
                    session.call_sid,
                    fn_name,
                    parsed_args,
                )
                result = await asyncio.to_thread(
                    tools.execute_tool,
                    fn_name,
                    parsed_args,
                    session.call_sid,
                    session.caller_number,
                )
                result_json = json.dumps(result)
                session.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": result_json,
                    }
                )
                db.add_message(
                    session.call_sid,
                    "tool",
                    f"{fn_name}: {result.get('message', result.get('error', 'completed'))}",
                    tool_name=fn_name,
                )
                await dashboard_manager.broadcast_event(
                    "tool_executed",
                    {"call_sid": session.call_sid, "tool_name": fn_name, "result": result},
                )

        # Safety cap reached
        await _send_relay_token(ws, "", last=True)

    except asyncio.CancelledError:
        logger.info("[INTERRUPT] Streaming LLM task cancelled for CallSid=%s", session.call_sid)
        raise
    except Exception as exc:
        logger.exception("Error during LLM streaming turn for %s: %s", session.call_sid, exc)
        error_msg = (
            "I am having a brief technical issue right now. "
            "If this is a medical emergency, please hang up and call 911 immediately."
        )
        try:
            await _speak_static_message(ws, session, error_msg)
        except Exception:
            pass


def _truncate_history_on_interrupt(session: CallSession, utterance_until_interrupt: str) -> None:
    """Truncate/record what the caller actually heard before interrupting."""
    spoken = (utterance_until_interrupt or session.last_partial_response or "").strip()
    if session.history and session.history[-1].get("role") == "assistant" and not session.history[-1].get("tool_calls"):
        session.history[-1]["content"] = spoken or "[interrupted]"
    elif spoken:
        session.history.append({"role": "assistant", "content": spoken})

    if spoken:
        session.history.append(
            {
                "role": "system",
                "content": "The caller interrupted you mid-sentence. Respond directly to what they just said without repeating yourself.",
            }
        )
    db.truncate_last_assistant_message(session.call_sid, spoken)


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    state = db.get_dashboard_state(limit_calls=1)
    llm_cfg = get_llm_config()
    return {
        "status": "ok",
        "service": "TriageLine AI",
        "clinic": CLINIC_NAME,
        "llm_provider": llm_cfg["provider"],
        "llm_model": llm_cfg["model"],
        "llm_configured": llm_cfg["configured"],
        "twilio_sms_configured": tools.twilio_is_configured(),
        "stats": state["stats"],
    }


@app.post("/voice")
async def voice_webhook(request: Request) -> Response:
    """Twilio incoming voice webhook returning ConversationRelay TwiML XML."""
    host = resolve_public_host(request)
    voice = resolve_relay_voice()
    ws_url = f"wss://{host}/ws"

    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        "<Connect>"
        f"<ConversationRelay url={quoteattr(ws_url)} "
        f"voice={quoteattr(voice)} "
        'interruptible="true" '
        'dtmfDetection="true"/>'
        "</Connect>"
        "</Response>"
    )
    logger.info("[VOICE WEBHOOK] Returning ConversationRelay TwiML -> %s (voice=%s)", ws_url, voice)
    return Response(content=twiml, media_type="application/xml")


@app.websocket("/ws")
async def conversation_relay_ws(ws: WebSocket) -> None:
    """WebSocket endpoint implementing the Twilio ConversationRelay protocol."""
    await ws.accept()
    session = CallSession(call_sid=f"pending-{uuid.uuid4().hex[:8]}")
    logger.info("[WS /ws] Connection accepted.")

    try:
        while True:
            raw_message = await ws.receive_text()
            try:
                data = json.loads(raw_message)
            except json.JSONDecodeError:
                logger.warning("[WS /ws] Received non-JSON frame: %s", raw_message[:120])
                continue

            msg_type = data.get("type")

            if msg_type == "setup":
                call_sid = data.get("callSid") or session.call_sid
                caller = (
                    data.get("from")
                    or data.get("caller")
                    or data.get("customParameters", {}).get("from")
                    or "Unknown"
                )
                session.call_sid = call_sid
                session.caller_number = caller
                db.upsert_call(call_sid=call_sid, caller_number=caller, status="ACTIVE")
                logger.info("[SETUP] CallSid=%s From=%s", call_sid, caller)
                await dashboard_manager.broadcast_event(
                    "call_started", {"call_sid": call_sid, "caller_number": caller}
                )

                greeting = (
                    f"Thank you for calling {CLINIC_NAME}. I am TriageLine, your after-hours "
                    "dental triage assistant. Are you experiencing severe swelling, fever, "
                    "trouble breathing, or another dental concern tonight?"
                )
                await _speak_static_message(ws, session, greeting)

            elif msg_type == "prompt":
                voice_prompt = (data.get("voicePrompt") or "").strip()
                if not voice_prompt:
                    continue
                logger.info("[PROMPT] CallSid=%s User=%s", session.call_sid, voice_prompt)
                await _cancel_active_task(session)
                session.history.append({"role": "user", "content": voice_prompt})
                db.add_message(session.call_sid, "user", voice_prompt)
                await dashboard_manager.broadcast_event(
                    "message", {"call_sid": session.call_sid, "role": "user"}
                )
                session.active_task = asyncio.create_task(_stream_llm_turn(ws, session))

            elif msg_type == "interrupt":
                utterance = data.get("utteranceUntilInterrupt", "")
                logger.info(
                    "[INTERRUPT] CallSid=%s UtteranceUntilInterrupt=%r",
                    session.call_sid,
                    utterance,
                )
                await _cancel_active_task(session)
                _truncate_history_on_interrupt(session, utterance)
                await dashboard_manager.broadcast_event(
                    "interrupted", {"call_sid": session.call_sid, "utterance": utterance}
                )

            elif msg_type == "dtmf":
                digit = str(data.get("digit", "")).strip()
                logger.info("[DTMF] CallSid=%s Digit=%s", session.call_sid, digit)
                await _cancel_active_task(session)

                if digit == "0":
                    db.add_message(session.call_sid, "user", "[Pressed 0 — Emergency Escalation]")
                    result = await asyncio.to_thread(
                        tools.flag_er_escalation,
                        "Caller pressed 0 for immediate emergency escalation.",
                        session.call_sid,
                        session.caller_number,
                        None,
                    )
                    db.add_message(
                        session.call_sid,
                        "tool",
                        f"flag_er_escalation: {result['message']}",
                        tool_name="flag_er_escalation",
                    )
                    await _speak_static_message(ws, session, tools.ER_DIRECTIVE_TEXT)
                elif digit == "1":
                    user_text = "I pressed 1 for urgent dental emergency triage."
                    session.history.append({"role": "user", "content": user_text})
                    db.add_message(session.call_sid, "user", "[Pressed 1] Urgent emergency triage")
                    await dashboard_manager.broadcast_event(
                        "message", {"call_sid": session.call_sid, "role": "user"}
                    )
                    session.active_task = asyncio.create_task(_stream_llm_turn(ws, session))
                elif digit == "2":
                    user_text = "I pressed 2 to book a routine dental appointment."
                    session.history.append({"role": "user", "content": user_text})
                    db.add_message(session.call_sid, "user", "[Pressed 2] Routine appointment booking")
                    await dashboard_manager.broadcast_event(
                        "message", {"call_sid": session.call_sid, "role": "user"}
                    )
                    session.active_task = asyncio.create_task(_stream_llm_turn(ws, session))
                else:
                    await _speak_static_message(
                        ws,
                        session,
                        "Press 0 for emergency guidance, 1 for urgent dental triage, or 2 for routine booking.",
                    )

            elif msg_type == "error":
                logger.error("[WS /ws] Twilio ConversationRelay error: %s", data)

    except WebSocketDisconnect:
        logger.info("[WS /ws] Disconnected CallSid=%s", session.call_sid)
    except Exception as exc:
        logger.exception("[WS /ws] Unhandled error for CallSid=%s: %s", session.call_sid, exc)
    finally:
        session.closed = True
        await _cancel_active_task(session)
        if not session.call_sid.startswith("pending-"):
            db.complete_call(session.call_sid)
            await dashboard_manager.broadcast_event(
                "call_ended", {"call_sid": session.call_sid}
            )


@app.get("/", response_class=HTMLResponse)
async def root_redirect_dashboard(request: Request) -> HTMLResponse:
    return await dashboard_page(request)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"clinic_name": CLINIC_NAME},
    )


@app.get("/api/state")
async def api_state() -> JSONResponse:
    return JSONResponse(content=db.get_dashboard_state())


@app.websocket("/ws/dashboard")
async def dashboard_ws(ws: WebSocket) -> None:
    await dashboard_manager.connect(ws)
    try:
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        await dashboard_manager.disconnect(ws)
    except Exception:
        await dashboard_manager.disconnect(ws)


class DemoSimulateRequest(BaseModel):
    scenario: str = "urgent"


@app.post("/api/demo/simulate")
async def simulate_demo_call(payload: DemoSimulateRequest) -> JSONResponse:
    """Optional UI demo helper to populate one realistic call without placing a Twilio call."""
    scenario = payload.scenario.strip().lower()
    if scenario not in {"critical", "urgent", "routine"}:
        raise HTTPException(
            status_code=400, detail="scenario must be one of: critical, urgent, routine"
        )

    call_sid = f"DEMO-{scenario.upper()}-{uuid.uuid4().hex[:6]}"
    if scenario == "critical":
        caller = "+14165550199"
        db.upsert_call(call_sid, caller_number=caller, status="ACTIVE", urgency_level="CRITICAL")
        db.add_message(
            call_sid,
            "assistant",
            f"Thank you for calling {CLINIC_NAME}. Are you experiencing severe swelling, fever, trouble breathing, or another dental concern tonight?",
        )
        db.add_message(
            call_sid,
            "user",
            "My lower jaw is really swollen, it's spreading toward my neck, and I have a fever and trouble swallowing.",
        )
        result = tools.flag_er_escalation(
            reason="Facial swelling spreading to neck with fever and difficulty swallowing",
            call_sid=call_sid,
            callback_number=caller,
            patient_name="Jordan Alvarez",
        )
        db.add_message(call_sid, "tool", f"flag_er_escalation: {result['message']}", tool_name="flag_er_escalation")
        db.add_message(call_sid, "assistant", tools.ER_DIRECTIVE_TEXT)
        db.complete_call(call_sid)
        outcome = result

    elif scenario == "urgent":
        caller = "+14165550142"
        db.upsert_call(call_sid, caller_number=caller, status="ACTIVE", urgency_level="URGENT")
        db.add_message(
            call_sid,
            "assistant",
            f"Thank you for calling {CLINIC_NAME}. What dental issue are you dealing with tonight?",
        )
        db.add_message(
            call_sid,
            "user",
            "I fell playing hockey and knocked out my front tooth. No fever or trouble breathing, just throbbing pain.",
        )
        slots_res = tools.check_available_slots("URGENT", call_sid=call_sid)
        db.add_message(call_sid, "tool", f"check_available_slots: {slots_res['message']}", tool_name="check_available_slots")
        if slots_res["slots"]:
            chosen = slots_res["slots"][0]
            db.add_message(
                call_sid,
                "assistant",
                f"I have an urgent emergency slot {chosen['display_time']} with {chosen['provider_name']}. Can I book that under your name and confirm {caller}?",
            )
            db.add_message(call_sid, "user", "Yes, please book it for Samira Chen at that number.")
            book_res = tools.book_appointment(
                patient_name="Samira Chen",
                callback_number=caller,
                symptom_summary="Avulsed front tooth from sports injury, severe throbbing pain, no red flags.",
                slot_time=chosen["slot_time"],
                urgency_level="URGENT",
                call_sid=call_sid,
            )
            db.add_message(call_sid, "tool", f"book_appointment: {book_res['message']}", tool_name="book_appointment")
            db.add_message(
                call_sid,
                "assistant",
                f"You are confirmed for {chosen['display_time']} with {chosen['provider_name']}. Keep the tooth moist in milk and watch for the SMS confirmation.",
            )
            outcome = book_res
        else:
            db.add_message(call_sid, "assistant", "All urgent slots are currently full. Our on-call team will call you right back.")
            outcome = slots_res
        db.complete_call(call_sid)

    else:
        caller = "+14165550175"
        db.upsert_call(call_sid, caller_number=caller, status="ACTIVE", urgency_level="ROUTINE")
        db.add_message(
            call_sid,
            "assistant",
            f"Thank you for calling {CLINIC_NAME}. How can I help you tonight?",
        )
        db.add_message(
            call_sid,
            "user",
            "My back molar filling came out during dinner. It doesn't hurt badly, just feels rough.",
        )
        slots_res = tools.check_available_slots("ROUTINE", call_sid=call_sid)
        db.add_message(call_sid, "tool", f"check_available_slots: {slots_res['message']}", tool_name="check_available_slots")
        if slots_res["slots"]:
            chosen = slots_res["slots"][0]
            db.add_message(
                call_sid,
                "assistant",
                f"Our next routine slot is {chosen['display_time']} with {chosen['provider_name']}. Would you like me to reserve that?",
            )
            db.add_message(call_sid, "user", "Yes, David Miller, same phone number.")
            book_res = tools.book_appointment(
                patient_name="David Miller",
                callback_number=caller,
                symptom_summary="Lost molar filling, minimal discomfort, no swelling or fever.",
                slot_time=chosen["slot_time"],
                urgency_level="ROUTINE",
                call_sid=call_sid,
            )
            db.add_message(call_sid, "tool", f"book_appointment: {book_res['message']}", tool_name="book_appointment")
            db.add_message(
                call_sid,
                "assistant",
                f"All set for {chosen['display_time']} with {chosen['provider_name']}. Your confirmation text is on its way.",
            )
            outcome = book_res
        else:
            db.add_message(call_sid, "assistant", "No routine slots are open right now. We will follow up by phone.")
            outcome = slots_res
        db.complete_call(call_sid)

    await dashboard_manager.broadcast_event(
        "demo_simulated", {"call_sid": call_sid, "scenario": scenario}
    )
    return JSONResponse(content={"ok": True, "call_sid": call_sid, "scenario": scenario, "result": outcome})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
