# TriageLine AI

**Real-time after-hours dental & oral-health voice triage agent** built for the **Twilio Voice AI Hackathon (Track 1: Voice AI Agent)**.

TriageLine AI answers inbound phone calls over **Twilio ConversationRelay**, streams low-latency responses from **OpenAI GPT-4o-mini** (with optional drop-in support for **Gemini 2.0 Flash**), executes real-time triage tools against **SQLite**, dispatches **Twilio SMS** confirmations and clinic alerts, and streams live transcripts to a crisp web dashboard.

---

## Architecture

```
Caller (PSTN / Mobile)
        │
        ▼
Twilio Voice Webhook (POST /voice)
        │  returns TwiML <ConversationRelay url="wss://<HOST>/ws" .../>
        ▼
Twilio ConversationRelay (STT + ElevenLabs TTS + Barge-in / DTMF)
        │  bidirectional JSON frames (setup / prompt / interrupt / dtmf)
        ▼
FastAPI WebSocket Server (app.py -> WS /ws)
        │
        ▼
Streaming LLM Agent (OpenAI GPT-4o-mini | optional Gemini 2.0 Flash)
        ├── check_available_slots(urgency_level)
        ├── book_appointment(patient_name, callback_number, symptom_summary, slot_time, urgency_level)
        └── flag_er_escalation(reason, call_sid, callback_number, patient_name)
                │                    │                     │
                ▼                    ▼                     ▼
           SQLite DB            Twilio SMS           Live Dashboard
         (db.py, WAL)      (Patient + Clinic)     (WS /ws/dashboard)
```

---

## Key Features

- **Strict 3-Tier Clinical Triage**:
  - `CRITICAL` (red flags: spreading facial swelling, fever + swelling, trouble breathing/swallowing, uncontrolled bleeding) → immediately calls `flag_er_escalation`, logs alert, notifies clinic via SMS, and delivers a clear **911 / ER directive**.
  - `URGENT` (knocked-out tooth, severe throbbing pain, cracked tooth with pain) → checks same-day/next-morning emergency slots, books atomically in SQLite, sends dual SMS notifications.
  - `ROUTINE` (lost filling without pain, minor chip, cleaning) → offers standard upcoming slots and books cleanly.
- **Interrupt & Barge-In Safe**: Handles Twilio `interrupt` events by cancelling the active streaming `asyncio.Task` and recording `utteranceUntilInterrupt` in conversation history and SQLite so the AI never talks over the caller or loses context.
- **DTMF Support**: Press `0` for immediate emergency ER escalation, `1` to fast-track urgent triage, or `2` for routine booking.
- **Graceful Dry-Run SMS**: When Twilio SMS credentials are not yet configured, booking and ER escalations log clearly in dry-run mode so local demos and automated tests never crash.
- **Drop-in Gemini 2.0 Flash Support**: Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env` to swap seamlessly via OpenAI-compatible streaming.
- **Live Demo Dashboard (`/dashboard`)**: Crisp Tailwind CSS dashboard showing live WebSocket connection status, KPI stat cards, call queue, real-time transcripts, ER alerts, booked appointments, remaining clinic slots, and clearly labeled demo simulator buttons.

---

## Project Structure

```
triageline_ai/
├── app.py                  # FastAPI server, /voice TwiML, /ws ConversationRelay, /ws/dashboard
├── db.py                   # Thread-safe SQLite schema, WAL mode, slot seeding, CRUD helpers
├── tools.py                # OpenAI tool schemas, slot checker, atomic booking, ER escalation, SMS
├── requirements.txt        # Pinned compatible dependencies
├── .env.example            # Environment configuration template
├── templates/
│   └── dashboard.html      # Live Tailwind CSS + vanilla JS triage dashboard
├── tests/
│   └── test_triageline.py  # Automated endpoint & database unit tests
├── LICENSE                 # MIT License (2026)
└── README.md               # Setup guide & 3-minute hackathon demo script
```

---

## Quick Start Setup

### 1. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your keys:
- `OPENAI_API_KEY` (default provider: `gpt-4o-mini`)
  - *Optional Gemini 2.0 Flash drop-in*: set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...`, `GEMINI_MODEL=gemini-2.0-flash`.
- `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_PHONE_NUMBER`
- `CLINIC_ALERT_PHONE_NUMBER` (your cell or clinic triage phone for alert SMS)
- `PUBLIC_HOST` (your tunnel hostname without `https://`, e.g., `abc123.ngrok-free.app`)
- `ELEVENLABS_VOICE_ID` (defaults to `cgSgspJ2msm6clMCkdW9`)

### 3. Start the server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open the dashboard at:
- `http://localhost:8000/dashboard`
- Health check: `http://localhost:8000/health`

### 4. Expose locally with ngrok or Cloudflare Tunnel

Using **ngrok**:
```bash
ngrok http 8000
```
Or using **Cloudflare Tunnel**:
```bash
cloudflared tunnel --url http://localhost:8000
```

Copy the generated hostname (e.g., `your-subdomain.ngrok-free.app`) into `PUBLIC_HOST` in `.env` and restart `uvicorn`.

### 5. Configure Twilio Console Webhook

1. Open **Twilio Console → Phone Numbers → Manage → Active numbers**.
2. Select your Twilio phone number.
3. Under **Voice Configuration → A call comes in**:
   - Select **Webhook**
   - URL: `https://<YOUR_PUBLIC_HOST>/voice`
   - Method: **HTTP POST**
4. Save configuration.

---

## Testing

Run the automated test suite anytime (uses an isolated temporary SQLite database and dry-run SMS):

```bash
python3 -m py_compile app.py db.py tools.py tests/test_triageline.py
python3 tests/test_triageline.py
```

---

## 3-Minute YouTube Demo Script

1. **0:00–0:25 — Problem & Architecture**: Show `/dashboard` full-screen on the left and a phone screen on the right. Explain how after-hours dental emergencies either overwhelm front desks or miss dangerous airway/sepsis red flags.
2. **0:25–1:10 — Scenario 1 (CRITICAL Red Flag)**: Call your Twilio number and say *"My lower jaw is really swollen toward my neck, I have a fever, and it's hard to swallow."* Watch the dashboard flip to a **CRITICAL** red badge, log an ER escalation alert, and speak the 911 directive immediately.
3. **1:10–2:10 — Scenario 2 (URGENT + Barge-In)**: Call again and say *"I knocked out my front tooth playing hockey and it's throbbing."* Interrupt the agent mid-sentence to show seamless ConversationRelay barge-in handling, pick a same-day slot, confirm your name & callback number, and show the live **URGENT** booking + SMS confirmation arriving on screen.
4. **2:10–2:45 — Scenario 3 (ROUTINE)**: Briefly show a lost-filling routine call (or click `+ Routine Slot` in the simulator) filling the clinic's upcoming calendar while keeping urgent slots protected.
5. **2:45–3:00 — Wrap-Up**: Highlight the production stack (Twilio ConversationRelay + FastAPI WebSockets + streaming GPT-4o-mini function calling + SQLite + live Tailwind dashboard) and clean drop-in Gemini 2.0 Flash config.

---

## License

MIT License — see [LICENSE](LICENSE).
