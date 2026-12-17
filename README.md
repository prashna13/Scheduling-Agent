# Saathi Sneha Care — Scheduling Sub-Agent (v0.7.0)

Excel-grounded Scheduling Sub-Agent (with LangChain tool interfaces, NVIDIA NeMo Guardrails, and optional LLM phrasing) and Streamlit Web Application for **Saathi Sneha Care** (Mumbai home healthcare visits).  
Built across Weeks 1–8, this standalone sub-agent delivers an end-to-end **Human-in-the-Loop (HITL) Booking Workflow**: natural-language availability queries, 2–3 smart slot proposals, multi-turn patient intake, persistent draft staging, a password-protected Coordinator Review Portal, clinical emergency escalation (NeMo Guardrails), and thread-safe Excel persistence covered by a 27-test pytest suite.

> **How it works:** every reply is produced by a deterministic, Excel-grounded engine (`respond()` in `langchain_agent.py`). An LLM (OpenRouter → Gemini) is only used, when an API key is configured, to rephrase *informational* replies. State-changing replies (intake prompts, staged drafts, cancellations) are never passed through an LLM. The 4 tools are also exposed as LangChain tools for an external orchestrator.

> **Multi-Agent Integration Status (Week 5):** Standalone scheduling sub-agent ready for plug-and-play orchestration. Clean entrypoints (`ask_agent(query, chat_history, session_id)`, `AGENT_READ_ONLY_TOOLS`, and `CORE_TOOLS`) are exported from `agent.py` to connect with the other two agents once the shared orchestrator is wired up.

---

## Core Capabilities

1. **Human-in-the-Loop `write_booking` Engine & Excel Persistence:**  
   The LLM never writes directly to Excel (`write_booking_tool` is excluded from `AGENT_READ_ONLY_TOOLS`). When an authorized coordinator approves a staged draft, `write_booking` acquires a `threading.RLock`, re-verifies slot availability (TOCTOU double-booking guard), generates the next sequential `Booking ID` (e.g., `BK-113`), appends the 11-column row to `Bookings Calendar` in `data/Saathi_Sneha_Care_Scheduling_Calendar_Mockup.xlsx` (preserving date formatting), clears the sheet cache, and auto-cancels any overlapping staged drafts.
2. **Multi-Turn Patient Intake & Persistent Draft Staging:**  
   Before staging a booking draft (`DRAFT-01`), the agent collects all required Excel fields (**Patient Full Name**, **Contact Number**, **Address / Area**, **Service Type**, and optional **Special Notes**). Supports single-turn or multi-turn replies, 10-digit mobile number normalization (`+91 XXXXXXXXXX`), natural date parsing with short month names and next-year rollover for yearless dates, mid-intake cancellation, per-session isolation, and atomic JSON disk persistence (`data/staged_drafts.json`) with cross-process reload on change and corrupt-file quarantine.
3. **Password-Protected Coordinator Review Portal:**  
   The Streamlit app (`app.py`) separates **Patient Chat** (Tab 1) and **Coordinator Login / Review** (Tab 2). Authenticated coordinators (allowlisted ID + `COORDINATOR_PASSWORD`, with a 5-attempt lockout) can inspect/edit drafts, approve bookings to Excel, dismiss drafts, edit `Bookings Calendar` (validated against double-booking, auto-backed-up to `data/backups/`), view read-only `Staff Availability`, and download/re-upload `.xlsx` snapshots (uploads only sync the `Bookings Calendar` sheet). Approval and auto-cancellation updates are delivered to the patient chat session that staged the draft.
4. **Intelligent 2–3 Slot Proposal Engine & Smart Alternatives:**  
   Evaluates shifts and active bookings (including single-time entries like `11am` treated as 1-hour blocks) to propose 2–3 conflict-free 1-hour slots (slots resume right after an off-grid booking, e.g. 11:30 AM after a 10:30–11:30 visit). Filters by role, specialty (e.g., Geriatric, Palliative), and Mumbai locality. When a clinician is Off, booked, or unregistered (e.g., *Dr. John Doe*), the agent explains why and suggests available on-duty staff.
5. **3-Tier Hybrid Grounding Pipeline:**  
   Runs deterministic Excel grounding first so availability facts, intake states, and safety responses can never be hallucinated, then uses **OpenRouter (`openai/gpt-oss-120b`) → Google Gemini (`gemini-2.5-flash`) → 100% offline deterministic fallback** for warm WhatsApp-style phrasing.
6. **Clinical Emergency Bypass:**  
   Detects acute symptom cues (e.g., chest pain, stroke, breathing difficulty) and immediately bypasses scheduling to instruct calling **108 / 112**.

---

## The 4 Core Tool Interfaces

| Tool | Signature | Access | Description |
| :--- | :--- | :--- | :--- |
| `read_availability` | `(date_range: str, role: str) -> List[Dict]` | Read-only (LLM) | Returns all staff of a given role scheduled to work on the target date (excluding `"Off"` days). |
| `check_conflict` | `(staff_id: str, slot: str, date: str) -> bool` | Read-only (LLM) | Returns `True` if the slot overlaps an active booking, falls outside shift hours, is on an off-day, or is in the past. |
| `propose_slot` | `(role, specialty, date, area, slot=None) -> List[Dict]` | Read-only (LLM) | Evaluates working shifts and active bookings via `get_available_windows()` to propose 2–3 conflict-free 1-hour slots (slots resume right after an off-grid booking, e.g. 11:30 AM after a 10:30–11:30 visit). |
| `write_booking` | `(booking_data: dict, approved_by: str) -> Dict` | Write Gate (HITL) | Human-only. Verifies coordinator ID, requires patient name & contact, acquires `RLock`, re-checks conflicts, appends `BK-xxx` to Excel, auto-cancels overlapping drafts, and notifies the affected patient sessions. The `write_booking_tool` wrapper additionally requires `coordinator_password`. |

---

## Example Interaction (End-to-End HITL Booking Flow)

### Step 1: Patient Requests a Slot (Patient Intake Gate)
* **User Query:** *"Can I book Dr. Priya Nair tomorrow from 2:00 PM to 3:00 PM?"*
* **Agent Response:** Confirms Dr. Priya Nair's availability and prompts for missing intake fields: **Patient Full Name**, **Contact Number**, **Address / Area in Mumbai**, **Service Type / Reason for Visit**, and optional **Special Notes**.

### Step 2: Patient Provides Details (Draft Staged for Coordinator)
* **User Reply:** *"Rahul Sharma, 9876543210, Ghatkopar, Geriatric consult"*
* **Agent Response:** Stages `DRAFT-01` (`Status: Pending Approval`) in `data/staged_drafts.json` without modifying Excel.

### Step 3: Coordinator Login & Approval
* The coordinator opens the **Coordinator Login** tab, signs in with their Coordinator ID (e.g., `Coordinator_Prashna`) and password, reviews/edits `DRAFT-01`, and clicks **Approve & Write to Calendar**.
* `write_booking` commits row `BK-xxx` to `Bookings Calendar` with `Status = Confirmed`, immediately blocking that slot for subsequent conflict checks.

---

## Project Structure

```text
├── app.py                                                  # Streamlit UI (Patient Portal & Coordinator Portal)
├── calendar_engine.py                                      # Core Excel engine, mtime cache, staging queue, backups & 4 core tools
├── langchain_agent.py                                      # Grounded conversational engine (turn parser + scenario handlers), LangChain tools & LLM phrasing
├── nemo_guardrails.py                                      # NeMo Guardrails runtime wrapper (input/output rails)
├── guardrails_config/                                      # NeMo config.yml, Colang rails & custom actions
├── agent.py                                                # Integration entrypoint (ask_agent, AGENT_READ_ONLY_TOOLS, CORE_TOOLS)
├── main.py                                                 # Interactive CLI tester
├── test_engine.py                                          # Pytest suite (27 tests with tmp_path isolation)
├── requirements.txt                                        # Python dependencies
├── README.md                                               # Project documentation
├── .gitignore                                              # Repository exclusions
├── WK-4 Test Cases.xlsx                                    # Week 4 structured test cases (11 scenarios)
└── data/
    └── Saathi_Sneha_Care_Scheduling_Calendar_Mockup.xlsx   # Single-source-of-truth Excel calendar database
```

---

## Setup & Installation

1. **Create and activate a virtual environment:**

   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Optional Environment Variables (`.env`):**
   * `OPENROUTER_API_KEY` / `GOOGLE_API_KEY`: Optional LLM API keys (automatically falls back to the deterministic 4-tool engine if omitted or unavailable).
   * `COORDINATOR_PASSWORD`: **Required** for coordinator login and any write (no default; writes are disabled until set).
   * `AUTHORIZED_COORDINATORS`: Optional comma-separated coordinator ID allowlist (defaults to `Coordinator_Prashna,Coordinator_Admin,Coordinator_Sneha`).
   * `APP_UTC_OFFSET_MINUTES`: Clinic timezone offset used for "today" and elapsed-slot checks (default `330` = IST).
   * `SESSION_TTL_SECONDS`: Idle time after which in-memory chat session state is evicted (default 6 hours).
   * `OPENROUTER_REFERER`: Optional `HTTP-Referer` header sent to OpenRouter.

---

## How to Run & Verify

### 1. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

### 2. Interactive CLI Tester
```bash
python main.py
```

### 3. Run Automated Tests
Execute the isolated 27-test verification suite with `pytest` (never modifies production Excel or `staged_drafts.json`; booking tests use relative future dates so the suite stays valid over time):

```bash
pytest test_engine.py -v
```

---

## Safety & Guardrails

1. **Zero Unsupervised Writes:** `write_booking_tool` is excluded from the LLM toolset and, even if bound by an orchestrator, requires the coordinator password. The agent can only stage drafts (`DRAFT-xx`); writing to Excel requires an authenticated, allowlisted coordinator.
2. **TOCTOU Concurrency & Auto-Cancellation:** `write_booking` acquires `threading.RLock`, re-checks conflicts right before saving, auto-cancels overlapping drafts (even across Staff ID vs. Name variants), and catches `PermissionError` if desktop Excel has the file locked.
3. **Clinical Emergency Bypass & Prompt Isolation:** Acute medical emergencies (English plus common romanized Hindi/Marathi cues; explicitly negated symptoms like "no chest pain" are ignored) bypass scheduling and immediately escalate to **108 / 112**. Keyword detection is a safety net, not clinical triage. User input passed to LLMs is wrapped in `<client_inquiry>` tags as untrusted data.
4. **Data & Boundary Integrity:** Blocks past dates and elapsed same-day slots (in clinic-local IST time), keeps `Staff Availability` strictly read-only (including on upload), writes and reloads the draft journal atomically across processes, backs up the workbook before bulk edits, sends the Gemini API key in the `x-goog-api-key` header (never in query strings), anchors file paths to `BASE_DIR` (CWD-independent), and rejects ambiguous staff lookups instead of silently guessing.
