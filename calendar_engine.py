# Saathi Sneha Care — Scheduling Sub-Agent Core Engine
# Implements strictly the 4 core tools defined in the project scope.
# Milestone: Week 6 - HITL Booking & Coordinator Portal
__version__ = "0.6.0"
__milestone__ = "Week 6: HITL Booking & Coordinator Portal"

import glob
import hmac
import io
import json
import logging
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime, date, time, timedelta, timezone
from typing import List, Dict, Any, Optional, Tuple, Union
import pandas as pd

logger = logging.getLogger("SaathiSchedulingAgent.Engine")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(BASE_DIR, "data", "Saathi_Sneha_Care_Scheduling_Calendar_Mockup.xlsx")

# All "today" / "now" checks use clinic-local time (Mumbai, IST = UTC+5:30, no DST) so that
# past-date and elapsed-slot guards stay correct even when the server runs in UTC.
LOCAL_TZ = timezone(timedelta(minutes=int(os.getenv("APP_UTC_OFFSET_MINUTES", "330"))))


def now_local() -> datetime:
    """Current clinic-local wall-clock time (naive datetime in LOCAL_TZ)."""
    return datetime.now(LOCAL_TZ).replace(tzinfo=None)


def today_local() -> date:
    """Current clinic-local date."""
    return now_local().date()


# In-memory cache mapped by (excel_path, sheet_name) -> (mtime, pd.DataFrame)
_SHEET_CACHE: Dict[Tuple[str, str], Tuple[float, pd.DataFrame]] = {}


def load_sheet(sheet_name: str, excel_path: str = EXCEL_PATH) -> pd.DataFrame:
    """Safely loads a specified sheet from the Excel mockup with in-memory caching and dynamic header resolution."""
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Database file not found at {excel_path}")
    
    current_mtime = os.path.getmtime(excel_path)
    cache_key = (os.path.abspath(excel_path), sheet_name)
    
    if cache_key in _SHEET_CACHE:
        cached_mtime, cached_df = _SHEET_CACHE[cache_key]
        if cached_mtime == current_mtime:
            return cached_df.copy()
    
    raw_df = pd.read_excel(excel_path, sheet_name=sheet_name, header=None)
    header_idx = None
    target_key = "Staff ID" if sheet_name == "Staff Availability" else "Booking ID"
    
    for idx, row in raw_df.iterrows():
        row_values = [str(val).strip() for val in row.values if pd.notna(val)]
        if target_key in row_values:
            header_idx = idx
            break
            
    if header_idx is None:
        header_idx = 4
        
    df = pd.read_excel(excel_path, sheet_name=sheet_name, header=header_idx)
    if target_key in df.columns:
        df = df.dropna(subset=[target_key]).copy()
        
    _SHEET_CACHE[cache_key] = (current_mtime, df)
    return df.copy()


def get_staff_registry(excel_path: str = EXCEL_PATH) -> List[Tuple[str, str, str]]:
    """Dynamically extracts all registered staff (Name, Staff ID, Role) directly from Staff Availability."""
    df = load_sheet("Staff Availability", excel_path=excel_path)
    registry = []
    for _, row in df.iterrows():
        name = str(row.get('Name', '')).strip()
        s_id = str(row.get('Staff ID', '')).strip()
        role = str(row.get('Role', 'Staff')).strip()
        if name and s_id and s_id.lower() != 'nan':
            registry.append((name, s_id, role))
    return registry


def parse_date(date_val: Union[str, datetime, date]) -> Optional[date]:
    """Parses date strings or datetime objects into a standard datetime.date."""
    if isinstance(date_val, date) and not isinstance(date_val, datetime):
        return date_val
    if isinstance(date_val, datetime):
        return date_val.date()
    if pd.isna(date_val) or not date_val:
        return None
    
    date_str = str(date_val).strip()
    rel_key = re.sub(r'\s+', ' ', date_str.lower())
    today = today_local()
    if rel_key in ("today", "tonight"):
        return today
    if rel_key == "tomorrow":
        return today + timedelta(days=1)
    if rel_key == "day after tomorrow":
        return today + timedelta(days=2)
    if rel_key == "yesterday":
        return today - timedelta(days=1)
    formats = (
        "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y", 
        "%d-%b-%Y", "%d-%B-%Y", "%d/%b/%Y", "%d/%B/%Y",
        "%b-%d-%Y", "%B-%d-%Y", "%b/%d/%Y", "%B/%d/%Y",
        "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y",
        "%Y-%m-%d %H:%M:%S"
    )
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            pass
    try:
        return pd.to_datetime(date_str).date()
    except Exception:
        return None


def parse_single_time(t_str: str) -> Optional[time]:
    """Parses single time string ('9:00 AM', '9am', '14:00')."""
    if not isinstance(t_str, str) or not t_str.strip():
        return None
    s = t_str.strip().upper()
    s = re.sub(r'(\d+)(AM|PM)', r'\1 \2', s)
    s = re.sub(r'\s+', ' ', s)
    
    for fmt in ["%I:%M %p", "%I %p", "%H:%M", "%H:%M:%S", "%I:%M:%S %p"]:
        try:
            return datetime.strptime(s, fmt).time()
        except ValueError:
            pass
    return None


def parse_time_range(time_str: str) -> Optional[Tuple[time, time]]:
    """Parses time range ('9:00 AM - 1:00 PM', '10am to 2pm') or single time ('11am' -> 1-hour slot)."""
    if not isinstance(time_str, str) or not time_str.strip():
        return None
    normalized = time_str.replace('–', '-').replace('—', '-').replace('–', '-')
    normalized = re.sub(r'\s+to\s+', '-', normalized, flags=re.IGNORECASE)
    if '-' not in normalized:
        # Treat single-time entries like "11am" as a 1-hour block so conflict checks never miss them
        t1 = parse_single_time(normalized)
        if not t1:
            return None
        end_dt = datetime.combine(date.today(), t1) + timedelta(hours=1)
        t2 = end_dt.time() if end_dt.date() == date.today() else time(23, 59)
        return (t1, t2)
    parts = normalized.split('-', 1)
    p1, p2 = parts[0].strip(), parts[1].strip()
    t2 = parse_single_time(p2)
    if not re.search(r'(am|pm)\b', p1, re.IGNORECASE):
        m_ampm = re.search(r'(am|pm)\b', p2, re.IGNORECASE)
        if m_ampm:
            suffix = m_ampm.group(1).upper()
            m_h1 = re.match(r'^(\d{1,2})', p1)
            if m_h1 and t2 is not None:
                h1 = int(m_h1.group(1))
                h2_12 = t2.hour % 12 or 12
                if suffix == "PM" and ((h1 < 12 and h2_12 == 12) or (h1 > h2_12 and h1 != 12)):
                    suffix = "AM"
            p1 = f"{p1} {suffix}"
    t1 = parse_single_time(p1)
    return (t1, t2) if (t1 and t2) else None


def times_overlap(range1_str: str, range2_str: str) -> bool:
    """Returns True if two time range strings overlap."""
    r1 = parse_time_range(range1_str)
    r2 = parse_time_range(range2_str)
    if not r1 or not r2:
        return False
    return max(r1[0], r2[0]) < min(r1[1], r2[1])


def is_time_within_window(slot_str: str, window_str: str) -> bool:
    """Returns True if slot_str falls completely inside window_str."""
    s = parse_time_range(slot_str)
    w = parse_time_range(window_str)
    if not s or not w:
        return False
    return s[0] >= w[0] and s[1] <= w[1]


def format_time_slot(t1: time, t2: time) -> str:
    """Formats two time objects into '9:00 AM - 10:00 AM'."""
    s1 = datetime.combine(date.today(), t1).strftime("%I:%M %p").lstrip("0")
    s2 = datetime.combine(date.today(), t2).strftime("%I:%M %p").lstrip("0")
    return f"{s1} - {s2}"


def get_available_windows(
    working_hours_str: str,
    booked_slots: List[str],
    slot_duration_minutes: int = 60,
    min_start_time: Optional[time] = None
) -> List[str]:
    """
    Calculates non-overlapping slots during a working shift.

    Slots are aligned to the shift start (e.g. 9:00, 10:00, ...). When a candidate slot collides
    with a booking, the next candidate starts right after that booking ends (so a 10:30-11:30
    booking still leaves 11:30-12:30 open instead of blocking the whole 11:00 hour), and later
    candidates snap back onto the hourly grid.
    """
    shift = parse_time_range(working_hours_str)
    if not shift:
        return []
    anchor = date.today()
    step = timedelta(minutes=slot_duration_minutes)
    shift_start = datetime.combine(anchor, shift[0])
    end_dt = datetime.combine(anchor, shift[1])

    booked_ranges = []
    for b in booked_slots:
        rng = parse_time_range(b)
        if rng:
            booked_ranges.append((datetime.combine(anchor, rng[0]), datetime.combine(anchor, rng[1])))

    def _next_grid_point(t: datetime) -> datetime:
        offset = (t - shift_start) % step
        return t if offset == timedelta(0) else t + (step - offset)

    curr = shift_start
    if min_start_time is not None:
        min_dt = datetime.combine(anchor, min_start_time)
        if curr < min_dt:
            curr = _next_grid_point(min_dt)

    available_slots: List[str] = []
    while curr + step <= end_dt:
        slot_end = curr + step
        blocking_ends = [b_end for b_start, b_end in booked_ranges if b_start < slot_end and curr < b_end]
        if blocking_ends:
            curr = max(blocking_ends)
            continue
        available_slots.append(format_time_slot(curr.time(), slot_end.time()))
        curr = _next_grid_point(slot_end)
    return available_slots


# =========================================================================
# 🎯 THE 4 CORE TOOLS
# =========================================================================

_WEEKDAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_LEAVE_DATE_TOKEN = r'(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[-/ ][A-Za-z]{3,9}[-/ ]\d{4}|[A-Za-z]{3,9} \d{1,2},? \d{4})'


def is_roster_leave_applicable(notes: str, target_date: Optional[date]) -> bool:
    """
    Returns True when a free-text staff roster note marks the staff member as on leave on target_date.

    Understood phrasings (case-insensitive, must mention 'leave'):
      - 'On leave last week of month' / 'first week of month'
      - 'On leave 2026-12-20 to 2026-12-31' (any parse_date-compatible dates, 'to' / '-' / 'until')
      - 'On leave until 2026-12-31' / 'On leave from 2026-12-20'
      - 'On leave on 2026-12-24'
      - 'On leave Fridays' / 'leave on Friday'
    """
    if not notes or not target_date:
        return False
    n_lower = notes.lower()
    if "leave" not in n_lower:
        return False

    if "last week" in n_lower:
        return (target_date + timedelta(days=7)).month != target_date.month
    if "first week" in n_lower:
        return target_date.day <= 7

    rng = re.search(_LEAVE_DATE_TOKEN + r'\s*(?:to|until|till|through|-|–)\s*' + _LEAVE_DATE_TOKEN, notes, re.I)
    if rng:
        start, end = parse_date(rng.group(1)), parse_date(rng.group(2))
        if start and end:
            return start <= target_date <= end

    until = re.search(r'\b(?:until|till|through)\s+' + _LEAVE_DATE_TOKEN, notes, re.I)
    if until:
        end = parse_date(until.group(1))
        return bool(end and target_date <= end)

    since = re.search(r'\bfrom\s+' + _LEAVE_DATE_TOKEN, notes, re.I)
    if since:
        start = parse_date(since.group(1))
        return bool(start and target_date >= start)

    single = re.search(_LEAVE_DATE_TOKEN, notes, re.I)
    if single:
        return parse_date(single.group(1)) == target_date

    for wd_name, wd_idx in _WEEKDAY_NAMES.items():
        if re.search(rf'\b{wd_name}s?\b', n_lower):
            return target_date.weekday() == wd_idx
    return False


def _shift_value(row: pd.Series, day_name: Optional[str]) -> str:
    """Returns the staff shift text for day_name, mapping blank/NaN cells to 'Off'."""
    if not day_name:
        return "Off"
    val = row.get(day_name)
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return "Off"
    text = str(val).strip()
    return text if text and text.lower() not in ("nan", "none") else "Off"


# TOOL 1: read_availability
def read_availability(
    date_range: Optional[str] = None,
    role: str = "Nurse",
    excel_path: str = EXCEL_PATH
) -> List[Dict[str, Any]]:
    """
    TOOL 1 (Read-only): Reads the Staff Availability sheet and returns all staff
    matching the role who are scheduled to work on the given date (excluding 'Off' days).
    """
    df = load_sheet("Staff Availability", excel_path=excel_path)
    
    if 'Role' in df.columns:
        role_filtered = df[df['Role'].astype(str).str.lower() == role.lower()]
    else:
        role_filtered = df
    
    target_date = parse_date(date_range) if date_range else None
    day_name = target_date.strftime("%a") if target_date else None
    
    available_staff = []
    for _, row in role_filtered.iterrows():
        hours = _shift_value(row, day_name) if day_name else "N/A"
        if day_name and hours.lower() == 'off':
            continue

        notes_val = str(row.get('Notes', '')).strip() if pd.notna(row.get('Notes')) else ''
        roster_alert = notes_val if is_roster_leave_applicable(notes_val, target_date) else ''
        staff_member = {
            "staff_id": str(row.get('Staff ID', '')).strip(),
            "name": str(row.get('Name', '')).strip(),
            "role": str(row.get('Role', role)).strip(),
            "specialty": str(row.get('Specialty', '')).strip() if pd.notna(row.get('Specialty')) else '',
            "service_area": str(row.get('Service Area', '')).strip() if pd.notna(row.get('Service Area')) else '',
            "notes": notes_val,
            "roster_alert": roster_alert,
            "working_hours": str(hours).strip() if hours != "N/A" else "Available"
        }
        available_staff.append(staff_member)
        
    return available_staff


def _norm_staff_label(val: Any) -> str:
    """Normalizes staff names/IDs ignoring punctuation differences like 'Dr.' vs 'dr'."""
    return re.sub(r'[^a-z0-9]+', ' ', str(val or '').lower()).strip()


def _resolve_staff_row(avail_df: pd.DataFrame, staff_id: str) -> Optional[pd.Series]:
    """Resolves a single staff row by exact Staff ID, exact full Name, or unambiguous name token."""
    staff_clean = staff_id.strip().lower()
    if not staff_clean:
        return None
    id_col = avail_df['Staff ID'].astype(str).str.strip().str.lower()
    name_col = avail_df['Name'].astype(str).str.strip().str.lower()

    exact = avail_df[(id_col == staff_clean) | (name_col == staff_clean)]
    if len(exact) == 1:
        return exact.iloc[0]
    if len(exact) > 1:
        raise ValueError(f"AMBIGUOUS STAFF IDENTIFIER: '{staff_id}' matches multiple staff records.")

    target_core = re.sub(r'^(dr\.?|doctor|nurse)\s+', '', staff_clean).strip()
    if not target_core:
        raise ValueError(f"AMBIGUOUS STAFF IDENTIFIER: '{staff_id}' is a generic title without a name.")

    token_pattern = rf'\b{re.escape(target_core)}\b'
    matched = avail_df[name_col.str.contains(token_pattern, regex=True)]
    if len(matched) > 1:
        raise ValueError(f"AMBIGUOUS STAFF IDENTIFIER: '{staff_id}' matches multiple staff members.")
    return matched.iloc[0] if len(matched) == 1 else None


# TOOL 2: check_conflict
def check_conflict(
    staff_id: str,
    slot: str,
    date: str,
    excel_path: str = EXCEL_PATH
) -> bool:
    """
    TOOL 2 (Read-only): Checks whether the requested time slot overlaps with an active
    (non-cancelled) booking in Bookings Calendar or falls outside the staff member's working hours.
    Returns True if there is a conflict or staff is off, False if free.
    """
    target_date = parse_date(date)
    if not target_date:
        return True
    
    day_name = target_date.strftime("%a")
    
    # 1. Verify shift hours in Staff Availability (unambiguous match)
    avail_df = load_sheet("Staff Availability", excel_path=excel_path)
    staff_row = _resolve_staff_row(avail_df, staff_id)
    if staff_row is None:
        return True
        
    shift = _shift_value(staff_row, day_name)
    if shift.lower() == 'off':
        return True

    if slot and not is_time_within_window(slot, shift):
        return True

    now = now_local()
    if slot and target_date == now.date():
        parsed_slot = parse_time_range(slot)
        if parsed_slot and parsed_slot[0] < now.time():
            return True

    # 2. Check active bookings in Bookings Calendar using normalized resolved staff name or ID
    if slot:
        for b_slot in _active_booked_slots(staff_row, target_date, excel_path):
            if times_overlap(slot, b_slot):
                return True

    return False


def _active_booked_slots(staff_row: pd.Series, target_date: date, excel_path: str = EXCEL_PATH) -> List[str]:
    """Returns the time slots of non-cancelled bookings for a resolved staff row on target_date."""
    norm_name = _norm_staff_label(staff_row.get('Name', ''))
    norm_id = _norm_staff_label(staff_row.get('Staff ID', ''))
    bookings_df = load_sheet("Bookings Calendar", excel_path=excel_path)
    if bookings_df.empty:
        return []
    parsed_dates = bookings_df['Date'].apply(parse_date)
    assigned_col = bookings_df['Assigned Staff'].apply(_norm_staff_label)
    status_col = bookings_df['Status'].astype(str).str.strip().str.lower()
    day_bookings = bookings_df[
        (parsed_dates == target_date)
        & (status_col != 'cancelled')
        & ((assigned_col == norm_name) | (assigned_col == norm_id))
    ]
    return [str(v).strip() for v in day_bookings['Time Slot'].tolist()]


def get_adjacent_bookings(
    staff_id: str,
    slot: str,
    date_val: str,
    buffer_minutes: int = 30,
    excel_path: str = EXCEL_PATH
) -> List[Dict[str, str]]:
    """Returns non-overlapping active bookings starting/ending within buffer_minutes of slot."""
    target_date = parse_date(date_val)
    slot_rng = parse_time_range(slot)
    if not target_date or not slot_rng:
        return []
    avail_df = load_sheet("Staff Availability", excel_path=excel_path)
    staff_row = _resolve_staff_row(avail_df, staff_id)
    if staff_row is None:
        return []

    norm_name = _norm_staff_label(staff_row.get('Name', ''))
    norm_id = _norm_staff_label(staff_row.get('Staff ID', ''))
    bookings_df = load_sheet("Bookings Calendar", excel_path=excel_path)
    bookings_df['ParsedDate'] = bookings_df['Date'].apply(parse_date)
    assigned_col = bookings_df['Assigned Staff'].apply(_norm_staff_label)
    status_col = bookings_df['Status'].astype(str).str.strip().str.lower()

    day_bookings = bookings_df[
        (bookings_df['ParsedDate'] == target_date) &
        (status_col != 'cancelled') &
        ((assigned_col == norm_name) | (assigned_col == norm_id))
    ]
    s_start = datetime.combine(target_date, slot_rng[0])
    s_end = datetime.combine(target_date, slot_rng[1])
    adjacent: List[Dict[str, str]] = []
    for _, b in day_bookings.iterrows():
        b_slot = str(b.get('Time Slot', '')).strip()
        b_rng = parse_time_range(b_slot)
        if not b_rng or times_overlap(slot, b_slot):
            continue
        b_start = datetime.combine(target_date, b_rng[0])
        b_end = datetime.combine(target_date, b_rng[1])
        gap_before = (s_start - b_end).total_seconds() / 60.0
        gap_after = (b_start - s_end).total_seconds() / 60.0
        if 0 <= gap_before < buffer_minutes or 0 <= gap_after < buffer_minutes:
            adjacent.append({
                "booking_id": str(b.get('Booking ID', '')).strip(),
                "time_slot": b_slot,
                "area": str(b.get('Address / Area', '')).strip()
            })
    return adjacent


# TOOL 3: propose_slot
def propose_slot(
    role: str = "Nurse", 
    specialty: Optional[str] = None, 
    date: Optional[str] = None, 
    area: Optional[str] = None,
    slot: Optional[str] = None,
    excel_path: str = EXCEL_PATH
) -> List[Dict[str, Any]]:
    """
    TOOL 3 (Read-only): Combines read_availability and check_conflict to propose
    the top 2-3 conflict-free candidate staff and open time windows for a family request.
    """
    avail_list = read_availability(date_range=date, role=role, excel_path=excel_path)
    candidates = []

    target_date = parse_date(date)
    avail_df = load_sheet("Staff Availability", excel_path=excel_path)
    now = now_local()
    min_start = now.time() if target_date == now.date() else None

    for staff in avail_list:
        # Specialty match
        if specialty and specialty.strip():
            s_spec = str(staff.get('specialty', '')).lower()
            if specialty.strip().lower() not in s_spec:
                continue
                
        # Area match
        if area and area.strip():
            s_areas = [a.strip().lower() for a in str(staff.get('service_area', '')).split(',')]
            if area.strip().lower() not in s_areas and not any(area.strip().lower() in a for a in s_areas):
                continue
                
        # Conflict check if specific slot requested
        if slot:
            if check_conflict(staff_id=staff['staff_id'], slot=slot, date=date, excel_path=excel_path):
                continue
                
        # Calculate open 1-hour slots around this staff member's active bookings
        staff_row = _resolve_staff_row(avail_df, staff['staff_id'])
        booked_slots = _active_booked_slots(staff_row, target_date, excel_path) if (staff_row is not None and target_date) else []
        open_slots = get_available_windows(staff['working_hours'], booked_slots, min_start_time=min_start)
        
        # Only include candidate when at least one open slot remains
        if open_slots:
            cand = dict(staff)
            cand["date"] = date
            cand["open_slots"] = open_slots
            cand["proposed_slots"] = [slot] if slot else open_slots[:3]
            candidates.append(cand)

    # Prefer staff without an active roster leave warning first
    candidates.sort(key=lambda c: bool(c.get("roster_alert")))
    return candidates


# =========================================================================
# 📋 STEP 1 & 2: BOOKING DATA CONTRACT, STAGING & EXCEL PERSISTENCE (TOOL 4)
# =========================================================================

_BOOKING_LOCK = threading.RLock()
STAGED_DRAFTS_PATH = os.path.join(BASE_DIR, "data", "staged_drafts.json")
_STAGED_DRAFTS: List[Dict[str, Any]] = []
_DRAFT_COUNTER: int = 0
# Patient-facing status updates (approval / auto-cancellation) queued per chat session_id
_SESSION_NOTIFICATIONS: Dict[str, List[str]] = {}
_DRAFTS_DISK_MTIME: Optional[float] = None
DEFAULT_AUTHORIZED_COORDINATORS = {"coordinator_prashna", "coordinator_admin", "coordinator_sneha"}
BACKUP_KEEP_COUNT = 20


def verify_coordinator_approval(approved_by: str) -> str:
    """Validates coordinator identity at the write boundary against AUTHORIZED_COORDINATORS."""
    if not approved_by or not isinstance(approved_by, str) or not approved_by.strip():
        raise ValueError("CRITICAL SECURITY ERROR: write_booking requires an explicit 'approved_by' identifier.")
    clean = approved_by.strip()
    raw_allowed = os.getenv("AUTHORIZED_COORDINATORS", "")
    allowed = {c.strip().lower() for c in raw_allowed.split(",") if c.strip()} or DEFAULT_AUTHORIZED_COORDINATORS
    if clean.lower() not in allowed:
        raise ValueError(f"CRITICAL SECURITY ERROR: Unauthorized coordinator '{clean}'.")
    return clean


def verify_coordinator_credentials(approved_by: str, password: str) -> str:
    """
    Verifies coordinator ID (allowlist) AND the shared COORDINATOR_PASSWORD in constant time.
    Used by every human/programmatic entrypoint that is allowed to write (Streamlit portal, CLI, write_booking_tool).
    """
    clean = verify_coordinator_approval(approved_by)
    expected = (os.getenv("COORDINATOR_PASSWORD") or os.getenv("COORDINATOR_PIN") or "").strip()
    if not expected:
        raise ValueError("CRITICAL SECURITY ERROR: COORDINATOR_PASSWORD is not configured; writes are disabled.")
    supplied = str(password or "").strip().encode("utf-8")
    if not hmac.compare_digest(supplied, expected.encode("utf-8")):
        raise ValueError("CRITICAL SECURITY ERROR: Invalid coordinator password.")
    return clean


def _atomic_write_text(path: str, text: str) -> None:
    """Writes text to path via a temp file + os.replace so a crash never leaves a half-written file."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _save_drafts_to_disk() -> None:
    """Persists staged drafts and pending patient notifications; raises IOError if persistence fails."""
    global _DRAFTS_DISK_MTIME
    try:
        payload = {"counter": _DRAFT_COUNTER, "drafts": _STAGED_DRAFTS, "notifications": _SESSION_NOTIFICATIONS}
        _atomic_write_text(STAGED_DRAFTS_PATH, json.dumps(payload, indent=2))
        _DRAFTS_DISK_MTIME = os.path.getmtime(STAGED_DRAFTS_PATH)
    except Exception as exc:
        raise IOError(f"DRAFT PERSISTENCE ERROR: Could not persist staged drafts to {STAGED_DRAFTS_PATH}: {exc}") from exc


def _load_drafts_from_disk() -> None:
    """Loads persisted drafts from disk. A corrupt journal is quarantined (never silently discarded)."""
    global _STAGED_DRAFTS, _DRAFT_COUNTER, _SESSION_NOTIFICATIONS, _DRAFTS_DISK_MTIME
    if not os.path.exists(STAGED_DRAFTS_PATH):
        _DRAFTS_DISK_MTIME = None
        return
    try:
        mtime = os.path.getmtime(STAGED_DRAFTS_PATH)
        with open(STAGED_DRAFTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        _STAGED_DRAFTS = list(data.get("drafts", []))
        _DRAFT_COUNTER = int(data.get("counter", len(_STAGED_DRAFTS)))
        _SESSION_NOTIFICATIONS = dict(data.get("notifications", {}))
        _DRAFTS_DISK_MTIME = mtime
    except Exception as exc:
        quarantine = f"{STAGED_DRAFTS_PATH}.corrupt-{now_local().strftime('%Y%m%d-%H%M%S')}"
        try:
            os.replace(STAGED_DRAFTS_PATH, quarantine)
        except OSError:
            quarantine = "(could not move file)"
        logger.error("Staged drafts journal is unreadable (%s); moved to %s and starting empty.", exc, quarantine)
        _STAGED_DRAFTS = []
        _DRAFTS_DISK_MTIME = None


def _sync_drafts_from_disk() -> None:
    """Reloads staged drafts if another process (e.g. CLI alongside Streamlit) updated the journal on disk."""
    if not os.path.exists(STAGED_DRAFTS_PATH):
        return
    try:
        current_mtime = os.path.getmtime(STAGED_DRAFTS_PATH)
    except OSError:
        return
    if _DRAFTS_DISK_MTIME is None or current_mtime != _DRAFTS_DISK_MTIME:
        _load_drafts_from_disk()


_load_drafts_from_disk()


def push_session_notification(session_id: Optional[str], message: str) -> None:
    """Queues a patient-facing status message for the chat session that staged a draft."""
    if not session_id or not message:
        return
    with _BOOKING_LOCK:
        _sync_drafts_from_disk()
        _SESSION_NOTIFICATIONS.setdefault(session_id, []).append(message)
        _save_drafts_to_disk()


def pop_session_notifications(session_id: Optional[str]) -> List[str]:
    """Returns and clears queued status messages for a chat session."""
    if not session_id:
        return []
    with _BOOKING_LOCK:
        _sync_drafts_from_disk()
        messages = _SESSION_NOTIFICATIONS.pop(session_id, [])
        if messages:
            _save_drafts_to_disk()
        return messages


def backup_workbook(excel_path: str = EXCEL_PATH) -> Optional[str]:
    """Copies the workbook to <data>/backups/ before bulk overwrites; keeps the newest BACKUP_KEEP_COUNT copies."""
    if not os.path.exists(excel_path):
        return None
    backup_dir = os.path.join(os.path.dirname(os.path.abspath(excel_path)), "backups")
    os.makedirs(backup_dir, exist_ok=True)
    stem, ext = os.path.splitext(os.path.basename(excel_path))
    target = os.path.join(backup_dir, f"{stem}.{now_local().strftime('%Y%m%d-%H%M%S-%f')}{ext}")
    shutil.copy2(excel_path, target)
    existing = sorted(glob.glob(os.path.join(backup_dir, f"{glob.escape(stem)}.*{ext}")))
    for old in existing[:-BACKUP_KEEP_COUNT]:
        try:
            os.remove(old)
        except OSError:
            pass
    return target


def _sanitize_cell_text(val: Any, allow_plus_prefix: bool = False) -> str:
    """Strips control/HTML tags and prevents Excel spreadsheet formula injection (=, +, -, @)."""
    text = re.sub(r'</?[a-zA-Z][^>]*>', '', str(val or '')).strip()
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    if allow_plus_prefix:
        return re.sub(r'[^\d+\s\-xX()]', '', text).strip()
    while text and (text[0] in ('=', '@') or (text[0] in ('+', '-') and not text[1:2].isdigit())):
        text = text[1:].strip()
    return text


def normalize_booking_contract(booking_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Step 1: Normalizes any booking dictionary (snake_case or Excel Title-Case) into the Booking Data Contract.
    """
    raw_slot = str(booking_data.get("time_slot") or booking_data.get("Time Slot") or booking_data.get("slot") or "").strip()
    parsed_range = parse_time_range(raw_slot)
    norm_slot = format_time_slot(parsed_range[0], parsed_range[1]) if parsed_range else _sanitize_cell_text(raw_slot)

    raw_date = booking_data.get("date") or booking_data.get("Date")
    b_date = parse_date(raw_date)
    norm_date = b_date.strftime("%Y-%m-%d") if b_date else _sanitize_cell_text(raw_date)

    # No fabricated placeholders (fake phone numbers, default area/role): missing values stay empty
    # so write_booking can reject them instead of silently writing dummy data to the calendar.
    return {
        "session_id": _sanitize_cell_text(booking_data.get("session_id") or "default"),
        "patient_name": _sanitize_cell_text(booking_data.get("patient_name") or booking_data.get("Patient Name") or booking_data.get("Patient") or ""),
        "contact_number": _sanitize_cell_text(booking_data.get("contact_number") or booking_data.get("Contact Number") or "", allow_plus_prefix=True),
        "date": norm_date,
        "time_slot": norm_slot,
        "assigned_staff": _sanitize_cell_text(booking_data.get("assigned_staff") or booking_data.get("Assigned Staff") or booking_data.get("staff_name") or ""),
        "staff_role": _sanitize_cell_text(booking_data.get("staff_role") or booking_data.get("Staff Role") or booking_data.get("role") or ""),
        "service_type": _sanitize_cell_text(booking_data.get("service_type") or booking_data.get("Service Type") or "Home healthcare consult"),
        "address_area": _sanitize_cell_text(booking_data.get("address_area") or booking_data.get("Address / Area") or booking_data.get("area") or ""),
        "status": _sanitize_cell_text(booking_data.get("status") or booking_data.get("Status") or "Confirmed"),
        "notes": _sanitize_cell_text(booking_data.get("notes") or booking_data.get("Notes") or "")
    }


def _validate_not_past_date(date_str: str) -> date:
    """Rejects unparseable or past dates (earlier than today) at booking boundaries."""
    b_date = parse_date(date_str)
    if not b_date:
        raise ValueError(f"INVALID DATE: Could not parse booking date '{date_str}'.")
    today = today_local()
    if b_date < today:
        raise ValueError(
            f"PAST DATE ERROR: Cannot book or finalize an appointment for a past date ({b_date.strftime('%Y-%m-%d')}). "
            f"Bookings must be for today ({today.strftime('%Y-%m-%d')}) or a future date."
        )
    return b_date


def stage_booking_draft(booking_data: Dict[str, Any], persist_draft: bool = True) -> Dict[str, Any]:
    """
    Stages a conflict-free booking draft in memory and JSON disk journal for coordinator review.
    Does NOT write to the Excel database (enforcing Zero Unsupervised Writes).
    """
    global _DRAFT_COUNTER
    contract = normalize_booking_contract(booking_data)
    if contract["date"]:
        _validate_not_past_date(contract["date"])
    contract["status"] = "Pending Approval"

    with _BOOKING_LOCK:
        _sync_drafts_from_disk()
        if persist_draft:
            for existing in _STAGED_DRAFTS:
                if (
                    existing.get("session_id", "default") == contract["session_id"]
                    and existing.get("date") == contract["date"]
                    and existing.get("time_slot") == contract["time_slot"]
                    and existing.get("assigned_staff", "").lower() == contract["assigned_staff"].lower()
                    and existing.get("patient_name", "").lower() == contract["patient_name"].lower()
                ):
                    for key in ("patient_name", "contact_number", "service_type", "address_area", "notes"):
                        if contract.get(key):
                            existing[key] = contract[key]
                    _save_drafts_to_disk()
                    return existing

            _DRAFT_COUNTER += 1
            contract["draft_id"] = f"DRAFT-{_DRAFT_COUNTER:02d}"
            _STAGED_DRAFTS.append(contract)
            _save_drafts_to_disk()
        else:
            contract["draft_id"] = "DRAFT-PREVIEW"

    return contract


def get_staged_drafts(session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Returns staged booking drafts (filtered by session_id when provided)."""
    with _BOOKING_LOCK:
        _sync_drafts_from_disk()
        if session_id:
            return [dict(d) for d in _STAGED_DRAFTS if d.get("session_id", "default") == session_id]
        return [dict(d) for d in _STAGED_DRAFTS]


def dismiss_staged_draft(draft_id: str) -> bool:
    """Removes a staged booking draft when rejected or dismissed by a coordinator or cancelled by user."""
    global _STAGED_DRAFTS
    with _BOOKING_LOCK:
        _sync_drafts_from_disk()
        before = len(_STAGED_DRAFTS)
        _STAGED_DRAFTS = [d for d in _STAGED_DRAFTS if d.get("draft_id") != draft_id]
        _save_drafts_to_disk()
        return len(_STAGED_DRAFTS) < before


def _next_bk_id_from_ws(ws: Any) -> str:
    max_id = 100
    for row in ws.iter_rows(min_row=5, values_only=True):
        val = str(row[0] or "").strip()
        if val.upper().startswith("BK-"):
            try:
                max_id = max(max_id, int(val.split("-")[1]))
            except (ValueError, IndexError):
                pass
    return f"BK-{max_id + 1}"


def get_next_booking_id(excel_path: str = EXCEL_PATH) -> str:
    """Scans Bookings Calendar in Excel and returns the next sequential ID (e.g. BK-113)."""
    import openpyxl
    wb = openpyxl.load_workbook(excel_path, read_only=True)
    next_id = _next_bk_id_from_ws(wb["Bookings Calendar"])
    wb.close()
    return next_id


# TOOL 4: write_booking
def write_booking(
    booking_data: Dict[str, Any],
    approved_by: str,
    excel_path: str = EXCEL_PATH
) -> Dict[str, Any]:
    """
    TOOL 4 (HITL Action): Human-in-the-loop coordinator approval gate.
    Authenticates coordinator at the write boundary, validates required schedule fields
    and workbook existence, re-verifies no conflict exists (TOCTOU guard) under a thread lock,
    appends the row to Excel, and returns success ONLY after the write succeeds.
    """
    global _STAGED_DRAFTS
    clean_approver = verify_coordinator_approval(approved_by)
    contract = normalize_booking_contract(booking_data)
    booking_id = booking_data.get("booking_id")

    if not (contract["date"] and contract["time_slot"] and contract["assigned_staff"]):
        raise ValueError(
            "MISSING SCHEDULE FIELDS: 'date', 'time_slot', and 'assigned_staff' are required to write a booking."
        )

    missing_patient = [k for k in ("patient_name", "contact_number") if not contract[k]]
    if missing_patient:
        raise ValueError(
            f"MISSING PATIENT FIELDS: {', '.join(missing_patient)} must be provided before a booking can be confirmed."
        )

    _validate_not_past_date(contract["date"])

    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Database file not found at {excel_path}")

    import openpyxl
    with _BOOKING_LOCK:
        if not contract["staff_role"]:
            staff_row = _resolve_staff_row(load_sheet("Staff Availability", excel_path=excel_path), contract["assigned_staff"])
            if staff_row is not None:
                contract["staff_role"] = str(staff_row.get("Role", "")).strip()

        # TOCTOU Conflict Re-Check right before committing to Excel
        if check_conflict(
            staff_id=contract["assigned_staff"],
            slot=contract["time_slot"],
            date=contract["date"],
            excel_path=excel_path
        ):
            raise ValueError(
                f"CONFLICT ERROR: {contract['assigned_staff']} is already booked or unavailable on "
                f"{contract['date']} for {contract['time_slot']}."
            )

        wb = openpyxl.load_workbook(excel_path)
        try:
            ws = wb["Bookings Calendar"]

            if not booking_id:
                booking_id = _next_bk_id_from_ws(ws)

            b_date = parse_date(contract["date"])
            date_val = datetime.combine(b_date, time(0, 0)) if b_date else contract["date"]

            base_notes = contract["notes"]
            approval_note = f"Approved by {clean_approver}"
            final_notes = f"{base_notes} | {approval_note}" if base_notes else approval_note

            last_row_idx = 5
            for idx, row in enumerate(ws.iter_rows(min_row=5, values_only=True), start=5):
                if any(cell is not None and str(cell).strip() != "" for cell in row):
                    last_row_idx = idx
            target_row_idx = last_row_idx + 1

            new_row_values = [
                booking_id,
                date_val,
                contract["time_slot"],
                contract["patient_name"],
                contract["service_type"],
                contract["assigned_staff"],
                contract["staff_role"],
                "Confirmed",
                contract["contact_number"],
                contract["address_area"],
                final_notes
            ]

            for col_idx, val in enumerate(new_row_values, start=1):
                cell = ws.cell(row=target_row_idx, column=col_idx, value=val)
                if col_idx == 2 and isinstance(val, datetime):
                    cell.number_format = 'ddd", "dd-mmm-yyyy'

            try:
                wb.save(excel_path)
            except PermissionError as exc:
                raise PermissionError(
                    "EXCEL FILE LOCKED: Please close the Excel calendar file in Microsoft Excel and try again."
                ) from exc
        finally:
            wb.close()

        _SHEET_CACHE.clear()
        _sync_drafts_from_disk()

        draft_id = booking_data.get("draft_id")
        avail_df = load_sheet("Staff Availability", excel_path=excel_path)

        def _canonical_staff_key(staff_val: str) -> str:
            try:
                row = _resolve_staff_row(avail_df, staff_val)
                if row is not None:
                    return str(row.get("Staff ID", staff_val)).strip().lower()
            except ValueError:
                pass
            return staff_val.strip().lower()

        booked_staff_key = _canonical_staff_key(contract["assigned_staff"])
        remaining_drafts: List[Dict[str, Any]] = []
        auto_cancelled_drafts: List[Dict[str, Any]] = []

        for d in _STAGED_DRAFTS:
            if draft_id and d.get("draft_id") == draft_id:
                continue
            is_conflict = (
                d.get("date") == contract["date"]
                and _canonical_staff_key(d.get("assigned_staff", "")) == booked_staff_key
                and times_overlap(d.get("time_slot", ""), contract["time_slot"])
            )
            if is_conflict:
                cancelled = dict(d)
                cancelled["status"] = "Cancelled"
                cancelled["cancellation_reason"] = (
                    f"Slot confirmed for booking {booking_id} ({contract['assigned_staff']} on "
                    f"{contract['date']} {contract['time_slot']})."
                )
                auto_cancelled_drafts.append(cancelled)
            else:
                remaining_drafts.append(d)

        _STAGED_DRAFTS = remaining_drafts

        # Patient-facing status updates are routed to the chat session that staged each draft
        # (not to whichever browser session the coordinator happens to be using).
        origin_session = booking_data.get("session_id")
        if origin_session:
            _SESSION_NOTIFICATIONS.setdefault(origin_session, []).append(
                f"✅ **Coordinator Confirmation Update:** Your appointment (`{booking_id}`) with "
                f"**{contract['assigned_staff']}** on **{contract['date']}** at **{contract['time_slot']}** "
                f"has been officially approved by our care coordinator and recorded in our calendar!"
            )
        for c in auto_cancelled_drafts:
            if c.get("session_id"):
                _SESSION_NOTIFICATIONS.setdefault(c["session_id"], []).append(
                    f"❌ **Draft Cancelled (`{c.get('draft_id')}`):** Your pending request for "
                    f"**{c.get('patient_name')}** with **{c.get('assigned_staff')}** on **{c.get('date')}** "
                    f"({c.get('time_slot')}) was automatically cancelled because that slot was just confirmed "
                    f"for another booking. Please ask me for other open slots!"
                )
        _save_drafts_to_disk()

    return {
        "status": "success",
        "booking_id": booking_id,
        "message": f"Booking {booking_id} confirmed & written under coordinator approval: '{clean_approver}'",
        "approved_by": clean_approver,
        "booking": contract,
        "booking_data": contract,
        "auto_cancelled_drafts": auto_cancelled_drafts
    }


def _validate_bookings_edit(
    headers: List[str],
    new_rows: List[List[Any]],
    existing_rows: List[List[Any]],
    excel_path: str = EXCEL_PATH
) -> None:
    """
    Guards manual Bookings Calendar edits:
      - Booking IDs must be unique.
      - Any added or modified active (non-cancelled) row must not overlap another active booking
        for the same clinician on the same date. Pre-existing rows are not re-litigated.
    """
    col = {h: i for i, h in enumerate(headers)}

    def _get(row: List[Any], name: str) -> Any:
        idx = col.get(name)
        return row[idx] if idx is not None and idx < len(row) else None

    ids = [str(_get(r, "Booking ID")).strip() for r in new_rows if _get(r, "Booking ID") not in (None, "")]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"DUPLICATE BOOKING ID: {', '.join(dupes)} appear more than once. Booking IDs must be unique.")

    try:
        avail_df = load_sheet("Staff Availability", excel_path=excel_path)
    except Exception:
        avail_df = None

    def _staff_key(val: Any) -> str:
        if avail_df is not None and val:
            try:
                row = _resolve_staff_row(avail_df, str(val))
                if row is not None:
                    return str(row.get("Staff ID", "")).strip().lower()
            except ValueError:
                pass
        return _norm_staff_label(val)

    def _fingerprint(row: List[Any]) -> Tuple[str, ...]:
        d = parse_date(_get(row, "Date")) if _get(row, "Date") is not None else None
        return tuple([str(_get(row, h) or "").strip() for h in ("Booking ID", "Time Slot", "Assigned Staff", "Status")] + [str(d)])

    existing_prints = {_fingerprint(r) for r in existing_rows}
    active = []
    for r in new_rows:
        if str(_get(r, "Status") or "").strip().lower() == "cancelled":
            continue
        d_val = _get(r, "Date")
        active.append({
            "row": r,
            "date": parse_date(d_val) if d_val is not None else None,
            "slot": str(_get(r, "Time Slot") or "").strip(),
            "staff": _staff_key(_get(r, "Assigned Staff")),
            "changed": _fingerprint(r) not in existing_prints,
        })

    clashes = []
    for i, a in enumerate(active):
        if not a["changed"] or not (a["date"] and a["slot"] and a["staff"]):
            continue
        for j, b in enumerate(active):
            if i == j or b["date"] != a["date"] or b["staff"] != a["staff"]:
                continue
            if times_overlap(a["slot"], b["slot"]):
                clashes.append(
                    f"{_get(a['row'], 'Booking ID') or '(new row)'} vs {_get(b['row'], 'Booking ID') or '(new row)'} "
                    f"({_get(a['row'], 'Assigned Staff')}, {a['date']}, {a['slot']} / {b['slot']})"
                )
                break
    if clashes:
        raise ValueError("CONFLICT ERROR: Edited bookings would double-book a clinician: " + "; ".join(clashes))


def import_bookings_from_workbook(
    workbook_bytes: bytes,
    approved_by: str,
    excel_path: str = EXCEL_PATH
) -> int:
    """
    Syncs ONLY the 'Bookings Calendar' sheet from an uploaded .xlsx (e.g. edited in Excel / Google Sheets).
    Goes through save_sheet_edits, so it is locked, validated, backed up, and never touches 'Staff Availability'.
    """
    verify_coordinator_approval(approved_by)
    try:
        raw = pd.read_excel(io.BytesIO(workbook_bytes), sheet_name="Bookings Calendar", header=None)
    except ValueError as exc:
        raise ValueError("Uploaded workbook must contain a 'Bookings Calendar' sheet.") from exc
    header_idx = None
    for idx, row in raw.iterrows():
        if "Booking ID" in [str(v).strip() for v in row.values if pd.notna(v)]:
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("Uploaded 'Bookings Calendar' sheet has no 'Booking ID' header row.")
    df = pd.read_excel(io.BytesIO(workbook_bytes), sheet_name="Bookings Calendar", header=header_idx)
    df = df.dropna(subset=["Booking ID"]).copy()
    return save_sheet_edits("Bookings Calendar", df, approved_by=approved_by, excel_path=excel_path)


def save_sheet_edits(
    sheet_name: str,
    edited_df: pd.DataFrame,
    approved_by: str,
    excel_path: str = EXCEL_PATH
) -> int:
    """
    Saves manual coordinator edits strictly for 'Bookings Calendar' back to Excel
    while preserving title rows (1-4), headers (row 5), and never modifying 'Staff Availability'.
    """
    verify_coordinator_approval(approved_by)
    if sheet_name != "Bookings Calendar":
        raise ValueError(
            f"READ-ONLY SHEET ERROR: '{sheet_name}' is read-only and cannot be modified. "
            f"Only 'Bookings Calendar' can be written."
        )
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Database file not found at {excel_path}")

    target_key = "Booking ID"
    import openpyxl

    with _BOOKING_LOCK:
        wb = openpyxl.load_workbook(excel_path)
        try:
            ws = wb[sheet_name]

            header_row_idx = 5
            headers: List[str] = []
            for idx, row in enumerate(ws.iter_rows(min_row=1, max_row=10, values_only=True), start=1):
                vals = [str(v).strip() if v is not None else "" for v in row]
                if target_key in vals:
                    header_row_idx = idx
                    headers = [v for v in vals if v]
                    break

            if not headers:
                headers = [str(c).strip() for c in edited_df.columns]

            # Drop completely empty rows from dynamic data_editor
            clean_rows: List[List[Any]] = []
            for _, row in edited_df.iterrows():
                row_vals = []
                has_any = False
                for col in headers:
                    val = row.get(col, None) if col in edited_df.columns else None
                    if pd.isna(val) or (isinstance(val, str) and not val.strip()):
                        val = None
                    else:
                        has_any = True
                        if sheet_name == "Bookings Calendar" and col == "Date":
                            parsed = parse_date(val)
                            if parsed:
                                val = datetime.combine(parsed, time(0, 0))
                    row_vals.append(val)
                if has_any:
                    clean_rows.append(row_vals)

            existing_rows = [
                list(r[:len(headers)])
                for r in ws.iter_rows(min_row=header_row_idx + 1, values_only=True)
                if any(v is not None and str(v).strip() != "" for v in r)
            ]
            _validate_bookings_edit(headers, clean_rows, existing_rows, excel_path)
            backup_workbook(excel_path)

            # Clear existing data rows below header without touching title/header rows
            max_clear_row = max(ws.max_row, header_row_idx + len(clean_rows))
            for r_idx in range(header_row_idx + 1, max_clear_row + 1):
                for c_idx in range(1, len(headers) + 1):
                    ws.cell(row=r_idx, column=c_idx, value=None)

            for offset, row_vals in enumerate(clean_rows, start=1):
                for c_idx, val in enumerate(row_vals, start=1):
                    cell = ws.cell(row=header_row_idx + offset, column=c_idx, value=val)
                    if sheet_name == "Bookings Calendar" and c_idx == 2 and isinstance(val, datetime):
                        cell.number_format = 'ddd", "dd-mmm-yyyy'

            try:
                wb.save(excel_path)
            except PermissionError as exc:
                raise PermissionError(
                    "EXCEL FILE LOCKED: Please close the Excel calendar file in Microsoft Excel and try again."
                ) from exc
        finally:
            wb.close()

        _SHEET_CACHE.clear()
        return len(clean_rows)


# =========================================================================
# WEEK 3 EXTENSION: 2-3 SLOT PROPOSAL CONVENIENCE WRAPPER
# =========================================================================

def suggest_slots_for_request(
    role: str = "Doctor",
    date_val: Optional[str] = None,
    specialty: Optional[str] = None,
    area: Optional[str] = None,
    preferred_slot: Optional[str] = None
) -> Dict[str, Any]:
    """
    Week 3 Deliverable: High-level helper specifically designed to return 2-3
    conflict-free time slots for a visit request rather than a simple binary yes/no.
    Wraps propose_slot() to provide structured slot recommendations.
    """
    candidates = propose_slot(
        role=role,
        specialty=specialty,
        date=date_val,
        area=area,
        slot=preferred_slot
    )
    return {
        "milestone": "Week 3",
        "date": date_val,
        "role": role,
        "total_available": len(candidates),
        "candidates": candidates
    }
