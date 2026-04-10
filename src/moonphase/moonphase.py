import ephem
from datetime import datetime, date

EPHEM_MIN_DATE = date(1, 1, 1)
EPHEM_MAX_DATE = date(2100, 12, 31)

def get_accurate_moon_phase(target_date):
    # Normalize: accept both date and datetime
    if isinstance(target_date, datetime):
        target_date = target_date.date()

    if not (EPHEM_MIN_DATE <= target_date <= EPHEM_MAX_DATE):
        return {"cycle_progress": None, "illumination_percent": None}

    try:
        ephem_date     = ephem.Date(target_date)
        prev_new_moon  = ephem.previous_new_moon(ephem_date)
        next_new_moon  = ephem.next_new_moon(ephem_date)
        lunation       = (ephem_date - prev_new_moon) / (next_new_moon - prev_new_moon)
        moon           = ephem.Moon(ephem_date)

        return {
            "cycle_progress":       round(float(lunation), 4),
            "illumination_percent": round(float(moon.phase), 2),
        }
    except Exception:
        return {"cycle_progress": None, "illumination_percent": None}