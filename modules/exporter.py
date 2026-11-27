# exporter.py
# Export helpers: calendar (.ics) file and history CSV.

import uuid
import datetime
import pandas as pd


def _escape(text):
    """The .ics format needs these characters escaped."""
    return (text.replace("\\", "\\\\").replace(";", "\\;")
                .replace(",", "\\,").replace("\n", "\\n"))


def make_ics(title, date, start_time, end_time, venue="", description=""):
    """Build the text of an .ics calendar file for one event."""
    start = datetime.datetime.combine(date, start_time)
    end = datetime.datetime.combine(date, end_time)
    if end <= start:
        raise ValueError("End time must be after start time.")

    stamp_format = "%Y%m%dT%H%M%S"
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//SuchnaLens//BCA Project//EN",
        "BEGIN:VEVENT",
        f"UID:{uuid.uuid4()}@suchnalens",
        f"DTSTAMP:{datetime.datetime.now().strftime(stamp_format)}",
        f"DTSTART:{start.strftime(stamp_format)}",
        f"DTEND:{end.strftime(stamp_format)}",
        f"SUMMARY:{_escape(title)}",
        f"LOCATION:{_escape(venue)}",
        f"DESCRIPTION:{_escape(description)}",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return "\r\n".join(lines) + "\r\n"


def history_to_csv(history):
    """Convert the list of saved events into CSV bytes for download."""
    return pd.DataFrame(history).to_csv(index=False).encode("utf-8")
