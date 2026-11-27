# nlp_extractor.py
# NLP step: turn raw OCR lines into structured event details.

import re
import datetime
import dateparser
import spacy

_nlp = None  # spaCy model, loaded once


def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError(
                "spaCy model not found. Run: python -m spacy download en_core_web_sm"
            )
    return _nlp


# ---------- Patterns (my own rules) ----------

MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
         r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")

DATE_PATTERNS = [
    # 12 Dec, 12th December 2026
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?[\s\-]*(?:of\s+)?{MONTH}\b\.?,?(?:\s*\d{{4}})?", re.I),
    # December 12, Dec 12th 2026
    re.compile(rf"\b{MONTH}\b\.?\s*\d{{1,2}}(?!\d)(?:st|nd|rd|th)?(?:,?\s*\d{{4}})?", re.I),
    # 12/12/2026, 12-12-26 (Indian style: day first)
    re.compile(r"\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b"),
]

AMPM_TIME = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?![a-z])", re.I)
TIME_24H = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")

EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")

VENUE_WORDS = {"hall", "auditorium", "lab", "laboratory", "room", "block",
               "campus", "ground", "library", "centre", "center", "stadium", "arena"}

ORGANISER_PHRASES = ["organised by", "organized by", "presented by"]
ORGANISER_WORDS = {"club", "association", "society", "cell"}

EVENT_TYPES = ["Workshop", "Seminar", "Competition", "Cultural",
               "Sports", "Placement/Career", "General Notice"]

EVENT_KEYWORDS = {
    "Workshop": {"workshop", "training", "bootcamp"},
    "Seminar": {"seminar", "webinar", "lecture", "talk", "conference", "symposium"},
    "Competition": {"competition", "contest", "hackathon", "quiz", "challenge", "debate"},
    "Cultural": {"cultural", "fest", "festival", "dance", "music", "singing", "drama"},
    "Sports": {"sport", "sports", "cricket", "football", "tournament", "marathon", "athletics"},
    "Placement/Career": {"placement", "recruitment", "drive", "internship", "job", "interview"},
}


# ---------- Small helper functions ----------

def find_date_text(text):
    """Return the earliest date-like text found, or None."""
    matches = [p.search(text) for p in DATE_PATTERNS]
    matches = [m for m in matches if m]
    if not matches:
        return None
    return min(matches, key=lambda m: m.start()).group(0)


def find_date(text):
    """Find a date in the text and convert it to a real date object."""
    date_text = find_date_text(text)
    if date_text is None:
        return None
    # remove 'st', 'nd', 'rd', 'th' and 'of' so the parser is not confused
    date_text = re.sub(r"(?<=\d)(?:st|nd|rd|th)", "", date_text, flags=re.I)
    date_text = re.sub(r"\bof\b", "", date_text, flags=re.I)
    parsed = dateparser.parse(
        date_text,
        settings={"DATE_ORDER": "DMY", "PREFER_DATES_FROM": "future"},
    )
    return parsed.date() if parsed else None


def find_times(text):
    """Return up to two times (start, end) found in the text."""
    times = []
    for match in AMPM_TIME.finditer(text):
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        period = match.group(3).lower().replace(".", "")
        if hour < 1 or hour > 12 or minute > 59:
            continue
        if period == "pm" and hour < 12:
            hour += 12
        if period == "am" and hour == 12:
            hour = 0
        times.append(datetime.time(hour, minute))

    if not times:  # fall back to 24-hour format like 14:30
        for match in TIME_24H.finditer(text):
            times.append(datetime.time(int(match.group(1)), int(match.group(2))))
    return times[:2]


def find_phones(text):
    phones = [re.sub(r"[\s-]", "", p) for p in PHONE_PATTERN.findall(text)]
    return list(dict.fromkeys(phones))  # remove duplicates, keep order


def find_emails(text):
    return list(dict.fromkeys(EMAIL_PATTERN.findall(text)))


def is_detail_line(text):
    """True for lines holding a date, time, phone or email (not a title)."""
    return bool(find_date_text(text) or AMPM_TIME.search(text)
                or EMAIL_PATTERN.search(text) or PHONE_PATTERN.search(text))


def find_title(lines):
    """
    Guess the title: the largest text on the poster (CV gives us text height).
    Lines with similar height next to each other are joined (max 2 lines).
    """
    candidates = [l for l in lines if len(l["text"]) >= 4 and not is_detail_line(l["text"])]
    if not candidates:
        return ""
    tallest = max(l["height"] for l in candidates)
    big_lines = [l for l in candidates if l["height"] >= 0.8 * tallest]
    big_lines = sorted(big_lines, key=lambda l: l["top"])[:2]
    return " ".join(l["text"] for l in big_lines).strip()


def find_event_type(doc):
    """Count keyword matches using spaCy tokens and lemmas; highest count wins."""
    words = set()
    for token in doc:
        words.add(token.text.lower())
        words.add(token.lemma_.lower())

    best_type, best_count = "General Notice", 0
    for event_type, keywords in EVENT_KEYWORDS.items():
        count = len(words & keywords)
        if count > best_count:
            best_type, best_count = event_type, count
    return best_type


def find_venue(texts, doc):
    # Rule 1: a line that says "Venue: ..."
    for line in texts:
        if "venue" in line.lower():
            after = re.split(r"(?i)venue", line, maxsplit=1)[-1].strip(" :-")
            if after:
                return after
    # Rule 2: a line containing a place word such as hall, lab, auditorium
    for line in texts:
        words = set(re.findall(r"[a-z]+", line.lower()))
        if words & VENUE_WORDS:
            return line
    # Rule 3: spaCy found a facility / place / location entity
    for ent in doc.ents:
        if ent.label_ in ("FAC", "GPE", "LOC"):
            return ent.text
    return ""


def find_organizer(texts, doc):
    for line in texts:
        low = line.lower()
        for phrase in ORGANISER_PHRASES:
            if phrase in low:
                after = line[low.index(phrase) + len(phrase):].strip(" :-")
                if after:
                    return after
    for line in texts:
        low = line.lower()
        if "department of" in low or set(re.findall(r"[a-z]+", low)) & ORGANISER_WORDS:
            return line
    for ent in doc.ents:
        if ent.label_ == "ORG":
            return ent.text
    return ""


# ---------- Main function used by the app ----------

def extract_event(lines):
    """Take the OCR lines and return a dictionary of event details."""
    texts = [line["text"] for line in lines]
    full_text = "\n".join(texts)

    # Posters are often ALL CAPS, which confuses spaCy, so convert those lines to Title Case
    ner_text = "\n".join(t.title() if t.isupper() else t for t in texts)
    doc = get_nlp()(ner_text)

    times = find_times(full_text)
    return {
        "title": find_title(lines),
        "event_type": find_event_type(doc),
        "date": find_date(full_text),
        "start_time": times[0] if len(times) > 0 else None,
        "end_time": times[1] if len(times) > 1 else None,
        "venue": find_venue(texts, doc),
        "organizer": find_organizer(texts, doc),
        "phones": find_phones(full_text),
        "emails": find_emails(full_text),
    }
