# app.py
# SuchnaLens - poster to calendar event extractor
# Run with:  streamlit run app.py

import datetime
import pandas as pd
import streamlit as st

from modules.preprocess import load_image, preprocess_image
from modules.ocr_reader import read_text, draw_boxes
from modules.nlp_extractor import extract_event, EVENT_TYPES
from modules.exporter import make_ics, history_to_csv

st.set_page_config(page_title="SuchnaLens", layout="wide")

# Session state keeps data while the app reruns after every click
if "history" not in st.session_state:
    st.session_state["history"] = []
if "scan_id" not in st.session_state:
    st.session_state["scan_id"] = 0


# ---------------- Pipeline ----------------

def run_pipeline(uploaded, use_binary, min_conf):
    """CV (clean + OCR) followed by NLP (extract details). Stores the result."""
    try:
        with st.spinner("Cleaning the image and reading text..."):
            image = load_image(uploaded.getvalue())
            stages = preprocess_image(image)
            ocr_input = stages["binary"] if use_binary else stages["enhanced"]
            lines = read_text(ocr_input, min_conf)

        if len(lines) == 0:
            st.error("No readable text found. Try a clearer photo or lower the confidence slider.")
            return

        with st.spinner("Extracting event details..."):
            event = extract_event(lines)

    except ValueError as err:
        st.error(str(err))
        return
    except Exception as err:
        st.error(f"Something went wrong: {err}")
        return

    st.session_state["scan_id"] += 1
    st.session_state["current"] = {
        "file_name": uploaded.name,
        "stages": stages,
        "boxed": draw_boxes(stages["original"], lines),
        "lines": lines,
        "event": event,
    }


# ---------------- Pages ----------------

def show_home():
    st.title("SuchnaLens")
    st.subheader("Turn a photo of a poster or notice into a calendar event")
    st.write(
        "Event details on notice boards are locked inside images. "
        "SuchnaLens reads the poster, finds the title, date, time and venue, "
        "and lets you save the event to your calendar."
    )
    st.markdown("**How it works**")
    st.markdown(
        "1. **Computer Vision (OpenCV):** the photo is cleaned (grayscale, denoising, contrast, thresholding).\n"
        "2. **Text reading (pretrained OCR):** text lines are detected and read, with a confidence score.\n"
        "3. **NLP (spaCy, dateparser, regex):** the text is analysed to find event details.\n"
        "4. **Output:** you review and correct the result, then download a `.ics` calendar file."
    )
    st.markdown("**What is pretrained and what is my own work**")
    st.table(pd.DataFrame({
        "Part": ["Image cleaning", "Text reading (OCR)", "Entities and lemmas", "Date parsing",
                 "Title, venue, time, phone, email rules", "Interface, history, export"],
        "Source": ["OpenCV, my own pipeline", "RapidOCR, pretrained models", "spaCy, pretrained model",
                   "dateparser library + my patterns", "My own Python code", "My own code (Streamlit, Pandas)"],
    }))
    st.info("Open **Scan a Poster** in the left menu to begin.")


def show_scan_page():
    st.header("Scan a poster")
    uploaded = st.file_uploader("Upload a poster or notice (JPG or PNG)", type=["jpg", "jpeg", "png"])

    col_a, col_b = st.columns(2)
    use_binary = col_a.checkbox("Use black-and-white (thresholded) image for OCR", value=False)
    min_conf = col_b.slider("Minimum OCR confidence", 0.3, 0.9, 0.5, 0.05)

    if uploaded is not None and st.button("Extract event details"):
        run_pipeline(uploaded, use_binary, min_conf)

    if "current" in st.session_state:
        show_results(st.session_state["current"])


def show_results(current):
    st.divider()
    st.subheader(f"Results for: {current['file_name']}")
    event = current["event"]
    sid = st.session_state["scan_id"]   # makes widget keys unique for each scan

    left, right = st.columns(2)

    # ----- Left: Computer Vision output -----
    with left:
        st.markdown("**Computer Vision output**")
        tabs = st.tabs(["Original", "Enhanced", "Black and white", "Detected text"])
        tabs[0].image(current["stages"]["original"], channels="BGR")
        tabs[1].image(current["stages"]["enhanced"])
        tabs[2].image(current["stages"]["binary"])
        tabs[3].image(current["boxed"], channels="BGR")

    # ----- Right: NLP output (editable, because OCR can make mistakes) -----
    with right:
        st.markdown("**NLP output (check and correct before saving)**")
        title = st.text_input("Event title", value=event["title"], key=f"title_{sid}")
        event_type = st.selectbox("Event type", EVENT_TYPES,
                                  index=EVENT_TYPES.index(event["event_type"]), key=f"type_{sid}")

        if event["date"] is None:
            st.warning("Date was not found automatically. Please select it.")
        date_value = st.date_input("Date", value=event["date"] or datetime.date.today(), key=f"date_{sid}")

        if event["start_time"] is None:
            st.warning("Time was not found automatically. Please set it.")
        start_default = event["start_time"] or datetime.time(10, 0)
        end_default = event["end_time"] or (
            datetime.datetime.combine(datetime.date.today(), start_default)
            + datetime.timedelta(hours=1)).time()

        time_a, time_b = st.columns(2)
        start_time = time_a.time_input("Start time", value=start_default, key=f"start_{sid}")
        end_time = time_b.time_input("End time", value=end_default, key=f"end_{sid}")

        venue = st.text_input("Venue", value=event["venue"], key=f"venue_{sid}")
        organizer = st.text_input("Organizer", value=event["organizer"], key=f"org_{sid}")
        contact = st.text_input("Contact (phone / email)",
                                value=", ".join(event["phones"] + event["emails"]), key=f"contact_{sid}")

        # Input validation before export
        is_valid = True
        if not title.strip():
            st.error("Title cannot be empty.")
            is_valid = False
        if end_time <= start_time:
            st.error("End time must be after start time.")
            is_valid = False

        if is_valid:
            description = f"Type: {event_type}\nOrganizer: {organizer}\nContact: {contact}\nCreated with SuchnaLens"
            ics_text = make_ics(title, date_value, start_time, end_time, venue, description)

            save_col, download_col = st.columns(2)
            if save_col.button("Save to history", key=f"save_{sid}"):
                st.session_state["history"].append({
                    "Saved at": datetime.datetime.now().strftime("%d-%m-%Y %H:%M"),
                    "File": current["file_name"],
                    "Title": title,
                    "Type": event_type,
                    "Date": date_value.strftime("%d-%m-%Y"),
                    "Start": start_time.strftime("%H:%M"),
                    "End": end_time.strftime("%H:%M"),
                    "Venue": venue,
                    "Organizer": organizer,
                    "Contact": contact,
                })
                st.success("Saved to history.")
            download_col.download_button("Download .ics calendar file", data=ics_text,
                                         file_name="event.ics", mime="text/calendar",
                                         key=f"download_{sid}")

    with st.expander("Raw OCR text with confidence"):
        table = pd.DataFrame({
            "Text": [l["text"] for l in current["lines"]],
            "Confidence": [round(l["confidence"], 2) for l in current["lines"]],
            "Text height (px)": [round(l["height"]) for l in current["lines"]],
        })
        st.dataframe(table)


def show_history():
    st.header("History (this session)")
    history = st.session_state["history"]
    if not history:
        st.info("No events saved yet. Scan a poster and click 'Save to history'.")
        return
    st.dataframe(pd.DataFrame(history))
    st.download_button("Download history as CSV", data=history_to_csv(history),
                       file_name="suchnalens_history.csv", mime="text/csv")
    if st.button("Clear history"):
        st.session_state["history"] = []
        st.rerun()
    st.caption("History is kept only while the app is open. It is cleared when you refresh the page.")


def show_about():
    st.header("Limitations and responsible use")
    st.markdown(
        "**Limitations**\n"
        "- OCR can misread stylised fonts, low-resolution photos, glare and curved posters.\n"
        "- Only English text is supported.\n"
        "- Extraction is rule-based, so unusual layouts or date formats may be missed.\n"
        "- If only one time is printed, the end time is a placeholder that you should correct.\n"
        "- If the year is missing from the date, the next upcoming occurrence is assumed.\n"
        "- The title is guessed from the biggest text, which may not always be the real title.\n\n"
        "**Responsible use**\n"
        "- Always check the extracted details against the original poster before relying on them.\n"
        "- Everything is processed on your own computer after installation; images are not uploaded anywhere.\n"
        "- Avoid scanning notices containing personal data that you do not have permission to process."
    )


# ---------------- Navigation ----------------

page = st.sidebar.radio("Menu", ["Home", "Scan a Poster", "History", "About and Limitations"])
st.sidebar.caption("SuchnaLens: BCA (AI and ML) project")

if page == "Home":
    show_home()
elif page == "Scan a Poster":
    show_scan_page()
elif page == "History":
    show_history()
else:
    show_about()
