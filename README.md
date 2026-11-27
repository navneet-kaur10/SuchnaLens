# SuchnaLens

Turns a photo of a poster or notice into a calendar event (.ics file).

## Install (Windows 11, Python 3.11 recommended)
1. Double-click `setup.bat` (needs internet once).
2. Double-click `run.bat`. The app opens in your browser.

## Manual commands
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

## Files
- app.py: the interface (Streamlit)
- modules/preprocess.py: image cleaning (OpenCV)
- modules/ocr_reader.py: text reading (RapidOCR, pretrained)
- modules/nlp_extractor.py: event details from text (spaCy, dateparser, regex)
- modules/exporter.py: .ics and CSV export
