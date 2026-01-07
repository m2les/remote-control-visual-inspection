# Remote Control Visual Inspection System

System wizyjnej kontroli poprawności montażu pilota TV,
opracowany jako proof of concept na platformie Raspberry Pi.

## Główne cechy
- segmentacja i wyrównanie obiektu względem wzorca,
- detekcja i porównanie przycisków (ROI),
- regułowy system decyzyjny (hard/soft rules),
- praca na Raspberry Pi + kamera,
- sygnalizacja LED (OK / NOK),
- sterowanie klawiaturą membranową 4x4.

## Technologie
- Python 3
- OpenCV
- NumPy, SciPy
- Raspberry Pi GPIO
- Picamera2

## Uruchomienie (tryb testowy)
```bash
python3 remote_control_inspection.py

