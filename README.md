# SentinelOps

AI Safety Monitoring System for factories.

## Problem
Workers enter danger zones near machines and get injured. Many also work without a safety helmet.

## Solution
Live camera + YOLO AI detects persons and helmets. If a person enters the red danger zone, or is seen without a helmet, instant ALERT with red border and sound.

## Features
- Live person detection
- Helmet / no-helmet detection
- Danger zone alert
- Person count, helmet count, alert count, live clock
- Alert sound

## How to run
pip install -r requirements.txt

python step6_final.py

## Steps
- step1_camera.py - live camera
- step2_person.py - person detection
- step3_danger_zone.py - danger zone alert
- step4_final.py - dashboard
- step5_real.py - helmet detection
- step6_final.py - person + helmet + danger zone combined

- **step7_siren.py**: Plays a siren when someone enters the danger zone or has no helmet. The siren rings for 3 seconds, then stops on its own.
- **step8_snapshot.py**: Same as step7, plus it saves a snapshot photo with the date and time whenever an alert starts.
