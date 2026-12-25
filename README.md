# SentinelOps
AI Safety Monitoring System for factories.

## Problem
Workers enter danger zones near machines and get injured.

## Solution
Live camera + YOLO AI detects persons. If a person enters
the red danger zone, instant ALERT with red border.

## Features
- Live person detection
- Danger zone alert
- Person count, alert count, live clock

## How to run
pip install -r requirements.txt
python step4_final.py

## Steps
step1_camera.py - live camera
step2_person.py - person detection
step3_danger_zone.py - danger zone alert
step4_final.py - final dashboard