# Pickleball Coach

Upload a singles or doubles match, choose a player, and get coaching on positioning, shot choice,
where to go when opponents hit, and where the ball meets the paddle. Everything runs on your computer.

## Run it

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python src/app.py

Open http://127.0.0.1:5050. The first start after installing can take several minutes.
The detection models (about 40 MB) download on first use.

## Filming

- Tripod behind a baseline, as high as possible, all four corners visible, camera never moves.
- One game per video, because players are identified by their side of the net.
- 60 frames a second or more, with sound.

## What is measured and what is estimated

- **Player position**: measured from the court corners you mark.
- **Hits**: ball path near a player's wrist, combined with the sound of the paddle.
- **Shot type and speed**: estimated from position and time between hits. You can correct types in the report.
- **Paddle contact**: shown only when the video is clear enough; otherwise mark it yourself.
- **Advice**: fixed coaching rules in `src/coach/feedback.py`, with thresholds you can tune.

## Code

`src/app.py` server · `src/static/index.html` page · `src/coach/` court geometry, vision, shots, feedback

Tests: `.venv/bin/python -m pytest`
