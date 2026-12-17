# ergminer-gui

Streamlit GUI for [ERGminer](https://github.com/zeyde-eng/ergminer): load an event
log, mine an Event Relationship Graph (ERG), inspect state variables, run
playback / conformance checks, and replay the log next to a simulation run,
animated on the mined ERG.

**Live app:** <https://ergminer.com>

## Run locally

```bash
pip install -r requirements.txt
python run.py          # or: streamlit run app.py
```

`run.py` shuts the server down automatically when the browser tab is closed.
