# ergminer-gui

Streamlit GUI for [ERGminer](https://github.com/zeyde-eng/ERG_miner): load an event
log, mine an Event Relationship Graph (ERG), inspect state variables, and run
playback / conformance checks.

**Live app:** <https://ergminer.com>

## Run locally

```bash
pip install -r requirements.txt
python run.py          # or: streamlit run app.py
```

`run.py` shuts the server down automatically when the browser tab is closed.
