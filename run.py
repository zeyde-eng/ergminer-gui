"""Launcher for the ERGminer Streamlit GUI.

Run this file (e.g. with the VS Code play button) to start the app.
The server shuts down automatically when the browser tab is closed.
"""

import os
import sys
import threading
import time

from streamlit.runtime import Runtime
from streamlit.web import cli as stcli


def exit_when_browser_closed(grace_s: float = 5.0) -> None:
    """Stop the server once no browser tab has been connected for *grace_s*
    seconds (the grace period covers page refreshes)."""
    seen_session = False
    idle_since = None
    while True:
        time.sleep(1)
        if not Runtime.exists():  # server not started yet
            continue
        # Note: uses Streamlit's internal session manager (not a public API).
        active = Runtime.instance()._session_mgr.num_active_sessions()
        if active > 0:
            seen_session, idle_since = True, None
        elif not seen_session:  # browser hasn't connected yet
            continue
        elif idle_since is None:
            idle_since = time.time()
        elif time.time() - idle_since > grace_s:
            print("Browser closed - shutting down ERGminer GUI.")
            os._exit(0)


if __name__ == "__main__":
    # Path to app.py next to this file, so it works from any working directory.
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    # Run from the project folder so .streamlit/config.toml (theme) is picked up.
    os.chdir(os.path.dirname(app))
    threading.Thread(target=exit_when_browser_closed, daemon=True).start()
    sys.argv = ["streamlit", "run", app]
    sys.exit(stcli.main())
