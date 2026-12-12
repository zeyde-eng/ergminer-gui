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

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub (`zeyde-eng/ergminer-gui`).
2. At <https://share.streamlit.io> choose **Create app → Deploy a public app from GitHub**:
   - Repository: `zeyde-eng/ergminer-gui`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: `ergminer` → `https://ergminer.streamlit.app`
   - Advanced settings → Python version: 3.12
3. Deploy. Cloud installs `requirements.txt` and reads `.streamlit/config.toml`
   (theme and toolbar settings). No secrets are needed.

The subdomain can be changed later under the app's **Settings → General**.

## Point ergminer.com at the app

Streamlit Community Cloud only serves apps on `*.streamlit.app`; it can't host
a custom domain. To make `ergminer.com` the address people use, set up URL
forwarding at the domain's registrar or DNS provider:

| From                      | To                               | Type          |
|---------------------------|----------------------------------|---------------|
| `ergminer.com`            | `https://ergminer.streamlit.app` | 301 permanent |
| `www.ergminer.com`        | `https://ergminer.streamlit.app` | 301 permanent |

Most registrars (Namecheap, GoDaddy, Porkbun, Cloudflare redirect rules, etc.)
call this "URL redirect" or "forwarding". Do **not** use a CNAME to
`ergminer.streamlit.app`: Streamlit won't serve the app for a foreign host name
and there will be no valid TLS certificate for it.

Visitors who go to `ergminer.com` land on `ergminer.streamlit.app`, and the address
bar shows the `streamlit.app` URL. If the address bar must keep showing
`ergminer.com`, host a small page there that embeds the app in a full-page
iframe using `https://ergminer.streamlit.app/?embed=true`, or move to a host
that supports custom domains (e.g. a VM or container behind your own domain).
