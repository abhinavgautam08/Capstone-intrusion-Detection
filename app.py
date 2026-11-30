import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
ALERT_FILE = ROOT_DIR / "latest_alert.json"
MODEL_FILE = ROOT_DIR / "best_ids_model.pth"

st.set_page_config(
    page_title="AI Hybrid Threat Monitor",
    page_icon=":material/security:",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helpers & optional module loading
# ---------------------------------------------------------------------------

def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def load_dotenv_safe() -> None:
    if has_module("dotenv"):
        from dotenv import load_dotenv
        load_dotenv(ROOT_DIR / ".env")


load_dotenv_safe()


def normalize_domain(domain: str) -> str:
    cleaned = domain.lower().strip().rstrip(".")
    if cleaned.startswith("www."):
        cleaned = cleaned[4:]
    return cleaned


def analyze_packet_local(
    src_ip: str,
    dst_ip: str,
    protocol: str,
    confidence: float,
    frame_no: int | None = None,
) -> dict:
    try:
        from ai_analyzer import analyze_packet
        return analyze_packet(
            src_ip=src_ip,
            dst_ip=dst_ip,
            protocol=protocol,
            confidence=confidence,
            frame_no=frame_no,
        )
    except Exception:
        conf_pct = round(confidence * 100, 2)
        if confidence >= 0.95:
            severity = "CRITICAL"
        elif confidence >= 0.90:
            severity = "HIGH"
        elif confidence >= 0.80:
            severity = "MEDIUM"
        else:
            severity = "LOW"
        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "frame": frame_no,
            "source": src_ip,
            "destination": dst_ip,
            "protocol": protocol,
            "confidence": conf_pct,
            "severity": severity,
            "reason": f"Detected abnormal {protocol} traffic pattern.",
            "action": "Investigate the source host and compare against baseline.",
        }


def explain_alert_local(src_ip: str, dst_ip: str, protocol: str, confidence: float) -> dict:
    try:
        from explainer import explain_alert
        return explain_alert(src_ip, dst_ip, protocol, confidence)
    except Exception:
        return {
            "severity": "HIGH" if confidence >= 0.9 else ("MEDIUM" if confidence >= 0.75 else "LOW"),
            "explanation": "Traffic deviates from normal baseline.",
            "action": "Monitor or inspect the source host.",
        }


def check_domain_vt(domain: str, api_key: str) -> dict:
    if not api_key:
        return {
            "status": "ERROR",
            "domain": domain,
            "reason": "VirusTotal API key is not configured.",
        }

    norm = normalize_domain(domain)
    if not has_module("requests"):
        return {
            "status": "ERROR",
            "domain": norm,
            "reason": "The 'requests' package is not installed. Run: pip install requests",
        }

    import requests

    url = f"https://www.virustotal.com/api/v3/domains/{norm}"
    try:
        resp = requests.get(url, headers={"x-apikey": api_key}, timeout=10)
        if resp.status_code == 404:
            return {
                "status": "UNKNOWN",
                "domain": norm,
                "malicious": 0,
                "suspicious": 0,
                "harmless": 0,
                "undetected": 0,
                "reputation": 0,
                "reason": "Domain not found in VirusTotal.",
            }
        if resp.status_code == 429:
            return {
                "status": "ERROR",
                "domain": norm,
                "reason": "VirusTotal API rate limit exceeded.",
            }
        if resp.status_code != 200:
            return {
                "status": "ERROR",
                "domain": norm,
                "reason": f"VirusTotal API returned HTTP {resp.status_code}.",
            }

        attrs = resp.json().get("data", {}).get("attributes", {})
        stats = attrs.get("last_analysis_stats", {})
        malicious = stats.get("malicious", 0)
        suspicious = stats.get("suspicious", 0)
        harmless = stats.get("harmless", 0)
        undetected = stats.get("undetected", 0)
        reputation = attrs.get("reputation", 0)

        if malicious >= 4:
            status = "MALICIOUS"
        elif malicious >= 2 or suspicious >= 3:
            status = "SUSPICIOUS"
        elif malicious == 1:
            status = "REVIEW"
        elif harmless >= 3:
            status = "SAFE"
        else:
            status = "UNKNOWN"

        return {
            "status": status,
            "domain": norm,
            "malicious": malicious,
            "suspicious": suspicious,
            "harmless": harmless,
            "undetected": undetected,
            "reputation": reputation,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "domain": norm,
            "reason": f"Request failed: {exc}",
        }


def load_latest_alert() -> dict | None:
    if not ALERT_FILE.exists():
        return None
    try:
        with open(ALERT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_alert(payload: dict) -> None:
    ALERT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ALERT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)


def record_history(entry: dict) -> None:
    history: list[dict] = st.session_state.alert_history
    if not history or history[0] != entry:
        history.insert(0, entry)
        st.session_state.alert_history = history[:50]


@st.cache_resource
def load_ids_model():
    if not has_module("torch") or not MODEL_FILE.exists():
        return None
    import torch
    import torch.nn as nn

    class CNN_BiLSTM_Attn_IDS(nn.Module):
        def __init__(self, input_dim: int, seq_len: int, num_classes: int):
            super().__init__()
            self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(64)
            self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(128)
            self.dropout_cnn = nn.Dropout(0.3)
            self.lstm = nn.LSTM(
                input_size=128,
                hidden_size=128,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout_lstm = nn.Dropout(0.4)
            self.attn = nn.Linear(256, 1)
            self.fc1 = nn.Linear(256, 128)
            self.fc2 = nn.Linear(128, 1)

        def forward(self, x):
            x = x.permute(0, 2, 1)
            x = torch.relu(self.bn1(self.conv1(x)))
            x = torch.relu(self.bn2(self.conv2(x)))
            x = self.dropout_cnn(x)
            x = x.permute(0, 2, 1)
            lstm_out, _ = self.lstm(x)
            lstm_out = self.dropout_lstm(lstm_out)
            attn_weights = torch.softmax(self.attn(lstm_out).squeeze(-1), dim=1)
            context = torch.sum(lstm_out * attn_weights.unsqueeze(-1), dim=1)
            x = torch.relu(self.fc1(context))
            return self.fc2(x)

    model = CNN_BiLSTM_Attn_IDS(input_dim=42, seq_len=50, num_classes=2)
    model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu"))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

if "alert_history" not in st.session_state:
    st.session_state.alert_history = []

if "vt_api_key" not in st.session_state:
    st.session_state.vt_api_key = os.getenv("VIRUSTOTAL_API_KEY", "")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Configuration", anchor=False)
    vt_key_input = st.text_input(
        "VirusTotal API key",
        value=st.session_state.vt_api_key,
        type="password",
        help="Loaded from .env (VIRUSTOTAL_API_KEY) if present.",
    )
    if vt_key_input != st.session_state.vt_api_key:
        st.session_state.vt_api_key = vt_key_input

    auto_refresh = st.toggle("Auto-refresh live alerts (5s)", value=False)
    alert_threshold = st.slider(
        "IDS alert threshold",
        min_value=0.50,
        max_value=0.99,
        value=0.80,
        step=0.01,
    )

    st.divider()
    st.caption("Environment status")
    tshark_found = shutil.which("tshark") is not None
    st.markdown(
        f"- **PyTorch:** {'Ready' if has_module('torch') else 'Not installed'}\n"
        f"- **PyShark:** {'Ready' if has_module('pyshark') else 'Not installed'}\n"
        f"- **TShark:** {'Ready' if tshark_found else 'Not found'}\n"
        f"- **IDS weights:** {'Found' if MODEL_FILE.exists() else 'Missing'}\n"
        f"- **VirusTotal key:** {'Set' if st.session_state.vt_api_key else 'Not set'}"
    )


# ---------------------------------------------------------------------------
# Header & Navigation
# ---------------------------------------------------------------------------

st.title(":material/security: AI Hybrid Real-Time Threat Monitor", anchor=False)
st.caption(
    "All-in-one dashboard for CNN-BiLSTM-Attention network intrusion detection, "
    "DNS website reputation intelligence, and alert analysis."
)

view = st.segmented_control(
    "Workspace",
    options=[
        "Live alerts",
        "Website reputation",
        "Network intrusion & AI",
        "System & CLI",
    ],
    default="Live alerts",
    label_visibility="collapsed",
)


# ---------------------------------------------------------------------------
# View 1: Live Alerts Overview
# ---------------------------------------------------------------------------

def render_live_alerts():
    alert = load_latest_alert()

    if alert:
        record_history(alert)
        is_intrusion = "confidence" in alert and "source" in alert

        if is_intrusion:
            sev = alert.get("severity", "MEDIUM")
            if sev in ("CRITICAL", "HIGH"):
                st.error(
                    f"Source `{alert.get('source')}` -> `{alert.get('destination')}` "
                    f"({alert.get('protocol')}, confidence {alert.get('confidence')}%)",
                    title=f"AI intrusion alert ({sev})",
                    icon=":material/gpp_bad:",
                )
            else:
                st.warning(
                    f"Source `{alert.get('source')}` -> `{alert.get('destination')}` "
                    f"({alert.get('protocol')}, confidence {alert.get('confidence')}%)",
                    title=f"Network anomaly ({sev})",
                    icon=":material/warning:",
                )

            with st.container(horizontal=True):
                st.metric("Severity", sev, border=True)
                st.metric("Confidence", f"{alert.get('confidence', 0)}%", border=True)
                st.metric("Protocol", alert.get("protocol", "N/A"), border=True)
                st.metric("Frame", str(alert.get("frame", "N/A")), border=True)

            with st.container(border=True):
                st.subheader("AI packet analysis", anchor=False)
                st.markdown(
                    f"**Timestamp:** `{alert.get('timestamp', 'Unknown')}`  \n"
                    f"**Source:** `{alert.get('source', 'Unknown')}` → "
                    f"**Destination:** `{alert.get('destination', 'Unknown')}`"
                )
                st.info(alert.get("reason", "No explanation available."), title="Analysis")
                st.warning(alert.get("action", "Continue monitoring."), title="Recommended action")

        else:
            status = alert.get("status", "UNKNOWN")
            domain = alert.get("domain", "Unknown")
            if status == "MALICIOUS":
                st.error(
                    f"Domain `{domain}` flagged by {alert.get('malicious', 0)} engines.",
                    title="Malicious website detected",
                    icon=":material/dangerous:",
                )
            elif status == "SUSPICIOUS":
                st.warning(
                    f"Domain `{domain}` has suspicious indicators.",
                    title="Suspicious website detected",
                    icon=":material/warning:",
                )
            elif status == "SAFE":
                st.success(
                    f"Domain `{domain}` is classified as safe.",
                    title="Safe website",
                    icon=":material/verified_user:",
                )
            else:
                st.info(
                    f"Domain `{domain}` status: {status}",
                    title="Website analysis",
                    icon=":material/info:",
                )

            with st.container(horizontal=True):
                st.metric("Threat status", status, border=True)
                st.metric("Malicious", alert.get("malicious", 0), border=True)
                st.metric("Suspicious", alert.get("suspicious", 0), border=True)
                st.metric("Reputation", alert.get("reputation", 0), border=True)

            with st.container(border=True):
                st.subheader("Latest website analysis", anchor=False)
                c1, c2 = st.columns(2)
                c1.markdown(
                    f"**Domain:** `{domain}`  \n"
                    f"**Time:** `{alert.get('timestamp', 'Unknown')}`  \n"
                    f"**Status:** `{status}`"
                )
                c2.markdown(
                    f"**Harmless:** `{alert.get('harmless', 0)}`  \n"
                    f"**Undetected:** `{alert.get('undetected', 0)}`"
                )
    else:
        st.success(
            "No active alerts recorded in `latest_alert.json` yet. "
            "Use the Website reputation or Network intrusion & AI tabs to test detections, "
            "or start the live monitors.",
            title="System monitoring",
            icon=":material/check_circle:",
        )

    if st.session_state.alert_history:
        with st.container(border=True):
            col_h, col_b = st.columns([4, 1], vertical_alignment="center")
            col_h.subheader("Session alert history", anchor=False)
            if col_b.button("Clear history", width="stretch"):
                st.session_state.alert_history = []
                st.rerun()
            df_hist = pd.DataFrame(st.session_state.alert_history)
            st.dataframe(df_hist, alt="Recent session alerts", width="stretch")


if view == "Live alerts":
    if auto_refresh:
        @st.fragment(run_every=5)
        def _auto_alerts():
            render_live_alerts()

        _auto_alerts()
    else:
        if st.button("Refresh alerts", icon=":material/refresh:"):
            st.rerun()
        render_live_alerts()


# ---------------------------------------------------------------------------
# View 2: Website Reputation Checker
# ---------------------------------------------------------------------------

elif view == "Website reputation":
    st.subheader(":material/language: DNS & VirusTotal reputation checker", anchor=False)

    with st.form("vt_check_form"):
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        domain_input = c1.text_input(
            "Domain or URL hostname",
            placeholder="e.g. google.com or www.example.com",
        )
        save_to_dashboard = c2.checkbox("Save as latest alert", value=True)
        submitted = st.form_submit_button("Check reputation", type="primary")

    if submitted:
        if not domain_input.strip():
            st.warning("Please enter a domain name.")
        else:
            with st.spinner(f"Querying VirusTotal for {normalize_domain(domain_input)}..."):
                result = check_domain_vt(domain_input, st.session_state.vt_api_key)

            if result.get("status") == "ERROR":
                st.error(result.get("reason", "Lookup failed."), title="VirusTotal error")
            else:
                if save_to_dashboard:
                    alert_obj = {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "domain": result["domain"],
                        "status": result["status"],
                        "malicious": result.get("malicious", 0),
                        "suspicious": result.get("suspicious", 0),
                        "harmless": result.get("harmless", 0),
                        "undetected": result.get("undetected", 0),
                        "reputation": result.get("reputation", 0),
                    }
                    save_alert(alert_obj)
                    record_history(alert_obj)

                with st.container(horizontal=True):
                    st.metric("Status", result["status"], border=True)
                    st.metric("Malicious", result.get("malicious", 0), border=True)
                    st.metric("Suspicious", result.get("suspicious", 0), border=True)
                    st.metric("Harmless", result.get("harmless", 0), border=True)
                    st.metric("Reputation", result.get("reputation", 0), border=True)

                st.json(result)


# ---------------------------------------------------------------------------
# View 3: Network Intrusion & AI Analyzer
# ---------------------------------------------------------------------------

elif view == "Network intrusion & AI":
    st.subheader(":material/network_check: CNN-BiLSTM-Attention IDS & AI analyzer", anchor=False)

    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.markdown("**Run model inference on a 50×42 packet sequence**")
            st.caption(
                "Uses `best_ids_model.pth` (`CNN_BiLSTM_Attn_IDS`) when PyTorch is installed."
            )
            sample_mode = st.segmented_control(
                "Traffic profile",
                options=["Normal baseline", "High-entropy / burst anomaly"],
                default="Normal baseline",
            )
            if st.button("Run IDS model", type="primary", width="stretch"):
                model = load_ids_model()
                if model is None:
                    st.warning(
                        "PyTorch (`torch`) or `best_ids_model.pth` is not available. "
                        "Install dependencies with `pip install -r requirements.txt`.",
                        title="Model unavailable",
                    )
                else:
                    import numpy as np
                    import torch

                    if sample_mode == "Normal baseline":
                        seq = np.random.normal(loc=0.0, scale=0.2, size=(1, 50, 42)).astype("float32")
                    else:
                        seq = np.random.normal(loc=2.5, scale=1.5, size=(1, 50, 42)).astype("float32")

                    with torch.no_grad():
                        logits = model(torch.from_numpy(seq))
                        intrusion_prob = float(torch.sigmoid(logits).squeeze().item())
                        normal_prob = 1.0 - intrusion_prob

                    with st.container(horizontal=True):
                        st.metric("Normal prob", f"{normal_prob * 100:.2f}%", border=True)
                        st.metric("Intrusion prob", f"{intrusion_prob * 100:.2f}%", border=True)
                        st.metric(
                            "Decision",
                            "ALERT" if intrusion_prob >= alert_threshold else "NORMAL",
                            border=True,
                        )

    with col_right:
        with st.container(border=True):
            st.markdown("**Simulate / explain an intrusion alert**")
            with st.form("intrusion_sim_form"):
                c1, c2 = st.columns(2)
                src_ip = c1.text_input("Source IP", value="192.168.1.45")
                dst_ip = c2.text_input("Destination IP", value="10.0.0.12")
                c3, c4 = st.columns(2)
                protocol = c3.selectbox("Protocol", ["TCP", "TLS", "DNS", "DHCP", "UDP"])
                confidence = c4.slider("Confidence", 0.50, 1.00, 0.92, 0.01)
                save_sim = st.checkbox("Save to latest_alert.json", value=True)
                run_sim = st.form_submit_button("Analyze & explain", width="stretch")

            if run_sim:
                analysis = analyze_packet_local(src_ip, dst_ip, protocol, confidence, frame_no=101)
                explanation = explain_alert_local(src_ip, dst_ip, protocol, confidence)
                if save_sim:
                    save_alert(analysis)
                    record_history(analysis)
                st.info(analysis["reason"], title=f"Severity: {analysis['severity']}")
                st.warning(explanation["action"], title="Recommended action")


# ---------------------------------------------------------------------------
# View 4: System & CLI
# ---------------------------------------------------------------------------

elif view == "System & CLI":
    st.subheader(":material/terminal: System status & live capture commands", anchor=False)

    with st.container(border=True):
        st.markdown("**Core project files**")
        files_info = [
            {"Component": "All-in-One Dashboard", "Path": "app.py", "Present": (ROOT_DIR / "app.py").exists()},
            {"Component": "IDS Model Weights", "Path": "best_ids_model.pth", "Present": MODEL_FILE.exists()},
            {"Component": "Dependencies", "Path": "requirements.txt", "Present": (ROOT_DIR / "requirements.txt").exists()},
            {"Component": "Documentation", "Path": "README.md", "Present": (ROOT_DIR / "README.md").exists()},
        ]
        st.dataframe(pd.DataFrame(files_info), alt="Core project files status", width="stretch")

    with st.container(border=True):
        st.markdown("**Run from terminal**")
        st.code(
            "source venv/bin/activate\n"
            "streamlit run app.py",
            language="bash",
        )
