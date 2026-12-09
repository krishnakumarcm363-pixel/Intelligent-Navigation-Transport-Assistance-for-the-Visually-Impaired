"""
=============================================================================
LOCATION SERVICE & REAL PHONE GPS RECEIVER MODULE
Provides:
1. Local multi-threaded HTTP server for phone hotspot communication.
2. Lightweight mobile HTML5/JS GPS broadcaster web page.
3. Thread-safe LocationService abstraction for real phone GPS coordinates.
4. Haversine distance calculations and nearest bus stop matching.
=============================================================================
"""

import sys
import os
import json
import math
import time
import ssl
import socket
import datetime
import ipaddress
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config.settings import (
    BANGALORE_LOCATIONS,
    GPS_SERVER_HOST,
    GPS_SERVER_PORT,
    USE_HTTPS,
    CERT_DIR,
    GPS_ACCURACY_THRESHOLD_METERS,
    GPS_STALE_TIMEOUT_SECONDS,
    GPS_ARRIVAL_DISTANCE_METERS,
    HAS_HARDWARE_GPS,
    GPS_SERIAL_PORT,
    GPS_SERIAL_BAUDRATE
)


def ensure_ssl_certificates(cert_dir: Path | str, host_ip: str) -> tuple[Path, Path]:
    """
    Ensures a valid SSL certificate and private key exist with Subject Alternative Names (SAN)
    for localhost, 127.0.0.1, and the current active LAN IP (e.g. 10.93.244.77).
    Creates certs/server.crt and certs/server.key (and cert.pem / key.pem).
    Returns (cert_path, key_path).
    """
    from cryptography import x509
    from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization

    cert_dir = Path(cert_dir)
    cert_dir.mkdir(parents=True, exist_ok=True)
    
    server_crt = cert_dir / "server.crt"
    server_key = cert_dir / "server.key"
    cert_pem = cert_dir / "cert.pem"
    key_pem = cert_dir / "key.pem"
    cert_crt = cert_dir / "cert.crt"

    needs_generation = True
    check_cert_path = server_crt if server_crt.exists() else cert_pem
    check_key_path = server_key if server_key.exists() else key_pem

    if check_cert_path.exists() and check_key_path.exists():
        try:
            cert_data = check_cert_path.read_bytes()
            existing_cert = x509.load_pem_x509_certificate(cert_data)
            now = datetime.datetime.now(datetime.timezone.utc)
            if existing_cert.not_valid_before_utc <= now <= existing_cert.not_valid_after_utc:
                try:
                    san_ext = existing_cert.extensions.get_extension_for_oid(x509.ExtensionOID.SUBJECT_ALTERNATIVE_NAME)
                    ip_addresses = [str(ip) for ip in san_ext.value.get_values_for_type(x509.IPAddress)]
                    if host_ip in ip_addresses or host_ip in ["127.0.0.1", "0.0.0.0"]:
                        needs_generation = False
                except Exception:
                    pass
        except Exception:
            needs_generation = True

    if not needs_generation:
        active_cert = server_crt if server_crt.exists() else cert_pem
        active_key = server_key if server_key.exists() else key_pem
        return active_cert, active_key

    # Generate new 2048-bit RSA private key
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Smart Navigation System"),
        x509.NameAttribute(NameOID.COMMON_NAME, host_ip or "SmartNavigation")
    ])

    san_list = [
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
        x509.DNSName("localhost"),
        x509.DNSName(socket.gethostname())
    ]
    if host_ip and host_ip not in ["0.0.0.0", "127.0.0.1"]:
        try:
            san_list.insert(0, x509.IPAddress(ipaddress.IPv4Address(host_ip)))
        except Exception:
            pass
        try:
            san_list.append(x509.DNSName(host_ip))
        except Exception:
            pass

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False
            ),
            critical=True
        )
        .add_extension(
            x509.ExtendedKeyUsage([
                ExtendedKeyUsageOID.SERVER_AUTH,
                ExtendedKeyUsageOID.CLIENT_AUTH
            ]),
            critical=False
        )
        .sign(key, hashes.SHA256())
    )

    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)
    key_bytes = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption()
    )

    # Save to standard cert locations
    server_crt.write_bytes(cert_bytes)
    server_key.write_bytes(key_bytes)
    cert_pem.write_bytes(cert_bytes)
    key_pem.write_bytes(key_bytes)
    cert_crt.write_bytes(cert_bytes)

    return server_crt, server_key


def get_local_ip() -> str:
    """
    Automatically detects the laptop's LAN IP address on the active network interface
    (e.g., connected to Android Mobile Hotspot / Wi-Fi).
    Prioritizes real private IPv4 addresses (10.x, 192.168.x, 172.16-31.x)
    and strictly ignores loopback (127.x) and APIPA / link-local (169.254.x).
    """
    # Strategy 1: UDP routing socket towards LAN / public addresses (doesn't send packets)
    for target in [('8.8.8.8', 80), ('1.1.1.1', 80), ('192.168.1.1', 1), ('192.168.43.1', 1), ('10.0.0.1', 1), ('172.20.10.1', 1)]:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.2)
            s.connect(target)
            ip = s.getsockname()[0]
            s.close()
            if ip and not ip.startswith('127.') and not ip.startswith('169.254.'):
                return ip
        except Exception:
            pass

    # Strategy 2: Inspect all network interfaces with psutil prioritizing active private Wi-Fi / Hotspot / LAN
    try:
        import psutil
        stats = psutil.net_if_stats()
        addrs = psutil.net_if_addrs()
        candidates = []
        for iface_name, addr_list in addrs.items():
            is_up = stats[iface_name].isup if iface_name in stats else True
            if not is_up:
                continue
            iface_lower = iface_name.lower()
            is_wireless = any(w in iface_lower for w in ['wi-fi', 'wifi', 'wlan', 'wireless', 'hotspot'])
            is_eth = any(w in iface_lower for w in ['ethernet', 'lan'])

            for a in addr_list:
                if a.family == socket.AF_INET:
                    ip = a.address
                    if not ip or ip.startswith('127.') or ip.startswith('169.254.'):
                        continue

                    score = 0
                    if is_wireless:
                        score += 15
                    elif is_eth:
                        score += 5

                    # Prefer standard private IP ranges
                    if ip.startswith('10.') or ip.startswith('192.168.') or any(ip.startswith(f'172.{i}.') for i in range(16, 32)):
                        score += 20

                    candidates.append((score, ip))

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
    except Exception:
        pass

    # Strategy 3: Standard gethostbyname_ex
    try:
        hostname = socket.gethostname()
        _, _, ips = socket.gethostbyname_ex(hostname)
        valid_ips = [ip for ip in ips if not ip.startswith('127.') and not ip.startswith('169.254.')]
        if valid_ips:
            return valid_ips[0]
    except Exception:
        pass

    return "127.0.0.1"


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculates great-circle distance between two GPS coordinates in meters.
    Uses accurate Haversine formula.
    """
    R = 6371000.0  # Earth radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (math.sin(delta_phi / 2.0) ** 2 +
         math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

    return R * c


# =============================================================================
# QR CODE GENERATION (TERMINAL ASCII & OPENCV IMAGE OVERLAY)
# =============================================================================
def generate_qr_ascii(url: str) -> str:
    """
    Generates a terminal-printable high-contrast ASCII QR code for scanning
    directly with an Android phone camera.
    Uses UTF-8 double full-block characters.
    """
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        matrix = qr.get_matrix()
        lines = []
        for row in matrix:
            lines.append("".join("██" if cell else "  " for cell in row))
        return "\n".join(lines)
    except Exception as e:
        return f"[QR Code unavailable: {e}]"


def generate_qr_image(url: str, size: int = 180):
    """
    Generates an OpenCV BGR numpy image of the QR code to render directly
    onto the laptop camera preview HUD.
    """
    try:
        import qrcode
        from PIL import Image
        import numpy as np
        import cv2
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        pil_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        if size is not None:
            cv_img = cv2.resize(cv_img, (size, size), interpolation=cv2.INTER_NEAREST)
        return cv_img
    except Exception as e:
        print(f"[LocationService] QR Image note: {e}")
        return None



# =============================================================================
# MOBILE PHONE GPS & VOICE CONTROLLER HTML PAGE
# =============================================================================
PHONE_GPS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>Smart Navigation - Mobile Controller</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        body {
            background-color: #0b0f19;
            color: #f1f5f9;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: flex-start;
            padding: 16px;
        }
        .container {
            width: 100%;
            max-width: 460px;
            background: #151d2f;
            border: 2px solid #2563eb;
            border-radius: 20px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.6);
            text-align: center;
        }
        h1 {
            font-size: 1.4rem;
            letter-spacing: 1px;
            color: #60a5fa;
            margin-bottom: 2px;
            text-transform: uppercase;
            font-weight: 800;
        }
        .subtitle {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-bottom: 14px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .status-badge {
            display: inline-block;
            padding: 8px 16px;
            font-size: 0.92rem;
            font-weight: 700;
            border-radius: 50px;
            margin-bottom: 12px;
            letter-spacing: 0.5px;
            transition: all 0.3s ease;
            width: 100%;
        }
        .status-connected {
            background-color: rgba(34, 197, 94, 0.2);
            color: #4ade80;
            border: 1px solid #22c55e;
        }
        .status-waiting {
            background-color: rgba(234, 179, 8, 0.2);
            color: #fde047;
            border: 1px solid #eab308;
        }
        .status-error {
            background-color: rgba(239, 68, 68, 0.2);
            color: #f87171;
            border: 1px solid #ef4444;
        }
        .section-title {
            font-size: 0.85rem;
            color: #38bdf8;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            font-weight: 700;
            margin: 12px 0 6px 0;
            text-align: left;
            display: flex;
            align-items: center;
        }
        .data-card {
            background: #0f172a;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 12px;
            text-align: left;
        }
        .data-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 0;
            border-bottom: 1px solid #1e293b;
        }
        .data-row:last-child {
            border-bottom: none;
        }
        .label {
            font-size: 0.78rem;
            color: #94a3b8;
            font-weight: 600;
            text-transform: uppercase;
        }
        .value {
            font-size: 0.95rem;
            color: #38bdf8;
            font-weight: 700;
            font-family: "Courier New", Courier, monospace;
        }
        .voice-section {
            background: #111c35;
            border: 2px solid #3b82f6;
            border-radius: 16px;
            padding: 16px;
            margin-bottom: 14px;
            text-align: center;
        }
        .voice-btn {
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: #ffffff;
            border: none;
            border-radius: 50px;
            padding: 16px 24px;
            font-size: 1.1rem;
            font-weight: 800;
            cursor: pointer;
            width: 100%;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4);
            transition: all 0.2s ease;
        }
        .voice-btn:active {
            transform: scale(0.98);
        }
        .voice-btn.recording {
            background: linear-gradient(135deg, #ef4444, #dc2626);
            box-shadow: 0 0 20px rgba(239, 68, 68, 0.7);
            animation: pulse-red 1.2s infinite;
        }
        @keyframes pulse-red {
            0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
            70% { box-shadow: 0 0 0 14px rgba(239, 68, 68, 0); }
            100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
        }
        .voice-transcript {
            margin-top: 10px;
            font-size: 0.95rem;
            color: #f1f5f9;
            min-height: 24px;
            font-weight: 600;
        }
        .voice-dest-badge {
            margin-top: 8px;
            padding: 6px 12px;
            background: rgba(34, 197, 94, 0.15);
            border: 1px solid #22c55e;
            border-radius: 8px;
            color: #4ade80;
            font-size: 0.9rem;
            font-weight: 700;
            display: none;
        }
        .quick-dest-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 10px;
            justify-content: center;
        }
        .quick-btn {
            background: #1e293b;
            color: #cbd5e1;
            border: 1px solid #334155;
            border-radius: 20px;
            padding: 6px 12px;
            font-size: 0.75rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
        }
        .quick-btn:hover, .quick-btn:active {
            background: #2563eb;
            color: white;
            border-color: #3b82f6;
        }
        .nav-status-box {
            background: #0d1527;
            border: 1px solid #1e3a8a;
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 12px;
            text-align: left;
        }
        .nav-msg {
            color: #fde047;
            font-size: 0.88rem;
            font-weight: 600;
            line-height: 1.3;
            margin-top: 4px;
        }
        .btn-small {
            background-color: #334155;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 8px 12px;
            font-size: 0.80rem;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            margin-top: 6px;
        }
        .pulse-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            background-color: #22c55e;
            border-radius: 50%;
            margin-right: 6px;
            animation: pulse 1.5s infinite;
        }
        @keyframes pulse {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }
            70% { transform: scale(1); box-shadow: 0 0 0 6px rgba(34, 197, 94, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }
        }
        .error-box {
            display: none;
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid #ef4444;
            border-radius: 10px;
            padding: 10px;
            margin-bottom: 10px;
            font-size: 0.82rem;
            color: #fca5a5;
            text-align: left;
        }
        .info-footer {
            font-size: 0.74rem;
            color: #64748b;
            margin-top: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Smart Navigation</h1>
        <div class="subtitle">Android Controller: Phone GPS & Voice Input</div>

        <div id="statusBadge" class="status-badge status-waiting">
            GPS STATUS: WAITING FOR GPS
        </div>

        <div id="errorBox" class="error-box">
            <strong id="errorTitle">Notice</strong>
            <p id="errorDetail" style="margin-top: 2px;"></p>
        </div>

        <!-- VOICE DESTINATION INPUT SECTION -->
        <div class="voice-section">
            <div class="section-title" style="margin-top: 0; justify-content: center; color: #60a5fa;">
                🎙️ VOICE DESTINATION INPUT
            </div>
            <button id="voiceBtn" class="voice-btn" onclick="toggleVoiceInput()">
                <span>🎤 Tap to Speak Destination</span>
            </button>
            <div id="voiceTranscript" class="voice-transcript">Tap button and say destination (e.g., "Majestic")</div>
            <div id="voiceDestBadge" class="voice-dest-badge">DESTINATION: PENDING</div>

            <div class="quick-dest-row">
                <button class="quick-btn" onclick="sendDirectDestination('JALAHALLI CROSS')">Jalahalli Cross</button>
                <button class="quick-btn" onclick="sendDirectDestination('MAJESTIC')">Majestic</button>
                <button class="quick-btn" onclick="sendDirectDestination('ELECTRONIC CITY')">Electronic City</button>
                <button class="quick-btn" onclick="sendDirectDestination('SILK BOARD')">Silk Board</button>
                <button class="quick-btn" onclick="sendDirectDestination('AIRPORT')">Airport</button>
                <button class="quick-btn" onclick="sendDirectDestination('YESHWANTHPUR')">Yeshwanthpur</button>
                <button class="quick-btn" onclick="sendDirectDestination('WHITEFIELD')">Whitefield</button>
            </div>
        </div>

        <!-- LIVE NAVIGATION & JOURNEY STATUS -->
        <div class="nav-status-box">
            <div class="label" style="color: #60a5fa;">JOURNEY & LIVE ANNOUNCEMENT</div>
            <div class="data-row" style="padding: 4px 0;">
                <span class="label">LOCATION:</span>
                <span id="navLocVal" class="value" style="font-size: 0.85rem; color: #f1f5f9;">DETECTING...</span>
            </div>
            <div class="data-row" style="padding: 4px 0;">
                <span class="label">BUS STOP:</span>
                <span id="navStopVal" class="value" style="font-size: 0.85rem; color: #4ade80;">NEAREST STOP</span>
            </div>
            <div class="data-row" style="padding: 4px 0;">
                <span class="label">DESTINATION:</span>
                <span id="navDestVal" class="value" style="font-size: 0.85rem; color: #38bdf8;">NOT SET</span>
            </div>
            <div class="data-row" style="padding: 4px 0;">
                <span class="label">STATUS:</span>
                <span id="navStateVal" class="value" style="font-size: 0.82rem; color: #fde047;">WAITING</span>
            </div>
            <div id="navMsg" class="nav-msg">"Smart Navigation is starting..."</div>
        </div>

        <!-- GPS TELEMETRY DATA -->
        <div class="data-card">
            <div class="section-title" style="margin-top: 0;">📍 REAL-TIME PHONE GPS</div>
            <div class="data-row">
                <span class="label">LATITUDE</span>
                <span id="latVal" class="value">--.------</span>
            </div>
            <div class="data-row">
                <span class="label">LONGITUDE</span>
                <span id="lonVal" class="value">--.------</span>
            </div>
            <div class="data-row">
                <span class="label">ACCURACY</span>
                <span id="accVal" class="value">-- m</span>
            </div>
            <div class="data-row">
                <span class="label">GPS STREAMING</span>
                <span id="sendVal" class="value">NO</span>
            </div>
            <div class="data-row">
                <span class="label">UPDATES SENT</span>
                <span id="countVal" class="value">0</span>
            </div>
        </div>

        <button id="permBtn" class="btn-small" onclick="requestLocation()">
            Re-acquire Location Access
        </button>

        <div class="info-footer">
            Keep this tab open. GPS and Voice Destination stream securely over HTTPS to your laptop.
        </div>
    </div>

    <script>
        let updateCount = 0;
        let watchId = null;
        let pollTimer = null;
        let isRecording = false;
        let recognition = null;
        let mediaRecorder = null;
        let audioChunks = [];

        const statusBadge = document.getElementById("statusBadge");
        const errorBox = document.getElementById("errorBox");
        const errorTitle = document.getElementById("errorTitle");
        const errorDetail = document.getElementById("errorDetail");
        const latVal = document.getElementById("latVal");
        const lonVal = document.getElementById("lonVal");
        const accVal = document.getElementById("accVal");
        const sendVal = document.getElementById("sendVal");
        const countVal = document.getElementById("countVal");
        const voiceBtn = document.getElementById("voiceBtn");
        const voiceTranscript = document.getElementById("voiceTranscript");
        const voiceDestBadge = document.getElementById("voiceDestBadge");
        const navLocVal = document.getElementById("navLocVal");
        const navStopVal = document.getElementById("navStopVal");
        const navDestVal = document.getElementById("navDestVal");
        const navStateVal = document.getElementById("navStateVal");
        const navMsg = document.getElementById("navMsg");
        const permBtn = document.getElementById("permBtn");

        // Keep screen awake if supported
        if ('wakeLock' in navigator) {
            try {
                navigator.wakeLock.request('screen').catch(() => {});
            } catch (e) {}
        }

        function setStatus(text, type) {
            statusBadge.textContent = text;
            statusBadge.className = "status-badge status-" + type;
        }

        // =============================================================
        // GPS STREAMING
        // =============================================================
        async function sendGpsData(lat, lon, accuracy, timestamp) {
            try {
                const response = await fetch('/api/gps', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        latitude: lat,
                        longitude: lon,
                        accuracy: accuracy,
                        timestamp: timestamp || Date.now()
                    })
                });

                if (response.ok) {
                    updateCount++;
                    countVal.textContent = updateCount;
                    sendVal.innerHTML = '<span class="pulse-dot"></span>YES';
                    sendVal.style.color = '#4ade80';
                    setStatus("GPS STATUS: CONNECTED", "connected");
                    errorBox.style.display = "none";
                } else {
                    sendVal.textContent = "NO (SERVER ERR)";
                    sendVal.style.color = "#f87171";
                    setStatus("GPS STATUS: SERVER ERROR", "error");
                }
            } catch (err) {
                sendVal.textContent = "NO (DISCONNECTED)";
                sendVal.style.color = "#f87171";
                setStatus("GPS STATUS: DISCONNECTED", "error");
            }
        }

        function onLocationSuccess(position) {
            permBtn.style.display = "none";
            errorBox.style.display = "none";

            const lat = position.coords.latitude;
            const lon = position.coords.longitude;
            const accuracy = position.coords.accuracy;
            const timestamp = position.timestamp || Date.now();

            latVal.textContent = lat.toFixed(6);
            lonVal.textContent = lon.toFixed(6);
            accVal.textContent = accuracy.toFixed(1) + " m";

            sendGpsData(lat, lon, accuracy, timestamp);
        }

        function onLocationError(error) {
            sendVal.textContent = "NO";
            sendVal.style.color = "#f87171";
            permBtn.style.display = "block";
            let msg = error.message || "Location error.";
            setStatus("GPS STATUS: ERROR", "error");
            errorTitle.textContent = "GPS ERROR: " + error.code;
            errorDetail.textContent = msg;
            errorBox.style.display = "block";
        }

        function requestLocation() {
            if (!navigator.geolocation) {
                setStatus("GPS STATUS: NOT SUPPORTED", "error");
                return;
            }

            const options = {
                enableHighAccuracy: true,
                maximumAge: 0,
                timeout: 10000
            };

            if (watchId !== null) {
                navigator.geolocation.clearWatch(watchId);
            }

            navigator.geolocation.getCurrentPosition(onLocationSuccess, onLocationError, options);

            watchId = navigator.geolocation.watchPosition(
                onLocationSuccess,
                onLocationError,
                options
            );

            if (!pollTimer) {
                pollTimer = setInterval(() => {
                    navigator.geolocation.getCurrentPosition(onLocationSuccess, onLocationError, options);
                    syncNavStatus();
                }, 1500);
            }
        }

        // =============================================================
        // VOICE DESTINATION INPUT (Web Speech API & Audio Upload)
        // =============================================================
        function initSpeechRecognition() {
            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (SpeechRecognition) {
                recognition = new SpeechRecognition();
                recognition.continuous = false;
                recognition.interimResults = false;
                recognition.lang = 'en-IN';

                recognition.onstart = function() {
                    isRecording = true;
                    voiceBtn.classList.add("recording");
                    voiceBtn.innerHTML = '<span>🔴 Listening... Speak Destination</span>';
                    voiceTranscript.textContent = "Listening... Speak clearly into your phone";
                };

                recognition.onresult = function(event) {
                    const speechResult = event.results[0][0].transcript;
                    voiceTranscript.textContent = 'Heard: "' + speechResult + '"';
                    sendVoiceDestination(speechResult);
                };

                recognition.onerror = function(event) {
                    console.log("Speech recognition error:", event.error);
                    voiceTranscript.textContent = "Speech unclear. Please tap again.";
                    stopVoiceInput();
                };

                recognition.onend = function() {
                    stopVoiceInput();
                };
            }
        }

        function toggleVoiceInput() {
            if (isRecording) {
                stopVoiceInput();
            } else {
                startVoiceInput();
            }
        }

        function startVoiceInput() {
            if (!recognition) {
                initSpeechRecognition();
            }

            if (recognition) {
                try {
                    recognition.start();
                } catch (e) {
                    // Fallback to MediaRecorder audio capture
                    startMediaRecording();
                }
            } else {
                startMediaRecording();
            }
        }

        function stopVoiceInput() {
            isRecording = false;
            voiceBtn.classList.remove("recording");
            voiceBtn.innerHTML = '<span>🎤 Tap to Speak Destination</span>';
            if (recognition) {
                try { recognition.stop(); } catch (e) {}
            }
            if (mediaRecorder && mediaRecorder.state === "recording") {
                mediaRecorder.stop();
            }
        }

        async function startMediaRecording() {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                isRecording = true;
                voiceBtn.classList.add("recording");
                voiceBtn.innerHTML = '<span>🔴 Recording Audio... Tap to Finish</span>';
                voiceTranscript.textContent = "Recording... Speak your destination now";

                audioChunks = [];
                mediaRecorder = new MediaRecorder(stream);
                mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
                mediaRecorder.onstop = async () => {
                    const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                    stream.getTracks().forEach(t => t.stop());
                    
                    // Convert audioBlob to base64 and send
                    const reader = new FileReader();
                    reader.readAsDataURL(audioBlob);
                    reader.onloadend = function() {
                        const base64Audio = reader.result.split(',')[1];
                        sendVoiceAudio(base64Audio);
                    };
                };
                mediaRecorder.start();
            } catch (err) {
                voiceTranscript.textContent = "Microphone access needed for voice destination.";
                stopVoiceInput();
            }
        }

        async function sendVoiceDestination(text) {
            voiceTranscript.textContent = 'Sending destination: "' + text + '"...';
            try {
                const resp = await fetch('/api/voice', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: text })
                });
                const data = await resp.json();
                if (data.status === "ok" && data.destination) {
                    voiceDestBadge.style.display = "block";
                    voiceDestBadge.textContent = "DESTINATION SET: " + data.destination;
                    voiceTranscript.textContent = 'Matched: "' + data.destination + '" (' + Math.round(data.confidence * 100) + '% match)';
                    navDestVal.textContent = data.destination;
                } else {
                    voiceTranscript.textContent = 'Unrecognized destination for "' + text + '". Please try again.';
                }
            } catch (e) {
                voiceTranscript.textContent = "Error sending voice input to laptop.";
            }
        }

        async function sendVoiceAudio(base64Audio) {
            voiceTranscript.textContent = "Transcribing audio on laptop...";
            try {
                const resp = await fetch('/api/voice', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ audio: base64Audio })
                });
                const data = await resp.json();
                if (data.status === "ok" && data.destination) {
                    voiceDestBadge.style.display = "block";
                    voiceDestBadge.textContent = "DESTINATION SET: " + data.destination;
                    voiceTranscript.textContent = 'Matched: "' + data.destination + '"';
                    navDestVal.textContent = data.destination;
                } else {
                    voiceTranscript.textContent = data.message || "Could not transcribe audio. Please try again.";
                }
            } catch (e) {
                voiceTranscript.textContent = "Error sending audio to laptop.";
            }
        }

        function sendDirectDestination(destName) {
            voiceTranscript.textContent = 'Selected: "' + destName + '"';
            sendVoiceDestination(destName);
        }

        // =============================================================
        // LIVE STATE SYNC FROM LAPTOP SERVER
        // =============================================================
        async function syncNavStatus() {
            try {
                const resp = await fetch('/api/status');
                if (resp.ok) {
                    const data = await resp.json();
                    if (data.name) navLocVal.textContent = data.name;
                    if (data.bus_stop) {
                        const distStr = data.distance_to_bus_stop ? " (" + Math.round(data.distance_to_bus_stop) + "m)" : "";
                        navStopVal.textContent = data.bus_stop + distStr;
                    }
                    if (data.target_destination) {
                        navDestVal.textContent = data.target_destination;
                        voiceDestBadge.style.display = "block";
                        voiceDestBadge.textContent = "DESTINATION SET: " + data.target_destination;
                    }
                    if (data.status_label) navStateVal.textContent = data.status_label;
                    if (data.last_voice_announcement) navMsg.textContent = '"' + data.last_voice_announcement + '"';
                }
            } catch (e) {}
        }

        window.addEventListener('DOMContentLoaded', () => {
            initSpeechRecognition();
            requestLocation();
            syncNavStatus();
        });
    </script>
</body>
</html>
"""


# =============================================================================
# LOCATION SERVICE (SINGLETON & ABSTRACTION LAYER)
# =============================================================================
class LocationService:
    """
    Central Location Service abstraction for the Smart Navigation System.
    Provides:
    - Live Real GPS coordinates streamed from Android Phone via local Wi-Fi / Hotspot.
    - Haversine distance calculations to calculate nearest bus stops and walking distance.
    - Clear distinction between PHONE REAL GPS and PROTOTYPE mode.
    - Thread-safe updates and state queries.
    """

    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get_instance(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = LocationService()
            return cls._instance

    def __init__(self, use_hardware_gps: bool = HAS_HARDWARE_GPS):
        self.lock = threading.Lock()
        self.use_hardware_gps = use_hardware_gps

        # Real Phone GPS state
        self.lat = None
        self.lon = None
        self.accuracy = None
        self.timestamp = None
        self.last_update_time = 0.0
        self.is_real_gps = False
        self.is_prototype_mode = False
        self.status_label = "WAITING"
        self.source_label = "WAITING FOR PHONE GPS"

        # Resolved location and nearest bus stop
        self.current_location_name = None
        self.nearest_bus_stop = None
        self.nearest_bus_stop_lat = None
        self.nearest_bus_stop_lon = None
        self.distance_to_nearest_bus_stop = None
        self.second_nearest_bus_stop = None
        self.second_nearest_distance = None
        self.matched_location_key = None
        self.matched_location_data = None

        # Callbacks for live GPS and Voice Destination listeners
        self._listeners = []
        self._destination_listeners = []
        self.target_destination = None
        self.destination_locked = False
        self.active_voice_announcement = ""
        self.current_state_label = "WAITING FOR PHONE GPS"

        if self.use_hardware_gps:
            self._init_hardware_gps()

    def _init_hardware_gps(self):
        """Attempts to open real GPS hardware connection via serial COM port."""
        try:
            import serial
            self.serial_conn = serial.Serial(GPS_SERIAL_PORT, GPS_SERIAL_BAUDRATE, timeout=1.0)
            self.is_real_gps = True
            self.source_label = "HARDWARE REAL GPS"
            self.status_label = "CONNECTED"
            print(f"[LocationService] Connected to REAL GPS hardware on {GPS_SERIAL_PORT}")
        except Exception as e:
            self.is_real_gps = False
            self.source_label = "WAITING FOR PHONE GPS"
            self.status_label = "WAITING"
            print(f"[LocationService] Serial GPS note: {e}. Defaulting to Phone GPS receiver.")

    def add_listener(self, callback):
        """Registers a callback function to be called on every GPS position update."""
        with self.lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback):
        """Unregisters a GPS position update listener."""
        with self.lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def add_destination_listener(self, callback):
        """Registers a callback to be called whenever destination voice input arrives from phone."""
        with self.lock:
            if callback not in self._destination_listeners:
                self._destination_listeners.append(callback)

    def remove_destination_listener(self, callback):
        """Unregisters a destination voice input listener."""
        with self.lock:
            if callback in self._destination_listeners:
                self._destination_listeners.remove(callback)

    def set_target_destination(self, dest: str, locked: bool = False):
        """Sets the active target destination and optionally locks it."""
        with self.lock:
            if self.destination_locked and not locked and dest != self.target_destination:
                print(f"[LocationService] Destination is LOCKED to '{self.target_destination}'. Ignoring update to '{dest}'.")
                return
            self.target_destination = dest.upper().strip() if dest else None
            if locked and self.target_destination:
                self.destination_locked = True

    def unlock_destination(self):
        """Unlocks the destination to allow a new destination to be chosen."""
        with self.lock:
            self.destination_locked = False
            self.target_destination = None

    def is_destination_locked(self) -> bool:
        """Returns True if the destination has been locked."""
        with self.lock:
            return self.destination_locked

    def set_voice_announcement(self, text: str):
        """Updates the latest spoken announcement for mobile HUD sync."""
        with self.lock:
            self.active_voice_announcement = text or ""

    def set_state_label(self, state_text: str):
        """Updates the current state display label for mobile HUD sync."""
        with self.lock:
            self.current_state_label = state_text or ""

    def submit_voice_destination(
        self,
        spoken_text: str | None = None,
        audio_b64: str | None = None
    ) -> tuple[str | None, float, str]:
        """
        Receives voice destination input from the Android phone over /api/voice.
        Parses text or decodes audio using Faster-Whisper, matches Bangalore transit hubs,
        notifies registered destination listeners, and returns (matched_dest, conf, norm_speech).
        If destination is already locked, ignores modification.
        """
        with self.lock:
            if self.destination_locked and self.target_destination:
                print(f"[LocationService] Destination is already LOCKED to '{self.target_destination}'. Ignoring voice input: '{spoken_text}'")
                return self.target_destination, 1.0, f"locked: {self.target_destination}"

        from modules.voice_input import match_destination

        raw_input = spoken_text or ""

        # Decode base64 audio if text not provided
        if not raw_input and audio_b64:
            try:
                import base64
                import io
                from modules.voice_input import FasterWhisperEngine
                audio_bytes = base64.b64decode(audio_b64)
                whisper = FasterWhisperEngine.get_instance("small")
                temp_audio = io.BytesIO(audio_bytes)
                raw_input = whisper.transcribe_file(temp_audio) if whisper.model else ""
            except Exception as e:
                print(f"[LocationService] Audio decode error: {e}")
                raw_input = ""

        matched_dest, conf, norm_speech = match_destination(raw_input)

        if matched_dest:
            with self.lock:
                if self.destination_locked and self.target_destination:
                    return self.target_destination, 1.0, f"locked: {self.target_destination}"
                self.target_destination = matched_dest
            listeners_copy = list(self._destination_listeners)
            for listener in listeners_copy:
                try:
                    listener(matched_dest, conf, norm_speech)
                except Exception as e:
                    print(f"[LocationService] Destination listener error: {e}")

        return matched_dest, conf, norm_speech

    def update_phone_gps(self, lat: float, lon: float, accuracy: float, timestamp: float | int | None = None):
        """
        Updates the location service with real GPS data received from the phone.
        Performs nearest known bus stop calculation and notifies listeners.
        """
        now = time.time()
        with self.lock:
            self.lat = float(lat)
            self.lon = float(lon)
            self.accuracy = float(accuracy) if accuracy is not None else 10.0
            self.timestamp = timestamp or now
            self.last_update_time = now
            self.is_real_gps = True
            self.is_prototype_mode = False
            self.source_label = "PHONE REAL GPS"
            self.status_label = "CONNECTED"

            # Dynamically compute nearest Bangalore bus stop from verified BMTC database
            try:
                from modules.bmtc_db import get_bmtc_db
                bmtc_db = get_bmtc_db()
                nearest_stops = bmtc_db.find_nearest_stops(self.lat, self.lon, limit=3)
            except Exception as e:
                nearest_stops = []
                print(f"[LocationService] BMTC DB spatial lookup note: {e}")

            if nearest_stops:
                top_stop = nearest_stops[0]
                self.nearest_bus_stop = top_stop["name"]
                self.nearest_bus_stop_lat = top_stop["lat"]
                self.nearest_bus_stop_lon = top_stop["lon"]
                self.distance_to_nearest_bus_stop = top_stop["distance"]

                if len(nearest_stops) > 1:
                    self.second_nearest_bus_stop = nearest_stops[1]["name"]
                    self.second_nearest_distance = nearest_stops[1]["distance"]
                else:
                    self.second_nearest_bus_stop = None
                    self.second_nearest_distance = None

                # Clean locality name from stop name
                cleaned_loc = top_stop["name"]
                for suffix in [" Bus Stop", " Bus Station", " TTMC", " Metro Station", " Arrival", " Departure"]:
                    cleaned_loc = cleaned_loc.replace(suffix, "")
                self.current_location_name = cleaned_loc.strip().upper()
                self.matched_location_key = self.current_location_name
                self.matched_location_data = {
                    "name": self.current_location_name,
                    "bus_stop": self.nearest_bus_stop,
                    "lat": self.nearest_bus_stop_lat,
                    "lon": self.nearest_bus_stop_lon,
                    "walk_distance_meters": int(self.distance_to_nearest_bus_stop)
                }
            else:
                # Fallback to predefined points if DB has no stops in range
                key, loc_data, dist = self._find_nearest_location_internal(self.lat, self.lon)
                self.matched_location_key = key
                self.matched_location_data = loc_data
                self.current_location_name = loc_data["name"].upper() if loc_data else "UNKNOWN LOCATION"
                self.nearest_bus_stop = loc_data["bus_stop"] if loc_data else "Nearest Bus Stop"
                self.distance_to_nearest_bus_stop = dist
                self.second_nearest_bus_stop = None
                self.second_nearest_distance = None

            listeners_copy = list(self._listeners)

        # Notify listeners outside the lock
        for listener in listeners_copy:
            try:
                listener(self.lat, self.lon, self.accuracy, self.current_location_name, self.nearest_bus_stop)
            except Exception as e:
                print(f"[LocationService] Listener error: {e}")

    def _find_nearest_location_internal(self, lat: float, lon: float) -> tuple[str | None, dict | None, float]:
        """Internal helper to find nearest Bangalore location using Haversine formula."""
        if not BANGALORE_LOCATIONS:
            return None, None, 0.0

        best_key = None
        best_data = None
        min_dist = float('inf')

        for key, data in BANGALORE_LOCATIONS.items():
            loc_lat = data.get("lat")
            loc_lon = data.get("lon")
            if loc_lat is not None and loc_lon is not None:
                dist = haversine_distance(lat, lon, loc_lat, loc_lon)
                if dist < min_dist:
                    min_dist = dist
                    best_key = key
                    best_data = data

        return best_key, best_data, min_dist

    def find_nearest_location(self, lat: float | None = None, lon: float | None = None) -> tuple[str | None, dict | None, float]:
        """Public method to find nearest known location."""
        with self.lock:
            target_lat = lat if lat is not None else self.lat
            target_lon = lon if lon is not None else self.lon

        if target_lat is None or target_lon is None:
            return None, None, float('inf')

        return self._find_nearest_location_internal(target_lat, target_lon)

    def set_prototype_location(self, location_name: str) -> dict:
        """
        Developer / Prototype fallback mode: Sets user starting location from predefined dictionary.
        Explicitly marked as PROTOTYPE.
        """
        key = location_name.upper().strip()
        loc_data = BANGALORE_LOCATIONS.get(key)
        if not loc_data:
            for k, data in BANGALORE_LOCATIONS.items():
                if key in k or k in key:
                    key = k
                    loc_data = data
                    break

        with self.lock:
            self.is_real_gps = False
            self.is_prototype_mode = True
            self.source_label = "PROTOTYPE"
            self.status_label = "PROTOTYPE / USER INPUT"
            self.last_update_time = time.time()

            if loc_data:
                self.matched_location_key = key
                self.matched_location_data = loc_data
                self.current_location_name = loc_data["name"].upper()
                self.nearest_bus_stop = loc_data["bus_stop"]
                self.lat = loc_data["lat"]
                self.lon = loc_data["lon"]
                self.accuracy = 5.0
                self.distance_to_nearest_bus_stop = loc_data.get("walk_distance_meters", 90)
            else:
                self.matched_location_key = None
                self.matched_location_data = None
                self.current_location_name = location_name.upper()
                self.nearest_bus_stop = f"{location_name.title()} Bus Stop"
                self.lat = 13.0000
                self.lon = 77.5500
                self.accuracy = 10.0
                self.distance_to_nearest_bus_stop = 100.0

        return self.get_current_location()

    # Legacy compatibility method
    def set_user_location(self, location_name: str) -> dict:
        return self.set_prototype_location(location_name)

    def get_current_location(self) -> dict:
        """Returns thread-safe snapshot of current location state."""
        with self.lock:
            now = time.time()
            is_stale = (now - self.last_update_time) > GPS_STALE_TIMEOUT_SECONDS if self.last_update_time > 0 else True
            connected = self.is_real_gps and not is_stale

            if connected:
                status_str = "CONNECTED"
                source_str = "PHONE REAL GPS"
            elif self.is_prototype_mode:
                status_str = "PROTOTYPE / USER INPUT"
                source_str = "PROTOTYPE"
            else:
                status_str = "WAITING"
                source_str = "WAITING FOR PHONE GPS"

            return {
                "name": self.current_location_name,
                "bus_stop": self.nearest_bus_stop,
                "bus_stop_lat": self.nearest_bus_stop_lat,
                "bus_stop_lon": self.nearest_bus_stop_lon,
                "lat": self.lat,
                "lon": self.lon,
                "accuracy": self.accuracy,
                "timestamp": self.timestamp,
                "is_real_gps": self.is_real_gps and not self.is_prototype_mode,
                "is_prototype": self.is_prototype_mode,
                "connected": connected,
                "status_label": status_str,
                "source_label": source_str,
                "distance_to_bus_stop": self.distance_to_nearest_bus_stop,
                "second_nearest_bus_stop": self.second_nearest_bus_stop,
                "second_nearest_distance": self.second_nearest_distance,
                "matched_key": self.matched_location_key,
                "target_destination": self.target_destination,
                "last_voice_announcement": self.active_voice_announcement,
                "current_state": self.current_state_label
            }

    def has_valid_gps(self) -> bool:
        """Returns True if a valid real GPS coordinate has been received."""
        with self.lock:
            return self.is_real_gps and (self.lat is not None) and (self.lon is not None)

    def is_accuracy_low(self) -> bool:
        """Returns True if current GPS accuracy is worse than threshold."""
        with self.lock:
            if self.accuracy is None:
                return True
            return self.accuracy > GPS_ACCURACY_THRESHOLD_METERS

    def wait_for_initial_gps(self, timeout_seconds: float | None = None, print_interval: float = 4.0) -> bool:
        """
        Blocks until the first real GPS packet is received from the phone, or timeout occurs.
        If timeout_seconds is None, waits indefinitely until coordinates arrive.
        """
        start = time.time()
        last_print = 0.0

        while True:
            if self.has_valid_gps():
                return True

            now = time.time()
            if timeout_seconds is not None and (now - start >= timeout_seconds):
                return False

            if now - last_print >= print_interval:
                last_print = now
                print(f"[GPS STATUS] WAITING FOR PHONE GPS... (Elapsed: {int(now - start)}s)")

            time.sleep(0.1)


# =============================================================
# MULTI-THREADED HTTP / HTTPS SERVER & REQUEST HANDLER
# =============================================================
class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP/HTTPS server so mobile browser requests are handled concurrently."""
    daemon_threads = True
    allow_reuse_address = False


class GPSReceiverHandler(BaseHTTPRequestHandler):
    """
    HTTP/HTTPS Request Handler:
    - GET /: Serves phone-side GPS broadcaster HTML5 page.
    - GET /cert.crt, /cert: Serves SSL certificate for easy installation on Android if HTTPS is used.
    - POST /api/gps, /gps: Receives real-time GPS coordinates JSON from phone.
    - POST /api/voice, /voice: Receives spoken destination or audio from phone microphone.
    - POST /api/destination, /destination: Sets target destination directly.
    - GET /api/status, /status, /api/state: Returns current server, GPS and journey state.
    """

    def _set_headers(self, status_code: int = 200, content_type: str = "text/html; charset=utf-8", extra_headers: dict | None = None, content_length: int | None = None):
        self.close_connection = True
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Connection", "close")
            if content_length is not None:
                self.send_header("Content-Length", str(content_length))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
        except Exception:
            pass

    def do_OPTIONS(self):
        self._set_headers(200)

    def do_GET(self):
        url_path = self.path.split("?")[0].rstrip("/")

        if url_path in ["", "/index.html"]:
            self._set_headers(200, "text/html; charset=utf-8")
            self.wfile.write(PHONE_GPS_HTML.encode("utf-8"))
        elif url_path in ["/server.crt", "/cert.crt", "/cert.pem", "/cert"]:
            cert_file = CERT_DIR / "server.crt"
            if not cert_file.exists():
                cert_file = CERT_DIR / "cert.pem"
            if not cert_file.exists():
                cert_file = CERT_DIR / "cert.crt"
            if cert_file.exists():
                cert_bytes = cert_file.read_bytes()
                extra = {"Content-Disposition": 'attachment; filename="smart_nav_server.crt"'}
                self._set_headers(200, "application/x-x509-ca-cert", extra_headers=extra)
                self.wfile.write(cert_bytes)
            else:
                self._set_headers(404, "text/plain")
                self.wfile.write(b"Certificate not found.")
        elif url_path in ["/api/status", "/status", "/api/state", "/state"]:
            loc_service = LocationService.get_instance()
            status_data = loc_service.get_current_location()
            self._send_json(200, status_data)
        elif url_path in ["/api/discover", "/discover"]:
            server_inst = get_gps_server()
            actual_port = self.server.server_address[1] if hasattr(self, "server") and hasattr(self.server, "server_address") else server_inst.port
            proto = "https" if server_inst.use_https else "http"
            disc_data = {
                "service": "SmartNavigation",
                "name": "Smart Navigation Assistive Backend",
                "ip": server_inst.lan_ip,
                "port": actual_port,
                "protocol": proto,
                "url": f"{proto}://{server_inst.lan_ip}:{actual_port}",
                "status": "ready",
                "version": "2.0"
            }
            self._send_json(200, disc_data)
        else:
            self._set_headers(404, "text/plain", content_length=13)
            try:
                self.wfile.write(b"404 Not Found")
                self.wfile.flush()
            except Exception:
                pass

    def _send_json(self, status_code: int, data: dict):
        payload = json.dumps(data).encode("utf-8")
        self._set_headers(status_code, "application/json", content_length=len(payload))
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except Exception:
            pass

    def do_POST(self):
        url_path = self.path.split("?")[0].rstrip("/")

        if url_path in ["/api/gps", "/gps"]:
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                if content_length <= 0:
                    self._send_json(400, {"status": "error", "message": "Empty body"})
                    return

                body = self.rfile.read(content_length).decode("utf-8")
                data = json.loads(body)

                raw_lat = data.get("latitude", data.get("lat"))
                raw_lon = data.get("longitude", data.get("lon"))

                if raw_lat is None or raw_lon is None:
                    self._send_json(400, {"status": "error", "message": "Missing latitude or longitude"})
                    return

                lat = float(raw_lat)
                lon = float(raw_lon)
                acc = float(data.get("accuracy", data.get("acc", 10.0)))
                ts = data.get("timestamp", data.get("ts", time.time()))

                # Update central location service
                loc_service = LocationService.get_instance()
                first_packet = not loc_service.has_valid_gps()
                loc_service.update_phone_gps(lat, lon, acc, ts)

                # Formatted terminal logging
                if first_packet:
                    print("\n" + "=" * 60)
                    print("[GPS STATUS] PHONE GPS RECEIVED")
                    print("GPS SOURCE: PHONE REAL GPS")
                    print("GPS STATUS: CONNECTED")
                    print(f"Latitude: {lat:.6f}")
                    print(f"Longitude: {lon:.6f}")
                    print(f"Accuracy: {acc:.1f}m")
                    print("=" * 60 + "\n")
                else:
                    # Continuous live coordinate streaming
                    print(f"[PHONE GPS] Lat: {lat:.6f}, Lon: {lon:.6f}, Acc: {acc:.1f}m")

                self._send_json(200, {"status": "ok", "message": "GPS received"})

            except Exception as e:
                self._send_json(400, {"status": "error", "message": str(e)})

        elif url_path in ["/api/voice", "/voice"]:
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                if content_length <= 0:
                    self._send_json(400, {"status": "error", "message": "Empty body"})
                    return

                body = self.rfile.read(content_length).decode("utf-8")
                data = json.loads(body)

                spoken_text = data.get("text", data.get("destination", data.get("speech", "")))
                audio_b64 = data.get("audio")

                loc_service = LocationService.get_instance()
                matched_dest, conf, norm_speech = loc_service.submit_voice_destination(
                    spoken_text=spoken_text,
                    audio_b64=audio_b64
                )

                if matched_dest:
                    print(f"\n[PHONE VOICE INPUT] Destination received from Phone: \"{matched_dest}\" (Confidence: {conf:.2f})")
                    self._send_json(200, {
                        "status": "ok",
                        "destination": matched_dest,
                        "confidence": conf,
                        "spoken": norm_speech
                    })
                else:
                    print(f"\n[PHONE VOICE INPUT] Unrecognized destination: \"{spoken_text}\"")
                    self._send_json(200, {
                        "status": "unclear",
                        "destination": None,
                        "confidence": conf,
                        "spoken": norm_speech,
                        "message": "Destination not recognized. Please try again."
                    })

            except Exception as e:
                self._send_json(400, {"status": "error", "message": str(e)})

        elif url_path in ["/api/destination", "/destination"]:
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
                data = json.loads(body)
                dest = data.get("destination", "").strip().upper()
                if dest:
                    loc_service = LocationService.get_instance()
                    loc_service.submit_voice_destination(spoken_text=dest)
                    self._send_json(200, {"status": "ok", "destination": dest})
                else:
                    self._send_json(400, {"status": "error", "message": "Missing destination"})
            except Exception as e:
                self._send_json(400, {"status": "error", "message": str(e)})

        else:
            self._set_headers(404, "text/plain", content_length=13)
            try:
                self.wfile.write(b"404 Not Found")
                self.wfile.flush()
            except Exception:
                pass

    def log_message(self, format, *args):
        """Suppress default stdout HTTP request logging to keep console clean for navigation."""
        return


class GPSReceiverServer:
    """
    Manages the background HTTP/HTTPS server for receiving Phone GPS coordinates.
    """

    def __init__(
        self,
        host: str = GPS_SERVER_HOST,
        port: int = GPS_SERVER_PORT,
        use_https: bool = USE_HTTPS,
        cert_dir: Path | str = CERT_DIR
    ):
        self.host = host
        self.port = port
        self.preferred_port = port
        self.use_https = use_https
        self.cert_dir = Path(cert_dir)
        self.server = None
        self.thread = None
        self.running = False
        self.lan_ip = get_local_ip()
        self.qr_ascii = ""
        self.qr_image = None
        self.beacon_server = None
        self._lock = threading.Lock()

    def start(self) -> bool:
        """Starts the GPS receiver server in a background daemon thread with safe fallback."""
        with self._lock:
            if self.running and self.server is not None:
                return True

            self.lan_ip = get_local_ip()
            protocol = "https" if self.use_https else "http"

            print(f"[GPS SERVER] Attempting to bind {self.host}:{self.preferred_port}")
            print(f"[GPS SERVER] Local LAN IP: {self.lan_ip}")

            # Ports to try: preferred port first, then sequential safe fallbacks 5001..5010
            candidate_ports = [self.preferred_port]
            for p in range(5001, 5011):
                if p not in candidate_ports:
                    candidate_ports.append(p)

            bound_successfully = False
            last_exception = None

            for p in candidate_ports:
                try:
                    srv = ThreadedHTTPServer((self.host, p), GPSReceiverHandler)

                    if self.use_https:
                        cert_path, key_path = ensure_ssl_certificates(self.cert_dir, self.lan_ip)
                        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                        ssl_context.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
                        srv.socket = ssl_context.wrap_socket(srv.socket, server_side=True)

                    self.server = srv
                    self.port = p
                    self.running = True
                    bound_successfully = True

                    print(f"[GPS SERVER] Port check: AVAILABLE")
                    print(f"[GPS SERVER] Server bind: SUCCESS")
                    break

                except Exception as e:
                    last_exception = e
                    if p == self.preferred_port:
                        print(f"[GPS SERVER] Port {p} unavailable ({e}). Trying fallback ports...")

            if not bound_successfully:
                errno_val = getattr(last_exception, 'errno', 'N/A') if last_exception else 'N/A'
                print(f"[GPS SERVER ERROR]")
                print(f"Host: {self.host}")
                print(f"Port: {self.preferred_port}")
                print(f"Exception: {last_exception}")
                print(f"Errno: {errno_val}")
                print(f"Possible cause: Port access restricted or firewall blocking.")
                self.running = False
                return False

            self.thread = threading.Thread(target=self._run_server, daemon=True, name="GPSReceiverServer")
            self.thread.start()

            # Start Zero-Config UDP Discovery Beacon & Query Responder on Port 5005
            try:
                from modules.discovery import DiscoveryBeaconServer
                self.beacon_server = DiscoveryBeaconServer(
                    host_ip=self.lan_ip,
                    port=self.port,
                    protocol=protocol
                )
                self.beacon_server.start()
            except Exception as e:
                print(f"[GPS SERVER] Discovery beacon startup note: {e}")

            url = f"{protocol}://{self.lan_ip}:{self.port}"
            listen_addr = f"{self.host}:{self.port}"

            # Generate Terminal & HUD QR codes for developer fallback
            self.qr_ascii = generate_qr_ascii(url)
            self.qr_image = generate_qr_image(url, size=180)

            # Reconfigure stdout to UTF-8 on Windows for clean block printing
            if sys.platform == "win32":
                try:
                    sys.stdout.reconfigure(encoding="utf-8")
                except Exception:
                    pass

            print("\n" + "=" * 64)
            print(" SMART NAVIGATION READY — ANDROID AUTO CONNECTION")
            print("=" * 64)
            print(f" Protocol: {protocol.upper()}")
            print(f" Listening: {listen_addr} (UDP Discovery: Port 5005)")
            print(f" Reachable Laptop LAN Address:\n >>> {url} <<<")
            print("-" * 64)
            print(" Auto-Discovery: Active on UDP 5005 (Zero-Config)")
            print(" Waiting for Android phone discovery & GPS...")
            print("=" * 64 + "\n")
            print("GPS SOURCE: PHONE")
            print("GPS STATUS: WAITING FOR PHONE GPS\n")

            return True

    def _run_server(self):
        while self.running and self.server:
            try:
                self.server.serve_forever()
            except Exception:
                break

    def get_url(self) -> str:
        """Returns the exact mobile URL to open on the phone."""
        protocol = "https" if self.use_https else "http"
        return f"{protocol}://{self.lan_ip}:{self.port}"

    def stop(self):
        """Stops the background server cleanly and idempotently."""
        with self._lock:
            if not self.running and self.server is None:
                return
            self.running = False
            if self.beacon_server:
                try:
                    self.beacon_server.stop()
                except Exception:
                    pass
                self.beacon_server = None
            if self.server:
                try:
                    self.server.shutdown()
                except Exception:
                    pass
                try:
                    self.server.server_close()
                except Exception:
                    pass
                self.server = None
            if self.thread and self.thread.is_alive() and threading.current_thread() != self.thread:
                try:
                    self.thread.join(timeout=1.5)
                except Exception:
                    pass
                self.thread = None
            print("[GPS SERVER] Server stopped.")


# Singleton server instance helper
_server_instance = None


def get_gps_server(
    host: str = GPS_SERVER_HOST,
    port: int = GPS_SERVER_PORT,
    use_https: bool = USE_HTTPS,
    cert_dir: Path | str = CERT_DIR
) -> GPSReceiverServer:
    global _server_instance
    if _server_instance is None:
        _server_instance = GPSReceiverServer(host=host, port=port, use_https=use_https, cert_dir=cert_dir)
    return _server_instance

