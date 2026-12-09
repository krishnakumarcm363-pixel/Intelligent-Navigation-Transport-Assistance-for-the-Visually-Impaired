"""
=============================================================================
ZERO-CONFIG SERVICE DISCOVERY FOR SMART NAVIGATION SYSTEM
=============================================================================
Provides:
1. UDP Broadcast Beacon & Query Responder for instant Android app connection.
2. Cross-platform LAN subnet broadcast address calculation.
3. Thread-safe discovery service lifecycle (start/stop).
=============================================================================
"""

import sys
import socket
import json
import time
import threading
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DISCOVERY_PORT = 5005
DISCOVERY_MAGIC_REQ = "SMART_NAV_DISCOVER"
DISCOVERY_MAGIC_PING = "SMART_NAV_PING"


class DiscoveryBeaconServer:
    """
    Background UDP Service Discovery responder & periodic beacon.
    Allows Android companion app to automatically find and connect to the laptop
    on the same Wi-Fi / Hotspot without QR scanning or typing IP addresses.
    """

    def __init__(self, host_ip: str, port: int, protocol: str = "https"):
        self.host_ip = host_ip
        self.port = port
        self.protocol = protocol
        self.discovery_port = DISCOVERY_PORT
        self.running = False
        self.sock = None
        self.broadcast_thread = None
        self.listen_thread = None
        self._lock = threading.Lock()

    def _get_payload_bytes(self) -> bytes:
        payload = {
            "service": "SmartNavigation",
            "name": "Smart Navigation Assistive Backend",
            "ip": self.host_ip,
            "port": self.port,
            "protocol": self.protocol,
            "url": f"{self.protocol}://{self.host_ip}:{self.port}",
            "version": "2.0",
            "timestamp": time.time()
        }
        return json.dumps(payload).encode("utf-8")

    def _get_broadcast_addresses(self) -> list[str]:
        """Calculates candidate broadcast addresses on local subnets."""
        addrs = {"255.255.255.255"}
        if self.host_ip and not self.host_ip.startswith("127."):
            parts = self.host_ip.split(".")
            if len(parts) == 4:
                addrs.add(f"{parts[0]}.{parts[1]}.{parts[2]}.255")
                if parts[0] == "10":
                    addrs.add("10.255.255.255")
                elif parts[0] == "172":
                    addrs.add("172.31.255.255")
                elif parts[0] == "192":
                    addrs.add("192.168.255.255")
                    addrs.add("192.168.43.255")
                    addrs.add("192.168.1.255")
        try:
            import psutil
            for iface, if_addrs in psutil.net_if_addrs().items():
                for addr in if_addrs:
                    if getattr(addr, 'broadcast', None):
                        addrs.add(addr.broadcast)
        except Exception:
            pass
        return list(addrs)

    def start(self) -> bool:
        """Starts the UDP broadcast beacon and responder in daemon threads."""
        with self._lock:
            if self.running:
                return True

            try:
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.sock.bind(("", self.discovery_port))
                self.sock.settimeout(1.0)
                self.running = True
            except Exception as e:
                print(f"[DiscoveryBeacon] Bind note on port {self.discovery_port}: {e}")
                # Fallback to ephemeral sender socket if port already in use
                try:
                    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    self.sock.settimeout(1.0)
                    self.running = True
                except Exception as ex:
                    print(f"[DiscoveryBeacon] Error creating sender socket: {ex}")
                    return False

            self.broadcast_thread = threading.Thread(target=self._broadcast_loop, daemon=True, name="DiscoveryBeacon")
            self.listen_thread = threading.Thread(target=self._listen_loop, daemon=True, name="DiscoveryResponder")
            self.broadcast_thread.start()
            self.listen_thread.start()
            print(f"[DISCOVERY] UDP beacon listening on 0.0.0.0:{self.discovery_port}")
            print(f"[DISCOVERY] Auto-discovery active for Android companion (Port {self.discovery_port})")
            return True

    def _broadcast_loop(self):
        """Periodically broadcasts discovery beacon on LAN so Android apps detect it instantly."""
        bcast_addrs = self._get_broadcast_addresses()
        while self.running and self.sock:
            try:
                data = self._get_payload_bytes()
                for b_addr in bcast_addrs:
                    try:
                        self.sock.sendto(data, (b_addr, self.discovery_port))
                    except Exception:
                        pass
            except Exception:
                pass
            time.sleep(1.5)

    def _listen_loop(self):
        """Listens for direct UDP discovery query probes from Android devices and replies immediately."""
        while self.running and self.sock:
            try:
                data, addr = self.sock.recvfrom(2048)
                msg = data.decode("utf-8", errors="ignore").strip()
                if DISCOVERY_MAGIC_REQ in msg or DISCOVERY_MAGIC_PING in msg or "DISCOVER" in msg:
                    client_ip, client_port = addr
                    reply = self._get_payload_bytes()
                    print(f"\n[DISCOVERY] Probe received from {client_ip}:{client_port}")
                    # Send response to the probe sender's port
                    try:
                        self.sock.sendto(reply, (client_ip, client_port))
                    except Exception:
                        pass
                    # ALSO send response directly to port 5005 on the client
                    if client_port != self.discovery_port:
                        try:
                            self.sock.sendto(reply, (client_ip, self.discovery_port))
                        except Exception:
                            pass
                    print(f"[DISCOVERY] Sent laptop address https://{self.host_ip}:{self.port} to Android ({client_ip})")
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    print(f"[DiscoveryBeacon] Listen note: {e}")
                break

    def stop(self):
        """Stops the discovery service cleanly."""
        with self._lock:
            if not self.running:
                return
            self.running = False
            if self.sock:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
            print("[DiscoveryBeacon] Stopped.")


def query_local_discovery(timeout: float = 2.0) -> dict | None:
    """
    Client-side discovery helper (used by Android companion / Python client tests)
    to locate the Smart Navigation server on the local Wi-Fi / Hotspot.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(timeout)

    req = f"{DISCOVERY_MAGIC_REQ}|CLIENT_SEARCH".encode("utf-8")
    for target in ["255.255.255.255", "127.0.0.1", "10.255.255.255", "192.168.1.255", "192.168.43.255"]:
        try:
            s.sendto(req, (target, DISCOVERY_PORT))
        except Exception:
            pass

    start = time.time()
    while time.time() - start < timeout:
        try:
            data, addr = s.recvfrom(2048)
            info = json.loads(data.decode("utf-8"))
            if info.get("service") == "SmartNavigation":
                s.close()
                return info
        except socket.timeout:
            break
        except Exception:
            continue

    s.close()
    return None
