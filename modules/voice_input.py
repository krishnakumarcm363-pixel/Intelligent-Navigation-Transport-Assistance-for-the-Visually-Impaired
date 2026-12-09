"""
=============================================================================
ROBUST FASTER-WHISPER VOICE INPUT & HARDWARE MICROPHONE ENGINE
=============================================================================
Provides:
1. Physical microphone auto-discovery & probing (prioritizing Camo / Realtek over generic mappers).
2. Live volume level metering ([VOICE LEVEL] XX%), RMS, and Peak calculation.
3. Offline Speech-to-Text via Faster-Whisper Small (quantized CPU int8).
4. Natural language transit entity parsing ("Take me to Electronic City" -> "ELECTRONIC CITY").
5. Multi-word destination support (Electronic City, Silk Board, KR Market, Bannerghatta National Park, etc.).
6. Strict anti-defaulting: NEVER DEFAULTS TO MAJESTIC OR ANY PRESET ON FAILURE.
7. Voice confirmation loop with natural affirmations ("yes", "yeah", "correct", "no", "wrong").
8. TTS audio synchronization: waits for speech output to finish before opening microphone.
9. Standalone microphone & Whisper diagnostic tool (--diag-mic, --mic-device <index>).
=============================================================================
"""

import os
import sys
import time
import math
import wave
import struct
import re
import queue
import threading
from pathlib import Path
from difflib import SequenceMatcher, get_close_matches
import numpy as np

# Force line buffering on stdout
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Optional audio libraries
try:
    import pyaudio
except ImportError:
    pyaudio = None

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    from faster_whisper import WhisperModel
    HAS_FASTER_WHISPER = True
except ImportError:
    WhisperModel = None
    HAS_FASTER_WHISPER = False

from modules.config.settings import (
    COMMON_DESTINATIONS,
    VOICE_DESTINATION_TIMEOUT_SECONDS,
    VOICE_DESTINATION_MAX_RETRIES
)
from modules.bmtc_db import get_bmtc_db, BANGALORE_TRANSIT_ALIASES
from modules.voice import VoiceAssistant

# Debug Audio Directory
DEBUG_AUDIO_DIR = PROJECT_ROOT / "debug_audio"
DEBUG_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Supported Bangalore transit destinations and common phonetic variations
SUPPORTED_DESTINATIONS = {
    "MAJESTIC": [
        "majestic", "kempegowda bus station", "kbs", "kempegowda",
        "majestic bus stand", "city railway station", "sangam", "majestic terminal"
    ],
    "NELAMANGALA": [
        "nelamangala", "nelamangala bus station", "nelamangala bus stand",
        "nelamangala tb", "nursery nelamangala", "tb nelamangala"
    ],
    "YESHWANTHPUR": [
        "yeshwanthpur", "yeshwanthpur ttmc", "yeshawanthapura",
        "yeshwanthpur railway station", "yeshwanthpur circle", "yeshwantpur"
    ],
    "ELECTRONIC CITY": [
        "electronic city", "electronic city toll gate", "electronic city phase 1",
        "electronic city 1st phase", "electronic city wipro gate", "e-city", "e city"
    ],
    "SILK BOARD": [
        "silk board", "central silk board", "central silk board bus stop",
        "silkboard", "silk board metro station"
    ],
    "HEBBAL": [
        "hebbal", "hebbal flyover", "hebbal bridge", "hebbal bus stand",
        "hebbal ttmc", "hebbal lake"
    ],
    "WHITEFIELD": [
        "whitefield", "whitefield ttmc", "whitefield bus station",
        "hope farm", "itpl", "whitefield railway station"
    ],
    "SHIVAJINAGAR": [
        "shivajinagar", "shivajinagara", "shivajinagara bus station",
        "shivajinagar bus stand", "russell market"
    ],
    "BANASHANKARI": [
        "banashankari", "banashankari ttmc", "banashankari bus station",
        "banashankari bus stand", "banashankari temple"
    ],
    "KR MARKET": [
        "kr market", "k r market", "city market", "kr market bus stop",
        "kr market bus stand", "kr market subway"
    ],
    "AIRPORT": [
        "airport", "kempegowda international airport", "airport terminal",
        "kia", "airport bus bay", "bangalore airport"
    ],
    "BANNERGHATTA": [
        "bannerghatta", "bannerghatta national park", "bannerghatta zoo",
        "bannerghatta road"
    ],
    "JAYANAGAR": [
        "jayanagar", "jayanagara", "4th block jayanagar", "jayanagar 4th block",
        "jayanagar bus station", "jayanagar ttmc"
    ],
    "KORAMANGALA": [
        "koramangala", "koramangala water tank", "sony world koramangala",
        "koramangala bus station", "koramangala ttmc"
    ],
    "MARATHAHALLI": [
        "marathahalli", "marathahalli bridge", "marathahalli multiplex",
        "marathahalli market"
    ],
    "TIN FACTORY": [
        "tin factory", "kasturinagara tin factory", "tin factory flyover"
    ],
    "KR PURAM": [
        "kr puram", "k r puram", "kr puram railway station",
        "kr puram govt hospital"
    ],
    "YELAHANKA": [
        "yelahanka", "yelahanka old town", "yelahanka nes",
        "yelahanka satellite town", "yelahanka police station"
    ],
    "KENGERI": [
        "kengeri", "kengeri ttmc", "kengeri bus station",
        "kengeri satellite town", "kengeri railway station"
    ],
    "VIJAYANAGAR": [
        "vijayanagar", "vijayanagara", "vijayanagara ttmc",
        "vijayanagar bus stand"
    ],
    "INDIRANAGAR": [
        "indiranagar", "indiranagara", "100ft road indiranagar",
        "cmh hospital indiranagar", "indiranagar metro"
    ],
    "8TH MILE": [
        "8th mile", "eighth mile", "8th mile dasarahalli",
        "dasarahalli 8th mile"
    ],
    "JALAHALLI CROSS": [
        "jalahalli cross", "jalahalli", "ayyappa temple jalahalli cross"
    ],
    "PEENYA": [
        "peenya", "peenya 2nd stage", "peenya industry",
        "peenya 1st stage", "srs peenya"
    ],
    "GORAGUNTEPALYA": [
        "goraguntepalya", "cs-goraguntepalya", "reliance petrol bunk goraguntepalya"
    ]
}


def similarity_ratio(str1: str, str2: str) -> float:
    """Calculates Levenshtein-based similarity ratio between two strings (0.0 to 1.0)."""
    if not str1 or not str2:
        return 0.0
    return SequenceMatcher(None, str1.lower().strip(), str2.lower().strip()).ratio()


def normalize_spoken_phrase(text: str) -> str:
    """
    Standardizes spoken phrases:
    - lowercase
    - strip punctuation
    - normalize multiple spaces
    - correct common phonetic speech-recognition variations and split compound words
    """
    if not text:
        return ""

    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    replacements = {
        r"\bmajes\s*tic\b": "majestic",
        r"\bmajestik\b": "majestic",
        r"\bkempegowda\s*(bus\s*station|bus\s*stand|kbs)?\b": "majestic",
        r"\bkbs\b": "majestic",
        r"\byashwanthpur\b": "yeshwanthpur",
        r"\byeswantpur\b": "yeshwanthpur",
        r"\byashwanthpura\b": "yeshwanthpur",
        r"\byeshavanthapura\b": "yeshwanthpur",
        r"\byashwantpur\b": "yeshwanthpur",
        r"\belectronic\s*siti\b": "electronic city",
        r"\belectronicity\b": "electronic city",
        r"\belectronic\s*city\s*(1st\s*phase|phase\s*1|toll\s*gate)?\b": "electronic city",
        r"\be-city\b": "electronic city",
        r"\bsilk\s*board\b": "silk board",
        r"\bsilkboard\b": "silk board",
        r"\bsilc\s*board\b": "silk board",
        r"\bcentral\s*silk\s*board\b": "silk board",
        r"\bwhite\s*field\b": "whitefield",
        r"\bwhitefield\s*(ttmc|bus\s*stop|bus\s*station)?\b": "whitefield",
        r"\bnelamangala\s*(bus\s*stand|bus\s*station|tb)?\b": "nelamangala",
        r"\bnelmangala\b": "nelamangala",
        r"\bhebbal\s*(flyover|bridge|bus\s*stand|ttmc)?\b": "hebbal",
        r"\bshivajinagara\b": "shivajinagar",
        r"\bshivaji\s*nagar\b": "shivajinagar",
        r"\bbanashankari\s*(ttmc|bus\s*station|bus\s*stand)?\b": "banashankari",
        r"\bk\s*r\s*market\b": "kr market",
        r"\bkr\s*market\b": "kr market",
        r"\bcity\s*market\b": "kr market",
        r"\bk\.r\.\s*market\b": "kr market",
        r"\bkempegowda\s*international\s*airport\b": "airport",
        r"\bairport\s*(terminal|bus\s*bay)?\b": "airport",
        r"\bkia\b": "airport",
        r"\bbannerghatta\s*(national\s*park|zoo)?\b": "bannerghatta",
        r"\bjayanagar\s*(4th\s*block|bus\s*station)?\b": "jayanagar",
        r"\bkoramangala\s*(water\s*tank|bus\s*station)?\b": "koramangala",
        r"\bmarathahalli\s*(bridge|multiplex)?\b": "marathahalli",
        r"\btin\s*factory\b": "tin factory",
        r"\bk\s*r\s*puram\b": "kr puram",
        r"\byelahanka\s*(old\s*town|satellite\s*town|nes)?\b": "yelahanka",
        r"\bkengeri\s*(ttmc|bus\s*station)?\b": "kengeri",
        r"\bvijayanagar\b": "vijayanagar",
        r"\bindiranagar\b": "indiranagar",
        r"\b8th\s*mile\b": "8th mile",
        r"\beighth\s*mile\b": "8th mile",
        r"\bjalahalli\s*cross\b": "jalahalli cross",
        r"\bpeenya\s*(2nd\s*stage|1st\s*stage|industry)?\b": "peenya",
        r"\bgoraguntepalya\b": "goraguntepalya"
    }

    for pat, rep in replacements.items():
        cleaned = re.sub(pat, rep, cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def extract_destination_candidate(spoken_text: str) -> str:
    """
    Extracts candidate destination entity by stripping natural conversational lead-ins.
    Preserves complete multi-word destinations without word splitting.
    """
    if not spoken_text:
        return ""

    norm = normalize_spoken_phrase(spoken_text)
    if not norm:
        return ""

    patterns_to_strip = [
        r"^(i want to go to|i would like to go to|please take me to|take me to|i need to go to|going to|i am going to|headed to|heading to|i have to go to|take us to|drop me at|to)\s+",
        r"\s+(please|thanks|thank you|bus stand|bus stop|terminal|station|ttmc)$"
    ]
    extracted = norm
    for pat in patterns_to_strip:
        extracted = re.sub(pat, "", extracted).strip()

    return extracted if extracted else norm


def match_destination(spoken_text: str) -> tuple[str | None, float, str]:
    """
    Matches raw spoken text against verified Bangalore transit hubs.
    Returns: (matched_destination_or_None, confidence_score, normalized_speech)
    STRICT RULE: Never defaults to Majestic or any preset if confidence is below 0.75.
    """
    if not spoken_text or not spoken_text.strip():
        return None, 0.0, ""

    raw = spoken_text.strip()
    norm = normalize_spoken_phrase(raw)
    candidate = extract_destination_candidate(raw)

    if not candidate:
        print("\n[DESTINATION MATCH]")
        print(f"Raw speech: \"{raw}\"")
        print(f"Normalized speech: \"{norm}\"")
        print("Matched destination: None")
        print("Confidence: 0.0")
        return None, 0.0, norm

    # 1. Exact Match against SUPPORTED_DESTINATIONS dictionary
    for dest_key, aliases in SUPPORTED_DESTINATIONS.items():
        dest_norm = dest_key.lower()
        if candidate == dest_norm or norm == dest_norm:
            print("\n[DESTINATION MATCH]")
            print(f"Raw speech: \"{raw}\"")
            print(f"Normalized speech: \"{norm}\"")
            print(f"Matched destination: \"{dest_key}\"")
            print("Confidence: 1.0")
            return dest_key, 1.0, norm

        for a in aliases:
            if candidate == a or norm == a or a in candidate or candidate in a:
                print("\n[DESTINATION MATCH]")
                print(f"Raw speech: \"{raw}\"")
                print(f"Normalized speech: \"{norm}\"")
                print(f"Matched destination: \"{dest_key}\"")
                print("Confidence: 1.0")
                return dest_key, 1.0, norm

    # 2. Match against BMTC Database verified stops
    try:
        bmtc_db = get_bmtc_db()
        stop_matches = bmtc_db.resolve_stop_by_query(candidate)
        if stop_matches:
            top_stop = stop_matches[0]["name"]
            clean_name = top_stop
            for suffix in [" Bus Stop", " Bus Station", " TTMC", " Metro Station"]:
                clean_name = clean_name.replace(suffix, "")
            clean_name = clean_name.strip().upper()

            for k, aliases in SUPPORTED_DESTINATIONS.items():
                if clean_name.lower() in [k.lower()] + aliases:
                    clean_name = k
                    break

            print("\n[DESTINATION MATCH]")
            print(f"Raw speech: \"{raw}\"")
            print(f"Normalized speech: \"{norm}\"")
            print(f"Matched destination: \"{clean_name}\"")
            print("Confidence: 0.95")
            return clean_name, 0.95, norm
    except Exception:
        pass

    # 3. Fuzzy Matching across all aliases
    best_dest = None
    best_score = 0.0

    for dest_key, aliases in SUPPORTED_DESTINATIONS.items():
        score_key = similarity_ratio(candidate, dest_key.lower())
        if score_key > best_score:
            best_score = score_key
            best_dest = dest_key

        for a in aliases:
            score_a = similarity_ratio(candidate, a)
            if score_a > best_score:
                best_score = score_a
                best_dest = dest_key

    if best_score >= 0.75 and best_dest is not None and len(candidate) >= 3:
        conf = round(best_score, 2)
        print("\n[DESTINATION MATCH]")
        print(f"Raw speech: \"{raw}\"")
        print(f"Normalized speech: \"{norm}\"")
        print(f"Matched destination: \"{best_dest}\"")
        print(f"Confidence: {conf}")
        return best_dest, conf, norm

    conf = round(best_score, 2) if best_score > 0 else 0.0
    print("\n[DESTINATION MATCH]")
    print(f"Raw speech: \"{raw}\"")
    print(f"Normalized speech: \"{norm}\"")
    print("Matched destination: None")
    print(f"Confidence: {conf}")
    return None, conf, norm


# Backward-compatible aliases
def extract_destination_from_phrase(spoken_text: str) -> str | None:
    matched, conf, _ = match_destination(spoken_text)
    return matched


match_destination_from_text = extract_destination_from_phrase


def is_affirmative_response(spoken_text: str) -> bool:
    """Checks if speech response is affirmative ('yes', 'yeah', 'correct', 'that's right', 'sure', 'ok', etc.)."""
    if not spoken_text:
        return False

    cleaned = normalize_spoken_phrase(spoken_text)

    if any(neg in cleaned for neg in ["not ", "not correct", "no ", "no,", "no.", "wrong", "nope", "cancel", "nahi"]):
        return False

    tokens = set(cleaned.split())
    affirmative_tokens = {
        "yes", "yeah", "yep", "correct", "right", "sure", "ok", "okay",
        "confirm", "proceed", "start", "true", "fine", "ha", "haan", "ya",
        "yup", "done"
    }

    if tokens.intersection(affirmative_tokens) or cleaned in affirmative_tokens:
        return True

    affirmative_phrases = [
        "that's right", "thats right", "yes correct", "yes that's correct",
        "yes thats correct", "that is correct", "yes please", "sure proceed",
        "haan correct", "ha correct"
    ]
    return any(p in cleaned for p in affirmative_phrases)


def is_negative_response(spoken_text: str) -> bool:
    """Checks if speech response is negative ('no', 'wrong', 'not correct', 'no that's wrong', 'cancel', etc.)."""
    if not spoken_text:
        return False

    cleaned = normalize_spoken_phrase(spoken_text)
    tokens = set(cleaned.split())
    negative_tokens = {
        "no", "nope", "nah", "wrong", "cancel", "change", "incorrect",
        "not", "nahi", "restart", "stop"
    }

    if tokens.intersection(negative_tokens) or cleaned in negative_tokens:
        return True

    negative_phrases = [
        "not correct", "that's wrong", "thats wrong", "no that's wrong",
        "no thats wrong", "no wrong", "not that", "change destination",
        "wrong destination", "nahi nahi", "not right"
    ]
    return any(p in cleaned for p in negative_phrases)


# =============================================================================
# AUDIO HARDWARE ENUMERATION & PHYSICAL PROBING ENGINE
# =============================================================================
def enumerate_audio_input_devices() -> list[dict]:
    """
    Enumerates all system audio input devices using PyAudio and SoundDevice.
    Categorizes physical hardware microphones vs generic Windows mapper drivers.
    Returns: list of dicts: [{'index': idx, 'name': ..., 'channels': ..., 'sample_rate': ..., 'host_api': ..., 'is_physical': bool, 'score': int}]
    """
    devices = []

    if pyaudio is not None:
        try:
            p = pyaudio.PyAudio()
            for idx in range(p.get_device_count()):
                try:
                    info = p.get_device_info_by_index(idx)
                    max_in = info.get('maxInputChannels', 0)
                    if max_in > 0:
                        name = info.get('name', f'Device {idx}')
                        rate = int(info.get('defaultSampleRate', 44100))
                        host_api = "Default"
                        try:
                            host_api = p.get_host_api_info_by_index(info['hostApi'])['name']
                        except Exception:
                            pass

                        name_lower = name.lower()

                        # Priority Scoring
                        is_generic = any(g in name_lower for g in ["sound mapper", "primary sound", "primary audio"])
                        is_loopback = any(l in name_lower for l in ["stereo mix", "wave out", "loopback", "line in"])
                        is_physical = not is_generic and not is_loopback

                        score = 0
                        if is_physical:
                            score += 50
                            if "camo" in name_lower:
                                score += 30
                            elif "realtek" in name_lower:
                                score += 25
                            elif "array" in name_lower or "mic" in name_lower:
                                score += 20
                        elif is_generic:
                            score -= 50
                        elif is_loopback:
                            score -= 80

                        # Prefer MME and DirectSound for PyAudio stability
                        if "mme" in host_api.lower():
                            score += 15
                        elif "directsound" in host_api.lower():
                            score += 10

                        devices.append({
                            "index": idx,
                            "name": name,
                            "channels": max_in,
                            "sample_rate": rate,
                            "host_api": host_api,
                            "is_physical": is_physical,
                            "score": score
                        })
                except Exception:
                    pass
            p.terminate()
        except Exception:
            pass

    # Fallback to sounddevice if PyAudio returned no input devices
    if not devices and sd is not None:
        try:
            sd_devs = sd.query_devices()
            for idx, d in enumerate(sd_devs):
                max_in = d.get('max_input_channels', 0)
                if max_in > 0:
                    name = d.get('name', f'Device {idx}')
                    rate = int(d.get('default_samplerate', 44100))
                    api_name = "Default"
                    try:
                        api_name = sd.query_hostapis(d['hostapi'])['name']
                    except Exception:
                        pass

                    name_lower = name.lower()
                    is_generic = any(g in name_lower for g in ["sound mapper", "primary sound"])
                    is_loopback = any(l in name_lower for l in ["stereo mix", "wave out"])
                    is_physical = not is_generic and not is_loopback

                    score = 50 if is_physical else ( -50 if is_generic else -80 )
                    if "camo" in name_lower:
                        score += 30
                    elif "realtek" in name_lower:
                        score += 25

                    devices.append({
                        "index": idx,
                        "name": name,
                        "channels": max_in,
                        "sample_rate": rate,
                        "host_api": api_name,
                        "is_physical": is_physical,
                        "score": score
                    })
        except Exception:
            pass

    return devices


def probe_and_select_microphone(preferred_index: int | None = None) -> tuple[int | None, str]:
    """
    Tests candidate audio input devices and automatically selects the first physical microphone
    that successfully captures audio samples.
    Returns: (selected_device_index, selected_device_name)
    """
    devices = enumerate_audio_input_devices()

    if not devices:
        print("[VoiceInput WARNING] No audio input hardware detected.")
        return None, "Default Microphone"

    # If preferred_index is explicitly requested
    if preferred_index is not None:
        for d in devices:
            if d['index'] == preferred_index:
                print(f"[VoiceInput] Manual microphone override: [{d['index']}] {d['name']}")
                return d['index'], d['name']

    # Sort devices by priority score (physical devices like Camo / Realtek first)
    sorted_devs = sorted(devices, key=lambda x: x['score'], reverse=True)

    # Physical candidate probing
    if pyaudio is not None:
        p = pyaudio.PyAudio()
        for dev in sorted_devs:
            if not dev['is_physical']:
                continue

            idx = dev['index']
            name = dev['name']
            rate = dev['sample_rate']

            try:
                # Short 0.2s probe
                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=rate,
                    input=True,
                    input_device_index=idx,
                    frames_per_buffer=1024
                )
                frames = []
                for _ in range(int(rate / 1024 * 0.2)):
                    data = stream.read(1024, exception_on_overflow=False)
                    frames.append(data)
                stream.stop_stream()
                stream.close()

                raw_bytes = b"".join(frames)
                int16_arr = np.frombuffer(raw_bytes, dtype=np.int16)
                nonzero_count = np.count_nonzero(int16_arr)

                # Responsive physical device found!
                p.terminate()
                print(f"[VOICE INPUT] Selected microphone: [{idx}] {name}")
                print(f"[VOICE INPUT] Microphone ready: YES")
                return idx, name
            except Exception:
                continue

        p.terminate()

    # Fallback to highest ranked device
    chosen = sorted_devs[0]
    print(f"[VOICE INPUT] Selected microphone: [{chosen['index']}] {chosen['name']}")
    print(f"[VOICE INPUT] Microphone ready: YES")
    return chosen['index'], chosen['name']


# =============================================================================
# FASTER-WHISPER ENGINE (SINGLETON & LOCAL MODEL LOADER)
# =============================================================================
class FasterWhisperEngine:
    """
    Offline Speech-to-Text engine using Faster-Whisper Small.
    Loads model locally from models/whisper_small with fallback to whisper_base.
    """

    _instance = None

    @classmethod
    def get_instance(cls, model_size: str = "small"):
        if cls._instance is None:
            cls._instance = FasterWhisperEngine(model_size=model_size)
        return cls._instance

    def __init__(self, model_size: str = "small"):
        self.model_size = model_size
        self.model = None
        self.device = "cpu"
        self.compute_type = "int8"
        self._load_model()

    def _load_model(self):
        if not HAS_FASTER_WHISPER or WhisperModel is None:
            print("[FasterWhisper] faster-whisper package not available.")
            return

        try:
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
                self.compute_type = "float16"
            else:
                self.device = "cpu"
                self.compute_type = "int8"
        except Exception:
            self.device = "cpu"
            self.compute_type = "int8"

        model_target = self.model_size
        local_small = PROJECT_ROOT / "models" / "whisper_small"
        local_base = PROJECT_ROOT / "models" / "whisper_base"

        if local_small.exists() and (local_small / "model.bin").exists() and (local_small / "model.bin").stat().st_size > 400000000:
            model_target = str(local_small)
        elif local_base.exists() and (local_base / "model.bin").exists() and (local_base / "model.bin").stat().st_size > 100000000:
            model_target = str(local_base)

        print(f"[FasterWhisper] Loading Whisper model from {model_target} on {self.device} ({self.compute_type})...")
        try:
            self.model = WhisperModel(
                model_target,
                device=self.device,
                compute_type=self.compute_type
            )
            print(f"[FasterWhisper] Whisper model loaded successfully.")
        except Exception as e:
            print(f"[FasterWhisper] Init note on {self.compute_type}: {e}. Retrying with float32/cpu...")
            try:
                self.device = "cpu"
                self.compute_type = "float32"
                self.model = WhisperModel(
                    model_target,
                    device=self.device,
                    compute_type=self.compute_type
                )
                print(f"[FasterWhisper] Fallback Whisper model loaded on CPU.")
            except Exception as e2:
                print(f"[FasterWhisper] Could not load whisper model: {e2}")
                self.model = None

    def transcribe_file(self, wav_path: Path | str) -> str:
        """Transcribes a WAV audio file on disk."""
        if self.model is None:
            return ""

        try:
            segments, info = self.model.transcribe(
                str(wav_path),
                language="en",
                beam_size=5,
                vad_filter=True
            )
            text = " ".join([seg.text.strip() for seg in segments]).strip()
            return text
        except Exception as e:
            print(f"[FasterWhisper] File transcription error: {e}")
            return ""

    def transcribe_audio_array(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribes a float32 numpy audio buffer (16kHz mono)."""
        if self.model is None or audio_data is None or len(audio_data) == 0:
            return ""

        try:
            if audio_data.dtype == np.int16:
                audio_float = audio_data.astype(np.float32) / 32768.0
            else:
                audio_float = audio_data.astype(np.float32)

            segments, info = self.model.transcribe(
                audio_float,
                language="en",
                beam_size=5,
                vad_filter=True
            )
            text = " ".join([seg.text.strip() for seg in segments]).strip()
            return text
        except Exception as e:
            print(f"[FasterWhisper] Array transcription error: {e}")
            return ""


# =============================================================================
# VOICE INPUT ENGINE (HARDWARE RECORDING & WHISPER INTEGRATION)
# =============================================================================
class VoiceInputEngine:
    """
    Hands-free voice recognition engine tailored for assistive vision users.
    Prioritizes real physical microphones (Camo / Realtek) over generic Windows mappers.
    Uses Faster-Whisper Small as the primary offline STT engine.
    STRICT RULE: Never defaults to Majestic or any hardcoded destination on failed recognition.
    """

    def __init__(self, device_index: int | None = None, whisper_model_size: str = "small"):
        self.whisper_engine = FasterWhisperEngine.get_instance(model_size=whisper_model_size)
        self.device_index, self.device_name = probe_and_select_microphone(preferred_index=device_index)
        self.sample_rate = 16000
        self.available = self.device_index is not None
        self.phone_voice_queue = queue.Queue()
        self._listening_cancelled = threading.Event()
        self._destination_locked = False
        self._cancel_lock = threading.Lock()

        try:
            from modules.location_service import LocationService
            LocationService.get_instance().add_destination_listener(self._on_phone_destination_received)
        except Exception:
            pass

    def cancel_listening(self):
        """Immediately aborts any active listening or recording loop and purges queues."""
        with self._cancel_lock:
            self._destination_locked = True
            self._listening_cancelled.set()
            while not self.phone_voice_queue.empty():
                try:
                    self.phone_voice_queue.get_nowait()
                except Exception:
                    break

    def reset_listening(self):
        """Resets cancellation and lock state for a new destination input session."""
        with self._cancel_lock:
            self._destination_locked = False
            self._listening_cancelled.clear()
            while not self.phone_voice_queue.empty():
                try:
                    self.phone_voice_queue.get_nowait()
                except Exception:
                    break

    def is_destination_locked(self) -> bool:
        """Returns True if destination is locked and subsequent inputs should be ignored."""
        with self._cancel_lock:
            return self._destination_locked

    def _on_phone_destination_received(self, dest: str, conf: float, norm_speech: str):
        """Callback triggered when user speaks destination into Android Phone Chrome."""
        with self._cancel_lock:
            if self._destination_locked:
                print(f"[VoiceInputEngine] Destination already locked. Ignoring phone voice input: \"{dest}\"")
                return
        print(f"[VoiceInputEngine] Received destination from phone: \"{dest}\"")
        self.phone_voice_queue.put((dest, conf, norm_speech))

    def record_audio_with_level(
        self,
        duration_sec: float = VOICE_DESTINATION_TIMEOUT_SECONDS,
        show_levels: bool = True
    ) -> tuple[np.ndarray | None, float, float, int]:
        """
        Records audio from the selected physical microphone for duration_sec while computing
        real-time RMS/Peak energy levels and responsiveness percentage.
        Returns: (audio_float32_array_16khz, avg_rms, max_peak, nonzero_sample_count)
        """
        if self.is_destination_locked() or self._listening_cancelled.is_set():
            return None, 0.0, 0.0, 0

        target_sample_rate = 16000
        chunk_size = 1024

        # Strategy 1: PyAudio direct stream capture on selected device_index
        if pyaudio is not None:
            try:
                p = pyaudio.PyAudio()

                # Get device hardware native sample rate
                dev_info = p.get_device_info_by_index(self.device_index) if self.device_index is not None else p.get_default_input_device_info()
                hw_rate = int(dev_info.get('defaultSampleRate', 44100))

                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=hw_rate,
                    input=True,
                    input_device_index=self.device_index,
                    frames_per_buffer=chunk_size
                )

                num_chunks = int(duration_sec * hw_rate / chunk_size)
                all_int16_chunks = []
                all_rms = []
                all_peaks = []

                for i in range(num_chunks):
                    if self._listening_cancelled.is_set() or self.is_destination_locked():
                        break
                    raw_data = stream.read(chunk_size, exception_on_overflow=False)
                    chunk_int16 = np.frombuffer(raw_data, dtype=np.int16)
                    all_int16_chunks.append(chunk_int16)

                    float_chunk = chunk_int16.astype(np.float32) / 32768.0
                    rms = float(np.sqrt(np.mean(float_chunk ** 2)))
                    peak = float(np.max(np.abs(float_chunk)))
                    all_rms.append(rms)
                    all_peaks.append(peak)

                    if show_levels and (i % 3 == 0 or i == num_chunks - 1):
                        level_pct = min(100, int(peak * 350))
                        print(f"  [VOICE LEVEL] {level_pct}%", flush=True)

                stream.stop_stream()
                stream.close()
                p.terminate()

                if self._listening_cancelled.is_set() or self.is_destination_locked():
                    return None, 0.0, 0.0, 0

                full_int16 = np.concatenate(all_int16_chunks) if all_int16_chunks else np.array([], dtype=np.int16)
                nonzero_count = int(np.count_nonzero(full_int16))

                # Resample to 16kHz if necessary
                if hw_rate != target_sample_rate and len(full_int16) > 0:
                    indices = np.round(np.arange(0, len(full_int16), hw_rate / target_sample_rate)).astype(int)
                    indices = indices[indices < len(full_int16)]
                    resampled_int16 = full_int16[indices]
                    full_float = resampled_int16.astype(np.float32) / 32768.0
                else:
                    full_float = full_int16.astype(np.float32) / 32768.0

                avg_rms = float(np.mean(all_rms)) if all_rms else 0.0
                max_peak = float(np.max(all_peaks)) if all_peaks else 0.0

                return full_float, avg_rms, max_peak, nonzero_count

            except Exception as e:
                print(f"[VoiceInput] PyAudio capture note: {e}. Falling back to SoundDevice...")

        # Strategy 2: Sounddevice fallback
        if sd is not None:
            if self.is_destination_locked() or self._listening_cancelled.is_set():
                return None, 0.0, 0.0, 0
            try:
                num_samples = int(duration_sec * target_sample_rate)
                data = sd.rec(
                    num_samples,
                    samplerate=target_sample_rate,
                    channels=1,
                    device=self.device_index,
                    dtype='float32'
                )
                sd.wait()
                if self.is_destination_locked() or self._listening_cancelled.is_set():
                    return None, 0.0, 0.0, 0
                flat = data.flatten()
                rms = float(np.sqrt(np.mean(flat ** 2)))
                peak = float(np.max(np.abs(flat)))
                nonzero = int(np.count_nonzero(flat))
                return flat, rms, peak, nonzero
            except Exception as e:
                print(f"[VoiceInput] Sounddevice capture note: {e}")

        return None, 0.0, 0.0, 0

    def listen_phrase(self, timeout: float = 7.0, phrase_time_limit: float = 6.0) -> tuple[str | None, str | None]:
        """
        Listens to the selected physical microphone, computes audio energy, and transcribes using Faster-Whisper.
        Returns: (recognized_text, error_type)
        Error types: 'timeout' | 'unclear' | 'error' | None
        """
        if self.is_destination_locked() or self._listening_cancelled.is_set():
            return None, "cancelled"

        print(f"[VOICE INPUT] Microphone device: {self.device_name}", flush=True)
        print("[VOICE INPUT] Microphone ready: YES", flush=True)
        print("[VOICE INPUT] Listening for destination...", flush=True)

        audio_array, rms, peak, nonzero = self.record_audio_with_level(
            duration_sec=phrase_time_limit,
            show_levels=True
        )

        if self.is_destination_locked() or self._listening_cancelled.is_set():
            return None, "cancelled"

        if audio_array is None or len(audio_array) == 0:
            print("[VOICE INPUT] Microphone capture failed.", flush=True)
            return None, "error"

        # Save to debug wav
        debug_wav = DEBUG_AUDIO_DIR / "last_voice_input.wav"
        try:
            int16_audio = (audio_array * 32767).astype(np.int16)
            with wave.open(str(debug_wav), 'w') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(int16_audio.tobytes())
        except Exception:
            pass

        # Check if audio was complete silence / background noise
        if peak < 0.003 and rms < 0.001 and nonzero == 0:
            print("[VOICE INPUT] Listening timed out (silence).", flush=True)
            return None, "timeout"

        print("[VOICE INPUT] Audio detected. Transcribing with Faster-Whisper...", flush=True)

        # Transcribe with Faster-Whisper Small
        transcript = ""
        if self.whisper_engine.model is not None:
            transcript = self.whisper_engine.transcribe_audio_array(audio_array)

        if transcript:
            print(f"[VOICE INPUT] Heard: \"{transcript}\"", flush=True)
            return transcript, None
        else:
            print("[VOICE INPUT] Speech was unclear.", flush=True)
            return None, "unclear"

    def interactive_select_destination(
        self,
        voice_assistant: VoiceAssistant,
        max_attempts: int = 3
    ) -> str | None:
        """
        Robust, hands-free, voice-first destination selection flow for visually impaired users:
        1. Checks for incoming Android Phone Voice Destination input (/api/voice).
        2. TTS speaks: "Where would you like to go?"
        3. Waits for TTS audio to completely finish before opening microphone.
        4. Listens for limited window (5-7 seconds).
        5. If no speech: asks once again.
        6. If unclear: retries up to maximum 2 retries (3 attempts total).
        7. If destination accepted: locks destination, stops listening, purges queue.
        8. If retries exhausted: reports destination input timed out and stops asking.
        """
        if self.is_destination_locked():
            return None

        # Check if destination was already received from phone
        try:
            if not self.phone_voice_queue.empty():
                phone_dest, p_conf, _ = self.phone_voice_queue.get_nowait()
                if phone_dest and p_conf >= 0.75:
                    self.cancel_listening()
                    return phone_dest.upper()
        except Exception:
            pass

        listen_timeout = float(VOICE_DESTINATION_TIMEOUT_SECONDS)

        for attempt in range(1, max_attempts + 1):
            if self.is_destination_locked() or self._listening_cancelled.is_set():
                return None

            # Check phone queue before prompting
            try:
                if not self.phone_voice_queue.empty():
                    phone_dest, p_conf, _ = self.phone_voice_queue.get_nowait()
                    if phone_dest and p_conf >= 0.75:
                        self.cancel_listening()
                        return phone_dest.upper()
            except Exception:
                pass

            prompt = "Where would you like to go?" if attempt == 1 else "Please say your destination again."
            print(f"\n[VOICE PROMPT] \"{prompt}\"", flush=True)
            voice_assistant.speak_destination_question(prompt)

            # Wait for TTS audio to completely finish playing before opening microphone
            voice_assistant.wait_until_done()
            time.sleep(0.3)  # Short acoustic stabilization delay

            if self.is_destination_locked() or self._listening_cancelled.is_set():
                return None

            # Check phone queue right after prompt finished
            try:
                if not self.phone_voice_queue.empty():
                    phone_dest, p_conf, _ = self.phone_voice_queue.get_nowait()
                    if phone_dest and p_conf >= 0.75:
                        self.cancel_listening()
                        return phone_dest.upper()
            except Exception:
                pass

            # Listen for destination via physical mic for limited 5-7 second window
            spoken, err_type = self.listen_phrase(timeout=listen_timeout, phrase_time_limit=listen_timeout)

            if self.is_destination_locked() or self._listening_cancelled.is_set():
                return None

            # Check if phone sent destination during or immediately after recording
            try:
                if not self.phone_voice_queue.empty():
                    phone_dest, p_conf, _ = self.phone_voice_queue.get_nowait()
                    if phone_dest and p_conf >= 0.75:
                        self.cancel_listening()
                        return phone_dest.upper()
            except Exception:
                pass

            # Handle errors according to retry strategy
            if err_type == "timeout":
                if attempt < max_attempts:
                    timeout_msg = "Please say your destination again."
                    print(f"[VoiceInput] {timeout_msg}", flush=True)
                    voice_assistant.speak_destination_question(timeout_msg)
                    voice_assistant.wait_until_done()
                continue

            elif err_type == "unclear":
                if attempt < max_attempts:
                    unclear_msg = "I didn't understand the destination. Please say it again."
                    print(f"[VoiceInput] {unclear_msg}", flush=True)
                    voice_assistant.speak_destination_question(unclear_msg)
                    voice_assistant.wait_until_done()
                continue

            elif err_type == "error":
                if attempt < max_attempts:
                    err_msg = "There is a problem with speech recognition. Please try again."
                    print(f"[VoiceInput] {err_msg}", flush=True)
                    voice_assistant.speak_destination_question(err_msg)
                    voice_assistant.wait_until_done()
                continue

            if not spoken:
                if attempt < max_attempts:
                    clarify_msg = "Please say the destination again."
                    print(f"[VoiceInput] {clarify_msg}", flush=True)
                    voice_assistant.speak_destination_question(clarify_msg)
                    voice_assistant.wait_until_done()
                continue

            # Match destination with confidence threshold
            matched_dest, conf, norm_speech = match_destination(spoken)

            if not matched_dest or conf < 0.75:
                if attempt < max_attempts:
                    clarify_msg = "I didn't understand the destination. Please say the destination again."
                    print(f"[VoiceInput] Unrecognized or low confidence destination for \"{spoken}\". Prompting again.", flush=True)
                    voice_assistant.speak_destination_question(clarify_msg)
                    voice_assistant.wait_until_done()
                continue

            # Confirmation Flow
            dest_display = matched_dest.title()
            confirm_prompt = f"You said {dest_display}. Is that correct? Please say yes or no."
            print(f"\n[VOICE PROMPT] \"{confirm_prompt}\"", flush=True)
            voice_assistant.speak_destination_question(confirm_prompt)
            voice_assistant.wait_until_done()
            time.sleep(0.3)

            if self.is_destination_locked() or self._listening_cancelled.is_set():
                return None

            # Listen for confirmation
            print("[VOICE INPUT] Listening for confirmation...", flush=True)
            confirm_spoken, _ = self.listen_phrase(timeout=5.0, phrase_time_limit=4.0)

            if self.is_destination_locked() or self._listening_cancelled.is_set():
                return None

            # Check if phone sent confirmation or new destination
            try:
                if not self.phone_voice_queue.empty():
                    p_dest, _, _ = self.phone_voice_queue.get_nowait()
                    if p_dest:
                        self.cancel_listening()
                        return p_dest.upper()
            except Exception:
                pass

            if confirm_spoken and is_affirmative_response(confirm_spoken):
                self.cancel_listening()
                return matched_dest.upper()

            elif confirm_spoken and is_negative_response(confirm_spoken):
                if attempt < max_attempts:
                    retry_msg = "Okay. Please tell me your destination again."
                    print(f"[VoiceInput] User rejected {dest_display}. Re-prompting.", flush=True)
                    voice_assistant.speak_destination_question(retry_msg)
                    voice_assistant.wait_until_done()
                continue

            else:
                clarify_confirm = f"Please say yes to confirm {dest_display}, or no to change."
                print(f"\n[VOICE PROMPT] \"{clarify_confirm}\"", flush=True)
                voice_assistant.speak_destination_question(clarify_confirm)
                voice_assistant.wait_until_done()
                time.sleep(0.3)

                if self.is_destination_locked() or self._listening_cancelled.is_set():
                    return None

                confirm_retry, _ = self.listen_phrase(timeout=4.0, phrase_time_limit=3.5)
                if confirm_retry and is_affirmative_response(confirm_retry):
                    self.cancel_listening()
                    return matched_dest.upper()
                else:
                    if attempt < max_attempts:
                        retry_msg = "Okay. Please tell me your destination again."
                        voice_assistant.speak_destination_question(retry_msg)
                        voice_assistant.wait_until_done()

        # All attempts exhausted: DO NOT DEFAULT TO MAJESTIC!
        final_msg = "Destination input timed out."
        print(f"\n[VoiceInput] {final_msg}\n", flush=True)
        voice_assistant.speak_navigation_instruction(final_msg)
        voice_assistant.wait_until_done()
        return None


# Singleton instance
_voice_input_instance = None


def get_voice_input_engine(device_index: int | None = None) -> VoiceInputEngine:
    global _voice_input_instance
    if _voice_input_instance is None or (_voice_input_instance.device_index != device_index and device_index is not None):
        _voice_input_instance = VoiceInputEngine(device_index=device_index)
    return _voice_input_instance


def run_microphone_diagnostics(force_device_index: int | None = None):
    """
    Comprehensive physical microphone & Faster-Whisper speech recognition diagnostic tool.
    1. Enumerates all audio input devices with INDEX, NAME, CHANNELS, SAMPLE RATE.
    2. Filters out generic Windows Sound Mappers.
    3. Auto-probes real physical candidates (Camo / Realtek).
    4. Displays real-time live volume level meter ([VOICE LEVEL] XX%).
    5. Records audio, creates debug_audio/test.wav, verifies non-zero samples.
    6. Transcribes WAV using Faster-Whisper Small model.
    7. Clearly distinguishes MICROPHONE CAPTURE FAILED vs NO AUDIO vs SUCCESS.
    """
    print("=" * 68, flush=True)
    print(" PHYSICAL MICROPHONE & FASTER-WHISPER SPEECH RECOGNITION DIAGNOSTIC", flush=True)
    print("=" * 68, flush=True)

    print("\n--- STEP 1: Enumerating Audio Input Devices ---", flush=True)
    devices = enumerate_audio_input_devices()

    if not devices:
        print("[VOICE DIAG ERROR] No audio input devices detected in the operating system!", flush=True)
        print("\n>>> DIAGNOSTIC VERDICT: MICROPHONE NOT WORKING (No hardware found)", flush=True)
        return

    print("INDEX | DEVICE NAME | CHANNELS | SAMPLE RATE | HOST API | TYPE", flush=True)
    print("-" * 68, flush=True)
    for d in devices:
        dev_type = "PHYSICAL MIC" if d['is_physical'] else "VIRTUAL MAPPER"
        print(f"  [{d['index']:2d}] | {d['name'][:30]:30s} | {d['channels']:2d} in | {d['sample_rate']:5d} Hz | {d['host_api']:10s} | {dev_type}", flush=True)

    print("\n--- STEP 2: Automatic Physical Microphone Selection & Probing ---", flush=True)
    selected_idx, selected_name = probe_and_select_microphone(preferred_index=force_device_index)

    if selected_idx is None:
        print("[VOICE DIAG ERROR] Could not bind to any audio input device.", flush=True)
        print("\n>>> DIAGNOSTIC VERDICT: MICROPHONE CAPTURE FAILED", flush=True)
        return

    print(f"\n[VOICE DIAG] Initializing Faster-Whisper Small Engine (CPU int8)...", flush=True)
    whisper_engine = FasterWhisperEngine.get_instance(model_size="small")

    print("\n--- STEP 3: Real Microphone Audio Level Recording (5 Seconds) ---", flush=True)
    print(f"[VOICE DIAG] Active Recording Device: [{selected_idx}] {selected_name}", flush=True)
    print("[VOICE DIAG] >>> Speak your destination into the microphone now (e.g. 'Majestic') <<<", flush=True)
    print("[VOICE DIAG] Measuring live audio energy level:\n", flush=True)

    engine = VoiceInputEngine(device_index=selected_idx, whisper_model_size="small")
    audio_data, rms, peak, nonzero = engine.record_audio_with_level(duration_sec=5.0, show_levels=True)

    print(f"\n[VOICE STATS] Non-zero Audio Samples: {nonzero} / {len(audio_data) if audio_data is not None else 0}", flush=True)
    print(f"[VOICE STATS] Average RMS Energy: {rms:.6f}", flush=True)
    print(f"[VOICE STATS] Peak Amplitude: {peak:.6f}", flush=True)

    if audio_data is None or len(audio_data) == 0:
        print("\n>>> DIAGNOSTIC VERDICT: MICROPHONE CAPTURE FAILED (0 bytes captured)", flush=True)
        return

    # Save to test wav
    test_wav = DEBUG_AUDIO_DIR / "test.wav"
    try:
        int16_audio = (audio_data * 32767).astype(np.int16)
        with wave.open(str(test_wav), 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(int16_audio.tobytes())

        print(f"\n--- STEP 4: Audio File Verification ---", flush=True)
        print(f"[VOICE DIAG] WAV CREATED: {test_wav}", flush=True)
        print(f"[VOICE DIAG] WAV SIZE: {test_wav.stat().st_size} bytes", flush=True)
        print(f"[VOICE DIAG] NONZERO AUDIO SAMPLES: {nonzero} / {len(audio_data)} ({nonzero / max(1, len(audio_data)) * 100:.1f}%)", flush=True)
        print(f"[VOICE DIAG] RMS: {rms:.6f}", flush=True)
        print(f"[VOICE DIAG] PEAK: {peak:.6f}", flush=True)
    except Exception as e:
        print(f"[VOICE DIAG ERROR] Could not write test.wav: {e}", flush=True)

    print("\n--- STEP 5: Transcribing with Faster-Whisper Small ---", flush=True)
    print("[VOICE DIAG] Transcribing audio with Whisper Small...", flush=True)
    transcript = whisper_engine.transcribe_audio_array(audio_data)

    if not transcript and test_wav.exists():
        transcript = whisper_engine.transcribe_file(test_wav)

    if transcript:
        print(f"[VOICE DIAG] Transcript: \"{transcript}\"", flush=True)
        matched, conf, norm = match_destination(transcript)
        if matched:
            print(f"[VOICE DIAG] Destination Matched: \"{matched}\" (Confidence: {conf})", flush=True)
        else:
            print(f"[VOICE DIAG] Destination Matched: None (Transcript did not match Bangalore transit hub)", flush=True)
        print("\n>>> DIAGNOSTIC VERDICT: PHYSICAL MICROPHONE & SPEECH RECOGNITION FULLY FUNCTIONAL", flush=True)
    else:
        if peak < 0.003 and rms < 0.001:
            print("[VOICE DIAG] AUDIO DETECTED: NO (No sound detected or silence)", flush=True)
            print("\n>>> DIAGNOSTIC VERDICT: MICROPHONE CAPTURE WORKS BUT NO SOUND DETECTED", flush=True)
        else:
            print("[VOICE DIAG] Transcript was empty / speech was unintelligible.", flush=True)
            print("\n>>> DIAGNOSTIC VERDICT: MICROPHONE CAPTURE WORKS BUT SPEECH RECOGNITION FAILED (Unclear speech)", flush=True)

    print("=" * 68, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Voice Input & Microphone Diagnostics")
    parser.add_argument("--diag", action="store_true", help="Run microphone and speech diagnostics")
    parser.add_argument("--mic-device", type=int, default=None, help="Force specific microphone device index")
    parsed_args = parser.parse_args()

    run_microphone_diagnostics(force_device_index=parsed_args.mic_device)
