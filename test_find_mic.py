import pyaudio
import speech_recognition as sr

def find_best_microphone_index():
    p = pyaudio.PyAudio()
    mic_names = sr.Microphone.list_microphone_names()
    print("Available microphone names:")
    candidates = []
    for idx, name in enumerate(mic_names):
        print(f"[{idx}] {name}")
        name_lower = name.lower()
        # Exclude loopback / virtual mixer devices
        if any(bad in name_lower for bad in ["stereo mix", "sound mapper", "primary sound", "what u hear", "wave"]):
            continue
        
        # Priority 1: Realtek HD Audio Mic, Internal Mic, Microphone Array
        if any(good in name_lower for good in ["realtek", "array", "microphone", "mic input", "headset", "airdope", "hands-free"]):
            priority = 1
            if "realtek" in name_lower and "mic" in name_lower:
                priority = 0
            elif "headset" in name_lower or "airdope" in name_lower:
                priority = 2
            candidates.append((priority, idx, name))
        else:
            candidates.append((3, idx, name))

    p.terminate()
    if candidates:
        candidates.sort(key=lambda x: x[0])
        best = candidates[0]
        print(f"\nBest Selected Microphone: [{best[1]}] {best[2]} (Priority {best[0]})")
        return best[1]
    return None

best_idx = find_best_microphone_index()
print("Selected Index:", best_idx)

# Test creating sr.Microphone with best_idx
try:
    mic = sr.Microphone(device_index=best_idx)
    r = sr.Recognizer()
    with mic as source:
        print(f"Successfully opened mic index {best_idx}: SampleRate={source.SAMPLE_RATE}")
except Exception as e:
    print("Error opening selected mic:", e)
