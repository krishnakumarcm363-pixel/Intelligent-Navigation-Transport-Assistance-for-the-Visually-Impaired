import sounddevice as sd
import numpy as np
import speech_recognition as sr
import io
import wave

def test_sd_capture():
    print("Testing audio recording using sounddevice...")
    # Find working recording device
    devs = sd.query_devices()
    input_devs = [i for i, d in enumerate(devs) if d['max_input_channels'] > 0 and 'stereo mix' not in d['name'].lower()]
    print("Candidate input devices:", [(i, devs[i]['name']) for i in input_devs])

    # Try default or first candidate
    for dev_idx in input_devs:
        try:
            name = devs[dev_idx]['name']
            print(f"\nTrying device {dev_idx}: {name}")
            fs = 16000
            duration = 1.0  # 1 second test
            print(f"Recording {duration}s from {name}...")
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16', device=dev_idx)
            sd.wait()
            rms = np.sqrt(np.mean(recording.astype(np.float32)**2))
            print(f"Recorded successfully! RMS Energy: {rms:.2f}")

            # Convert to sr.AudioData
            byte_io = io.BytesIO()
            with wave.open(byte_io, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(fs)
                wf.writeframes(recording.tobytes())

            raw_bytes = byte_io.getvalue()
            r = sr.Recognizer()
            audio_data = sr.AudioData(recording.tobytes(), fs, 2)
            print("Successfully created AudioData object for SpeechRecognition.")
            return dev_idx
        except Exception as e:
            print(f"Device {dev_idx} failed: {e}")

    return None

working_dev = test_sd_capture()
print("\nWorking input device index:", working_dev)
