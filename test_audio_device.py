import pyaudio
import speech_recognition as sr

p = pyaudio.PyAudio()
try:
    default_dev = p.get_default_input_device_info()
    print("Default input device:", default_dev["name"], "Index:", default_dev["index"])
except Exception as e:
    print("Default input device error:", e)

print("\nAll Input Devices:")
for i in range(p.get_device_count()):
    dev = p.get_device_info_by_index(i)
    if dev["maxInputChannels"] > 0:
        print(f"Device {i}: {dev['name']} | HostAPI: {dev['hostApi']} | Channels: {dev['maxInputChannels']} | Rate: {dev['defaultSampleRate']}")

p.terminate()

print("\nTesting sr.Microphone...")
try:
    mic = sr.Microphone()
    r = sr.Recognizer()
    with mic as source:
        print("Opened default mic successfully.")
        print(f"Sample Rate: {source.SAMPLE_RATE}, Sample Width: {source.SAMPLE_WIDTH}")
        r.adjust_for_ambient_noise(source, duration=0.3)
        print("Energy threshold after adjust:", r.energy_threshold)
except Exception as e:
    print("sr.Microphone error:", e)
