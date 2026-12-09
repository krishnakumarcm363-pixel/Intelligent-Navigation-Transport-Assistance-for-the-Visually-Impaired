# Smart Navigation Android Companion App

An accessible, zero-configuration Android companion application designed specifically for visually impaired users. It pairs with the **Smart Navigation Laptop System** over Wi-Fi / Mobile Hotspot to stream high-accuracy GPS coordinates and deliver accessible voice destination input.

---

## 🌟 Key Features

1. **Zero-Configuration Automatic Discovery**:
   - Automatically finds the laptop Smart Navigation server using UDP beacons and probe broadcasts on port `5005`.
   - No QR code scanning or IP typing required by the user.

2. **Google Assistant Voice Launch**:
   - Say: *"Hey Google, open Smart Navigation"* to launch directly into assistive mode.

3. **Continuous High-Accuracy GPS Broadcast**:
   - Streams fused real-time GPS coordinates (1 Hz) to `https://<laptop_ip>:5000/api/gps`.
   - Runs in an Android Foreground Service with partial wake lock so updates never pause when the screen locks or app is backgrounded.

4. **Accessible TalkBack & Voice Input**:
   - Large touch target button (>140dp) with tactile haptic feedback.
   - Screen reader announcements (`TYPE_ANNOUNCEMENT`) for all connection and destination states.
   - High contrast UI with dark background (`#121212`) and accessible text.
   - Streams voice destination to `/api/voice` supporting both on-device Speech-to-Text and raw audio upload for server-side Whisper transcription.

5. **Self-Signed SSL Support**:
   - Built-in `TrustManager` to connect securely to the local development HTTPS server.

---

## 📱 System Requirements

- **Android OS**: Android 8.0 (API Level 26) or higher.
- **Hardware**: Android smartphone with GPS, Wi-Fi / Hotspot, and Microphone.
- **Network**: Phone and Laptop connected to the same Wi-Fi network or Phone Mobile Hotspot.

---

## 🚀 Building & Installing

### Option 1: Build with Android Studio
1. Open Android Studio.
2. Select **Open** and navigate to `Smart_Navigation_System/android_app`.
3. Allow Gradle to sync dependencies (`OkHttp`, `Play Services Location`, `Coroutines`, `Material Components`).
4. Connect your Android phone via USB (with USB Debugging enabled).
5. Click **Run 'app'** (`Shift + F10`).

### Option 2: Build with Gradle Command Line
```bash
cd android_app
./gradlew assembleDebug
# Install on connected Android device via ADB:
adb install app/build/outputs/apk/debug/app-debug.apk
```

---

## 🔧 Permissions Setup

When launched for the first time, grant the following permissions:
- **Location**: "Allow all the time" or "While using the app" (High Accuracy / Precise Location).
- **Microphone / Audio**: "Allow while using the app".
- **Notifications**: "Allow" (for background GPS streaming status).

---

## 🦯 Blind User Workflow

1. Turn on Phone **Mobile Hotspot** and connect the Laptop, OR connect both to the same Wi-Fi network.
2. Say *"Hey Google, open Smart Navigation"*, or tap the icon on the home screen.
3. The app automatically discovers the laptop server within 100 milliseconds and starts streaming GPS.
4. When the user arrives at the bus stop and the system asks *"Where do you want to go?"*, tap the large center button on the screen:
   - Phone vibrates once: speak transit hub name (e.g. *"Majestic"*, *"Shivajinagar"*, *"KBS"*).
   - Phone vibrates twice when recognized and verified by the BMTC route matching engine.
