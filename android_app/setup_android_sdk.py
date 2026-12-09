import sys
import os
import urllib.request
import zipfile
import subprocess
from pathlib import Path

SDK_DIR = Path(os.environ.get("LOCALAPPDATA", "C:\\Users\\krish\\AppData\\Local")) / "Android" / "Sdk"
CMDLINE_TOOLS_URL = "https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip"
ZIP_PATH = Path("C:\\Users\\krish\\AppData\\Local\\Temp\\cmdline-tools.zip")

print(f"Target SDK Directory: {SDK_DIR}")

def setup():
    SDK_DIR.mkdir(parents=True, exist_ok=True)
    tools_latest = SDK_DIR / "cmdline-tools" / "latest" / "bin" / "sdkmanager.bat"
    
    if not tools_latest.exists():
        print(f"Downloading Android Command Line Tools from {CMDLINE_TOOLS_URL}...")
        urllib.request.urlretrieve(CMDLINE_TOOLS_URL, str(ZIP_PATH))
        print("Extracting command line tools...")
        with zipfile.ZipFile(str(ZIP_PATH), 'r') as zip_ref:
            zip_ref.extractall(str(SDK_DIR / "cmdline-tools"))
        
        # Google zip contains 'cmdline-tools' folder. Move contents to 'latest'
        extracted_folder = SDK_DIR / "cmdline-tools" / "cmdline-tools"
        latest_folder = SDK_DIR / "cmdline-tools" / "latest"
        if extracted_folder.exists() and not latest_folder.exists():
            extracted_folder.rename(latest_folder)
            
        print("Command line tools ready.")
        if ZIP_PATH.exists():
            ZIP_PATH.unlink()
    else:
        print("Command line tools already present.")

    # Write local.properties for the project
    local_props = Path(r"C:\Users\krish\OneDrive\Desktop\Smart_Navigation_System\android_app\local.properties")
    sdk_dir_escaped = str(SDK_DIR).replace("\\", "\\\\")
    local_props.write_text(f"sdk.dir={sdk_dir_escaped}\n")
    print(f"Wrote local.properties with sdk.dir={SDK_DIR}")

    # Run sdkmanager to install platforms;android-34 and build-tools;34.0.0
    sdkmanager = SDK_DIR / "cmdline-tools" / "latest" / "bin" / "sdkmanager.bat"
    if sdkmanager.exists():
        print("Accepting licenses and installing platform-tools, platforms;android-34, build-tools;34.0.0...")
        # Accept licenses
        p = subprocess.Popen(
            [str(sdkmanager), "--licenses", f"--sdk_root={SDK_DIR}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        stdout, stderr = p.communicate(input="y\ny\ny\ny\ny\ny\ny\ny\n")
        print("Licenses output:", stdout[:300])

        # Install components
        p2 = subprocess.run(
            [str(sdkmanager), f"--sdk_root={SDK_DIR}", "platforms;android-34", "build-tools;34.0.0", "platform-tools"],
            capture_output=True,
            text=True
        )
        print("Installation return code:", p2.returncode)
        print(p2.stdout[-500:])

if __name__ == "__main__":
    setup()
