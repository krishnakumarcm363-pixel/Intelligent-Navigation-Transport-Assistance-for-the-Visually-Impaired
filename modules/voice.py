"""
=============================================================================
INTELLIGENT NON-DISTURBING VOICE & PRIORITY TTS ENGINE
=============================================================================
Provides:
1. Multi-tier prioritized speech queue:
   Tier 1: Critical Safety Warning (Interrupts & clears queue immediately)
   Tier 2: Bus Arrival Confirmation
   Tier 3: Bus Stop Arrival
   Tier 4: Navigation Guidance
   Tier 5: Destination Dialog & Confirmation
   Tier 6: Next Stop On-Bus Announcement
   Tier 7: User-Initiated Query Response ("What's ahead?")
   Tier 8: Normal Obstacle Alert (Non-urgent, quiet mode)
2. Granular cooldown suppression and duplicate voice elimination.
3. Non-blocking worker with high-fidelity Neural voice + local SAPI fallback.
=============================================================================
"""

import os
import sys
import time
import queue
import asyncio
import threading
from pathlib import Path

# Optional libraries
try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    import pygame
except ImportError:
    pygame = None

import pyttsx3

try:
    import pythoncom
except ImportError:
    pythoncom = None

try:
    import win32com.client
except ImportError:
    win32com = None

# Use Windows Selector Event Loop Policy on Windows to avoid Proactor socketpair / _ssock issues
if sys.platform == "win32":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

from modules.config.settings import (
    USE_HUMAN_NEURAL_VOICE,
    HUMAN_VOICE_NAME,
    VOICE_RATE,
    VOICE_VOLUME,
    ENABLE_VOICE,
    PRIORITY_1_CRITICAL_SAFETY,
    PRIORITY_2_BUS_STOP_REACHED,
    PRIORITY_3_DESTINATION_CONFIRMED,
    PRIORITY_4_BUS_ANNOUNCEMENT,
    PRIORITY_5_NAVIGATION_INSTRUCTION,
    PRIORITY_6_NORMAL_OBSTACLE,
    PRIORITY_7_INFORMATIONAL,
    VOICE_PRIORITY_CRITICAL_SAFETY,
    VOICE_PRIORITY_BUS_ARRIVAL,
    VOICE_PRIORITY_STOP_ARRIVAL,
    VOICE_PRIORITY_NAVIGATION,
    VOICE_PRIORITY_DESTINATION_DIALOG,
    VOICE_PRIORITY_NEXT_STOP,
    VOICE_PRIORITY_USER_QUERY,
    VOICE_PRIORITY_NORMAL_OBSTACLE,
    VOICE_PRIORITY_INFORMATIONAL
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "assets" / "tts_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class VoiceAssistant:
    """
    High-fidelity, prioritized, non-disturbing Voice Engine and Central TTS Manager
    for visually impaired navigation.
    """

    def __init__(
        self,
        voice_name: str = HUMAN_VOICE_NAME,
        rate: int = VOICE_RATE,
        volume: float = VOICE_VOLUME,
        enabled: bool = ENABLE_VOICE
    ):
        self.voice_name = voice_name
        self.rate = rate
        self.volume = volume
        self.enabled = enabled
        self.use_neural = USE_HUMAN_NEURAL_VOICE and (edge_tts is not None) and (pygame is not None)
        self.neural_available = self.use_neural

        self._queue = queue.PriorityQueue(maxsize=30)
        self._seq_counter = 0
        self._history = {}
        self._lock = threading.Lock()
        self._running = True
        self._stop_requested = False
        self._sapi_speaker = None
        self.last_spoken_message = ""
        self.last_spoken_time = 0.0
        self.is_speaking_flag = False
        self.current_speaking_priority = 99
        self.object_voice_suppressed = False

        # Initialize pygame audio mixer for human voice playback if neural voice enabled
        self.mixer_initialized = False
        if pygame is not None:
            try:
                pygame.mixer.init(frequency=24000, size=-16, channels=2, buffer=512)
                pygame.mixer.music.set_volume(self.volume)
                self.mixer_initialized = True
            except Exception as e:
                print(f"[VoiceEngine] Pygame mixer init note: {e}")

        self._thread = threading.Thread(target=self._worker, daemon=True, name="VoiceWorker")
        self._thread.start()

    def _play_neural_audio(self, text: str) -> bool:
        """Generates and plays human neural audio using edge-tts and pygame."""
        if not self.use_neural or not self.neural_available or not self.mixer_initialized or not self._running:
            return False

        clean_name = "".join(c for c in text if c.isalnum())[:25]
        mp3_path = CACHE_DIR / f"tts_{clean_name}_{int(time.time() * 1000) % 100000}.mp3"

        try:
            async def _synthesize():
                communicate = edge_tts.Communicate(text, self.voice_name)
                await communicate.save(str(mp3_path))

            # Run synthesis with a managed event loop to prevent Proactor leaks
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                loop.run_until_complete(_synthesize())
            finally:
                try:
                    # Cancel any remaining pending tasks
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:
                    pass
                loop.close()

            if mp3_path.exists() and mp3_path.stat().st_size > 0:
                print(f"\n[HUMAN VOICE OUTPUT] >>> \"{text}\"\n")
                pygame.mixer.music.load(str(mp3_path))
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy() and self._running and not self._stop_requested:
                    time.sleep(0.03)

                if self._stop_requested:
                    pygame.mixer.music.stop()

                try:
                    pygame.mixer.music.unload()
                    if mp3_path.exists():
                        mp3_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return True
        except Exception as e:
            # Circuit breaker: disable neural voice on network or 403 error to avoid repeated 15s delays
            err_str = str(e)
            if "403" in err_str or "Cannot connect" in err_str or "ClientConnectorError" in err_str:
                self.neural_available = False
                print(f"[VoiceEngine] Online neural voice unavailable ({err_str[:60]}...). Using reliable offline Windows SAPI5 voice.")
            else:
                print(f"[VoiceEngine] Neural voice fallback note: {e}")
            if mp3_path.exists():
                try:
                    mp3_path.unlink(missing_ok=True)
                except Exception:
                    pass
            return False

        return False

    def _worker(self):
        """Worker thread that processes queued TTS audio by priority tier."""
        if pythoncom is not None:
            try:
                pythoncom.CoInitialize()
            except Exception:
                pass

        # Primary offline engine: Native Windows SAPI5 SpVoice
        sapi_speaker = None
        if win32com is not None:
            try:
                sapi_speaker = win32com.client.Dispatch("SAPI.SpVoice")
                voices = sapi_speaker.GetVoices()
                for i in range(voices.Count):
                    v = voices.Item(i)
                    desc = v.GetDescription().lower()
                    if "zira" in desc or "david" in desc:
                        sapi_speaker.Voice = v
                        break
                # Map WPM rate (150-180) to SAPI Rate (-10 to 10; 0 is normal ~160 WPM)
                sapi_speaker.Rate = max(-10, min(10, int((self.rate - 150) / 15)))
                sapi_speaker.Volume = max(0, min(100, int(self.volume * 100)))
                self._sapi_speaker = sapi_speaker
            except Exception as e:
                print(f"[VoiceAssistant] SAPI.SpVoice dispatch note: {e}")
                sapi_speaker = None

        # Secondary fallback engine: pyttsx3
        engine = None
        if sapi_speaker is None:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", self.volume)
                voices = engine.getProperty("voices")
                for v in voices:
                    if "zira" in v.name.lower() or "david" in v.name.lower():
                        engine.setProperty("voice", v.id)
                        break
            except Exception as e:
                print(f"[VoiceAssistant] SAPI engine fallback note: {e}")

        while self._running:
            try:
                priority_tier, seq, text, cooldown_key, cooldown_duration = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if text is None:  # Shutdown signal
                break

            if not self.enabled:
                self._queue.task_done()
                continue

            if self.object_voice_suppressed and priority_tier >= PRIORITY_6_NORMAL_OBSTACLE:
                self._queue.task_done()
                continue

            now = time.time()
            with self._lock:
                last_time = self._history.get(cooldown_key, 0)
                if now - last_time < cooldown_duration:
                    self._queue.task_done()
                    continue
                self._history[cooldown_key] = now
                self.last_spoken_message = text
                self.last_spoken_time = now
                self.current_speaking_priority = priority_tier

            self.is_speaking_flag = True
            try:
                # Step 1: Try High-Fidelity Human Neural Voice if available
                success = False
                if self.use_neural and self.neural_available:
                    success = self._play_neural_audio(text)

                # Step 2: Fallback to Local SAPI Engine (Reliable, audible, 100% offline)
                if not success and self._running:
                    print(f"\n[LOCAL VOICE OUTPUT] >>> \"{text}\"\n")
                    if sapi_speaker is not None:
                        try:
                            self._stop_requested = False
                            # SVSFlagsAsync = 1 (non-blocking in COM thread)
                            sapi_speaker.Speak(text, 1)
                            while self._running:
                                if self._stop_requested:
                                    sapi_speaker.Speak("", 2)  # SVSFPurgeBeforeSpeak = 2 (immediately purges speech)
                                    self._stop_requested = False
                                    break
                                if sapi_speaker.WaitUntilDone(50):
                                    break
                        except Exception as e:
                            print(f"[VoiceAssistant] SAPI speak error: {e}")
                    elif engine is not None:
                        try:
                            engine.say(text)
                            engine.runAndWait()
                        except Exception as e:
                            print(f"[VoiceAssistant] Local speech error: {e}")
                            try:
                                engine = pyttsx3.init()
                                engine.setProperty("rate", self.rate)
                                engine.setProperty("volume", self.volume)
                            except Exception:
                                pass
            finally:
                with self._lock:
                    self.current_speaking_priority = 99
                self.is_speaking_flag = False

            self._queue.task_done()

        if sapi_speaker is not None:
            try:
                sapi_speaker.Speak("", 2)
            except Exception:
                pass

        if engine:
            try:
                engine.stop()
            except Exception:
                pass

        if pythoncom is not None:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def is_speaking(self) -> bool:
        """Returns True if the engine is currently synthesizing or playing audio."""
        return self.is_speaking_flag or (not self._queue.empty())

    def wait_until_done(self, timeout: float = 12.0) -> bool:
        """
        Blocks until all queued voice audio finishes playing, plus a 0.25s silence buffer.
        Essential for preventing microphone echo/feedback loop during voice destination input.
        """
        start = time.time()
        while self.is_speaking():
            if time.time() - start > timeout:
                return False
            time.sleep(0.05)
        # Small silence buffer to prevent microphone picking up acoustic room decay
        time.sleep(0.25)
        return True

    def stop_speaking(self):
        """Immediately stops audio playback and purges pending queue."""
        self._stop_requested = True
        if pygame is not None and pygame.mixer.get_init():
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except (queue.Empty, ValueError):
                break
        self.is_speaking_flag = False
        with self._lock:
            self.current_speaking_priority = 99

    def set_suppress_object_voice(self, suppress: bool):
        """
        Dynamically enables/suppresses normal object detection voice alerts (Priority 6).
        Used during Bus Stop Arrival, Destination Input, Bus Searching, OCR, and Navigation events.
        """
        with self._lock:
            self.object_voice_suppressed = suppress
            if suppress:
                # Purge any queued normal obstacle or informational messages
                temp_items = []
                while not self._queue.empty():
                    try:
                        item = self._queue.get_nowait()
                        if item[0] < PRIORITY_6_NORMAL_OBSTACLE:
                            temp_items.append(item)
                        self._queue.task_done()
                    except (queue.Empty, ValueError):
                        break
                for item in temp_items:
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        break

                # If current playing audio is a low-priority obstacle or info message, stop it immediately
                if self.is_speaking_flag and self.current_speaking_priority >= PRIORITY_6_NORMAL_OBSTACLE:
                    if pygame is not None and pygame.mixer.get_init():
                        try:
                            pygame.mixer.music.stop()
                        except Exception:
                            pass

    def is_object_voice_suppressed(self) -> bool:
        """Returns True if object detection voice alerts are currently suppressed."""
        with self._lock:
            return self.object_voice_suppressed

    def clear_destination_prompts(self):
        """
        Clears all destination interaction prompt messages from the queue.
        Also halts audio if a destination prompt is currently playing.
        """
        dest_phrases = [
            "where would you like to go",
            "destination",
            "repeat",
            "say your destination again",
            "tell me your destination again",
            "didn't hear",
            "did not hear",
            "didn't understand",
            "did not understand",
            "you said",
            "is that correct",
            "please say yes or no"
        ]
        with self._lock:
            # If current playing message is a destination prompt, stop it immediately
            if self.is_speaking_flag and any(p in (self.last_spoken_message or "").lower() for p in dest_phrases):
                if pygame is not None and pygame.mixer.get_init():
                    try:
                        pygame.mixer.music.stop()
                    except Exception:
                        pass

            # Prune matching items from queue
            temp_items = []
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                    text = str(item[2]).lower() if len(item) > 2 and item[2] else ""
                    cd_key = str(item[3]) if len(item) > 3 and item[3] else ""
                    is_dest = (cd_key == "destination_question") or any(p in text for p in dest_phrases)
                    if not is_dest:
                        temp_items.append(item)
                    self._queue.task_done()
                except (queue.Empty, ValueError):
                    break
            for item in temp_items:
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    break

    def clear_stale_lower_priority(self, max_priority: int = PRIORITY_6_NORMAL_OBSTACLE):
        """Purges pending messages from queue with priority tier >= max_priority."""
        with self._lock:
            temp_items = []
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                    if item[0] < max_priority:
                        temp_items.append(item)
                    self._queue.task_done()
                except (queue.Empty, ValueError):
                    break
            for item in temp_items:
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    break

    def speak(
        self,
        text: str,
        cooldown_key: str | None = None,
        cooldown_duration: float = 4.0,
        priority: bool = False,
        priority_tier: int | None = None
    ):
        """
        Main entrypoint to queue a speech message with non-disturbing priority & cooldown checks.
        Priority Order:
          1: CRITICAL safety/emergency obstacle
          2: BUS STOP REACHED
          3: DESTINATION CONFIRMED
          4: CORRECT/Wrong BUS announcement
          5: Important navigation instruction
          6: Normal object-detection warning
          7: Informational/background messages
        """
        if not self.enabled or not text:
            return

        if cooldown_key is None:
            cooldown_key = text

        # Map boolean priority to numerical tiers if not explicitly provided
        if priority_tier is None:
            if priority:
                priority_tier = PRIORITY_4_BUS_ANNOUNCEMENT
            else:
                priority_tier = PRIORITY_6_NORMAL_OBSTACLE

        # Suppress normal obstacle voice if suppression mode is active
        if self.object_voice_suppressed and priority_tier >= PRIORITY_6_NORMAL_OBSTACLE:
            return

        now = time.time()
        with self._lock:
            last_time = self._history.get(cooldown_key, 0)
            if now - last_time < cooldown_duration:
                return

            # Priority 1 (Critical Safety): Stop playing audio immediately and purge all lower priority items
            if priority_tier == PRIORITY_1_CRITICAL_SAFETY:
                if pygame is not None and pygame.mixer.get_init():
                    try:
                        pygame.mixer.music.stop()
                    except Exception:
                        pass
                while not self._queue.empty():
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except (queue.Empty, ValueError):
                        break

            # Priority 2 (Bus Stop Reached): Preempt lower priority speech immediately and purge obstacle/info items
            elif priority_tier == PRIORITY_2_BUS_STOP_REACHED:
                if self.is_speaking_flag and self.current_speaking_priority >= PRIORITY_5_NAVIGATION_INSTRUCTION:
                    if pygame is not None and pygame.mixer.get_init():
                        try:
                            pygame.mixer.music.stop()
                        except Exception:
                            pass
                temp_items = []
                while not self._queue.empty():
                    try:
                        item = self._queue.get_nowait()
                        if item[0] < PRIORITY_6_NORMAL_OBSTACLE:
                            temp_items.append(item)
                        self._queue.task_done()
                    except (queue.Empty, ValueError):
                        break
                for item in temp_items:
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        break

            # Priority 3 & 4 (Destination Confirmed, Bus Announcement): Purge obstacle & info queue items
            elif priority_tier in [PRIORITY_3_DESTINATION_CONFIRMED, PRIORITY_4_BUS_ANNOUNCEMENT]:
                if self.is_speaking_flag and self.current_speaking_priority >= PRIORITY_6_NORMAL_OBSTACLE:
                    if pygame is not None and pygame.mixer.get_init():
                        try:
                            pygame.mixer.music.stop()
                        except Exception:
                            pass
                temp_items = []
                while not self._queue.empty():
                    try:
                        item = self._queue.get_nowait()
                        if item[0] < PRIORITY_6_NORMAL_OBSTACLE:
                            temp_items.append(item)
                        self._queue.task_done()
                    except (queue.Empty, ValueError):
                        break
                for item in temp_items:
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        break

            self._seq_counter += 1
            seq = self._seq_counter

        try:
            self._queue.put_nowait((priority_tier, seq, text, cooldown_key, cooldown_duration))
        except queue.Full:
            pass

    def speak_critical_safety(self, text: str, cooldown_key: str = "safety_alert"):
        """Priority 1: CRITICAL safety/emergency obstacle (Preempts everything)."""
        self.speak(
            text,
            cooldown_key=cooldown_key,
            cooldown_duration=2.0,
            priority_tier=PRIORITY_1_CRITICAL_SAFETY
        )

    def speak_bus_stop_reached(self, text: str, stop_name: str):
        """Priority 2: BUS STOP REACHED announcement."""
        self.speak(
            text,
            cooldown_key=f"stop_{stop_name}",
            cooldown_duration=15.0,
            priority_tier=PRIORITY_2_BUS_STOP_REACHED
        )

    def speak_destination_question(self, text: str):
        """Priority 3: Destination interaction question (Where would you like to go?)."""
        self.speak(
            text,
            cooldown_key="destination_question",
            cooldown_duration=3.0,
            priority_tier=PRIORITY_3_DESTINATION_CONFIRMED
        )

    def speak_destination_confirmed(self, text: str, dest_name: str):
        """Priority 3: DESTINATION CONFIRMED."""
        self.speak(
            text,
            cooldown_key=f"dest_{dest_name}",
            cooldown_duration=5.0,
            priority_tier=PRIORITY_3_DESTINATION_CONFIRMED
        )

    def speak_gps_status(self, text: str, cooldown_key: str = "gps_status", cooldown_duration: float = 18.0):
        """Priority 5: GPS & System Status."""
        self.speak(
            text,
            cooldown_key=cooldown_key,
            cooldown_duration=cooldown_duration,
            priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION
        )

    def speak_bus_announcement(self, text: str, route_id: str, is_match: bool = True):
        """Priority 4: CORRECT / Wrong BUS announcement."""
        cd_key = f"arrival_{route_id}" if is_match else f"mismatch_{route_id}"
        cd_dur = 10.0
        self.speak(
            text,
            cooldown_key=cd_key,
            cooldown_duration=cd_dur,
            priority_tier=PRIORITY_4_BUS_ANNOUNCEMENT
        )

    def speak_bus_arrival(self, text: str, route_id: str):
        """Priority 4: Bus arrival confirmation."""
        self.speak_bus_announcement(text, route_id, is_match=True)

    def speak_stop_arrival(self, text: str, stop_name: str):
        """Priority 2: Bus stop arrival notification."""
        self.speak_bus_stop_reached(text, stop_name)

    def speak_navigation_instruction(self, text: str, cooldown_key: str = "nav_guidance", cooldown_duration: float = 6.0):
        """Priority 5: Important navigation instruction."""
        self.speak(
            text,
            cooldown_key=cooldown_key,
            cooldown_duration=cooldown_duration,
            priority_tier=PRIORITY_5_NAVIGATION_INSTRUCTION
        )

    def speak_navigation(self, text: str, cooldown_key: str = "nav_guidance", cooldown_duration: float = 6.0):
        """Priority 5: Turn-by-turn navigation guidance."""
        self.speak_navigation_instruction(text, cooldown_key=cooldown_key, cooldown_duration=cooldown_duration)

    def speak_normal_obstacle(self, text: str, cooldown_key: str | None = None, cooldown_duration: float = 4.0):
        """Priority 6: Normal object-detection warning."""
        self.speak(
            text,
            cooldown_key=cooldown_key,
            cooldown_duration=cooldown_duration,
            priority_tier=PRIORITY_6_NORMAL_OBSTACLE
        )

    def speak_user_query(self, text: str):
        """Priority 6: Response to a user-initiated voice query."""
        self.speak_normal_obstacle(
            text,
            cooldown_key=f"query_{int(time.time())}",
            cooldown_duration=1.0
        )

    def speak_informational(self, text: str, cooldown_key: str | None = None, cooldown_duration: float = 3.0):
        """Priority 7: Informational/background messages."""
        self.speak(
            text,
            cooldown_key=cooldown_key,
            cooldown_duration=cooldown_duration,
            priority_tier=PRIORITY_7_INFORMATIONAL
        )

    def speak_route(self, num_type: str, number_str: str, destination: str | None = None, priority: bool = True):
        """Speaks exact formatted bus route announcement."""
        from modules.destination import get_exact_voice_announcement
        announcement = get_exact_voice_announcement(num_type, number_str, destination)
        if announcement:
            tier = PRIORITY_4_BUS_ANNOUNCEMENT if priority else PRIORITY_6_NORMAL_OBSTACLE
            self.speak(
                announcement,
                cooldown_key=number_str,
                cooldown_duration=4.0,
                priority_tier=tier
            )
        return announcement

    def toggle(self):
        """Toggle voice enabled/disabled."""
        self.enabled = not self.enabled
        state = "ENABLED" if self.enabled else "MUTED"
        print(f"[VoiceAssistant] Voice is now {state}")
        return self.enabled

    def stop(self):
        """Stop background worker cleanly."""
        self._running = False
        try:
            self.stop_speaking()
            self._seq_counter += 1
            self._queue.put_nowait((0, self._seq_counter, None, "stop", 0.0))
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


# Global singleton instance
_voice_instance = None


def get_voice_engine(rate=VOICE_RATE, volume=VOICE_VOLUME, enabled=ENABLE_VOICE):
    global _voice_instance
    if _voice_instance is None or not _voice_instance._running:
        _voice_instance = VoiceAssistant(rate=rate, volume=volume, enabled=enabled)
    return _voice_instance
