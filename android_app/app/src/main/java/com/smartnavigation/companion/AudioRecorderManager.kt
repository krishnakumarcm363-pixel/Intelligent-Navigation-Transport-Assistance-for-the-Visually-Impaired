package com.smartnavigation.companion

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Base64
import android.util.Log
import kotlinx.coroutines.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.util.*

class AudioRecorderManager(
    private val context: Context,
    private val onTranscript: (text: String, isFinal: Boolean) -> Unit,
    private val onResult: (destination: String?, message: String) -> Unit
) {
    private val tag = "AudioRecorderManager"
    private var speechRecognizer: SpeechRecognizer? = null
    private var isListening = false
    private var activeBaseUrl: String = ""
    private val coroutineScope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    // Low-level AudioRecord for raw PCM capture
    private var audioRecord: AudioRecord? = null
    private var isRecordingRaw = false
    private val sampleRate = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT

    init {
        initSpeechRecognizer()
    }

    private fun initSpeechRecognizer() {
        if (SpeechRecognizer.isRecognitionAvailable(context)) {
            CoroutineScope(Dispatchers.Main).launch {
                speechRecognizer = SpeechRecognizer.createSpeechRecognizer(context).apply {
                    setRecognitionListener(object : RecognitionListener {
                        override fun onReadyForSpeech(params: Bundle?) {
                            vibrate(50)
                            onTranscript("Listening...", false)
                        }

                        override fun onBeginningOfSpeech() {
                            Log.d(tag, "Speech started.")
                        }

                        override fun onRmsChanged(rmsdB: Float) {}

                        override fun onBufferReceived(buffer: ByteArray?) {}

                        override fun onEndOfSpeech() {
                            Log.d(tag, "Speech ended.")
                            vibrate(50)
                        }

                        override fun onError(error: Int) {
                            Log.w(tag, "Speech recognition error code: $error")
                            isListening = false
                            onTranscript("Speech recognition ended (code $error). Try again.", true)
                        }

                        override fun onResults(results: Bundle?) {
                            isListening = false
                            val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                            val recognized = matches?.firstOrNull() ?: ""
                            Log.i(tag, "Recognized text: '$recognized'")
                            onTranscript("Heard: \"$recognized\"", true)
                            if (recognized.isNotBlank()) {
                                sendDestinationText(recognized)
                            }
                        }

                        override fun onPartialResults(partialResults: Bundle?) {
                            val matches = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                            val partial = matches?.firstOrNull() ?: ""
                            if (partial.isNotBlank()) {
                                onTranscript(partial, false)
                            }
                        }

                        override fun onEvent(eventType: Int, params: Bundle?) {}
                    })
                }
            }
        }
    }

    fun startListening(baseUrl: String) {
        if (isListening) return
        isListening = true
        if (baseUrl.isNotBlank()) {
            activeBaseUrl = baseUrl
        }

        CoroutineScope(Dispatchers.Main).launch {
            if (speechRecognizer != null) {
                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-IN")
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "en-IN")
                    putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
                    putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                }
                try {
                    speechRecognizer?.startListening(intent)
                    Log.i(tag, "SpeechRecognizer listening started.")
                } catch (e: Exception) {
                    Log.w(tag, "SpeechRecognizer start failed: ${e.message}, falling back to raw PCM")
                    startRawPcmRecording(baseUrl)
                }
            } else {
                startRawPcmRecording(baseUrl)
            }
        }
    }

    fun stopListening() {
        if (!isListening) return
        isListening = false

        CoroutineScope(Dispatchers.Main).launch {
            try {
                speechRecognizer?.stopListening()
            } catch (e: Exception) {
                Log.d(tag, "SpeechRecognizer stop note: ${e.message}")
            }
        }
        stopRawPcmRecording()
    }

    @SuppressLint("MissingPermission")
    private fun startRawPcmRecording(baseUrl: String) {
        val minBufferSize = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)
        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            channelConfig,
            audioFormat,
            minBufferSize * 2
        )

        audioRecord?.startRecording()
        isRecordingRaw = true
        vibrate(80)
        onTranscript("Recording audio for server Whisper transcription...", false)

        coroutineScope.launch {
            val outputStream = ByteArrayOutputStream()
            val buffer = ByteArray(minBufferSize)

            val startTime = System.currentTimeMillis()
            // Record up to 4 seconds or until cancelled
            while (isRecordingRaw && (System.currentTimeMillis() - startTime < 4000)) {
                val read = audioRecord?.read(buffer, 0, buffer.size) ?: 0
                if (read > 0) {
                    outputStream.write(buffer, 0, read)
                }
            }

            stopRawPcmRecording()
            val pcmData = outputStream.toByteArray()
            if (pcmData.isNotEmpty()) {
                val wavData = addWavHeader(pcmData, sampleRate, 1, 16)
                val base64 = Base64.encodeToString(wavData, Base64.NO_WRAP)
                sendAudioToServer(base64, baseUrl)
            }
        }
    }

    private fun stopRawPcmRecording() {
        isRecordingRaw = false
        try {
            audioRecord?.stop()
            audioRecord?.release()
        } catch (e: Exception) {
            Log.d(tag, "AudioRecord release note: ${e.message}")
        }
        audioRecord = null
    }

    fun sendDestinationText(text: String, baseUrl: String = activeBaseUrl) {
        val targetUrl = if (baseUrl.isNotBlank()) baseUrl else activeBaseUrl
        if (targetUrl.isBlank()) {
            onResult(null, "Server not connected. Discovering Smart Navigation on LAN...")
            return
        }
        coroutineScope.launch {
            try {
                val json = JSONObject().apply {
                    put("text", text)
                }
                val requestBody = json.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
                val url = "$targetUrl/api/voice"

                val request = Request.Builder()
                    .url(url)
                    .post(requestBody)
                    .build()

                NetworkClient.instance.newCall(request).execute().use { response ->
                    val respBody = response.body?.string() ?: ""
                    val respJson = JSONObject(respBody)
                    val status = respJson.optString("status", "")
                    val dest = respJson.optString("destination", null)
                    val msg = respJson.optString("message", "Destination processed")

                    if (status == "ok" && dest != null) {
                        vibrate(120)
                        CoroutineScope(Dispatchers.Main).launch {
                            onResult(dest, "Destination set to $dest")
                        }
                    } else {
                        CoroutineScope(Dispatchers.Main).launch {
                            onResult(null, "Could not match destination: $msg")
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e(tag, "Error sending destination text: ${e.message}")
                CoroutineScope(Dispatchers.Main).launch {
                    onResult(null, "Network error: ${e.message}")
                }
            }
        }
    }

    private fun sendAudioToServer(base64Audio: String, baseUrl: String) {
        if (baseUrl.isBlank()) return
        coroutineScope.launch {
            try {
                val json = JSONObject().apply {
                    put("audio", base64Audio)
                }
                val requestBody = json.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
                val request = Request.Builder()
                    .url("$baseUrl/api/voice")
                    .post(requestBody)
                    .build()

                NetworkClient.instance.newCall(request).execute().use { response ->
                    val respBody = response.body?.string() ?: ""
                    val respJson = JSONObject(respBody)
                    val status = respJson.optString("status", "")
                    val dest = respJson.optString("destination", null)
                    val recognized = respJson.optString("recognized_text", "")

                    if (status == "ok" && dest != null) {
                        vibrate(150)
                        CoroutineScope(Dispatchers.Main).launch {
                            onResult(dest, "Heard '$recognized' -> Set to $dest")
                        }
                    } else {
                        CoroutineScope(Dispatchers.Main).launch {
                            onResult(null, "Server could not identify transit destination.")
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e(tag, "Error uploading audio: ${e.message}")
            }
        }
    }

    private fun vibrate(durationMs: Long) {
        try {
            val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            vibrator?.let {
                if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O) {
                    it.vibrate(VibrationEffect.createOneShot(durationMs, VibrationEffect.DEFAULT_AMPLITUDE))
                } else {
                    it.vibrate(durationMs)
                }
            }
        } catch (e: Exception) {
            Log.d(tag, "Vibration note: ${e.message}")
        }
    }

    private fun addWavHeader(pcmData: ByteArray, sampleRate: Int, channels: Int, bitsPerSample: Int): ByteArray {
        val totalAudioLen = pcmData.size.toLong()
        val totalDataLen = totalAudioLen + 36
        val byteRate = (sampleRate * channels * bitsPerSample / 8).toLong()

        val header = ByteArray(44)
        header[0] = 'R'.code.toByte(); header[1] = 'I'.code.toByte(); header[2] = 'F'.code.toByte(); header[3] = 'F'.code.toByte()
        header[4] = (totalDataLen and 0xff).toByte()
        header[5] = (totalDataLen shr 8 and 0xff).toByte()
        header[6] = (totalDataLen shr 16 and 0xff).toByte()
        header[7] = (totalDataLen shr 24 and 0xff).toByte()
        header[8] = 'W'.code.toByte(); header[9] = 'A'.code.toByte(); header[10] = 'V'.code.toByte(); header[11] = 'E'.code.toByte()
        header[12] = 'f'.code.toByte(); header[13] = 'm'.code.toByte(); header[14] = 't'.code.toByte(); header[15] = ' '.code.toByte()
        header[16] = 16; header[17] = 0; header[18] = 0; header[19] = 0
        header[20] = 1; header[21] = 0 // PCM
        header[22] = channels.toByte(); header[23] = 0
        header[24] = (sampleRate and 0xff).toByte()
        header[25] = (sampleRate shr 8 and 0xff).toByte()
        header[26] = (sampleRate shr 16 and 0xff).toByte()
        header[27] = (sampleRate shr 24 and 0xff).toByte()
        header[28] = (byteRate and 0xff).toByte()
        header[29] = (byteRate shr 8 and 0xff).toByte()
        header[30] = (byteRate shr 16 and 0xff).toByte()
        header[31] = (byteRate shr 24 and 0xff).toByte()
        header[32] = (channels * bitsPerSample / 8).toByte(); header[33] = 0
        header[34] = bitsPerSample.toByte(); header[35] = 0
        header[36] = 'd'.code.toByte(); header[37] = 'a'.code.toByte(); header[38] = 't'.code.toByte(); header[39] = 'a'.code.toByte()
        header[40] = (totalAudioLen and 0xff).toByte()
        header[41] = (totalAudioLen shr 8 and 0xff).toByte()
        header[42] = (totalAudioLen shr 16 and 0xff).toByte()
        header[43] = (totalAudioLen shr 24 and 0xff).toByte()

        val wavStream = ByteArrayOutputStream()
        wavStream.write(header)
        wavStream.write(pcmData)
        return wavStream.toByteArray()
    }

    fun destroy() {
        stopListening()
        speechRecognizer?.destroy()
        speechRecognizer = null
        coroutineScope.cancel()
    }
}
