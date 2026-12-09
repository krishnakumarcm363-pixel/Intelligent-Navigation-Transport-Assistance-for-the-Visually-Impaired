package com.smartnavigation.companion

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityManager
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView

class MainActivity : AppCompatActivity() {

    private val tag = "MainActivity"

    // UI Elements
    private lateinit var tvTitle: TextView
    private lateinit var cardConnection: MaterialCardView
    private lateinit var tvConnectionStatus: TextView
    private lateinit var tvServerEndpoint: TextView
    private lateinit var cardGps: MaterialCardView
    private lateinit var tvGpsStatus: TextView
    private lateinit var tvGpsDetails: TextView
    private lateinit var btnVoiceDestination: MaterialButton
    private lateinit var tvVoiceFeedback: TextView
    private lateinit var etManualIp: EditText
    private lateinit var btnConnectManual: Button

    // Services & Clients
    private lateinit var discoveryClient: DiscoveryClient
    private lateinit var audioRecorderManager: AudioRecorderManager

    private var discoveredServerUrl: String? = null
    private var isRecordingAudio = false

    // GPS Broadcast Receiver for UI updates
    private val gpsReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val lat = intent?.getDoubleExtra(GpsForegroundService.EXTRA_LAT, 0.0) ?: 0.0
            val lon = intent?.getDoubleExtra(GpsForegroundService.EXTRA_LON, 0.0) ?: 0.0
            val acc = intent?.getFloatExtra(GpsForegroundService.EXTRA_ACC, 0f) ?: 0f

            tvGpsStatus.text = getString(R.string.status_gps_active, lat, lon, acc)
            tvGpsStatus.setTextColor(ContextCompat.getColor(this@MainActivity, R.color.status_green))
            tvGpsDetails.text = "GPS Synchronized with Laptop Server (High Accuracy)"
        }
    }

    // Permission launcher
    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        val fineLocationGranted = permissions[Manifest.permission.ACCESS_FINE_LOCATION] ?: false
        val audioGranted = permissions[Manifest.permission.RECORD_AUDIO] ?: false

        if (fineLocationGranted && audioGranted) {
            startSystemOperation()
        } else {
            announce("Location and microphone permissions are required for smart navigation.")
            Toast.makeText(this, "Permissions required for navigation.", Toast.LENGTH_LONG).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        initViews()
        setupAudioRecorder()
        setupDiscovery()

        checkAndRequestPermissions()
        handleVoiceLaunchIntent(intent)
    }

    override fun onNewIntent(intent: Intent?) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleVoiceLaunchIntent(intent)
    }

    private fun initViews() {
        tvTitle = findViewById(R.id.tvAppTitle)
        cardConnection = findViewById(R.id.cardConnection)
        tvConnectionStatus = findViewById(R.id.tvConnectionStatus)
        tvServerEndpoint = findViewById(R.id.tvServerEndpoint)
        cardGps = findViewById(R.id.cardGps)
        tvGpsStatus = findViewById(R.id.tvGpsStatus)
        tvGpsDetails = findViewById(R.id.tvGpsDetails)
        btnVoiceDestination = findViewById(R.id.btnVoiceDestination)
        tvVoiceFeedback = findViewById(R.id.tvVoiceFeedback)
        etManualIp = findViewById(R.id.etManualIp)
        btnConnectManual = findViewById(R.id.btnConnectManual)

        btnVoiceDestination.setOnClickListener {
            toggleDestinationRecording()
        }

        btnConnectManual.setOnClickListener {
            val ip = etManualIp.text.toString().trim()
            if (ip.isNotEmpty()) {
                val url = if (ip.startsWith("http")) ip else "https://$ip:5000"
                connectToServer(url)
            }
        }
    }

    private fun setupDiscovery() {
        discoveryClient = DiscoveryClient(this) { ip, port, isSsl ->
            val protocol = if (isSsl) "https" else "http"
            val serverUrl = "$protocol://$ip:$port"
            Log.i(tag, "Auto-discovered Smart Navigation Server: $serverUrl")
            connectToServer(serverUrl)
        }
    }

    private fun setupAudioRecorder() {
        audioRecorderManager = AudioRecorderManager(
            this,
            onTranscript = { text, isFinal ->
                tvVoiceFeedback.text = text
                if (isFinal) {
                    announce(text)
                }
            },
            onResult = { destination, message ->
                isRecordingAudio = false
                btnVoiceDestination.text = getString(R.string.btn_speak_destination)
                btnVoiceDestination.setBackgroundColor(ContextCompat.getColor(this, R.color.primary))
                tvVoiceFeedback.text = message
                announce(message)
            }
        )
    }

    private fun checkAndRequestPermissions() {
        val permissions = mutableListOf(
            Manifest.permission.ACCESS_FINE_LOCATION,
            Manifest.permission.ACCESS_COARSE_LOCATION,
            Manifest.permission.RECORD_AUDIO
        )
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            permissions.add(Manifest.permission.POST_NOTIFICATIONS)
        }

        val missing = permissions.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }

        if (missing.isEmpty()) {
            startSystemOperation()
        } else {
            permissionLauncher.launch(missing.toTypedArray())
        }
    }

    private fun startSystemOperation() {
        announce("Smart Navigation companion active. Discovering server...")
        discoveryClient.startDiscovery()
    }

    private fun connectToServer(serverUrl: String) {
        discoveredServerUrl = serverUrl

        tvConnectionStatus.text = "Connected: $serverUrl"
        tvConnectionStatus.setTextColor(ContextCompat.getColor(this, R.color.status_green))
        cardConnection.strokeColor = ContextCompat.getColor(this, R.color.status_green)
        tvServerEndpoint.text = "Zero-Config Connection Established"

        announce("Connected to Smart Navigation server.")

        // Start GPS background streamer
        val serviceIntent = Intent(this, GpsForegroundService::class.java).apply {
            action = GpsForegroundService.ACTION_START
            putExtra(GpsForegroundService.EXTRA_BASE_URL, serverUrl)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(serviceIntent)
        } else {
            startService(serviceIntent)
        }
    }

    private fun toggleDestinationRecording() {
        val targetUrl = discoveredServerUrl
        if (targetUrl.isNullOrBlank()) {
            announce("Searching for Smart Navigation on local network. Please wait a moment.")
            Toast.makeText(this, "Discovering laptop server on LAN...", Toast.LENGTH_SHORT).show()
            discoveryClient.startDiscovery()
            return
        }

        if (!isRecordingAudio) {
            isRecordingAudio = true
            btnVoiceDestination.text = getString(R.string.btn_recording)
            btnVoiceDestination.setBackgroundColor(ContextCompat.getColor(this, R.color.record_active))
            announce("Listening for destination name. Speak clearly.")
            audioRecorderManager.startListening(targetUrl)
        } else {
            isRecordingAudio = false
            btnVoiceDestination.text = getString(R.string.btn_speak_destination)
            btnVoiceDestination.setBackgroundColor(ContextCompat.getColor(this, R.color.primary))
            audioRecorderManager.stopListening()
        }
    }

    private fun handleVoiceLaunchIntent(intent: Intent?) {
        if (intent == null) return
        val action = intent.action
        Log.i(tag, "Launched with action: $action")

        if (action == Intent.ACTION_VOICE_COMMAND ||
            action == "android.intent.action.VOICE_COMMAND" ||
            action == "com.google.android.gms.actions.SEARCH_ACTION"
        ) {
            announce("Smart Navigation launched by voice.")
        }
    }

    private fun announce(announcementText: String) {
        val accessibilityManager = getSystemService(Context.ACCESSIBILITY_SERVICE) as? AccessibilityManager
        if (accessibilityManager?.isEnabled == true) {
            val event = AccessibilityEvent.obtain(AccessibilityEvent.TYPE_ANNOUNCEMENT).apply {
                className = javaClass.name
                packageName = packageName
                text.add(announcementText)
            }
            accessibilityManager.sendAccessibilityEvent(event)
        }
    }

    override fun onResume() {
        super.onResume()
        val filter = IntentFilter(GpsForegroundService.BROADCAST_GPS_UPDATE)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(gpsReceiver, filter, RECEIVER_NOT_EXPORTED)
        } else {
            registerReceiver(gpsReceiver, filter)
        }
    }

    override fun onPause() {
        super.onPause()
        try {
            unregisterReceiver(gpsReceiver)
        } catch (e: Exception) {
            Log.d(tag, "Receiver unregister note: ${e.message}")
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        discoveryClient.stopDiscovery()
        audioRecorderManager.destroy()
    }
}
