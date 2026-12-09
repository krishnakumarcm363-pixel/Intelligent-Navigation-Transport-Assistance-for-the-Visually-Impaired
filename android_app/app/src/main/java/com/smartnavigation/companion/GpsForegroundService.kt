package com.smartnavigation.companion

import android.annotation.SuppressLint
import android.app.*
import android.content.Context
import android.content.Intent
import android.location.Location
import android.os.Build
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import com.google.android.gms.location.*
import kotlinx.coroutines.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject

class GpsForegroundService : Service() {

    private val tag = "GpsForegroundService"
    private val channelId = "smart_nav_gps_channel"
    private val notificationId = 1001

    private lateinit var fusedLocationClient: FusedLocationProviderClient
    private lateinit var locationCallback: LocationCallback
    private var wakeLock: PowerManager.WakeLock? = null
    private val serviceScope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    companion object {
        const val ACTION_START = "ACTION_START"
        const val ACTION_STOP = "ACTION_STOP"
        const val EXTRA_BASE_URL = "EXTRA_BASE_URL"
        const val BROADCAST_GPS_UPDATE = "com.smartnavigation.GPS_UPDATE"
        const val EXTRA_LAT = "lat"
        const val EXTRA_LON = "lon"
        const val EXTRA_ACC = "acc"

        var isRunning = false
            private set
    }

    private var baseUrl: String = ""

    override fun onCreate() {
        super.onCreate()
        fusedLocationClient = LocationServices.getFusedLocationProviderClient(this)
        createNotificationChannel()

        val powerManager = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = powerManager.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SmartNav:GpsWakeLock")
        wakeLock?.acquire(12 * 60 * 60 * 1000L) // 12 hours max

        setupLocationCallback()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val action = intent?.action
        if (action == ACTION_STOP) {
            stopGpsTracking()
            stopSelf()
            return START_NOT_STICKY
        }

        val url = intent?.getStringExtra(EXTRA_BASE_URL)
        if (!url.isNullOrEmpty()) {
            baseUrl = url
        }

        startForeground(notificationId, buildNotification("Streaming GPS to $baseUrl..."))
        startGpsTracking()
        isRunning = true

        return START_STICKY
    }

    private fun setupLocationCallback() {
        locationCallback = object : LocationCallback() {
            override fun onLocationResult(locationResult: LocationResult) {
                for (location in locationResult.locations) {
                    processLocationUpdate(location)
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startGpsTracking() {
        val locationRequest = LocationRequest.Builder(Priority.PRIORITY_HIGH_ACCURACY, 1000L)
            .setMinUpdateIntervalMillis(800L)
            .setMinUpdateDistanceMeters(0.5f)
            .setWaitForAccurateLocation(false)
            .build()

        try {
            fusedLocationClient.requestLocationUpdates(
                locationRequest,
                locationCallback,
                Looper.getMainLooper()
            )
            Log.i(tag, "Fused Location request started at 1Hz high accuracy.")
        } catch (e: Exception) {
            Log.e(tag, "Failed to request location updates: ${e.message}")
        }
    }

    private fun stopGpsTracking() {
        try {
            fusedLocationClient.removeLocationUpdates(locationCallback)
        } catch (e: Exception) {
            Log.e(tag, "Error removing location updates: ${e.message}")
        }
        isRunning = false
    }

    private fun processLocationUpdate(location: Location) {
        val lat = location.latitude
        val lon = location.longitude
        val acc = location.accuracy
        val speed = if (location.hasSpeed()) location.speed.toDouble() else 0.0
        val heading = if (location.hasBearing()) location.bearing.toDouble() else 0.0
        val alt = if (location.hasAltitude()) location.altitude else 0.0

        // Send local broadcast to update UI
        val broadcastIntent = Intent(BROADCAST_GPS_UPDATE).apply {
            putExtra(EXTRA_LAT, lat)
            putExtra(EXTRA_LON, lon)
            putExtra(EXTRA_ACC, acc)
        }
        sendBroadcast(broadcastIntent)

        // Post to Smart Navigation server
        serviceScope.launch {
            sendGpsToServer(lat, lon, acc, speed, heading, alt)
        }
    }

    private fun sendGpsToServer(
        lat: Double,
        lon: Double,
        acc: Float,
        speed: Double,
        heading: Double,
        alt: Double
    ) {
        if (baseUrl.isBlank()) return
        try {
            val json = JSONObject().apply {
                put("latitude", lat)
                put("longitude", lon)
                put("accuracy", acc.toDouble())
                put("speed", speed)
                put("heading", heading)
                put("altitude", alt)
                put("timestamp", System.currentTimeMillis() / 1000.0)
            }

            val requestBody = json.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
            val request = Request.Builder()
                .url("$baseUrl/api/gps")
                .post(requestBody)
                .build()

            NetworkClient.instance.newCall(request).execute().use { response ->
                if (!response.isSuccessful) {
                    Log.w(tag, "GPS server POST returned HTTP ${response.code}")
                } else {
                    Log.d(tag, "GPS update posted: Lat $lat, Lon $lon (acc=${acc}m)")
                }
            }
        } catch (e: Exception) {
            Log.w(tag, "Error posting GPS to $baseUrl: ${e.message}")
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                channelId,
                "Smart Navigation Location Service",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Streams high-accuracy GPS coordinates for bus navigation."
            }
            val manager = getSystemService(NotificationManager::class.java)
            manager?.createNotificationChannel(channel)
        }
    }

    private fun buildNotification(text: String): Notification {
        val pendingIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        return NotificationCompat.Builder(this, channelId)
            .setContentTitle("Smart Navigation Active")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_mylocation)
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        super.onDestroy()
        stopGpsTracking()
        serviceScope.cancel()
        if (wakeLock?.isHeld == true) {
            wakeLock?.release()
        }
        Log.i(tag, "GpsForegroundService destroyed.")
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
