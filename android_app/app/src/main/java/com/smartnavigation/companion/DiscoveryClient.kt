package com.smartnavigation.companion

import android.content.Context
import android.net.wifi.WifiManager
import android.util.Log
import kotlinx.coroutines.*
import org.json.JSONObject
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.SocketTimeoutException

class DiscoveryClient(
    private val context: Context,
    private val onDiscovered: (serverIp: String, port: Int, isSsl: Boolean) -> Unit
) {
    private val tag = "DiscoveryClient"
    private val beaconPort = 5005
    private var isSearching = false
    private var searchJob: Job? = null
    private var multicastLock: WifiManager.MulticastLock? = null

    data class ServerInfo(
        val ip: String,
        val port: Int,
        val ssl: Boolean,
        val serviceName: String
    )

    fun startDiscovery() {
        if (isSearching) return
        isSearching = true

        acquireMulticastLock()

        searchJob = CoroutineScope(Dispatchers.IO).launch {
            Log.i(tag, "Starting Zero-Config UDP Discovery on port $beaconPort...")
            
            while (isActive && isSearching) {
                try {
                    // 1. Send active discovery probe to subnet broadcast and local broadcast
                    sendDiscoveryProbe()

                    // 2. Listen for response / beacon
                    listenForResponses(timeoutMs = 2500)
                } catch (e: Exception) {
                    Log.d(tag, "Discovery cycle note: ${e.message}")
                }
                delay(1000)
            }
        }
    }

    fun stopDiscovery() {
        isSearching = false
        searchJob?.cancel()
        searchJob = null
        releaseMulticastLock()
        Log.i(tag, "Discovery stopped.")
    }

    private fun acquireMulticastLock() {
        try {
            val wifi = context.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
            multicastLock = wifi?.createMulticastLock("smart_nav_multicast_lock")?.apply {
                setReferenceCounted(true)
                acquire()
            }
        } catch (e: Exception) {
            Log.w(tag, "Failed to acquire multicast lock: ${e.message}")
        }
    }

    private fun releaseMulticastLock() {
        try {
            if (multicastLock?.isHeld == true) {
                multicastLock?.release()
            }
        } catch (e: Exception) {
            Log.w(tag, "Error releasing multicast lock: ${e.message}")
        }
    }

    private fun sendDiscoveryProbe() {
        var socket: DatagramSocket? = null
        try {
            socket = DatagramSocket().apply {
                broadcast = true
                soTimeout = 1000
            }
            val probeMsg = JSONObject().apply {
                put("type", "SMART_NAV_DISCOVER")
                put("client", "android_companion")
            }.toString()

            val bytes = probeMsg.toByteArray(Charsets.UTF_8)

            val broadcastTargets = mutableListOf<String>("255.255.255.255", "10.255.255.255", "192.168.43.255", "192.168.1.255")
            try {
                val wifi = context.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
                val dhcp = wifi?.dhcpInfo
                if (dhcp != null && dhcp.ipAddress != 0) {
                    val broadcast = (dhcp.ipAddress and dhcp.netmask) or dhcp.netmask.inv()
                    val quads = ByteArray(4)
                    for (k in 0..3) quads[k] = (broadcast shr (k * 8) and 0xFF).toByte()
                    val calculated = InetAddress.getByAddress(quads).hostAddress
                    if (calculated != null && !broadcastTargets.contains(calculated)) {
                        broadcastTargets.add(calculated)
                    }
                }
            } catch (e: Exception) {
                Log.d(tag, "DHCP broadcast note: ${e.message}")
            }

            for (target in broadcastTargets) {
                try {
                    val broadcastAddr = InetAddress.getByName(target)
                    val packet = DatagramPacket(bytes, bytes.size, broadcastAddr, beaconPort)
                    socket.send(packet)
                    Log.d(tag, "Sent discovery probe packet to $target:$beaconPort")
                } catch (e: Exception) {
                    // Ignore per-address send errors
                }
            }
        } catch (e: Exception) {
            Log.d(tag, "Probe send error: ${e.message}")
        } finally {
            socket?.close()
        }
    }

    private fun listenForResponses(timeoutMs: Int) {
        var socket: DatagramSocket? = null
        try {
            socket = DatagramSocket(null).apply {
                reuseAddress = true
                soTimeout = timeoutMs
                bind(java.net.InetSocketAddress(beaconPort))
            }

            val buffer = ByteArray(2048)
            val packet = DatagramPacket(buffer, buffer.size)

            val startTime = System.currentTimeMillis()
            while (System.currentTimeMillis() - startTime < timeoutMs && isSearching) {
                try {
                    socket.receive(packet)
                    val senderIp = packet.address.hostAddress ?: continue
                    val text = String(packet.data, 0, packet.length, Charsets.UTF_8).trim()

                    Log.d(tag, "Received packet from $senderIp: $text")

                    val json = JSONObject(text)
                    val service = json.optString("service", "")
                    if (service.equals("smart_navigation_system", ignoreCase = true) || 
                        service.equals("SmartNavigation", ignoreCase = true)) {
                        val port = json.optInt("port", 5000)
                        val isSsl = json.optBoolean("ssl", true)

                        Log.i(tag, "Discovered Smart Navigation Server at $senderIp:$port (SSL=$isSsl)")
                        CoroutineScope(Dispatchers.Main).launch {
                            onDiscovered(senderIp, port, isSsl)
                        }
                        stopDiscovery()
                        return
                    }
                } catch (timeout: SocketTimeoutException) {
                    break
                }
            }
        } catch (e: Exception) {
            Log.d(tag, "Discovery listening exception: ${e.message}")
        } finally {
            socket?.close()
        }
    }
}
