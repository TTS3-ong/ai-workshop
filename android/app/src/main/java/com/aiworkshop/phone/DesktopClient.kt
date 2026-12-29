package com.aiworkshop.phone

import java.io.Closeable
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.NetworkInterface
import java.net.Proxy
import java.security.MessageDigest
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorCompletionService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLContext
import javax.net.ssl.X509TrustManager
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject

/** What the QR code in the desktop app's Settings says (app/src/main/phone-access.ts). */
data class PairingCode(val hosts: List<String>, val port: Int, val fingerprint: String, val code: String) {
    companion object {
        /** Null when it is not a code of AI Workshop. */
        fun parse(text: String): PairingCode? = try {
            val o = JSONObject(text)
            if (o.getInt("v") != 1) null
            else PairingCode(o.getJSONArray("h").strings(), o.getInt("p"), o.getString("f"), o.getString("c"))
        } catch (_: JSONException) {
            null
        }
    }
}

/** A computer this phone is paired with. `hosts`: the addresses it had, the newest first. */
data class Computer(val name: String, val hosts: List<String>, val port: Int, val fingerprint: String, val token: String) {
    fun toJson(): String = JSONObject()
        .put("name", name).put("hosts", JSONArray(hosts)).put("port", port).put("fingerprint", fingerprint).put("token", token)
        .toString()

    companion object {
        fun fromJson(text: String): Computer = JSONObject(text).run {
            Computer(getString("name"), getJSONArray("hosts").strings(), getInt("port"), getString("fingerprint"), getString("token"))
        }
    }
}

private fun JSONArray.strings() = List(length()) { getString(it) }

/** status 0: the computer could not be reached. */
data class Answer(val status: Int, val body: String)

class PairingException(message: String) : Exception(message)

/** The connection to the desktop app: HTTPS that accepts one certificate only, the one from the QR code. */
class DesktopClient(
    computer: Computer,
    private val broadcastAddresses: () -> List<InetAddress> = ::networkBroadcasts,
    /** The computer was found at a new address. */
    private val onMoved: (Computer) -> Unit = {},
) {
    @Volatile var computer: Computer = computer
        private set

    private val http = pinned(computer.fingerprint)

    /** The desktop sends a sign of life every 10 s. */
    private val live = http.newBuilder().readTimeout(25, TimeUnit.SECONDS).build()

    /** Starting a run can take a while: the computer prepares its text first. */
    private val patient = http.newBuilder().readTimeout(5, TimeUnit.MINUTES).build()

    /** The address that worked last, or null when the computer has to be looked for. */
    @Volatile private var host: String? = null

    fun request(method: String, path: String): Answer {
        val body = if (method == "POST") ByteArray(0).toRequestBody() else null
        // Only what changes nothing is asked twice.
        repeat(if (method == "GET") 2 else 1) {
            val at = locate() ?: return Answer(0, "")
            try {
                val request = Request.Builder().url(url(at, path)).header("Authorization", "Bearer ${computer.token}").method(method, body).build()
                (if (method == "GET") http else patient).newCall(request).execute().use { return Answer(it.code, it.body.string()) }
            } catch (_: IOException) {
                lost(at)
            }
        }
        return Answer(0, "")
    }

    /** Reads a run's live events until it ends or is closed. `onEvents` gets a JSON array, `onClosed` is called once. */
    fun events(runId: String, onEvents: (String) -> Unit, onClosed: () -> Unit): Closeable {
        var closed = false
        var call: Call? = null
        val lock = Any()
        Thread {
            try {
                val at = locate() ?: return@Thread
                val request = Request.Builder().url(url(at, "/runs/$runId/events")).header("Authorization", "Bearer ${computer.token}").build()
                synchronized(lock) {
                    if (closed) return@Thread
                    call = live.newCall(request)
                }
                call!!.execute().use { response ->
                    if (response.code != 200) return@Thread
                    while (true) onEvents(response.body.source().readUtf8Line() ?: break)
                }
            } catch (_: IOException) {
                // The connection broke or was closed.
            } finally {
                onClosed()
            }
        }.start()
        return Closeable {
            synchronized(lock) {
                closed = true
                // Closing a connection is network work, which Android forbids on the main thread.
                call?.let { Thread(it::cancel).start() }
            }
        }
    }

    private fun url(at: String, path: String) = "https://$at:${computer.port}$path"

    private fun lost(at: String) = synchronized(this) { if (host == at) host = null }

    /** The computer's address: one it had before, or else the one it answers from when the whole Wi-Fi is asked. */
    @Synchronized
    private fun locate(): String? {
        host?.let { return it }
        val known = firstReachable(http, computer.hosts, computer.port)
        val found = known ?: firstReachable(http, askNetwork(), computer.port) ?: return null
        if (computer.hosts.first() != found) {
            computer = computer.copy(hosts = (listOf(found) + computer.hosts).distinct().take(MAX_HOSTS))
            onMoved(computer)
        }
        host = found
        return found
    }

    /** Who in this Wi-Fi says to be the computer. The certificate then proves it. */
    private fun askNetwork(): List<String> {
        val mark = computer.fingerprint.take(16)
        val question = "AIW? $mark".toByteArray()
        try {
            DatagramSocket().use { socket ->
                socket.broadcast = true
                socket.soTimeout = 1500
                for (address in broadcastAddresses()) {
                    try {
                        socket.send(DatagramPacket(question, question.size, address, computer.port))
                    } catch (_: IOException) {
                        // This network can't be asked; another one may be.
                    }
                }
                val answer = DatagramPacket(ByteArray(64), 64)
                while (true) {
                    socket.receive(answer)
                    if (String(answer.data, 0, answer.length) == "AIW! $mark") return listOf(answer.address.hostAddress!!)
                    answer.length = 64
                }
            }
        } catch (_: IOException) {
            return emptyList() // nobody answered
        }
    }

    companion object {
        private const val MAX_HOSTS = 6

        /** Pair with the computer that shows `code`. Throws PairingException with a reason for the user. */
        fun pair(code: PairingCode, phoneName: String): Computer {
            val http = pinned(code.fingerprint)
            val host = firstReachable(http, code.hosts, code.port)
                ?: throw PairingException("Can't reach the computer. Check that this phone is in the same Wi-Fi, and that the computer's firewall allows AI Workshop.")
            val body = JSONObject().put("code", code.code).put("name", phoneName).toString().toRequestBody()
            try {
                http.newCall(Request.Builder().url("https://$host:${code.port}/pair").post(body).build()).execute().use {
                    val answer = JSONObject(it.body.string())
                    if (it.code != 200) throw PairingException(answer.optString("error", "Pairing did not work. Try again."))
                    val hosts = (listOf(host) + code.hosts).distinct()
                    return Computer(answer.getString("computer"), hosts, code.port, code.fingerprint, answer.getString("token"))
                }
            } catch (_: IOException) {
                throw PairingException("The connection to the computer broke. Try again.")
            } catch (_: JSONException) {
                throw PairingException("Pairing did not work. Try again.")
            }
        }

        /** Asks all addresses at once and returns the first that answers with the right certificate. */
        private fun firstReachable(http: OkHttpClient, hosts: List<String>, port: Int): String? {
            if (hosts.isEmpty()) return null
            val quick = http.newBuilder().readTimeout(3, TimeUnit.SECONDS).build()
            val threads = Executors.newFixedThreadPool(hosts.size)
            try {
                val asked = ExecutorCompletionService<String>(threads)
                for (host in hosts) {
                    asked.submit {
                        quick.newCall(Request.Builder().url("https://$host:$port/hello").build()).execute().close()
                        host
                    }
                }
                repeat(hosts.size) {
                    try {
                        return asked.take().get()
                    } catch (_: ExecutionException) {
                        // Not this one.
                    }
                }
                return null
            } finally {
                threads.shutdown()
            }
        }

        private fun pinned(fingerprint: String): OkHttpClient {
            val trust = OnlyThisCertificate(fingerprint)
            val ssl = SSLContext.getInstance("TLS").apply { init(null, arrayOf(trust), null) }
            return OkHttpClient.Builder()
                .sslSocketFactory(ssl.socketFactory, trust)
                .hostnameVerifier { _, _ -> true } // addresses change; the certificate says who it is
                .proxy(Proxy.NO_PROXY) // it is in the same network
                .followRedirects(false)
                .connectTimeout(3, TimeUnit.SECONDS)
                .readTimeout(20, TimeUnit.SECONDS)
                .build()
        }

        private fun networkBroadcasts(): List<InetAddress> =
            NetworkInterface.getNetworkInterfaces().toList()
                .filter { it.isUp && !it.isLoopback }
                .flatMap { it.interfaceAddresses }
                .mapNotNull { it.broadcast } + InetAddress.getByName("255.255.255.255")
    }
}

/** Trusts the one certificate with this SHA-256 (hex), whoever signed it. */
private class OnlyThisCertificate(private val fingerprint: String) : X509TrustManager {
    override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
        val hash = MessageDigest.getInstance("SHA-256").digest(chain[0].encoded)
        if (hash.joinToString("") { "%02x".format(it) } != fingerprint) throw CertificateException("Another computer")
    }

    override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) = throw CertificateException()

    override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
}
