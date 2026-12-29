package com.aiworkshop.phone

import java.io.BufferedReader
import java.io.File
import java.net.InetAddress
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** The client against the desktop app's real phone access, run by Node. */
class DesktopClientTest {
    private lateinit var node: Process
    private lateinit var lines: BufferedReader

    @Before fun start() {
        node = ProcessBuilder("node", "--no-warnings", File("src/test/desktop.mjs").path).redirectError(ProcessBuilder.Redirect.INHERIT).start()
        lines = node.inputStream.bufferedReader()
        assertEquals("ready", lines.readLine())
    }

    @After fun stop() = node.destroy()

    private fun desktop(command: String): String {
        node.outputStream.run { write("$command\n".toByteArray()); flush() }
        return lines.readLine()
    }

    private fun code() = PairingCode.parse(desktop("code"))!!.copy(hosts = listOf("127.0.0.1"))
    private fun paired() = DesktopClient.pair(code(), "Pixel")
    private fun <T> LinkedBlockingQueue<T>.next(): T? = poll(10, TimeUnit.SECONDS)

    @Test fun `pairs, asks and controls`() {
        val computer = paired()
        assertEquals("Desk \"1\"", computer.name)
        val client = DesktopClient(Computer.fromJson(computer.toJson()))
        val answer = client.request("GET", "/runs")
        assertEquals(200, answer.status)
        assertTrue(answer.body.contains("ä"))
        assertEquals(200, client.request("POST", "/runs/r1/stop").status)
        assertEquals("""["GET /runs","POST /runs/r1/stop"]""", desktop("asked"))
        desktop("unpair")
        assertEquals(401, client.request("GET", "/runs").status)
    }

    @Test fun `a used code gives the desktop's reason`() {
        val code = code()
        DesktopClient.pair(code, "Pixel")
        val e = assertThrows(PairingException::class.java) { DesktopClient.pair(code, "Pixel") }
        assertTrue(e.message!!.contains("no longer works"))
    }

    @Test fun `another certificate is refused`() {
        val code = code()
        val e = assertThrows(PairingException::class.java) { DesktopClient.pair(code.copy(fingerprint = "0".repeat(64)), "Pixel") }
        assertTrue(e.message!!.startsWith("Can't reach"))
        val client = DesktopClient(paired().copy(fingerprint = "0".repeat(64)), { emptyList() })
        assertEquals(0, client.request("GET", "/runs").status)
        assertEquals("[]", desktop("asked"))
    }

    @Test fun `other codes are not codes of AI Workshop`() {
        for (text in listOf("https://example.com", "{}", """{"v":2,"h":[],"p":1,"f":"","c":""}""")) assertNull(PairingCode.parse(text))
    }

    @Test fun `finds the computer again after its address changed`() {
        val moved = LinkedBlockingQueue<Computer>()
        val old = paired().copy(hosts = listOf("192.0.2.1")) // an address nobody has
        val client = DesktopClient(old, { listOf(InetAddress.getByName("127.0.0.1")) }, moved::add)
        assertEquals(200, client.request("GET", "/runs").status)
        assertEquals(listOf("127.0.0.1", "192.0.2.1"), moved.next()!!.hosts)
    }

    @Test fun `without the computer the answer is 0`() {
        val computer = paired()
        val client = DesktopClient(computer, { listOf(InetAddress.getByName("127.0.0.1")) })
        assertEquals(200, client.request("GET", "/runs").status)
        node.destroy()
        node.waitFor()
        assertEquals(0, client.request("GET", "/runs").status)
        assertEquals(0, client.request("POST", "/runs/r1/start").status)
    }

    @Test fun `live events arrive until the computer or the phone hangs up`() {
        val client = DesktopClient(paired())
        val events = LinkedBlockingQueue<String>()
        val closed = LinkedBlockingQueue<Boolean>()
        client.events("r1", events::add) { closed.add(true) }
        assertEquals("[]", events.next())
        desktop("send")
        assertEquals("""[{"type":"sample","text":"hi"}]""", events.next())
        desktop("down")
        assertEquals(true, closed.next())

        val second = client.events("r1", events::add) { closed.add(true) }
        assertEquals("[]", events.next())
        second.close()
        assertEquals(true, closed.next())
        val deadline = System.nanoTime() + 5_000_000_000
        while (desktop("subs") != "0" && System.nanoTime() < deadline) Thread.sleep(50)
        assertEquals("0", desktop("subs"))
    }
}
