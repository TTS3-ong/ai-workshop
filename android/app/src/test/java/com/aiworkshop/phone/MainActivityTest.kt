package com.aiworkshop.phone

import android.content.Context
import android.os.Looper
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebView
import android.widget.FrameLayout
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.Config

/** What the page asks the app for, and what it hears back, with the real desktop side. app/tests/e2e/phone.spec.ts tests the page. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [26, 36])
class MainActivityTest {
    private val desktop = Desktop()
    private lateinit var controller: ActivityController<MainActivity>
    private lateinit var web: WebView

    @Before fun pairedApp() {
        val code = PairingCode.parse(desktop.ask("code"))!!.copy(hosts = listOf("127.0.0.1"))
        prefs().edit().putString("computer", DesktopClient.pair(code, "Pixel").toJson()).commit()
        open()
    }

    @After fun stop() {
        controller.close()
        desktop.stop()
    }

    private fun prefs() = RuntimeEnvironment.getApplication().getSharedPreferences("computer", Context.MODE_PRIVATE)

    private fun open() {
        controller = Robolectric.buildActivity(MainActivity::class.java).setup()
        web = (controller.get().findViewById<FrameLayout>(android.R.id.content).getChildAt(0) as FrameLayout).getChildAt(0) as WebView
    }

    /** Calls the bridge the way the page does: by name. */
    private fun page(name: String, vararg args: Any): Any? {
        val bridge = shadowOf(web).getJavascriptInterface("AiwNative")
        val types = args.map { if (it is Int) Int::class.java else it.javaClass }.toTypedArray()
        return bridge.javaClass.getMethod(name, *types).apply { isAccessible = true }.invoke(bridge, *args)
    }

    /** The next message to the page that is `wanted`. */
    private fun heard(wanted: (JSONObject) -> Boolean): JSONObject {
        val end = System.nanoTime() + 15_000_000_000
        while (System.nanoTime() < end) {
            shadowOf(Looper.getMainLooper()).idle()
            val script = shadowOf(web).lastEvaluatedJavascript
            if (script != null) {
                val message = JSONObject(script.removePrefix("window.aiwNative && window.aiwNative(").removeSuffix(")"))
                if (wanted(message)) return message
            }
            Thread.sleep(5)
        }
        throw AssertionError("The page heard nothing. Last: ${shadowOf(web).lastEvaluatedJavascript}")
    }

    @Test fun `the page is the app's own and knows its computer`() {
        assertEquals("https://appassets.androidplatform.net/index.html", shadowOf(web).lastLoadedUrl)
        assertEquals("Desk \"1\"", JSONObject(page("info") as String).getString("computer"))
        assertFalse(web.settings.allowFileAccess)
    }

    @Test fun `a request is answered`() {
        page("request", 7, "GET", "/runs/r1")
        val answer = heard { it.getString("type") == "answer" }
        assertEquals(7, answer.getInt("id"))
        assertEquals(200, answer.getInt("status"))
        assertEquals("/runs/r1", JSONObject(answer.getString("body")).getString("path"))
    }

    @Test fun `live events arrive, and closing says so`() {
        page("subscribe", 3, "r1")
        heard { it.getString("type") == "events" && it.getJSONArray("events").length() == 0 }
        desktop.ask("send")
        val events = heard { it.getString("type") == "events" && it.getJSONArray("events").length() == 1 }
        assertEquals(3, events.getInt("id"))
        assertEquals("hi", events.getJSONArray("events").getJSONObject(0).getString("text"))
        page("unsubscribe", 3)
        assertEquals(3, heard { it.getString("type") == "closed" }.getInt("id"))
    }

    @Test fun `a phone unpaired on the computer forgets it`() {
        desktop.ask("unpair")
        page("request", 1, "GET", "/runs")
        assertEquals(401, heard { it.getString("type") == "answer" }.getInt("status"))
        assertTrue(JSONObject(page("info") as String).isNull("computer"))
        assertFalse(prefs().contains("computer"))
        page("subscribe", 2, "r1")
        heard { it.getString("type") == "closed" }
    }

    @Test fun `when Android ends the page's process, the page starts again`() {
        val before = controller.get()
        val gone = object : RenderProcessGoneDetail() {
            override fun didCrash() = false
            override fun rendererPriorityAtExit() = 0
        }
        assertTrue(shadowOf(web).webViewClient.onRenderProcessGone(web, gone))
        shadowOf(Looper.getMainLooper()).idle()
        assertTrue(before.isDestroyed || before.isChangingConfigurations)
    }
}
