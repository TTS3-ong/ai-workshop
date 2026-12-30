package com.aiworkshop.phone

import android.annotation.SuppressLint
import android.content.Context
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.webkit.JavascriptInterface
import android.webkit.RenderProcessGoneDetail
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import androidx.activity.ComponentActivity
import androidx.activity.addCallback
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.webkit.WebViewAssetLoader
import com.google.zxing.client.android.Intents
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions
import java.io.Closeable
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import org.json.JSONObject

private const val PAGE = "https://${WebViewAssetLoader.DEFAULT_DOMAIN}/index.html"

/** Shows the page from app/src/phone and does what a page can't: scan the code and talk to the computer. */
class MainActivity : ComponentActivity() {
    private lateinit var web: WebView
    private val prefs by lazy { getSharedPreferences("computer", Context.MODE_PRIVATE) }
    private val work = Executors.newCachedThreadPool()
    private val streams = ConcurrentHashMap<Int, Closeable>()
    @Volatile private var client: DesktopClient? = null

    private val scanner = registerForActivityResult(ScanContract()) { result ->
        val text = result.contents
        when {
            text != null -> pair(text)
            result.originalIntent?.hasExtra(Intents.Scan.MISSING_CAMERA_PERMISSION) == true ->
                pairFailed("The app needs the camera to scan the code. Allow it in the phone's settings, under Apps.")
            else -> tell(JSONObject().put("type", "scan-cancelled"))
        }
    }

    @SuppressLint("SetJavaScriptEnabled") // it only runs the app's own page
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs.getString("computer", null)?.let { client = connect(Computer.fromJson(it)) }

        web = WebView(this).apply {
            setBackgroundColor(getColor(R.color.mat))
            settings.javaScriptEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            webViewClient = OwnPageOnly(this@MainActivity, onGone = ::recreate)
            addJavascriptInterface(Bridge(), "AiwNative")
            loadUrl(PAGE)
        }
        // The page stays clear of the status bar, the navigation bar and the camera's cutout.
        val root = FrameLayout(this).apply { addView(web, MATCH_PARENT, MATCH_PARENT) }
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            WindowInsetsCompat.CONSUMED
        }
        setContentView(root)

        // From a run back to the list, from the list out of the app.
        onBackPressedDispatcher.addCallback(this) { if (web.canGoBack()) web.goBack() else finish() }
    }

    // The page learns from this that it is hidden or visible again (visibilitychange).
    override fun onPause() {
        web.onPause()
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        web.onResume()
    }

    override fun onDestroy() {
        web.destroy() // first: the page must not ask for anything once the threads are gone
        closeStreams()
        work.shutdown()
        super.onDestroy()
    }

    private fun connect(computer: Computer) = DesktopClient(computer, onMoved = ::remember)

    private fun remember(computer: Computer?) =
        prefs.edit().apply { if (computer == null) remove("computer") else putString("computer", computer.toJson()) }.apply()

    private fun closeStreams() {
        for (id in streams.keys) streams.remove(id)?.close()
    }

    private fun pair(text: String) {
        val code = PairingCode.parse(text) ?: return pairFailed("This is not a code of AI Workshop.")
        val name = Settings.Global.getString(contentResolver, Settings.Global.DEVICE_NAME) ?: Build.MODEL
        work.execute {
            try {
                val computer = DesktopClient.pair(code, name)
                closeStreams()
                remember(computer)
                client = connect(computer)
                tell(JSONObject().put("type", "paired").put("computer", computer.name))
            } catch (e: PairingException) {
                pairFailed(e.message!!)
            }
        }
    }

    private fun pairFailed(message: String) = tell(JSONObject().put("type", "pair-failed").put("message", message))

    private fun tell(message: JSONObject) = tell(message.toString())

    private fun tell(json: String) = runOnUiThread {
        if (!isDestroyed) web.evaluateJavascript("window.aiwNative && window.aiwNative($json)", null)
    }

    /** What the page can ask for (app/src/phone/native.ts). Called on a thread of the WebView. */
    private inner class Bridge {
        @JavascriptInterface
        fun info(): String = JSONObject().put("computer", client?.computer?.name ?: JSONObject.NULL).toString()

        @JavascriptInterface
        fun scan() = runOnUiThread {
            scanner.launch(ScanOptions().setDesiredBarcodeFormats(ScanOptions.QR_CODE).setBeepEnabled(false).setPrompt(getString(R.string.scan_prompt)))
        }

        @JavascriptInterface
        fun request(id: Int, method: String, path: String) = work.execute {
            val asked = client
            val answer = asked?.request(method, path) ?: Answer(401, "{}")
            if (answer.status == 401 && client === asked) { // unpaired on the computer
                client = null
                remember(null)
            }
            tell(JSONObject().put("type", "answer").put("id", id).put("status", answer.status).put("body", answer.body))
        }

        @JavascriptInterface
        fun subscribe(id: Int, runId: String) {
            val closed = JSONObject().put("type", "closed").put("id", id)
            val stream = client?.events(
                runId,
                onEvents = { tell("""{"type":"events","id":$id,"events":$it}""") },
                onClosed = {
                    streams.remove(id)
                    tell(closed)
                },
            )
            if (stream != null) streams[id] = stream else tell(closed)
        }

        @JavascriptInterface
        fun unsubscribe(id: Int) {
            streams.remove(id)?.close()
        }
    }
}

/** Serves the page from the app's assets. Nothing else is ever loaded. */
private class OwnPageOnly(context: Context, private val onGone: () -> Unit) : WebViewClient() {
    private val assets = WebViewAssetLoader.Builder()
        .addPathHandler("/", WebViewAssetLoader.AssetsPathHandler(context))
        .build()

    override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? =
        assets.shouldInterceptRequest(request.url)

    override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest) = request.url.host != WebViewAssetLoader.DEFAULT_DOMAIN

    /** Android may end the page's process while the app is in the background, to free memory: start the page again. */
    override fun onRenderProcessGone(view: WebView, detail: RenderProcessGoneDetail): Boolean {
        onGone()
        return true
    }
}
