package com.aiworkshop.phone

import java.io.File

/** The desktop app's real phone access, run by Node (src/test/desktop.mjs). */
class Desktop {
    private val node = ProcessBuilder("node", "--no-warnings", File("src/test/desktop.mjs").path)
        .redirectError(ProcessBuilder.Redirect.INHERIT).start()
    private val lines = node.inputStream.bufferedReader()

    init {
        check(lines.readLine() == "ready")
    }

    fun ask(command: String): String {
        node.outputStream.run { write("$command\n".toByteArray()); flush() }
        return lines.readLine()
    }

    fun stop() {
        node.destroy()
        node.waitFor()
    }
}
