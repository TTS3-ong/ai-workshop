# The phone app

An Android app (APK) that is a remote control for AI Workshop on the computer: check on long runs without
sitting at it. Approved in the conversation on 2026-12-29.

## Goals

- **Watch**: every run with its status, grouped by project; for one run the step, time left, loss chart and samples, live.
- **Control**: Start/Resume, Pause, End.
- **Manage**: delete a run, with a confirmation.
- **Pair once**: Settings on the computer get a *Phone access* switch, off by default. On, it shows a QR code to scan
  with the phone, and lists the paired phones, each with *Unpair*.

## Not goals

- No training on the phone. No new runs, upgrades, fine-tuning, chat or export from it.
- Only the same Wi-Fi: no relay, no account, no outside service.
- Not in the Play Store: the APK is installed directly.

## Constraints

- The engine keeps listening on 127.0.0.1 only. The phone never gets the engine's token.
- The connection is encrypted, only paired phones get in, and they can only do what is listed above.
- The phone's address book is the QR code. When the computer gets another address, the phone finds it again by itself.
- The look is the desktop app's.

## Approaches

1. **A bridge in the desktop app, and the desktop's own run view in an Android shell (chosen).** The Electron main
   process opens an HTTPS port that passes on a fixed list of run requests. The APK shows the same React components as
   the desktop (`LiveRun`, `LossChart`), and a small Kotlin part does the scanning and the pinned HTTPS connection.
   One run view to maintain.
2. *Fully native Android app.* Would rebuild the chart, the live view and the look a second time.
3. *Open the engine itself to the network.* Least code, but exposes everything the engine can do, unencrypted.

## Left to the builder

The protocol, the names, and how the phone finds the computer again.
