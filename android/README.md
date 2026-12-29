# AI Workshop — phone app

A remote control for AI Workshop on your computer: watch the training runs, start, pause and end them, and delete runs.
It does not train on the phone. The phone and the computer need to be in the same Wi-Fi, and AI Workshop has to be
running on the computer (its window may be closed).

Pair once: on the computer open **Menu**, **Settings**, switch on **Phone access** and scan the code with the app.

## How it is built

- `../app/src/phone` is the page the app shows. It uses the desktop app's own run view (`LiveRun`).
- `DesktopClient.kt` holds the connection: HTTPS that accepts only the certificate from the scanned code. It finds the
  computer again when its address changed.
- `MainActivity.kt` shows the page, scans the code and connects the two.
- The other end is `../app/src/main/phone-access.ts`. It passes on a fixed list of requests about runs, nothing else.

## Build

Needs Node 22, a JDK (17 or newer) and the Android SDK (`ANDROID_HOME`).

```bash
cd app && npm ci && npm run build:phone
```

```bash
cd android && ./gradlew testDebugUnitTest assembleRelease
```

The APK is `app/build/outputs/apk/release/app-release.apk`. Its version is the one in `../app/package.json`.

## Sign

Android only installs an update that is signed with the same key as the installed app. Set `AIW_KEYSTORE` (the key file,
alias `ai-workshop`) and `AIW_KEYSTORE_PASSWORD` before building. Without them the APK is signed with your local debug key.
Keep the key file out of the repository.
