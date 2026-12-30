import groovy.json.JsonSlurper

plugins {
    id("com.android.application")
}

// The phone app has the version of the desktop app it belongs to.
val packageJson = JsonSlurper().parse(rootDir.resolve("../app/package.json")) as Map<*, *>
val appVersion = packageJson["version"] as String

android {
    namespace = "com.aiworkshop.phone"
    compileSdk = 37

    defaultConfig {
        applicationId = "com.aiworkshop.phone"
        minSdk = 26
        targetSdk = 36
        versionName = appVersion
        versionCode = appVersion.split(".").fold(0) { code, part -> code * 100 + part.toInt() }
    }

    // Android only installs an update that is signed with the same key as the app it replaces.
    val keystore = System.getenv("AIW_KEYSTORE")
    signingConfigs {
        if (keystore != null) create("release") {
            storeFile = file(keystore)
            storePassword = System.getenv("AIW_KEYSTORE_PASSWORD")
            keyAlias = "ai-workshop"
            keyPassword = System.getenv("AIW_KEYSTORE_PASSWORD")
        }
    }
    buildTypes {
        release {
            signingConfig = signingConfigs.getByName(if (keystore != null) "release" else "debug")
        }
    }
    testOptions.unitTests.isIncludeAndroidResources = true
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("androidx.activity:activity:1.13.1")
    implementation("androidx.webkit:webkit:1.18.0")
    implementation("com.squareup.okhttp3:okhttp:5.5.1")
    implementation("com.journeyapps:zxing-android-embedded:4.3.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
    testImplementation("org.robolectric:robolectric:4.18.1")
}

// The page comes from ../app/src/phone.
tasks.matching { it.name == "preBuild" }.configureEach {
    doFirst {
        check(file("src/main/assets/index.html").exists()) { "Build the page first: cd ../app && npm ci && npm run build:phone" }
    }
}
