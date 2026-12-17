// The decoder loop (Networks.kt) and homr-vocab.json are homr's: AGPL-3.0, see ../homr-port/LICENSE.
// Runs homr's networks and the shared page reader (Reader/homr) for :core's MusicReader. Plain JVM, so the desktop
// check (:homr-check) and the phone run the same code; each brings its own ONNX Runtime and libhumhomr.so.
plugins {
    id("fatline.kotlin.jvm")
}

dependencies {
    api(project(":core"))
    // The Java API only: the app adds onnxruntime-android, the desktop check onnxruntime.
    compileOnly("com.microsoft.onnxruntime:onnxruntime:1.32.0")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
}
