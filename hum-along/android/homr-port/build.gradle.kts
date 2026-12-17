// homr's note reading in Kotlin, with our changes: AGPL-3.0 with homr's app permission (LICENSE), unlike the rest of the app,
// which only calls it. Keep the app's own code out of here, and code from homr out of everywhere else but :homr.
plugins {
    id("fatline.kotlin.jvm")
    `java-test-fixtures`
}

// The notehead shapes (shapes.json), the iPhone's own file. In the main resources: in the tests' alone, every test passed
// while the app read without it.
sourceSets.main { resources.srcDir("../../App/Shapes") }

dependencies {
    // Runtime library only (tree API): reads shapes.json and homr's vocabulary.
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
}
