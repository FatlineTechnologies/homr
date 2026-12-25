# homr in Hum Along

[Hum Along](https://fatline.ca) is a phone app by Fatline Technologies Limited that reads a photographed hymn and plays its parts.
Its note reader is [homr](https://github.com/liebharc/homr) 0.7.1, ported to run on phones and changed for hymns. This folder is
that code: our changed copy of homr, published as its licence asks.

The rest of this repository is homr as its authors publish it, unchanged except for the note at the top of the main README.

## What is here

| Folder | What | Language |
|---|---|---|
| `Reader/homr` | from the photo to straightened staff images: homr's image steps on OpenCV | C++ |
| `Reader/*.swift`, `PageReaderBridge.*` | calls the above on the iPhone | Swift, Objective-C++ |
| `Core/Reader` | from staff images to symbols, timing and parts, with our own checks of bars and note shapes | Swift |
| `android/homr-port` | the same for Android | Kotlin |
| `android/homr` | homr's networks on ONNX Runtime, the C++ build, and the decoder split in two for speed | Kotlin, C++, Python |
| `scripts` | gets homr's networks and converts them to Core ML | Python, shell |

The folders keep the paths they have in the app, so the app's own code, which only calls this, is missing and the folder does not
build as an app by itself. The note-shape classifier's trained values (`shapes.json`), our own work, are not here either.

## What we changed, November 2026 onward

- Ported from Python to C++, Swift and Kotlin, with the networks on Core ML and ONNX Runtime.
- Hymn pages: four parts on two staffs, two-page spreads, print showing through, photos of a screen.
- Bars that don't add up are mended from the ink: stems, flags and dots.
- Shape notes: the shape of each notehead checks its pitch.

The commit history of this folder shows each change with its date and author. Commit messages are shortened to their first line.

## Licence

Everything in this folder is under the [AGPL-3.0](../LICENSE) with homr's [app permission](../LICENSE_EXCEPTION.md), whether or not
the file says so at the top. Copyright the homr contributors, and Fatline Technologies Limited for the changes.

Hum Along uses homr's model weights, by the homr contributors, under [CC BY-SA 4.0](../LICENSE_WEIGHTS.md). They are not copied
here: `android/homr/fetch.sh` and `scripts/fetch-models.sh` get them from homr, and `android/homr/faster.py` and
`scripts/to-coreml.py` turn them into the forms the app uses. The converted files are under the same licence.

This branch is copied from the app's repository by a script, so changes made here do not reach the app. For homr itself, go to
[liebharc/homr](https://github.com/liebharc/homr). Questions: contact@fatline.ca.
