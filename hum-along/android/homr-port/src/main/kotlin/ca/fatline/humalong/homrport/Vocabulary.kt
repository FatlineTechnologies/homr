// SPDX-License-Identifier: AGPL-3.0-only
// Ported from homr 0.7.1 (https://github.com/liebharc/homr) and changed by Fatline, 2026.
// Under the AGPL-3.0 with homr's app permission, unlike the app's own code: see LICENSE beside this module's build file.
package ca.fatline.humalong.homrport

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.InputStream

/**
 * homr's decoder vocabularies: for each of its six outputs, index → token.
 * Loaded from `homr-vocab.json`, which `scripts/fetch-models.sh` exports from homr (AGPL-3.0).
 */
class Vocabulary(
    val rhythm: List<String>,
    val pitch: List<String>,
    val lift: List<String>,
    val position: List<String>,
    val articulation: List<String>,
    val slur: List<String>,
    val bos: Int,
    val eos: Int,
    val nonote: Int,
    val max_seq_len: Int,
) {
    companion object {
        fun parse(json: String): Vocabulary {
            val o = Json.parseToJsonElement(json).jsonObject
            fun list(key: String) = o.getValue(key).jsonArray.map { it.jsonPrimitive.content }
            fun int(key: String) = o.getValue(key).jsonPrimitive.int
            return Vocabulary(list("rhythm"), list("pitch"), list("lift"), list("position"), list("articulation"), list("slur"),
                int("bos"), int("eos"), int("nonote"), int("max_seq_len"))
        }

        fun parse(stream: InputStream): Vocabulary = parse(stream.readBytes().toString(Charsets.UTF_8))
    }
}
