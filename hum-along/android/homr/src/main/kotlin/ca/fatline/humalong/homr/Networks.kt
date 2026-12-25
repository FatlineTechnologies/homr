// SPDX-License-Identifier: AGPL-3.0-only
// The decoder loop is ported from homr 0.7.1 (https://github.com/liebharc/homr) and changed by Fatline, 2026.
// Under the AGPL-3.0 with homr's app permission: see android/homr-port/LICENSE.
package ca.fatline.humalong.homr

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.platform.Fp16Conversions
import ca.fatline.humalong.homrport.DecoderOutput
import ca.fatline.humalong.homrport.DecoderTokens
import ca.fatline.humalong.homrport.StaffModel
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** ONNX Runtime with its telemetry off, before any network is loaded. (The app also ships without its sender: see the manifest.) */
private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment().apply { setTelemetry(false) } }

/** [model]: an .onnx file's bytes, best mapped from the file. [keep]: keeps its memory between runs, which is faster. */
private fun session(model: ByteBuffer, threads: Int, keep: Boolean = true): OrtSession = OrtSession.SessionOptions().use {
    it.setIntraOpNumThreads(threads)
    it.setCPUArenaAllocator(keep)
    env.createSession(model, it)
}

/** What [make] gives; if it can't (too little memory, most likely), what is [open] is given back first. */
private inline fun <T> orClose(vararg open: AutoCloseable, make: () -> T): T =
    try { make() } catch (e: Throwable) { open.forEach { it.close() }; throw e }

/** homr's networks take and give 16-bit floats, except the quantised decoder (32-bit). Slow: ONNX Runtime converts in Java. */
private fun half(values: FloatArray, vararg shape: Long): OnnxTensor {
    val direct = direct(2 * values.size).asShortBuffer()
    direct.put(Fp16Conversions.convertFloatBufferToFp16Buffer(FloatBuffer.wrap(values))).rewind()
    return OnnxTensor.createTensor(env, direct, shape, OnnxJavaType.FLOAT16)
}

private fun single(values: FloatArray, vararg shape: Long): OnnxTensor {
    val direct = direct(4 * values.size).asFloatBuffer()
    direct.put(values).rewind()
    return OnnxTensor.createTensor(env, direct, shape)
}

private fun OrtSession.Result.tensor(i: Int) = get(i) as OnnxTensor

private fun OnnxTensor.floats(): FloatArray = floatBuffer.let { b -> FloatArray(b.remaining()).also(b::get) }

/** Interrupting the reading thread cancels the read at the next tile or symbol. */
private fun checkCancelled() {
    if (Thread.currentThread().isInterrupted) throw InterruptedException("reading cancelled")
}

private fun direct(bytes: Int) = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder())

/**
 * homr's segmentation network: what each pixel of a 320 × 320 tile is (staff line, notehead, stem…). `bridge.cpp` fills
 * [tile] and reads [scores], 16-bit floats both: on a phone, converting them in Java took longer than the network.
 */
class Segnet(model: ByteBuffer, threads: Int) : AutoCloseable {
    private val net = session(model, threads)

    /** 3 × 320 × 320 in, and how likely each of the 6 classes is at each pixel out. */
    internal val tile = direct(2 * 3 * SIDE * SIDE)
    internal val scores = direct(2 * CLASSES * SIDE * SIDE)
    private val input = orClose(net) { picture(tile, 3) }
    private val output = orClose(input, net) { picture(scores, CLASSES) }
    private val into = mapOf(net.outputNames.first() to output)

    private fun picture(values: ByteBuffer, planes: Int) =
        OnnxTensor.createTensor(env, values.asShortBuffer(), longArrayOf(1, planes.toLong(), SIDE.toLong(), SIDE.toLong()), OnnxJavaType.FLOAT16)

    /** Called from C++: [tile] to [scores]. */
    @Suppress("unused")
    fun run() {
        checkCancelled()
        net.run(mapOf("input" to input), into).close()
    }

    override fun close() {
        input.close()
        output.close()
        net.close()
    }

    private companion object {
        const val SIDE = 320
        const val CLASSES = 6
    }
}

/**
 * homr's transformer, loaded: for any number of [HomrStaffModel]s at once. [staffModel] and
 * [stepModel]: homr's decoder in two, for once a staff and for each symbol (`faster.py`). [decoderThreads]: for each staff model.
 */
class HomrTransformer(encoderModel: ByteBuffer, staffModel: ByteBuffer, stepModel: ByteBuffer, threads: Int, decoderThreads: Int) :
    AutoCloseable {
    private val encoder = session(encoderModel, threads, keep = false) // one run a staff, and some 350 MB
    private val staff = orClose(encoder) { session(staffModel, threads, keep = false) }
    internal val step = orClose(staff, encoder) { session(stepModel, decoderThreads) }

    /** What the decoder looks up of a staff, by name. One at a time: two take twice the memory and are no faster. */
    @Synchronized
    internal fun encode(input: FloatArray): OrtSession.Result {
        checkCancelled()
        return half(input, 1, 1, 256, 1280).use { t ->
            encoder.run(mapOf("input" to t)).use { staff.run(mapOf("encoded" to it.tensor(0))) }
        }
    }

    override fun close() {
        step.close()
        staff.close()
        encoder.close()
    }
}

/** homr's transformer as homr itself runs it: each step takes the caches the step before gave. One staff at a time. */
class HomrStaffModel(private val nets: HomrTransformer) : StaffModel, AutoCloseable {
    private val decoder = nets.step
    private val caches = decoder.outputNames.drop(HEADS) // "cache_out…"
    private var staff: OrtSession.Result? = null
    private var last: OrtSession.Result? = null

    override fun encode(input: FloatArray) {
        close()
        staff = nets.encode(input)
    }

    override fun step(pos: Int, tokens: DecoderTokens): DecoderOutput {
        checkCancelled()
        val before = last
        val own = mutableMapOf<String, OnnxTensor>()
        fun token(name: String, value: Int) { own[name] = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(value.toLong())), longArrayOf(1, 1)) }
        try {
            token("rhythms", tokens.rhythm)
            token("pitchs", tokens.pitch)
            token("lifts", tokens.lift)
            token("articulations", tokens.articulation)
            token("slurs", tokens.slur)
            own["cache_len"] = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(pos.toLong())), longArrayOf(1))
            if (before == null) for (c in caches) own[c.replace("out", "in")] = single(FloatArray(0), 1, 8, 0, 64)
            val inputs = own.toMutableMap()
            for ((name, value) in staff!!) inputs[name] = value as OnnxTensor
            if (before != null) caches.forEachIndexed { i, c -> inputs[c.replace("out", "in")] = before.tensor(HEADS + i) }
            val out = decoder.run(inputs)
            last = out
            before?.close()
            return DecoderOutput(
                rhythms = out.tensor(0).floats(), pitchs = out.tensor(1).floats(), lifts = out.tensor(2).floats(),
                positions = out.tensor(3).floats(), articulations = out.tensor(4).floats(), slurs = out.tensor(5).floats(),
                attention = out.tensor(6).floats(),
            )
        } finally {
            own.values.forEach { it.close() }
        }
    }

    override fun close() {
        last?.close()
        staff?.close()
        last = null
        staff = null
    }

    private companion object {
        const val HEADS = 7 // outputs before the caches
    }
}
