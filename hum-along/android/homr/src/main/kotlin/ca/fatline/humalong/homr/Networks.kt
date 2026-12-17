// SPDX-License-Identifier: AGPL-3.0-only
// The decoder loop is ported from homr 0.7.1 (https://github.com/liebharc/homr) and changed by Fatline, 2026.
// Under the AGPL-3.0 with homr's app permission: see android/homr-port/LICENSE.
package ca.fatline.humalong.homr

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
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

/** homr's networks take and give 16-bit floats, except the quantised decoder (32-bit). */
private fun half(values: FloatArray, vararg shape: Long): OnnxTensor {
    val direct = ByteBuffer.allocateDirect(2 * values.size).order(ByteOrder.nativeOrder()).asShortBuffer()
    direct.put(Fp16Conversions.convertFloatBufferToFp16Buffer(FloatBuffer.wrap(values))).rewind()
    return OnnxTensor.createTensor(env, direct, shape, OnnxJavaType.FLOAT16)
}

private fun single(values: FloatArray, vararg shape: Long): OnnxTensor {
    val direct = ByteBuffer.allocateDirect(4 * values.size).order(ByteOrder.nativeOrder()).asFloatBuffer()
    direct.put(values).rewind()
    return OnnxTensor.createTensor(env, direct, shape)
}

private fun OrtSession.Result.tensor(i: Int) = get(i) as OnnxTensor

private fun OnnxTensor.floats(): FloatArray = floatBuffer.let { b -> FloatArray(b.remaining()).also(b::get) }

/** Interrupting the reading thread cancels the read at the next tile or symbol. */
private fun checkCancelled() {
    if (Thread.currentThread().isInterrupted) throw InterruptedException("reading cancelled")
}

/** homr's segmentation network: what each pixel of a 320 × 320 tile is (staff line, notehead, stem…). */
class Segnet(model: ByteBuffer, threads: Int) : AutoCloseable {
    private val net = session(model, threads)

    /** Called from C++ (`bridge.cpp`): 3 × 320 × 320 in, the likeliest of the 6 classes a pixel out (the first wins a tie). */
    @Suppress("unused")
    fun classes(tile: FloatArray): ByteArray {
        checkCancelled()
        val n = SIDE * SIDE
        half(tile, 1, 3, SIDE.toLong(), SIDE.toLong()).use { input ->
            net.run(mapOf("input" to input)).use { result ->
                val scores = result.tensor(0).floats()
                return ByteArray(n) { p ->
                    var best = 0
                    for (c in 1 until CLASSES) if (scores[c * n + p] > scores[best * n + p]) best = c
                    best.toByte()
                }
            }
        }
    }

    override fun close() = net.close()

    private companion object {
        const val SIDE = 320
        const val CLASSES = 6
    }
}

/**
 * homr's transformer as homr itself runs it: each step takes the caches the step before gave. One staff at a time.
 * The decoder is homr's 16-bit one or its quantised one, which it runs on CPUs.
 */
class HomrStaffModel(encoderModel: ByteBuffer, decoderModel: ByteBuffer, threads: Int) : StaffModel, AutoCloseable {
    private val encoder = session(encoderModel, threads, keep = false) // one run a staff, and some 350 MB
    private val decoder = try {
        session(decoderModel, threads.coerceAtMost(2)) // its steps are small: four threads are slower
    } catch (e: Throwable) { // too little memory, most likely: the encoder's is given back
        encoder.close()
        throw e
    }
    private val halves = (decoder.inputInfo.getValue("context").info as TensorInfo).type == OnnxJavaType.FLOAT16
    private var context: OnnxTensor? = null
    private var firstPosition: OnnxTensor? = null
    private var last: OrtSession.Result? = null

    override fun encode(input: FloatArray) {
        checkCancelled()
        reset()
        val staff = half(input, 1, 1, 256, 1280).use { t -> encoder.run(mapOf("input" to t)).use { it.tensor(0).floats() } }
        context = floats(staff, 1, staff.size / WIDTH.toLong(), WIDTH.toLong())
        // After the first step the decoder has the staff in its caches; homr passes one position to keep the shape.
        firstPosition = floats(staff.copyOf(WIDTH), 1, 1, WIDTH.toLong())
    }

    private fun floats(values: FloatArray, vararg shape: Long) = if (halves) half(values, *shape) else single(values, *shape)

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
            if (before == null) for (i in 0 until CACHES) own["cache_in$i"] = floats(FloatArray(0), 1, 8, 0, 64)
            val inputs = own.toMutableMap()
            inputs["context"] = if (before == null) context!! else firstPosition!!
            if (before != null) for (i in 0 until CACHES) inputs["cache_in$i"] = before.tensor(HEADS + i)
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

    private fun reset() {
        last?.close()
        firstPosition?.close()
        context?.close()
        last = null
        firstPosition = null
        context = null
    }

    override fun close() {
        reset()
        decoder.close()
        encoder.close()
    }

    private companion object {
        const val WIDTH = 512
        const val CACHES = 32
        const val HEADS = 7  // outputs before the caches
    }
}
