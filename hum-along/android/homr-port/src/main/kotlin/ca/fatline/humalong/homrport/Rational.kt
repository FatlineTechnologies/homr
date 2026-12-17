// SPDX-License-Identifier: AGPL-3.0-only
// Fatline's own work, 2026, used by the ported files.
// Under the AGPL-3.0 with homr's app permission, unlike the app's own code: see LICENSE beside this module's build file.
package ca.fatline.humalong.homrport

/** An exact fraction, for note times (triplets don't fit in binary floating point). */
class Rational(n: Int, d: Int = 1) : Comparable<Rational> {
    val num: Int
    val den: Int

    init {
        require(d != 0)
        val g = gcd(Math.abs(n), Math.abs(d))
        val s = if (d < 0) -1 else 1
        num = s * n / maxOf(g, 1)
        den = s * d / maxOf(g, 1)
    }

    operator fun plus(b: Rational) = Rational(num * b.den + b.num * den, den * b.den)
    operator fun minus(b: Rational) = Rational(num * b.den - b.num * den, den * b.den)
    operator fun times(b: Rational) = Rational(num * b.num, den * b.den)
    operator fun div(b: Rational) = Rational(num * b.den, den * b.num)
    override fun compareTo(other: Rational): Int = (num * other.den).compareTo(other.num * den)
    val double: Double get() = num.toDouble() / den.toDouble()

    override fun equals(other: Any?) = other is Rational && num == other.num && den == other.den
    override fun hashCode() = 31 * num + den
    override fun toString() = if (den == 1) "$num" else "$num/$den"

    companion object {
        fun gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)
    }
}

/**
 * A hymn's bar length and pickup in quarter-note beats, from where the music reader found the
 * barlines. The pitch code's beat count can't give these: it doesn't say which note gets the beat.
 */
data class Meter(val bar: Double, val pickup: Double)

/** A point, as CGPoint (Doubles). */
data class Point(val x: Double, val y: Double)
