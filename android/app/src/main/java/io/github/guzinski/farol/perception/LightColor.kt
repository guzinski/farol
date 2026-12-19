package io.github.guzinski.farol.perception

import kotlin.math.roundToInt

enum class LampColor(val key: String) { RED("red"), YELLOW("yellow"), GREEN("green") }

interface Pixels {
    val width: Int
    val height: Int
    fun rgb(x: Int, y: Int): Int

    /**
     * Writes [count] bilinear samples between rows [y0] and [y1] into [out] as packed RGB.
     * Sample i blends columns x0[i] and x1[i] with weight fx[i], and the rows with weight [fy].
     */
    fun bilinearRow(y0: Int, y1: Int, fy: Float, x0: IntArray, x1: IntArray, fx: FloatArray, count: Int, out: IntArray) {
        for (i in 0 until count) {
            val topLeft = rgb(x0[i], y0)
            val topRight = rgb(x1[i], y0)
            val bottomLeft = rgb(x0[i], y1)
            val bottomRight = rgb(x1[i], y1)
            var packed = 0
            for (shift in 16 downTo 0 step 8) {
                val a = (topLeft shr shift) and 255
                val b = (topRight shr shift) and 255
                val c = (bottomLeft shr shift) and 255
                val d = (bottomRight shr shift) and 255
                val top = a + (b - a) * fx[i]
                val bottom = c + (d - c) * fx[i]
                packed = packed or ((top + (bottom - top) * fy).roundToInt() shl shift)
            }
            out[i] = packed
        }
    }
}

data class LitCounts(val red: Int, val yellow: Int, val green: Int, val area: Int)
data class LightRead(
    val counts: LitCounts?,
    val thirds: List<Double>?,
    val lampByPosition: LampColor?,
    val seenFromBehind: Boolean,
    val color: LampColor?,
)

object LightColor {
    private const val MIN_LIT_HEIGHT = 8
    private const val MIN_BRIGHTNESS_HEIGHT = 6
    private const val VERTICAL_ASPECT = 2
    private const val LIT_SATURATION = 90
    private const val LIT_VALUE = 160
    private const val RED_LOW = 10
    private const val RED_HIGH = 168
    private val YELLOW = 14..34
    private val GREEN = 42..98
    private val HOUSING_HUE = 12..35
    private const val HOUSING_SATURATION = 40
    private const val HOUSING_VALUE = 90
    private const val HOUSING_FRACTION = .25
    private const val DARK_FRACTION = .25
    private const val MIN_LIT_PIXELS = 4
    private const val MIN_LIT_FRACTION = .02
    private const val BRIGHTNESS_GAP = 25
    private const val YELLOW_LAMP_GAP = 20
    private const val YELLOW_LAMP_RATIO = 3
    private const val RED_CENTER_ABOVE = .54
    private const val GREEN_CENTER_BELOW = .42
    private const val MAX_ASPECT = 1.1
    private const val STOP_SATURATION = 80
    private const val STOP_VALUE = 60
    private const val FAINT_SATURATION = 35
    private const val FAINT_VALUE = 100
    private const val FAINT_FRACTION = .1
    private const val FAINT_SPREAD = 4
    private const val DIM_RED_LOW = 8
    private const val DIM_RED_HIGH = 165
    private const val DIM_RED_SATURATION = 70
    private const val DIM_RED_FRACTION = .3
    private const val TINT_SATURATION = 12
    private const val TINT_VALUE = 150
    private const val WHITE_GREEN_FRACTION = .2
    private const val WHITE_RED_FRACTION = .4

    // OpenCV's 8-bit conversion uses fixed-point reciprocal tables.
    private const val HSV_SHIFT = 12
    private const val ROUND = 1 shl (HSV_SHIFT - 1)
    private val saturationScale = IntArray(256) { if (it == 0) 0 else ((255 shl HSV_SHIFT).toDouble() / it).roundToInt() }
    private val hueScale = IntArray(256) { if (it == 0) 0 else ((180 shl HSV_SHIFT).toDouble() / (6 * it)).roundToInt() }

    private inline fun withHsv(rgb: Int, consume: (Int, Int, Int) -> Unit) {
        val red = (rgb shr 16) and 255
        val green = (rgb shr 8) and 255
        val blue = rgb and 255
        val value = maxOf(red, green, blue)
        val delta = value - minOf(red, green, blue)
        val saturation = (delta * saturationScale[value] + ROUND) shr HSV_SHIFT
        val sector = when (value) {
            red -> green - blue
            green -> blue - red + 2 * delta
            else -> red - green + 4 * delta
        }
        val hue = (sector * hueScale[delta] + ROUND) shr HSV_SHIFT
        consume(if (hue < 0) hue + 180 else hue, saturation, value)
    }

    private fun red(hue: Int) = hue < RED_LOW || hue > RED_HIGH

    /** Mean height of some pixels in the box, 0 at the top and 1 at the bottom. */
    private fun center(rows: Long, count: Int, height: Int) =
        if (count == 0) .5 else (rows.toDouble() / count + .5) / height

    /** Pixels of one tint per lamp, over the whole box and in the middle half of its width. */
    private class LampPixels {
        private val all = IntArray(3)
        private val inner = IntArray(3)

        fun add(lamp: Int, inside: Boolean) {
            all[lamp]++
            if (inside) inner[lamp]++
        }

        /**
         * True when they fill enough of the middle of one lamp's third, with at most a quarter as
         * many in the other two. Red or green only at the sides of the third is what is behind the
         * light, such as a sign or leaves.
         */
        fun gathered(lamp: Int, innerArea: Int, fraction: Double) =
            inner[lamp] >= maxOf(MIN_LIT_PIXELS.toDouble(), fraction * innerArea) &&
                FAINT_SPREAD * (all.sum() - all[lamp]) <= all[lamp]
    }

    fun read(crop: Pixels): LightRead {
        val width = crop.width
        val height = crop.height
        val area = width * height
        if (area == 0) return LightRead(null, null, null, false, null)
        val vertical = height >= VERTICAL_ASPECT * width
        val bounds = intArrayOf(height / 3, height * 2 / 3)
        val rows = IntArray(3) { height / 3 + if (it < height % 3) 1 else 0 }
        val lit = IntArray(3)
        val brightness = LongArray(3)
        var housing = 0
        var dark = 0
        val yellowByThird = IntArray(3)
        val paleGreen = LampPixels()
        val whiteGreen = LampPixels()
        val dimRed = LampPixels()
        val whiteRed = LampPixels()
        val inner = width / 4 until width - width / 4
        var redRows = 0L
        var greenRows = 0L
        for (y in 0 until height) {
            val lamp = if (y < bounds[0]) 0 else if (y < bounds[1]) 1 else 2
            val third = if (y < rows[0]) 0 else if (y < rows[0] + rows[1]) 1 else 2
            for (x in 0 until width) withHsv(crop.rgb(x, y)) { h, s, v ->
                brightness[third] += v.toLong()
                if (v < HOUSING_VALUE) dark++
                if (h in HOUSING_HUE && s > HOUSING_SATURATION && v > HOUSING_VALUE) housing++
                if (vertical) {
                    val inside = x in inner
                    val tinted = s >= TINT_SATURATION && v >= TINT_VALUE
                    if (h in GREEN && s >= FAINT_SATURATION && v >= FAINT_VALUE) paleGreen.add(lamp, inside)
                    if (h in GREEN && tinted) whiteGreen.add(lamp, inside)
                    if ((h < DIM_RED_LOW || h > DIM_RED_HIGH) && s >= DIM_RED_SATURATION && v >= FAINT_VALUE) dimRed.add(lamp, inside)
                    if ((h < RED_LOW || h > DIM_RED_HIGH) && tinted) whiteRed.add(lamp, inside)
                }
                if (s > LIT_SATURATION && v > LIT_VALUE) {
                    if (red(h)) redRows += y
                    if (h in GREEN) greenRows += y
                    if (h in YELLOW) yellowByThird[lamp]++
                    if (red(h) && (!vertical || lamp == 0)) lit[0]++
                    if (h in YELLOW && (!vertical || lamp == 1)) lit[1]++
                    if (h in GREEN && (!vertical || lamp == 2)) lit[2]++
                }
            }
        }
        val behind = housing.toDouble() / area > HOUSING_FRACTION && dark.toDouble() / area < DARK_FRACTION
        val thirds = if (height >= MIN_BRIGHTNESS_HEIGHT) {
            brightness.indices.map { (brightness[it].toFloat() / (rows[it] * width)).toDouble() }
        } else null
        val lamp = if (vertical && thirds != null) {
            val ranked = thirds.indices.sortedByDescending { thirds[it] }
            LampColor.entries[ranked[0]].takeIf { thirds[ranked[0]] - thirds[ranked[1]] >= BRIGHTNESS_GAP }
        } else null
        val counts = if (height >= MIN_LIT_HEIGHT) LitCounts(lit[0], lit[1], lit[2], area) else null
        val innerWidth = width - 2 * (width / 4)
        val topArea = bounds[0] * innerWidth
        val bottomArea = (height - bounds[1]) * innerWidth
        val minimum = maxOf(MIN_LIT_PIXELS.toDouble(), MIN_LIT_FRACTION * area)
        val color = if (counts == null || thirds == null) null else {
            var redLit = lit[0]
            var greenLit = lit[2]
            if (!vertical) {
                // The lamps are not in clean thirds here, but red is still never at the bottom nor
                // green at the top. Boxes wider than tall are not traffic lights (a transformer, a sign).
                val tooWide = width > MAX_ASPECT * height
                if (tooWide || center(redRows, redLit, height) >= RED_CENTER_ABOVE) redLit = 0
                if (tooWide || center(greenRows, greenLit, height) <= GREEN_CENTER_BELOW) greenLit = 0
            }
            // Porto Alegre paints its housings yellow, so yellow pixels alone say nothing. A lit
            // yellow lamp puts them in the middle third, far more than the housing does above and
            // below it, and makes that third clearly the brightest.
            val yellowLamp = yellowByThird[1] >= minimum &&
                yellowByThird[1] >= YELLOW_LAMP_RATIO * maxOf(yellowByThird[0], yellowByThird[2]) &&
                thirds[1] - maxOf(thirds[0], thirds[2]) >= YELLOW_LAMP_GAP
            val candidate = if (greenLit > redLit) LampColor.GREEN else LampColor.RED
            val count = maxOf(redLit, greenLit)
            when {
                // Two lamps at once: a painted sign that announces a traffic light.
                count >= minimum && yellowLamp -> null
                // In direct sun the yellow frame around the face of a front-facing light also passes
                // the housing test, so the lit color must beat the yellow or match the brighter lamp.
                count >= minimum -> candidate.takeIf { !behind || count > lit[1] || lamp == candidate }
                yellowLamp -> LampColor.YELLOW
                !vertical -> null
                // A lamp can be lit with few saturated pixels: a lamp or arrow that renders almost
                // white, or a red one dimmed by LED flicker. Brightness alone is not enough: a dark
                // pole against the sky also has one brighter third.
                paleGreen.gathered(2, bottomArea, FAINT_FRACTION) -> LampColor.GREEN
                dimRed.gathered(0, topArea, DIM_RED_FRACTION) -> LampColor.RED
                behind -> null
                thirds[2] - maxOf(thirds[0], thirds[1]) >= BRIGHTNESS_GAP &&
                    whiteGreen.gathered(2, bottomArea, WHITE_GREEN_FRACTION) -> LampColor.GREEN
                thirds[0] - maxOf(thirds[1], thirds[2]) >= BRIGHTNESS_GAP &&
                    whiteRed.gathered(0, topArea, WHITE_RED_FRACTION) -> LampColor.RED
                else -> null
            }
        }
        return LightRead(counts, thirds, lamp, behind, color)
    }

    fun redFraction(crop: Pixels): Double {
        val area = crop.width * crop.height
        if (area == 0) return 0.0
        var count = 0
        for (y in 0 until crop.height) for (x in 0 until crop.width) {
            withHsv(crop.rgb(x, y)) { h, s, v ->
                if (red(h) && s > STOP_SATURATION && v > STOP_VALUE) count++
            }
        }
        return count.toDouble() / area
    }
}
