package io.github.guzinski.farol.perception

import io.github.guzinski.farol.detect.Box
import io.github.guzinski.farol.detect.Detection
import io.github.guzinski.farol.detect.TRAFFIC_LIGHT

const val DEFAULT_BAND = .65
enum class Position(val key: String) { LEFT("left"), AHEAD("ahead"), RIGHT("right") }
data class PositionedLight(val position: Position, val color: LampColor)

sealed interface LightState {
    data class Single(val color: LampColor) : LightState
    data class Mixed(val lights: List<PositionedLight>) : LightState
}

class TrafficLightsByPosition {
    private val votes = Position.entries.associateWith { ArrayDeque<LampColor?>() }
    private val colors = arrayOfNulls<LampColor>(Position.entries.size)
    private val misses = IntArray(Position.entries.size)
    private var previousTime: Double? = null
    private val memory = RedMemory()
    val display: List<LampColor?> get() = colors.toList()

    fun turnedGreen(t: Double) = memory.turnedGreen(t)

    fun update(t: Double, detections: List<Detection>, width: Int, height: Int, band: Double): LightState? {
        val gap = previousTime?.let { t - it } ?: 0.0
        previousTime = t
        val inside = detections.filter { it.cls == TRAFFIC_LIGHT && it.box.bottom < band * height }
        val held = memory.update(t, inside)
        val candidates = inside.filter { it.color != null || it in held }
        val minHeight = (candidates.maxOfOrNull { it.box.height } ?: 0) * .5
        val kept = candidates.filter { it.box.height >= minHeight }
        for (candidate in kept) {
            val x = (candidate.box.left + candidate.box.right) / 2.0
            candidate.position = when {
                x < .38 * width -> Position.LEFT
                x > .62 * width -> Position.RIGHT
                else -> Position.AHEAD
            }
        }
        if (kept.none { it.position == Position.LEFT }) {
            // A turn arrow often hangs beside the main signal, both in front of the car. The left
            // one of two lights side by side at the same height and size is the left movement.
            val ahead = kept.filter { it.position == Position.AHEAD }
            for (light in ahead) {
                if (ahead.any { it !== light && sideBySide(light.box, it.box) }) light.position = Position.LEFT
            }
        }
        val best = mutableMapOf<Position, Detection>()
        for (candidate in kept) {
            val position = candidate.position ?: continue
            if (candidate.box.height > (best[position]?.box?.height ?: 0)) best[position] = candidate
        }
        for (position in Position.entries) {
            val window = votes.getValue(position)
            val color = best[position]?.let { it.color ?: LampColor.RED }
            if (gap > SLOW_FRAME_GAP_SECONDS) {
                val previous = window.lastOrNull()
                val index = position.ordinal
                // Consecutive agreeing frames can confirm a color when frames are sparse.
                // A bump or blur often loses the light for one frame, so only a second missing
                // reading in a row, or a long stall, clears the last confirmed color.
                if (gap > MAX_CONFIRMATION_GAP_SECONDS) {
                    colors[index] = null
                    misses[index] = 0
                } else if (color == null) {
                    if (++misses[index] >= MISSES_TO_CLEAR) colors[index] = null
                } else {
                    misses[index] = 0
                    if (color == previous) colors[index] = color
                }
                window.clear()
                window.addLast(color)
                continue
            }
            misses[position.ordinal] = 0
            if (window.size == 9) window.removeFirst()
            window.addLast(color)
            if (window.size == 9) {
                val winner = window.groupingBy { it }.eachCount().entries.maxBy { it.value }
                if (winner.value >= 6) colors[position.ordinal] = winner.key
            }
        }
        val seen = Position.entries.mapNotNull { position ->
            colors[position.ordinal]?.let { PositionedLight(position, it) }
        }
        if (seen.isEmpty()) return null
        return if (seen.all { it.color == seen.first().color }) {
            LightState.Single(seen.first().color)
        } else LightState.Mixed(seen)
    }

    private fun sideBySide(left: Box, right: Box): Boolean {
        val overlap = minOf(left.bottom, right.bottom) - maxOf(left.top, right.top)
        return left.right < right.left && overlap > .5 * minOf(left.height, right.height) &&
            left.height * 1.5 > right.height && right.height * 1.5 > left.height
    }

    private companion object {
        const val SLOW_FRAME_GAP_SECONDS = .16
        const val MAX_CONFIRMATION_GAP_SECONDS = 1.5
        const val MISSES_TO_CLEAR = 2
    }
}
