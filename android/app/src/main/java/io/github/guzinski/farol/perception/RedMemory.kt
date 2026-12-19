package io.github.guzinski.farol.perception

import io.github.guzinski.farol.detect.Box
import io.github.guzinski.farol.detect.Detection
import kotlin.math.hypot

/**
 * Remembers each light last read as red. LED lamps flicker with the mains, and against the camera's
 * frame rate a lit red can look off for many seconds. A light that was red and now shows no lamp at
 * all still counts as red until it shows another color or leaves the view.
 */
class RedMemory {
    private data class Red(val id: Int, val box: Box, val seen: Double, val read: Double)
    private var reds = emptyList<Red>()
    private var turnedGreenAt = Double.NEGATIVE_INFINITY

    /** Returns the colorless lights that still count as red. */
    fun update(t: Double, lights: List<Detection>): Set<Detection> {
        val free = lights.toMutableList()
        val held = mutableSetOf<Detection>()
        val kept = mutableListOf<Red>()
        for (red in reds) {
            if (t - red.seen > LOST_SECONDS || t - red.read > HOLD_SECONDS) continue
            val light = free.filter { sameLight(red, it) }
                .minWithOrNull(compareBy({ it.id != red.id }, { distance(red.box, it.box) }))
            if (light == null) {
                kept += red
                continue
            }
            free.removeAt(free.indexOfFirst { it === light })
            when (light.color) {
                null -> {
                    held += light
                    kept += Red(light.id, light.box, t, red.read)
                }
                LampColor.RED -> kept += Red(light.id, light.box, t, t)
                LampColor.GREEN -> turnedGreenAt = t
                LampColor.YELLOW -> Unit
            }
        }
        free.filter { it.color == LampColor.RED }.mapTo(kept) { Red(it.id, it.box, t, t) }
        reds = kept
        return held
    }

    /** True when a light that was red has just turned green, not another one further away. */
    fun turnedGreen(t: Double) = t - turnedGreenAt <= TURNED_GREEN_SECONDS

    private fun distance(a: Box, b: Box) =
        hypot((a.left + a.right - b.left - b.right) / 2.0, (a.top + a.bottom - b.top - b.bottom) / 2.0)

    /**
     * About the same size, and the same track or within one and a half heights of where it was.
     * A new track that shows no lamp and is seen from behind is another light.
     */
    private fun sameLight(red: Red, light: Detection): Boolean {
        val a = red.box.height
        val b = light.box.height
        val near = distance(red.box, light.box) < 1.5 * maxOf(a, b) &&
            !(light.color == null && light.light?.seenFromBehind == true)
        return b < 1.5 * a && a < 1.5 * b && (light.id == red.id || near)
    }

    private companion object {
        const val HOLD_SECONDS = 30.0
        const val LOST_SECONDS = 3.0
        const val TURNED_GREEN_SECONDS = 3.0
    }
}
