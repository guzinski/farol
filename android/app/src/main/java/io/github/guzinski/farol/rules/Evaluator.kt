package io.github.guzinski.farol.rules

import io.github.guzinski.farol.detect.Detection
import io.github.guzinski.farol.detect.STOP_SIGN
import io.github.guzinski.farol.perception.LampColor
import io.github.guzinski.farol.perception.LightState
import io.github.guzinski.farol.perception.PositionedLight
import io.github.guzinski.farol.perception.TrafficLightsByPosition
import java.math.BigDecimal
import java.math.RoundingMode

enum class Level(val key: String) { DANGER("danger"), WARNING("warning"), INFO("info") }

data class Alert(val t: Double, val level: Level, val key: String, val lights: List<PositionedLight>? = null)

class AlertManager {
    private val lastBySlot = mutableMapOf<String, Double>()
    private var last = Double.NEGATIVE_INFINITY
    private var waiting: Alert? = null
    private var waitingSlot = ""

    fun tryEmit(
        t: Double, slot: String, level: Level, key: String, repeatAfter: Double,
        lights: List<PositionedLight>? = null,
    ): Alert? {
        if (t - lastBySlot.getOrDefault(slot, Double.NEGATIVE_INFINITY) < repeatAfter) return null
        if (t - last < if (level == Level.DANGER) .9 else 1.8) return null
        lastBySlot[slot] = t
        last = t
        return Alert(BigDecimal(t).setScale(2, RoundingMode.HALF_EVEN).toDouble(), level, key, lights)
    }

    /**
     * Says that the lights changed. If the silence after another alert holds it back, it is kept for
     * [sayWaiting] instead of being lost.
     */
    fun announceChange(t: Double, slot: String, level: Level, key: String, lights: List<PositionedLight>? = null): Alert? {
        val ready = t - lastBySlot.getOrDefault(slot, Double.NEGATIVE_INFINITY) >= CHANGE_REPEAT_SECONDS
        val alert = tryEmit(t, slot, level, key, CHANGE_REPEAT_SECONDS, lights)
        waiting = if (alert == null && ready) Alert(t, level, key, lights) else null
        waitingSlot = slot
        return alert
    }

    val hasWaiting get() = waiting != null

    /** Call while the lights stay the same. */
    fun sayWaiting(t: Double): Alert? = waiting?.let {
        tryEmit(t, waitingSlot, it.level, it.key, CHANGE_REPEAT_SECONDS, it.lights)?.also { waiting = null }
    }

    fun dropWaiting() {
        waiting = null
    }

    private companion object {
        const val CHANGE_REPEAT_SECONDS = 3.0
    }
}

class Evaluator {
    private val lights = TrafficLightsByPosition()
    private var state: LightState? = null
    private val alerts = AlertManager()
    private val stopSeen = mutableMapOf<Int, Int>()
    val display get() = lights.display

    fun evaluate(
        t: Double, detections: List<Detection>, width: Int, height: Int, band: Double, activeIds: Set<Int>,
    ): List<Alert> = buildList {
        val now = lights.update(t, detections, width, height, band)
        val before = state
        state = now
        when {
            now is LightState.Mixed && now != before -> {
                val slot = now.lights.joinToString(prefix = "light-", separator = ",") { "${it.position.key}=${it.color.key}" }
                alerts.announceChange(t, slot, Level.WARNING, "traffic_light.by_position", now.lights)?.let { add(it) }
            }
            now is LightState.Single && now != before -> {
                val color = now.color
                val green = color == LampColor.GREEN
                // The green of the next junction must not announce that the red light here opened.
                val turned = green && before == LightState.Single(LampColor.RED) && lights.turnedGreen(t)
                val key = if (turned) "turned_green" else color.key
                alerts.announceChange(t, "light-${color.key}", if (green) Level.INFO else Level.WARNING, "traffic_light.$key")
                    ?.let { add(it) }
            }
            now == null -> alerts.dropWaiting()
            alerts.hasWaiting -> alerts.sayWaiting(t)?.let { add(it) }
            now == LightState.Single(LampColor.RED) ->
                alerts.tryEmit(t, "light-red", Level.WARNING, "traffic_light.red", 30.0)?.let { add(it) }
        }

        stopSeen.keys.retainAll(activeIds)
        for (detection in detections) {
            if (detection.cls == STOP_SIGN && detection.confidence > .45f && (detection.redFraction ?: 0.0) > .35) {
                val count = stopSeen.getOrDefault(detection.id, 0) + 1
                stopSeen[detection.id] = count
                if (count == 4) alerts.tryEmit(t, "stop", Level.WARNING, "sign.stop", 8.0)?.let { add(it) }
            }
        }
    }
}
