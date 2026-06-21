// Real-time High-performance EEG Oscilloscope Renderer
// Redesigned: electrode names on Y-axis, amplitude scale, time ticks, zero-lines
let oscCanvas = null;
let oscCtx = null;
let oscWidth = 0;
let oscHeight = 0;

const NUM_CHANNELS = 16;
const CH_LABELS = ['Fp1','Fp2','C3','C4','P7','P8','O1','O2',
                   'F7','F8','F3','F4','T7','T8','P3','P4'];

// Layout constants
const AXIS_LEFT   = 58;   // px reserved on left for channel labels
const AXIS_BOTTOM = 22;   // px reserved at bottom for time axis
const AMP_SCALE   = 50.0; // µV half-range per channel row

// Oscilloscope settings
let sampleRate = 125;
let timebaseSeconds = 10;
let maxSignalSamples = 30 * sampleRate; // 30 seconds buffer capacity

// Data storage: typed arrays for speed (no GC allocations)
const signalRing = Array.from({ length: NUM_CHANNELS }, () => new Float32Array(maxSignalSamples));
const signalWritePtrs = new Uint32Array(NUM_CHANNELS);
let signalSamplesCount = 0;

let isOscRunning = false;

function initOscilloscope(canvasId) {
    oscCanvas = document.getElementById(canvasId);
    if (!oscCanvas) return;

    oscCtx = oscCanvas.getContext("2d", { alpha: false });

    resizeOscCanvas();
    window.addEventListener("resize", resizeOscCanvas);

    for (let i = 0; i < NUM_CHANNELS; i++) {
        signalRing[i].fill(0);
        signalWritePtrs[i] = 0;
    }
    signalSamplesCount = 0;

    isOscRunning = true;
    requestAnimationFrame(renderOscilloscopeLoop);
}

function resizeOscCanvas() {
    if (!oscCanvas) return;
    oscWidth  = oscCanvas.clientWidth;
    oscHeight = oscCanvas.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    oscCanvas.width  = oscWidth  * dpr;
    oscCanvas.height = oscHeight * dpr;
    oscCtx.scale(dpr, dpr);
}

function setTimebase(seconds) {
    timebaseSeconds = seconds;
    document.querySelectorAll(".selector-pill").forEach(p => p.classList.remove("active"));
    const activePill = document.getElementById(`tb-${seconds}`);
    if (activePill) activePill.classList.add("active");
}

function feedOscilloscopeData(arrayBuffer) {
    if (!isOscRunning) return;
    const f32Data = new Float32Array(arrayBuffer);
    const nSamples = (f32Data.length / NUM_CHANNELS) | 0;

    for (let ch = 0; ch < NUM_CHANNELS; ch++) {
        const ring = signalRing[ch];
        let ptr = signalWritePtrs[ch];
        const offset = ch * nSamples;
        for (let s = 0; s < nSamples; s++) {
            ring[ptr] = f32Data[offset + s];
            ptr = (ptr + 1) % maxSignalSamples;
        }
        signalWritePtrs[ch] = ptr;
    }
    signalSamplesCount = Math.min(signalSamplesCount + nSamples, maxSignalSamples);
}

function renderOscilloscopeLoop() {
    if (!isOscRunning) return;
    drawOscilloscope();
    requestAnimationFrame(renderOscilloscopeLoop);
}

function drawOscilloscope() {
    if (!oscCtx) return;

    const isLight = document.body.classList.contains("light-theme");

    // ── Background ──────────────────────────────────────────────────────────
    const bgColor       = isLight ? "#f8fafc" : "#090c15";
    const axisAreaColor = isLight ? "#f0f4f8" : "#0c1020";
    const gridColor     = isLight ? "rgba(99,102,241,0.12)" : "rgba(99,102,241,0.06)";
    const dividerColor  = isLight ? "rgba(15,23,42,0.08)"   : "rgba(255,255,255,0.04)";
    const zeroLineColor = isLight ? "rgba(99,102,241,0.25)" : "rgba(99,102,241,0.15)";
    const labelColor    = isLight ? "#4f46e5"               : "#818cf8";
    const axisTextColor = isLight ? "#64748b"               : "#475569";
    const waveColor     = isLight ? "#0369a1"               : "#38bdf8";
    const tickColor     = isLight ? "rgba(99,102,241,0.3)"  : "rgba(99,102,241,0.2)";

    // Full background
    oscCtx.fillStyle = bgColor;
    oscCtx.fillRect(0, 0, oscWidth, oscHeight);

    // Left axis panel background
    oscCtx.fillStyle = axisAreaColor;
    oscCtx.fillRect(0, 0, AXIS_LEFT - 1, oscHeight);

    // Separator line between axis and waveform area
    oscCtx.strokeStyle = isLight ? "rgba(15,23,42,0.12)" : "rgba(255,255,255,0.06)";
    oscCtx.lineWidth = 1;
    oscCtx.beginPath();
    oscCtx.moveTo(AXIS_LEFT - 0.5, 0);
    oscCtx.lineTo(AXIS_LEFT - 0.5, oscHeight - AXIS_BOTTOM);
    oscCtx.stroke();

    // Waveform drawing area dimensions
    const plotW = oscWidth - AXIS_LEFT;
    const plotH = oscHeight - AXIS_BOTTOM;
    const chHeight = plotH / NUM_CHANNELS;
    const showSamples = timebaseSeconds * sampleRate;
    const scaleY = (chHeight * 0.42) / AMP_SCALE; // 42% of half-row = ±50µV maps to 42% height

    // ── Vertical time-grid lines ─────────────────────────────────────────────
    const gridCols = timebaseSeconds; // one grid line per second
    oscCtx.strokeStyle = gridColor;
    oscCtx.lineWidth = 1;
    for (let g = 0; g < gridCols; g++) {
        const gx = AXIS_LEFT + (plotW / gridCols) * g;
        oscCtx.beginPath();
        oscCtx.moveTo(gx, 0);
        oscCtx.lineTo(gx, plotH);
        oscCtx.stroke();
    }

    // ── Channels: dividers, zero-lines, waveforms, labels ───────────────────
    for (let ch = 0; ch < NUM_CHANNELS; ch++) {
        const rowTop = chHeight * ch;
        const cy     = rowTop + chHeight / 2;

        // Channel row divider
        if (ch > 0) {
            oscCtx.strokeStyle = dividerColor;
            oscCtx.lineWidth = 1;
            oscCtx.beginPath();
            oscCtx.moveTo(AXIS_LEFT, rowTop);
            oscCtx.lineTo(oscWidth,  rowTop);
            oscCtx.stroke();
        }

        // ── ±50µV amplitude reference lines (every channel) ────────────────
        const refYtop = cy - AMP_SCALE * scaleY;
        const refYbot = cy + AMP_SCALE * scaleY;
        const ampRefColor = isLight ? "rgba(99,102,241,0.11)" : "rgba(99,102,241,0.08)";
        oscCtx.strokeStyle = ampRefColor;
        oscCtx.lineWidth = 0.5;
        oscCtx.setLineDash([2, 7]);
        oscCtx.beginPath();
        oscCtx.moveTo(AXIS_LEFT, refYtop); oscCtx.lineTo(oscWidth, refYtop);
        oscCtx.moveTo(AXIS_LEFT, refYbot); oscCtx.lineTo(oscWidth, refYbot);
        oscCtx.stroke();
        oscCtx.setLineDash([]);

        // Zero reference line (horizontal baseline)
        oscCtx.strokeStyle = zeroLineColor;
        oscCtx.lineWidth = 0.5;
        oscCtx.setLineDash([3, 4]);
        oscCtx.beginPath();
        oscCtx.moveTo(AXIS_LEFT, cy);
        oscCtx.lineTo(oscWidth,  cy);
        oscCtx.stroke();
        oscCtx.setLineDash([]);

        // ── Left axis: electrode label + ±50µV scale numbers ─────────────────
        // Channel name centered in the row
        oscCtx.font = "bold 9px 'JetBrains Mono', 'Courier New', monospace";
        oscCtx.fillStyle = labelColor;
        oscCtx.textAlign = "center";
        oscCtx.textBaseline = "middle";
        oscCtx.fillText(CH_LABELS[ch], AXIS_LEFT / 2, cy);

        // ±50µV numbers: right-aligned in axis column, anchored inside row bounds
        // to prevent clipping at canvas top/bottom edges
        oscCtx.font = "7px 'JetBrains Mono', monospace";
        oscCtx.fillStyle = axisTextColor;
        oscCtx.textAlign = "right";
        const axLabelX = AXIS_LEFT - 3;
        oscCtx.textBaseline = "top";
        oscCtx.fillText("+50", axLabelX, Math.max(1, refYtop));
        oscCtx.textBaseline = "bottom";
        oscCtx.fillText("-50", axLabelX, Math.min(plotH - 1, refYbot));

        // ── Waveform ─────────────────────────────────────────────────────────
        const ring     = signalRing[ch];
        const writePtr = signalWritePtrs[ch];

        oscCtx.strokeStyle = waveColor;
        oscCtx.lineWidth = 1.2;
        oscCtx.beginPath();

        let started = false;
        for (let i = 0; i < showSamples; i++) {
            // x goes left-to-right: oldest sample at left, newest at right
            const rx = AXIS_LEFT + plotW - (plotW / showSamples) * i;

            let readIdx = writePtr - 1 - i;
            if (readIdx < 0) readIdx = maxSignalSamples + readIdx;

            const rawVal = ring[readIdx];
            const ry     = cy - rawVal * scaleY;

            if (!started) {
                oscCtx.moveTo(rx, ry);
                started = true;
            } else {
                oscCtx.lineTo(rx, ry);
            }
        }
        oscCtx.stroke();
    }

    // ── Bottom time axis ─────────────────────────────────────────────────────
    oscCtx.fillStyle = axisAreaColor;
    oscCtx.fillRect(AXIS_LEFT, plotH, plotW, AXIS_BOTTOM);

    // Bottom separator line
    oscCtx.strokeStyle = isLight ? "rgba(15,23,42,0.12)" : "rgba(255,255,255,0.06)";
    oscCtx.lineWidth = 1;
    oscCtx.beginPath();
    oscCtx.moveTo(AXIS_LEFT, plotH);
    oscCtx.lineTo(oscWidth,  plotH);
    oscCtx.stroke();

    // Time labels: show seconds from right (0) to left (timebaseSeconds)
    oscCtx.font = "9px 'JetBrains Mono', monospace";
    oscCtx.fillStyle = axisTextColor;
    oscCtx.textBaseline = "middle";

    for (let t = 0; t <= timebaseSeconds; t++) {
        const tx = AXIS_LEFT + plotW - (plotW / timebaseSeconds) * t;
        const label = t === 0 ? "0s" : `-${t}s`;

        // Tick mark
        oscCtx.strokeStyle = isLight ? "rgba(15,23,42,0.2)" : "rgba(255,255,255,0.1)";
        oscCtx.lineWidth = 1;
        oscCtx.beginPath();
        oscCtx.moveTo(tx, plotH);
        oscCtx.lineTo(tx, plotH + 4);
        oscCtx.stroke();

        oscCtx.fillStyle = axisTextColor;
        oscCtx.textAlign = t === 0 ? "right" : "center";
        oscCtx.fillText(label, tx, plotH + AXIS_BOTTOM / 2 + 2);
    }

    // ── µV scale label (rotated, on top-left) ────────────────────────────────
    oscCtx.save();
    oscCtx.translate(10, plotH / 2);
    oscCtx.rotate(-Math.PI / 2);
    oscCtx.font = "bold 9px 'JetBrains Mono', monospace";
    oscCtx.fillStyle = isLight ? "rgba(79,70,229,0.5)" : "rgba(129,140,248,0.4)";
    oscCtx.textAlign = "center";
    oscCtx.textBaseline = "middle";
    oscCtx.fillText("µV", 0, 0);
    oscCtx.restore();
}
