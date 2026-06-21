// Russell's Circumplex Emotion Wheel Canvas Renderer
let wheelCanvas = null;
let wheelCtx = null;
let wheelW = 0;
let wheelH = 0;
let wheelCX = 0;
let wheelCY = 0;
let wheelRad = 0;

// Coordinate state variables (for smooth animation interpolation)
let targetValence = 0.5;
let targetArousal = 0.5;
let currentValence = 0.5;
let currentArousal = 0.5;

function initWheelRenderer(canvasId) {
    wheelCanvas = document.getElementById(canvasId);
    if (!wheelCanvas) return;
    
    wheelCtx = wheelCanvas.getContext("2d");
    wheelW = wheelCanvas.width;
    wheelH = wheelCanvas.height;
    wheelCX = wheelW / 2;
    wheelCY = wheelH / 2;
    wheelRad = wheelW / 2 - 15;
    
    // Start animation loop
    requestAnimationFrame(renderWheelLoop);
}

function updateWheelPosition(val, aro) {
    targetValence = val;
    targetArousal = aro;
}

function renderWheelLoop() {
    if (!wheelCtx) return;
    
    // Smoothly interpolate current coordinates towards target values (damped spring effect)
    currentValence += (targetValence - currentValence) * 0.03;
    currentArousal += (targetArousal - currentArousal) * 0.03;
    
    drawWheel();
    requestAnimationFrame(renderWheelLoop);
}

function getWheelColors() {
    // Beautiful HSL-derived translucent colors for active and inactive quadrants
    return {
        // Base muted quadrant colors
        q1: 'rgba(251, 191, 36, 0.08)',  // HAPPY (Amber)
        q2: 'rgba(248, 113, 113, 0.08)', // STRESSED (Coral)
        q3: 'rgba(96, 165, 250, 0.08)',  // SAD (Blue)
        q4: 'rgba(52, 211, 153, 0.08)',  // CALM (Green)
        // High-contrast active quadrant glows
        active: {
            q1: 'rgba(251, 191, 36, 0.45)',
            q2: 'rgba(248, 113, 113, 0.45)',
            q3: 'rgba(96, 165, 250, 0.45)',
            q4: 'rgba(52, 211, 153, 0.45)'
        }
    };
}

function drawWheel() {
    if (!wheelCtx) return;
    
    const colors = getWheelColors();
    const isHighA = currentArousal >= 0.5;
    const isPosV  = currentValence >= 0.5;
    
    // 1. Clear Canvas
    wheelCtx.clearRect(0, 0, wheelW, wheelH);
    
    // 2. Draw Quadrant 1 (HAPPY - Top Right: High Arousal, High Valence)
    wheelCtx.beginPath();
    wheelCtx.moveTo(wheelCX, wheelCY);
    wheelCtx.arc(wheelCX, wheelCY, wheelRad, -Math.PI / 2, 0);
    wheelCtx.fillStyle = (isHighA && isPosV) ? colors.active.q1 : colors.q1;
    wheelCtx.fill();
    
    // 3. Draw Quadrant 2 (STRESSED - Top Left: High Arousal, Low Valence)
    wheelCtx.beginPath();
    wheelCtx.moveTo(wheelCX, wheelCY);
    wheelCtx.arc(wheelCX, wheelCY, wheelRad, -Math.PI, -Math.PI / 2);
    wheelCtx.fillStyle = (isHighA && !isPosV) ? colors.active.q2 : colors.q2;
    wheelCtx.fill();
    
    // 4. Draw Quadrant 3 (SAD - Bottom Left: Low Arousal, Low Valence)
    wheelCtx.beginPath();
    wheelCtx.moveTo(wheelCX, wheelCY);
    wheelCtx.arc(wheelCX, wheelCY, wheelRad, Math.PI / 2, Math.PI);
    wheelCtx.fillStyle = (!isHighA && !isPosV) ? colors.active.q3 : colors.q3;
    wheelCtx.fill();
    
    // 5. Draw Quadrant 4 (CALM - Bottom Right: Low Arousal, High Valence)
    wheelCtx.beginPath();
    wheelCtx.moveTo(wheelCX, wheelCY);
    wheelCtx.arc(wheelCX, wheelCY, wheelRad, 0, Math.PI / 2);
    wheelCtx.fillStyle = (!isHighA && isPosV) ? colors.active.q4 : colors.q4;
    wheelCtx.fill();
    
    const isLightTheme = document.body.classList.contains("light-theme");
    
    // 6. Draw Outer Ring Border
    wheelCtx.strokeStyle = isLightTheme ? "rgba(15, 23, 42, 0.08)" : "rgba(255, 255, 255, 0.08)";
    wheelCtx.lineWidth = 2;
    wheelCtx.beginPath();
    wheelCtx.arc(wheelCX, wheelCY, wheelRad, 0, 2 * Math.PI);
    wheelCtx.stroke();
    
    // 7. Draw XY Cross-Axes
    wheelCtx.strokeStyle = isLightTheme ? "rgba(15, 23, 42, 0.04)" : "rgba(255, 255, 255, 0.04)";
    wheelCtx.lineWidth = 2;
    // X-Axis
    wheelCtx.beginPath();
    wheelCtx.moveTo(wheelCX - wheelRad, wheelCY);
    wheelCtx.lineTo(wheelCX + wheelRad, wheelCY);
    wheelCtx.stroke();
    // Y-Axis
    wheelCtx.beginPath();
    wheelCtx.moveTo(wheelCX, wheelCY - wheelRad);
    wheelCtx.lineTo(wheelCX, wheelCY + wheelRad);
    wheelCtx.stroke();
    
    // 8. Draw Quadrant Label Texts
    wheelCtx.font = "bold 13px 'Outfit', sans-serif";
    wheelCtx.textAlign = "center";
    wheelCtx.textBaseline = "middle";
    
    const baseTextColor = isLightTheme ? "rgba(15, 23, 42, 0.5)" : "rgba(255, 255, 255, 0.4)";
    
    wheelCtx.fillStyle = (isHighA && isPosV) ? "#fbbf24" : baseTextColor;
    wheelCtx.fillText("HAPPY", wheelCX + wheelRad / 2, wheelCY - wheelRad / 2);
    
    wheelCtx.fillStyle = (isHighA && !isPosV) ? "#f87171" : baseTextColor;
    wheelCtx.fillText("STRESSED", wheelCX - wheelRad / 2, wheelCY - wheelRad / 2);
    
    wheelCtx.fillStyle = (!isHighA && !isPosV) ? "#60a5fa" : baseTextColor;
    wheelCtx.fillText("SAD", wheelCX - wheelRad / 2, wheelCY + wheelRad / 2);
    
    wheelCtx.fillStyle = (!isHighA && isPosV) ? "#34d399" : baseTextColor;
    wheelCtx.fillText("CALM", wheelCX + wheelRad / 2, wheelCY + wheelRad / 2);
    
    // 9. Draw Axis helper labels
    wheelCtx.font = "bold 9px 'JetBrains Mono', monospace";
    wheelCtx.fillStyle = isLightTheme ? "rgba(15, 23, 42, 0.4)" : "rgba(255, 255, 255, 0.25)";
    wheelCtx.fillText("VALENCE (+)", wheelW - 55, wheelCY + 15);
    wheelCtx.fillText("AROUSAL (+)", wheelCX + 45, 18);
    
    // 10. Map valence->X, arousal->Y, clamp within unit circle range
    let relX = (currentValence - 0.5) * 2;
    let relY = (currentArousal - 0.5) * 2;
    const dist = Math.sqrt(relX * relX + relY * relY);
    if (dist > 1.0) {
        relX /= dist;
        relY /= dist;
    }
    const bx = wheelCX + relX * (wheelRad - 15);
    const by = wheelCY - relY * (wheelRad - 15); // Negated Y since HTML canvas Y is down
    
    // Draw Glow shadow
    wheelCtx.beginPath();
    wheelCtx.arc(bx, by, 16, 0, 2 * Math.PI);
    wheelCtx.fillStyle = "rgba(99, 102, 241, 0.25)";
    wheelCtx.fill();
    
    // Draw Orb core
    wheelCtx.beginPath();
    wheelCtx.arc(bx, by, 8, 0, 2 * Math.PI);
    wheelCtx.fillStyle = "#ffffff";
    wheelCtx.shadowBlur = 15;
    wheelCtx.shadowColor = "#6366f1";
    wheelCtx.fill();
    
    // Reset shadow parameters
    wheelCtx.shadowBlur = 0;
}
