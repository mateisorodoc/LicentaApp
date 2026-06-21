// Core UI state manager and API endpoints layer
const WS_URL = `ws://${window.location.hostname}:65432`;
const INFERENCE_STEP = 16;

let ws = null;
let activeSessionId = null;
let sessionDurationTimer = null;
let sessionStartTime = null;
let selectedHistorySessionId = null;

// Current Authenticated User Reference
let currentUser = null;

// Helper for authenticated HTTP REST API calls (injects Bearer token)
async function authFetch(url, options = {}) {
    if (!options.headers) {
        options.headers = {};
    }
    const user = localStorage.getItem("currentUser");
    if (user) {
        try {
            const parsed = JSON.parse(user);
            if (parsed.token) {
                options.headers["Authorization"] = `Bearer ${parsed.token}`;
            }
        } catch (e) {
            console.error("Failed to parse user from localStorage", e);
        }
    }
    return fetch(url, options);
}

// ─────────────────────────────────────────────────────────────────────────────
// AUTHENTICATION GUARDS
// ─────────────────────────────────────────────────────────────────────────────
function checkAuthGuard() {
    const rawUser = localStorage.getItem("currentUser");
    if (!rawUser) {
        // Redirect to login if unauthorized
        if (!window.location.pathname.includes("login.html")) {
            window.location.href = "login.html";
        }
        return;
    }
    
    currentUser = JSON.parse(rawUser);
    
    // Fill user info in header
    const nameLbl = document.getElementById("username-lbl");
    const avatarChar = document.getElementById("avatar-char");
    if (nameLbl) nameLbl.textContent = currentUser.username;
    if (avatarChar) avatarChar.textContent = currentUser.username.charAt(0).toUpperCase();
}

function logout() {
    localStorage.removeItem("currentUser");
    if (ws) {
        ws.close();
    }
    window.location.href = "login.html";
}

// ─────────────────────────────────────────────────────────────────────────────
// WEBSOCKET CONNECTION MANAGER
// ─────────────────────────────────────────────────────────────────────────────
let reconnectDelay = 1000;
let reconnectTimeout = null;

function connectSocket() {
    if (reconnectTimeout) {
        clearTimeout(reconnectTimeout);
        reconnectTimeout = null;
    }
    try {
        ws = new WebSocket(WS_URL);
    } catch(e) {
        scheduleReconnect();
        return;
    }
    
    ws.binaryType = "arraybuffer"; // Set to receive binary signal data
    
    ws.onopen = () => {
        reconnectDelay = 1000; // Reset backoff on success
        updateSocketStatus("connected");
        showToast("Connected to Hypercortex server", "success");

        // Identify and authenticate UI connection
        if (currentUser && currentUser.token) {
            ws.send(JSON.stringify({
                type: "ui_identify",
                user_id: currentUser.id,
                token: currentUser.token
            }));
        }
    };
    
    ws.onclose = () => {
        updateSocketStatus("disconnected");
        scheduleReconnect();
    };
    
    ws.onerror = () => {
        updateSocketStatus("disconnected");
    };
    
    ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
            // High-speed binary path: feed signal directly to oscilloscope
            if (typeof feedOscilloscopeData === "function") {
                feedOscilloscopeData(event.data);
            }
        } else {
            try {
                const msg = JSON.parse(event.data);
                handleSocketMessage(msg);
            } catch(e) {
                console.error("WS parse error:", e);
            }
        }
    };
}

function scheduleReconnect() {
    if (reconnectTimeout) return;
    reconnectTimeout = setTimeout(() => {
        reconnectTimeout = null;
        connectSocket();
    }, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 30000); // Exponential backoff capped at 30s
}

function updateSocketStatus(status) {
    const badge = document.getElementById("connection-status");
    const txt = document.getElementById("status-txt");
    if (!badge) return;
    
    badge.className = `status-badge ${status}`;
    txt.textContent = status.toUpperCase();
    
    // Enable/disable actions
    const btnStartCalib = document.getElementById("btn-start-calib");
    const btnStreamToggle = document.getElementById("btn-stream-toggle");
    
    if (status === "connected") {
        if (btnStartCalib) {
            btnStartCalib.disabled = false;
            const hint = document.getElementById("calib-setup-hint");
            if (hint) hint.style.display = "none";
        }
        if (btnStreamToggle) btnStreamToggle.disabled = false;
    } else {
        if (btnStartCalib) btnStartCalib.disabled = true;
        if (btnStreamToggle) btnStreamToggle.disabled = true;
    }
}

function handleSocketMessage(msg) {
    // 1. Predictions Broadcast
    if (msg.type === "prediction") {
        // Update 2D circumplex wheel coordinates
        if (typeof updateWheelPosition === "function") {
            updateWheelPosition(msg.valence, msg.arousal);
        }
        
        // Update indicators
        const valenceVal = document.getElementById("valence-val");
        const arousalVal = document.getElementById("arousal-val");
        const valenceFill = document.getElementById("valence-fill");
        const arousalFill = document.getElementById("arousal-fill");
        const emoLbl = document.getElementById("emotion-label-display");
        
        if (valenceVal) valenceVal.textContent = msg.valence.toFixed(2);
        if (arousalVal) arousalVal.textContent = msg.arousal.toFixed(2);
        
        if (valenceFill) {
            valenceFill.style.width = `${msg.valence * 100}%`;
            valenceFill.style.backgroundColor = msg.valence >= 0.5 ? "var(--calm)" : "var(--sad)";
        }
        if (arousalFill) {
            arousalFill.style.width = `${msg.arousal * 100}%`;
            arousalFill.style.backgroundColor = msg.arousal >= 0.5 ? "var(--stressed)" : "var(--happy)";
        }
        
        if (emoLbl) {
            emoLbl.textContent = msg.emotion;
            emoLbl.className = `emotion-card-display ${msg.emotion}`;
        }
    }
    
    // 2. Calibration phase instructions and timers
    else if (msg.type === "calib_phase") {
        const setupState = document.getElementById("calib-setup-state");
        const activeState = document.getElementById("calib-active-state");
        if (setupState) setupState.style.display = "none";
        if (activeState) activeState.style.display = "block";
        
        const stepLbl = document.getElementById("calib-step-lbl");
        const phaseLbl = document.getElementById("calib-phase-lbl");
        const instructionLbl = document.getElementById("calib-instruction-lbl");
        const countdownVal = document.getElementById("calib-countdown-val");
        const timerRing = document.getElementById("timer-ring-fill");
        
        if (stepLbl) stepLbl.textContent = `Step ${msg.step} of ${msg.total_steps}`;
        if (phaseLbl) {
            phaseLbl.textContent = msg.phase.toUpperCase();
            phaseLbl.className = `calibration-phase-title ${msg.phase}`;
        }
        
        // If headset disconnected, style instruction as warning
        if (instructionLbl) {
            instructionLbl.textContent = msg.description;
            if (msg.warning === "no_data") {
                instructionLbl.style.color = "var(--stressed)";
                instructionLbl.style.fontWeight = "600";
            } else {
                instructionLbl.style.color = "";
                instructionLbl.style.fontWeight = "";
            }
        }
        if (countdownVal) countdownVal.textContent = Math.ceil(msg.remaining);
        
        // Update SVG timer ring circle offset (r=70 -> perimeter = 440)
        if (timerRing) {
            if (msg.warning === "no_data") {
                // Freeze ring animation with a pulsing orange color to indicate paused
                timerRing.style.stroke = "var(--stressed)";
            } else {
                const offset = 440 - (440 * msg.remaining) / msg.duration;
                timerRing.style.strokeDashoffset = offset;
                // Color code ring based on phase
                if (msg.phase === "calm") timerRing.style.stroke = "var(--calm)";
                else if (msg.phase === "happy") timerRing.style.stroke = "var(--happy)";
                else if (msg.phase === "sad") timerRing.style.stroke = "var(--sad)";
                else if (msg.phase === "stressed") timerRing.style.stroke = "var(--stressed)";
            }
        }
    }
    
    // 3. Calibration Done
    else if (msg.type === "calib_done") {
        showToast("Calibration successfully complete!", "success");
        setTimeout(() => {
            window.location.href = "predictions.html";
        }, 1500);
    }
    
    // 3b. Calibration Error
    else if (msg.type === "calib_error") {
        showToast(`Calibration failed: ${msg.error || "Unknown error"}`, "error");
        const setupState = document.getElementById("calib-setup-state");
        const activeState = document.getElementById("calib-active-state");
        if (setupState) setupState.style.display = "block";
        if (activeState) activeState.style.display = "none";
    }
    
    // 3c. Streamer Warning
    else if (msg.type === "streamer_warning") {
        showToast(msg.message || "Streamer warning.", "error");
    }
    
    // 4. Calibration Reset
    else if (msg.type === "calib_reset") {
        showToast("Calibration scaler deleted.", "info");
        const setupState = document.getElementById("calib-setup-state");
        const activeState = document.getElementById("calib-active-state");
        if (setupState) setupState.style.display = "block";
        if (activeState) activeState.style.display = "none";
        
        const scalerStatus = document.getElementById("scaler-status-val");
        if (scalerStatus) scalerStatus.textContent = "Not Found";
    }
    
    // 5. Server state synchronization
    else if (msg.type === "state_sync") {
        const scalerStatus = document.getElementById("scaler-status-val");
        if (scalerStatus) scalerStatus.textContent = msg.has_scaler ? "Personalized" : "Not Found";
        
        const indicator = document.getElementById("live-indicator-lbl");
        const btnStreamToggle = document.getElementById("btn-stream-toggle");
        
        if (indicator) {
            if (msg.state === "streaming") {
                indicator.textContent = "Status: Live predictions active";
                indicator.className = "live-indicator active";
                if (btnStreamToggle) {
                    btnStreamToggle.textContent = "Pause Stream";
                    btnStreamToggle.className = "btn btn-secondary";
                }
            } else if (msg.state === "calibrating") {
                indicator.textContent = "Status: Calibrating...";
                indicator.className = "live-indicator calibrating";
            } else {
                indicator.textContent = "Status: System idle";
                indicator.className = "live-indicator";
                if (btnStreamToggle) {
                    btnStreamToggle.textContent = "Start Stream";
                    btnStreamToggle.className = "btn btn-success";
                }
            }
        }
        
        updateStreamerStatus(msg.streamer_connected, msg.is_simulator);
        if (msg.streamer_connected) {
            showToast("OpenBCI streamer source connected.", "info");
        }
    }
    
    // 6. Stop Stream callback
    else if (msg.type === "cmd_stop_stream") {
        clearInterval(sessionDurationTimer);
        const indicator = document.getElementById("live-indicator-lbl");
        const btnStreamToggle = document.getElementById("btn-stream-toggle");
        const btnStreamStop = document.getElementById("btn-stream-stop");
        
        if (indicator) {
            indicator.textContent = "Status: Stopped";
            indicator.className = "live-indicator";
        }
        if (btnStreamToggle) {
            btnStreamToggle.textContent = "Start Stream";
            btnStreamToggle.className = "btn btn-success";
        }
        if (btnStreamStop) btnStreamStop.disabled = true;
        
        showToast("Stream inference stopped.", "info");
    }
    

    
    // 7. Error messages
    else if (msg.type === "error") {
        showToast(msg.msg, "error");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// DASHBOARD VIEW & SESSION MANAGEMENT
// ─────────────────────────────────────────────────────────────────────────────
let isStreamingActive = false;

async function toggleStreaming() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    
    const sessionNameInput = document.getElementById("session-name");
    const sessionName = sessionNameInput ? sessionNameInput.value.trim() : "EEG Session";
    const btnStreamToggle = document.getElementById("btn-stream-toggle");
    const btnStreamStop = document.getElementById("btn-stream-stop");
    
    if (!isStreamingActive) {
        // 1. Start Session via REST API
        try {
            const res = await authFetch("/api/session/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ user_id: currentUser.id, name: sessionName })
            });
            if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
            const data = await res.json();
            
            if (data.success) {
                activeSessionId = data.session_id;
                isStreamingActive = true;
                
                // 2. Trigger WebSocket Stream start with token authorization
                ws.send(JSON.stringify({
                    type: "cmd_start_stream",
                    user_id: currentUser.id,
                    session_id: activeSessionId,
                    token: currentUser.token
                }));
                
                // 3. UI Updates
                if (btnStreamToggle) {
                    btnStreamToggle.textContent = "Pause Stream";
                    btnStreamToggle.className = "btn btn-secondary";
                }
                if (btnStreamStop) btnStreamStop.disabled = false;
                
                sessionStartTime = Date.now();
                clearInterval(sessionDurationTimer);
                sessionDurationTimer = setInterval(updateSessionDurationCounter, 1000);
                
                showToast("Inference session active", "success");
            } else {
                showToast(data.error || "Failed to start session.", "error");
            }
        } catch(err) {
            showToast("Database server connection error.", "error");
        }
    } else {
        // Pause/Resume toggling (locally pauses socket processing, runs stream)
        ws.send(JSON.stringify({ type: "cmd_pause_stream" }));
        isStreamingActive = false;
        if (btnStreamToggle) {
            btnStreamToggle.textContent = "Resume Stream";
            btnStreamToggle.className = "btn btn-success";
        }
    }
}

async function stopStreaming() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (!activeSessionId) return;
    
    try {
        const res = await authFetch("/api/session/stop", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: activeSessionId })
        });
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const data = await res.json();
        
        if (data.success) {
            ws.send(JSON.stringify({ type: "cmd_stop_stream" }));
            isStreamingActive = false;
            activeSessionId = null;
        }
    } catch(err) {
        showToast("Error stopping database session.", "error");
    }
}

function updateSessionDurationCounter() {
    if (!sessionStartTime) return;
    const diff = Math.floor((Date.now() - sessionStartTime) / 1000);
    
    const minutes = Math.floor(diff / 60);
    const seconds = String(diff % 60).padStart(2, '0');
    
    const indicator = document.getElementById("live-indicator-lbl");
    if (indicator && isStreamingActive) {
        indicator.textContent = `Status: Live predictions active (${minutes}:${seconds})`;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GUIDED CALIBRATION CONTROLS
// ─────────────────────────────────────────────────────────────────────────────
function startCalibration() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({
        type: "cmd_start_calibration",
        user_id: currentUser.id,
        token: currentUser.token
    }));
}

function resetUserCalibration() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify({
        type: "cmd_reset_calibration",
        user_id: currentUser.id,
        token: currentUser.token
    }));
}

// ─────────────────────────────────────────────────────────────────────────────
// TOAST ALERTS HELPER
// ─────────────────────────────────────────────────────────────────────────────
function showToast(message, type = "success") {
    const box = document.getElementById("toast-box");
    if (!box) return;
    
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    
    const icons = { success: "✓", error: "⚠", info: "ℹ" };
    toast.innerHTML = `<span style="font-size: 1.2rem;">${icons[type] || "•"}</span> <span>${message}</span>`;
    
    box.appendChild(toast);
    
    // Auto-fadeout after 4 seconds
    setTimeout(() => {
        toast.style.animation = "slide-up-in 0.3s ease reverse forwards";
        setTimeout(() => toast.remove(), 300);
    }, 3500);
}

// ─────────────────────────────────────────────────────────────────────────────
// SESSION HISTORY LOADER & CANVAS CHART GENERATORS
// ─────────────────────────────────────────────────────────────────────────────
async function loadHistoryList() {
    const scrollBox = document.getElementById("sessions-list-box");
    if (!scrollBox) return;
    
    try {
        const res = await authFetch(`/api/history?user_id=${currentUser.id}`);
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const sessions = await res.json();
        
        scrollBox.innerHTML = "";
        
        if (!sessions || sessions.length === 0) {
            scrollBox.innerHTML = `
                <div style="text-align: center; padding: 40px 0; color: var(--text-muted); font-size: 0.95rem;">
                    No past sessions found. Start streaming to save.
                </div>
            `;
            return;
        }
        
        sessions.forEach(s => {
            const dateStr = new Date(s.created_at).toLocaleDateString(undefined, {
                month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"
            });
            
            const row = document.createElement("div");
            row.className = "session-item-row";
            row.id = `session-row-${s.id}`;
            row.onclick = () => selectSession(s.id);
            
            row.innerHTML = `
                <div class="session-title">
                    <span>${s.name}</span>
                    <span class="stats-pill">#${s.id}</span>
                </div>
                <div class="session-date">${dateStr}</div>
                <div class="session-stats-brief">
                    <span>Logs: <strong style="color: var(--text-main);">${s.log_count}</strong></span>
                    <span>Avg V: <strong style="color: var(--sad);">${s.log_count > 0 && s.avg_valence != null ? s.avg_valence.toFixed(2) : "N/A"}</strong></span>
                    <span>Avg A: <strong style="color: var(--stressed);">${s.log_count > 0 && s.avg_arousal != null ? s.avg_arousal.toFixed(2) : "N/A"}</strong></span>
                </div>
            `;
            
            scrollBox.appendChild(row);
        });
    } catch(err) {
        scrollBox.innerHTML = `<div style="color: var(--danger); text-align: center; padding: 20px;">History load failed.</div>`;
    }
}

async function selectSession(sessionId) {
    selectedHistorySessionId = sessionId;
    // Highlight selected row
    document.querySelectorAll(".session-item-row").forEach(r => r.classList.remove("active"));
    const activeRow = document.getElementById(`session-row-${sessionId}`);
    if (activeRow) activeRow.classList.add("active");
    
    try {
        const res = await authFetch(`/api/session?session_id=${sessionId}`);
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const data = await res.json();
        
        if (data.session) {
            // Hide empty state and show report container
            document.getElementById("report-empty-lbl").style.display = "none";
            document.getElementById("report-details-container").style.display = "flex";
            
            // Set details
            document.getElementById("report-session-name").textContent = data.session.name;
            document.getElementById("report-session-id-lbl").textContent = `ID: #${data.session.id}`;
            
            const dateStr = new Date(data.session.created_at).toLocaleDateString(undefined, {
                weekday: "long", year: "numeric", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit"
            });
            document.getElementById("report-session-date").textContent = `Recorded on ${dateStr}`;
            
            // Stats Calculations
            const count = data.logs.length;
            document.getElementById("rep-stat-count").textContent = count;
            
            if (count > 0) {
                // Calculate durations (1 log ~ 128ms)
                const totalSeconds = Math.round(count * (INFERENCE_STEP / 125));
                const mins = Math.floor(totalSeconds / 60);
                const secs = String(totalSeconds % 60).padStart(2, '0');
                document.getElementById("rep-stat-duration").textContent = `${mins}:${secs}`;
                
                // Average values
                let sumVal = 0, sumAro = 0;
                let emotionsCount = { HAPPY: 0, CALM: 0, SAD: 0, STRESSED: 0 };
                
                data.logs.forEach(l => {
                    sumVal += l.valence;
                    sumAro += l.arousal;
                    emotionsCount[l.emotion] = (emotionsCount[l.emotion] || 0) + 1;
                });
                
                const avgVal = sumVal / count;
                const avgAro = sumAro / count;
                const vEl = document.getElementById("rep-stat-valence");
                const aEl = document.getElementById("rep-stat-arousal");
                if (vEl) vEl.textContent = avgVal.toFixed(2);
                if (aEl) aEl.textContent = avgAro.toFixed(2);
                
                // Determine Primary Emotion
                let primaryEmotion = "CALM";
                let maxCount = -1;
                for (let key in emotionsCount) {
                    if (emotionsCount[key] > maxCount) {
                        maxCount = emotionsCount[key];
                        primaryEmotion = key;
                    }
                }
                const emoBadge = document.getElementById("rep-stat-emotion");
                emoBadge.textContent = primaryEmotion;
                
                // Style badge
                const emoColors = { HAPPY: "var(--happy)", CALM: "var(--calm)", SAD: "var(--sad)", STRESSED: "var(--stressed)" };
                emoBadge.style.color = emoColors[primaryEmotion] || "var(--text-main)";
                
                // Render Timeline and Donut breakdown on canvas
                renderHistoryTimelineChart("timelineCanvas", data.logs);
                renderHistoryDonutChart("pieCanvas", emotionsCount, count);
                
            } else {
                document.getElementById("rep-stat-duration").textContent = "0:00";
                const vEl = document.getElementById("rep-stat-valence");
                const aEl = document.getElementById("rep-stat-arousal");
                if (vEl) vEl.textContent = "–";
                if (aEl) aEl.textContent = "–";
                document.getElementById("rep-stat-emotion").textContent = "N/A";
                // Clear canvases
                clearCanvas("timelineCanvas");
                clearCanvas("pieCanvas");
            }
        }
    } catch(err) {
        showToast("Error retrieving session details.", "error");
    }
}

function clearCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (canvas) {
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CUSTOM CANVAS HISTORICAL timeline LINE CHART DRAWER (No dependencies)
// ─────────────────────────────────────────────────────────────────────────────
function renderHistoryTimelineChart(canvasId, logs) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    
    // Set resolution dynamically
    canvas.width = canvas.clientWidth * 2;
    canvas.height = 320 * 2;
    canvas.style.height = "320px";
    
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    
    ctx.clearRect(0, 0, w, h);
    
    const isLightTheme = document.body.classList.contains("light-theme");
    ctx.fillStyle = isLightTheme ? "#ffffff" : "#090c15";
    ctx.fillRect(0, 0, w, h);
    
    const paddingLeft = 60;
    const paddingRight = 30;
    const paddingTop = 40;
    const paddingBottom = 40;
    
    const chartW = w - paddingLeft - paddingRight;
    const chartH = h - paddingTop - paddingBottom;
    
    // Draw Grid & Labels
    ctx.strokeStyle = isLightTheme ? "rgba(15, 23, 42, 0.05)" : "rgba(255, 255, 255, 0.03)";
    ctx.lineWidth = 2;
    ctx.font = "500 18px 'JetBrains Mono', monospace";
    ctx.fillStyle = isLightTheme ? "rgba(15, 23, 42, 0.4)" : "rgba(255,255,255,0.3)";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    
    // Horizontal grid lines (0.0, 0.25, 0.5, 0.75, 1.0)
    for (let i = 0; i <= 4; i++) {
        const yVal = i * 0.25;
        const cy = paddingTop + chartH - (chartH * yVal);
        
        ctx.beginPath();
        ctx.moveTo(paddingLeft, cy);
        ctx.lineTo(w - paddingRight, cy);
        ctx.stroke();
        
        ctx.fillText(yVal.toFixed(2), paddingLeft - 15, cy);
    }
    
    if (logs.length < 2) return;
    
    // Draw Valence & Arousal lines
    const drawLine = (dataKey, strokeColor, shadowColor) => {
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 4;
        ctx.beginPath();
        
        for (let i = 0; i < logs.length; i++) {
            const rx = paddingLeft + (chartW / (logs.length - 1)) * i;
            const ry = paddingTop + chartH - (chartH * logs[i][dataKey]);
            
            if (i === 0) ctx.moveTo(rx, ry);
            else ctx.lineTo(rx, ry);
        }
        
        ctx.shadowBlur = 10;
        ctx.shadowColor = shadowColor;
        ctx.stroke();
        ctx.shadowBlur = 0; // reset
    };
    
    drawLine("valence", "#3b82f6", "rgba(59, 130, 246, 0.4)");  // Sky Blue
    drawLine("arousal", "#ef4444", "rgba(239, 68, 68, 0.4)");  // Coral/Red
}

// ─────────────────────────────────────────────────────────────────────────────
// CUSTOM CANVAS HISTORICAL EMOTION DONUT CHART DRAWER (No dependencies)
// ─────────────────────────────────────────────────────────────────────────────
function renderHistoryDonutChart(canvasId, countMap, total) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    
    canvas.width = 220 * 2;
    canvas.height = 220 * 2;
    canvas.style.height = "220px";
    canvas.style.width = "220px";
    
    const ctx = canvas.getContext("2d");
    const cx = canvas.width / 2;
    const cy = canvas.height / 2;
    const rad = (canvas.width / 2) - 20;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    const emoColors = {
        HAPPY: "#fbbf24",
        CALM: "#34d399",
        SAD: "#60a5fa",
        STRESSED: "#f87171"
    };
    
    let currentAngle = -Math.PI / 2;
    
    for (let key in countMap) {
        const count = countMap[key];
        if (count === 0) continue;
        
        const percentage = count / total;
        const sliceAngle = percentage * 2 * Math.PI;
        
        // Draw Pie slice
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, rad, currentAngle, currentAngle + sliceAngle);
        ctx.fillStyle = emoColors[key] || "#ffffff";
        ctx.fill();
        
        currentAngle += sliceAngle;
    }
    
    // Draw Donut hole overlay (glass look)
    const isLightThemeDonut = document.body.classList.contains("light-theme");
    ctx.beginPath();
    ctx.arc(cx, cy, rad * 0.6, 0, 2 * Math.PI);
    ctx.fillStyle = isLightThemeDonut ? "#ffffff" : "#0d1324";
    ctx.fill();
}

// ─────────────────────────────────────────────────────────────────────────────
// THEME MANAGER
// ─────────────────────────────────────────────────────────────────────────────
function initTheme() {
    const theme = localStorage.getItem("appTheme") || "dark";
    if (theme === "light") {
        document.body.classList.add("light-theme");
    } else {
        document.body.classList.remove("light-theme");
    }
    updateThemeIcon(theme);
}

function toggleTheme() {
    const currentTheme = localStorage.getItem("appTheme") || "dark";
    const newTheme = currentTheme === "dark" ? "light" : "dark";
    localStorage.setItem("appTheme", newTheme);
    
    if (newTheme === "light") {
        document.body.classList.add("light-theme");
    } else {
        document.body.classList.remove("light-theme");
    }
    updateThemeIcon(newTheme);
}

function updateThemeIcon(theme) {
    const btnIcon = document.getElementById("theme-toggle-icon");
    if (btnIcon) {
        btnIcon.textContent = theme === "light" ? "☀️" : "🌙";
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// STREAMER CONNECTION STATUS
// ─────────────────────────────────────────────────────────────────────────────
function updateStreamerStatus(connected, isSimulator) {
    const badge = document.getElementById("streamer-status");
    const txt = document.getElementById("streamer-txt");
    if (!badge || !txt) return;
    
    if (connected) {
        badge.className = "status-badge connected";
        if (isSimulator) {
            txt.textContent = "SIMULATOR";
            badge.classList.add("simulator-mode");
        } else {
            txt.textContent = "REAL BOARD";
            badge.classList.remove("simulator-mode");
        }
    } else {
        badge.className = "status-badge disconnected";
        txt.textContent = "NO STREAMER";
        badge.classList.remove("simulator-mode");
    }
}

// Auto-initialize theme on load
if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initTheme);
} else {
    initTheme();
}

// ─────────────────────────────────────────────────────────────────────────────
// ACCOUNT & SESSION CRUD OPERATIONS
// ─────────────────────────────────────────────────────────────────────────────
async function promptRenameSession() {
    if (!selectedHistorySessionId) return;
    const currentName = document.getElementById("report-session-name").textContent;
    const newName = prompt("Enter new session name:", currentName);
    if (newName === null) return;
    const trimmed = newName.trim();
    if (!trimmed) {
        showToast("Session name cannot be empty.", "error");
        return;
    }
    try {
        const res = await authFetch("/api/session/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: selectedHistorySessionId, name: trimmed })
        });
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const data = await res.json();
        if (data.success) {
            showToast("Session renamed successfully.", "success");
            document.getElementById("report-session-name").textContent = trimmed;
            loadHistoryList().then(() => {
                const activeRow = document.getElementById(`session-row-${selectedHistorySessionId}`);
                if (activeRow) activeRow.classList.add("active");
            });
        } else {
            showToast(data.error || "Failed to rename session.", "error");
        }
    } catch(err) {
        showToast("Server communication error.", "error");
    }
}

async function confirmDeleteSession() {
    if (!selectedHistorySessionId) return;
    if (!confirm("Are you sure you want to delete this session? This action cannot be undone and will delete all prediction logs.")) {
        return;
    }
    try {
        const res = await authFetch("/api/session/delete", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: selectedHistorySessionId })
        });
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const data = await res.json();
        if (data.success) {
            showToast("Session deleted successfully.", "success");
            selectedHistorySessionId = null;
            document.getElementById("report-details-container").style.display = "none";
            document.getElementById("report-empty-lbl").style.display = "block";
            loadHistoryList();
        } else {
            showToast(data.error || "Failed to delete session.", "error");
        }
    } catch(err) {
        showToast("Server communication error.", "error");
    }
}

async function promptChangePassword() {
    if (!currentUser || !currentUser.id) return;
    const newPassword = prompt("Enter new password:");
    if (newPassword === null) return;
    if (newPassword.length < 4) {
        showToast("Password must be at least 4 characters long.", "error");
        return;
    }
    try {
        const res = await authFetch("/api/user/update", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ user_id: currentUser.id, new_password: newPassword })
        });
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const data = await res.json();
        if (data.success) {
            showToast("Password changed successfully.", "success");
        } else {
            showToast(data.error || "Failed to change password.", "error");
        }
    } catch(err) {
        showToast("Server communication error.", "error");
    }
}

async function confirmDeleteAccount() {
    if (!currentUser || !currentUser.id) return;
    const confirmation = confirm("CRITICAL: Are you sure you want to permanently delete your account? This will permanently delete your credentials, all calibration files, and all session history. This action is irreversible.");
    if (!confirmation) return;
    try {
        const res = await authFetch("/api/user/delete", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ user_id: currentUser.id })
        });
        if (!res.ok) throw new Error(`HTTP error! status: ${res.status}`);
        const data = await res.json();
        if (data.success) {
            showToast("Account deleted successfully.", "success");
            localStorage.removeItem("currentUser");
            if (ws) {
                ws.close();
            }
            setTimeout(() => {
                window.location.href = "login.html";
            }, 1500);
        } else {
            showToast(data.error || "Failed to delete account.", "error");
        }
    } catch(err) {
        showToast("Server communication error.", "error");
    }
}
