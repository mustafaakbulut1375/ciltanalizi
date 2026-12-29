// Akıllı API Yönlendirme: Canlı sunucuda kendi origin'ini kullanır, yerelde Spring Boot (8080) veya Python (8000)'e bağlanır
const IS_LOCAL_HOST = ["localhost", "127.0.0.1", ""].includes(window.location.hostname);
const SPRING_API_URL = (!IS_LOCAL_HOST || window.location.port === "8080")
    ? `${window.location.origin}/api/v1`
    : "http://localhost:8080/api/v1";
let API_BASE_URL = (!IS_LOCAL_HOST || window.location.port === "8080")
    ? SPRING_API_URL
    : "http://localhost:8000/api";
let springAvailable = !IS_LOCAL_HOST || window.location.port === "8080";

// Oturum & Uygulama Durumu
let authToken = localStorage.getItem("dermai_token") || null;
let currentUser = null;
let authRole = "PATIENT";
let authMode = "login";
let availableDoctors = [];
let patientHistoryCache = [];
let doctorPatientsCache = [];
let selectedDoctorPatientId = null;
let currentDetailRecord = null;
let detailReturnView = "history";
let detailShowingAnnotated = true;

// Analiz Ekranı Durumu
let selectedFile = null;
let originalImageBase64 = null;
let annotatedImageBase64 = null;
let isShowingAnnotated = true;

// DOM Elemanları — Analiz
const dropZone = document.getElementById("dropZone");
const dropZoneContent = document.getElementById("dropZoneContent");
const fileInput = document.getElementById("fileInput");
const imagePreview = document.getElementById("imagePreview");
const analyzeBtn = document.getElementById("analyzeBtn");
const resetBtn = document.getElementById("resetBtn");
const btnSpinner = document.getElementById("btnSpinner");
const apiStatusBadge = document.getElementById("apiStatusBadge");
const savedNotice = document.getElementById("savedNotice");
const guestHintBar = document.getElementById("guestHintBar");

const emptyState = document.getElementById("emptyState");
const resultsContent = document.getElementById("resultsContent");
const overallScore = document.getElementById("overallScore");
const statusEvaluation = document.getElementById("statusEvaluation");
const spotCount = document.getElementById("spotCount");
const spotSeverity = document.getElementById("spotSeverity");
const spotBar = document.getElementById("spotBar");
const wrinkleScore = document.getElementById("wrinkleScore");
const smoothnessScore = document.getElementById("smoothnessScore");
const wrinkleBar = document.getElementById("wrinkleBar");
const haralickContrast = document.getElementById("haralickContrast");
const haralickHomogeneity = document.getElementById("haralickHomogeneity");
const haralickEnergy = document.getElementById("haralickEnergy");
const faceCoverage = document.getElementById("faceCoverage");
const regionalSection = document.getElementById("regionalSection");
const regionalGrid = document.getElementById("regionalGrid");
const annotatedImage = document.getElementById("annotatedImage");
const toggleViewBtn = document.getElementById("toggleViewBtn");
const regionNotes = document.getElementById("regionNotes");

// DOM Elemanları — Navigasyon & Oturum
const navAnalyze = document.getElementById("navAnalyze");
const navHistory = document.getElementById("navHistory");
const navDoctor = document.getElementById("navDoctor");
const historyCountBadge = document.getElementById("historyCountBadge");
const openAuthBtn = document.getElementById("openAuthBtn");
const userPill = document.getElementById("userPill");
const userAvatar = document.getElementById("userAvatar");
const userNameDisplay = document.getElementById("userNameDisplay");
const userRoleSub = document.getElementById("userRoleSub");
const logoutBtn = document.getElementById("logoutBtn");

function authHeaders(extra = {}) {
    const h = { ...extra };
    if (authToken) {
        h["Authorization"] = `Bearer ${authToken}`;
    }
    return h;
}

function getInitials(name) {
    if (!name) return "?";
    return name.trim().split(/\s+/).slice(0, 2).map(p => p[0].toUpperCase()).join("");
}

function formatDate(isoStr) {
    if (!isoStr) return "-";
    try {
        const d = new Date(isoStr);
        return d.toLocaleString("tr-TR", {
            day: "2-digit", month: "long", year: "numeric",
            hour: "2-digit", minute: "2-digit"
        });
    } catch (_) {
        return isoStr;
    }
}

function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

// =========================================================
// 1. GÖRÜNÜM YÖNETİMİ
// =========================================================
function showView(viewName) {
    const map = {
        analyze: "viewAnalyze",
        auth: "viewAuth",
        history: "viewHistory",
        doctor: "viewDoctor",
        detail: "viewDetail"
    };
    Object.values(map).forEach(id => {
        const el = document.getElementById(id);
        if (el) el.style.display = "none";
    });
    const target = document.getElementById(map[viewName]);
    if (target) target.style.display = "block";

    document.querySelectorAll(".nav-tab").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.view === viewName);
    });

    if (viewName === "history" && currentUser) {
        loadPatientHistory();
        loadDoctorsList();
    } else if (viewName === "doctor" && currentUser && currentUser.role === "DOCTOR") {
        loadDoctorPatients();
    } else if (viewName === "auth") {
        loadDoctorsList();
    }
}

document.getElementById("logoHomeBtn").addEventListener("click", () => {
    if (currentUser && currentUser.role === "DOCTOR") {
        showView("doctor");
    } else {
        showView("analyze");
    }
});

navAnalyze.addEventListener("click", () => showView("analyze"));
navHistory.addEventListener("click", () => showView("history"));
navDoctor.addEventListener("click", () => showView("doctor"));
openAuthBtn.addEventListener("click", () => showView("auth"));
document.getElementById("heroLoginLink").addEventListener("click", () => showView("auth"));
document.getElementById("continueGuestBtn").addEventListener("click", () => showView("analyze"));
document.getElementById("historyNewAnalysisBtn").addEventListener("click", () => showView("analyze"));
document.getElementById("goToHistoryAfterSave").addEventListener("click", () => showView("history"));

// =========================================================
// 2. SAĞLIK & BAĞLANTI KONTROLÜ
// =========================================================
async function checkApiHealth() {
    try {
        const springRes = await fetch(`${SPRING_API_URL}/health`);
        if (springRes.ok) {
            API_BASE_URL = SPRING_API_URL;
            springAvailable = true;
            apiStatusBadge.textContent = IS_LOCAL_HOST
                ? "● Spring Boot + DB Bağlı (Port 8080)"
                : "● DermAI Sunucusu Aktif";
            apiStatusBadge.classList.add("connected");
            return;
        }
    } catch (_) {}

    springAvailable = false;
    if (IS_LOCAL_HOST) {
        try {
            const pythonRes = await fetch("http://localhost:8000/health");
            if (pythonRes.ok) {
                API_BASE_URL = "http://localhost:8000/api";
                apiStatusBadge.textContent = "● Python AI Motoru Bağlı (Port 8000)";
                apiStatusBadge.classList.add("connected");
                return;
            }
        } catch (_) {}
    }

    apiStatusBadge.textContent = "○ Sunucu Bekleniyor...";
    apiStatusBadge.classList.remove("connected");
}

// =========================================================
// 3. KİMLİK DOĞRULAMA (HASTA & DOKTOR)
// =========================================================
function updateAuthUI() {
    const authRolePatient = document.getElementById("authRolePatient");
    const authRoleDoctor = document.getElementById("authRoleDoctor");
    const authModeLogin = document.getElementById("authModeLogin");
    const authModeRegister = document.getElementById("authModeRegister");

    authRolePatient.classList.toggle("active", authRole === "PATIENT");
    authRoleDoctor.classList.toggle("active", authRole === "DOCTOR");
    authModeLogin.classList.toggle("active", authMode === "login");
    authModeRegister.classList.toggle("active", authMode === "register");

    document.getElementById("fullNameGroup").style.display = authMode === "register" ? "flex" : "none";
    document.getElementById("doctorSelectGroup").style.display = (authMode === "register" && authRole === "PATIENT") ? "flex" : "none";
    document.getElementById("specialtyGroup").style.display = (authMode === "register" && authRole === "DOCTOR") ? "flex" : "none";
    document.getElementById("sendCodeBtn").style.display = authMode === "register" ? "inline-flex" : "none";
    document.getElementById("verificationCodeGroup").style.display = authMode === "register" ? "flex" : "none";

    const roleText = authRole === "DOCTOR" ? "Doktor" : "Hasta";
    document.getElementById("authSubmitBtn").textContent = authMode === "login"
        ? `${roleText} Olarak Giriş Yap →`
        : `${roleText} Hesabı Oluştur →`;
}

let codeCooldownTimer = null;
document.getElementById("sendCodeBtn").addEventListener("click", async () => {
    showAuthError(null);
    const email = document.getElementById("authEmail").value.trim();
    const btn = document.getElementById("sendCodeBtn");
    const statusBox = document.getElementById("codeStatusMsg");

    if (!email || !email.includes("@")) {
        showAuthError("Doğrulama kodu göndermek için önce geçerli bir e-posta adresi giriniz.");
        return;
    }

    btn.disabled = true;
    btn.textContent = "Gönderiliyor...";
    statusBox.style.display = "none";

    try {
        const res = await fetch(`${SPRING_API_URL}/auth/send-verification-code`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email })
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Doğrulama kodu gönderilemedi.");
        }

        statusBox.classList.toggle("dev-mode", data.deliveryMode === "DEV_FALLBACK");
        if (data.deliveryMode === "DEV_FALLBACK" && data.devCode) {
            statusBox.innerHTML = `⚠️ ${escapeHtml(data.message)}<br>Test Kodu: <strong>${escapeHtml(data.devCode)}</strong>`;
        } else {
            statusBox.textContent = `✅ ${data.message}`;
        }
        statusBox.style.display = "block";

        // 60 saniye tekrar gönderme sayacı
        let seconds = 60;
        btn.textContent = `Tekrar (${seconds}s)`;
        clearInterval(codeCooldownTimer);
        codeCooldownTimer = setInterval(() => {
            seconds--;
            if (seconds <= 0) {
                clearInterval(codeCooldownTimer);
                btn.disabled = false;
                btn.textContent = "Tekrar Gönder";
            } else {
                btn.textContent = `Tekrar (${seconds}s)`;
            }
        }, 1000);
    } catch (err) {
        btn.disabled = false;
        btn.textContent = "Kod Gönder";
        showAuthError(err.message || "Kod gönderilirken sunucu hatası oluştu.");
    }
});

document.getElementById("authRolePatient").addEventListener("click", () => { authRole = "PATIENT"; updateAuthUI(); });
document.getElementById("authRoleDoctor").addEventListener("click", () => { authRole = "DOCTOR"; updateAuthUI(); });
document.getElementById("authModeLogin").addEventListener("click", () => { authMode = "login"; updateAuthUI(); });
document.getElementById("authModeRegister").addEventListener("click", () => { authMode = "register"; updateAuthUI(); });

function showAuthError(msg) {
    const box = document.getElementById("authErrorBox");
    if (!msg) {
        box.style.display = "none";
        return;
    }
    box.textContent = msg;
    box.style.display = "block";
}

async function loadDoctorsList() {
    try {
        const res = await fetch(`${SPRING_API_URL}/auth/doctors`);
        if (!res.ok) return;
        availableDoctors = await res.json();

        const optionsHtml = `<option value="">Doktor Seçiniz (İsteğe bağlı)</option>` +
            availableDoctors.map(d =>
                `<option value="${escapeHtml(d.doctorCode)}">${escapeHtml(d.fullName)} — ${escapeHtml(d.specialty || "Dermatoloji")} (${escapeHtml(d.doctorCode)})</option>`
            ).join("");

        document.getElementById("authDoctorSelect").innerHTML = optionsHtml;
        document.getElementById("profileDoctorSelect").innerHTML = optionsHtml;
    } catch (_) {}
}

document.getElementById("authDoctorSelect").addEventListener("change", (e) => {
    if (e.target.value) {
        document.getElementById("authDoctorCodeInput").value = e.target.value;
    }
});

document.getElementById("profileDoctorSelect").addEventListener("change", (e) => {
    if (e.target.value) {
        document.getElementById("profileDoctorCode").value = e.target.value;
    }
});

document.getElementById("authForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    showAuthError(null);

    const email = document.getElementById("authEmail").value.trim();
    const password = document.getElementById("authPassword").value;

    try {
        let res;
        if (authMode === "register") {
            const fullName = document.getElementById("authFullName").value.trim();
            const specialty = document.getElementById("authSpecialty").value.trim();
            const doctorCode = document.getElementById("authDoctorCodeInput").value.trim()
                || document.getElementById("authDoctorSelect").value;
            const verificationCode = document.getElementById("authVerificationCode").value.trim();

            res = await fetch(`${SPRING_API_URL}/auth/register`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    fullName, email, password, role: authRole, specialty, doctorCode, verificationCode
                })
            });
        } else {
            res = await fetch(`${SPRING_API_URL}/auth/login`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ email, password })
            });
        }

        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "İşlem başarısız.");
        }

        authToken = data.token;
        localStorage.setItem("dermai_token", authToken);
        currentUser = data.user;
        renderSessionState();

        if (currentUser.role === "DOCTOR") {
            showView("doctor");
        } else {
            showView("history");
        }
    } catch (err) {
        showAuthError(err.message || "Spring Boot sunucusuna (Port 8080) bağlanılamadı.");
    }
});

logoutBtn.addEventListener("click", async () => {
    try {
        await fetch(`${SPRING_API_URL}/auth/logout`, {
            method: "POST",
            headers: authHeaders()
        });
    } catch (_) {}
    authToken = null;
    currentUser = null;
    localStorage.removeItem("dermai_token");
    renderSessionState();
    showView("analyze");
});

// Hesap Silme Modalı (Hem Hasta Hem Doktor)
const deleteAccountModal = document.getElementById("deleteAccountModal");
const deleteAccountWarning = document.getElementById("deleteAccountWarning");
const deleteAccountError = document.getElementById("deleteAccountError");
const deleteAccountPassword = document.getElementById("deleteAccountPassword");

function openDeleteAccountModal() {
    if (!currentUser) return;
    deleteAccountError.style.display = "none";
    deleteAccountPassword.value = "";
    deleteAccountWarning.textContent = currentUser.role === "DOCTOR"
        ? "Doktor hesabınız kalıcı olarak silinecektir. Size bağlı hastaların hesapları silinmez ancak doktor eşleştirmeleri kaldırılır."
        : "Hasta hesabınız, tüm geçmiş cilt analizleriniz ve yüklediğiniz fotoğraflar kalıcı olarak silinecektir. Bu işlem geri alınamaz.";
    deleteAccountModal.style.display = "flex";
    deleteAccountPassword.focus();
}

document.getElementById("patientDeleteAccountBtn").addEventListener("click", openDeleteAccountModal);
document.getElementById("doctorDeleteAccountBtn").addEventListener("click", openDeleteAccountModal);
document.getElementById("cancelDeleteAccountBtn").addEventListener("click", () => {
    deleteAccountModal.style.display = "none";
});
deleteAccountModal.addEventListener("click", (e) => {
    if (e.target === deleteAccountModal) deleteAccountModal.style.display = "none";
});

document.getElementById("confirmDeleteAccountBtn").addEventListener("click", async () => {
    deleteAccountError.style.display = "none";
    const password = deleteAccountPassword.value;
    if (!password) {
        deleteAccountError.textContent = "Lütfen mevcut şifrenizi giriniz.";
        deleteAccountError.style.display = "block";
        return;
    }

    try {
        const res = await fetch(`${SPRING_API_URL}/auth/delete-account`, {
            method: "POST",
            headers: authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ password })
        });
        const rawText = await res.text();
        let data = {};
        try { data = rawText ? JSON.parse(rawText) : {}; } catch (_) {}
        if (!res.ok) {
            throw new Error(data.error || `Hesap silinemedi (HTTP ${res.status}). Spring Boot sunucusunu yeniden başlattığınızdan emin olun.`);
        }

        deleteAccountModal.style.display = "none";
        authToken = null;
        currentUser = null;
        patientHistoryCache = [];
        doctorPatientsCache = [];
        localStorage.removeItem("dermai_token");
        renderSessionState();
        showView("analyze");
        alert("Hesabınız başarıyla silindi.");
    } catch (err) {
        deleteAccountError.textContent = err.message;
        deleteAccountError.style.display = "block";
    }
});

async function restoreSession() {
    if (!authToken) {
        renderSessionState();
        return;
    }
    try {
        const res = await fetch(`${SPRING_API_URL}/auth/me`, { headers: authHeaders() });
        if (res.ok) {
            currentUser = await res.json();
        } else {
            authToken = null;
            currentUser = null;
            localStorage.removeItem("dermai_token");
        }
    } catch (_) {
        currentUser = null;
    }
    renderSessionState();
}

function renderSessionState() {
    if (!currentUser) {
        openAuthBtn.style.display = "inline-flex";
        userPill.style.display = "none";
        navHistory.style.display = "none";
        navDoctor.style.display = "none";
        navAnalyze.style.display = "inline-flex";
        guestHintBar.style.display = "inline-block";
        return;
    }

    openAuthBtn.style.display = "none";
    userPill.style.display = "flex";
    guestHintBar.style.display = "none";
    userAvatar.textContent = getInitials(currentUser.fullName);
    userNameDisplay.textContent = currentUser.fullName;

    if (currentUser.role === "DOCTOR") {
        userRoleSub.textContent = `🩺 Doktor (${currentUser.doctorCode || ""})`;
        navDoctor.style.display = "inline-flex";
        navHistory.style.display = "none";
        navAnalyze.style.display = "inline-flex";
        document.getElementById("doctorMyCode").textContent = currentUser.doctorCode || "-";
    } else {
        userRoleSub.textContent = currentUser.assignedDoctor
            ? `Hasta • ${currentUser.assignedDoctor.fullName}`
            : "Hasta Hesabı";
        navHistory.style.display = "inline-flex";
        navDoctor.style.display = "none";
        navAnalyze.style.display = "inline-flex";
        renderAssignedDoctorBanner();
    }
}

function renderAssignedDoctorBanner() {
    const el = document.getElementById("assignedDoctorText");
    if (currentUser && currentUser.assignedDoctor) {
        const d = currentUser.assignedDoctor;
        el.innerHTML = `Bağlı Doktorunuz: <strong>${escapeHtml(d.fullName)}</strong> (${escapeHtml(d.specialty || "Dermatoloji")} • Kod: <strong>${escapeHtml(d.doctorCode)}</strong>)`;
        document.getElementById("profileDoctorCode").value = d.doctorCode || "";
    } else {
        el.textContent = "Henüz bir doktora bağlı değilsiniz. Verilerinizi doktorunuzla paylaşmak için doktorunuzu seçin veya kodunu girin.";
    }
}

document.getElementById("saveDoctorLinkBtn").addEventListener("click", async () => {
    const code = document.getElementById("profileDoctorCode").value.trim()
        || document.getElementById("profileDoctorSelect").value;
    try {
        const res = await fetch(`${SPRING_API_URL}/auth/assign-doctor`, {
            method: "PUT",
            headers: authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ doctorCode: code })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Doktor bağlanamadı.");
        currentUser = data;
        renderSessionState();
        alert(currentUser.assignedDoctor
            ? `Doktorunuz başarıyla bağlandı: ${currentUser.assignedDoctor.fullName}`
            : "Doktor bağlantısı kaldırıldı.");
    } catch (err) {
        alert(err.message);
    }
});

// =========================================================
// 4. HASTA GEÇMİŞ ANALİZLER PANELİ
// =========================================================
async function loadPatientHistory() {
    try {
        const res = await fetch(`${SPRING_API_URL}/history`, { headers: authHeaders() });
        if (!res.ok) return;
        patientHistoryCache = await res.json();
        historyCountBadge.textContent = patientHistoryCache.length;
        renderPatientHistoryView();
    } catch (_) {}
}

function renderPatientHistoryView() {
    const grid = document.getElementById("historyCardsGrid");
    const emptyEl = document.getElementById("historyEmptyState");
    const count = patientHistoryCache.length;

    document.getElementById("statTotalCount").textContent = count;

    if (count === 0) {
        document.getElementById("statLatestScore").textContent = "--";
        document.getElementById("statScoreTrend").textContent = "Henüz analiz yok";
        document.getElementById("statLatestFindings").textContent = "--";
        emptyEl.style.display = "block";
        grid.innerHTML = "";
        return;
    }

    emptyEl.style.display = "none";
    const latest = patientHistoryCache[0];
    document.getElementById("statLatestScore").textContent = `${Math.round(latest.overallScore)}/100`;

    if (count >= 2) {
        const diff = Math.round(latest.overallScore - patientHistoryCache[1].overallScore);
        document.getElementById("statScoreTrend").textContent = diff >= 0
            ? `▲ Önceki analize göre +${diff} puan`
            : `▼ Önceki analize göre ${diff} puan`;
    } else {
        document.getElementById("statScoreTrend").textContent = formatDate(latest.createdAt);
    }

    document.getElementById("statLatestFindings").innerHTML = `
        <span class="mini-badge">🔴 Egzema: <strong>${latest.eczemaRednessCount ?? 0}</strong></span>
        <span class="mini-badge">🟠 Akne: <strong>${latest.acneSpotsCount ?? 0}</strong></span>
        <span class="mini-badge">🟣 Ben: <strong>${latest.moleCount ?? 0}</strong></span>
    `;

    grid.innerHTML = patientHistoryCache.map(r => `
        <div class="history-card" data-record-id="${r.id}">
            <div class="thumb-pair">
                <div class="thumb-box">
                    ${r.originalImageBase64 ? `<img src="${r.originalImageBase64}" alt="Orijinal">` : `<div style="height:120px;display:flex;align-items:center;justify-content:center;color:#94a3b8;font-size:0.75rem;">Görsel Yok</div>`}
                    <span>Orijinal Fotoğraf</span>
                </div>
                <div class="thumb-box">
                    ${r.annotatedImageBase64 ? `<img src="${r.annotatedImageBase64}" alt="Analiz">` : `<div style="height:120px;display:flex;align-items:center;justify-content:center;color:#94a3b8;font-size:0.75rem;">Harita Yok</div>`}
                    <span style="color:var(--success);">Analiz Sonucu</span>
                </div>
            </div>
            <div class="history-card-top">
                <div>
                    <div class="history-date">${formatDate(r.createdAt)}</div>
                    <div class="history-file">${escapeHtml(r.originalFileName)}</div>
                </div>
                <span class="score-chip">${Math.round(r.overallScore)}/100</span>
            </div>
            <div class="stat-badges">
                <span class="mini-badge">🔴 Egzema: ${r.eczemaRednessCount ?? 0}</span>
                <span class="mini-badge">🟠 Akne: ${r.acneSpotsCount ?? 0}</span>
                <span class="mini-badge">🟣 Ben: ${r.moleCount ?? 0}</span>
                ${renderVerifyBadgeHtml(r.aiVerificationStatus)}
            </div>
        </div>
    `).join("");

    grid.querySelectorAll(".history-card").forEach(card => {
        card.addEventListener("click", () => {
            const id = Number(card.dataset.recordId);
            const rec = patientHistoryCache.find(x => x.id === id);
            if (rec) openDetailView(rec, "history");
        });
    });
}

// =========================================================
// 5. DOKTOR PANELİ (SADECE KENDİ HASTALARI)
// =========================================================
function getVerifyBadgeInfo(status) {
    switch (status) {
        case "APPROVED":
            return { text: "✅ Doktor Onaylı", cls: "verify-approved" };
        case "PARTIALLY_APPROVED":
            return { text: "✏️ Kısmen Doğru", cls: "verify-partial" };
        case "REJECTED":
            return { text: "❌ Reddedildi", cls: "verify-rejected" };
        default:
            return { text: "⏳ Onay Bekliyor", cls: "verify-pending" };
    }
}

function renderVerifyBadgeHtml(status) {
    const info = getVerifyBadgeInfo(status);
    return `<span class="verify-badge ${info.cls}">${info.text}</span>`;
}

async function loadDoctorStats() {
    try {
        const res = await fetch(`${SPRING_API_URL}/doctor/stats`, { headers: authHeaders() });
        if (!res.ok) return;
        const s = await res.json();
        document.getElementById("docStatTotal").textContent = s.totalAnalyses ?? 0;
        document.getElementById("docStatPending").textContent = s.pendingCount ?? 0;
        document.getElementById("docStatApproved").textContent = s.approvedCount ?? 0;
        document.getElementById("docStatPartial").textContent = s.partiallyApprovedCount ?? 0;
        document.getElementById("docStatRejected").textContent = s.rejectedCount ?? 0;
        document.getElementById("docStatAgreement").textContent = s.agreementRatePercent !== null && s.agreementRatePercent !== undefined
            ? `%${s.agreementRatePercent}`
            : "--";
    } catch (_) {}
}

async function loadDoctorPatients() {
    loadDoctorStats();
    try {
        const res = await fetch(`${SPRING_API_URL}/doctor/patients`, { headers: authHeaders() });
        if (!res.ok) return;
        doctorPatientsCache = await res.json();
        document.getElementById("doctorPatientCount").textContent = doctorPatientsCache.length;
        renderDoctorPatientsList();
    } catch (_) {}
}

document.getElementById("doctorPatientSearch").addEventListener("input", renderDoctorPatientsList);

function renderDoctorPatientsList() {
    const q = (document.getElementById("doctorPatientSearch").value || "").toLowerCase();
    const listEl = document.getElementById("doctorPatientList");
    const filtered = doctorPatientsCache.filter(p =>
        p.fullName.toLowerCase().includes(q) || p.email.toLowerCase().includes(q)
    );

    if (filtered.length === 0) {
        listEl.innerHTML = `<div class="empty-state" style="padding:1.5rem 0.5rem;"><p>Henüz kodunuzla bağlı hasta yok. Doktor kodunuzu (<strong>${escapeHtml(currentUser?.doctorCode || "")}</strong>) hastalarınızla paylaşın.</p></div>`;
        return;
    }

    listEl.innerHTML = filtered.map(p => `
        <div class="patient-item ${p.id === selectedDoctorPatientId ? "active" : ""}" data-patient-id="${p.id}">
            <div>
                <div style="font-weight:600;font-size:0.88rem;">${escapeHtml(p.fullName)}</div>
                <div style="font-size:0.75rem;color:var(--text-muted);">${p.analysisCount} analiz • ${escapeHtml(p.email)}</div>
            </div>
            <span class="score-chip">${p.latestScore !== null ? Math.round(p.latestScore) : "--"}</span>
        </div>
    `).join("");

    listEl.querySelectorAll(".patient-item").forEach(item => {
        item.addEventListener("click", () => {
            selectedDoctorPatientId = Number(item.dataset.patientId);
            renderDoctorPatientsList();
            loadDoctorPatientAnalyses(selectedDoctorPatientId);
        });
    });
}

async function loadDoctorPatientAnalyses(patientId) {
    const patient = doctorPatientsCache.find(p => p.id === patientId);
    if (!patient) return;

    document.getElementById("doctorNoPatientSelected").style.display = "none";
    document.getElementById("doctorPatientDetailPane").style.display = "block";
    document.getElementById("doctorSelectedPatientName").textContent = patient.fullName;
    document.getElementById("doctorSelectedPatientMeta").textContent = `${patient.email} • ${patient.analysisCount} kayıtlı analiz`;
    document.getElementById("doctorSelectedPatientScore").textContent = patient.latestScore !== null
        ? `Son Skor: ${Math.round(patient.latestScore)}/100`
        : "Analiz Yok";

    const listEl = document.getElementById("doctorPatientAnalysesList");
    listEl.innerHTML = `<p style="font-size:0.85rem;color:var(--text-muted);">Yükleniyor...</p>`;

    try {
        const res = await fetch(`${SPRING_API_URL}/doctor/patients/${patientId}/analyses`, { headers: authHeaders() });
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.error || "Veriler alınamadı.");
        }
        const records = await res.json();
        if (records.length === 0) {
            listEl.innerHTML = `<div class="empty-state"><p>Bu hastanın henüz kayıtlı bir cilt analizi yok.</p></div>`;
            return;
        }

        listEl.innerHTML = records.map(r => `
            <div class="doctor-analysis-row" data-rec-id="${r.id}">
                <div class="row-thumbs">
                    ${r.originalImageBase64 ? `<img src="${r.originalImageBase64}" alt="Orijinal">` : ""}
                    ${r.annotatedImageBase64 ? `<img src="${r.annotatedImageBase64}" alt="Analiz">` : ""}
                </div>
                <div class="row-info">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.3rem;flex-wrap:wrap;">
                        <strong style="font-size:0.86rem;">${formatDate(r.createdAt)}</strong>
                        <div style="display:flex;align-items:center;gap:0.4rem;">
                            ${renderVerifyBadgeHtml(r.aiVerificationStatus)}
                            <span class="score-chip">${Math.round(r.overallScore)}/100</span>
                        </div>
                    </div>
                    <div class="stat-badges" style="margin-top:0;margin-bottom:0.35rem;">
                        <span class="mini-badge">🔴 Egzema: ${r.eczemaRednessCount ?? 0}</span>
                        <span class="mini-badge">🟠 Akne: ${r.acneSpotsCount ?? 0}</span>
                        <span class="mini-badge">🟣 Ben: ${r.moleCount ?? 0}</span>
                        <span class="mini-badge">〰️ Kırışıklık: ${r.wrinkleScore ?? 0}</span>
                    </div>
                    <div style="font-size:0.78rem;color:var(--text-muted);">
                        🩺 Not: ${escapeHtml(r.doctorNote || "Henüz doktor notu eklenmemiş")}
                    </div>
                </div>
            </div>
        `).join("");

        listEl.querySelectorAll(".doctor-analysis-row").forEach(row => {
            row.addEventListener("click", () => {
                const id = Number(row.dataset.recId);
                const rec = records.find(x => x.id === id);
                if (rec) openDetailView(rec, "doctor");
            });
        });
    } catch (err) {
        listEl.innerHTML = `<div class="auth-error">${escapeHtml(err.message)}</div>`;
    }
}

// =========================================================
// 6. ANALİZ DETAY & GÖRSEL KARŞILAŞTIRMA
// =========================================================
let selectedVerifyDecision = "APPROVED";

function updateVerifyChoiceButtons() {
    const bApprove = document.getElementById("verifyBtnApprove");
    const bPartial = document.getElementById("verifyBtnPartial");
    const bReject = document.getElementById("verifyBtnReject");
    bApprove.classList.toggle("selected-approved", selectedVerifyDecision === "APPROVED");
    bPartial.classList.toggle("selected-partial", selectedVerifyDecision === "PARTIALLY_APPROVED");
    bReject.classList.toggle("selected-rejected", selectedVerifyDecision === "REJECTED");
}

document.querySelectorAll(".verify-choice-btn").forEach(btn => {
    btn.addEventListener("click", () => {
        selectedVerifyDecision = btn.dataset.status;
        updateVerifyChoiceButtons();
    });
});

function renderAiAndDoctorReports(record) {
    const aiTextEl = document.getElementById("detailAiReportText");
    const aiSourceBadge = document.getElementById("detailAiSourceBadge");
    const regenBtn = document.getElementById("regenerateAiReportBtn");
    const verifyBadge = document.getElementById("detailVerifyBadge");
    const verifiedMeta = document.getElementById("detailVerifiedMeta");
    const verifyControls = document.getElementById("doctorVerifyControls");

    aiTextEl.textContent = record.aiReport
        || "Bu kayıt için henüz AI ön raporu üretilmemiş. Doktor panelinden 'Yenile' butonuna basarak oluşturabilirsiniz.";

    aiSourceBadge.textContent = record.aiReportSource === "GEMINI_API"
        ? "✨ Gemini AI"
        : "⚙️ Hibrit AI Ön Raporu";

    const badgeInfo = getVerifyBadgeInfo(record.aiVerificationStatus);
    verifyBadge.textContent = badgeInfo.text;
    verifyBadge.className = `verify-badge ${badgeInfo.cls}`;

    if (record.verifiedByDoctorName && record.verifiedAt) {
        verifiedMeta.textContent = `${record.verifiedByDoctorName} • ${formatDate(record.verifiedAt)}`;
    } else {
        verifiedMeta.textContent = "Henüz doktor tarafından teyit edilmedi";
    }

    const isDoctor = currentUser && currentUser.role === "DOCTOR";
    regenBtn.style.display = isDoctor ? "inline-flex" : "none";
    verifyControls.style.display = isDoctor ? "block" : "none";

    if (isDoctor) {
        selectedVerifyDecision = (record.aiVerificationStatus && record.aiVerificationStatus !== "PENDING")
            ? record.aiVerificationStatus
            : "APPROVED";
        updateVerifyChoiceButtons();
    }
}

function openDetailView(record, returnView) {
    currentDetailRecord = record;
    detailReturnView = returnView;
    detailShowingAnnotated = true;

    document.getElementById("detailTitle").textContent = `${formatDate(record.createdAt)} Analizi`;
    document.getElementById("detailSubtitle").textContent = `${record.patientName ? "Hasta: " + record.patientName + " • " : ""}Dosya: ${record.originalFileName}`;
    document.getElementById("detailOriginalImg").src = record.originalImageBase64 || "";
    document.getElementById("detailAnnotatedImg").src = record.annotatedImageBase64 || "";
    updateDetailSingleImg();

    document.getElementById("detailScoreVal").textContent = Math.round(record.overallScore);
    document.getElementById("detailEvalText").textContent = record.statusEvaluation || "-";

    document.getElementById("detailMetricList").innerHTML = `
        <li><span>🔴 Egzema / Eritem Odağı</span><strong>${record.eczemaRednessCount ?? 0} adet</strong></li>
        <li><span>🟠 Akne / Sivilce Odağı</span><strong>${record.acneSpotsCount ?? 0} adet</strong></li>
        <li><span>🟣 Ben / Pigment Odağı</span><strong>${record.moleCount ?? 0} adet</strong></li>
        <li><span>〰️ Kırışıklık Skoru</span><strong>${record.wrinkleScore ?? 0} / 100</strong></li>
        <li><span>✨ Pürüzsüzlük</span><strong>%${record.smoothnessScore ?? 0}</strong></li>
        <li><span>📊 Toplam Tespit</span><strong>${record.detectedSpotsCount ?? 0} odak</strong></li>
    `;

    renderAiAndDoctorReports(record);

    const noteInput = document.getElementById("detailDoctorNoteInput");
    const noteActions = document.getElementById("detailDoctorNoteActions");
    const deleteBtn = document.getElementById("detailDeleteBtn");
    document.getElementById("detailNoteSavedMsg").style.display = "none";

    noteInput.value = record.doctorNote || "";
    if (currentUser && currentUser.role === "DOCTOR") {
        noteInput.disabled = false;
        noteActions.style.display = "flex";
        deleteBtn.style.display = "none";
    } else {
        noteInput.disabled = true;
        noteActions.style.display = "none";
        deleteBtn.style.display = "inline-flex";
    }

    setDetailCompareMode("side");
    showView("detail");
}

function setDetailCompareMode(mode) {
    const sideEl = document.getElementById("detailSideView");
    const singleEl = document.getElementById("detailSingleView");
    const bSide = document.getElementById("detailModeSide");
    const bSingle = document.getElementById("detailModeSingle");
    if (mode === "side") {
        sideEl.style.display = "grid";
        singleEl.style.display = "none";
        bSide.classList.add("active-mode");
        bSingle.classList.remove("active-mode");
    } else {
        sideEl.style.display = "none";
        singleEl.style.display = "block";
        bSingle.classList.add("active-mode");
        bSide.classList.remove("active-mode");
    }
}

function updateDetailSingleImg() {
    if (!currentDetailRecord) return;
    document.getElementById("detailSingleImg").src = detailShowingAnnotated
        ? (currentDetailRecord.annotatedImageBase64 || "")
        : (currentDetailRecord.originalImageBase64 || "");
    document.getElementById("detailSingleLabel").textContent = detailShowingAnnotated
        ? "🔬 AI İşaretli Analiz Sonucu"
        : "📸 Yüklenen Orijinal Fotoğraf";
}

document.getElementById("detailBackBtn").addEventListener("click", () => showView(detailReturnView));
document.getElementById("detailModeSide").addEventListener("click", () => setDetailCompareMode("side"));
document.getElementById("detailModeSingle").addEventListener("click", () => setDetailCompareMode("single"));
document.getElementById("detailSingleToggleBtn").addEventListener("click", () => {
    detailShowingAnnotated = !detailShowingAnnotated;
    updateDetailSingleImg();
});

document.getElementById("regenerateAiReportBtn").addEventListener("click", async () => {
    if (!currentDetailRecord) return;
    const btn = document.getElementById("regenerateAiReportBtn");
    btn.disabled = true;
    btn.textContent = "Üretiliyor...";
    try {
        const res = await fetch(`${SPRING_API_URL}/doctor/analyses/${currentDetailRecord.id}/generate-ai-report`, {
            method: "POST",
            headers: authHeaders()
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "AI raporu üretilemedi.");
        currentDetailRecord = data;
        renderAiAndDoctorReports(currentDetailRecord);
    } catch (err) {
        alert(err.message);
    } finally {
        btn.disabled = false;
        btn.textContent = "🔄 Yenile";
    }
});

document.getElementById("saveDoctorNoteBtn").addEventListener("click", async () => {
    if (!currentDetailRecord) return;
    const doctorReport = document.getElementById("detailDoctorNoteInput").value;
    try {
        const res = await fetch(`${SPRING_API_URL}/doctor/analyses/${currentDetailRecord.id}/verify`, {
            method: "PUT",
            headers: authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({
                status: selectedVerifyDecision,
                doctorReport
            })
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || "Doğrulama kaydedilemedi.");
        }
        currentDetailRecord = data;
        renderAiAndDoctorReports(currentDetailRecord);
        document.getElementById("detailNoteSavedMsg").style.display = "inline";
        loadDoctorStats();
    } catch (err) {
        alert(err.message);
    }
});

document.getElementById("detailDeleteBtn").addEventListener("click", async () => {
    if (!currentDetailRecord || !confirm("Bu analiz kaydını silmek istediğinize emin misiniz?")) return;
    try {
        const res = await fetch(`${SPRING_API_URL}/history/${currentDetailRecord.id}`, {
            method: "DELETE",
            headers: authHeaders()
        });
        if (!res.ok) throw new Error("Kayıt silinemedi.");
        showView("history");
    } catch (err) {
        alert(err.message);
    }
});

// =========================================================
// 7. DOSYA SEÇİMİ & ANALİZ AKIŞI (MEVCUT ÖZELLİKLER)
// =========================================================
dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleFileSelect(e.target.files[0]);
});
dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFileSelect(e.dataTransfer.files[0]);
});

function handleFileSelect(file) {
    if (!file.type.startsWith("image/")) {
        alert("Lütfen geçerli bir resim dosyası seçiniz.");
        return;
    }
    selectedFile = file;
    savedNotice.style.display = "none";

    const reader = new FileReader();
    reader.onload = (e) => {
        originalImageBase64 = e.target.result;
        imagePreview.src = originalImageBase64;
        imagePreview.style.display = "block";
        dropZoneContent.style.display = "none";
        analyzeBtn.disabled = false;
        resetBtn.style.display = "inline-flex";
    };
    reader.readAsDataURL(file);
}

resetBtn.addEventListener("click", () => {
    selectedFile = null;
    originalImageBase64 = null;
    annotatedImageBase64 = null;
    isShowingAnnotated = true;
    fileInput.value = "";
    imagePreview.src = "";
    imagePreview.style.display = "none";
    dropZoneContent.style.display = "block";
    analyzeBtn.disabled = true;
    resetBtn.style.display = "none";
    emptyState.style.display = "block";
    resultsContent.style.display = "none";
    savedNotice.style.display = "none";
});

if (toggleViewBtn) {
    toggleViewBtn.addEventListener("click", () => {
        if (!annotatedImageBase64 || !originalImageBase64) return;
        isShowingAnnotated = !isShowingAnnotated;
        if (isShowingAnnotated) {
            annotatedImage.src = annotatedImageBase64;
            toggleViewBtn.textContent = "🔄 Orijinal ile Karşılaştır";
        } else {
            annotatedImage.src = originalImageBase64;
            toggleViewBtn.textContent = "✨ Medikal Teşhis Katmanını Göster";
        }
    });
}

analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    analyzeBtn.disabled = true;
    btnSpinner.style.display = "inline-block";
    const btnText = analyzeBtn.querySelector(".btn-text");
    btnText.textContent = "YuNet + GLCM Analizi Yapılıyor...";
    savedNotice.style.display = "none";

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch(`${API_BASE_URL}/analyze`, {
            method: "POST",
            headers: authHeaders(),
            body: formData,
        });

        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.error || errData.detail || "Sunucu hatası oluştu.");
        }

        const data = await response.json();
        renderResults(data);

        if (currentUser && springAvailable && currentUser.role === "PATIENT") {
            savedNotice.style.display = "block";
            loadPatientHistory();
        }
    } catch (err) {
        alert(`Analiz başarısız: ${err.message}\nLütfen servislerin çalıştığından emin olunuz.`);
    } finally {
        analyzeBtn.disabled = false;
        btnSpinner.style.display = "none";
        btnText.textContent = "Yeniden Analiz Et";
    }
});

function renderResults(data) {
    emptyState.style.display = "none";
    resultsContent.style.display = "block";

    overallScore.textContent = data.overall_health_score;
    statusEvaluation.textContent = data.status_evaluation;

    const blemish = data.blemish_analysis;
    spotCount.textContent = blemish.detected_spots_count;

    let subText = `Şiddet: <strong>${blemish.blemish_severity_score}/100</strong>`;
    if (blemish.eczema_redness_count !== undefined) {
        const moleCount = (blemish.mole_count !== undefined && blemish.mole_count !== null)
            ? blemish.mole_count
            : Math.max(0, (blemish.detected_spots_count || 0) - (blemish.eczema_redness_count || 0) - (blemish.pigment_spots_count || 0));
        subText += `<br>🔴 Egzema/Eritem: <strong>${blemish.eczema_redness_count}</strong> | 🟠 Akne/Sivilce: <strong>${blemish.pigment_spots_count}</strong> | 🟣 Ben: <strong>${moleCount}</strong>`;
    }
    spotSeverity.innerHTML = subText;
    spotBar.style.width = `${Math.min(100, blemish.blemish_severity_score)}%`;

    const texture = data.texture_and_wrinkle_analysis;
    wrinkleScore.textContent = `${texture.wrinkle_score}`;
    smoothnessScore.textContent = `${texture.smoothness_score}%`;
    wrinkleBar.style.width = `${Math.min(100, texture.wrinkle_score)}%`;

    haralickContrast.textContent = texture.haralick_contrast;
    haralickHomogeneity.textContent = texture.haralick_homogeneity;
    haralickEnergy.textContent = texture.haralick_energy;

    if (faceCoverage) {
        const covVal = data.region_info ? data.region_info.face_coverage_percentage : null;
        if (covVal !== null && covVal !== undefined) {
            faceCoverage.textContent = `${covVal}%`;
            if (faceCoverage.parentElement) faceCoverage.parentElement.style.display = "";
        } else {
            if (faceCoverage.parentElement) faceCoverage.parentElement.style.display = "none";
        }
    }

    if (regionalSection && regionalGrid) {
        const regional = data.regional_analysis || {};
        const entries = Object.values(regional);
        regionalGrid.innerHTML = "";
        if (entries.length > 0) {
            entries.forEach((reg) => {
                const item = document.createElement("div");
                item.className = "regional-item";
                const statusText = reg.analyzed
                    ? `Sağlık: <strong>${reg.health_score}</strong> | Leke: <strong>${reg.spots_count}</strong> | Kırışıklık: <strong>${reg.wrinkle_score}</strong>`
                    : "Bölge tespit edilemedi";
                item.innerHTML = `<div class="regional-title">${escapeHtml(reg.label)}</div><div class="regional-stats">${statusText}</div>`;
                regionalGrid.appendChild(item);
            });
            regionalSection.style.display = "block";
        } else {
            regionalSection.style.display = "none";
        }
    }

    const notes = (data.region_info && data.region_info.notes) ? data.region_info.notes : [];
    if (regionNotes) {
        regionNotes.innerHTML = "";
        notes.forEach((n) => {
            const p = document.createElement("p");
            p.textContent = "ℹ️ " + n;
            regionNotes.appendChild(p);
        });
        regionNotes.style.display = notes.length ? "block" : "none";
    }

    annotatedImageBase64 = data.annotated_image_base64;
    isShowingAnnotated = true;
    annotatedImage.src = annotatedImageBase64;
    if (toggleViewBtn) {
        toggleViewBtn.textContent = "🔄 Orijinal ile Karşılaştır";
    }
}

// Başlangıç
updateAuthUI();
setInterval(checkApiHealth, 5000);
checkApiHealth().then(() => {
    restoreSession().then(() => {
        if (currentUser && currentUser.role === "PATIENT") {
            loadPatientHistory();
        }
    });
});
