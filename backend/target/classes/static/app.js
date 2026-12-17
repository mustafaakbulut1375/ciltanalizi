// Akıllı API Yönlendirme: Spring Boot (8080) varsa oraya gider, yoksa doğrudan Python (8000)'e bağlanır
const API_HOST = window.location.hostname || "localhost";
let API_BASE_URL = window.location.port === "8080"
    ? `http://${API_HOST}:8080/api/v1`
    : `http://${API_HOST}:8000/api`;

let selectedFile = null;
let originalImageBase64 = null;
let annotatedImageBase64 = null;
let isShowingAnnotated = true;

// DOM Elemanları
const dropZone = document.getElementById("dropZone");
const dropZoneContent = document.getElementById("dropZoneContent");
const fileInput = document.getElementById("fileInput");
const imagePreview = document.getElementById("imagePreview");
const analyzeBtn = document.getElementById("analyzeBtn");
const resetBtn = document.getElementById("resetBtn");
const btnSpinner = document.getElementById("btnSpinner");
const apiStatusBadge = document.getElementById("apiStatusBadge");

// Sonuç Alanı DOM Elemanları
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

if (faceCoverage && faceCoverage.parentElement) {
    faceCoverage.parentElement.style.display = "none";
}

// 1. Akıllı Sağlık & Bağlantı Kontrolü
async function checkApiHealth() {
    try {
        const springRes = await fetch(`http://${API_HOST}:8080/api/v1/health`);
        if (springRes.ok) {
            API_BASE_URL = `http://${API_HOST}:8080/api/v1`;
            apiStatusBadge.textContent = "● Spring Boot + DB Bağlı (Port 8080)";
            apiStatusBadge.classList.add("connected");
            return;
        }
    } catch (_) {}

    try {
        const pythonRes = await fetch(`http://${API_HOST}:8000/health`);
        if (pythonRes.ok) {
            API_BASE_URL = `http://${API_HOST}:8000/api`;
            apiStatusBadge.textContent = "● Python AI Motoru Bağlı (Port 8000)";
            apiStatusBadge.classList.add("connected");
            return;
        }
    } catch (_) {}

    apiStatusBadge.textContent = "○ Sunucu Bekleniyor (Spring Boot / Python)...";
    apiStatusBadge.classList.remove("connected");
}

setInterval(checkApiHealth, 5000);
checkApiHealth();

// 2. Dosya Seçimi ve Sürükle-Bırak Olayları
dropZone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
        handleFileSelect(e.target.files[0]);
    }
});

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

function handleFileSelect(file) {
    if (!file.type.startsWith("image/")) {
        alert("Lütfen geçerli bir resim dosyası seçiniz.");
        return;
    }
    selectedFile = file;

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

// 3. Formu Sıfırlama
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
});

// 4. Görünüm Değiştirme (Toggle Orijinal / İşaretli)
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

// 5. Analiz İsteği Gönderme
analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    analyzeBtn.disabled = true;
    btnSpinner.style.display = "inline-block";
    const btnText = analyzeBtn.querySelector(".btn-text");
    btnText.textContent = "YuNet + GLCM Analizi Yapılıyor...";

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch(`${API_BASE_URL}/analyze`, {
            method: "POST",
            body: formData,
        });

        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.error || errData.detail || "Sunucu hatası oluştu.");
        }

        const data = await response.json();
        renderResults(data);

    } catch (err) {
        alert(`Analiz başarısız: ${err.message}\nLütfen servislerin çalıştığından emin olunuz.`);
    } finally {
        analyzeBtn.disabled = false;
        btnSpinner.style.display = "none";
        btnText.textContent = "Yeniden Analiz Et";
    }
});

// 6. Sonuçları Ekrana Yazdırma
function renderResults(data) {
    emptyState.style.display = "none";
    resultsContent.style.display = "block";

    // Genel Puan ve Yorum
    overallScore.textContent = data.overall_health_score;
    statusEvaluation.textContent = data.status_evaluation;

    // Sivilce & Egzama Metrikleri
    const blemish = data.blemish_analysis;
    spotCount.textContent = blemish.detected_spots_count;

    const acneCount = blemish.acne_spots_count ?? blemish.pigment_spots_count ?? 0;
    let subText = `Şiddet: <strong>${blemish.blemish_severity_score}/100</strong>`;
    if (blemish.eczema_redness_count !== undefined) {
        subText += `<br>🔴 Egzema/Eritem: <strong>${blemish.eczema_redness_count}</strong> | 🟠 Sivilce / Akne: <strong>${acneCount}</strong>`;
    }
    spotSeverity.innerHTML = subText;
    spotBar.style.width = `${Math.min(100, blemish.blemish_severity_score)}%`;

    // Kırışıklık Metrikleri
    const texture = data.texture_and_wrinkle_analysis;
    wrinkleScore.textContent = `${texture.wrinkle_score}`;
    smoothnessScore.textContent = `${texture.smoothness_score}%`;
    wrinkleBar.style.width = `${Math.min(100, texture.wrinkle_score)}%`;

    // Haralick Doku Değerleri (Akademik Rapor Metrikleri)
    haralickContrast.textContent = texture.haralick_contrast;
    haralickHomogeneity.textContent = texture.haralick_homogeneity;
    haralickEnergy.textContent = texture.haralick_energy;

    // Bölgesel Tam Yüz Analizi
    if (regionalSection && regionalGrid) {
        const regional = data.regional_analysis || {};
        const entries = Object.values(regional);
        regionalGrid.innerHTML = "";
        if (entries.length > 0) {
            entries.forEach((reg) => {
                const item = document.createElement("div");
                item.className = "regional-item";
                const statusText = reg.analyzed
                    ? `Sağlık: <strong>${reg.health_score}</strong> | Odak: <strong>${reg.spots_count}</strong> | Kırışıklık: <strong>${reg.wrinkle_score}</strong>`
                    : "Bölge tespit edilemedi";
                item.innerHTML = `<div class="regional-title">${reg.label}</div><div class="regional-stats">${statusText}</div>`;
                regionalGrid.appendChild(item);
            });
            regionalSection.style.display = "block";
        } else {
            regionalSection.style.display = "none";
        }
    }

    // Bölge notları (sakal tespiti, yüz bulunamadı vb.)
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

    // İşaretlenmiş Fotoğraf (Base64)
    annotatedImageBase64 = data.annotated_image_base64;
    isShowingAnnotated = true;
    annotatedImage.src = annotatedImageBase64;
    if (toggleViewBtn) {
        toggleViewBtn.textContent = "🔄 Orijinal ile Karşılaştır";
    }
}