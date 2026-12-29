package com.dermai.skinanalysis.service;

import com.dermai.skinanalysis.model.AnalysisRecord;
import com.fasterxml.jackson.databind.JsonNode;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;

import java.time.Duration;
import java.util.*;

@Service
@Slf4j
public class AiReportService {

    private final WebClient geminiWebClient;

    @Value("${app.gemini.api-key:}")
    private String geminiApiKey;

    @Value("${app.gemini.model:gemini-2.5-flash}")
    private String geminiModel;

    public record GeneratedReport(String text, String source) {}

    public AiReportService() {
        this.geminiWebClient = WebClient.builder()
                .baseUrl("https://generativelanguage.googleapis.com")
                .build();
    }

    public GeneratedReport generateReport(AnalysisRecord record) {
        if (geminiApiKey != null && !geminiApiKey.isBlank()) {
            try {
                String geminiText = callGeminiApi(record);
                if (geminiText != null && !geminiText.isBlank()) {
                    return new GeneratedReport(geminiText.trim(), "GEMINI_API");
                }
            } catch (Exception ex) {
                log.warn("Gemini API çağrısı başarısız oldu, yerleşik ön rapor kullanılacak: {}", ex.getMessage());
            }
        }
        return new GeneratedReport(buildFallbackReport(record), "RULE_BASED_FALLBACK");
    }

    private String callGeminiApi(AnalysisRecord r) {
        String prompt = buildPrompt(r);

        List<Map<String, Object>> parts = new ArrayList<>();
        parts.add(Map.of("text", prompt));

        // İşaretli analiz görseli varsa multimodal olarak ekle
        String imgDataUrl = r.getAnnotatedImageBase64() != null ? r.getAnnotatedImageBase64() : r.getOriginalImageBase64();
        if (imgDataUrl != null && imgDataUrl.contains(",") && imgDataUrl.startsWith("data:image/")) {
            int commaIdx = imgDataUrl.indexOf(',');
            String meta = imgDataUrl.substring(5, commaIdx); // image/jpeg;base64
            String mimeType = meta.contains(";") ? meta.substring(0, meta.indexOf(';')) : "image/jpeg";
            String base64Payload = imgDataUrl.substring(commaIdx + 1);
            if (base64Payload.length() < 4_000_000) {
                parts.add(Map.of(
                        "inline_data", Map.of(
                                "mime_type", mimeType,
                                "data", base64Payload
                        )
                ));
            }
        }

        Map<String, Object> body = Map.of(
                "contents", List.of(Map.of("parts", parts)),
                "generationConfig", Map.of(
                        "temperature", 0.3,
                        "maxOutputTokens", 700
                )
        );

        JsonNode response = geminiWebClient.post()
                .uri(uriBuilder -> uriBuilder
                        .path("/v1beta/models/{model}:generateContent")
                        .queryParam("key", geminiApiKey.trim())
                        .build(geminiModel))
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(body)
                .retrieve()
                .bodyToMono(JsonNode.class)
                .timeout(Duration.ofSeconds(20))
                .block();

        if (response != null && response.has("candidates")) {
            JsonNode candidates = response.get("candidates");
            if (candidates.isArray() && !candidates.isEmpty()) {
                JsonNode textNode = candidates.get(0).path("content").path("parts").path(0).path("text");
                if (!textNode.isMissingNode()) {
                    return textNode.asText();
                }
            }
        }
        return null;
    }

    private String buildPrompt(AnalysisRecord r) {
        return String.format(Locale.US,
                """
                Sen dermatoloji alanında çalışan bir yapay zeka karar destek asistanısın.
                Aşağıdaki görüntü işleme (OpenCV + YuNet + GLCM + CNN) analiz sonuçlarına göre doktora yardımcı olacak kısa, net ve yapılandırılmış bir TÜRKÇE ön rapor oluştur.
                Kesin tıbbi teşhis koyma; bunun doktor teyidine sunulan bir ön değerlendirme olduğunu belirt.

                Analiz Verileri:
                - Genel Cilt Sağlık Puanı: %.1f / 100
                - Sistem Değerlendirmesi: %s
                - Toplam Tespit Edilen Odak: %d
                - Egzema / Eritem Odağı: %d
                - Akne / Sivilce Odağı: %d
                - Ben / Pigment Odağı: %d
                - Kırışıklık Skoru: %.1f / 100
                - Pürüzsüzlük: %% %.1f
                - Haralick GLCM (Kontrast: %s, Homojenlik: %s, Enerji: %s)

                Rapor Formatı (düz metin, başlıklı ve kısa maddeli):
                1. Genel Ön Değerlendirme
                2. Öne Çıkan Bulgular
                3. Doktor Doğrulama & Kontrol Noktaları
                4. Genel Bakım Önerisi
                """,
                r.getOverallScore() != null ? r.getOverallScore() : 0.0,
                r.getStatusEvaluation() != null ? r.getStatusEvaluation() : "-",
                r.getDetectedSpotsCount() != null ? r.getDetectedSpotsCount() : 0,
                r.getEczemaRednessCount() != null ? r.getEczemaRednessCount() : 0,
                r.getAcneSpotsCount() != null ? r.getAcneSpotsCount() : 0,
                r.getMoleCount() != null ? r.getMoleCount() : 0,
                r.getWrinkleScore() != null ? r.getWrinkleScore() : 0.0,
                r.getSmoothnessScore() != null ? r.getSmoothnessScore() : 0.0,
                r.getHaralickContrast() != null ? String.format(Locale.US, "%.2f", r.getHaralickContrast()) : "-",
                r.getHaralickHomogeneity() != null ? String.format(Locale.US, "%.3f", r.getHaralickHomogeneity()) : "-",
                r.getHaralickEnergy() != null ? String.format(Locale.US, "%.3f", r.getHaralickEnergy()) : "-"
        );
    }

    private String buildFallbackReport(AnalysisRecord r) {
        double score = r.getOverallScore() != null ? r.getOverallScore() : 0.0;
        int eczema = r.getEczemaRednessCount() != null ? r.getEczemaRednessCount() : 0;
        int acne = r.getAcneSpotsCount() != null ? r.getAcneSpotsCount() : 0;
        int mole = r.getMoleCount() != null ? r.getMoleCount() : 0;
        double wrinkle = r.getWrinkleScore() != null ? r.getWrinkleScore() : 0.0;
        double smoothness = r.getSmoothnessScore() != null ? r.getSmoothnessScore() : 0.0;

        String generalLevel = score >= 80
                ? "Genel cilt bariyeri ve homojenliği iyi düzeyde görünmektedir."
                : (score >= 60
                ? "Orta düzeyde cilt hassasiyeti/lezyon bulguları gözlenmiştir; doktor değerlendirmesi önerilir."
                : "Belirgin lezyon veya eritem yoğunluğu saptanmıştır; öncelikli dermatolojik değerlendirme önerilir.");

        StringBuilder findings = new StringBuilder();
        if (eczema > 0) {
            findings.append(String.format("• Egzema / Eritem: %d adet kızarıklık/enflamasyon odağı işaretlendi.\n", eczema));
        } else {
            findings.append("• Egzema / Eritem: Belirgin kızarıklık odağı saptanmadı.\n");
        }
        if (acne > 0) {
            findings.append(String.format("• Akne / Sivilce: %d adet lokal lezyon odağı tespit edildi.\n", acne));
        } else {
            findings.append("• Akne / Sivilce: Aktif akne odağı izlenmedi.\n");
        }
        if (mole > 0) {
            findings.append(String.format("• Ben / Pigment: %d adet koyu pigment/ben alanı işaretlendi.\n", mole));
        }
        findings.append(String.format(Locale.US, "• Doku & Kırışıklık (GLCM): Kırışıklık skoru %.1f/100, pürüzsüzlük %%%.1f.\n", wrinkle, smoothness));

        StringBuilder checkPoints = new StringBuilder();
        if (eczema >= 2) {
            checkPoints.append("• İşaretli kızarıklık bölgelerinin aydınlatma artefaktı mı yoksa gerçek eritem/egzema mı olduğu teyit edilmelidir.\n");
        }
        if (mole > 0) {
            checkPoints.append("• İşaretlenen pigment/ben odaklarının simetri ve sınır düzeni (ABCDE) klinik olarak gözden geçirilmelidir.\n");
        }
        if (checkPoints.isEmpty()) {
            checkPoints.append("• İşaretli haritadaki odakların klinik muayene ile tutarlılığı kontrol edilmelidir.\n");
        }

        return String.format(Locale.US,
                """
                1. Genel Ön Değerlendirme
                Cilt Sağlık Puanı: %.1f/100. %s

                2. Öne Çıkan Bulgular
                %s
                3. Doktor Doğrulama & Kontrol Noktaları
                %s
                4. Not
                Bu ön rapor yapay zeka karar destek çıktısıdır; kesin tıbbi teşhis yerine geçmez ve doktor teyidi gerektirir.
                """,
                score, generalLevel, findings.toString().trim(), checkPoints.toString().trim()
        );
    }
}
