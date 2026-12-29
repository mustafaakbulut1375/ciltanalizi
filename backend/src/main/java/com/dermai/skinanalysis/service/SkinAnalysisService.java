package com.dermai.skinanalysis.service;

import com.dermai.skinanalysis.dto.AuthDtos.AnalysisRecordDto;
import com.dermai.skinanalysis.dto.PythonAnalysisResponse;
import com.dermai.skinanalysis.exception.ApiException;
import com.dermai.skinanalysis.model.AnalysisRecord;
import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.repository.AnalysisRecordRepository;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.client.MultipartBodyBuilder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.util.MultiValueMap;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.WebClient;

import java.io.IOException;
import java.util.Base64;
import java.util.List;

@Service
@RequiredArgsConstructor
@Slf4j
public class SkinAnalysisService {

    private final WebClient webClient;
    private final AnalysisRecordRepository recordRepository;
    private final AiReportService aiReportService;

    /**
     * Kullanıcıdan gelen fotoğrafı doğrular, Python mikroservisine iletir,
     * analiz sonuçlarını + orijinal & işaretli görselleri veritabanına kaydeder.
     */
    @Transactional
    public PythonAnalysisResponse processAndSaveAnalysis(MultipartFile file, User currentUser) throws IOException {
        if (file.isEmpty()) {
            throw new IllegalArgumentException("Yüklenen dosya boş olamaz.");
        }

        String contentType = file.getContentType();
        if (contentType == null || !contentType.startsWith("image/")) {
            throw new IllegalArgumentException("Yalnızca görsel dosyaları (.jpg, .png) analiz edilebilir.");
        }

        byte[] fileBytes = file.getBytes();
        log.info("Fotoğraf alındı: '{}', Boyut: {} bytes, Kullanıcı: {}. Python servisine yönlendiriliyor...",
                file.getOriginalFilename(), fileBytes.length, currentUser != null ? currentUser.getEmail() : "Misafir");

        final String originalName = file.getOriginalFilename() != null ? file.getOriginalFilename() : "upload.jpg";

        MultipartBodyBuilder bodyBuilder = new MultipartBodyBuilder();
        ByteArrayResource fileResource = new ByteArrayResource(fileBytes) {
            @Override
            public String getFilename() {
                return originalName;
            }
        };
        bodyBuilder.part("file", fileResource).contentType(MediaType.parseMediaType(contentType));

        MultiValueMap<String, HttpEntity<?>> multipartBody = bodyBuilder.build();

        PythonAnalysisResponse aiResponse = webClient.post()
                .uri("/api/analyze")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(BodyInserters.fromMultipartData(multipartBody))
                .retrieve()
                .bodyToMono(PythonAnalysisResponse.class)
                .block();

        if (aiResponse == null) {
            throw new RuntimeException("Python yapay zeka servisinden yanıt alınamadı.");
        }

        String originalImageDataUrl = "data:" + contentType + ";base64," + Base64.getEncoder().encodeToString(fileBytes);

        PythonAnalysisResponse.BlemishDetails blemish = aiResponse.getBlemishAnalysis();
        PythonAnalysisResponse.TextureDetails texture = aiResponse.getTextureAndWrinkleAnalysis();

        Integer detectedSpots = blemish != null && blemish.getDetectedSpotsCount() != null ? blemish.getDetectedSpotsCount() : 0;
        Integer eczemaCount = blemish != null && blemish.getEczemaRednessCount() != null ? blemish.getEczemaRednessCount() : 0;
        Integer acneCount = blemish != null
                ? (blemish.getAcneSpotsCount() != null ? blemish.getAcneSpotsCount()
                : (blemish.getPigmentSpotsCount() != null ? blemish.getPigmentSpotsCount() : 0))
                : 0;
        Integer moleCount = blemish != null && blemish.getMoleCount() != null
                ? blemish.getMoleCount()
                : Math.max(0, detectedSpots - eczemaCount - acneCount);

        AnalysisRecord record = AnalysisRecord.builder()
                .user(currentUser)
                .originalFileName(originalName)
                .overallScore(aiResponse.getOverallHealthScore() != null ? aiResponse.getOverallHealthScore() : 0.0)
                .statusEvaluation(aiResponse.getStatusEvaluation())
                .detectedSpotsCount(detectedSpots)
                .eczemaRednessCount(eczemaCount)
                .acneSpotsCount(acneCount)
                .moleCount(moleCount)
                .blemishSeverityScore(blemish != null ? blemish.getBlemishSeverityScore() : 0.0)
                .wrinkleScore(texture != null ? texture.getWrinkleScore() : 0.0)
                .smoothnessScore(texture != null ? texture.getSmoothnessScore() : 0.0)
                .haralickContrast(texture != null ? texture.getHaralickContrast() : null)
                .haralickHomogeneity(texture != null ? texture.getHaralickHomogeneity() : null)
                .haralickEnergy(texture != null ? texture.getHaralickEnergy() : null)
                .originalImageBase64(originalImageDataUrl)
                .annotatedImageBase64(aiResponse.getAnnotatedImageBase64())
                .build();

        // Yapay Zeka (Gemini / Yerleşik Yedek) Klinik Ön Raporu üret
        AiReportService.GeneratedReport generatedReport = aiReportService.generateReport(record);
        record.setAiReport(generatedReport.text());
        record.setAiReportSource(generatedReport.source());

        recordRepository.save(record);
        log.info("Analiz başarıyla tamamlandı ve veritabanına kaydedildi. Kayıt ID: {}", record.getId());

        return aiResponse;
    }

    @Transactional(readOnly = true)
    public List<AnalysisRecordDto> getUserHistory(User user) {
        return recordRepository.findByUserIdOrderByCreatedAtDesc(user.getId())
                .stream()
                .map(AnalysisRecordDto::from)
                .toList();
    }

    @Transactional(readOnly = true)
    public AnalysisRecordDto getUserRecordDetail(User user, Long recordId) {
        AnalysisRecord record = recordRepository.findById(recordId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Analiz kaydı bulunamadı."));

        if (record.getUser() == null || !record.getUser().getId().equals(user.getId())) {
            throw new ApiException(HttpStatus.FORBIDDEN, "Bu analiz kaydını görüntüleme yetkiniz yok.");
        }
        return AnalysisRecordDto.from(record);
    }

    @Transactional
    public void deleteUserRecord(User user, Long recordId) {
        AnalysisRecord record = recordRepository.findById(recordId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Analiz kaydı bulunamadı."));

        if (record.getUser() == null || !record.getUser().getId().equals(user.getId())) {
            throw new ApiException(HttpStatus.FORBIDDEN, "Bu analiz kaydını silme yetkiniz yok.");
        }
        recordRepository.delete(record);
    }
}
