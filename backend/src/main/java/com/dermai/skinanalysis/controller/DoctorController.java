package com.dermai.skinanalysis.controller;

import com.dermai.skinanalysis.dto.AuthDtos.*;
import com.dermai.skinanalysis.exception.ApiException;
import com.dermai.skinanalysis.model.AiVerificationStatus;
import com.dermai.skinanalysis.model.AnalysisRecord;
import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.repository.AnalysisRecordRepository;
import com.dermai.skinanalysis.repository.UserRepository;
import com.dermai.skinanalysis.service.AiReportService;
import com.dermai.skinanalysis.service.AuthService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;

import java.time.LocalDateTime;
import java.util.List;

@RestController
@RequestMapping("/api/v1/doctor")
@RequiredArgsConstructor
public class DoctorController {

    private final AuthService authService;
    private final UserRepository userRepository;
    private final AnalysisRecordRepository recordRepository;
    private final AiReportService aiReportService;

    /**
     * Sadece giriş yapan doktora bağlı hastaları listeler.
     */
    @GetMapping("/patients")
    @Transactional(readOnly = true)
    public ResponseEntity<List<PatientSummaryDto>> getMyPatients(
            @RequestHeader(value = "Authorization", required = false) String authHeader) {
        User doctor = authService.requireDoctor(authHeader);
        List<User> patients = userRepository.findByAssignedDoctorIdOrderByFullNameAsc(doctor.getId());

        List<PatientSummaryDto> result = patients.stream().map(patient -> {
            long count = recordRepository.countByUserId(patient.getId());
            AnalysisRecord latest = recordRepository.findFirstByUserIdOrderByCreatedAtDesc(patient.getId()).orElse(null);

            return PatientSummaryDto.builder()
                    .id(patient.getId())
                    .fullName(patient.getFullName())
                    .email(patient.getEmail())
                    .analysisCount(count)
                    .latestScore(latest != null ? latest.getOverallScore() : null)
                    .latestEczemaCount(latest != null ? latest.getEczemaRednessCount() : null)
                    .latestAcneCount(latest != null ? latest.getAcneSpotsCount() : null)
                    .latestMoleCount(latest != null ? latest.getMoleCount() : null)
                    .latestAnalysisAt(latest != null ? latest.getCreatedAt() : null)
                    .build();
        }).toList();

        return ResponseEntity.ok(result);
    }

    /**
     * Yalnızca doktorun kendi hastasına ait geçmiş analizleri döndürür.
     */
    @GetMapping("/patients/{patientId}/analyses")
    @Transactional(readOnly = true)
    public ResponseEntity<List<AnalysisRecordDto>> getPatientAnalyses(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long patientId) {
        User doctor = authService.requireDoctor(authHeader);
        User patient = userRepository.findById(patientId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Hasta bulunamadı."));

        verifyDoctorOwnsPatient(doctor, patient);

        List<AnalysisRecordDto> records = recordRepository.findByUserIdOrderByCreatedAtDesc(patient.getId())
                .stream()
                .map(AnalysisRecordDto::from)
                .toList();
        return ResponseEntity.ok(records);
    }

    /**
     * Doktorun kendi hastasına ait tek bir analizin detayını ve görsellerini döndürür.
     */
    @GetMapping("/analyses/{analysisId}")
    @Transactional(readOnly = true)
    public ResponseEntity<AnalysisRecordDto> getAnalysisDetail(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long analysisId) {
        User doctor = authService.requireDoctor(authHeader);
        AnalysisRecord record = recordRepository.findById(analysisId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Analiz kaydı bulunamadı."));

        verifyDoctorOwnsPatient(doctor, record.getUser());
        return ResponseEntity.ok(AnalysisRecordDto.from(record));
    }

    /**
     * Doktorun kendi hastasının analizine değerlendirme notu eklemesini sağlar.
     */
    @PutMapping("/analyses/{analysisId}/note")
    @Transactional
    public ResponseEntity<AnalysisRecordDto> updateDoctorNote(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long analysisId,
            @RequestBody DoctorNoteRequest request) {
        User doctor = authService.requireDoctor(authHeader);
        AnalysisRecord record = recordRepository.findById(analysisId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Analiz kaydı bulunamadı."));

        verifyDoctorOwnsPatient(doctor, record.getUser());

        record.setDoctorNote(request.getNote() != null ? request.getNote().trim() : null);
        recordRepository.save(record);
        return ResponseEntity.ok(AnalysisRecordDto.from(record));
    }

    /**
     * Doktorun, kendi hastasına ait AI ön raporunu doğrulamasını (Onayla / Kısmen Doğru / Reddet)
     * ve kendi doktor raporunu kaydetmesini sağlar.
     */
    @PutMapping("/analyses/{analysisId}/verify")
    @Transactional
    public ResponseEntity<AnalysisRecordDto> verifyAiReport(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long analysisId,
            @RequestBody DoctorVerificationRequest request) {
        User doctor = authService.requireDoctor(authHeader);
        AnalysisRecord record = recordRepository.findById(analysisId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Analiz kaydı bulunamadı."));

        verifyDoctorOwnsPatient(doctor, record.getUser());

        if (request == null || request.getStatus() == null || request.getStatus() == AiVerificationStatus.PENDING) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Lütfen geçerli bir doğrulama kararı seçiniz (Onayla, Kısmen Doğru veya Reddet).");
        }

        record.setAiVerificationStatus(request.getStatus());
        if (request.getDoctorReport() != null) {
            record.setDoctorNote(request.getDoctorReport().trim());
        }
        record.setVerifiedAt(LocalDateTime.now());
        record.setVerifiedByDoctorName(doctor.getFullName());

        recordRepository.save(record);
        return ResponseEntity.ok(AnalysisRecordDto.from(record));
    }

    /**
     * Eski kayıtlarda veya yeniden üretim istendiğinde doktorun kendi hastası için AI ön raporu oluşturur.
     */
    @PostMapping("/analyses/{analysisId}/generate-ai-report")
    @Transactional
    public ResponseEntity<AnalysisRecordDto> generateAiReportForAnalysis(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long analysisId) {
        User doctor = authService.requireDoctor(authHeader);
        AnalysisRecord record = recordRepository.findById(analysisId)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Analiz kaydı bulunamadı."));

        verifyDoctorOwnsPatient(doctor, record.getUser());

        AiReportService.GeneratedReport generated = aiReportService.generateReport(record);
        record.setAiReport(generated.text());
        record.setAiReportSource(generated.source());
        recordRepository.save(record);
        return ResponseEntity.ok(AnalysisRecordDto.from(record));
    }

    /**
     * Sadece giriş yapan doktora bağlı hastaların analizleri üzerinden AI–Doktor uyum istatistiklerini döndürür.
     */
    @GetMapping("/stats")
    @Transactional(readOnly = true)
    public ResponseEntity<DoctorStatsDto> getDoctorVerificationStats(
            @RequestHeader(value = "Authorization", required = false) String authHeader) {
        User doctor = authService.requireDoctor(authHeader);
        List<User> patients = userRepository.findByAssignedDoctorIdOrderByFullNameAsc(doctor.getId());

        long totalAnalyses = 0;
        long pending = 0;
        long approved = 0;
        long partial = 0;
        long rejected = 0;

        for (User patient : patients) {
            List<AnalysisRecord> recs = recordRepository.findByUserIdOrderByCreatedAtDesc(patient.getId());
            totalAnalyses += recs.size();
            for (AnalysisRecord r : recs) {
                AiVerificationStatus st = r.getAiVerificationStatus() != null ? r.getAiVerificationStatus() : AiVerificationStatus.PENDING;
                switch (st) {
                    case APPROVED -> approved++;
                    case PARTIALLY_APPROVED -> partial++;
                    case REJECTED -> rejected++;
                    default -> pending++;
                }
            }
        }

        long reviewed = approved + partial + rejected;
        Double agreementRate = reviewed > 0
                ? Math.round(((approved + 0.5 * partial) / (double) reviewed) * 1000.0) / 10.0
                : null;

        return ResponseEntity.ok(DoctorStatsDto.builder()
                .totalPatients(patients.size())
                .totalAnalyses(totalAnalyses)
                .pendingCount(pending)
                .approvedCount(approved)
                .partiallyApprovedCount(partial)
                .rejectedCount(rejected)
                .agreementRatePercent(agreementRate)
                .build());
    }

    private void verifyDoctorOwnsPatient(User doctor, User patient) {
        if (patient == null || patient.getAssignedDoctor() == null
                || !patient.getAssignedDoctor().getId().equals(doctor.getId())) {
            throw new ApiException(HttpStatus.FORBIDDEN,
                    "Bu hastanın verilerine erişim yetkiniz yok. Yalnızca kendi hastalarınızı görüntüleyebilirsiniz.");
        }
    }
}
