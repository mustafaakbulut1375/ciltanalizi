package com.dermai.skinanalysis.dto;

import com.dermai.skinanalysis.model.AiVerificationStatus;
import com.dermai.skinanalysis.model.AnalysisRecord;
import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.model.UserRole;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.time.LocalDateTime;

public class AuthDtos {

    @Data
    public static class RegisterRequest {
        private String fullName;
        private String email;
        private String password;
        private UserRole role;
        private String specialty;
        private String doctorCode;
        private String verificationCode;
    }

    @Data
    public static class SendCodeRequest {
        private String email;
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class SendCodeResponse {
        private boolean sent;
        private String deliveryMode;
        private String message;
        private String devCode;
    }

    @Data
    public static class LoginRequest {
        private String email;
        private String password;
    }

    @Data
    public static class AssignDoctorRequest {
        private String doctorCode;
    }

    @Data
    public static class DoctorNoteRequest {
        private String note;
    }

    @Data
    public static class DoctorVerificationRequest {
        private AiVerificationStatus status;
        private String doctorReport;
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class DoctorStatsDto {
        private long totalPatients;
        private long totalAnalyses;
        private long pendingCount;
        private long approvedCount;
        private long partiallyApprovedCount;
        private long rejectedCount;
        private Double agreementRatePercent;
    }

    @Data
    public static class DeleteAccountRequest {
        private String password;
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class DoctorSummaryDto {
        private Long id;
        private String fullName;
        private String specialty;
        private String doctorCode;

        public static DoctorSummaryDto from(User doctor) {
            if (doctor == null) return null;
            return DoctorSummaryDto.builder()
                    .id(doctor.getId())
                    .fullName(doctor.getFullName())
                    .specialty(doctor.getSpecialty())
                    .doctorCode(doctor.getDoctorCode())
                    .build();
        }
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class UserDto {
        private Long id;
        private String fullName;
        private String email;
        private UserRole role;
        private String specialty;
        private String doctorCode;
        private DoctorSummaryDto assignedDoctor;
        private LocalDateTime createdAt;

        public static UserDto from(User user) {
            return UserDto.builder()
                    .id(user.getId())
                    .fullName(user.getFullName())
                    .email(user.getEmail())
                    .role(user.getRole())
                    .specialty(user.getSpecialty())
                    .doctorCode(user.getDoctorCode())
                    .assignedDoctor(DoctorSummaryDto.from(user.getAssignedDoctor()))
                    .createdAt(user.getCreatedAt())
                    .build();
        }
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class AuthResponse {
        private String token;
        private UserDto user;
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class PatientSummaryDto {
        private Long id;
        private String fullName;
        private String email;
        private long analysisCount;
        private Double latestScore;
        private Integer latestEczemaCount;
        private Integer latestAcneCount;
        private Integer latestMoleCount;
        private LocalDateTime latestAnalysisAt;
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class AnalysisRecordDto {
        private Long id;
        private Long userId;
        private String patientName;
        private String originalFileName;
        private Double overallScore;
        private Integer detectedSpotsCount;
        private Integer eczemaRednessCount;
        private Integer acneSpotsCount;
        private Integer moleCount;
        private Double blemishSeverityScore;
        private Double wrinkleScore;
        private Double smoothnessScore;
        private Double haralickContrast;
        private Double haralickHomogeneity;
        private Double haralickEnergy;
        private String statusEvaluation;
        private String doctorNote;
        private String aiReport;
        private String aiReportSource;
        private AiVerificationStatus aiVerificationStatus;
        private LocalDateTime verifiedAt;
        private String verifiedByDoctorName;
        private String originalImageBase64;
        private String annotatedImageBase64;
        private LocalDateTime createdAt;

        public static AnalysisRecordDto from(AnalysisRecord r) {
            return AnalysisRecordDto.builder()
                    .id(r.getId())
                    .userId(r.getUser() != null ? r.getUser().getId() : null)
                    .patientName(r.getUser() != null ? r.getUser().getFullName() : null)
                    .originalFileName(r.getOriginalFileName())
                    .overallScore(r.getOverallScore())
                    .detectedSpotsCount(r.getDetectedSpotsCount())
                    .eczemaRednessCount(r.getEczemaRednessCount())
                    .acneSpotsCount(r.getAcneSpotsCount())
                    .moleCount(r.getMoleCount())
                    .blemishSeverityScore(r.getBlemishSeverityScore())
                    .wrinkleScore(r.getWrinkleScore())
                    .smoothnessScore(r.getSmoothnessScore())
                    .haralickContrast(r.getHaralickContrast())
                    .haralickHomogeneity(r.getHaralickHomogeneity())
                    .haralickEnergy(r.getHaralickEnergy())
                    .statusEvaluation(r.getStatusEvaluation())
                    .doctorNote(r.getDoctorNote())
                    .aiReport(r.getAiReport())
                    .aiReportSource(r.getAiReportSource())
                    .aiVerificationStatus(r.getAiVerificationStatus() != null ? r.getAiVerificationStatus() : AiVerificationStatus.PENDING)
                    .verifiedAt(r.getVerifiedAt())
                    .verifiedByDoctorName(r.getVerifiedByDoctorName())
                    .originalImageBase64(r.getOriginalImageBase64())
                    .annotatedImageBase64(r.getAnnotatedImageBase64())
                    .createdAt(r.getCreatedAt())
                    .build();
        }
    }
}
