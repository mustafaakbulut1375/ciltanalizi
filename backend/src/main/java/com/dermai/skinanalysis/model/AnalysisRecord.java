package com.dermai.skinanalysis.model;

import jakarta.persistence.*;
import lombok.*;
import java.time.LocalDateTime;

@Entity
@Table(name = "analysis_records")
@Getter
@Setter
@NoArgsConstructor
@AllArgsConstructor
@Builder
public class AnalysisRecord {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @ManyToOne(fetch = FetchType.LAZY)
    @JoinColumn(name = "user_id")
    private User user;

    @Column(nullable = false)
    private String originalFileName;

    @Column(nullable = false)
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

    @Column(length = 1000)
    private String statusEvaluation;

    @Column(length = 2000)
    private String doctorNote;

    @Column(columnDefinition = "TEXT")
    private String aiReport;

    private String aiReportSource;

    @Enumerated(EnumType.STRING)
    private AiVerificationStatus aiVerificationStatus;

    private LocalDateTime verifiedAt;

    private String verifiedByDoctorName;

    @Column(columnDefinition = "TEXT")
    private String originalImageBase64;

    @Column(columnDefinition = "TEXT")
    private String annotatedImageBase64;

    private LocalDateTime createdAt;

    @PrePersist
    protected void onCreate() {
        this.createdAt = LocalDateTime.now();
        if (this.aiVerificationStatus == null) {
            this.aiVerificationStatus = AiVerificationStatus.PENDING;
        }
    }
}
