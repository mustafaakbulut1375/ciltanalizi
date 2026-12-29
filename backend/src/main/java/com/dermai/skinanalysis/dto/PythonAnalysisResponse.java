package com.dermai.skinanalysis.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Data;

import java.util.List;
import java.util.Map;

@Data
public class PythonAnalysisResponse {

    private String status;

    @JsonProperty("overall_health_score")
    private Double overallHealthScore;

    @JsonProperty("status_evaluation")
    private String statusEvaluation;

    @JsonProperty("blemish_analysis")
    private BlemishDetails blemishAnalysis;

    @JsonProperty("texture_and_wrinkle_analysis")
    private TextureDetails textureAndWrinkleAnalysis;

    @JsonProperty("region_info")
    private RegionInfo regionInfo;

    @JsonProperty("regional_analysis")
    private Map<String, RegionalMetric> regionalAnalysis;

    @JsonProperty("annotated_image_base64")
    private String annotatedImageBase64;

    @Data
    public static class BlemishDetails {
        @JsonProperty("detected_spots_count")
        private Integer detectedSpotsCount;

        @JsonProperty("eczema_redness_count")
        private Integer eczemaRednessCount;

        @JsonProperty("pigment_spots_count")
        private Integer pigmentSpotsCount;

        @JsonProperty("acne_spots_count")
        private Integer acneSpotsCount;

        @JsonProperty("mole_count")
        private Integer moleCount;

        @JsonProperty("blemish_density_percentage")
        private Double blemishDensityPercentage;

        @JsonProperty("blemish_severity_score")
        private Double blemishSeverityScore;
    }

    @Data
    public static class TextureDetails {
        @JsonProperty("wrinkle_score")
        private Double wrinkleScore;

        @JsonProperty("smoothness_score")
        private Double smoothnessScore;

        @JsonProperty("haralick_contrast")
        private Double haralickContrast;

        @JsonProperty("haralick_homogeneity")
        private Double haralickHomogeneity;

        @JsonProperty("haralick_energy")
        private Double haralickEnergy;
    }

    @Data
    public static class RegionInfo {
        @JsonProperty("face_detected")
        private Boolean faceDetected;

        @JsonProperty("lower_face_analyzed")
        private Boolean lowerFaceAnalyzed;

        @JsonProperty("beard_ratio")
        private Double beardRatio;

        @JsonProperty("face_coverage_percentage")
        private Double faceCoveragePercentage;

        @JsonProperty("notes")
        private List<String> notes;
    }

    @Data
    public static class RegionalMetric {
        private String label;
        private Boolean analyzed;

        @JsonProperty("spots_count")
        private Integer spotsCount;

        @JsonProperty("wrinkle_score")
        private Double wrinkleScore;

        @JsonProperty("health_score")
        private Double healthScore;
    }
}
