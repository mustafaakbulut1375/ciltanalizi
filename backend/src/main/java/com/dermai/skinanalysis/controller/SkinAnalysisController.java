package com.dermai.skinanalysis.controller;

import com.dermai.skinanalysis.dto.AuthDtos.AnalysisRecordDto;
import com.dermai.skinanalysis.dto.PythonAnalysisResponse;
import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.service.AuthService;
import com.dermai.skinanalysis.service.SkinAnalysisService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.reactive.function.client.WebClientResponseException;

import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/v1")
@RequiredArgsConstructor
public class SkinAnalysisController {

    private final SkinAnalysisService analysisService;
    private final AuthService authService;

    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> healthCheck() {
        Map<String, Object> status = new HashMap<>();
        status.put("service", "Java Spring Boot Skin Analysis Backend");
        status.put("status", "UP");
        status.put("database", "H2 Persistent File DB Active");
        return ResponseEntity.ok(status);
    }

    @PostMapping(value = "/analyze", consumes = "multipart/form-data")
    public ResponseEntity<?> analyzeFaceSkin(
            @RequestParam("file") MultipartFile file,
            @RequestHeader(value = "Authorization", required = false) String authHeader) {
        try {
            User currentUser = authService.resolveOptionalUser(authHeader);
            PythonAnalysisResponse response = analysisService.processAndSaveAnalysis(file, currentUser);
            return ResponseEntity.ok(response);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest().body(Map.of("error", e.getMessage()));
        } catch (IOException e) {
            return ResponseEntity.internalServerError().body(Map.of("error", "Dosya işleme hatası: " + e.getMessage()));
        } catch (WebClientResponseException e) {
            return ResponseEntity.status(502).body(Map.of(
                    "error", "Yapay zeka servisi hata döndürdü (HTTP " + e.getStatusCode().value() + ").",
                    "details", e.getResponseBodyAsString()
            ));
        } catch (Exception e) {
            return ResponseEntity.internalServerError().body(Map.of(
                    "error", "Yapay zeka analiz servisine bağlanılamadı. Lütfen Python FastAPI servisinin (Port 8000) çalıştığından emin olunuz.",
                    "details", e.getMessage()
            ));
        }
    }

    @GetMapping("/history")
    public ResponseEntity<List<AnalysisRecordDto>> getMyHistory(
            @RequestHeader(value = "Authorization", required = false) String authHeader) {
        User currentUser = authService.requireUser(authHeader);
        return ResponseEntity.ok(analysisService.getUserHistory(currentUser));
    }

    @GetMapping("/history/{id}")
    public ResponseEntity<AnalysisRecordDto> getMyHistoryDetail(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long id) {
        User currentUser = authService.requireUser(authHeader);
        return ResponseEntity.ok(analysisService.getUserRecordDetail(currentUser, id));
    }

    @DeleteMapping("/history/{id}")
    public ResponseEntity<Map<String, String>> deleteMyHistory(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @PathVariable Long id) {
        User currentUser = authService.requireUser(authHeader);
        analysisService.deleteUserRecord(currentUser, id);
        return ResponseEntity.ok(Map.of("status", "deleted"));
    }
}
