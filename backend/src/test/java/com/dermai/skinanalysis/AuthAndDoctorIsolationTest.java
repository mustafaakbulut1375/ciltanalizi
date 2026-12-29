package com.dermai.skinanalysis;

import com.dermai.skinanalysis.dto.AuthDtos.*;
import com.dermai.skinanalysis.model.AiVerificationStatus;
import com.dermai.skinanalysis.model.AnalysisRecord;
import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.model.UserRole;
import com.dermai.skinanalysis.repository.AnalysisRecordRepository;
import com.dermai.skinanalysis.repository.UserRepository;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.TestPropertySource;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

import static org.hamcrest.Matchers.*;
import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@SpringBootTest
@AutoConfigureMockMvc
@TestPropertySource(properties = {
        "spring.datasource.url=jdbc:h2:mem:testdb;DB_CLOSE_DELAY=-1"
})
class AuthAndDoctorIsolationTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @Autowired
    private UserRepository userRepository;

    @Autowired
    private AnalysisRecordRepository recordRepository;

    @Test
    void doctorSeesOnlyOwnPatientsAndBothImagesAreStored() throws Exception {
        // 1. Doktor A ve Doktor B kayıt olur
        AuthResponse docA = register("Dr. Ayşe Demir", "dr.ayse@test.com", "secret123", UserRole.DOCTOR, "Dermatoloji", null);
        AuthResponse docB = register("Dr. Mehmet Kaya", "dr.mehmet@test.com", "secret123", UserRole.DOCTOR, "Cildiye", null);

        assertNotNull(docA.getUser().getDoctorCode());
        assertNotNull(docB.getUser().getDoctorCode());
        assertNotEquals(docA.getUser().getDoctorCode(), docB.getUser().getDoctorCode());

        // 2. Hasta 1 -> Doktor A'ya, Hasta 2 -> Doktor B'ye bağlanır
        AuthResponse pat1 = register("Mustafa Akbulut", "mustafa@test.com", "secret123", UserRole.PATIENT, null, docA.getUser().getDoctorCode());
        AuthResponse pat2 = register("Zeynep Yılmaz", "zeynep@test.com", "secret123", UserRole.PATIENT, null, docB.getUser().getDoctorCode());

        assertEquals(docA.getUser().getId(), pat1.getUser().getAssignedDoctor().getId());
        assertEquals(docB.getUser().getId(), pat2.getUser().getAssignedDoctor().getId());

        // 3. Her iki hasta için orijinal + işaretli görsel içeren analiz kayıtları oluştur
        User pat1Entity = userRepository.findById(pat1.getUser().getId()).orElseThrow();
        User pat2Entity = userRepository.findById(pat2.getUser().getId()).orElseThrow();

        AnalysisRecord rec1 = recordRepository.save(AnalysisRecord.builder()
                .user(pat1Entity)
                .originalFileName("mustafa_1.jpg")
                .overallScore(84.0)
                .detectedSpotsCount(4)
                .eczemaRednessCount(1)
                .acneSpotsCount(2)
                .moleCount(1)
                .wrinkleScore(18.0)
                .smoothnessScore(86.0)
                .statusEvaluation("İyi durumda")
                .originalImageBase64("data:image/jpeg;base64,ORIG_PAT1")
                .annotatedImageBase64("data:image/jpeg;base64,ANNO_PAT1")
                .build());

        AnalysisRecord rec2 = recordRepository.save(AnalysisRecord.builder()
                .user(pat2Entity)
                .originalFileName("zeynep_1.jpg")
                .overallScore(68.0)
                .detectedSpotsCount(6)
                .eczemaRednessCount(4)
                .acneSpotsCount(1)
                .moleCount(1)
                .wrinkleScore(15.0)
                .smoothnessScore(74.0)
                .statusEvaluation("Hassas cilt")
                .originalImageBase64("data:image/jpeg;base64,ORIG_PAT2")
                .annotatedImageBase64("data:image/jpeg;base64,ANNO_PAT2")
                .build());

        // 4. Hasta 1 kendi geçmişini ve her iki görseli görebilir, Hasta 2'nin kaydına 403 alır
        mockMvc.perform(get("/api/v1/history").header("Authorization", "Bearer " + pat1.getToken()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$", hasSize(1)))
                .andExpect(jsonPath("$[0].originalImageBase64").value("data:image/jpeg;base64,ORIG_PAT1"))
                .andExpect(jsonPath("$[0].annotatedImageBase64").value("data:image/jpeg;base64,ANNO_PAT1"));

        mockMvc.perform(get("/api/v1/history/" + rec2.getId()).header("Authorization", "Bearer " + pat1.getToken()))
                .andExpect(status().isForbidden());

        // 5. Doktor A sadece kendi hastası olan Hasta 1'i görür (Hasta 2 görünmez)
        mockMvc.perform(get("/api/v1/doctor/patients").header("Authorization", "Bearer " + docA.getToken()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$", hasSize(1)))
                .andExpect(jsonPath("$[0].fullName").value("Mustafa Akbulut"));

        // 6. Doktor A, Hasta 1'in analizlerini görür ve not ekleyebilir
        mockMvc.perform(get("/api/v1/doctor/patients/" + pat1.getUser().getId() + "/analyses")
                        .header("Authorization", "Bearer " + docA.getToken()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$", hasSize(1)))
                .andExpect(jsonPath("$[0].originalImageBase64").value("data:image/jpeg;base64,ORIG_PAT1"))
                .andExpect(jsonPath("$[0].annotatedImageBase64").value("data:image/jpeg;base64,ANNO_PAT1"));

        DoctorNoteRequest noteReq = new DoctorNoteRequest();
        noteReq.setNote("2 hafta sonra kontrol önerilir.");
        mockMvc.perform(put("/api/v1/doctor/analyses/" + rec1.getId() + "/note")
                        .header("Authorization", "Bearer " + docA.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(noteReq)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.doctorNote").value("2 hafta sonra kontrol önerilir."));

        // 7. Doktor A, kendi hastası için AI ön raporu üretir ve doğrular (Onayla)
        mockMvc.perform(post("/api/v1/doctor/analyses/" + rec1.getId() + "/generate-ai-report")
                        .header("Authorization", "Bearer " + docA.getToken()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.aiReport", containsString("Genel Ön Değerlendirme")))
                .andExpect(jsonPath("$.aiReportSource").value("RULE_BASED_FALLBACK"));

        DoctorVerificationRequest verifyReq = new DoctorVerificationRequest();
        verifyReq.setStatus(AiVerificationStatus.APPROVED);
        verifyReq.setDoctorReport("AI tespiti klinik muayene ile uyumlu, onaylandı.");
        mockMvc.perform(put("/api/v1/doctor/analyses/" + rec1.getId() + "/verify")
                        .header("Authorization", "Bearer " + docA.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(verifyReq)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.aiVerificationStatus").value("APPROVED"))
                .andExpect(jsonPath("$.verifiedByDoctorName").value("Dr. Ayşe Demir"))
                .andExpect(jsonPath("$.doctorNote").value("AI tespiti klinik muayene ile uyumlu, onaylandı."));

        // AI-Doktor uyum istatistiği sadece Doktor A'nın kendi hastalarını kapsamalı
        mockMvc.perform(get("/api/v1/doctor/stats")
                        .header("Authorization", "Bearer " + docA.getToken()))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.totalAnalyses").value(1))
                .andExpect(jsonPath("$.approvedCount").value(1))
                .andExpect(jsonPath("$.agreementRatePercent").value(100.0));

        // 8. Doktor A, Doktor B'nin hastası olan Hasta 2'nin verilerine, AI raporuna ve doğrulamasına erişemez (403)
        mockMvc.perform(get("/api/v1/doctor/patients/" + pat2.getUser().getId() + "/analyses")
                        .header("Authorization", "Bearer " + docA.getToken()))
                .andExpect(status().isForbidden());

        mockMvc.perform(get("/api/v1/doctor/analyses/" + rec2.getId())
                        .header("Authorization", "Bearer " + docA.getToken()))
                .andExpect(status().isForbidden());

        mockMvc.perform(put("/api/v1/doctor/analyses/" + rec2.getId() + "/note")
                        .header("Authorization", "Bearer " + docA.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(noteReq)))
                .andExpect(status().isForbidden());

        mockMvc.perform(put("/api/v1/doctor/analyses/" + rec2.getId() + "/verify")
                        .header("Authorization", "Bearer " + docA.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(verifyReq)))
                .andExpect(status().isForbidden());

        // 8. Yanlış şifre ile hesap silme reddedilmeli (401)
        DeleteAccountRequest wrongPwd = new DeleteAccountRequest();
        wrongPwd.setPassword("wrong-pass");
        mockMvc.perform(delete("/api/v1/auth/account")
                        .header("Authorization", "Bearer " + docA.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(wrongPwd)))
                .andExpect(status().isUnauthorized());

        // 9. Doktor A hesabını silebilir; bağlı hastası (Hasta 1) silinmez ama doktor bağlantısı kalkar
        DeleteAccountRequest validPwd = new DeleteAccountRequest();
        validPwd.setPassword("secret123");
        mockMvc.perform(delete("/api/v1/auth/account")
                        .header("Authorization", "Bearer " + docA.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(validPwd)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("account_deleted"));

        assertFalse(userRepository.existsById(docA.getUser().getId()));
        User pat1AfterDocDelete = userRepository.findById(pat1.getUser().getId()).orElseThrow();
        assertNull(pat1AfterDocDelete.getAssignedDoctor());

        // 10. Hasta 1 de kendi hesabını silebilir; analiz kayıtları ve oturumu da temizlenir
        mockMvc.perform(delete("/api/v1/auth/account")
                        .header("Authorization", "Bearer " + pat1.getToken())
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(validPwd)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("account_deleted"));

        assertFalse(userRepository.existsById(pat1.getUser().getId()));
        assertEquals(0, recordRepository.countByUserId(pat1.getUser().getId()));
    }

    private AuthResponse register(String fullName, String email, String password, UserRole role,
                                  String specialty, String doctorCode) throws Exception {
        SendCodeRequest codeReq = new SendCodeRequest();
        codeReq.setEmail(email);

        MvcResult codeRes = mockMvc.perform(post("/api/v1/auth/send-verification-code")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(codeReq)))
                .andExpect(status().isOk())
                .andReturn();

        SendCodeResponse codeBody = objectMapper.readValue(codeRes.getResponse().getContentAsString(), SendCodeResponse.class);
        assertTrue(codeBody.isSent());
        assertNotNull(codeBody.getDevCode());

        // Yanlış kod ile kayıt reddedilmeli
        RegisterRequest badReq = new RegisterRequest();
        badReq.setFullName(fullName);
        badReq.setEmail(email);
        badReq.setPassword(password);
        badReq.setRole(role);
        badReq.setSpecialty(specialty);
        badReq.setDoctorCode(doctorCode);
        badReq.setVerificationCode("000000".equals(codeBody.getDevCode()) ? "999999" : "000000");

        mockMvc.perform(post("/api/v1/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(badReq)))
                .andExpect(status().isBadRequest());

        // Doğru kod ile kayıt başarılı olmalı
        RegisterRequest req = new RegisterRequest();
        req.setFullName(fullName);
        req.setEmail(email);
        req.setPassword(password);
        req.setRole(role);
        req.setSpecialty(specialty);
        req.setDoctorCode(doctorCode);
        req.setVerificationCode(codeBody.getDevCode());

        MvcResult res = mockMvc.perform(post("/api/v1/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(req)))
                .andExpect(status().isOk())
                .andReturn();

        return objectMapper.readValue(res.getResponse().getContentAsString(), AuthResponse.class);
    }
}
