package com.dermai.skinanalysis.controller;

import com.dermai.skinanalysis.dto.AuthDtos.*;
import com.dermai.skinanalysis.service.AuthService;
import lombok.RequiredArgsConstructor;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/v1/auth")
@RequiredArgsConstructor
public class AuthController {

    private final AuthService authService;

    @PostMapping("/send-verification-code")
    public ResponseEntity<SendCodeResponse> sendVerificationCode(@RequestBody SendCodeRequest request) {
        return ResponseEntity.ok(authService.sendVerificationCode(request.getEmail()));
    }

    @PostMapping("/register")
    public ResponseEntity<AuthResponse> register(@RequestBody RegisterRequest request) {
        return ResponseEntity.ok(authService.register(request));
    }

    @PostMapping("/login")
    public ResponseEntity<AuthResponse> login(@RequestBody LoginRequest request) {
        return ResponseEntity.ok(authService.login(request));
    }

    @PostMapping("/logout")
    public ResponseEntity<Map<String, String>> logout(
            @RequestHeader(value = "Authorization", required = false) String authHeader) {
        authService.logout(authHeader);
        return ResponseEntity.ok(Map.of("status", "logged_out"));
    }

    @GetMapping("/me")
    public ResponseEntity<UserDto> me(
            @RequestHeader(value = "Authorization", required = false) String authHeader) {
        return ResponseEntity.ok(authService.getCurrentUserDto(authHeader));
    }

    @GetMapping("/doctors")
    public ResponseEntity<List<DoctorSummaryDto>> listDoctors() {
        return ResponseEntity.ok(authService.listDoctors());
    }

    @PutMapping("/assign-doctor")
    public ResponseEntity<UserDto> assignDoctor(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @RequestBody AssignDoctorRequest request) {
        return ResponseEntity.ok(authService.assignDoctor(authHeader, request.getDoctorCode()));
    }

    @DeleteMapping("/account")
    public ResponseEntity<Map<String, String>> deleteMyAccount(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @RequestBody(required = false) DeleteAccountRequest request) {
        authService.deleteMyAccount(authHeader, request != null ? request.getPassword() : null);
        return ResponseEntity.ok(Map.of("status", "account_deleted"));
    }

    @PostMapping("/delete-account")
    public ResponseEntity<Map<String, String>> deleteMyAccountPost(
            @RequestHeader(value = "Authorization", required = false) String authHeader,
            @RequestBody(required = false) DeleteAccountRequest request) {
        authService.deleteMyAccount(authHeader, request != null ? request.getPassword() : null);
        return ResponseEntity.ok(Map.of("status", "account_deleted"));
    }
}
