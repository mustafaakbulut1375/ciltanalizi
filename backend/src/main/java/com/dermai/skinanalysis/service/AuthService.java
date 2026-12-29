package com.dermai.skinanalysis.service;

import com.dermai.skinanalysis.dto.AuthDtos.*;
import com.dermai.skinanalysis.exception.ApiException;
import com.dermai.skinanalysis.model.AuthSession;
import com.dermai.skinanalysis.model.EmailVerificationCode;
import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.model.UserRole;
import com.dermai.skinanalysis.repository.AnalysisRecordRepository;
import com.dermai.skinanalysis.repository.AuthSessionRepository;
import com.dermai.skinanalysis.repository.EmailVerificationCodeRepository;
import com.dermai.skinanalysis.repository.UserRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.PBEKeySpec;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.time.LocalDateTime;
import java.util.Base64;
import java.util.HexFormat;
import java.util.List;

@Service
@RequiredArgsConstructor
public class AuthService {

    private static final int PBKDF2_ITERATIONS = 65536;
    private static final int KEY_LENGTH = 256;
    private static final SecureRandom RANDOM = new SecureRandom();

    private final UserRepository userRepository;
    private final AuthSessionRepository sessionRepository;
    private final AnalysisRecordRepository recordRepository;
    private final EmailVerificationCodeRepository verificationCodeRepository;
    private final EmailService emailService;

    @Transactional
    public SendCodeResponse sendVerificationCode(String rawEmail) {
        if (rawEmail == null || !rawEmail.contains("@") || !rawEmail.contains(".")) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Geçerli bir e-posta adresi giriniz.");
        }
        String normalizedEmail = rawEmail.trim().toLowerCase();
        if (userRepository.existsByEmailIgnoreCase(normalizedEmail)) {
            throw new ApiException(HttpStatus.CONFLICT, "Bu e-posta adresi ile zaten kayıtlı bir hesap var.");
        }

        verificationCodeRepository.deleteByEmailIgnoreCase(normalizedEmail);

        String code = String.format("%06d", RANDOM.nextInt(1_000_000));
        EmailVerificationCode entity = EmailVerificationCode.builder()
                .email(normalizedEmail)
                .code(code)
                .expiresAt(LocalDateTime.now().plusMinutes(10))
                .used(false)
                .build();
        verificationCodeRepository.save(entity);

        try {
            EmailService.SendResult result = emailService.sendVerificationCode(normalizedEmail, code);
            if (result.sentViaSmtp()) {
                return SendCodeResponse.builder()
                        .sent(true)
                        .deliveryMode("SMTP")
                        .message("6 haneli doğrulama kodu e-posta adresinize gönderildi (10 dk geçerli).")
                        .build();
            }
            return SendCodeResponse.builder()
                    .sent(true)
                    .deliveryMode("DEV_FALLBACK")
                    .message("SMTP henüz ayarlanmadığı için geliştirici test kodu üretildi (gerçek e-posta için application.properties içinde MAIL_USERNAME ve MAIL_PASSWORD tanımlayın).")
                    .devCode(result.devCode())
                    .build();
        } catch (Exception e) {
            throw new ApiException(HttpStatus.INTERNAL_SERVER_ERROR,
                    "Doğrulama e-postası gönderilemedi: " + e.getMessage());
        }
    }

    @Transactional
    public AuthResponse register(RegisterRequest req) {
        if (req.getFullName() == null || req.getFullName().isBlank()) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Ad Soyad alanı zorunludur.");
        }
        if (req.getEmail() == null || !req.getEmail().contains("@")) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Geçerli bir e-posta adresi giriniz.");
        }
        if (req.getPassword() == null || req.getPassword().length() < 6) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Şifre en az 6 karakter olmalıdır.");
        }

        String normalizedEmail = req.getEmail().trim().toLowerCase();
        if (userRepository.existsByEmailIgnoreCase(normalizedEmail)) {
            throw new ApiException(HttpStatus.CONFLICT, "Bu e-posta adresi ile zaten kayıtlı bir hesap var.");
        }

        if (req.getVerificationCode() == null || req.getVerificationCode().trim().length() != 6) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Lütfen e-posta adresinize gönderilen 6 haneli doğrulama kodunu giriniz.");
        }

        EmailVerificationCode verification = verificationCodeRepository
                .findTopByEmailIgnoreCaseOrderByCreatedAtDesc(normalizedEmail)
                .orElseThrow(() -> new ApiException(HttpStatus.BAD_REQUEST,
                        "Önce e-posta adresinize doğrulama kodu göndermelisiniz."));

        if (verification.isUsed() || verification.getExpiresAt().isBefore(LocalDateTime.now())) {
            throw new ApiException(HttpStatus.BAD_REQUEST,
                    "Doğrulama kodunun süresi dolmuş. Lütfen yeni kod isteyiniz.");
        }

        if (!verification.getCode().equals(req.getVerificationCode().trim())) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Girdiğiniz doğrulama kodu hatalı.");
        }

        verification.setUsed(true);
        verificationCodeRepository.save(verification);

        UserRole role = req.getRole() != null ? req.getRole() : UserRole.PATIENT;
        User assignedDoctor = null;
        String doctorCode = null;
        String specialty = null;

        if (role == UserRole.DOCTOR) {
            doctorCode = generateUniqueDoctorCode();
            specialty = (req.getSpecialty() != null && !req.getSpecialty().isBlank())
                    ? req.getSpecialty().trim()
                    : "Dermatoloji";
        } else if (req.getDoctorCode() != null && !req.getDoctorCode().isBlank()) {
            assignedDoctor = findDoctorByCode(req.getDoctorCode().trim());
        }

        User user = User.builder()
                .fullName(req.getFullName().trim())
                .email(normalizedEmail)
                .passwordHash(hashPassword(req.getPassword()))
                .role(role)
                .specialty(specialty)
                .doctorCode(doctorCode)
                .assignedDoctor(assignedDoctor)
                .build();

        user = userRepository.save(user);
        AuthSession session = createSession(user);
        return AuthResponse.builder()
                .token(session.getToken())
                .user(UserDto.from(user))
                .build();
    }

    @Transactional
    public AuthResponse login(LoginRequest req) {
        if (req.getEmail() == null || req.getPassword() == null) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "E-posta ve şifre gereklidir.");
        }

        User user = userRepository.findByEmailIgnoreCase(req.getEmail().trim())
                .orElseThrow(() -> new ApiException(HttpStatus.UNAUTHORIZED, "E-posta veya şifre hatalı."));

        if (!verifyPassword(req.getPassword(), user.getPasswordHash())) {
            throw new ApiException(HttpStatus.UNAUTHORIZED, "E-posta veya şifre hatalı.");
        }

        AuthSession session = createSession(user);
        return AuthResponse.builder()
                .token(session.getToken())
                .user(UserDto.from(user))
                .build();
    }

    @Transactional
    public void logout(String authHeader) {
        String token = extractBearerToken(authHeader);
        if (token != null) {
            sessionRepository.deleteById(token);
        }
    }

    @Transactional(readOnly = true)
    public User resolveOptionalUser(String authHeader) {
        String token = extractBearerToken(authHeader);
        if (token == null) return null;

        return sessionRepository.findById(token)
                .filter(s -> s.getExpiresAt() == null || s.getExpiresAt().isAfter(LocalDateTime.now()))
                .map(AuthSession::getUser)
                .orElse(null);
    }

    @Transactional(readOnly = true)
    public User requireUser(String authHeader) {
        User user = resolveOptionalUser(authHeader);
        if (user == null) {
            throw new ApiException(HttpStatus.UNAUTHORIZED, "Bu işlem için giriş yapmanız gerekiyor.");
        }
        return user;
    }

    @Transactional(readOnly = true)
    public User requireDoctor(String authHeader) {
        User user = requireUser(authHeader);
        if (user.getRole() != UserRole.DOCTOR) {
            throw new ApiException(HttpStatus.FORBIDDEN, "Bu alan yalnızca doktor hesaplarına açıktır.");
        }
        return user;
    }

    @Transactional(readOnly = true)
    public User requirePatient(String authHeader) {
        User user = requireUser(authHeader);
        if (user.getRole() != UserRole.PATIENT) {
            throw new ApiException(HttpStatus.FORBIDDEN, "Bu işlem yalnızca hasta hesapları içindir.");
        }
        return user;
    }

    @Transactional(readOnly = true)
    public List<DoctorSummaryDto> listDoctors() {
        return userRepository.findByRoleOrderByFullNameAsc(UserRole.DOCTOR)
                .stream()
                .map(DoctorSummaryDto::from)
                .toList();
    }

    @Transactional
    public UserDto assignDoctor(String authHeader, String doctorCode) {
        User patient = requirePatient(authHeader);
        User managed = userRepository.findById(patient.getId())
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Kullanıcı bulunamadı."));

        if (doctorCode == null || doctorCode.isBlank()) {
            managed.setAssignedDoctor(null);
        } else {
            User doctor = findDoctorByCode(doctorCode.trim());
            managed.setAssignedDoctor(doctor);
        }
        userRepository.save(managed);
        return UserDto.from(managed);
    }

    @Transactional(readOnly = true)
    public UserDto getCurrentUserDto(String authHeader) {
        User user = requireUser(authHeader);
        User managed = userRepository.findById(user.getId())
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Kullanıcı bulunamadı."));
        return UserDto.from(managed);
    }

    @Transactional
    public void deleteMyAccount(String authHeader, String password) {
        User current = requireUser(authHeader);
        User managed = userRepository.findById(current.getId())
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Kullanıcı bulunamadı."));

        if (password == null || password.isBlank() || !verifyPassword(password, managed.getPasswordHash())) {
            throw new ApiException(HttpStatus.UNAUTHORIZED, "Hesabı silmek için mevcut şifrenizi doğru girmelisiniz.");
        }

        // Eğer silinen kullanıcı doktorsa, ona bağlı hastaların doktor referansını temizle
        if (managed.getRole() == UserRole.DOCTOR) {
            List<User> assignedPatients = userRepository.findByAssignedDoctorIdOrderByFullNameAsc(managed.getId());
            for (User patient : assignedPatients) {
                patient.setAssignedDoctor(null);
            }
            userRepository.saveAllAndFlush(assignedPatients);
        }

        // Kullanıcının analiz kayıtlarını, oturumlarını ve doğrulama kodlarını sil ve flush et
        recordRepository.deleteByUserId(managed.getId());
        recordRepository.flush();

        sessionRepository.deleteByUserId(managed.getId());
        sessionRepository.flush();

        verificationCodeRepository.deleteByEmailIgnoreCase(managed.getEmail());
        verificationCodeRepository.flush();

        userRepository.delete(managed);
        userRepository.flush();
    }

    private User findDoctorByCode(String code) {
        User doctor = userRepository.findByDoctorCodeIgnoreCase(code)
                .orElseThrow(() -> new ApiException(HttpStatus.NOT_FOUND, "Belirtilen doktor kodu bulunamadı: " + code));
        if (doctor.getRole() != UserRole.DOCTOR) {
            throw new ApiException(HttpStatus.BAD_REQUEST, "Geçersiz doktor kodu.");
        }
        return doctor;
    }

    private AuthSession createSession(User user) {
        byte[] bytes = new byte[32];
        RANDOM.nextBytes(bytes);
        String token = HexFormat.of().formatHex(bytes);

        AuthSession session = AuthSession.builder()
                .token(token)
                .user(user)
                .createdAt(LocalDateTime.now())
                .expiresAt(LocalDateTime.now().plusDays(7))
                .build();
        return sessionRepository.save(session);
    }

    private String generateUniqueDoctorCode() {
        for (int i = 0; i < 20; i++) {
            int num = 1000 + RANDOM.nextInt(9000);
            String code = "DR-" + num;
            if (!userRepository.existsByDoctorCodeIgnoreCase(code)) {
                return code;
            }
        }
        return "DR-" + (System.currentTimeMillis() % 100000);
    }

    private String extractBearerToken(String authHeader) {
        if (authHeader == null || !authHeader.startsWith("Bearer ")) {
            return null;
        }
        String token = authHeader.substring(7).trim();
        return token.isEmpty() ? null : token;
    }

    private String hashPassword(String password) {
        try {
            byte[] salt = new byte[16];
            RANDOM.nextBytes(salt);
            PBEKeySpec spec = new PBEKeySpec(password.toCharArray(), salt, PBKDF2_ITERATIONS, KEY_LENGTH);
            SecretKeyFactory skf = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256");
            byte[] hash = skf.generateSecret(spec).getEncoded();
            return Base64.getEncoder().encodeToString(salt) + ":" + Base64.getEncoder().encodeToString(hash);
        } catch (Exception e) {
            throw new RuntimeException("Şifre hashleme hatası", e);
        }
    }

    private boolean verifyPassword(String password, String storedHash) {
        try {
            String[] parts = storedHash.split(":");
            if (parts.length != 2) return false;
            byte[] salt = Base64.getDecoder().decode(parts[0]);
            byte[] expectedHash = Base64.getDecoder().decode(parts[1]);
            PBEKeySpec spec = new PBEKeySpec(password.toCharArray(), salt, PBKDF2_ITERATIONS, KEY_LENGTH);
            SecretKeyFactory skf = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256");
            byte[] actualHash = skf.generateSecret(spec).getEncoded();
            return MessageDigest.isEqual(expectedHash, actualHash);
        } catch (Exception e) {
            return false;
        }
    }
}
