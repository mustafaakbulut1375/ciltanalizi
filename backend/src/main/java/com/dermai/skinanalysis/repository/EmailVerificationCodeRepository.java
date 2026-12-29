package com.dermai.skinanalysis.repository;

import com.dermai.skinanalysis.model.EmailVerificationCode;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.util.Optional;

@Repository
public interface EmailVerificationCodeRepository extends JpaRepository<EmailVerificationCode, Long> {
    Optional<EmailVerificationCode> findTopByEmailIgnoreCaseOrderByCreatedAtDesc(String email);
    void deleteByEmailIgnoreCase(String email);
}
