package com.dermai.skinanalysis.repository;

import com.dermai.skinanalysis.model.AuthSession;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

@Repository
public interface AuthSessionRepository extends JpaRepository<AuthSession, String> {
    void deleteByUserId(Long userId);
}
