package com.dermai.skinanalysis.repository;

import com.dermai.skinanalysis.model.AnalysisRecord;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public interface AnalysisRecordRepository extends JpaRepository<AnalysisRecord, Long> {
    List<AnalysisRecord> findAllByOrderByCreatedAtDesc();
    List<AnalysisRecord> findByUserIdOrderByCreatedAtDesc(Long userId);
    Optional<AnalysisRecord> findFirstByUserIdOrderByCreatedAtDesc(Long userId);
    long countByUserId(Long userId);
    void deleteByUserId(Long userId);
}
