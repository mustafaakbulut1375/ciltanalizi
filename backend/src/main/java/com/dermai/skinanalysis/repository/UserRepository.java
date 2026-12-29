package com.dermai.skinanalysis.repository;

import com.dermai.skinanalysis.model.User;
import com.dermai.skinanalysis.model.UserRole;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public interface UserRepository extends JpaRepository<User, Long> {
    Optional<User> findByEmailIgnoreCase(String email);
    Optional<User> findByDoctorCodeIgnoreCase(String doctorCode);
    boolean existsByEmailIgnoreCase(String email);
    boolean existsByDoctorCodeIgnoreCase(String doctorCode);
    List<User> findByRoleOrderByFullNameAsc(UserRole role);
    List<User> findByAssignedDoctorIdOrderByFullNameAsc(Long doctorId);
}
