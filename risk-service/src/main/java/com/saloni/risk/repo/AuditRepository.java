package com.saloni.risk.repo;

import com.saloni.risk.model.AuditEvent;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface AuditRepository extends JpaRepository<AuditEvent, Long> {
    List<AuditEvent> findByEntityIdOrderByAtAsc(String entityId);
    List<AuditEvent> findTop200ByOrderByAtDesc();
}
