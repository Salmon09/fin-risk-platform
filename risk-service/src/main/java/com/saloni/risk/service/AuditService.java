package com.saloni.risk.service;

import com.saloni.risk.model.AuditEvent;
import com.saloni.risk.repo.AuditRepository;
import org.springframework.stereotype.Service;

@Service
public class AuditService {
    private final AuditRepository repo;

    public AuditService(AuditRepository repo) {
        this.repo = repo;
    }

    public void record(String actor, String action, String entityId, String details) {
        repo.save(new AuditEvent(actor, action, entityId, details));
    }
}
