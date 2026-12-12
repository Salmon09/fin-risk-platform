package com.saloni.risk.web;

import com.saloni.risk.model.Alert;
import com.saloni.risk.model.AlertStatus;
import com.saloni.risk.model.AuditEvent;
import com.saloni.risk.repo.AlertRepository;
import com.saloni.risk.repo.AuditRepository;
import com.saloni.risk.service.AuditService;
import com.saloni.risk.service.TransactionListener;
import org.springframework.http.HttpStatus;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;

import java.util.EnumSet;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class AlertController {
    private static final EnumSet<AlertStatus> DECISIONS =
            EnumSet.of(AlertStatus.APPROVED, AlertStatus.ESCALATED, AlertStatus.DISMISSED);

    private final AlertRepository alerts;
    private final AuditRepository auditRepo;
    private final AuditService audit;
    private final TransactionListener listener;

    public AlertController(AlertRepository alerts, AuditRepository auditRepo, AuditService audit,
                           TransactionListener listener) {
        this.alerts = alerts;
        this.auditRepo = auditRepo;
        this.audit = audit;
        this.listener = listener;
    }

    @GetMapping("/alerts")
    public List<Alert> list(@RequestParam(required = false) AlertStatus status) {
        return status == null ? alerts.findTop100ByOrderByCreatedAtDesc()
                : alerts.findByStatusOrderByCreatedAtDesc(status);
    }

    public record Decision(AlertStatus decision, String reviewer, String note) { }

    /** Human-in-the-loop gate: only a named reviewer can close a PENDING_REVIEW alert. */
    @PostMapping("/alerts/{id}/decision")
    @Transactional
    public Alert decide(@PathVariable Long id, @RequestBody Decision d) {
        Alert a = alerts.findById(id).orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND));
        if (d.reviewer() == null || d.reviewer().isBlank() || !DECISIONS.contains(d.decision())) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "reviewer and a valid decision are required");
        }
        if (a.getStatus() != AlertStatus.PENDING_REVIEW && a.getStatus() != AlertStatus.OPEN) {
            throw new ResponseStatusException(HttpStatus.CONFLICT, "alert already decided");
        }
        a.decide(d.decision(), d.reviewer(), d.note());
        audit.record(d.reviewer(), "ALERT_" + d.decision(), a.getTxnId(), d.note() == null ? "" : d.note());
        return a;
    }

    @GetMapping("/audit")
    public List<AuditEvent> audit(@RequestParam(required = false) String txnId) {
        return txnId == null ? auditRepo.findTop200ByOrderByAtDesc() : auditRepo.findByEntityIdOrderByAtAsc(txnId);
    }

    @GetMapping("/stats")
    public Map<String, Object> stats() {
        return Map.of("processed", listener.processed.get(),
                "alerts", alerts.count(),
                "pendingReview", alerts.findByStatusOrderByCreatedAtDesc(AlertStatus.PENDING_REVIEW).size());
    }
}
