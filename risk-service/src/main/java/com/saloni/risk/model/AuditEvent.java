package com.saloni.risk.model;

import jakarta.persistence.*;
import org.hibernate.annotations.Immutable;

import java.time.Instant;

/** Append-only audit trail: @Immutable makes Hibernate ignore any update to a saved row. */
@Entity
@Immutable
@Table(name = "audit_events")
public class AuditEvent {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    private Instant at = Instant.now();
    private String actor;
    private String action;
    private String entityId;
    @Column(length = 2000)
    private String details;

    protected AuditEvent() { }

    public AuditEvent(String actor, String action, String entityId, String details) {
        this.actor = actor;
        this.action = action;
        this.entityId = entityId;
        this.details = details;
    }

    public Long getId() { return id; }
    public Instant getAt() { return at; }
    public String getActor() { return actor; }
    public String getAction() { return action; }
    public String getEntityId() { return entityId; }
    public String getDetails() { return details; }
}
