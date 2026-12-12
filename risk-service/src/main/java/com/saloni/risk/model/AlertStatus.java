package com.saloni.risk.model;

/** HIGH-risk alerts start in PENDING_REVIEW and need a human decision (HITL gate). */
public enum AlertStatus { OPEN, PENDING_REVIEW, APPROVED, ESCALATED, DISMISSED }
