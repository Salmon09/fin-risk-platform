package com.saloni.risk.model;

import jakarta.persistence.*;

import java.time.Instant;

@Entity
@Table(name = "alerts", indexes = @Index(columnList = "status"))
public class Alert {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false, unique = true)
    private String txnId;
    private String accountId;
    private double amount;
    private String country;
    private String merchantCategory;
    private double anomalyNormalized;
    private int riskScore;

    @Enumerated(EnumType.STRING)
    private RiskLevel riskLevel;

    @Enumerated(EnumType.STRING)
    private AlertStatus status;

    @Column(length = 1000)
    private String reasons;

    @Column(length = 4000)
    private String explanation;

    private String reviewer;
    @Column(length = 1000)
    private String reviewNote;
    private Instant createdAt = Instant.now();
    private Instant reviewedAt;

    protected Alert() { }

    public static Alert from(TxnFact f) {
        Alert a = new Alert();
        a.txnId = f.getTxnId();
        a.accountId = f.getAccountId();
        a.amount = f.getAmount();
        a.country = f.getCountry();
        a.merchantCategory = f.getMerchantCategory();
        a.anomalyNormalized = f.getAnomalyNormalized();
        a.riskScore = f.getRiskScore();
        a.riskLevel = f.level();
        a.reasons = String.join(", ", f.getReasons());
        a.status = a.riskLevel == RiskLevel.HIGH ? AlertStatus.PENDING_REVIEW : AlertStatus.OPEN;
        return a;
    }

    public void decide(AlertStatus decision, String reviewer, String note) {
        this.status = decision;
        this.reviewer = reviewer;
        this.reviewNote = note;
        this.reviewedAt = Instant.now();
    }

    public Long getId() { return id; }
    public String getTxnId() { return txnId; }
    public String getAccountId() { return accountId; }
    public double getAmount() { return amount; }
    public String getCountry() { return country; }
    public String getMerchantCategory() { return merchantCategory; }
    public double getAnomalyNormalized() { return anomalyNormalized; }
    public int getRiskScore() { return riskScore; }
    public RiskLevel getRiskLevel() { return riskLevel; }
    public AlertStatus getStatus() { return status; }
    public String getReasons() { return reasons; }
    public String getExplanation() { return explanation; }
    public void setExplanation(String explanation) { this.explanation = explanation; }
    public String getReviewer() { return reviewer; }
    public String getReviewNote() { return reviewNote; }
    public Instant getCreatedAt() { return createdAt; }
    public Instant getReviewedAt() { return reviewedAt; }
}
