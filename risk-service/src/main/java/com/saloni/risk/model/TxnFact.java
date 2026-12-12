package com.saloni.risk.model;

import java.util.ArrayList;
import java.util.List;

/** Fact inserted into Drools: transaction attributes + ML score; rules add points and reasons. */
public class TxnFact {
    private final String txnId;
    private final String accountId;
    private final double amount;
    private final String country;
    private final String merchantCategory;
    private final boolean anomaly;
    private final double anomalyNormalized;
    private final int txnCountLast60s;

    private int riskScore = 0;
    private boolean hardBlock = false;
    private final List<String> reasons = new ArrayList<>();

    public TxnFact(TransactionEvent e, boolean anomaly, double anomalyNormalized, int txnCountLast60s) {
        this.txnId = e.txnId();
        this.accountId = e.accountId();
        this.amount = e.amount();
        this.country = e.country();
        this.merchantCategory = e.merchantCategory();
        this.anomaly = anomaly;
        this.anomalyNormalized = anomalyNormalized;
        this.txnCountLast60s = txnCountLast60s;
    }

    /** Called from rule consequences. */
    public void flag(String reason, int points) {
        reasons.add(reason);
        riskScore += points;
    }

    public void block(String reason) {
        reasons.add(reason);
        hardBlock = true;
        riskScore += 100;
    }

    public RiskLevel level() {
        if (hardBlock || riskScore >= 60) return RiskLevel.HIGH;
        if (riskScore >= 30) return RiskLevel.MEDIUM;
        return RiskLevel.LOW;
    }

    public String getTxnId() { return txnId; }
    public String getAccountId() { return accountId; }
    public double getAmount() { return amount; }
    public String getCountry() { return country; }
    public String getMerchantCategory() { return merchantCategory; }
    public boolean isAnomaly() { return anomaly; }
    public double getAnomalyNormalized() { return anomalyNormalized; }
    public int getTxnCountLast60s() { return txnCountLast60s; }
    public int getRiskScore() { return riskScore; }
    public boolean isHardBlock() { return hardBlock; }
    public List<String> getReasons() { return reasons; }
}
