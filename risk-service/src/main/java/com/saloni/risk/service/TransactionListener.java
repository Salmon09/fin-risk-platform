package com.saloni.risk.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.saloni.risk.model.Alert;
import com.saloni.risk.model.RiskLevel;
import com.saloni.risk.model.TransactionEvent;
import com.saloni.risk.model.TxnFact;
import com.saloni.risk.repo.AlertRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.kafka.annotation.KafkaListener;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Streaming pipeline per transaction:
 * Kafka -> autoencoder score (Python) -> Drools rules -> risk level -> alert + audit (Postgres)
 */
@Service
public class TransactionListener {
    private static final Logger log = LoggerFactory.getLogger(TransactionListener.class);

    private final ObjectMapper mapper;
    private final ScorerClient scorer;
    private final RuleEngine rules;
    private final AlertRepository alerts;
    private final AuditService audit;
    private final AlertExplainer explainer;

    private final Map<String, Deque<Long>> recentByAccount = new ConcurrentHashMap<>();
    public final AtomicLong processed = new AtomicLong();

    public TransactionListener(ObjectMapper mapper, ScorerClient scorer, RuleEngine rules,
                               AlertRepository alerts, AuditService audit, AlertExplainer explainer) {
        this.mapper = mapper;
        this.scorer = scorer;
        this.rules = rules;
        this.alerts = alerts;
        this.audit = audit;
        this.explainer = explainer;
    }

    @KafkaListener(topics = "${app.topic}", groupId = "risk-service", concurrency = "3")
    @Transactional
    public void onMessage(String json) throws Exception {
        TransactionEvent e = mapper.readValue(json, TransactionEvent.class);
        if (alerts.existsByTxnId(e.txnId())) return; // idempotent on redelivery

        ScorerClient.Score s = scorer.score(e.features());
        TxnFact fact = rules.evaluate(new TxnFact(e, s.is_anomaly(), s.normalized(), velocity(e)));
        processed.incrementAndGet();

        if (fact.level() == RiskLevel.LOW) return;

        Alert a = Alert.from(fact);
        if (fact.level() == RiskLevel.HIGH) a.setExplanation(explainer.explain(a));
        alerts.save(a);
        audit.record("system", "ALERT_CREATED", a.getTxnId(),
                "level=" + a.getRiskLevel() + " score=" + a.getRiskScore() + " rules=" + a.getReasons());
        log.info("{} alert {} [{}]", a.getRiskLevel(), a.getTxnId(), a.getReasons());
    }

    /** Count of this account's transactions in the last 60 s (sliding window). */
    private int velocity(TransactionEvent e) {
        Deque<Long> q = recentByAccount.computeIfAbsent(e.accountId(), k -> new ArrayDeque<>());
        synchronized (q) {
            q.addLast(e.timestamp());
            while (!q.isEmpty() && q.peekFirst() < e.timestamp() - 60_000) q.pollFirst();
            return q.size();
        }
    }
}
