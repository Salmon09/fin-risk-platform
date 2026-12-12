package com.saloni.risk.service;

import com.saloni.risk.model.TxnFact;
import org.kie.api.runtime.KieContainer;
import org.kie.api.runtime.KieSession;
import org.springframework.stereotype.Service;

@Service
public class RuleEngine {
    private final KieContainer container;

    public RuleEngine(KieContainer container) {
        this.container = container;
    }

    /** One short-lived session per transaction: thread-safe for concurrent Kafka consumers. */
    public TxnFact evaluate(TxnFact fact) {
        KieSession session = container.newKieSession();
        try {
            session.insert(fact);
            session.fireAllRules();
            return fact;
        } finally {
            session.dispose();
        }
    }
}
