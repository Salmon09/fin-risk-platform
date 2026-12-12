package com.saloni.risk.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

import java.util.Map;

/** Message on the Kafka 'transactions' topic. */
@JsonIgnoreProperties(ignoreUnknown = true)
public record TransactionEvent(
        String txnId,
        String accountId,
        double amount,
        String country,
        String merchantCategory,
        long timestamp,
        Map<String, Double> features) {
}
