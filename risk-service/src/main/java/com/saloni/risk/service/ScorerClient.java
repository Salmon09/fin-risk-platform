package com.saloni.risk.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.Map;

/** Calls the Python autoencoder service (scorer/serve.py). */
@Component
public class ScorerClient {
    private final RestClient client;

    public record Score(double anomaly_score, double threshold, double normalized, boolean is_anomaly) { }

    public ScorerClient(@Value("${scorer.url}") String url) {
        this.client = RestClient.builder().baseUrl(url).build();
    }

    public Score score(Map<String, Double> features) {
        return client.post().uri("/score")
                .body(Map.of("features", features))
                .retrieve()
                .body(Score.class);
    }
}
