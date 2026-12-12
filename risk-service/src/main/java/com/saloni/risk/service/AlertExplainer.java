package com.saloni.risk.service;

import com.saloni.risk.model.Alert;
import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.googleai.GoogleAiGeminiChatModel;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

/** LangChain4j: writes a short analyst-facing explanation for HIGH alerts. Disabled if no API key. */
@Service
public class AlertExplainer {
    private static final Logger log = LoggerFactory.getLogger(AlertExplainer.class);
    private final ChatLanguageModel model;

    public AlertExplainer(@Value("${gemini.api-key:}") String apiKey,
                          @Value("${gemini.model:gemini-3.5-flash-lite}") String modelName) {
        this.model = apiKey.isBlank() ? null
                : GoogleAiGeminiChatModel.builder().apiKey(apiKey).modelName(modelName).temperature(0.2).build();
    }

    public String explain(Alert a) {
        if (model == null) return null;
        String prompt = """
                You are a fraud-operations assistant. In 3 short bullet points, explain to a human analyst
                why this transaction was flagged and what they should check before deciding.
                Use only the facts below; do not invent data.
                Amount: %.2f | Country: %s | Merchant: %s | Account: %s
                Anomaly score (x threshold): %.2f | Risk score: %d | Triggered rules: %s
                """.formatted(a.getAmount(), a.getCountry(), a.getMerchantCategory(), a.getAccountId(),
                a.getAnomalyNormalized(), a.getRiskScore(), a.getReasons());
        try {
            return model.generate(prompt);
        } catch (Exception e) {
            log.warn("LLM explanation failed: {}", e.getMessage());
            return null;
        }
    }
}
