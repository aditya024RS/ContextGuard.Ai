package com.contextguard.backend.client;

import com.contextguard.backend.dto.ModerationDtos.Tier1Request;
import com.contextguard.backend.dto.ModerationDtos.Tier1Response;
import com.fasterxml.jackson.databind.JsonNode;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

@Component
public class MlServiceClient {

    private final RestClient mlRestClient;

    public MlServiceClient(@Qualifier("mlRestClient") RestClient mlRestClient) {
        this.mlRestClient = mlRestClient;
    }

    public Tier1Response predict(String rawText, String postId, int topKTokens) {
        Tier1Request body = new Tier1Request(rawText, postId, topKTokens);
        return mlRestClient.post()
                .uri("/predict")
                .contentType(MediaType.APPLICATION_JSON)
                .body(body)
                .retrieve()
                .body(Tier1Response.class);
    }

    public JsonNode health() {
        return mlRestClient.get()
                .uri("/health")
                .retrieve()
                .body(JsonNode.class);
    }
}