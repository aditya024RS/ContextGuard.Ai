package com.contextguard.backend.controller;

import com.contextguard.backend.dto.ModerationDtos.*;
import com.contextguard.backend.repository.ModerationRepository;
import com.contextguard.backend.service.ModerationOrchestrationService;
import jakarta.validation.Valid;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;
import java.util.UUID;

@RestController
@RequestMapping("/api/v1")
public class ModerationController {

    private final ModerationOrchestrationService service;
    private final ModerationRepository repo;

    public ModerationController(ModerationOrchestrationService service, ModerationRepository repo) {
        this.service = service;
        this.repo = repo;
    }

    @GetMapping("/health")
    public Map<String, Object> health() {
        return Map.of("status", "ok", "service", "contextguard-backend-tier2");
    }

    @PostMapping("/moderate")
    public ModerateResponse moderate(@Valid @RequestBody ModerateRequest request) {
        return service.moderate(request);
    }

    @GetMapping("/logs")
    public List<ModerationLogSummary> getLogs(
            @RequestParam(defaultValue = "all") String filter,
            @RequestParam(defaultValue = "25") int limit,
            @RequestParam(defaultValue = "0") int offset) {
        return repo.listLogs(filter, Math.min(limit, 100), Math.max(offset, 0));
    }

    @PostMapping("/logs/{id}/review")
    public ResponseEntity<Map<String, Object>> reviewLog(
            @PathVariable UUID id,
            @Valid @RequestBody ModeratorReviewRequest request) {
        service.submitModeratorReview(id, request);
        return ResponseEntity.ok(Map.of(
                "status", "recorded",
                "logId", id,
                "promotedToRag", Boolean.TRUE.equals(request.promoteToRag())
        ));
    }

    @GetMapping("/metrics")
    public DashboardMetrics metrics() {
        return repo.getDashboardMetrics();
    }

    @GetMapping("/rag/docs")
    public List<RagDocRecord> listRagDocs() {
        return repo.listAllRagDocs();
    }

    @PostMapping("/rag/docs")
    public Map<String, Object> createRagDoc(@Valid @RequestBody CreateRagDocRequest request) {
        UUID id = service.createRagDocument(request);
        return Map.of("id", id, "status", "created");
    }
}