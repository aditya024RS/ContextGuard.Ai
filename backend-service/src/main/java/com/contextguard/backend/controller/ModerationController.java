package com.contextguard.backend.controller;

import com.contextguard.backend.dto.ModerationDtos.*;
import com.contextguard.backend.repository.ModerationRepository;
import com.contextguard.backend.service.ModerationOrchestrationService;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.validation.Valid;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.Executor;

@RestController
@RequestMapping("/api/v1")
public class ModerationController {

    private final ModerationOrchestrationService service;
    private final ModerationRepository repo;
    private final Executor sseExecutor;

    public ModerationController(
            ModerationOrchestrationService service,
            ModerationRepository repo,
            @Qualifier("sseTaskExecutor") Executor sseExecutor) {
        this.service = service;
        this.repo = repo;
        this.sseExecutor = sseExecutor;
    }

    @GetMapping("/health")
    public Map<String, Object> health() {
        return Map.of("status", "ok", "service", "contextguard-backend-tier2");
    }

    @GetMapping("/health/stack")
    public StackHealthResponse stackHealth() {
        return service.checkStackHealth();
    }

    @PostMapping("/moderate")
    public ModerateResponse moderate(@Valid @RequestBody ModerateRequest request) {
        return service.moderate(request);
    }

    @PostMapping(value = "/moderate/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter moderateStream(
            @Valid @RequestBody ModerateRequest request,
            HttpServletResponse servletResponse) {
        // Disable proxy/Nginx buffering so each SSE stage flushes immediately
        servletResponse.setHeader("Cache-Control", "no-cache, no-transform");
        servletResponse.setHeader("X-Accel-Buffering", "no");

        SseEmitter emitter = new SseEmitter(60_000L);
        sseExecutor.execute(() -> {
            try {
                service.moderateWithStream(request, (eventName, payload) -> {
                    try {
                        emitter.send(SseEmitter.event()
                                .name(eventName)
                                .data(payload, MediaType.APPLICATION_JSON));
                    } catch (IOException ioEx) {
                        throw new UncheckedIOException(ioEx);
                    }
                });
                emitter.complete();
            } catch (UncheckedIOException clientDisconnected) {
                emitter.complete();
            } catch (Exception ex) {
                try {
                    emitter.send(SseEmitter.event()
                            .name("error")
                            .data(Map.of("message", ex.getMessage() != null ? ex.getMessage() : "Stream failed"),
                                    MediaType.APPLICATION_JSON));
                } catch (IOException ignored) {}
                emitter.completeWithError(ex);
            }
        });
        return emitter;
    }

    @GetMapping("/logs")
    public List<ModerationLogSummary> getLogs(
            @RequestParam(defaultValue = "all") String filter,
            @RequestParam(defaultValue = "25") int limit,
            @RequestParam(defaultValue = "0") int offset) {
        return repo.listLogs(filter, Math.min(limit, 100), Math.max(offset, 0));
    }

    @GetMapping("/logs/{id}")
    public ResponseEntity<ModerationLogDetail> getLogDetail(@PathVariable UUID id) {
        return repo.findLogDetailById(id)
                .map(ResponseEntity::ok)
                .orElseGet(() -> ResponseEntity.notFound().build());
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