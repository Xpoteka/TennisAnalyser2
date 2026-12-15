package com.tennisanalyser.health;

/** Answer of {@code GET /api/health}. */
public record HealthResponse(String status, String service, String database) {
}
