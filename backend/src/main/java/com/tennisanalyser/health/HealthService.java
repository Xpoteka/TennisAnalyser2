package com.tennisanalyser.health;

import java.sql.Connection;
import java.sql.SQLException;
import javax.sql.DataSource;
import org.springframework.stereotype.Service;

@Service
public class HealthService {

    static final String UP = "UP";
    static final String DOWN = "DOWN";
    private static final int DB_CHECK_TIMEOUT_SECONDS = 2;

    private final DataSource dataSource;

    public HealthService(DataSource dataSource) {
        this.dataSource = dataSource;
    }

    /** The backend itself is up when it can answer; the database is reported separately. */
    public HealthResponse check() {
        return new HealthResponse(UP, "backend", databaseStatus());
    }

    private String databaseStatus() {
        try (Connection connection = dataSource.getConnection()) {
            return connection.isValid(DB_CHECK_TIMEOUT_SECONDS) ? UP : DOWN;
        } catch (SQLException e) {
            return DOWN;
        }
    }
}
