package com.tennisanalyser.health;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.sql.Connection;
import java.sql.SQLException;
import javax.sql.DataSource;
import org.junit.jupiter.api.Test;

class HealthServiceTest {

    private final DataSource dataSource = mock(DataSource.class);
    private final HealthService service = new HealthService(dataSource);

    @Test
    void databaseUpWhenConnectionIsValid() throws SQLException {
        Connection connection = mock(Connection.class);
        when(connection.isValid(2)).thenReturn(true);
        when(dataSource.getConnection()).thenReturn(connection);

        assertThat(service.check()).isEqualTo(new HealthResponse("UP", "backend", "UP"));
    }

    @Test
    void databaseDownWhenConnectionIsInvalid() throws SQLException {
        Connection connection = mock(Connection.class);
        when(connection.isValid(2)).thenReturn(false);
        when(dataSource.getConnection()).thenReturn(connection);

        assertThat(service.check().database()).isEqualTo("DOWN");
    }

    @Test
    void databaseDownWhenNoConnection() throws SQLException {
        when(dataSource.getConnection()).thenThrow(new SQLException("connection refused"));

        HealthResponse response = service.check();

        assertThat(response.status()).isEqualTo("UP");
        assertThat(response.database()).isEqualTo("DOWN");
    }
}
