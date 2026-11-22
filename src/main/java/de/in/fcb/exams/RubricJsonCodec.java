package de.in.fcb.exams;

import java.io.IOException;
import java.util.List;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * JSON serialization helpers for {@link RubricDefinition} and {@link RubricRating}
 * lists stored on {@link TestDefinition} and {@link StudentWork}.
 */
public final class RubricJsonCodec {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private RubricJsonCodec() {
    }

    public static String serializeRubric(RubricDefinition rubric) {
        if (rubric == null) {
            return null;
        }
        try {
            return MAPPER.writeValueAsString(rubric);
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to serialize rubric definition", exception);
        }
    }

    public static RubricDefinition parseRubric(String json) {
        if (json == null || json.isBlank()) {
            return null;
        }
        try {
            return MAPPER.readValue(json, RubricDefinition.class);
        } catch (IOException exception) {
            return null;
        }
    }

    public static String serializeRatings(List<RubricRating> ratings) {
        if (ratings == null || ratings.isEmpty()) {
            return null;
        }
        try {
            return MAPPER.writeValueAsString(ratings);
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to serialize rubric ratings", exception);
        }
    }

    public static List<RubricRating> parseRatings(String json) {
        if (json == null || json.isBlank()) {
            return List.of();
        }
        try {
            return MAPPER.readValue(json, new TypeReference<>() {
            });
        } catch (IOException exception) {
            return List.of();
        }
    }
}
