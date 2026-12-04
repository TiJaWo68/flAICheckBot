package de.in.fcb.exams;

import java.util.Locale;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

/**
 * Single language error detected in a student's recognized text for internal
 * teacher review highlighting (never exported to students).
 *
 * <p>Weights:
 * <ul>
 *   <li>{@code orthography}, {@code grammar_minor}, {@code lexis_minor}: {@code 0.5}</li>
 *   <li>{@code grammar_major}, {@code lexis_major}: {@code 1.0}</li>
 *   <li>{@code punctuation}: {@code 0.0} (highlighted, not counted)</li>
 * </ul>
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record LanguageError(
        String excerpt,
        String type,
        String correction,
        Double weight,
        Integer page,
        Double yMin,
        Double xMin,
        Double yMax,
        Double xMax) {

    public LanguageError(String excerpt, String type, String correction) {
        this(excerpt, type, correction, defaultWeightForType(type), null, null, null, null, null);
    }

    public LanguageError(String excerpt, String type, String correction, Double weight) {
        this(excerpt, type, correction, weight, null, null, null, null, null);
    }

    @JsonIgnore
    public boolean hasScanBox() {
        return page != null && page >= 1
                && yMin != null && xMin != null && yMax != null && xMax != null
                && yMax >= yMin && xMax >= xMin;
    }

    public double effectiveWeight() {
        if (isPunctuation()) {
            return 0.0;
        }
        if (weight != null && weight >= 0.0) {
            return weight;
        }
        return defaultWeightForType(type);
    }

    @JsonIgnore
    public boolean isPunctuation() {
        String norm = normalizedType();
        return norm.contains("punct") || norm.contains("interpunkt");
    }

    public static double defaultWeightForType(String type) {
        if (type == null) {
            return 0.5;
        }
        String norm = type.trim().toLowerCase(Locale.ROOT);
        if (norm.contains("punct") || norm.contains("interpunkt")) {
            return 0.0;
        }
        if (norm.contains("major") || norm.contains("schwer")) {
            return 1.0;
        }
        return 0.5;
    }

    private String normalizedType() {
        return type == null ? "" : type.trim().toLowerCase(Locale.ROOT);
    }
}
