package de.in.fcb.exams;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

/**
 * Vertical position of a numbered handwritten line (in steps of 5) on a
 * scanned student submission page, using normalized {@code 0..1000}
 * coordinates.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record ScanLineMarker(int page, int line, double y) {
}
