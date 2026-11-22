package de.in.fcb.exams;

/**
 * Selected rating step ({@code 1..scaleSteps}, where {@code 1} is best / left)
 * and optional comment for a single {@link RubricCriterion}.
 */
public record RubricRating(String code, int rating, String comment) {
}
