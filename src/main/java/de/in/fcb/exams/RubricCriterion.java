package de.in.fcb.exams;

/**
 * Single criterion row inside a structured {@link RubricDefinition} sheet
 * (e.g. {@code code = "1.1"}, {@code category = "Inhalt"}, {@code label = "Gedankenführung..."}).
 */
public record RubricCriterion(String code, String category, String label) {
}
