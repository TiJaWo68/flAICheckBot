package de.in.fcb.exams;

import java.util.List;

/**
 * Structured grading rubric sheet attached to a {@link TestDefinition}
 * (for example a written Facharbeit evaluation matrix with a 6-step scale).
 */
public record RubricDefinition(
        String title,
        int scaleSteps,
        String scaleLeftLabel,
        String scaleRightLabel,
        String footerNote,
        List<RubricCriterion> criteria) {

    public int effectiveScaleSteps() {
        return scaleSteps >= 2 && scaleSteps <= 10 ? scaleSteps : 6;
    }
}
