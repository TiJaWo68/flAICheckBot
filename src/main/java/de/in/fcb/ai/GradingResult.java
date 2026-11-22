package de.in.fcb.ai;

import java.util.List;

import de.in.fcb.exams.RubricRating;
import de.in.fcb.exams.TaskEvaluation;

/**
 * Structured multimodal or text-based AI grading output including recognized
 * transcription, per-task evaluations, optional rubric ratings, overall
 * feedback, and token consumption metadata.
 */
public record GradingResult(
        String recognizedText,
        String overallFeedback,
        List<TaskEvaluation> tasks,
        int promptTokens,
        int completionTokens,
        String modelUsed,
        List<RubricRating> rubricRatings) {

    public GradingResult(
            String recognizedText,
            String overallFeedback,
            List<TaskEvaluation> tasks,
            int promptTokens,
            int completionTokens,
            String modelUsed) {
        this(recognizedText, overallFeedback, tasks, promptTokens, completionTokens, modelUsed, List.of());
    }
}
