package de.in.fcb.ai;

import java.util.List;

import de.in.fcb.exams.LanguageError;
import de.in.fcb.exams.RubricRating;
import de.in.fcb.exams.ScanLineMarker;
import de.in.fcb.exams.TaskEvaluation;

/**
 * Structured multimodal or text-based AI grading output including recognized
 * transcription, per-task evaluations, optional rubric ratings, detected
 * language errors (for internal teacher review), overall feedback, and token
 * consumption metadata.
 */
public record GradingResult(
        String recognizedText,
        String overallFeedback,
        List<TaskEvaluation> tasks,
        int promptTokens,
        int completionTokens,
        String modelUsed,
        List<RubricRating> rubricRatings,
        List<LanguageError> languageErrors,
        List<ScanLineMarker> scanLineMarkers) {

    public GradingResult(
            String recognizedText,
            String overallFeedback,
            List<TaskEvaluation> tasks,
            int promptTokens,
            int completionTokens,
            String modelUsed) {
        this(recognizedText, overallFeedback, tasks, promptTokens, completionTokens, modelUsed,
                List.of(), List.of(), List.of());
    }

    public GradingResult(
            String recognizedText,
            String overallFeedback,
            List<TaskEvaluation> tasks,
            int promptTokens,
            int completionTokens,
            String modelUsed,
            List<RubricRating> rubricRatings) {
        this(recognizedText, overallFeedback, tasks, promptTokens, completionTokens, modelUsed,
                rubricRatings, List.of(), List.of());
    }

    public GradingResult(
            String recognizedText,
            String overallFeedback,
            List<TaskEvaluation> tasks,
            int promptTokens,
            int completionTokens,
            String modelUsed,
            List<RubricRating> rubricRatings,
            List<LanguageError> languageErrors) {
        this(recognizedText, overallFeedback, tasks, promptTokens, completionTokens, modelUsed,
                rubricRatings, languageErrors, List.of());
    }
}
