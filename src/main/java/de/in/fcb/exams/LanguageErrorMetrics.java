package de.in.fcb.exams;

import java.io.IOException;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * Computes the weighted internal Fehlerquotient
 * ({@code weightedErrorSum * 100 / wordCount}) and the corresponding
 * Language correctness percentage tier, serializes/parses
 * {@link LanguageError} lists, and renders safe HTML with bold inline error
 * annotations for {@code ReviewDialog}. Never used in student-facing feedback
 * or exports.
 */
public final class LanguageErrorMetrics {

    private static final ObjectMapper MAPPER = new ObjectMapper()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);

    private LanguageErrorMetrics() {
    }

    public record QuotientSummary(
            int wordCount,
            int markedCount,
            double weightedErrorSum,
            double errorQuotient,
            int languageCorrectnessPercent) {}

    public static QuotientSummary compute(String text, List<LanguageError> errors) {
        int words = countWords(text);
        List<LanguageError> safeErrors = errors == null ? List.of() : errors;
        int markedCount = safeErrors.size();
        double weightedSum = 0.0;
        for (LanguageError err : safeErrors) {
            if (err != null) {
                weightedSum += err.effectiveWeight();
            }
        }
        double fq = words > 0 ? (weightedSum * 100.0) / words : 0.0;
        int pct = languageCorrectnessPercent(fq);
        return new QuotientSummary(words, markedCount, weightedSum, fq, pct);
    }

    public static int languageCorrectnessPercent(double errorQuotient) {
        if (errorQuotient <= 2.0) {
            return 100;
        }
        if (errorQuotient <= 4.0) {
            return 80;
        }
        if (errorQuotient <= 6.0) {
            return 60;
        }
        if (errorQuotient <= 8.0) {
            return 40;
        }
        if (errorQuotient <= 10.0) {
            return 20;
        }
        return 0;
    }

    public static int countWords(String text) {
        if (text == null || text.isBlank()) {
            return 0;
        }
        return text.trim().split("\\s+").length;
    }

    public static String serializeErrors(List<LanguageError> errors) {
        try {
            return MAPPER.writeValueAsString(errors == null ? List.of() : errors);
        } catch (IOException ex) {
            throw new IllegalStateException("Failed to serialize language errors", ex);
        }
    }

    public static List<LanguageError> parseErrors(String json) {
        if (json == null || json.isBlank()) {
            return List.of();
        }
        try {
            return MAPPER.readValue(json, new TypeReference<>() {
            });
        } catch (IOException ex) {
            return List.of();
        }
    }

    public static String serializeLineMarkers(List<ScanLineMarker> markers) {
        try {
            return MAPPER.writeValueAsString(markers == null ? List.of() : markers);
        } catch (IOException ex) {
            throw new IllegalStateException("Failed to serialize scan line markers", ex);
        }
    }

    public static List<ScanLineMarker> parseLineMarkers(String json) {
        if (json == null || json.isBlank()) {
            return List.of();
        }
        try {
            return MAPPER.readValue(json, new TypeReference<>() {
            });
        } catch (IOException ex) {
            return List.of();
        }
    }

    public static String renderHighlightedHtml(String text, List<LanguageError> errors) {
        return renderHighlightedHtml(text, errors, null);
    }

    /**
     * Escapes the recognized text as safe HTML, optionally highlights a task's
     * answer section with a soft background, and wraps matched error excerpts
     * in {@code <mark><strong>...</strong> [...]</mark>} tags without matching
     * inside already-inserted HTML tags or bracketed annotations.
     */
    public static String renderHighlightedHtml(
            String text,
            List<LanguageError> errors,
            String activeAnswerExcerpt) {
        if (text == null || text.isEmpty()) {
            return "";
        }
        String html = escapeHtml(text).replace("\r\n", "\n").replace("\n", "<br/>");
        if (activeAnswerExcerpt != null && !activeAnswerExcerpt.isBlank()) {
            html = wrapActiveAnswer(html, activeAnswerExcerpt);
        }
        if (errors == null || errors.isEmpty()) {
            return html;
        }
        for (LanguageError error : errors) {
            if (error == null || error.excerpt() == null || error.excerpt().isBlank()) {
                continue;
            }
            String escapedExcerpt = escapeHtml(error.excerpt().trim());
            if (escapedExcerpt.isEmpty()) {
                continue;
            }
            String style = styleFor(error);
            String label = labelFor(error);
            String annotation = error.correction() != null && !error.correction().isBlank()
                    ? label + ": " + escapeHtml(error.correction())
                    : label;
            html = replaceOutsideTagsAndMarks(html, escapedExcerpt, style, annotation);
        }
        return html;
    }

    private static String wrapActiveAnswer(String html, String activeAnswerExcerpt) {
        String escapedAnswer = escapeHtml(activeAnswerExcerpt.trim())
                .replace("\r\n", "\n")
                .replace("\n", "<br/>");
        String prefix = "<span id=\"active-answer-highlight\" style=\"display:inline-block;width:100%;"
                + "background:rgba(56,189,248,0.16);border-left:3px solid #38bdf8;"
                + "padding:4px 8px;border-radius:4px;\">";
        String suffix = "</span>";

        int exactIdx = html.indexOf(escapedAnswer);
        if (exactIdx >= 0) {
            return html.substring(0, exactIdx)
                    + prefix + escapedAnswer + suffix
                    + html.substring(exactIdx + escapedAnswer.length());
        }
        for (String line : escapedAnswer.split("<br/>")) {
            String trimmed = line.trim();
            if (trimmed.length() >= 18) {
                int idx = html.indexOf(trimmed);
                if (idx >= 0) {
                    html = html.substring(0, idx)
                            + prefix + trimmed + suffix
                            + html.substring(idx + trimmed.length());
                    prefix = "<span style=\"display:inline-block;width:100%;"
                            + "background:rgba(56,189,248,0.16);border-left:3px solid #38bdf8;"
                            + "padding:4px 8px;border-radius:4px;\">";
                }
            }
        }
        return html;
    }

    public static String colorFor(LanguageError error) {
        if (error == null) {
            return "#ef4444";
        }
        String norm = error.type() == null ? "" : error.type().trim().toLowerCase(Locale.ROOT);
        if (error.isPunctuation()) {
            return "#94a3b8";
        }
        if (norm.contains("lexis") || norm.contains("lexik") || norm.contains("omission") || norm.contains("auslass")) {
            return error.effectiveWeight() >= 1.0 ? "#8b5cf6" : "#a78bfa";
        }
        if (norm.contains("gram")) {
            return error.effectiveWeight() >= 1.0 ? "#f59e0b" : "#fbbf24";
        }
        return "#ef4444";
    }

    public static String tooltipFor(LanguageError error) {
        if (error == null) {
            return "";
        }
        String label = labelFor(error);
        if (error.correction() != null && !error.correction().isBlank()) {
            return label + ": " + error.correction().trim();
        }
        if (error.excerpt() != null && !error.excerpt().isBlank()) {
            return label + " (" + error.excerpt().trim() + ")";
        }
        return label;
    }

    private static String styleFor(LanguageError error) {
        String norm = error.type() == null ? "" : error.type().trim().toLowerCase(Locale.ROOT);
        if (error.isPunctuation()) {
            return "background:rgba(148,163,184,0.22);border-bottom:2px dotted #94a3b8;color:inherit;padding:0 2px;border-radius:3px;";
        }
        if (norm.contains("lexis") || norm.contains("lexik") || norm.contains("omission") || norm.contains("auslass")) {
            return error.effectiveWeight() >= 1.0
                    ? "background:rgba(139,92,246,0.32);border-bottom:2px solid #8b5cf6;color:inherit;padding:0 2px;border-radius:3px;"
                    : "background:rgba(139,92,246,0.20);border-bottom:2px dashed #a78bfa;color:inherit;padding:0 2px;border-radius:3px;";
        }
        if (norm.contains("gram")) {
            return error.effectiveWeight() >= 1.0
                    ? "background:rgba(245,158,11,0.34);border-bottom:2px solid #f59e0b;color:inherit;padding:0 2px;border-radius:3px;"
                    : "background:rgba(245,158,11,0.22);border-bottom:2px wavy #fbbf24;color:inherit;padding:0 2px;border-radius:3px;";
        }
        return "background:rgba(239,68,68,0.26);border-bottom:2px solid #ef4444;color:inherit;padding:0 2px;border-radius:3px;";
    }

    private static String labelFor(LanguageError error) {
        String norm = error.type() == null ? "" : error.type().trim().toLowerCase(Locale.ROOT);
        double w = error.effectiveWeight();
        if (error.isPunctuation()) {
            return "Punctuation 0,0";
        }
        if (norm.contains("lexis") || norm.contains("lexik") || norm.contains("omission") || norm.contains("auslass")) {
            return w >= 1.0 ? "Lexis 1,0" : "Lexis 0,5";
        }
        if (norm.contains("gram")) {
            return w >= 1.0 ? "Grammar 1,0" : "Grammar 0,5";
        }
        return "Spelling 0,5";
    }

    private static String replaceOutsideTagsAndMarks(
            String html,
            String target,
            String style,
            String annotation) {
        Pattern pattern = Pattern.compile("(?![^<]*>)(" + Pattern.quote(target) + ")");
        Matcher matcher = pattern.matcher(html);
        if (matcher.find()) {
            String matched = matcher.group(1);
            String replacement = "<mark style=\"" + style + "\"><strong>" + matched + "</strong>"
                    + " <span style=\"opacity:0.85;font-size:0.88em;\">[" + annotation + "]</span></mark>";
            return matcher.replaceFirst(Matcher.quoteReplacement(replacement));
        }
        Pattern ciPattern = Pattern.compile("(?i)(?![^<]*>)(" + Pattern.quote(target) + ")");
        Matcher ciMatcher = ciPattern.matcher(html);
        if (ciMatcher.find()) {
            String matched = ciMatcher.group(1);
            String replacement = "<mark style=\"" + style + "\"><strong>" + matched + "</strong>"
                    + " <span style=\"opacity:0.85;font-size:0.88em;\">[" + annotation + "]</span></mark>";
            return ciMatcher.replaceFirst(Matcher.quoteReplacement(replacement));
        }
        return html;
    }

    private static String escapeHtml(String s) {
        return s.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\"", "&quot;");
    }
}
