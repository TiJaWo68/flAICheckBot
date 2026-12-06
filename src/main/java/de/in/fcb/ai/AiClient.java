package de.in.fcb.ai;

import java.io.IOException;
import java.math.BigDecimal;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import org.springframework.stereotype.Service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import de.in.fcb.exams.LanguageError;
import de.in.fcb.exams.RedactionBox;
import de.in.fcb.exams.RubricCriterion;
import de.in.fcb.exams.RubricDefinition;
import de.in.fcb.exams.RubricRating;
import de.in.fcb.exams.ScanLineMarker;
import de.in.fcb.exams.TaskEvaluation;
import de.in.fcb.exams.TestDefinition;
import de.in.fcb.exams.TestTask;

/**
 * OpenAI-compatible AI client for model discovery, document task extraction,
 * and multimodal handwriting recognition + exam grading across Google AI Studio
 * (Gemini), OpenAI, and self-hosted endpoints.
 */
@Service
public class AiClient {

    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(10);
    private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(120);

    private final HttpClient httpClient;
    private final ObjectMapper objectMapper = new ObjectMapper();

    public AiClient() {
        this(HttpClient.newBuilder().connectTimeout(CONNECT_TIMEOUT).build());
    }

    AiClient(HttpClient httpClient) {
        this.httpClient = httpClient;
    }

    /**
     * Verifies reachability and credentials against {@code GET {baseUrl}/models}.
     */
    public void testConnection(AiConfig config) {
        if (config == null || !config.isConfigured()) {
            throw new IllegalStateException("AI configuration is incomplete");
        }
        listModels(config);
    }

    /**
     * Queries available model identifiers from {@code GET {baseUrl}/models}.
     * Normalizes optional {@code models/} prefixes returned by Gemini endpoints.
     */
    public List<String> listModels(AiConfig config) {
        if (config == null || !config.canQueryModels()) {
            throw new IllegalStateException("AI endpoint URL or API key is incomplete");
        }
        HttpRequest.Builder builder = HttpRequest.newBuilder()
                .uri(URI.create(config.normalizedBaseUrl() + "/models"))
                .timeout(CONNECT_TIMEOUT)
                .GET();
        String apiKey = config.effectiveApiKey();
        if (!apiKey.isBlank()) {
            builder.header("Authorization", "Bearer " + apiKey);
        }
        try {
            HttpResponse<String> response = httpClient.send(builder.build(), HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IllegalStateException("HTTP " + response.statusCode() + ": " + truncate(response.body()));
            }
            return parseModelIds(response.body());
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Model query interrupted", exception);
        } catch (IOException exception) {
            throw new IllegalStateException("Model query failed: " + exception.getMessage(), exception);
        }
    }

    /**
     * Extracts structured exam tasks and point allocations from raw document
     * text using the configured AI model.
     */
    public List<ExtractedTask> extractTasksFromText(AiConfig config, String documentText, String language) {
        requireConfigured(config);
        if (documentText == null || documentText.isBlank()) {
            throw new IllegalArgumentException("Document text must not be blank");
        }

        String systemPrompt = """
                You are an experienced foreign-language teacher. Parse the supplied exam text and extract the individual tasks.
                Return ONLY valid JSON with shape:
                {
                  "tasks": [
                    {
                      "position": 1,
                      "title": "Short task title",
                      "taskText": "Full prompt / question for the student",
                      "referenceText": "Expected solution or answer key if present in the text, else empty string",
                      "gradingHints": "Grading criteria or hints if present, else empty string",
                      "maxPoints": 10.0
                    }
                  ]
                }
                If point totals are missing, estimate sensible points (default 10.0). Preserve original language of the tasks.
                """;

        String userPrompt = "Target foreign language: " + (language == null ? "EN" : language)
                + "\n\nExam document text:\n" + documentText;

        String rawResponse = sendChatCompletion(config, buildTextPayloadMap(config, systemPrompt, userPrompt, 0.1));
        try {
            return parseExtractedTasksResponse(rawResponse);
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to parse extracted tasks JSON: " + exception.getMessage(), exception);
        }
    }

    /**
     * Grades a digital text submission (e.g. an imported {@code .docx} term
     * paper / Facharbeit) directly without an OCR step, using only the
     * pseudonymized {@code studentExternalId}.
     */
    public GradingResult gradeStudentWorkText(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            String studentExternalId,
            String submissionText) {
        return gradeStudentWorkText(config, test, tasks, null, studentExternalId, submissionText);
    }

    /**
     * Grades a digital text submission (e.g. an imported {@code .docx} term
     * paper / Facharbeit) directly without an OCR step, optionally filling out
     * a structured {@link RubricDefinition}.
     */
    public GradingResult gradeStudentWorkText(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            String submissionText) {
        return gradeStudentWorkText(config, test, tasks, rubric, studentExternalId, submissionText, false);
    }

    public GradingResult gradeStudentWorkText(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            String submissionText,
            boolean feedbackInTargetLanguage) {
        requireConfigured(config);
        if (test == null) {
            throw new IllegalArgumentException("Test definition is required");
        }
        if (tasks == null || tasks.isEmpty()) {
            throw new IllegalArgumentException("At least one test task is required for grading");
        }
        if (submissionText == null || submissionText.isBlank()) {
            throw new IllegalArgumentException("Submission text must not be blank");
        }

        try {
            String requestJson = buildTextGradingRequestJson(
                    config, test, tasks, rubric, studentExternalId, submissionText, feedbackInTargetLanguage);
            String rawResponse = sendChatCompletionJson(config, requestJson);
            return parseGradingResponse(rawResponse, tasks, config.normalizedModel());
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to process AI grading response: " + exception.getMessage(), exception);
        }
    }

    public GradingResult gradeStudentWork(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            String studentExternalId,
            List<byte[]> pagePngBytes) {
        return gradeStudentWork(config, test, tasks, null, studentExternalId, pagePngBytes);
    }

    /**
     * Performs multimodal handwriting transcription and task-by-task grading on
     * scanned student pages (plus optional rubric rating) using only the
     * pseudonymized {@code studentExternalId}.
     */
    public GradingResult gradeStudentWork(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            List<byte[]> pagePngBytes) {
        return gradeStudentWork(config, test, tasks, rubric, studentExternalId, pagePngBytes, false);
    }

    public GradingResult gradeStudentWork(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            List<byte[]> pagePngBytes,
            boolean feedbackInTargetLanguage) {
        requireConfigured(config);
        if (test == null) {
            throw new IllegalArgumentException("Test definition is required");
        }
        if (tasks == null || tasks.isEmpty()) {
            throw new IllegalArgumentException("At least one test task is required for grading");
        }
        if (pagePngBytes == null || pagePngBytes.isEmpty()) {
            throw new IllegalArgumentException("At least one scanned page is required");
        }

        try {
            String requestJson = buildGradingRequestJson(
                    config, test, tasks, rubric, studentExternalId, pagePngBytes, feedbackInTargetLanguage);
            String rawResponse = sendChatCompletionJson(config, requestJson);
            return parseGradingResponse(rawResponse, tasks, config.normalizedModel());
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to process AI grading response: " + exception.getMessage(), exception);
        }
    }

    /**
     * Extracts a structured written-paper evaluation rubric from raw document
     * text (for example from an uploaded {@code .pdf} rubric sheet).
     */
    public RubricDefinition extractRubricFromText(AiConfig config, String documentText) {
        requireConfigured(config);
        if (documentText == null || documentText.isBlank()) {
            throw new IllegalArgumentException("Document text must not be blank");
        }

        String systemPrompt = """
                Extract the evaluation rubric / grading criteria matrix for the WRITTEN paper (schriftliche Ausarbeitung / Facharbeit) from the supplied document text.
                IMPORTANT: Ignore any timeline/checklist tables and ignore any oral presentation / Kolloquium tables.
                Return ONLY valid JSON matching this schema:
                {
                  "title": "Bewertungskriterien der schriftlichen Ausarbeitung",
                  "scaleSteps": 6,
                  "scaleLeftLabel": "Trifft über die Maßen zu",
                  "scaleRightLabel": "Trifft gar nicht zu",
                  "footerNote": "Optional note such as weighting rule or empty string",
                  "criteria": [
                    {
                      "code": "1.1",
                      "category": "Inhalt",
                      "label": "Full criterion description"
                    }
                  ]
                }
                """;
        String rawResponse = sendChatCompletion(
                config, buildTextPayloadMap(config, systemPrompt, "Document text:\n" + documentText, 0.1));
        try {
            return parseExtractedRubricResponse(rawResponse);
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to parse extracted rubric JSON: " + exception.getMessage(), exception);
        }
    }

    /**
     * Performs verbatim 1:1 handwriting transcription across scanned page images
     * without autocorrecting student errors, annotating illegible words as
     * {@code [unleserlich]}.
     */
    public TranscriptionResult transcribeHandwriting(
            AiConfig config,
            List<byte[]> pagePngBytes,
            String language) {
        requireConfigured(config);
        if (pagePngBytes == null || pagePngBytes.isEmpty()) {
            throw new IllegalArgumentException("At least one scanned page is required");
        }

        try {
            String requestJson = buildTranscriptionRequestJson(config, pagePngBytes, language);
            String rawResponse = sendChatCompletionJson(config, requestJson);
            return parseTranscriptionResponse(rawResponse, config.normalizedModel());
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to process AI transcription response: " + exception.getMessage(),
                    exception);
        }
    }

    String buildTranscriptionRequestJson(
            AiConfig config,
            List<byte[]> pagePngBytes,
            String language) throws IOException {
        String systemPrompt = """
                You are a forensic handwriting transcription engine for foreign-language school exams.
                Your ONLY task is to transcribe the handwritten text from the scanned page image(s) 1:1 into digital text.
                CRITICAL RULES:
                1. VERBATIM ERROR PRESERVATION: Copy every word, letter, spelling mistake, grammar error, wrong capitalization, and punctuation error 1:1 EXACTLY as written by the student. NEVER autocorrect or improve the student's text.
                2. CROSSED-OUT TEXT: Ignore words or letters that the student visibly crossed out / struck through.
                3. UNCERTAINTY / ILLEGIBLE WORDS: If a word or segment is genuinely illegible, do NOT guess or silently invent a correction. Write [unleserlich] at that exact position in "recognizedText" and add a short description in "illegibleSegments".
                4. LINE & PARAGRAPH STRUCTURE: Preserve line breaks and task numbering as written.
                Return ONLY valid JSON matching this schema:
                {
                  "recognizedText": "Exact 1:1 verbatim transcription including all student mistakes and [unleserlich] markers",
                  "illegibleSegments": ["optional context around each [unleserlich] occurrence"]
                }
                """;

        String userText = "Target language: " + (language == null || language.isBlank() ? "EN" : language.trim())
                + "\nTranscribe the attached handwritten page(s) 1:1 verbatim without correcting student errors.";
        return buildMultimodalPayload(config, systemPrompt, userText, pagePngBytes, 0.0);
    }

    /**
     * Reads the handwritten word(s) inside a small cropped scan selection image
     * 1:1 verbatim (preserving spelling mistakes), returning an empty string if
     * no legible text is present.
     */
    public String readHandwrittenSnippet(AiConfig config, byte[] croppedPngBytes) {
        if (config == null || !config.isConfigured() || croppedPngBytes == null || croppedPngBytes.length == 0) {
            return "";
        }
        try {
            String systemPrompt = """
                    Read the handwritten word(s) in the attached cropped image 1:1 verbatim (preserving any student spelling mistakes).
                    Return ONLY valid JSON: {"text": "exact handwritten text or empty string if none"}
                    """;
            String requestJson = buildMultimodalPayload(
                    config,
                    systemPrompt,
                    "Transcribe the handwritten word(s) in this selection.",
                    List.of(croppedPngBytes),
                    0.0);
            String rawResponse = sendChatCompletionJson(config, requestJson);
            JsonNode parsed = extractAssistantJson(objectMapper.readTree(rawResponse));
            return parsed.path("text").asText("").trim();
        } catch (Exception ex) {
            return "";
        }
    }

    public record ScanPageHeaderAnalysis(
            int pageIndex,
            boolean newExamStart,
            String detectedStudentName,
            RedactionBox suggestedNameRedaction) {}

    /**
     * Inspects scanned exam pages (in batches) to detect where a new student's
     * exam starts, extract the student's name from the page header, and propose
     * normalized coordinates for redacting the name before grading.
     */
    public List<ScanPageHeaderAnalysis> analyzeScanHeaders(
            AiConfig config,
            List<byte[]> pagePngBytes,
            List<String> knownStudentNames) {
        requireConfigured(config);
        if (pagePngBytes == null || pagePngBytes.isEmpty()) {
            return List.of();
        }
        final int batchSize = 12;
        List<ScanPageHeaderAnalysis> all = new ArrayList<>(pagePngBytes.size());
        for (int start = 0; start < pagePngBytes.size(); start += batchSize) {
            int end = Math.min(pagePngBytes.size(), start + batchSize);
            List<byte[]> slice = pagePngBytes.subList(start, end);
            try {
                String requestJson = buildHeaderAnalysisRequestJson(config, slice, start, knownStudentNames);
                String rawResponse = sendChatCompletionJson(config, requestJson);
                all.addAll(parseHeaderAnalysisResponse(rawResponse, start, slice.size()));
            } catch (IOException exception) {
                throw new IllegalStateException(
                        "Failed to analyze scan headers: " + exception.getMessage(), exception);
            }
        }
        return all;
    }

    String buildHeaderAnalysisRequestJson(
            AiConfig config,
            List<byte[]> slicePngBytes,
            int startOffset,
            List<String> knownStudentNames) throws IOException {
        String systemPrompt = """
                You analyze scanned school exam pages in order to split a batch into individual student exams, read the student's name from the page header, and propose a normalized redaction rectangle covering the student's name/personal header.
                For EACH attached page (0-based index relative to this batch), determine:
                1. "newExamStart": true if this page clearly starts a new student's exam (e.g. has a name/class/date header, cover sheet, or "Aufgabe 1" / "Name:" at the top; page 0 of the whole document is normally true unless it's clearly a continuation).
                2. "detectedStudentName": the student's name written in the header (empty string "" if no name is visible or it is a continuation page). If a list of known class students is provided and the handwriting closely matches one of them, prefer that exact spelling.
                3. "redactionBox": normalized coordinates { "x": 0.0..1.0, "y": 0.0..1.0, "width": 0.0..1.0, "height": 0.0..1.0 } tightly covering the handwritten/printed student name (and optional class/date line) on that page, or null if no personal name is visible. Add a small safety margin around the name so nothing leaks.
                Return ONLY valid JSON matching this schema:
                {
                  "pages": [
                    {
                      "pageIndex": 0,
                      "newExamStart": true,
                      "detectedStudentName": "Max Mustermann",
                      "redactionBox": { "x": 0.05, "y": 0.03, "width": 0.45, "height": 0.08 }
                    }
                  ]
                }
                """;
        StringBuilder userText = new StringBuilder();
        userText.append("Pages in this batch: ").append(slicePngBytes.size())
                .append(" (batch start offset in document: ").append(startOffset).append(").");
        if (knownStudentNames != null && !knownStudentNames.isEmpty()) {
            userText.append("\nKnown students in class (for handwriting disambiguation):\n")
                    .append(String.join("\n", knownStudentNames));
        }
        return buildMultimodalPayload(config, systemPrompt, userText.toString(), slicePngBytes, 0.0);
    }

    List<ScanPageHeaderAnalysis> parseHeaderAnalysisResponse(
            String rawResponse,
            int startOffset,
            int expectedCount) throws IOException {
        JsonNode root = extractAssistantJson(rawResponse);
        JsonNode pagesNode = root.path("pages");
        Map<Integer, ScanPageHeaderAnalysis> byLocalIdx = new LinkedHashMap<>();
        if (pagesNode.isArray()) {
            for (JsonNode node : pagesNode) {
                int localIdx = node.path("pageIndex").asInt(-1);
                if (localIdx < 0 || localIdx >= expectedCount) {
                    continue;
                }
                boolean newStart = node.path("newExamStart").asBoolean(localIdx == 0 && startOffset == 0);
                String name = node.path("detectedStudentName").asText("").trim();
                RedactionBox box = parseRedactionBox(node.path("redactionBox"));
                byLocalIdx.put(localIdx, new ScanPageHeaderAnalysis(startOffset + localIdx, newStart, name, box));
            }
        }
        List<ScanPageHeaderAnalysis> result = new ArrayList<>(expectedCount);
        for (int i = 0; i < expectedCount; i++) {
            ScanPageHeaderAnalysis parsed = byLocalIdx.get(i);
            if (parsed == null) {
                parsed = new ScanPageHeaderAnalysis(startOffset + i, i == 0 && startOffset == 0, "", null);
            }
            result.add(parsed);
        }
        return result;
    }

    private RedactionBox parseRedactionBox(JsonNode boxNode) {
        if (boxNode == null || boxNode.isMissingNode() || boxNode.isNull() || !boxNode.isObject()) {
            return null;
        }
        double x = clamp01(boxNode.path("x").asDouble(0.0));
        double y = clamp01(boxNode.path("y").asDouble(0.0));
        double w = clamp01(boxNode.path("width").asDouble(0.0));
        double h = clamp01(boxNode.path("height").asDouble(0.0));
        if (w <= 0.005 || h <= 0.005) {
            return null;
        }
        return new RedactionBox(x, y, Math.min(w, 1.0 - x), Math.min(h, 1.0 - y));
    }

    private double clamp01(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    String buildGradingRequestJson(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            String studentExternalId,
            List<byte[]> pagePngBytes) throws IOException {
        return buildGradingRequestJson(config, test, tasks, null, studentExternalId, pagePngBytes);
    }

    String buildGradingRequestJson(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            List<byte[]> pagePngBytes) throws IOException {
        return buildGradingRequestJson(config, test, tasks, rubric, studentExternalId, pagePngBytes, false);
    }

    String buildGradingRequestJson(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            List<byte[]> pagePngBytes,
            boolean feedbackInTargetLanguage) throws IOException {
        String langDirective = describeFeedbackLanguage(test, feedbackInTargetLanguage);
        String systemPrompt = """
                You are an experienced, fair foreign-language teacher evaluating a handwritten student exam from scanned page images.
                Read every handwritten answer carefully across all pages, match each answer to its corresponding task, transcribe it 1:1 verbatim, and grade it against the reference solution and grading hints.
                CRITICAL TRANSCRIPTION RULES (for both "recognizedText" and each task's "recognizedAnswer"):
                - Copy every word, spelling mistake, grammar error, wrong capitalization, and punctuation error 1:1 EXACTLY as written by the student. NEVER autocorrect or improve student errors in the transcription.
                - Ignore words or letters visibly crossed out / struck through by the student.
                - If a word is genuinely illegible, do NOT guess or silently correct it — write [unleserlich] at that exact position instead.
                Give helpful, constructive feedback __LANG__ pointing out grammar, vocabulary, spelling, and content errors.
                Never award more than maxPoints or less than 0 for any task.
                Additionally, list EVERY language error found in "recognizedText" inside "languageErrors" using these exact categories and weights:
                - "orthography" (weight 0.5): spelling errors
                - "grammar_minor" (weight 0.5): minor grammar errors
                - "lexis_minor" (weight 0.5): minor lexical/word-choice errors or minor omissions (missing words)
                - "grammar_major" (weight 1.0): severe grammar errors
                - "lexis_major" (weight 1.0): severe lexical/word-choice errors or severe omissions (missing words)
                - "punctuation" (weight 0.0): punctuation errors (highlighted for the teacher, NOT counted in the error quotient)
                Use the exact erroneous word/short phrase (or adjacent word for an omission/punctuation) as "excerpt", plus "type", "weight", a brief "correction" written __LANG__, the 1-based "page" index, and "box": [yMin, xMin, yMax, xMax] in normalized 0..1000 coordinates of that exact page image.
                CRITICAL BOUNDING BOX ACCURACY: [yMin, xMin, yMax, xMax] MUST tightly hug ONLY the actual handwritten ink strokes of that specific word/phrase on that page — NEVER include blank whitespace below the line and NEVER shift yMin/yMax down onto the next line. yMax must sit directly on the ink baseline of the letters of that word.
                Additionally, include "lineMarkers": an array marking every 5th handwritten line per page (restarting at line 1 on each new page, so line 5, 10, 15, ... on page 1, and line 5, 10, 15, ... on page 2, etc.) with {"page": 1, "line": 5, "y": 240} using normalized 0..1000 vertical coordinates on that page.
                IMPORTANT: Do NOT mention the error quotient (Fehlerquotient) or percentages derived from it in "overallFeedback" or any task's "feedback" — error-quotient metrics are strictly for internal teacher display, never for student feedback.
                If a Rubric is provided in the prompt, also evaluate every rubric criterion in "rubricRatings" using integer rating 1 (best / left) to scaleSteps (worst / right).
                Return ONLY valid JSON matching this schema:
                {
                  "recognizedText": "Complete 1:1 verbatim transcription of the student's work across all pages (preserving all mistakes and [unleserlich] markers)",
                  "overallFeedback": "Substantive overall summary and constructive feedback __LANG__",
                  "tasks": [
                    {
                      "position": 1,
                      "taskTitle": "Task title",
                      "recognizedAnswer": "1:1 verbatim transcribed student answer for this task",
                      "awardedPoints": 7.5,
                      "maxPoints": 10.0,
                      "feedback": "Task-specific grading explanation __LANG__",
                      "errorAnnotations": "Key grammar/vocabulary/spelling notes __LANG__ or empty string"
                    }
                  ],
                  "rubricRatings": [
                    {
                      "code": "1.1",
                      "rating": 2,
                      "comment": "Brief justification __LANG__"
                    }
                  ],
                  "languageErrors": [
                    {
                      "excerpt": "exact erroneous word or short phrase from recognizedText",
                      "type": "orthography",
                      "weight": 0.5,
                      "correction": "brief correction __LANG__",
                      "page": 1,
                      "box": [210, 145, 235, 260]
                    }
                  ],
                  "lineMarkers": [
                    {
                      "page": 1,
                      "line": 5,
                      "y": 240
                    }
                  ]
                }
                """.replace("__LANG__", langDirective);

        List<Map<String, Object>> taskSpecs = buildTaskSpecs(tasks);

        StringBuilder userText = new StringBuilder();
        userText.append("Exam: ").append(test.getTitle())
                .append("\nTarget language: ").append(test.getForeignLanguage())
                .append("\nGrade level: ").append(test.getGradeLevel() != null ? test.getGradeLevel() : "-")
                .append("\nPseudonymized student ID: ").append(studentExternalId != null ? studentExternalId : "unknown")
                .append("\nTasks:\n").append(objectMapper.writeValueAsString(taskSpecs));
        appendRubricPrompt(userText, rubric);

        return buildMultimodalPayload(config, systemPrompt, userText.toString(), pagePngBytes, 0.1);
    }

    String buildTextGradingRequestJson(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            String studentExternalId,
            String submissionText) throws IOException {
        return buildTextGradingRequestJson(config, test, tasks, null, studentExternalId, submissionText);
    }

    String buildTextGradingRequestJson(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            String submissionText) throws IOException {
        return buildTextGradingRequestJson(
                config, test, tasks, rubric, studentExternalId, submissionText, false);
    }

    String buildTextGradingRequestJson(
            AiConfig config,
            TestDefinition test,
            List<TestTask> tasks,
            RubricDefinition rubric,
            String studentExternalId,
            String submissionText,
            boolean feedbackInTargetLanguage) throws IOException {
        String langDirective = describeFeedbackLanguage(test, feedbackInTargetLanguage);
        String systemPrompt = """
                You are an experienced, fair teacher evaluating a digitally submitted student paper / Facharbeit.
                No OCR is required because the full digital text is provided directly.
                Evaluate the submission carefully against the defined rubric tasks and grading hints.
                IMPORTANT RULES:
                - A paper in a foreign-language course (such as EN) may legitimately be written in German and/or cover a self-chosen topic by the student. Always evaluate in the actual language and topic of the submission against the supplied rubric and grading hints.
                - Page numbers in a table of contents (Inhaltsverzeichnis) can be misleading because layout, large empty gaps, images, or manual page breaks are not visible in plain extracted text. NEVER accept page-count requirements (e.g. "5-7 Seiten Hauptteil") based solely on the table of contents. Always verify length/scope against the actual word and character volume of the body text (excluding cover page, table of contents, bibliography, and appendix; as a rule of thumb, 1 standard page in 12pt / 1.5 line spacing is roughly 300-350 words or ~2,000-2,500 characters).
                - If a target page/word range is specified and the body text falls WITHIN that range (anywhere from the minimum to the maximum — the lower bound is fully sufficient and no worse than the upper bound), the length requirement is completely fulfilled: do NOT deduct points for length and do NOT mention word count or page length in the feedback at all; focus 100% on content and quality.
                - ONLY when a target page/word count is specified and the body text falls noticeably BELOW the minimum or noticeably ABOVE the maximum: apply a proportional point deduction corresponding to the deviation (e.g., if ~20-30% of the minimum required body length is missing, reduce the achievable score by roughly 20-30% rather than a token 5% deduction, and lower any related scope/form rubric criterion accordingly) and note this in a SINGLE brief sentence (no multi-sentence length commentary). If no length requirement is defined, do not penalize or comment on length.
                - Keep "recognizedText" as an empty string "" (the digital text is already stored).
                - In "recognizedAnswer", quote or summarize the relevant section(s) of the student's paper for each task.
                - Provide substantive, in-depth, evidence-based feedback __LANG__ — NEVER thin or generic summaries. Thoroughly evaluate the research question/thesis, depth of analysis vs. mere description, line of argumentation, factual precision, logical coherence, use of evidence/sources, and critical reflection, referencing concrete chapters, arguments, and gaps from the student's paper. Never award more than maxPoints or less than 0 for any task.
                - Additionally, list EVERY language error found in the student's text inside "languageErrors" using these exact categories and weights:
                  "orthography" (0.5), "grammar_minor" (0.5), "lexis_minor" (0.5, including minor missing-word omissions), "grammar_major" (1.0), "lexis_major" (1.0, including severe missing-word omissions), "punctuation" (0.0, highlighted only, not counted). Use the exact erroneous word/short phrase as "excerpt", plus "type", "weight", and a brief "correction" written __LANG__.
                - IMPORTANT: Do NOT mention the error quotient (Fehlerquotient) or percentages derived from it in "overallFeedback" or any task's "feedback" — error-quotient metrics are strictly for internal teacher display, never for student feedback.
                - If a Rubric is provided in the prompt, ALSO evaluate EVERY rubric criterion in "rubricRatings" using integer rating 1 (best / left) to scaleSteps (worst / right).
                Return ONLY valid JSON matching this schema:
                {
                  "recognizedText": "",
                  "overallFeedback": "Substantive, constructive overall evaluation __LANG__ (strengths, content/methodological weaknesses, concrete next steps)",
                  "tasks": [
                    {
                      "position": 1,
                      "taskTitle": "Task title",
                      "recognizedAnswer": "Relevant excerpt or brief reference from the paper",
                      "awardedPoints": 7.5,
                      "maxPoints": 10.0,
                      "feedback": "Detailed, criterion-referenced content and argumentation analysis __LANG__ citing specific strengths and gaps from the paper",
                      "errorAnnotations": "Concrete language, citation, structure, or factual notes __LANG__, or empty string"
                    }
                  ],
                  "rubricRatings": [
                    {
                      "code": "1.1",
                      "rating": 2,
                      "comment": "Brief justification __LANG__"
                    }
                  ],
                  "languageErrors": [
                    {
                      "excerpt": "exact erroneous word or short phrase from recognizedText",
                      "type": "orthography",
                      "weight": 0.5,
                      "correction": "brief correction __LANG__",
                      "page": 1,
                      "box": [210, 145, 235, 260]
                    }
                  ],
                  "lineMarkers": [
                    {
                      "page": 1,
                      "line": 5,
                      "y": 240
                    }
                  ]
                }
                """.replace("__LANG__", langDirective);

        List<Map<String, Object>> taskSpecs = buildTaskSpecs(tasks);
        StringBuilder userText = new StringBuilder();
        userText.append("Assessment / Facharbeit: ").append(test.getTitle())
                .append("\nSubject / course language setting: ").append(test.getForeignLanguage())
                .append("\nGrade level: ").append(test.getGradeLevel() != null ? test.getGradeLevel() : "-")
                .append("\nPseudonymized student ID: ").append(studentExternalId != null ? studentExternalId : "unknown")
                .append("\nRubric / Tasks:\n").append(objectMapper.writeValueAsString(taskSpecs));
        appendRubricPrompt(userText, rubric);
        TextMetrics metrics = analyzeTextMetrics(submissionText);
        userText.append("\nExtracted text metrics (layout/whitespace stripped): ")
                .append(metrics.totalWords()).append(" words total, ")
                .append(metrics.totalChars()).append(" characters total");
        if (metrics.estimatedMainBodyWords() != null) {
            userText.append("; estimated Hauptteil/main body (excluding cover, TOC, Einleitung, Fazit, bibliography, appendix): ~")
                    .append(metrics.estimatedMainBodyWords()).append(" words");
        }
        userText.append("\n\nStudent submission text:\n").append(submissionText);

        return objectMapper.writeValueAsString(buildTextPayloadMap(config, systemPrompt, userText.toString(), 0.1));
    }

    record TextMetrics(int totalWords, int totalChars, Integer estimatedMainBodyWords) {}

    TextMetrics analyzeTextMetrics(String text) {
        if (text == null || text.isBlank()) {
            return new TextMetrics(0, 0, null);
        }
        int totalWords = countWords(text);
        int totalChars = text.length();
        String[] lines = text.split("\\R");
        int introIdx = -1;
        int mainStartIdx = -1;
        int mainEndIdx = -1;

        for (int i = 0; i < lines.length; i++) {
            String trimmed = lines[i].trim();
            if (trimmed.isEmpty() || isTocLine(trimmed)) {
                continue;
            }
            String normalized = normalizeHeading(trimmed);
            if (introIdx < 0 && isIntroHeading(normalized)) {
                introIdx = i;
                continue;
            }
            if (introIdx >= 0 && mainStartIdx < 0 && i > introIdx + 1 && isHeadingCandidate(trimmed)) {
                mainStartIdx = i;
            }
            if (introIdx >= 0 && (isConclusionHeading(normalized) || isBackMatterHeading(normalized))) {
                mainEndIdx = i;
                break;
            }
        }

        Integer mainBodyWords = null;
        if (mainStartIdx >= 0 && (mainEndIdx < 0 || mainEndIdx > mainStartIdx)) {
            int end = mainEndIdx > mainStartIdx ? mainEndIdx : lines.length;
            StringBuilder body = new StringBuilder();
            for (int i = mainStartIdx; i < end; i++) {
                body.append(lines[i]).append('\n');
            }
            int words = countWords(body.toString());
            if (words > 0) {
                mainBodyWords = words;
            }
        }
        return new TextMetrics(totalWords, totalChars, mainBodyWords);
    }

    private boolean isTocLine(String trimmed) {
        return trimmed.matches(".*\\s\\d{1,3}$");
    }

    private String normalizeHeading(String trimmed) {
        return trimmed.replaceFirst("^\\d+(?:\\.\\d+)*\\.?\\s*", "")
                .toLowerCase(Locale.ROOT)
                .trim();
    }

    private boolean isIntroHeading(String normalized) {
        return normalized.equals("einleitung") || normalized.equals("introduction") || normalized.equals("vorwort");
    }

    private boolean isConclusionHeading(String normalized) {
        return normalized.equals("fazit") || normalized.equals("schluss")
                || normalized.equals("schlussfolgerung") || normalized.equals("zusammenfassung")
                || normalized.equals("conclusion") || normalized.equals("summary");
    }

    private boolean isBackMatterHeading(String normalized) {
        return normalized.equals("anhang") || normalized.equals("material") || normalized.equals("materialien")
                || normalized.equals("literaturverzeichnis") || normalized.equals("quellenverzeichnis")
                || normalized.equals("bildquellenverzeichnis") || normalized.equals("abbildungsverzeichnis")
                || normalized.equals("tabellenverzeichnis") || normalized.equals("versicherung")
                || normalized.equals("selbstständigkeitserklärung") || normalized.equals("selbständigkeitserklärung")
                || normalized.equals("eigenständigkeitserklärung") || normalized.equals("bibliography")
                || normalized.equals("references") || normalized.equals("appendix");
    }

    private boolean isHeadingCandidate(String trimmed) {
        if (trimmed.length() < 3 || trimmed.length() > 75) {
            return false;
        }
        char last = trimmed.charAt(trimmed.length() - 1);
        return last != '.' && last != '!' && last != '?' && last != ',' && last != ';' && last != ':';
    }

    private int countWords(String text) {
        if (text == null || text.isBlank()) {
            return 0;
        }
        return text.trim().split("\\s+").length;
    }

    private String describeFeedbackLanguage(TestDefinition test, boolean feedbackInTargetLanguage) {
        if (!feedbackInTargetLanguage || test == null || test.getForeignLanguage() == null) {
            return "in German";
        }
        return switch (test.getForeignLanguage()) {
            case EN -> "EXCLUSIVELY in English (NEVER in German)";
            case FR -> "EXCLUSIVELY in French (NEVER in German)";
            case ES -> "EXCLUSIVELY in Spanish (NEVER in German)";
            case DE -> "in German";
            default -> "EXCLUSIVELY in " + test.getForeignLanguage().name() + " (NEVER in German)";
        };
    }

    private void appendRubricPrompt(StringBuilder userText, RubricDefinition rubric) throws IOException {
        if (rubric == null || rubric.criteria() == null || rubric.criteria().isEmpty()) {
            return;
        }
        userText.append("\n\nEvaluation Rubric Sheet (scale 1 = ")
                .append(rubric.scaleLeftLabel() != null ? rubric.scaleLeftLabel() : "best")
                .append(" .. ").append(rubric.effectiveScaleSteps()).append(" = ")
                .append(rubric.scaleRightLabel() != null ? rubric.scaleRightLabel() : "worst")
                .append("):\n")
                .append(objectMapper.writeValueAsString(rubric.criteria()));
    }

    private List<Map<String, Object>> buildTaskSpecs(List<TestTask> tasks) {
        List<Map<String, Object>> taskSpecs = new ArrayList<>();
        for (TestTask task : tasks) {
            Map<String, Object> spec = new LinkedHashMap<>();
            spec.put("position", task.getPosition());
            spec.put("title", task.getTitle());
            spec.put("taskText", task.getTaskText());
            spec.put("referenceText", task.getReferenceText() != null ? task.getReferenceText() : "");
            spec.put("gradingHints", task.getGradingHints() != null ? task.getGradingHints() : "");
            spec.put("maxPoints", task.getMaxPoints());
            taskSpecs.add(spec);
        }
        return taskSpecs;
    }

    private Map<String, Object> buildTextPayloadMap(
            AiConfig config,
            String systemPrompt,
            String userText,
            double temperature) {
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("model", config.normalizedModel());
        payload.put("temperature", temperature);
        if (shouldUseLowReasoningEffort(config)) {
            payload.put("reasoning_effort", "low");
        }
        payload.put("response_format", Map.of("type", "json_object"));
        payload.put("messages", List.of(
                Map.of("role", "system", "content", systemPrompt),
                Map.of("role", "user", "content", userText)));
        return payload;
    }

    private String buildMultimodalPayload(
            AiConfig config,
            String systemPrompt,
            String userText,
            List<byte[]> pagePngBytes,
            double temperature) throws IOException {
        List<Map<String, Object>> contentParts = new ArrayList<>();
        contentParts.add(Map.of("type", "text", "text", userText));
        for (byte[] png : pagePngBytes) {
            String dataUri = "data:image/png;base64," + Base64.getEncoder().encodeToString(png);
            contentParts.add(Map.of("type", "image_url", "image_url", Map.of("url", dataUri)));
        }

        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("model", config.normalizedModel());
        payload.put("temperature", temperature);
        if (shouldUseLowReasoningEffort(config)) {
            payload.put("reasoning_effort", "low");
        }
        payload.put("response_format", Map.of("type", "json_object"));
        payload.put("messages", List.of(
                Map.of("role", "system", "content", systemPrompt),
                Map.of("role", "user", "content", contentParts)));

        return objectMapper.writeValueAsString(payload);
    }

    private static boolean shouldUseLowReasoningEffort(AiConfig config) {
        if (config == null) {
            return false;
        }
        String model = config.normalizedModel().toLowerCase(Locale.ROOT);
        return config.preset() == AiPreset.GEMINI
                || config.normalizedBaseUrl().contains("generativelanguage.googleapis.com")
                || model.startsWith("gemini-");
    }

    List<ExtractedTask> parseExtractedTasksResponse(String rawResponse) throws IOException {
        JsonNode content = extractAssistantJson(rawResponse);
        JsonNode tasksNode = content.path("tasks");
        if (!tasksNode.isArray()) {
            return List.of();
        }

        List<ExtractedTask> result = new ArrayList<>();
        int fallbackPos = 1;
        for (JsonNode node : tasksNode) {
            int position = node.hasNonNull("position") ? node.get("position").asInt(fallbackPos) : fallbackPos;
            String title = node.path("title").asText("Aufgabe " + position).trim();
            String taskText = node.path("taskText").asText("").trim();
            if (taskText.isBlank()) {
                taskText = title;
            }
            String referenceText = node.path("referenceText").asText("").trim();
            String gradingHints = node.path("gradingHints").asText("").trim();
            BigDecimal maxPoints = parseDecimal(node.path("maxPoints"), new BigDecimal("10.00"));
            if (maxPoints.signum() <= 0) {
                maxPoints = new BigDecimal("10.00");
            }
            result.add(new ExtractedTask(position, title, taskText, referenceText, gradingHints, maxPoints));
            fallbackPos++;
        }
        return result;
    }

    GradingResult parseGradingResponse(String rawResponse, List<TestTask> expectedTasks, String modelUsed)
            throws IOException {
        JsonNode root = objectMapper.readTree(rawResponse);
        JsonNode usage = root.path("usage");
        int promptTokens = usage.path("prompt_tokens").asInt(0);
        int completionTokens = usage.path("completion_tokens").asInt(0);

        JsonNode parsed = extractAssistantJson(root);
        String recognizedText = parsed.path("recognizedText").asText("").trim();
        String overallFeedback = parsed.path("overallFeedback").asText("").trim();

        Map<Integer, TestTask> tasksByPos = new LinkedHashMap<>();
        for (TestTask task : expectedTasks) {
            tasksByPos.put(task.getPosition(), task);
        }

        List<TaskEvaluation> evaluations = new ArrayList<>();
        JsonNode tasksNode = parsed.path("tasks");
        if (tasksNode.isArray()) {
            for (JsonNode entry : tasksNode) {
                int pos = entry.path("position").asInt(evaluations.size() + 1);
                TestTask defined = tasksByPos.get(pos);
                BigDecimal maxPts = defined != null
                        ? defined.getMaxPoints()
                        : parseDecimal(entry.path("maxPoints"), new BigDecimal("10.00"));
                BigDecimal awarded = clampPoints(parseDecimal(entry.path("awardedPoints"), BigDecimal.ZERO), maxPts);
                String title = entry.path("taskTitle").asText(defined != null ? defined.getTitle() : "Aufgabe " + pos);
                String answer = entry.path("recognizedAnswer").asText("").trim();
                String feedback = entry.path("feedback").asText("").trim();
                String annotations = entry.path("errorAnnotations").asText("").trim();
                evaluations.add(new TaskEvaluation(pos, title, answer, awarded, maxPts, feedback, annotations));
            }
        }

        List<RubricRating> rubricRatings = new ArrayList<>();
        JsonNode rubricNode = parsed.path("rubricRatings");
        if (rubricNode.isArray()) {
            for (JsonNode entry : rubricNode) {
                String code = entry.path("code").asText("").trim();
                int rating = Math.max(1, Math.min(10, entry.path("rating").asInt(1)));
                String comment = entry.path("comment").asText("").trim();
                if (!code.isEmpty()) {
                    rubricRatings.add(new RubricRating(code, rating, comment));
                }
            }
        }

        return new GradingResult(
                recognizedText,
                overallFeedback,
                evaluations,
                promptTokens,
                completionTokens,
                modelUsed,
                List.copyOf(rubricRatings),
                parseLanguageErrors(parsed.path("languageErrors")),
                parseLineMarkers(parsed.path("lineMarkers")));
    }

    private List<LanguageError> parseLanguageErrors(JsonNode errorsNode) {
        List<LanguageError> result = new ArrayList<>();
        if (errorsNode != null && errorsNode.isArray()) {
            for (JsonNode entry : errorsNode) {
                String excerpt = entry.path("excerpt").asText("").trim();
                if (excerpt.isEmpty()) {
                    continue;
                }
                String type = entry.path("type").asText("orthography").trim();
                String correction = entry.path("correction").asText("").trim();
                Double weight = entry.hasNonNull("weight")
                        ? entry.get("weight").asDouble()
                        : LanguageError.defaultWeightForType(type);
                Integer page = entry.hasNonNull("page") ? entry.get("page").asInt() : null;
                Double yMin = null;
                Double xMin = null;
                Double yMax = null;
                Double xMax = null;
                JsonNode boxNode = entry.path("box");
                if (boxNode.isArray() && boxNode.size() == 4) {
                    double b0 = clampCoord(boxNode.get(0).asDouble(-1));
                    double b1 = clampCoord(boxNode.get(1).asDouble(-1));
                    double b2 = clampCoord(boxNode.get(2).asDouble(-1));
                    double b3 = clampCoord(boxNode.get(3).asDouble(-1));
                    if (b0 >= 0 && b1 >= 0 && b2 >= b0 && b3 >= b1) {
                        yMin = b0;
                        xMin = b1;
                        yMax = b2;
                        xMax = b3;
                    }
                }
                result.add(new LanguageError(excerpt, type, correction, weight, page, yMin, xMin, yMax, xMax));
            }
        }
        return List.copyOf(result);
    }

    private List<ScanLineMarker> parseLineMarkers(JsonNode markersNode) {
        List<ScanLineMarker> result = new ArrayList<>();
        if (markersNode != null && markersNode.isArray()) {
            for (JsonNode entry : markersNode) {
                int page = entry.path("page").asInt(0);
                int line = entry.path("line").asInt(0);
                double y = clampCoord(entry.path("y").asDouble(-1));
                if (page >= 1 && line >= 1 && y >= 0) {
                    result.add(new ScanLineMarker(page, line, y));
                }
            }
        }
        return List.copyOf(result);
    }

    private static double clampCoord(double value) {
        if (value < 0.0 || Double.isNaN(value) || Double.isInfinite(value)) {
            return -1.0;
        }
        return Math.min(1000.0, value);
    }

    RubricDefinition parseExtractedRubricResponse(String rawResponse) throws IOException {
        JsonNode content = extractAssistantJson(rawResponse);
        String title = content.path("title").asText("Bewertungsbogen").trim();
        int steps = content.path("scaleSteps").asInt(6);
        if (steps < 2 || steps > 10) {
            steps = 6;
        }
        String left = content.path("scaleLeftLabel").asText("Trifft über die Maßen zu").trim();
        String right = content.path("scaleRightLabel").asText("Trifft gar nicht zu").trim();
        String footer = content.path("footerNote").asText("").trim();
        List<RubricCriterion> criteria = new ArrayList<>();
        JsonNode criteriaNode = content.path("criteria");
        if (criteriaNode.isArray()) {
            for (JsonNode entry : criteriaNode) {
                String code = entry.path("code").asText("").trim();
                String category = entry.path("category").asText("").trim();
                String label = entry.path("label").asText("").trim();
                if (!label.isBlank()) {
                    criteria.add(new RubricCriterion(
                            code.isEmpty() ? String.valueOf(criteria.size() + 1) : code,
                            category,
                            label));
                }
            }
        }
        return new RubricDefinition(title, steps, left, right, footer, List.copyOf(criteria));
    }

    TranscriptionResult parseTranscriptionResponse(String rawResponse, String modelUsed) throws IOException {
        JsonNode root = objectMapper.readTree(rawResponse);
        JsonNode usage = root.path("usage");
        int promptTokens = usage.path("prompt_tokens").asInt(0);
        int completionTokens = usage.path("completion_tokens").asInt(0);

        JsonNode parsed = extractAssistantJson(root);
        String recognizedText = parsed.path("recognizedText").asText("").trim();
        List<String> illegibleSegments = new ArrayList<>();
        JsonNode segmentsNode = parsed.path("illegibleSegments");
        if (segmentsNode.isArray()) {
            for (JsonNode entry : segmentsNode) {
                String segment = entry.asText("").trim();
                if (!segment.isEmpty()) {
                    illegibleSegments.add(segment);
                }
            }
        }
        return new TranscriptionResult(
                recognizedText, List.copyOf(illegibleSegments), promptTokens, completionTokens, modelUsed);
    }

    private String sendChatCompletion(AiConfig config, Map<String, Object> payload) {
        try {
            return sendChatCompletionJson(config, objectMapper.writeValueAsString(payload));
        } catch (IOException exception) {
            throw new IllegalStateException("Failed to serialize AI request: " + exception.getMessage(), exception);
        }
    }

    private String sendChatCompletionJson(AiConfig config, String requestBody) {
        HttpRequest.Builder builder = HttpRequest.newBuilder()
                .uri(URI.create(config.normalizedBaseUrl() + "/chat/completions"))
                .timeout(REQUEST_TIMEOUT)
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(requestBody));
        String apiKey = config.effectiveApiKey();
        if (!apiKey.isBlank()) {
            builder.header("Authorization", "Bearer " + apiKey);
        }
        try {
            HttpResponse<String> response = httpClient.send(builder.build(), HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IllegalStateException("HTTP " + response.statusCode() + ": " + truncate(response.body()));
            }
            return response.body();
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("AI request interrupted", exception);
        } catch (IOException exception) {
            throw new IllegalStateException("AI request failed: " + exception.getMessage(), exception);
        }
    }

    private JsonNode extractAssistantJson(String rawResponse) throws IOException {
        return extractAssistantJson(objectMapper.readTree(rawResponse));
    }

    private JsonNode extractAssistantJson(JsonNode root) throws IOException {
        JsonNode contentNode = root.path("choices").path(0).path("message").path("content");
        if (contentNode.isMissingNode() || contentNode.asText().isBlank()) {
            throw new IOException("AI response contains empty message content");
        }
        String cleaned = stripCodeFences(contentNode.asText());
        return objectMapper.readTree(cleaned);
    }

    List<String> parseModelIds(String rawResponse) throws IOException {
        if (rawResponse == null || rawResponse.isBlank()) {
            return List.of();
        }
        JsonNode root = objectMapper.readTree(rawResponse);
        Set<String> models = new TreeSet<>(String.CASE_INSENSITIVE_ORDER);
        collectModelIds(root.path("data"), models);
        collectModelIds(root.path("models"), models);
        return List.copyOf(models);
    }

    private static void collectModelIds(JsonNode arrayNode, Set<String> target) {
        if (!arrayNode.isArray()) {
            return;
        }
        for (JsonNode entry : arrayNode) {
            String rawId = firstNonBlank(entry, "id", "name", "model");
            if (rawId != null) {
                String normalized = rawId.startsWith("models/")
                        ? rawId.substring("models/".length()).trim()
                        : rawId.trim();
                if (!normalized.isBlank()) {
                    target.add(normalized);
                }
            }
        }
    }

    private static String firstNonBlank(JsonNode node, String... fieldNames) {
        for (String field : fieldNames) {
            String value = node.path(field).asText("");
            if (!value.isBlank()) {
                return value.trim();
            }
        }
        return null;
    }

    private static void requireConfigured(AiConfig config) {
        if (config == null || !config.isConfigured()) {
            throw new IllegalStateException("AI configuration is incomplete");
        }
    }

    private static String stripCodeFences(String text) {
        String trimmed = text.trim();
        if (trimmed.startsWith("```")) {
            int firstNewline = trimmed.indexOf('\n');
            if (firstNewline > 0) {
                trimmed = trimmed.substring(firstNewline + 1);
            }
            if (trimmed.endsWith("```")) {
                trimmed = trimmed.substring(0, trimmed.length() - 3);
            }
        }
        return trimmed.trim();
    }

    private static BigDecimal parseDecimal(JsonNode node, BigDecimal fallback) {
        if (node == null || node.isMissingNode() || node.isNull()) {
            return fallback;
        }
        if (node.isNumber()) {
            return node.decimalValue();
        }
        String raw = node.asText("").trim().replace(',', '.');
        if (raw.isBlank()) {
            return fallback;
        }
        try {
            return new BigDecimal(raw);
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private static BigDecimal clampPoints(BigDecimal value, BigDecimal maxPoints) {
        if (value == null || value.signum() < 0) {
            return BigDecimal.ZERO;
        }
        if (maxPoints != null && value.compareTo(maxPoints) > 0) {
            return maxPoints;
        }
        return value;
    }

    private static String truncate(String text) {
        if (text == null) {
            return "";
        }
        return text.length() > 200 ? text.substring(0, 200) + "..." : text;
    }
}
