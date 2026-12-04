package de.in.fcb.ai;

import static org.assertj.core.api.Assertions.assertThat;

import java.math.BigDecimal;
import java.util.List;

import org.junit.jupiter.api.Test;

import de.in.fcb.exams.ForeignLanguage;
import de.in.fcb.exams.TestDefinition;
import de.in.fcb.exams.TestTask;

class AiClientGradingTest {

    private final AiClient aiClient = new AiClient();

    @Test
    void parsesExtractedTasksFromFencedJsonResponse() throws Exception {
        String rawResponse = """
                {
                  "choices": [
                    {
                      "message": {
                        "content": "```json\\n{\\"tasks\\":[{\\"position\\":1,\\"title\\":\\"Reading\\",\\"taskText\\":\\"Read text A\\",\\"referenceText\\":\\"Answer A\\",\\"gradingHints\\":\\"Content first\\",\\"maxPoints\\":12.5}]}\\n```"
                      }
                    }
                  ]
                }
                """;

        List<ExtractedTask> tasks = aiClient.parseExtractedTasksResponse(rawResponse);

        assertThat(tasks).hasSize(1);
        assertThat(tasks.get(0).position()).isEqualTo(1);
        assertThat(tasks.get(0).title()).isEqualTo("Reading");
        assertThat(tasks.get(0).maxPoints()).isEqualByComparingTo("12.5");
    }

    @Test
    void buildsMultimodalGradingRequestWithPseudonymizedIdOnly() throws Exception {
        AiConfig config = new AiConfig(AiPreset.GEMINI, "https://example/v1", "gemini-2.5-flash", "key");
        TestDefinition test = new TestDefinition();
        test.setTitle("English Essay");
        test.setForeignLanguage(ForeignLanguage.EN);
        test.setGradeLevel("9");

        TestTask task = new TestTask();
        task.setPosition(1);
        task.setTitle("Essay");
        task.setTaskText("Write a short email.");
        task.setMaxPoints(new BigDecimal("10.00"));

        String json = aiClient.buildGradingRequestJson(
                config, test, List.of(task), "S07", List.of(new byte[] { 1, 2, 3 }));

        assertThat(json).contains("S07");
        assertThat(json).contains("data:image/png;base64,");
        assertThat(json).contains("Write a short email.");
    }

    @Test
    void parsesGradingResponseClampsPointsAndExtractsTokens() throws Exception {
        TestTask task = new TestTask();
        task.setPosition(1);
        task.setTitle("Grammar");
        task.setMaxPoints(new BigDecimal("10.00"));

        String rawResponse = """
                {
                  "usage": {
                    "prompt_tokens": 350,
                    "completion_tokens": 125
                  },
                  "choices": [
                    {
                      "message": {
                        "content": "{\\"recognizedText\\":\\"I went home.\\",\\"overallFeedback\\":\\"Gute Arbeit.\\",\\"tasks\\":[{\\"position\\":1,\\"taskTitle\\":\\"Grammar\\",\\"recognizedAnswer\\":\\"I went home.\\",\\"awardedPoints\\":15.0,\\"maxPoints\\":10.0,\\"feedback\\":\\"Korrekt\\",\\"errorAnnotations\\":\\"\\"}]}"
                      }
                    }
                  ]
                }
                """;

        GradingResult result = aiClient.parseGradingResponse(rawResponse, List.of(task), "gemini-2.5-flash");

        assertThat(result.recognizedText()).isEqualTo("I went home.");
        assertThat(result.overallFeedback()).isEqualTo("Gute Arbeit.");
        assertThat(result.promptTokens()).isEqualTo(350);
        assertThat(result.completionTokens()).isEqualTo(125);
        assertThat(result.modelUsed()).isEqualTo("gemini-2.5-flash");
        assertThat(result.tasks()).hasSize(1);
        assertThat(result.tasks().get(0).awardedPoints()).isEqualByComparingTo("10.00");
    }

    @Test
    void buildsVerbatimTranscriptionRequestWithIllegibleRule() throws Exception {
        AiConfig config = new AiConfig(AiPreset.GEMINI, "https://example/v1", "gemini-2.5-flash", "key");

        String json = aiClient.buildTranscriptionRequestJson(
                config, List.of(new byte[] { 1, 2, 3 }), "EN");

        assertThat(json).contains("VERBATIM ERROR PRESERVATION");
        assertThat(json).contains("[unleserlich]");
        assertThat(json).contains("data:image/png;base64,");
        assertThat(json).contains("\"temperature\":0.0");
        assertThat(json).contains("\"reasoning_effort\":\"low\"");
    }

    @Test
    void parsesTranscriptionResponseAndIllegibleSegments() throws Exception {
        String rawResponse = """
                {
                  "usage": {
                    "prompt_tokens": 512,
                    "completion_tokens": 64
                  },
                  "choices": [
                    {
                      "message": {
                        "content": "{\\"recognizedText\\":\\"They rase you up [unleserlich] smart.\\",\\"illegibleSegments\\":[\\"word before smart\\"]}"
                      }
                    }
                  ]
                }
                """;

        TranscriptionResult result = aiClient.parseTranscriptionResponse(rawResponse, "gemini-2.5-flash");

        assertThat(result.recognizedText()).isEqualTo("They rase you up [unleserlich] smart.");
        assertThat(result.illegibleSegments()).containsExactly("word before smart");
        assertThat(result.promptTokens()).isEqualTo(512);
        assertThat(result.completionTokens()).isEqualTo(64);
        assertThat(result.modelUsed()).isEqualTo("gemini-2.5-flash");
    }

    @Test
    void buildsTextOnlyGradingRequestForDigitalFacharbeit() throws Exception {
        AiConfig config = new AiConfig(AiPreset.GEMINI, "https://example/v1", "gemini-3.8-flash", "key");
        TestDefinition test = new TestDefinition();
        test.setTitle("Facharbeit EN");
        test.setForeignLanguage(ForeignLanguage.EN);
        test.setGradeLevel("11");

        TestTask task = new TestTask();
        task.setPosition(1);
        task.setTitle("Inhalt & Argumentation");
        task.setTaskText("Bewerte das selbstgewählte Thema.");
        task.setMaxPoints(new BigDecimal("20.00"));

        String json = aiClient.buildTextGradingRequestJson(
                config, test, List.of(task), "S03", "Diese Facharbeit untersucht den Einfluss von Social Media.");

        assertThat(json).contains("S03");
        assertThat(json).contains("Diese Facharbeit untersucht den Einfluss von Social Media.");
        assertThat(json).contains("self-chosen topic");
        assertThat(json).contains("Extracted text metrics");
        assertThat(json).contains("8 words total");
        assertThat(json).contains("table of contents");
        assertThat(json).contains("proportional point deduction");
        assertThat(json).contains("do NOT mention word count");
        assertThat(json).doesNotContain("image_url");
    }

    @Test
    void analyzesMainBodyWordCountExcludingFrontAndBackMatter() {
        String doc = """
                Titelblatt Facharbeit
                Inhaltsverzeichnis
                Einleitung\t3
                Hauptkapitel\t4
                Fazit\t9
                Einleitung
                Das ist die Einleitung mit sieben Wörtern.
                Hauptkapitel
                Hier steht der eigentliche Hauptteil mit genau zehn Wörtern Text.
                Fazit
                Das Fazit fasst alles kurz zusammen.
                Literaturverzeichnis
                Quelle 1
                """;
        AiClient.TextMetrics metrics = aiClient.analyzeTextMetrics(doc);
        assertThat(metrics.totalWords()).isGreaterThan(30);
        assertThat(metrics.estimatedMainBodyWords()).isEqualTo(11); // "Hauptkapitel" + 10 words
    }

    @Test
    void parsesScanHeaderAnalysisWithRedactionBox() throws Exception {
        String rawResponse = """
                {
                  "choices": [
                    {
                      "message": {
                        "content": "{\\"pages\\":[{\\"pageIndex\\":0,\\"newExamStart\\":true,\\"detectedStudentName\\":\\"Max Mustermann\\",\\"redactionBox\\":{\\"x\\":0.05,\\"y\\":0.03,\\"width\\":0.4,\\"height\\":0.08}},{\\"pageIndex\\":1,\\"newExamStart\\":false,\\"detectedStudentName\\":\\"\\",\\"redactionBox\\":null}]}"
                      }
                    }
                  ]
                }
                """;
        List<AiClient.ScanPageHeaderAnalysis> parsed = aiClient.parseHeaderAnalysisResponse(rawResponse, 0, 2);
        assertThat(parsed).hasSize(2);
        assertThat(parsed.get(0).newExamStart()).isTrue();
        assertThat(parsed.get(0).detectedStudentName()).isEqualTo("Max Mustermann");
        assertThat(parsed.get(0).suggestedNameRedaction()).isNotNull();
        assertThat(parsed.get(0).suggestedNameRedaction().x()).isEqualTo(0.05);
        assertThat(parsed.get(1).newExamStart()).isFalse();
        assertThat(parsed.get(1).suggestedNameRedaction()).isNull();
    }

    @Test
    void parsesExtractedRubricAndRubricRatingsInGradingResponse() throws Exception {
        String rubricJson = """
                {
                  "choices": [
                    {
                      "message": {
                        "content": "{\\"title\\":\\"Schriftliche Ausarbeitung\\",\\"scaleSteps\\":6,\\"scaleLeftLabel\\":\\"Trifft zu\\",\\"scaleRightLabel\\":\\"Trifft nicht zu\\",\\"footerNote\\":\\"\\",\\"criteria\\":[{\\"code\\":\\"1.1\\",\\"category\\":\\"Inhalt\\",\\"label\\":\\"Gedankenführung\\"}]}"
                      }
                    }
                  ]
                }
                """;
        de.in.fcb.exams.RubricDefinition rubric = aiClient.parseExtractedRubricResponse(rubricJson);
        assertThat(rubric.scaleSteps()).isEqualTo(6);
        assertThat(rubric.criteria()).hasSize(1);
        assertThat(rubric.criteria().get(0).code()).isEqualTo("1.1");

        String gradingJson = """
                {
                  "usage": {"prompt_tokens": 200, "completion_tokens": 90},
                  "choices": [
                    {
                      "message": {
                        "content": "{\\"recognizedText\\":\\"He go to schol.\\",\\"overallFeedback\\":\\"Gut.\\",\\"tasks\\":[{\\"position\\":1,\\"taskTitle\\":\\"Inhalt\\",\\"recognizedAnswer\\":\\"Text\\",\\"awardedPoints\\":16,\\"maxPoints\\":20,\\"feedback\\":\\"Gut\\",\\"errorAnnotations\\":\\"\\"}],\\"rubricRatings\\":[{\\"code\\":\\"1.1\\",\\"rating\\":2,\\"comment\\":\\"Klarer roter Faden\\"}],\\"languageErrors\\":[{\\"excerpt\\":\\"schol\\",\\"type\\":\\"orthography\\",\\"correction\\":\\"school\\"}]}"
                      }
                    }
                  ]
                }
                """;
        TestTask task = new TestTask();
        task.setPosition(1);
        task.setTitle("Inhalt");
        task.setMaxPoints(new BigDecimal("20.00"));

        GradingResult result = aiClient.parseGradingResponse(gradingJson, List.of(task), "gemini-3.8-flash");
        assertThat(result.rubricRatings()).hasSize(1);
        assertThat(result.rubricRatings().get(0).code()).isEqualTo("1.1");
        assertThat(result.rubricRatings().get(0).rating()).isEqualTo(2);
    }

    @Test
    void parsesScanBoxesAndLineMarkersFromGradingResponse() throws Exception {
        String gradingJson = """
                {
                  "usage": {"prompt_tokens": 120, "completion_tokens": 60},
                  "choices": [
                    {
                      "message": {
                        "content": "{\\"recognizedText\\":\\"He go to schol.\\",\\"overallFeedback\\":\\"Gut.\\",\\"tasks\\":[{\\"position\\":1,\\"taskTitle\\":\\"Inhalt\\",\\"recognizedAnswer\\":\\"Text\\",\\"awardedPoints\\":16,\\"maxPoints\\":20,\\"feedback\\":\\"Gut\\",\\"errorAnnotations\\":\\"\\"}],\\"languageErrors\\":[{\\"excerpt\\":\\"go\\",\\"type\\":\\"grammar_major\\",\\"weight\\":1.0,\\"correction\\":\\"goes\\",\\"page\\":1,\\"box\\":[150,200,175,245]},{\\"excerpt\\":\\"schol\\",\\"type\\":\\"orthography\\",\\"weight\\":0.5,\\"correction\\":\\"school\\",\\"page\\":1,\\"box\\":[150,310,175,390]}],\\"lineMarkers\\":[{\\"page\\":1,\\"line\\":5,\\"y\\":220},{\\"page\\":1,\\"line\\":10,\\"y\\":430}]}"
                      }
                    }
                  ]
                }
                """;
        TestTask task = new TestTask();
        task.setPosition(1);
        task.setTitle("Inhalt");
        task.setMaxPoints(new BigDecimal("20.00"));

        GradingResult result = aiClient.parseGradingResponse(gradingJson, List.of(task), "gemini-3.8-flash");
        assertThat(result.languageErrors()).hasSize(2);
        assertThat(result.languageErrors().get(0).hasScanBox()).isTrue();
        assertThat(result.languageErrors().get(0).page()).isEqualTo(1);
        assertThat(result.languageErrors().get(0).yMin()).isEqualTo(150.0);
        assertThat(result.languageErrors().get(0).xMax()).isEqualTo(245.0);

        assertThat(result.scanLineMarkers()).hasSize(2);
        assertThat(result.scanLineMarkers().get(0).line()).isEqualTo(5);
        assertThat(result.scanLineMarkers().get(0).y()).isEqualTo(220.0);
        assertThat(result.scanLineMarkers().get(1).line()).isEqualTo(10);
    }
}
