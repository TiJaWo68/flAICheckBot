package de.in.fcb.exams;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import java.util.List;

import org.junit.jupiter.api.Test;

class LanguageErrorMetricsTest {

    @Test
    void computesWeightedErrorQuotientWithHalfFullAndZeroWeights() {
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(0.0)).isEqualTo(100);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(2.0)).isEqualTo(100);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(2.1)).isEqualTo(80);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(4.0)).isEqualTo(80);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(6.0)).isEqualTo(60);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(8.0)).isEqualTo(40);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(10.0)).isEqualTo(20);
        assertThat(LanguageErrorMetrics.languageCorrectnessPercent(10.1)).isEqualTo(0);

        String text = "One two three four five six seven eight nine ten "
                + "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty "
                + "twentyone twentytwo twentythree twentyfour twentyfive"; // 25 words
        List<LanguageError> errors = List.of(
                new LanguageError("wronng", "orthography", "wrong"), // 0.5
                new LanguageError("he go", "grammar_minor", "he goes"), // 0.5
                new LanguageError("big gap", "lexis_major", "severe omission"), // 1.0
                new LanguageError("today,", "punctuation", "missing comma")); // 0.0 (not counted)
        LanguageErrorMetrics.QuotientSummary summary = LanguageErrorMetrics.compute(text, errors);

        assertThat(summary.wordCount()).isEqualTo(25);
        assertThat(summary.markedCount()).isEqualTo(4);
        assertThat(summary.weightedErrorSum()).isCloseTo(2.0, within(0.001));
        assertThat(summary.errorQuotient()).isCloseTo(8.0, within(0.001));
        assertThat(summary.languageCorrectnessPercent()).isEqualTo(40);
    }

    @Test
    void rendersBoldErrorsWithInlineBracketsAndActiveAnswerHighlight() {
        String text = "She go to schol <today>.\nSecond paragraph here.";
        List<LanguageError> errors = List.of(
                new LanguageError("schol", "orthography", "school"),
                new LanguageError("She go", "grammar_minor", "She goes"),
                new LanguageError("schol,", "punctuation", "Check comma"));

        String html = LanguageErrorMetrics.renderHighlightedHtml(text, errors, "She go to schol <today>.");

        assertThat(html).doesNotContain("$1");
        assertThat(html).contains("<strong>schol</strong>");
        assertThat(html).contains("[Spelling 0,5: school]");
        assertThat(html).contains("<strong>She go</strong>");
        assertThat(html).contains("[Grammar 0,5: She goes]");
        assertThat(html).contains("id=\"active-answer-highlight\"");
        assertThat(html).contains("&lt;today&gt;");
    }

    @Test
    void roundTripsErrorsAndIgnoresUnknownJsonProperties() {
        List<LanguageError> original = List.of(
                new LanguageError("Frindship", "orthography", "Friendship", 0.5));
        String json = LanguageErrorMetrics.serializeErrors(original);
        assertThat(json).doesNotContain("punctuation");

        List<LanguageError> parsed = LanguageErrorMetrics.parseErrors(
                "[{\"excerpt\":\"Frindship\",\"type\":\"orthography\",\"correction\":\"Friendship\",\"weight\":0.5,\"punctuation\":false}]");
        assertThat(parsed).hasSize(1);
        assertThat(parsed.get(0).excerpt()).isEqualTo("Frindship");
        assertThat(parsed.get(0).effectiveWeight()).isEqualTo(0.5);
    }

    @Test
    void roundTripsLineMarkersAndComputesScanColorsAndTooltips() {
        List<ScanLineMarker> markers = List.of(
                new ScanLineMarker(1, 5, 215.0),
                new ScanLineMarker(1, 10, 440.0));
        String json = LanguageErrorMetrics.serializeLineMarkers(markers);
        List<ScanLineMarker> parsed = LanguageErrorMetrics.parseLineMarkers(json);
        assertThat(parsed).hasSize(2);
        assertThat(parsed.get(0).line()).isEqualTo(5);
        assertThat(parsed.get(1).y()).isEqualTo(440.0);

        LanguageError majorGrammar = new LanguageError("go", "grammar_major", "goes", 1.0, 1, 100.0, 200.0, 125.0, 240.0);
        assertThat(majorGrammar.hasScanBox()).isTrue();
        assertThat(LanguageErrorMetrics.colorFor(majorGrammar)).isEqualTo("#f59e0b");
        assertThat(LanguageErrorMetrics.tooltipFor(majorGrammar)).isEqualTo("Grammar 1,0: goes");
    }
}
