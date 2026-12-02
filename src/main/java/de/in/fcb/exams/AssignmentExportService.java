package de.in.fcb.exams;

import java.awt.Color;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.text.Normalizer;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.apache.pdfbox.pdmodel.font.PDFont;
import org.apache.pdfbox.pdmodel.font.PDType0Font;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import org.springframework.stereotype.Service;

/**
 * Exports assignment evaluation results as UTF-8 PDF reports and CSV gradebooks.
 */
@Service
public class AssignmentExportService {

    private static final List<String> REGULAR_FONT_CANDIDATES = List.of(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf");

    private static final List<String> BOLD_FONT_CANDIDATES = List.of(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf");

    private final AssignmentService assignmentService;

    public AssignmentExportService(AssignmentService assignmentService) {
        this.assignmentService = assignmentService;
    }

    private static final DateTimeFormatter EXPORT_TS_FORMAT = DateTimeFormatter.ofPattern("yyyy-MM-dd_HH-mm");

    public static String buildExportFileName(
            String basePrefix,
            Assignment assignment,
            SchoolClass schoolClass,
            LocalDateTime timestamp,
            String extension) {
        StringBuilder name = new StringBuilder(basePrefix);
        String title = sanitizeFileSegment(assignment != null ? assignment.getTitle() : null);
        String className = sanitizeFileSegment(schoolClass != null ? schoolClass.getName() : null);
        if (!title.isEmpty()) {
            name.append('_').append(title);
        }
        if (!className.isEmpty()) {
            name.append('_').append(className);
        }
        if (timestamp != null) {
            name.append('_').append(timestamp.format(EXPORT_TS_FORMAT));
        }
        name.append('.').append(extension);
        return name.toString();
    }

    private static String sanitizeFileSegment(String raw) {
        if (raw == null || raw.isBlank()) {
            return "";
        }
        String normalized = Normalizer.normalize(raw.trim(), Normalizer.Form.NFC)
                .replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
                .replace("Ä", "Ae").replace("Ö", "Oe").replace("Ü", "Ue");
        String ascii = Normalizer.normalize(normalized, Normalizer.Form.NFD)
                .replaceAll("\\p{M}", "");
        return ascii.replaceAll("[^A-Za-z0-9._-]+", "-")
                .replaceAll("-{2,}", "-")
                .replaceAll("^-|-$", "");
    }

    private record PdfLabels(
            String reportTitle,
            String examLabel,
            String classLabel,
            String testLabel,
            String dateLabel,
            String overallFeedbackLabel,
            String taskLabel,
            String studentLabel,
            String resultLabel,
            String rubricFallbackTitle,
            String scaleLeftFallback,
            String scaleRightFallback,
            String pointsUnit) {}

    public static String pdfFilePrefix(Assignment assignment, TestDefinition test) {
        if (assignment == null || !assignment.isFeedbackInTargetLanguage()
                || test == null || test.getForeignLanguage() == null) {
            return "flaicheckbot-bericht";
        }
        return switch (test.getForeignLanguage()) {
            case EN -> "flaicheckbot-correction-report";
            case FR -> "flaicheckbot-rapport-correction";
            case ES -> "flaicheckbot-informe-correccion";
            case DE -> "flaicheckbot-bericht";
            default -> "flaicheckbot-correction-report";
        };
    }

    private static PdfLabels labelsFor(Assignment assignment, TestDefinition test) {
        if (assignment != null && assignment.isFeedbackInTargetLanguage()
                && test != null && test.getForeignLanguage() != null) {
            switch (test.getForeignLanguage()) {
                case EN -> {
                    return new PdfLabels(
                            "Correction report",
                            "Exam / Paper: ",
                            "Class: ",
                            "Test: ",
                            "Date: ",
                            "Overall feedback: ",
                            "Task ",
                            "Student: ",
                            "Result: ",
                            "Evaluation Sheet",
                            "Strongly applies",
                            "Does not apply",
                            "pts");
                }
                case FR -> {
                    return new PdfLabels(
                            "Rapport de correction",
                            "Épreuve / Travail : ",
                            "Classe : ",
                            "Test : ",
                            "Date : ",
                            "Appréciation générale : ",
                            "Exercice ",
                            "Élève : ",
                            "Résultat : ",
                            "Grille d'évaluation",
                            "Tout à fait",
                            "Pas du tout",
                            "pts");
                }
                case ES -> {
                    return new PdfLabels(
                            "Informe de corrección",
                            "Examen / Trabajo: ",
                            "Clase: ",
                            "Prueba: ",
                            "Fecha: ",
                            "Comentario general: ",
                            "Tarea ",
                            "Alumno/a: ",
                            "Resultado: ",
                            "Rúbrica de evaluación",
                            "Totalmente de acuerdo",
                            "En absoluto",
                            "pts");
                }
                case DE -> {
                }
                default -> {
                    return new PdfLabels(
                            "Correction report",
                            "Exam / Paper: ",
                            "Class: ",
                            "Test: ",
                            "Date: ",
                            "Overall feedback: ",
                            "Task ",
                            "Student: ",
                            "Result: ",
                            "Evaluation Sheet",
                            "Strongly applies",
                            "Does not apply",
                            "pts");
                }
            }
        }
        return new PdfLabels(
                "Korrekturbericht",
                "Klausur / Arbeit: ",
                "Klasse: ",
                "Test: ",
                "Datum: ",
                "Gesamtfeedback: ",
                "Aufgabe ",
                "Schüler/in: ",
                "Ergebnis: ",
                "Bewertungsbogen",
                "Trifft zu",
                "Trifft nicht zu",
                "Pkt");
    }

    public byte[] exportPdf(
            Assignment assignment,
            SchoolClass schoolClass,
            TestDefinition test,
            List<StudentWork> works,
            Map<UUID, Student> studentsById) throws IOException {
        try (PDDocument document = new PDDocument();
                ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            FontPair fonts = loadFonts(document);
            PdfCursor cursor = new PdfCursor(document, fonts);
            PdfLabels labels = labelsFor(assignment, test);
            RubricDefinition rubric = RubricJsonCodec.parseRubric(test != null ? test.getRubricJson() : null);

            if (works.isEmpty()) {
                writeAssignmentHeader(cursor, assignment, schoolClass, test, labels);
            }

            for (int workIndex = 0; workIndex < works.size(); workIndex++) {
                if (workIndex > 0) {
                    cursor.startNewPage();
                }

                StudentWork work = works.get(workIndex);
                Student student = studentsById.get(work.getStudentId());
                String label = student != null ? student.formatTeacherLabel() : work.getStudentId().toString();
                String score = formatScore(work.getAchievedPoints(), work.getMaxPoints(), labels.pointsUnit());

                if (rubric != null && rubric.criteria() != null && !rubric.criteria().isEmpty()) {
                    List<RubricRating> ratings = RubricJsonCodec.parseRatings(work.getRubricRatingsJson());
                    renderRubricSheetPage(cursor, assignment, schoolClass, test, label, score, rubric, ratings, labels);
                    cursor.startNewPage();
                }

                writeAssignmentHeader(cursor, assignment, schoolClass, test, labels);
                cursor.drawSeparator();
                cursor.writeLine(label + "   [" + work.getStatus() + "]   —   " + score, true, 11);

                if (work.getOverallFeedback() != null && !work.getOverallFeedback().isBlank()) {
                    cursor.writeWrapped(labels.overallFeedbackLabel() + work.getOverallFeedback(), false, 9.5f);
                }

                List<TaskEvaluation> evaluations = assignmentService.parseTaskEvaluations(work.getGradingJson());
                for (TaskEvaluation eval : evaluations) {
                    cursor.ensureSpace(40);
                    String taskLine = "  • " + labels.taskLabel() + eval.position() + " (" + eval.taskTitle() + "): "
                            + formatScore(eval.awardedPoints(), eval.maxPoints(), labels.pointsUnit());
                    cursor.writeWrapped(taskLine, true, 9.5f);
                    if (eval.feedback() != null && !eval.feedback().isBlank()) {
                        cursor.writeWrapped("    " + eval.feedback(), false, 9f);
                    }
                }
            }

            cursor.close();
            document.save(out);
            return out.toByteArray();
        }
    }

    private static void writeAssignmentHeader(
            PdfCursor cursor,
            Assignment assignment,
            SchoolClass schoolClass,
            TestDefinition test,
            PdfLabels labels) throws IOException {
        cursor.writeLine(labels.reportTitle(), true, 15);
        cursor.y -= 4;
        cursor.writeLine(labels.examLabel() + assignment.getTitle(), true, 11.5f);
        cursor.writeLine(labels.classLabel() + (schoolClass != null ? schoolClass.getName() : "-")
                + "   |   " + labels.testLabel() + (test != null ? test.getTitle() : "-")
                + "   |   " + labels.dateLabel() + assignment.getExamDate(), false, 9.5f);
        cursor.y -= 8;
    }

    private static void renderRubricSheetPage(
            PdfCursor cursor,
            Assignment assignment,
            SchoolClass schoolClass,
            TestDefinition test,
            String studentLabel,
            String score,
            RubricDefinition rubric,
            List<RubricRating> ratings,
            PdfLabels labels) throws IOException {
        Map<String, Integer> ratingByCode = new LinkedHashMap<>();
        for (RubricRating rating : ratings) {
            ratingByCode.put(rating.code(), rating.rating());
        }

        cursor.writeLine(rubric.title() != null && !rubric.title().isBlank()
                ? rubric.title()
                : labels.rubricFallbackTitle(), true, 13);
        cursor.writeLine(labels.studentLabel() + studentLabel
                + "   |   " + labels.classLabel() + (schoolClass != null ? schoolClass.getName() : "-")
                + "   |   " + labels.dateLabel() + assignment.getExamDate(), false, 9.5f);
        cursor.writeLine(labels.examLabel() + assignment.getTitle()
                + (test != null ? " (" + test.getTitle() + ")" : "")
                + "   |   " + labels.resultLabel() + score, false, 9.5f);
        cursor.y -= 6;

        int steps = rubric.effectiveScaleSteps();
        float codeColWidth = 34f;
        float stepColWidth = 21f;
        float scaleTotalWidth = steps * stepColWidth;
        float labelColWidth = cursor.contentWidth - codeColWidth - scaleTotalWidth;

        // Table header
        String leftLbl = rubric.scaleLeftLabel() != null ? rubric.scaleLeftLabel() : labels.scaleLeftFallback();
        String rightLbl = rubric.scaleRightLabel() != null ? rubric.scaleRightLabel() : labels.scaleRightFallback();
        cursor.drawRubricHeaderRow(codeColWidth, labelColWidth, stepColWidth, steps, leftLbl, rightLbl);

        String lastCategory = null;
        for (RubricCriterion criterion : rubric.criteria()) {
            String category = criterion.category() != null ? criterion.category().trim() : "";
            if (!category.isEmpty() && !category.equals(lastCategory)) {
                cursor.drawRubricCategoryRow(category, codeColWidth + labelColWidth + scaleTotalWidth);
                lastCategory = category;
            }
            Integer selected = ratingByCode.get(criterion.code());
            cursor.drawRubricCriterionRow(
                    criterion.code(),
                    criterion.label(),
                    codeColWidth,
                    labelColWidth,
                    stepColWidth,
                    steps,
                    selected != null ? selected : 0);
        }

        if (rubric.footerNote() != null && !rubric.footerNote().isBlank()) {
            cursor.y -= 8;
            cursor.writeWrapped(rubric.footerNote(), false, 8.5f);
        }
    }

    public byte[] exportCsv(
            Assignment assignment,
            List<StudentWork> works,
            Map<UUID, Student> studentsById) {
        StringBuilder csv = new StringBuilder();
        csv.append('\uFEFF');
        csv.append("Assignment;External-ID;Alias;Status;AchievedPoints;MaxPoints;Percent;OverallFeedback\n");

        for (StudentWork work : works) {
            Student student = studentsById.get(work.getStudentId());
            String extId = student != null ? student.getExternalId() : "";
            String alias = student != null && student.getDisplayAlias() != null ? student.getDisplayAlias() : "";
            String pct = computePercent(work.getAchievedPoints(), work.getMaxPoints());

            csv.append(csvField(assignment.getTitle())).append(';')
                    .append(csvField(extId)).append(';')
                    .append(csvField(alias)).append(';')
                    .append(csvField(work.getStatus().name())).append(';')
                    .append(work.getAchievedPoints().toPlainString()).append(';')
                    .append(work.getMaxPoints().toPlainString()).append(';')
                    .append(pct).append(';')
                    .append(csvField(work.getOverallFeedback())).append('\n');
        }
        return csv.toString().getBytes(StandardCharsets.UTF_8);
    }

    private static String formatScore(BigDecimal achieved, BigDecimal max) {
        return formatScore(achieved, max, "Pkt");
    }

    private static String formatScore(BigDecimal achieved, BigDecimal max, String unit) {
        BigDecimal a = achieved != null ? achieved : BigDecimal.ZERO;
        BigDecimal m = max != null ? max : BigDecimal.ZERO;
        return a.stripTrailingZeros().toPlainString() + " / " + m.stripTrailingZeros().toPlainString()
                + " " + unit + " (" + computePercent(a, m) + "%)";
    }

    private static String computePercent(BigDecimal achieved, BigDecimal max) {
        if (achieved == null || max == null || max.signum() <= 0) {
            return "0.0";
        }
        return achieved.multiply(new BigDecimal("100"))
                .divide(max, 1, RoundingMode.HALF_UP)
                .toPlainString();
    }

    private static String csvField(String value) {
        if (value == null) {
            return "\"\"";
        }
        String sanitized = value.replace("\r\n", " ").replace('\n', ' ').replace("\"", "\"\"");
        return "\"" + sanitized + "\"";
    }

    private static FontPair loadFonts(PDDocument document) throws IOException {
        Path regularPath = findFirstExisting(REGULAR_FONT_CANDIDATES);
        Path boldPath = findFirstExisting(BOLD_FONT_CANDIDATES);
        if (regularPath != null) {
            PDFont regular = PDType0Font.load(document, regularPath.toFile());
            PDFont bold = boldPath != null ? PDType0Font.load(document, boldPath.toFile()) : regular;
            return new FontPair(regular, bold, true);
        }
        return new FontPair(
                new PDType1Font(Standard14Fonts.FontName.HELVETICA),
                new PDType1Font(Standard14Fonts.FontName.HELVETICA_BOLD),
                false);
    }

    private static Path findFirstExisting(List<String> candidates) {
        for (String candidate : candidates) {
            Path path = Path.of(candidate);
            if (Files.isRegularFile(path)) {
                return path;
            }
        }
        return null;
    }

    private record FontPair(PDFont regular, PDFont bold, boolean unicode) {
    }

    private static class PdfCursor {
        private static final float MARGIN = 48f;
        private static final float LINE_LEADING = 13.5f;

        private final PDDocument document;
        private final FontPair fonts;
        private final float contentWidth;
        private PDPageContentStream stream;
        private float y;

        PdfCursor(PDDocument document, FontPair fonts) throws IOException {
            this.document = document;
            this.fonts = fonts;
            this.contentWidth = PDRectangle.A4.getWidth() - 2 * MARGIN;
            startNewPage();
        }

        void startNewPage() throws IOException {
            if (stream != null) {
                stream.close();
            }
            PDPage page = new PDPage(PDRectangle.A4);
            document.addPage(page);
            stream = new PDPageContentStream(document, page);
            y = PDRectangle.A4.getHeight() - MARGIN;
        }

        void ensureSpace(float needed) throws IOException {
            if (y - needed < MARGIN) {
                startNewPage();
            }
        }

        void drawSeparator() throws IOException {
            ensureSpace(16);
            stream.setLineWidth(0.6f);
            stream.moveTo(MARGIN, y);
            stream.lineTo(MARGIN + contentWidth, y);
            stream.stroke();
            y -= 12;
        }

        void writeLine(String text, boolean bold, float fontSize) throws IOException {
            ensureSpace(LINE_LEADING + 4);
            PDFont font = bold ? fonts.bold() : fonts.regular();
            String safeText = sanitizeForFont(text, fonts.unicode());
            stream.beginText();
            stream.setFont(font, fontSize);
            stream.newLineAtOffset(MARGIN, y);
            stream.showText(safeText);
            stream.endText();
            y -= LINE_LEADING;
        }

        void writeWrapped(String text, boolean bold, float fontSize) throws IOException {
            PDFont font = bold ? fonts.bold() : fonts.regular();
            String safe = sanitizeForFont(text, fonts.unicode());
            for (String line : wrap(safe, font, fontSize, contentWidth)) {
                ensureSpace(LINE_LEADING + 2);
                stream.beginText();
                stream.setFont(font, fontSize);
                stream.newLineAtOffset(MARGIN, y);
                stream.showText(line);
                stream.endText();
                y -= LINE_LEADING;
            }
        }

        void drawRubricHeaderRow(
                float codeW,
                float labelW,
                float stepW,
                int steps,
                String leftLabel,
                String rightLabel) throws IOException {
            float rowH = 26f;
            ensureSpace(rowH);
            float x0 = MARGIN;
            float topY = y;
            float botY = y - rowH;

            stream.setNonStrokingColor(new Color(232, 236, 242));
            stream.addRect(x0, botY, codeW + labelW + steps * stepW, rowH);
            stream.fill();
            stream.setNonStrokingColor(Color.BLACK);

            drawRect(x0, botY, codeW, rowH);
            drawRect(x0 + codeW, botY, labelW, rowH);
            drawRect(x0 + codeW + labelW, botY, steps * stepW, rowH);

            drawCellText("Nr.", x0 + 4, topY - 12, true, 8.5f);
            drawCellText("Kriterium", x0 + codeW + 4, topY - 12, true, 8.5f);
            drawCellText(leftLabel + "  ↔  " + rightLabel, x0 + codeW + labelW + 3, topY - 10, false, 6.8f);
            for (int s = 1; s <= steps; s++) {
                float sx = x0 + codeW + labelW + (s - 1) * stepW;
                drawCellText(String.valueOf(s), sx + stepW * 0.36f, botY + 4, true, 8f);
            }
            y = botY;
        }

        void drawRubricCategoryRow(String category, float totalW) throws IOException {
            float rowH = 16f;
            ensureSpace(rowH);
            float botY = y - rowH;
            stream.setNonStrokingColor(new Color(243, 244, 246));
            stream.addRect(MARGIN, botY, totalW, rowH);
            stream.fill();
            stream.setNonStrokingColor(Color.BLACK);
            drawRect(MARGIN, botY, totalW, rowH);
            drawCellText(category, MARGIN + 4, y - 11.5f, true, 8.5f);
            y = botY;
        }

        void drawRubricCriterionRow(
                String code,
                String label,
                float codeW,
                float labelW,
                float stepW,
                int steps,
                int selectedStep) throws IOException {
            float fontSize = 8.2f;
            float lineStep = 10.5f;
            String safeLabel = sanitizeForFont(label, fonts.unicode());
            List<String> lines = wrap(safeLabel, fonts.regular(), fontSize, labelW - 8f);
            float rowH = Math.max(17f, lines.size() * lineStep + 6f);
            ensureSpace(rowH);

            float x0 = MARGIN;
            float topY = y;
            float botY = y - rowH;

            drawRect(x0, botY, codeW, rowH);
            drawRect(x0 + codeW, botY, labelW, rowH);
            for (int s = 1; s <= steps; s++) {
                float sx = x0 + codeW + labelW + (s - 1) * stepW;
                drawRect(sx, botY, stepW, rowH);
                if (s == selectedStep) {
                    drawCellText("X", sx + stepW * 0.34f, botY + (rowH - 8f) / 2f, true, 9.5f);
                }
            }

            drawCellText(code, x0 + 4, topY - 11f, false, fontSize);
            float ly = topY - 11f;
            for (String line : lines) {
                drawCellText(line, x0 + codeW + 4, ly, false, fontSize);
                ly -= lineStep;
            }
            y = botY;
        }

        private void drawRect(float x, float bottomY, float w, float h) throws IOException {
            stream.setLineWidth(0.5f);
            stream.addRect(x, bottomY, w, h);
            stream.stroke();
        }

        private void drawCellText(String text, float x, float baselineY, boolean bold, float size) throws IOException {
            PDFont font = bold ? fonts.bold() : fonts.regular();
            stream.beginText();
            stream.setFont(font, size);
            stream.newLineAtOffset(x, baselineY);
            stream.showText(sanitizeForFont(text, fonts.unicode()));
            stream.endText();
        }

        void close() throws IOException {
            if (stream != null) {
                stream.close();
                stream = null;
            }
        }

        private static List<String> wrap(String text, PDFont font, float fontSize, float maxWidth) throws IOException {
            List<String> lines = new ArrayList<>();
            for (String paragraph : text.split("\\r?\\n")) {
                if (paragraph.isEmpty()) {
                    lines.add("");
                    continue;
                }
                StringBuilder current = new StringBuilder();
                for (String word : paragraph.split("\\s+")) {
                    String candidate = current.isEmpty() ? word : current + " " + word;
                    float width = font.getStringWidth(candidate) / 1000f * fontSize;
                    if (width > maxWidth && !current.isEmpty()) {
                        lines.add(current.toString());
                        current = new StringBuilder(word);
                    } else {
                        current = new StringBuilder(candidate);
                    }
                }
                if (!current.isEmpty()) {
                    lines.add(current.toString());
                }
            }
            return lines;
        }

        private static String sanitizeForFont(String text, boolean unicode) {
            if (text == null) {
                return "";
            }
            String cleaned = text.replace('\t', ' ').replaceAll("[\\p{Cntrl}&&[^\r\n]]", "");
            if (unicode) {
                return cleaned;
            }
            String normalized = Normalizer.normalize(cleaned, Normalizer.Form.NFC);
            StringBuilder out = new StringBuilder(normalized.length());
            for (int i = 0; i < normalized.length(); i++) {
                char c = normalized.charAt(i);
                out.append(c <= 0xFF ? c : '?');
            }
            return out.toString();
        }
    }
}
