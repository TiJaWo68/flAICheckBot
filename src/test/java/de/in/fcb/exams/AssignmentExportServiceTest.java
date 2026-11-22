package de.in.fcb.exams;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.apache.pdfbox.Loader;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class AssignmentExportServiceTest {

    private AssignmentService assignmentService;
    private AssignmentExportService exportService;

    @BeforeEach
    void setUp() {
        assignmentService = mock(AssignmentService.class);
        exportService = new AssignmentExportService(assignmentService);
    }

    @Test
    void exportsValidPdfAndCsvWithUtf8Characters() throws Exception {
        UUID studentId = UUID.randomUUID();
        SchoolClass schoolClass = new SchoolClass();
        schoolClass.setName("8b");
        TestDefinition test = new TestDefinition();
        test.setTitle("Französisch Unit 3");
        Assignment assignment = new Assignment();
        assignment.setTitle("Klassenarbeit Französisch");
        assignment.setExamDate(LocalDate.of(2026, 11, 17));

        Student student = new Student();
        student.setId(studentId);
        student.setExternalId("S01");
        student.setDisplayAlias("Max Müller");

        StudentWork work = new StudentWork();
        work.setStudentId(studentId);
        work.setStatus(StudentWorkStatus.REVIEWED);
        work.setAchievedPoints(new BigDecimal("18.00"));
        work.setMaxPoints(new BigDecimal("20.00"));
        work.setOverallFeedback("Très bien! Guter Ausdruck und präzise Grammatik.");
        work.setGradingJson("[{\"position\":1}]");

        when(assignmentService.parseTaskEvaluations(work.getGradingJson())).thenReturn(List.of(
                new TaskEvaluation(1, "Compréhension", "Oui", new BigDecimal("18.00"), new BigDecimal("20.00"),
                        "Sehr gut gelöst.", "")));

        byte[] pdfBytes = exportService.exportPdf(
                assignment, schoolClass, test, List.of(work), Map.of(studentId, student));
        assertThat(pdfBytes).isNotEmpty();
        try (PDDocument pdf = Loader.loadPDF(pdfBytes)) {
            String extracted = new PDFTextStripper().getText(pdf);
            assertThat(extracted).contains("Klassenarbeit");
            assertThat(extracted).contains("S01");
        }

        byte[] csvBytes = exportService.exportCsv(assignment, List.of(work), Map.of(studentId, student));
        String csv = new String(csvBytes, StandardCharsets.UTF_8);
        assertThat(csv).startsWith("\uFEFF");
        assertThat(csv).contains("S01");
        assertThat(csv).contains("Max Müller");
        assertThat(csv).contains("90.0");
    }

    @Test
    void rendersPerStudentPageBreaksAndRubricSheetInPdf() throws Exception {
        UUID s1Id = UUID.randomUUID();
        UUID s2Id = UUID.randomUUID();
        SchoolClass schoolClass = new SchoolClass();
        schoolClass.setName("10b");

        RubricDefinition rubric = new RubricDefinition(
                "Bewertungskriterien der schriftlichen Ausarbeitung",
                6,
                "Trifft über die Maßen zu",
                "Trifft gar nicht zu",
                "Inhalt höher gewichten.",
                List.of(
                        new RubricCriterion("1.1", "Inhalt", "Gedankenführung"),
                        new RubricCriterion("2.1", "Sprache", "Fachwortschatz")));
        TestDefinition test = new TestDefinition();
        test.setTitle("Facharbeit");
        test.setRubricJson(RubricJsonCodec.serializeRubric(rubric));

        Assignment assignment = new Assignment();
        assignment.setTitle("Facharbeit 2026");
        assignment.setExamDate(LocalDate.of(2026, 11, 22));

        Student s1 = new Student();
        s1.setId(s1Id);
        s1.setExternalId("JM");
        Student s2 = new Student();
        s2.setId(s2Id);
        s2.setExternalId("NdA");

        StudentWork w1 = new StudentWork();
        w1.setStudentId(s1Id);
        w1.setStatus(StudentWorkStatus.REVIEWED);
        w1.setOverallFeedback("Gute Arbeit.");
        w1.setRubricRatingsJson(RubricJsonCodec.serializeRatings(List.of(
                new RubricRating("1.1", 2, ""),
                new RubricRating("2.1", 1, ""))));

        StudentWork w2 = new StudentWork();
        w2.setStudentId(s2Id);
        w2.setStatus(StudentWorkStatus.AI_GRADED);
        w2.setOverallFeedback("Solide Struktur.");

        byte[] pdfBytes = exportService.exportPdf(
                assignment, schoolClass, test, List.of(w1, w2), Map.of(s1Id, s1, s2Id, s2));

        try (PDDocument pdf = Loader.loadPDF(pdfBytes)) {
            assertThat(pdf.getNumberOfPages()).isEqualTo(4);
            PDFTextStripper stripper = new PDFTextStripper();
            stripper.setStartPage(1);
            stripper.setEndPage(1);
            assertThat(stripper.getText(pdf)).contains("Gedankenführung").contains("X");
            stripper.setStartPage(3);
            stripper.setEndPage(3);
            assertThat(stripper.getText(pdf)).contains("NdA");
        }
    }

    @Test
    void buildsSafeExportFileNameWithTitleClassDateAndTime() {
        Assignment assignment = new Assignment();
        assignment.setTitle("Facharbeit / Englisch");
        SchoolClass schoolClass = new SchoolClass();
        schoolClass.setName("10b");

        String fileName = AssignmentExportService.buildExportFileName(
                "flaicheckbot-bericht",
                assignment,
                schoolClass,
                LocalDateTime.of(2026, 11, 22, 22, 41),
                "pdf");

        assertThat(fileName).isEqualTo("flaicheckbot-bericht_Facharbeit-Englisch_10b_2026-11-22_22-41.pdf");
    }
}
