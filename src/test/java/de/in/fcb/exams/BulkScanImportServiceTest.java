package de.in.fcb.exams;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.List;
import java.util.UUID;

import javax.imageio.ImageIO;

import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import org.junit.jupiter.api.Test;

import de.in.fcb.admin.AppSettingService;
import de.in.fcb.ai.AiClient;
import de.in.fcb.ai.AiClient.ScanPageHeaderAnalysis;
import de.in.fcb.ai.AiConfig;
import de.in.fcb.ai.AiPreset;

class BulkScanImportServiceTest {

    @Test
    void splitsBatchPdfMatchesUnassignedStudentsAndCommitsRedactions() throws IOException {
        SimplexDuplexPdfService simplexService = new SimplexDuplexPdfService();
        AiClient aiClient = mock(AiClient.class);
        AppSettingService settingService = mock(AppSettingService.class);
        AssignmentService assignmentService = mock(AssignmentService.class);
        SchoolClassService classService = mock(SchoolClassService.class);

        UUID classId = UUID.randomUUID();
        UUID assignmentId = UUID.randomUUID();
        Assignment assignment = new Assignment();
        assignment.setId(assignmentId);
        assignment.setSchoolClassId(classId);

        Student alice = new Student();
        alice.setId(UUID.randomUUID());
        alice.setExternalId("S01");
        alice.setDisplayAlias("Alice Beispiel");

        Student alreadyDone = new Student();
        alreadyDone.setId(UUID.randomUUID());
        alreadyDone.setExternalId("S02");
        alreadyDone.setDisplayAlias("Bob Fertig");

        StudentWork bobWork = new StudentWork();
        bobWork.setId(UUID.randomUUID());
        bobWork.setStudentId(alreadyDone.getId());

        when(assignmentService.findAssignment(assignmentId)).thenReturn(assignment);
        when(classService.findStudents(classId)).thenReturn(List.of(alice, alreadyDone));
        when(assignmentService.findWorks(assignmentId)).thenReturn(List.of(bobWork));
        when(assignmentService.hasGradeableContent(bobWork)).thenReturn(true);
        when(settingService.getAiConfig()).thenReturn(
                new AiConfig(AiPreset.GEMINI, "https://example/v1", "key", "gemini-2.5-flash"));

        RedactionBox box = new RedactionBox(0.05, 0.03, 0.4, 0.08);
        when(aiClient.analyzeScanHeaders(any(), anyList(), anyList())).thenReturn(List.of(
                new ScanPageHeaderAnalysis(0, true, "Beispiel, Alice", box),
                new ScanPageHeaderAnalysis(1, false, "", null),
                new ScanPageHeaderAnalysis(2, true, "Unbekannter Gast", new RedactionBox(0.1, 0.05, 0.3, 0.06))));

        BulkScanImportService service = new BulkScanImportService(
                simplexService, aiClient, settingService, assignmentService, classService);

        byte[] batchPdf = createThreePagePdf();
        BulkScanImportService.PreparationResult prep = service.prepareFromBatchPdf(
                assignmentId, batchPdf, null, false, true, true);
        try {
            assertThat(prep.aiHeaderDetectionUsed()).isTrue();
            assertThat(prep.candidates()).hasSize(2);
            assertThat(prep.candidates().get(0).getPageCount()).isEqualTo(2);
            assertThat(prep.candidates().get(0).getAssignedStudentId()).isEqualTo(alice.getId());
            assertThat(prep.candidates().get(0).getSuggestedRedaction()).isEqualTo(box);
            assertThat(prep.candidates().get(1).getPageCount()).isEqualTo(1);
            assertThat(prep.candidates().get(1).getAssignedStudentId()).isNull();

            // Assign candidate 2 via inline new student creation
            prep.candidates().get(1).setCreateNewStudentName("Unbekannter Gast");
            Student createdGuest = new Student();
            createdGuest.setId(UUID.randomUUID());
            when(classService.createStudentWithNextExternalId(classId, "Unbekannter Gast", "S"))
                    .thenReturn(createdGuest);

            StudentWork aliceWork = new StudentWork();
            aliceWork.setId(UUID.randomUUID());
            StudentWork guestWork = new StudentWork();
            guestWork.setId(UUID.randomUUID());
            when(assignmentService.ensureStudentWork(assignmentId, alice.getId())).thenReturn(aliceWork);
            when(assignmentService.ensureStudentWork(assignmentId, createdGuest.getId())).thenReturn(guestWork);

            int imported = service.commitImport(assignmentId, prep.candidates());
            assertThat(imported).isEqualTo(2);
            verify(assignmentService).uploadRenderedPages(eq(aliceWork.getId()), anyList(), eq(box));
            verify(assignmentService).uploadRenderedPages(eq(guestWork.getId()), anyList(), any());
        } finally {
            prep.cleanup();
        }
    }

    @Test
    void preparesIndividualFilesWithTimestampFilenames() throws IOException {
        SimplexDuplexPdfService simplexService = new SimplexDuplexPdfService();
        AiClient aiClient = mock(AiClient.class);
        AppSettingService settingService = mock(AppSettingService.class);
        AssignmentService assignmentService = mock(AssignmentService.class);
        SchoolClassService classService = mock(SchoolClassService.class);

        UUID assignmentId = UUID.randomUUID();
        UUID classId = UUID.randomUUID();
        Assignment assignment = new Assignment();
        assignment.setId(assignmentId);
        assignment.setSchoolClassId(classId);
        when(assignmentService.findAssignment(assignmentId)).thenReturn(assignment);
        when(classService.findStudents(classId)).thenReturn(List.of());
        when(assignmentService.findWorks(assignmentId)).thenReturn(List.of());
        when(settingService.getAiConfig()).thenReturn(new AiConfig(AiPreset.DISABLED, "", "", ""));

        BulkScanImportService service = new BulkScanImportService(
                simplexService, aiClient, settingService, assignmentService, classService);

        byte[] png = createWhiteImageWithLine();
        BulkScanImportService.PreparationResult res = service.prepareFromIndividualFiles(
                assignmentId,
                List.of(new BulkScanImportService.UploadedFile("20261127_141502.png", png)),
                true,
                false);
        try {
            assertThat(res.candidates()).hasSize(1);
            assertThat(res.candidates().get(0).getSourceLabel()).isEqualTo("20261127_141502.png");
        } finally {
            res.cleanup();
        }
    }

    @Test
    void preservesCandidatesForManualAssignmentWhenAiHeaderDetectionFails() throws IOException {
        SimplexDuplexPdfService simplexService = new SimplexDuplexPdfService();
        AiClient aiClient = mock(AiClient.class);
        AppSettingService settingService = mock(AppSettingService.class);
        AssignmentService assignmentService = mock(AssignmentService.class);
        SchoolClassService classService = mock(SchoolClassService.class);

        UUID assignmentId = UUID.randomUUID();
        UUID classId = UUID.randomUUID();
        Assignment assignment = new Assignment();
        assignment.setId(assignmentId);
        assignment.setSchoolClassId(classId);
        when(assignmentService.findAssignment(assignmentId)).thenReturn(assignment);
        when(classService.findStudents(classId)).thenReturn(List.of());
        when(assignmentService.findWorks(assignmentId)).thenReturn(List.of());
        when(settingService.getAiConfig()).thenReturn(
                new AiConfig(AiPreset.GEMINI, "https://example/v1", "key", "gemini-2.5-flash"));
        when(aiClient.analyzeScanHeaders(any(), anyList(), anyList()))
                .thenThrow(new IllegalStateException("API timeout"));

        BulkScanImportService service = new BulkScanImportService(
                simplexService, aiClient, settingService, assignmentService, classService);

        byte[] png = createWhiteImageWithLine();
        BulkScanImportService.PreparationResult res = service.prepareFromIndividualFiles(
                assignmentId,
                List.of(new BulkScanImportService.UploadedFile("20261127_141502.png", png)),
                true,
                true);
        try {
            assertThat(res.aiHeaderDetectionUsed()).isFalse();
            assertThat(res.warningMessage()).contains("API timeout");
            assertThat(res.candidates()).hasSize(1);
            assertThat(res.candidates().get(0).getAssignedStudentId()).isNull();
        } finally {
            res.cleanup();
        }
    }

    private byte[] createThreePagePdf() throws IOException {
        try (PDDocument doc = new PDDocument(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            PDType1Font font = new PDType1Font(Standard14Fonts.FontName.HELVETICA);
            for (int i = 1; i <= 3; i++) {
                PDPage page = new PDPage(PDRectangle.A4);
                doc.addPage(page);
                try (PDPageContentStream cs = new PDPageContentStream(doc, page)) {
                    cs.beginText();
                    cs.setFont(font, 16);
                    cs.newLineAtOffset(70, 750);
                    cs.showText("Exam Content Page " + i);
                    cs.endText();
                }
            }
            doc.save(out);
            return out.toByteArray();
        }
    }

    private byte[] createWhiteImageWithLine() throws IOException {
        BufferedImage img = new BufferedImage(200, 200, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, 200, 200);
        g.setColor(Color.BLACK);
        g.fillRect(30, 40, 140, 6);
        g.dispose();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ImageIO.write(img, "png", out);
        return out.toByteArray();
    }
}
