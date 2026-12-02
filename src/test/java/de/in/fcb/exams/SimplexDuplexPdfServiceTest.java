package de.in.fcb.exams;

import static org.assertj.core.api.Assertions.assertThat;

import java.awt.Color;
import java.io.ByteArrayOutputStream;
import java.io.IOException;

import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.common.PDRectangle;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import org.junit.jupiter.api.Test;

class SimplexDuplexPdfServiceTest {

    private final SimplexDuplexPdfService service = new SimplexDuplexPdfService();

    @Test
    void mergesFrontAndReversedBackStacksAndSkipsBlankBackPage() throws IOException {
        byte[] frontPdf = createPdfWithPages("Front Page 1", "Front Page 2");
        // Reversed stack order: back of sheet 2 (blank) comes first, then back of sheet 1 (written)
        byte[] backPdf = createPdfWithPages("", "Back Page 1");

        SimplexDuplexPdfService.MergeResult result = service.mergeSimplexToDuplex(
                frontPdf, backPdf, true, true);

        assertThat(result.frontPageCount()).isEqualTo(2);
        assertThat(result.backPageCount()).isEqualTo(2);
        assertThat(result.blankPagesSkipped()).isEqualTo(1);
        assertThat(result.pagePngBytes()).hasSize(3);
    }

    private byte[] createPdfWithPages(String... pageTexts) throws IOException {
        try (PDDocument doc = new PDDocument(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            PDType1Font font = new PDType1Font(Standard14Fonts.FontName.HELVETICA_BOLD);
            for (String text : pageTexts) {
                PDPage page = new PDPage(PDRectangle.A4);
                doc.addPage(page);
                if (text != null && !text.isBlank()) {
                    try (PDPageContentStream cs = new PDPageContentStream(doc, page)) {
                        cs.setNonStrokingColor(Color.BLACK);
                        cs.beginText();
                        cs.setFont(font, 18);
                        cs.newLineAtOffset(80, 700);
                        cs.showText(text);
                        cs.endText();
                    }
                }
            }
            doc.save(out);
            return out.toByteArray();
        }
    }
}
