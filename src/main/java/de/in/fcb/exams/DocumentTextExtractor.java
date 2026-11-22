package de.in.fcb.exams;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.regex.Pattern;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

import javax.xml.XMLConstants;
import javax.xml.parsers.DocumentBuilder;
import javax.xml.parsers.DocumentBuilderFactory;
import javax.xml.parsers.ParserConfigurationException;

import org.apache.pdfbox.Loader;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.springframework.stereotype.Component;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.Node;
import org.w3c.dom.NodeList;
import org.xml.sax.SAXException;

/**
 * Extracts plain text from uploaded exam definitions ({@code .pdf},
 * {@code .docx}, {@code .txt}, {@code .md}).
 */
@Component
public class DocumentTextExtractor {

    private static final String DOCX_DOCUMENT_ENTRY = "word/document.xml";
    private static final Pattern CATEGORY_CODE = Pattern.compile("^\\d+$");
    private static final Pattern CRITERION_CODE = Pattern.compile("^\\d+\\.\\d+$");

    public String extractText(String filename, byte[] content) throws IOException {
        if (filename == null || filename.isBlank()) {
            throw new IllegalArgumentException("Filename must not be blank");
        }
        if (content == null || content.length == 0) {
            throw new IllegalArgumentException("Uploaded document is empty");
        }

        String lower = filename.trim().toLowerCase(Locale.ROOT);
        if (lower.endsWith(".pdf")) {
            return extractFromPdf(content);
        }
        if (lower.endsWith(".docx")) {
            return extractFromDocx(content);
        }
        if (lower.endsWith(".txt") || lower.endsWith(".md")) {
            return new String(content, StandardCharsets.UTF_8).trim();
        }
        throw new IllegalArgumentException("Unsupported document format: " + filename);
    }

    private String extractFromPdf(byte[] content) throws IOException {
        try (PDDocument document = Loader.loadPDF(content)) {
            PDFTextStripper stripper = new PDFTextStripper();
            return stripper.getText(document).trim();
        }
    }

    private String extractFromDocx(byte[] content) throws IOException {
        try (ZipInputStream zip = new ZipInputStream(new ByteArrayInputStream(content))) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                if (DOCX_DOCUMENT_ENTRY.equals(entry.getName())) {
                    return parseWordDocumentXml(zip);
                }
            }
        }
        throw new IOException("Invalid DOCX archive: missing " + DOCX_DOCUMENT_ENTRY);
    }

    /**
     * Deterministically extracts the written-paper evaluation rubric table from a
     * {@code .docx} file (preferring a table associated with written evaluation
     * over checklist or oral presentation tables).
     */
    public Optional<RubricDefinition> extractDocxWrittenRubric(byte[] content) throws IOException {
        if (content == null || content.length == 0) {
            return Optional.empty();
        }
        try (ZipInputStream zip = new ZipInputStream(new ByteArrayInputStream(content))) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                if (DOCX_DOCUMENT_ENTRY.equals(entry.getName())) {
                    return parseWrittenRubricFromXml(zip);
                }
            }
        }
        return Optional.empty();
    }

    private Optional<RubricDefinition> parseWrittenRubricFromXml(InputStream xmlStream) throws IOException {
        try {
            Document doc = newSecureDocumentBuilder().parse(xmlStream);
            NodeList bodies = doc.getElementsByTagNameNS("*", "body");
            if (bodies.getLength() == 0) {
                return Optional.empty();
            }
            Element body = (Element) bodies.item(0);

            String lastHeading = "";
            RubricDefinition fallbackRubric = null;
            NodeList children = body.getChildNodes();
            for (int i = 0; i < children.getLength(); i++) {
                Node child = children.item(i);
                if (child.getNodeType() != Node.ELEMENT_NODE) {
                    continue;
                }
                String local = child.getLocalName();
                if ("p".equals(local)) {
                    String text = collectText((Element) child);
                    if (!text.isBlank()) {
                        lastHeading = text;
                    }
                } else if ("tbl".equals(local)) {
                    Optional<RubricDefinition> parsed = parseRubricTable((Element) child, lastHeading);
                    if (parsed.isPresent()) {
                        String headingLower = lastHeading.toLowerCase(Locale.ROOT);
                        if (headingLower.contains("schriftlich") || headingLower.contains("ausarbeitung")
                                || headingLower.contains("facharbeit")) {
                            return parsed;
                        }
                        if (fallbackRubric == null && !headingLower.contains("präsentation")
                                && !headingLower.contains("kolloquium")) {
                            fallbackRubric = parsed.get();
                        }
                    }
                }
            }
            return Optional.ofNullable(fallbackRubric);
        } catch (ParserConfigurationException | SAXException exception) {
            throw new IOException("Failed to parse DOCX rubric XML content", exception);
        }
    }

    private static Optional<RubricDefinition> parseRubricTable(Element table, String heading) {
        List<RubricCriterion> criteria = new ArrayList<>();
        String currentCategory = "";
        int maxRatingColumns = 0;

        NodeList rows = table.getElementsByTagNameNS("*", "tr");
        for (int r = 0; r < rows.getLength(); r++) {
            Element row = (Element) rows.item(r);
            List<String> cells = extractRowCells(row);
            if (cells.size() < 2) {
                continue;
            }
            String col0 = cells.get(0);
            String col1 = cells.get(1);
            if (CATEGORY_CODE.matcher(col0).matches() && !col1.isBlank()) {
                currentCategory = col1;
            } else if (CRITERION_CODE.matcher(col0).matches() && !col1.isBlank()) {
                criteria.add(new RubricCriterion(col0, currentCategory, col1));
                int trailingCols = cells.size() - 2;
                if (trailingCols > maxRatingColumns) {
                    maxRatingColumns = trailingCols;
                }
            }
        }

        if (criteria.isEmpty()) {
            return Optional.empty();
        }
        int steps = maxRatingColumns >= 2 && maxRatingColumns <= 10 ? maxRatingColumns : 6;
        String title = heading != null && !heading.isBlank() ? heading : "Bewertungsbogen";
        return Optional.of(new RubricDefinition(
                title,
                steps,
                "Trifft über die Maßen zu",
                "Trifft gar nicht zu",
                "",
                List.copyOf(criteria)));
    }

    private static List<String> extractRowCells(Element row) {
        List<String> cells = new ArrayList<>();
        NodeList children = row.getChildNodes();
        for (int i = 0; i < children.getLength(); i++) {
            Node child = children.item(i);
            if (child.getNodeType() == Node.ELEMENT_NODE && "tc".equals(child.getLocalName())) {
                cells.add(collectText((Element) child));
            }
        }
        return cells;
    }

    private static String collectText(Element element) {
        NodeList textNodes = element.getElementsByTagNameNS("*", "t");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < textNodes.getLength(); i++) {
            String segment = textNodes.item(i).getTextContent();
            if (segment != null) {
                sb.append(segment);
            }
        }
        return sb.toString().replaceAll("\\s+", " ").trim();
    }

    private static DocumentBuilder newSecureDocumentBuilder() throws ParserConfigurationException {
        DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
        factory.setFeature(XMLConstants.FEATURE_SECURE_PROCESSING, true);
        factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        factory.setNamespaceAware(true);
        return factory.newDocumentBuilder();
    }

    private String parseWordDocumentXml(InputStream xmlStream) throws IOException {
        try {
            Document doc = newSecureDocumentBuilder().parse(xmlStream);

            StringBuilder result = new StringBuilder();
            NodeList paragraphs = doc.getElementsByTagNameNS("*", "p");
            for (int i = 0; i < paragraphs.getLength(); i++) {
                Element paragraph = (Element) paragraphs.item(i);
                NodeList textNodes = paragraph.getElementsByTagNameNS("*", "t");
                StringBuilder line = new StringBuilder();
                for (int j = 0; j < textNodes.getLength(); j++) {
                    String segment = textNodes.item(j).getTextContent();
                    if (segment != null) {
                        line.append(segment);
                    }
                }
                if (!line.isEmpty()) {
                    if (!result.isEmpty()) {
                        result.append('\n');
                    }
                    result.append(line);
                }
            }
            return result.toString().trim();
        } catch (ParserConfigurationException | SAXException exception) {
            throw new IOException("Failed to parse DOCX XML content", exception);
        }
    }
}
