package de.in.fcb.exams;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

import javax.imageio.ImageIO;

import org.apache.pdfbox.Loader;
import org.apache.pdfbox.io.IOUtils;
import org.apache.pdfbox.io.RandomAccessReadBuffer;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.rendering.ImageType;
import org.apache.pdfbox.rendering.PDFRenderer;
import org.springframework.stereotype.Service;

/**
 * Renders PDF uploads page-by-page to PNG files (using temp-file PDFBox stream
 * caching to keep heap usage minimal), optionally interleaves simplex front/back
 * scanner stacks into duplex order, and filters out blank pages.
 */
@Service
public class SimplexDuplexPdfService {

    private static final float RENDER_DPI = 150f;
    private static final int DARK_LUMA_THRESHOLD = 200;
    private static final double MIN_INK_RATIO = 0.0002;
    private static final double MARGIN_RATIO = 0.075;

    public record MergeResult(
            List<byte[]> pagePngBytes,
            int frontPageCount,
            int backPageCount,
            int blankPagesSkipped) {}

    public record TempFileMergeResult(
            List<Path> pagePngFiles,
            int frontPageCount,
            int backPageCount,
            int blankPagesSkipped) {}

    public List<byte[]> renderPdfToPngs(byte[] pdfBytes, boolean skipBlankPages) throws IOException {
        return mergeSimplexToDuplex(pdfBytes, null, false, skipBlankPages).pagePngBytes();
    }

    /**
     * Merges a front-side PDF and an optional back-side PDF into reading order,
     * keeping at most one rendered {@link BufferedImage} in memory at a time.
     */
    public MergeResult mergeSimplexToDuplex(
            byte[] frontPdfBytes,
            byte[] backPdfBytes,
            boolean reverseBackPages,
            boolean skipBlankPages) throws IOException {
        if (frontPdfBytes == null || frontPdfBytes.length == 0) {
            throw new IllegalArgumentException("Front PDF must not be empty");
        }
        Path tempDir = Files.createTempDirectory("fcb-merge-");
        try {
            Path frontFile = tempDir.resolve("front.pdf");
            Files.write(frontFile, frontPdfBytes);
            Path backFile = null;
            if (backPdfBytes != null && backPdfBytes.length > 0) {
                backFile = tempDir.resolve("back.pdf");
                Files.write(backFile, backPdfBytes);
            }
            TempFileMergeResult fileResult = mergeSimplexToTempFiles(
                    frontFile, backFile, reverseBackPages, skipBlankPages, tempDir);
            List<byte[]> bytesList = new ArrayList<>(fileResult.pagePngFiles().size());
            for (Path pageFile : fileResult.pagePngFiles()) {
                bytesList.add(Files.readAllBytes(pageFile));
            }
            return new MergeResult(
                    bytesList,
                    fileResult.frontPageCount(),
                    fileResult.backPageCount(),
                    fileResult.blankPagesSkipped());
        } finally {
            deleteRecursively(tempDir);
        }
    }

    /**
     * Streams front and optional back PDF files page-by-page to PNG files under
     * {@code targetDir}, keeping heap usage low even on 25+ multi-page PDFs.
     */
    public TempFileMergeResult mergeSimplexToTempFiles(
            Path frontPdfFile,
            Path backPdfFile,
            boolean reverseBackPages,
            boolean skipBlankPages,
            Path targetDir) throws IOException {
        if (frontPdfFile == null || !Files.exists(frontPdfFile)) {
            throw new IllegalArgumentException("Front PDF file is required");
        }
        Files.createDirectories(targetDir);

        int frontCount;
        int backCount = 0;
        int skipped = 0;
        List<Path> resultFiles = new ArrayList<>();

        try (PDDocument frontDoc = Loader.loadPDF(frontPdfFile.toFile(), IOUtils.createTempFileOnlyStreamCache())) {
            frontCount = frontDoc.getNumberOfPages();
            PDFRenderer frontRenderer = new PDFRenderer(frontDoc);

            if (backPdfFile != null && Files.exists(backPdfFile) && Files.size(backPdfFile) > 0) {
                try (PDDocument backDoc = Loader.loadPDF(
                        backPdfFile.toFile(), IOUtils.createTempFileOnlyStreamCache())) {
                    backCount = backDoc.getNumberOfPages();
                    PDFRenderer backRenderer = new PDFRenderer(backDoc);
                    int max = Math.max(frontCount, backCount);
                    for (int i = 0; i < max; i++) {
                        if (i < frontCount) {
                            Path saved = renderSinglePageIfNotBlank(
                                    frontRenderer, i, skipBlankPages, targetDir);
                            if (saved != null) {
                                resultFiles.add(saved);
                            } else {
                                skipped++;
                            }
                        }
                        if (i < backCount) {
                            int backIndex = reverseBackPages ? (backCount - 1 - i) : i;
                            Path saved = renderSinglePageIfNotBlank(
                                    backRenderer, backIndex, skipBlankPages, targetDir);
                            if (saved != null) {
                                resultFiles.add(saved);
                            } else {
                                skipped++;
                            }
                        }
                    }
                }
            } else {
                for (int i = 0; i < frontCount; i++) {
                    Path saved = renderSinglePageIfNotBlank(frontRenderer, i, skipBlankPages, targetDir);
                    if (saved != null) {
                        resultFiles.add(saved);
                    } else {
                        skipped++;
                    }
                }
            }
        }
        return new TempFileMergeResult(resultFiles, frontCount, backCount, skipped);
    }

    /**
     * Renders an uploaded image or PDF file to temp PNG files under {@code targetDir}.
     */
    public TempFileMergeResult renderFileToTempPngs(
            File sourceFile,
            String filename,
            boolean skipBlankPages,
            Path targetDir) throws IOException {
        String lower = filename == null ? "" : filename.trim().toLowerCase();
        if (lower.endsWith(".pdf")) {
            return mergeSimplexToTempFiles(sourceFile.toPath(), null, false, skipBlankPages, targetDir);
        }
        Files.createDirectories(targetDir);
        BufferedImage img = ImageIO.read(sourceFile);
        if (img == null) {
            throw new IllegalArgumentException("Unsupported or corrupt image file: " + filename);
        }
        if (skipBlankPages && isBlankPage(img)) {
            return new TempFileMergeResult(List.of(), 1, 0, 1);
        }
        Path out = targetDir.resolve("page-" + UUID.randomUUID() + ".png");
        ImageIO.write(img, "png", out.toFile());
        return new TempFileMergeResult(List.of(out), 1, 0, 0);
    }

    private Path renderSinglePageIfNotBlank(
            PDFRenderer renderer,
            int pageIndex,
            boolean skipBlankPages,
            Path targetDir) throws IOException {
        BufferedImage image = renderer.renderImageWithDPI(pageIndex, RENDER_DPI, ImageType.RGB);
        if (skipBlankPages && isBlankPage(image)) {
            return null;
        }
        Path out = targetDir.resolve("page-" + UUID.randomUUID() + ".png");
        ImageIO.write(image, "png", out.toFile());
        return out;
    }

    boolean isBlankPage(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        if (width <= 0 || height <= 0) {
            return true;
        }
        int startX = (int) (width * MARGIN_RATIO);
        int endX = Math.max(startX + 1, (int) (width * (1.0 - MARGIN_RATIO)));
        int startY = (int) (height * MARGIN_RATIO);
        int endY = Math.max(startY + 1, (int) (height * (1.0 - MARGIN_RATIO)));

        long sampled = 0;
        long dark = 0;
        int step = 2;
        for (int y = startY; y < endY; y += step) {
            for (int x = startX; x < endX; x += step) {
                int rgb = image.getRGB(x, y);
                int r = (rgb >> 16) & 0xff;
                int g = (rgb >> 8) & 0xff;
                int b = rgb & 0xff;
                int luma = (299 * r + 587 * g + 114 * b) / 1000;
                if (luma < DARK_LUMA_THRESHOLD) {
                    dark++;
                }
                sampled++;
            }
        }
        if (sampled == 0) {
            return true;
        }
        return ((double) dark / sampled) < MIN_INK_RATIO;
    }

    public static void deleteRecursively(Path dir) {
        if (dir == null || !Files.exists(dir)) {
            return;
        }
        try (var stream = Files.walk(dir)) {
            stream.sorted((a, b) -> b.compareTo(a))
                    .forEach(p -> {
                        try {
                            Files.deleteIfExists(p);
                        } catch (IOException ignored) {
                        }
                    });
        } catch (IOException ignored) {
        }
    }
}
