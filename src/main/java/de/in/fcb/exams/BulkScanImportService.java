package de.in.fcb.exams;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;
import java.util.function.Consumer;

import javax.imageio.ImageIO;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import de.in.fcb.admin.AppSettingService;
import de.in.fcb.ai.AiClient;
import de.in.fcb.ai.AiClient.ScanPageHeaderAnalysis;
import de.in.fcb.ai.AiConfig;

/**
 * Prepares bulk scan imports (multiple individual PDFs/images or a simplex/duplex
 * batch PDF) backed by temporary PNG files on disk to keep heap usage low,
 * runs AI header detection for splitting, student name extraction, and
 * name-redaction proposals, fuzzy-matches against unassigned students, and
 * persists the confirmed mappings.
 */
@Service
public class BulkScanImportService {

    private static final int AI_HEADER_MAX_WIDTH = 900;

    private final SimplexDuplexPdfService simplexDuplexService;
    private final AiClient aiClient;
    private final AppSettingService appSettingService;
    private final AssignmentService assignmentService;
    private final SchoolClassService classService;

    public BulkScanImportService(
            SimplexDuplexPdfService simplexDuplexService,
            AiClient aiClient,
            AppSettingService appSettingService,
            AssignmentService assignmentService,
            SchoolClassService classService) {
        this.simplexDuplexService = simplexDuplexService;
        this.aiClient = aiClient;
        this.appSettingService = appSettingService;
        this.assignmentService = assignmentService;
        this.classService = classService;
    }

    public record UploadedFile(String filename, byte[] content) {}

    public record UploadedTempFile(String filename, File file) {}

    public static final class ExamCandidate {
        private final String sourceLabel;
        private final List<Path> pageFiles;
        private String detectedStudentName;
        private RedactionBox suggestedRedaction;
        private boolean applyRedaction;
        private UUID assignedStudentId;
        private String createNewStudentName;

        public ExamCandidate(
                String sourceLabel,
                List<Path> pageFiles,
                String detectedStudentName,
                RedactionBox suggestedRedaction,
                UUID assignedStudentId) {
            this.sourceLabel = sourceLabel;
            this.pageFiles = new ArrayList<>(pageFiles);
            this.detectedStudentName = detectedStudentName != null ? detectedStudentName : "";
            this.suggestedRedaction = suggestedRedaction;
            this.applyRedaction = suggestedRedaction != null;
            this.assignedStudentId = assignedStudentId;
        }

        public String getSourceLabel() {
            return sourceLabel;
        }

        public List<Path> getPageFiles() {
            return pageFiles;
        }

        public int getPageCount() {
            return pageFiles.size();
        }

        public byte[] readPageBytes(int index) throws IOException {
            return Files.readAllBytes(pageFiles.get(index));
        }

        public List<byte[]> readAllPagesBytes() throws IOException {
            List<byte[]> result = new ArrayList<>(pageFiles.size());
            for (Path pageFile : pageFiles) {
                result.add(Files.readAllBytes(pageFile));
            }
            return result;
        }

        public String getDetectedStudentName() {
            return detectedStudentName;
        }

        public void setDetectedStudentName(String detectedStudentName) {
            this.detectedStudentName = detectedStudentName != null ? detectedStudentName : "";
        }

        public RedactionBox getSuggestedRedaction() {
            return suggestedRedaction;
        }

        public void setSuggestedRedaction(RedactionBox suggestedRedaction) {
            this.suggestedRedaction = suggestedRedaction;
        }

        public boolean isApplyRedaction() {
            return applyRedaction;
        }

        public void setApplyRedaction(boolean applyRedaction) {
            this.applyRedaction = applyRedaction;
        }

        public UUID getAssignedStudentId() {
            return assignedStudentId;
        }

        public void setAssignedStudentId(UUID assignedStudentId) {
            this.assignedStudentId = assignedStudentId;
        }

        public String getCreateNewStudentName() {
            return createNewStudentName;
        }

        public void setCreateNewStudentName(String createNewStudentName) {
            this.createNewStudentName = createNewStudentName;
        }
    }

    public record FileProgressItem(
            String label,
            String status, // PENDING, RENDERING, RENDERED, AI_ANALYZING, DONE, WARNING
            int pageCount,
            String detail) {}

    public record AnalysisProgress(
            int currentStep,
            int totalSteps,
            String currentLabel,
            String phase, // RENDERING, AI, DONE
            List<FileProgressItem> items) {}

    public record PreparationResult(
            List<ExamCandidate> candidates,
            int blankPagesSkipped,
            boolean aiHeaderDetectionUsed,
            Path tempDir,
            String warningMessage) {

        public PreparationResult(
                List<ExamCandidate> candidates,
                int blankPagesSkipped,
                boolean aiHeaderDetectionUsed,
                Path tempDir) {
            this(candidates, blankPagesSkipped, aiHeaderDetectionUsed, tempDir, null);
        }

        public void cleanup() {
            SimplexDuplexPdfService.deleteRecursively(tempDir);
        }
    }

    public PreparationResult prepareFromIndividualFiles(
            UUID assignmentId,
            List<UploadedFile> files,
            boolean skipBlankPages,
            boolean useAiHeaderDetection) throws IOException {
        if (files == null || files.isEmpty()) {
            throw new IllegalArgumentException("At least one file is required");
        }
        Path uploadTempDir = Files.createTempDirectory("fcb-upload-");
        try {
            List<UploadedTempFile> tempFiles = new ArrayList<>(files.size());
            int idx = 0;
            for (UploadedFile file : files) {
                if (file.content() == null || file.content().length == 0) {
                    continue;
                }
                Path tempFile = uploadTempDir.resolve("in-" + (idx++) + ".bin");
                Files.write(tempFile, file.content());
                tempFiles.add(new UploadedTempFile(file.filename(), tempFile.toFile()));
            }
            return prepareFromIndividualTempFiles(assignmentId, tempFiles, skipBlankPages, useAiHeaderDetection);
        } finally {
            SimplexDuplexPdfService.deleteRecursively(uploadTempDir);
        }
    }

    public PreparationResult prepareFromIndividualTempFiles(
            UUID assignmentId,
            List<UploadedTempFile> files,
            boolean skipBlankPages,
            boolean useAiHeaderDetection) throws IOException {
        return prepareFromIndividualTempFiles(assignmentId, files, skipBlankPages, useAiHeaderDetection, null);
    }

    public PreparationResult prepareFromIndividualTempFiles(
            UUID assignmentId,
            List<UploadedTempFile> files,
            boolean skipBlankPages,
            boolean useAiHeaderDetection,
            Consumer<AnalysisProgress> progressListener) throws IOException {
        if (files == null || files.isEmpty()) {
            throw new IllegalArgumentException("At least one file is required");
        }
        List<UploadedTempFile> validFiles = files.stream()
                .filter(f -> f.file() != null && f.file().exists() && f.file().length() > 0)
                .toList();
        Path workTempDir = Files.createTempDirectory("fcb-bulk-");
        try {
            List<ExamCandidate> candidates = new ArrayList<>();
            List<byte[]> firstPageThumbnails = new ArrayList<>();
            int blankSkipped = 0;

            List<FileProgressItem> progressItems = new ArrayList<>(validFiles.size());
            for (UploadedTempFile f : validFiles) {
                progressItems.add(new FileProgressItem(f.filename(), "PENDING", 0, ""));
            }
            int totalSteps = validFiles.size() * (useAiHeaderDetection ? 2 : 1);
            emitProgress(progressListener, 0, totalSteps, "", "RENDERING", progressItems);

            for (int i = 0; i < validFiles.size(); i++) {
                UploadedTempFile file = validFiles.get(i);
                progressItems.set(i, new FileProgressItem(file.filename(), "RENDERING", 0, ""));
                emitProgress(progressListener, i, totalSteps, file.filename(), "RENDERING", progressItems);

                SimplexDuplexPdfService.TempFileMergeResult rendered = simplexDuplexService.renderFileToTempPngs(
                        file.file(), file.filename(), skipBlankPages, workTempDir);
                blankSkipped += rendered.blankPagesSkipped();
                List<Path> pages = rendered.pagePngFiles();
                if (!pages.isEmpty()) {
                    candidates.add(new ExamCandidate(file.filename(), pages, "", null, null));
                    if (useAiHeaderDetection) {
                        firstPageThumbnails.add(createScaledJpegForAi(pages.get(0)));
                    }
                    progressItems.set(i, new FileProgressItem(
                            file.filename(), useAiHeaderDetection ? "RENDERED" : "DONE", pages.size(), ""));
                } else {
                    progressItems.set(i, new FileProgressItem(file.filename(), "WARNING", 0, ""));
                }
                emitProgress(progressListener, i + 1, totalSteps, file.filename(), "RENDERING", progressItems);
            }

            boolean aiUsed = false;
            String warning = null;
            AiConfig config = appSettingService.getAiConfig();
            if (useAiHeaderDetection && config.isConfigured() && !firstPageThumbnails.isEmpty()) {
                try {
                    List<Student> unassigned = findUnassignedStudents(assignmentId);
                    List<String> knownNames = toKnownNames(unassigned);
                    Set<UUID> claimed = new HashSet<>();
                    int batchSize = 6;
                    for (int start = 0; start < firstPageThumbnails.size(); start += batchSize) {
                        int end = Math.min(firstPageThumbnails.size(), start + batchSize);
                        for (int idx = start; idx < end && idx < progressItems.size(); idx++) {
                            FileProgressItem prev = progressItems.get(idx);
                            progressItems.set(idx, new FileProgressItem(
                                    prev.label(), "AI_ANALYZING", prev.pageCount(), ""));
                        }
                        emitProgress(progressListener,
                                validFiles.size() + start, totalSteps,
                                candidates.get(start).getSourceLabel(), "AI", progressItems);

                        List<byte[]> slice = firstPageThumbnails.subList(start, end);
                        List<ScanPageHeaderAnalysis> analyses = aiClient.analyzeScanHeaders(config, slice, knownNames);
                        for (int offset = 0; offset < slice.size() && offset < analyses.size(); offset++) {
                            int idx = start + offset;
                            ScanPageHeaderAnalysis a = analyses.get(offset);
                            ExamCandidate c = candidates.get(idx);
                            c.setDetectedStudentName(a.detectedStudentName());
                            c.setSuggestedRedaction(a.suggestedNameRedaction());
                            c.setApplyRedaction(a.suggestedNameRedaction() != null);
                            UUID match = findBestUnassignedMatch(a.detectedStudentName(), unassigned, claimed);
                            if (match != null) {
                                c.setAssignedStudentId(match);
                                claimed.add(match);
                            }
                            progressItems.set(idx, new FileProgressItem(
                                    c.getSourceLabel(), "DONE", c.getPageCount(), c.getDetectedStudentName()));
                        }
                        emitProgress(progressListener,
                                validFiles.size() + end, totalSteps,
                                candidates.get(end - 1).getSourceLabel(), "AI", progressItems);
                    }
                    aiUsed = true;
                } catch (Exception ex) {
                    warning = ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName();
                    for (int idx = 0; idx < progressItems.size(); idx++) {
                        FileProgressItem prev = progressItems.get(idx);
                        if (!"DONE".equals(prev.status())) {
                            progressItems.set(idx, new FileProgressItem(
                                    prev.label(), "WARNING", prev.pageCount(), ""));
                        }
                    }
                }
            }
            emitProgress(progressListener, totalSteps, totalSteps, "", "DONE", progressItems);
            return new PreparationResult(candidates, blankSkipped, aiUsed, workTempDir, warning);
        } catch (Throwable error) {
            SimplexDuplexPdfService.deleteRecursively(workTempDir);
            throw error;
        }
    }

    private void emitProgress(
            Consumer<AnalysisProgress> listener,
            int current,
            int total,
            String label,
            String phase,
            List<FileProgressItem> items) {
        if (listener != null) {
            listener.accept(new AnalysisProgress(current, Math.max(1, total), label, phase, List.copyOf(items)));
        }
    }

    public PreparationResult prepareFromBatchPdf(
            UUID assignmentId,
            byte[] frontPdfBytes,
            byte[] backPdfBytes,
            boolean reverseBackPages,
            boolean skipBlankPages,
            boolean useAiHeaderDetection) throws IOException {
        if (frontPdfBytes == null || frontPdfBytes.length == 0) {
            throw new IllegalArgumentException("Front PDF must not be empty");
        }
        Path uploadTempDir = Files.createTempDirectory("fcb-batch-in-");
        try {
            Path frontFile = uploadTempDir.resolve("front.pdf");
            Files.write(frontFile, frontPdfBytes);
            Path backFile = null;
            if (backPdfBytes != null && backPdfBytes.length > 0) {
                backFile = uploadTempDir.resolve("back.pdf");
                Files.write(backFile, backPdfBytes);
            }
            return prepareFromBatchTempPdf(
                    assignmentId, frontFile, backFile, reverseBackPages, skipBlankPages, useAiHeaderDetection);
        } finally {
            SimplexDuplexPdfService.deleteRecursively(uploadTempDir);
        }
    }

    public PreparationResult prepareFromBatchTempPdf(
            UUID assignmentId,
            Path frontPdfFile,
            Path backPdfFile,
            boolean reverseBackPages,
            boolean skipBlankPages,
            boolean useAiHeaderDetection) throws IOException {
        Path workTempDir = Files.createTempDirectory("fcb-bulk-");
        try {
            SimplexDuplexPdfService.TempFileMergeResult merged = simplexDuplexService.mergeSimplexToTempFiles(
                    frontPdfFile, backPdfFile, reverseBackPages, skipBlankPages, workTempDir);
            List<Path> pages = merged.pagePngFiles();
            if (pages.isEmpty()) {
                throw new IllegalArgumentException("No non-blank pages found in uploaded PDF(s)");
            }

            List<ExamCandidate> candidates = new ArrayList<>();
            boolean aiUsed = false;
            String warning = null;
            AiConfig config = appSettingService.getAiConfig();
            if (useAiHeaderDetection && config.isConfigured()) {
                try {
                    List<byte[]> aiThumbnails = new ArrayList<>(pages.size());
                    for (Path p : pages) {
                        aiThumbnails.add(createScaledJpegForAi(p));
                    }
                    List<Student> unassigned = findUnassignedStudents(assignmentId);
                    List<ScanPageHeaderAnalysis> analyses = aiClient.analyzeScanHeaders(
                            config, aiThumbnails, toKnownNames(unassigned));
                    Set<UUID> claimed = new HashSet<>();

                    List<Integer> startIndices = new ArrayList<>();
                    for (int i = 0; i < pages.size(); i++) {
                        boolean isStart = (i == 0) || (i < analyses.size() && analyses.get(i).newExamStart());
                        if (isStart) {
                            startIndices.add(i);
                        }
                    }
                    for (int g = 0; g < startIndices.size(); g++) {
                        int from = startIndices.get(g);
                        int to = (g + 1 < startIndices.size()) ? startIndices.get(g + 1) : pages.size();
                        List<Path> groupPages = pages.subList(from, to);
                        ScanPageHeaderAnalysis header = from < analyses.size() ? analyses.get(from) : null;
                        String detectedName = header != null ? header.detectedStudentName() : "";
                        RedactionBox redaction = header != null ? header.suggestedNameRedaction() : null;
                        UUID match = findBestUnassignedMatch(detectedName, unassigned, claimed);
                        if (match != null) {
                            claimed.add(match);
                        }
                        String label = "Seiten " + (from + 1) + (to - from > 1 ? "–" + to : "");
                        candidates.add(new ExamCandidate(label, groupPages, detectedName, redaction, match));
                    }
                    aiUsed = true;
                } catch (Exception ex) {
                    warning = ex.getMessage() != null ? ex.getMessage() : ex.getClass().getSimpleName();
                    candidates.clear();
                }
            }
            if (candidates.isEmpty()) {
                String label = "Seiten 1" + (pages.size() > 1 ? "–" + pages.size() : "");
                candidates.add(new ExamCandidate(label, pages, "", null, null));
            }

            return new PreparationResult(candidates, merged.blankPagesSkipped(), aiUsed, workTempDir, warning);
        } catch (Throwable error) {
            SimplexDuplexPdfService.deleteRecursively(workTempDir);
            throw error;
        }
    }

    /**
     * Returns all students in the assignment's class that do not yet have any
     * uploaded scan pages or digital text submission.
     */
    @Transactional(readOnly = true)
    public List<Student> findUnassignedStudents(UUID assignmentId) {
        Assignment assignment = assignmentService.findAssignment(assignmentId);
        List<Student> allStudents = classService.findStudents(assignment.getSchoolClassId());
        Set<UUID> alreadyAssigned = new HashSet<>();
        for (StudentWork work : assignmentService.findWorks(assignmentId)) {
            if (assignmentService.hasGradeableContent(work)) {
                alreadyAssigned.add(work.getStudentId());
            }
        }
        List<Student> unassigned = new ArrayList<>();
        for (Student s : allStudents) {
            if (!alreadyAssigned.contains(s.getId())) {
                unassigned.add(s);
            }
        }
        return unassigned;
    }

    @Transactional
    public int commitImport(UUID assignmentId, List<ExamCandidate> candidates) throws IOException {
        Assignment assignment = assignmentService.findAssignment(assignmentId);
        int imported = 0;
        for (ExamCandidate candidate : candidates) {
            if (candidate.getPageCount() == 0) {
                continue;
            }
            UUID studentId = candidate.getAssignedStudentId();
            if (studentId == null && candidate.getCreateNewStudentName() != null
                    && !candidate.getCreateNewStudentName().isBlank()) {
                Student created = classService.createStudentWithNextExternalId(
                        assignment.getSchoolClassId(), candidate.getCreateNewStudentName(), "S");
                studentId = created.getId();
            }
            if (studentId == null) {
                continue;
            }
            StudentWork work = assignmentService.ensureStudentWork(assignmentId, studentId);
            RedactionBox box = candidate.isApplyRedaction() ? candidate.getSuggestedRedaction() : null;
            assignmentService.uploadRenderedPages(work.getId(), candidate.readAllPagesBytes(), box);
            imported++;
        }
        return imported;
    }

    private byte[] createScaledJpegForAi(Path pageFile) throws IOException {
        BufferedImage source = ImageIO.read(pageFile.toFile());
        if (source == null) {
            return Files.readAllBytes(pageFile);
        }
        BufferedImage target = source;
        if (source.getWidth() > AI_HEADER_MAX_WIDTH) {
            int newW = AI_HEADER_MAX_WIDTH;
            int newH = Math.max(1, (int) ((double) source.getHeight() * newW / source.getWidth()));
            BufferedImage scaled = new BufferedImage(newW, newH, BufferedImage.TYPE_INT_RGB);
            Graphics2D g = scaled.createGraphics();
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            g.drawImage(source, 0, 0, newW, newH, null);
            g.dispose();
            target = scaled;
        }
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        ImageIO.write(target, "jpg", out);
        return out.toByteArray();
    }

    UUID findBestUnassignedMatch(String detectedName, List<Student> unassigned, Set<UUID> alreadyClaimed) {
        if (detectedName == null || detectedName.isBlank() || unassigned.isEmpty()) {
            return null;
        }
        Set<String> targetTokens = tokenizeName(detectedName);
        if (targetTokens.isEmpty()) {
            return null;
        }
        String normalizedDetected = normalizeText(detectedName);

        Student best = null;
        int bestScore = 0;
        for (Student student : unassigned) {
            if (alreadyClaimed.contains(student.getId())) {
                continue;
            }
            int score = scoreStudentMatch(normalizedDetected, targetTokens, student);
            if (score > bestScore) {
                bestScore = score;
                best = student;
            }
        }
        return bestScore >= 60 && best != null ? best.getId() : null;
    }

    private int scoreStudentMatch(String normalizedDetected, Set<String> targetTokens, Student student) {
        String alias = student.getDisplayAlias();
        if (alias != null && !alias.isBlank()) {
            String normAlias = normalizeText(alias);
            if (normAlias.equals(normalizedDetected)) {
                return 100;
            }
            Set<String> aliasTokens = tokenizeName(alias);
            if (!aliasTokens.isEmpty() && aliasTokens.equals(targetTokens)) {
                return 95;
            }
            long overlap = targetTokens.stream().filter(aliasTokens::contains).count();
            if (overlap > 0) {
                int ratio = (int) ((overlap * 85) / Math.max(targetTokens.size(), aliasTokens.size()));
                if (ratio >= 60) {
                    return ratio;
                }
            }
        }
        if (student.getExternalId() != null && normalizeText(student.getExternalId()).equals(normalizedDetected)) {
            return 100;
        }
        return 0;
    }

    private Set<String> tokenizeName(String text) {
        String normalized = normalizeText(text);
        if (normalized.isEmpty()) {
            return Set.of();
        }
        Set<String> tokens = new HashSet<>();
        for (String part : normalized.split("\\s+")) {
            if (part.length() >= 2) {
                tokens.add(part);
            }
        }
        return tokens;
    }

    private String normalizeText(String text) {
        return text.toLowerCase(Locale.ROOT)
                .replace(',', ' ')
                .replace('.', ' ')
                .replace('-', ' ')
                .replaceAll("\\s+", " ")
                .trim();
    }

    private List<String> toKnownNames(List<Student> students) {
        List<String> names = new ArrayList<>();
        for (Student s : students) {
            if (s.getDisplayAlias() != null && !s.getDisplayAlias().isBlank()) {
                names.add(s.getDisplayAlias().trim());
            }
        }
        return names;
    }
}
