package de.in.fcb.exams;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

import javax.imageio.ImageIO;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import de.in.fcb.admin.AppSettingService;
import de.in.fcb.ai.AiClient;
import de.in.fcb.ai.AiConfig;
import de.in.fcb.ai.GradingResult;

/**
 * Executes synchronous multimodal AI grading for a single {@link StudentWork},
 * strictly transmitting only pseudonymized student IDs and scan images.
 */
@Service
public class AiGradingService {

    private static final Logger LOGGER = LoggerFactory.getLogger(AiGradingService.class);

    private final AssignmentService assignmentService;
    private final AssignmentRepository assignmentRepository;
    private final TestDefinitionRepository testDefinitionRepository;
    private final TestTaskRepository testTaskRepository;
    private final StudentRepository studentRepository;
    private final ScanStorageService scanStorageService;
    private final AppSettingService appSettingService;
    private final AiClient aiClient;

    public AiGradingService(
            AssignmentService assignmentService,
            AssignmentRepository assignmentRepository,
            TestDefinitionRepository testDefinitionRepository,
            TestTaskRepository testTaskRepository,
            StudentRepository studentRepository,
            ScanStorageService scanStorageService,
            AppSettingService appSettingService,
            AiClient aiClient) {
        this.assignmentService = assignmentService;
        this.assignmentRepository = assignmentRepository;
        this.testDefinitionRepository = testDefinitionRepository;
        this.testTaskRepository = testTaskRepository;
        this.studentRepository = studentRepository;
        this.scanStorageService = scanStorageService;
        this.appSettingService = appSettingService;
        this.aiClient = aiClient;
    }

    public StudentWork gradeStudentWork(UUID studentWorkId) {
        StudentWork work = assignmentService.findWork(studentWorkId);
        try {
            AiConfig config = appSettingService.getAiConfig();
            if (!config.isConfigured()) {
                throw new IllegalStateException("AI integration is not configured in Admin > Settings");
            }

            Assignment assignment = assignmentRepository.findById(work.getAssignmentId())
                    .orElseThrow(() -> new IllegalStateException("Assignment not found"));
            TestDefinition test = testDefinitionRepository.findById(assignment.getTestDefinitionId())
                    .orElseThrow(() -> new IllegalStateException("Test definition not found"));
            List<TestTask> tasks = testTaskRepository.findByTestDefinitionIdOrderByPositionAsc(test.getId());
            if (tasks.isEmpty()) {
                throw new IllegalStateException("Test definition has no tasks defined");
            }

            Student student = studentRepository.findById(work.getStudentId())
                    .orElseThrow(() -> new IllegalStateException("Student not found"));

            List<StudentWorkPage> pages = assignmentService.findPages(studentWorkId);
            RubricDefinition rubric = RubricJsonCodec.parseRubric(test.getRubricJson());
            GradingResult result;
            if (!pages.isEmpty()) {
                List<byte[]> pageBytes = new ArrayList<>(pages.size());
                for (StudentWorkPage page : pages) {
                    pageBytes.add(scanStorageService.readImageBytes(page.getStoragePath()));
                }
                // Strictly transmit externalId, never displayAlias
                result = aiClient.gradeStudentWork(
                        config, test, tasks, rubric, student.getExternalId(), pageBytes,
                        assignment.isFeedbackInTargetLanguage());
            } else if (assignmentService.hasTextSubmission(work)) {
                // Digital text submission (.docx/.txt/.md) — skip OCR and grade text directly
                result = aiClient.gradeStudentWorkText(
                        config, test, tasks, rubric, student.getExternalId(), work.getRecognizedText(),
                        assignment.isFeedbackInTargetLanguage());
            } else {
                throw new IllegalStateException(
                        "No scan pages or digital text uploaded for student " + student.getExternalId());
            }
            return assignmentService.saveAiGradingResult(studentWorkId, result);
        } catch (Exception exception) {
            LOGGER.warn("AI grading failed for studentWork {}: {}", studentWorkId, exception.getMessage());
            return assignmentService.markGradingError(studentWorkId, exception.getMessage());
        }
    }

    public String readScanSelection(
            byte[] fullPagePngBytes,
            double yMin,
            double xMin,
            double yMax,
            double xMax) {
        try {
            AiConfig config = appSettingService.getAiConfig();
            if (!config.isConfigured() || fullPagePngBytes == null || fullPagePngBytes.length == 0) {
                return "";
            }
            BufferedImage full = ImageIO.read(new ByteArrayInputStream(fullPagePngBytes));
            if (full == null) {
                return "";
            }
            int w = full.getWidth();
            int h = full.getHeight();
            int padX = Math.max(6, w / 80);
            int padY = Math.max(4, h / 120);
            int x1 = Math.max(0, (int) Math.floor((xMin / 1000.0) * w) - padX);
            int y1 = Math.max(0, (int) Math.floor((yMin / 1000.0) * h) - padY);
            int x2 = Math.min(w, (int) Math.ceil((xMax / 1000.0) * w) + padX);
            int y2 = Math.min(h, (int) Math.ceil((yMax / 1000.0) * h) + padY);
            if (x2 <= x1 + 4 || y2 <= y1 + 4) {
                return "";
            }
            BufferedImage cropped = full.getSubimage(x1, y1, x2 - x1, y2 - y1);
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            ImageIO.write(cropped, "png", out);
            return aiClient.readHandwrittenSnippet(config, out.toByteArray());
        } catch (Exception ex) {
            return "";
        }
    }
}
