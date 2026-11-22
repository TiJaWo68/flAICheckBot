package de.in.fcb.exams;

import java.time.OffsetDateTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

/**
 * Aggregates open teacher tasks (OP-Liste) and a unified chronological
 * activity history across classes, test definitions, and exam assignments for
 * the landing dashboard.
 */
@Service
public class DashboardService {

    private final SchoolClassRepository classRepository;
    private final StudentRepository studentRepository;
    private final TestDefinitionRepository testRepository;
    private final TestTaskRepository taskRepository;
    private final AssignmentRepository assignmentRepository;
    private final StudentWorkRepository studentWorkRepository;

    public DashboardService(
            SchoolClassRepository classRepository,
            StudentRepository studentRepository,
            TestDefinitionRepository testRepository,
            TestTaskRepository taskRepository,
            AssignmentRepository assignmentRepository,
            StudentWorkRepository studentWorkRepository) {
        this.classRepository = classRepository;
        this.studentRepository = studentRepository;
        this.testRepository = testRepository;
        this.taskRepository = taskRepository;
        this.assignmentRepository = assignmentRepository;
        this.studentWorkRepository = studentWorkRepository;
    }

    @Transactional(readOnly = true)
    public DashboardOverview loadOverview() {
        List<SchoolClass> classes = classRepository.findAll();
        List<TestDefinition> tests = testRepository.findAll();
        List<Assignment> assignments = assignmentRepository.findAll();
        List<StudentWork> allWorks = studentWorkRepository.findAll();

        Map<UUID, SchoolClass> classById = new LinkedHashMap<>();
        for (SchoolClass sc : classes) {
            classById.put(sc.getId(), sc);
        }
        Map<UUID, TestDefinition> testById = new LinkedHashMap<>();
        for (TestDefinition td : tests) {
            testById.put(td.getId(), td);
        }
        Map<UUID, List<StudentWork>> worksByAssignment = new LinkedHashMap<>();
        for (StudentWork work : allWorks) {
            worksByAssignment.computeIfAbsent(work.getAssignmentId(), ignored -> new ArrayList<>()).add(work);
        }

        List<OpenTaskItem> openTasks = new ArrayList<>();
        List<HistoryItem> history = new ArrayList<>();

        for (Assignment assignment : assignments) {
            SchoolClass sc = classById.get(assignment.getSchoolClassId());
            TestDefinition td = testById.get(assignment.getTestDefinitionId());
            String className = sc != null ? sc.getName() : "-";
            String testTitle = td != null ? td.getTitle() : "-";
            List<StudentWork> works = worksByAssignment.getOrDefault(assignment.getId(), List.of());

            OffsetDateTime startedAt = assignment.getCreatedAt();
            OffsetDateTime lastModified = startedAt;
            long countNew = 0;
            long countUploaded = 0;
            long countAiGraded = 0;
            long countReviewed = 0;
            long countError = 0;

            for (StudentWork w : works) {
                lastModified = maxTime(lastModified, w.getUpdatedAt());
                switch (w.getStatus()) {
                    case NEW -> countNew++;
                    case UPLOADED -> countUploaded++;
                    case AI_GRADED -> countAiGraded++;
                    case REVIEWED -> countReviewed++;
                    case ERROR -> countError++;
                }
            }

            String route = "evaluation/" + assignment.getId();
            if (countError > 0) {
                openTasks.add(new OpenTaskItem(
                        OpenTaskType.FIX_ERROR,
                        countError,
                        assignment.getTitle(),
                        className,
                        testTitle,
                        route,
                        startedAt,
                        lastModified));
            }
            if (countAiGraded > 0) {
                openTasks.add(new OpenTaskItem(
                        OpenTaskType.REVIEW_MISSING,
                        countAiGraded,
                        assignment.getTitle(),
                        className,
                        testTitle,
                        route,
                        startedAt,
                        lastModified));
            }
            if (countUploaded > 0) {
                openTasks.add(new OpenTaskItem(
                        OpenTaskType.GRADE_UPLOADED,
                        countUploaded,
                        assignment.getTitle(),
                        className,
                        testTitle,
                        route,
                        startedAt,
                        lastModified));
            }
            if (countNew > 0) {
                openTasks.add(new OpenTaskItem(
                        OpenTaskType.IMPORT_SUBMISSIONS,
                        countNew,
                        assignment.getTitle(),
                        className,
                        testTitle,
                        route,
                        startedAt,
                        lastModified));
            }

            String statusSummary = works.isEmpty()
                    ? "0 Arbeiten"
                    : countReviewed + " / " + works.size() + " Geprüft";
            history.add(new HistoryItem(
                    HistoryType.ASSIGNMENT,
                    assignment.getTitle(),
                    className,
                    testTitle,
                    statusSummary,
                    route,
                    startedAt,
                    lastModified));
        }

        for (TestDefinition td : tests) {
            long taskCount = taskRepository.countByTestDefinitionId(td.getId());
            if (taskCount == 0) {
                openTasks.add(new OpenTaskItem(
                        OpenTaskType.ADD_TEST_TASKS,
                        1,
                        td.getTitle(),
                        "-",
                        td.getTitle(),
                        "tests",
                        td.getCreatedAt(),
                        td.getCreatedAt()));
            }
            history.add(new HistoryItem(
                    HistoryType.TEST_DEFINITION,
                    td.getTitle(),
                    "-",
                    td.getTitle(),
                    taskCount + " Aufgaben",
                    "tests",
                    td.getCreatedAt(),
                    td.getCreatedAt()));
        }

        for (SchoolClass sc : classes) {
            long studentCount = studentRepository.countBySchoolClassId(sc.getId());
            if (studentCount == 0) {
                openTasks.add(new OpenTaskItem(
                        OpenTaskType.ADD_STUDENTS,
                        1,
                        sc.getName(),
                        sc.getName(),
                        "-",
                        "classes",
                        sc.getCreatedAt(),
                        sc.getCreatedAt()));
            }
            history.add(new HistoryItem(
                    HistoryType.SCHOOL_CLASS,
                    sc.getName(),
                    sc.getName(),
                    "-",
                    studentCount + " Schüler",
                    "classes",
                    sc.getCreatedAt(),
                    sc.getCreatedAt()));
        }

        Comparator<OffsetDateTime> descTime = Comparator.nullsLast(Comparator.reverseOrder());
        openTasks.sort(Comparator.comparing(OpenTaskItem::lastModifiedAt, descTime)
                .thenComparing(OpenTaskItem::startedAt, descTime));
        history.sort(Comparator.comparing(HistoryItem::lastModifiedAt, descTime)
                .thenComparing(HistoryItem::startedAt, descTime));

        return new DashboardOverview(List.copyOf(openTasks), List.copyOf(history));
    }

    private static OffsetDateTime maxTime(OffsetDateTime a, OffsetDateTime b) {
        if (a == null) {
            return b;
        }
        if (b == null) {
            return a;
        }
        return b.isAfter(a) ? b : a;
    }

    public enum OpenTaskType {
        IMPORT_SUBMISSIONS,
        GRADE_UPLOADED,
        REVIEW_MISSING,
        FIX_ERROR,
        ADD_TEST_TASKS,
        ADD_STUDENTS
    }

    public enum HistoryType {
        ASSIGNMENT,
        TEST_DEFINITION,
        SCHOOL_CLASS
    }

    public record OpenTaskItem(
            OpenTaskType type,
            long count,
            String title,
            String className,
            String testTitle,
            String targetRoute,
            OffsetDateTime startedAt,
            OffsetDateTime lastModifiedAt) {
    }

    public record HistoryItem(
            HistoryType type,
            String title,
            String className,
            String testTitle,
            String statusSummary,
            String targetRoute,
            OffsetDateTime startedAt,
            OffsetDateTime lastModifiedAt) {
    }

    public record DashboardOverview(List<OpenTaskItem> openTasks, List<HistoryItem> history) {
    }
}
