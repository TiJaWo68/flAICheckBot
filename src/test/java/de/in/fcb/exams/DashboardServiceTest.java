package de.in.fcb.exams;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.List;
import java.util.UUID;

import org.junit.jupiter.api.Test;

import de.in.fcb.exams.DashboardService.DashboardOverview;
import de.in.fcb.exams.DashboardService.OpenTaskType;

class DashboardServiceTest {

    @Test
    void buildsOpenTasksAndChronologicalHistory() {
        SchoolClassRepository classRepo = mock(SchoolClassRepository.class);
        StudentRepository studentRepo = mock(StudentRepository.class);
        TestDefinitionRepository testRepo = mock(TestDefinitionRepository.class);
        TestTaskRepository taskRepo = mock(TestTaskRepository.class);
        AssignmentRepository assignmentRepo = mock(AssignmentRepository.class);
        StudentWorkRepository workRepo = mock(StudentWorkRepository.class);

        UUID classId = UUID.randomUUID();
        SchoolClass sc = new SchoolClass();
        sc.setId(classId);
        sc.setName("10b");

        UUID testId = UUID.randomUUID();
        TestDefinition td = new TestDefinition();
        td.setId(testId);
        td.setTitle("Facharbeit");

        UUID assignId = UUID.randomUUID();
        Assignment assignment = new Assignment();
        assignment.setId(assignId);
        assignment.setTitle("Facharbeit EN");
        assignment.setSchoolClassId(classId);
        assignment.setTestDefinitionId(testId);

        StudentWork w1 = new StudentWork();
        w1.setAssignmentId(assignId);
        w1.setStatus(StudentWorkStatus.AI_GRADED);
        StudentWork w2 = new StudentWork();
        w2.setAssignmentId(assignId);
        w2.setStatus(StudentWorkStatus.NEW);

        when(classRepo.findAll()).thenReturn(List.of(sc));
        when(studentRepo.countBySchoolClassId(classId)).thenReturn(2L);
        when(testRepo.findAll()).thenReturn(List.of(td));
        when(taskRepo.countByTestDefinitionId(testId)).thenReturn(1L);
        when(assignmentRepo.findAll()).thenReturn(List.of(assignment));
        when(workRepo.findAll()).thenReturn(List.of(w1, w2));

        DashboardService service = new DashboardService(
                classRepo, studentRepo, testRepo, taskRepo, assignmentRepo, workRepo);
        DashboardOverview overview = service.loadOverview();

        assertThat(overview.openTasks())
                .extracting(DashboardService.OpenTaskItem::type)
                .containsExactlyInAnyOrder(OpenTaskType.REVIEW_MISSING, OpenTaskType.IMPORT_SUBMISSIONS);
        assertThat(overview.history()).hasSize(3);
    }
}
