package de.in.fcb.exams;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.List;
import java.util.UUID;

import org.junit.jupiter.api.Test;

class SchoolClassServiceTest {

    @Test
    void importsStudentNamesSkippingDuplicatesAndAssigningSequentialIds() {
        SchoolClassRepository classRepo = mock(SchoolClassRepository.class);
        StudentRepository studentRepo = mock(StudentRepository.class);
        UUID classId = UUID.randomUUID();

        Student existing = new Student();
        existing.setId(UUID.randomUUID());
        existing.setSchoolClassId(classId);
        existing.setExternalId("S01");
        existing.setDisplayAlias("Max Mustermann");

        when(studentRepo.findBySchoolClassIdOrderByExternalIdAsc(classId)).thenReturn(List.of(existing));
        when(studentRepo.save(any())).thenAnswer(inv -> inv.getArgument(0));

        SchoolClassService service = new SchoolClassService(classRepo, studentRepo);
        SchoolClassService.ImportStudentsResult result = service.importStudentsFromList(
                classId,
                "Max Mustermann\nErika Musterfrau\n\nS05;Lukas Beispiel",
                "S");

        assertThat(result.created()).isEqualTo(2);
        assertThat(result.skipped()).isEqualTo(1);
        verify(studentRepo, times(2)).save(any());
    }
}
