package de.in.fcb.exams;

import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.UUID;

import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

/**
 * Service for managing {@link SchoolClass} groups and pseudonymized
 * {@link Student} entries.
 */
@Service
public class SchoolClassService {

    private final SchoolClassRepository classRepository;
    private final StudentRepository studentRepository;

    public SchoolClassService(SchoolClassRepository classRepository, StudentRepository studentRepository) {
        this.classRepository = classRepository;
        this.studentRepository = studentRepository;
    }

    @Transactional(readOnly = true)
    public List<SchoolClass> findAllClasses() {
        return classRepository.findAllByOrderByNameAsc();
    }

    @Transactional(readOnly = true)
    public SchoolClass findClass(UUID id) {
        return classRepository.findById(id)
                .orElseThrow(() -> new IllegalArgumentException("Class not found: " + id));
    }

    @Transactional
    public SchoolClass saveClass(SchoolClass schoolClass) {
        if (schoolClass == null) {
            throw new IllegalArgumentException("Class must not be null");
        }
        String name = schoolClass.getName() == null ? "" : schoolClass.getName().trim();
        if (name.isBlank()) {
            throw new IllegalArgumentException("Class name is required");
        }
        String year = schoolClass.getAcademicYear() == null ? "" : schoolClass.getAcademicYear().trim();
        if (year.isBlank()) {
            throw new IllegalArgumentException("Academic year is required");
        }
        schoolClass.setName(name);
        schoolClass.setAcademicYear(year);
        if (schoolClass.getForeignLanguage() == null) {
            schoolClass.setForeignLanguage(ForeignLanguage.EN);
        }

        classRepository.findByNameIgnoreCase(name).ifPresent(existing -> {
            if (!existing.getId().equals(schoolClass.getId())) {
                throw new IllegalArgumentException("Class name already exists: " + name);
            }
        });
        return classRepository.save(schoolClass);
    }

    @Transactional
    public void deleteClass(UUID id) {
        classRepository.deleteById(id);
    }

    @Transactional(readOnly = true)
    public List<Student> findStudents(UUID classId) {
        return studentRepository.findBySchoolClassIdOrderByExternalIdAsc(classId);
    }

    @Transactional(readOnly = true)
    public long countStudents(UUID classId) {
        return studentRepository.countBySchoolClassId(classId);
    }

    @Transactional
    public Student saveStudent(Student student) {
        if (student == null || student.getSchoolClassId() == null) {
            throw new IllegalArgumentException("Student and class ID are required");
        }
        String externalId = student.getExternalId() == null ? "" : student.getExternalId().trim();
        if (externalId.isBlank()) {
            throw new IllegalArgumentException("External ID is required");
        }
        student.setExternalId(externalId);
        if (student.getDisplayAlias() != null) {
            String trimmedAlias = student.getDisplayAlias().trim();
            student.setDisplayAlias(trimmedAlias.isEmpty() ? null : trimmedAlias);
        }

        studentRepository.findBySchoolClassIdAndExternalId(student.getSchoolClassId(), externalId)
                .ifPresent(existing -> {
                    if (!existing.getId().equals(student.getId())) {
                        throw new IllegalArgumentException("Student ID already exists in class: " + externalId);
                    }
                });
        return studentRepository.save(student);
    }

    @Transactional
    public int generateStudentsBatch(UUID classId, String prefix, int fromIndex, int toIndex) {
        if (classId == null) {
            throw new IllegalArgumentException("Class ID is required");
        }
        if (fromIndex < 1 || toIndex < fromIndex || (toIndex - fromIndex) > 100) {
            throw new IllegalArgumentException("Invalid batch range");
        }
        String effectivePrefix = (prefix == null || prefix.isBlank()) ? "S" : prefix.trim();
        int width = Math.max(2, String.valueOf(toIndex).length());

        int created = 0;
        for (int index = fromIndex; index <= toIndex; index++) {
            String extId = effectivePrefix + String.format("%0" + width + "d", index);
            if (studentRepository.findBySchoolClassIdAndExternalId(classId, extId).isEmpty()) {
                Student student = new Student();
                student.setSchoolClassId(classId);
                student.setExternalId(extId);
                studentRepository.save(student);
                created++;
            }
        }
        return created;
    }

    public record ImportStudentsResult(int created, int skipped) {}

    /**
     * Imports students from a newline-separated list of names (or optional
     * {@code externalId;displayAlias} / {@code externalId<TAB>displayAlias} pairs),
     * auto-assigning sequential pseudonymized external IDs for plain names and
     * skipping duplicates.
     */
    @Transactional
    public ImportStudentsResult importStudentsFromList(UUID classId, String rawLines, String prefix) {
        if (classId == null) {
            throw new IllegalArgumentException("Class ID is required");
        }
        if (rawLines == null || rawLines.isBlank()) {
            return new ImportStudentsResult(0, 0);
        }
        String effectivePrefix = (prefix == null || prefix.isBlank()) ? "S" : prefix.trim();
        List<Student> existing = studentRepository.findBySchoolClassIdOrderByExternalIdAsc(classId);
        Set<String> usedIds = new HashSet<>();
        Set<String> usedAliases = new HashSet<>();
        for (Student s : existing) {
            if (s.getExternalId() != null) {
                usedIds.add(s.getExternalId().trim().toLowerCase(Locale.ROOT));
            }
            if (s.getDisplayAlias() != null && !s.getDisplayAlias().isBlank()) {
                usedAliases.add(s.getDisplayAlias().trim().toLowerCase(Locale.ROOT));
            }
        }

        int nextIndex = 1;
        int created = 0;
        int skipped = 0;
        for (String line : rawLines.split("\\R")) {
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            String extId = null;
            String alias = trimmed;
            int sepIdx = findSeparatorIndex(trimmed);
            if (sepIdx > 0 && sepIdx < trimmed.length() - 1) {
                extId = trimmed.substring(0, sepIdx).trim();
                alias = trimmed.substring(sepIdx + 1).trim();
            }
            if (alias.isBlank() && (extId == null || extId.isBlank())) {
                continue;
            }
            if (!alias.isBlank() && usedAliases.contains(alias.toLowerCase(Locale.ROOT))) {
                skipped++;
                continue;
            }
            if (extId != null && !extId.isBlank()) {
                if (usedIds.contains(extId.toLowerCase(Locale.ROOT))) {
                    skipped++;
                    continue;
                }
            } else {
                while (usedIds.contains((effectivePrefix + String.format("%02d", nextIndex)).toLowerCase(Locale.ROOT))) {
                    nextIndex++;
                }
                extId = effectivePrefix + String.format("%02d", nextIndex);
                nextIndex++;
            }

            Student student = new Student();
            student.setSchoolClassId(classId);
            student.setExternalId(extId);
            student.setDisplayAlias(alias.isBlank() ? null : alias);
            studentRepository.save(student);
            usedIds.add(extId.toLowerCase(Locale.ROOT));
            if (!alias.isBlank()) {
                usedAliases.add(alias.toLowerCase(Locale.ROOT));
            }
            created++;
        }
        return new ImportStudentsResult(created, skipped);
    }

    @Transactional
    public Student createStudentWithNextExternalId(UUID classId, String displayAlias, String prefix) {
        if (classId == null) {
            throw new IllegalArgumentException("Class ID is required");
        }
        String effectivePrefix = (prefix == null || prefix.isBlank()) ? "S" : prefix.trim();
        Set<String> usedIds = new HashSet<>();
        for (Student s : studentRepository.findBySchoolClassIdOrderByExternalIdAsc(classId)) {
            if (s.getExternalId() != null) {
                usedIds.add(s.getExternalId().trim().toLowerCase(Locale.ROOT));
            }
        }
        int nextIndex = 1;
        while (usedIds.contains((effectivePrefix + String.format("%02d", nextIndex)).toLowerCase(Locale.ROOT))) {
            nextIndex++;
        }
        Student student = new Student();
        student.setSchoolClassId(classId);
        student.setExternalId(effectivePrefix + String.format("%02d", nextIndex));
        if (displayAlias != null && !displayAlias.isBlank()) {
            student.setDisplayAlias(displayAlias.trim());
        }
        return studentRepository.save(student);
    }

    private int findSeparatorIndex(String line) {
        int tab = line.indexOf('\t');
        if (tab >= 0) {
            return tab;
        }
        return line.indexOf(';');
    }

    @Transactional
    public void deleteStudent(UUID studentId) {
        studentRepository.deleteById(studentId);
    }
}
