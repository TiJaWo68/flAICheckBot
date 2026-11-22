ALTER TABLE test_definition
    ADD COLUMN rubric_json TEXT;

ALTER TABLE student_work
    ADD COLUMN rubric_ratings_json TEXT;
