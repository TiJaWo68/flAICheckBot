ALTER TABLE assignment
    ADD COLUMN IF NOT EXISTS feedback_in_target_language BOOLEAN NOT NULL DEFAULT FALSE;
