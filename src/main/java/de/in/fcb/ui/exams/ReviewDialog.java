package de.in.fcb.ui.exams;

import java.io.IOException;
import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import com.vaadin.flow.component.Component;
import com.vaadin.flow.component.button.Button;
import com.vaadin.flow.component.button.ButtonVariant;
import com.vaadin.flow.component.dialog.Dialog;
import com.vaadin.flow.component.html.Div;
import com.vaadin.flow.component.html.H4;
import com.vaadin.flow.component.html.Image;
import com.vaadin.flow.component.html.Span;
import com.vaadin.flow.component.icon.VaadinIcon;
import com.vaadin.flow.component.notification.Notification;
import com.vaadin.flow.component.orderedlayout.FlexComponent.Alignment;
import com.vaadin.flow.component.orderedlayout.FlexComponent.JustifyContentMode;
import com.vaadin.flow.component.orderedlayout.HorizontalLayout;
import com.vaadin.flow.component.orderedlayout.VerticalLayout;
import com.vaadin.flow.component.radiobutton.RadioButtonGroup;
import com.vaadin.flow.component.splitlayout.SplitLayout;
import com.vaadin.flow.component.tabs.Tab;
import com.vaadin.flow.component.tabs.TabSheet;
import com.vaadin.flow.component.textfield.BigDecimalField;
import com.vaadin.flow.component.textfield.TextArea;
import com.vaadin.flow.theme.lumo.LumoUtility;

import de.in.fcb.exams.AssignmentService;
import de.in.fcb.exams.LanguageError;
import de.in.fcb.exams.LanguageErrorMetrics;
import de.in.fcb.exams.LanguageErrorMetrics.QuotientSummary;
import de.in.fcb.exams.RubricCriterion;
import de.in.fcb.exams.RubricDefinition;
import de.in.fcb.exams.RubricJsonCodec;
import de.in.fcb.exams.RubricRating;
import de.in.fcb.exams.ScanStorageService;
import de.in.fcb.exams.Student;
import de.in.fcb.exams.StudentWork;
import de.in.fcb.exams.StudentWorkPage;
import de.in.fcb.exams.StudentWorkStatus;
import de.in.fcb.exams.TaskEvaluation;
import de.in.fcb.exams.TestTask;

/**
 * Side-by-side teacher review dialog displaying zoomable scan pages on the
 * left and editable AI transcription, per-task scores, feedback, and review
 * workflow actions on the right.
 */
public class ReviewDialog extends Dialog {

    private final AssignmentService assignmentService;
    private final ScanStorageService scanStorageService;

    private final Span pageIndicator = new Span();
    private final Button prevPageBtn = new Button(VaadinIcon.ARROW_LEFT.create());
    private final Button nextPageBtn = new Button(VaadinIcon.ARROW_RIGHT.create());
    private final Span zoomLabel = new Span("100%");
    private final Image scanImage = new Image();
    private final Span noScanLabel = new Span();
    private final TabSheet leftTabSheet = new TabSheet();
    private Tab transcriptionTab;
    private Tab scanTab;
    private VerticalLayout scanPane;

    private final Span statusBadge = new Span();
    private final Span totalScoreBadge = new Span();
    private final Span tokenInfo = new Span();
    private final TextArea recognizedTextArea = new TextArea();
    private final Div highlightedTextDiv = new Div();
    private final Span quotientInfoSpan = new Span();
    private final Span languageCorrectnessBadge = new Span();
    private final Button toggleEditTranscriptionBtn = new Button();
    private boolean editingTranscription = false;
    private List<LanguageError> currentLanguageErrors = List.of();
    private String activeAnswerExcerpt = null;
    private final VerticalLayout taskCardsContainer = new VerticalLayout();
    private final VerticalLayout rubricContainer = new VerticalLayout();
    private final TextArea overallFeedbackArea = new TextArea();

    private final List<TaskEditorRow> taskEditorRows = new ArrayList<>();
    private final List<RubricEditorRow> rubricEditorRows = new ArrayList<>();
    private RubricDefinition currentRubric;
    private StudentWork currentWork;
    private List<StudentWorkPage> pages = List.of();
    private int pageIndex;
    private int zoomPercent = 100;
    private Runnable onSaved;

    public ReviewDialog(AssignmentService assignmentService, ScanStorageService scanStorageService) {
        this.assignmentService = assignmentService;
        this.scanStorageService = scanStorageService;

        setWidth("96vw");
        setHeight("92vh");
        setCloseOnEsc(true);
        setCloseOnOutsideClick(false);

        SplitLayout split = new SplitLayout(createLeftTabbedPane(), createEvaluationFormPane());
        split.setSizeFull();
        split.setSplitterPosition(46);

        Button cancelButton = new Button(getTranslation("admin.button.cancel"), e -> close());
        Button saveDraftButton = new Button(getTranslation("exams.review.button.save-draft"),
                VaadinIcon.CHECK.create(), e -> save(null));
        Button markReviewedButton = new Button(getTranslation("exams.review.button.mark-reviewed"),
                VaadinIcon.CHECK_CIRCLE.create(), e -> save(StudentWorkStatus.REVIEWED));
        markReviewedButton.addThemeVariants(ButtonVariant.LUMO_PRIMARY, ButtonVariant.LUMO_SUCCESS);

        getFooter().add(cancelButton, saveDraftButton, markReviewedButton);
        add(split);
    }

    public void openForReview(
            StudentWork work,
            Student student,
            List<TestTask> definedTasks,
            Runnable onSaved) {
        openForReview(work, student, definedTasks, null, onSaved);
    }

    public void openForReview(
            StudentWork work,
            Student student,
            List<TestTask> definedTasks,
            RubricDefinition rubric,
            Runnable onSaved) {
        this.currentWork = work;
        this.currentRubric = rubric;
        this.onSaved = onSaved;
        this.pageIndex = 0;
        this.zoomPercent = 100;

        setHeaderTitle(getTranslation("exams.review.dialog.title",
                student != null ? student.formatTeacherLabel() : work.getStudentId()));

        pages = assignmentService.findPages(work.getId());
        updateLeftTabs(!pages.isEmpty());
        showPage(0);

        statusBadge.setText(getTranslation("exams.status." + work.getStatus().name()));
        tokenInfo.setText(work.getModelUsed() != null
                ? work.getModelUsed() + " · " + (work.getPromptTokens() + work.getCompletionTokens()) + " Tokens"
                : "");

        this.currentLanguageErrors = LanguageErrorMetrics.parseErrors(work.getLanguageErrorsJson());
        this.editingTranscription = false;
        this.activeAnswerExcerpt = null;
        recognizedTextArea.setValue(work.getRecognizedText() != null ? work.getRecognizedText() : "");
        overallFeedbackArea.setValue(work.getOverallFeedback() != null ? work.getOverallFeedback() : "");
        refreshTranscriptionHighlightAndQuotient();

        populateTaskRows(work, definedTasks);
        populateRubricRows(work, rubric);
        updateTotalScore();
        open();
    }

    private TabSheet createLeftTabbedPane() {
        leftTabSheet.setSizeFull();

        recognizedTextArea.setSizeFull();
        recognizedTextArea.getStyle().set("min-height", "0");
        recognizedTextArea.setVisible(false);

        highlightedTextDiv.setSizeFull();
        highlightedTextDiv.getStyle()
                .set("min-height", "0")
                .set("overflow-y", "auto")
                .set("padding", "var(--lumo-space-s)")
                .set("border", "1px solid var(--lumo-contrast-20pct)")
                .set("border-radius", "var(--lumo-border-radius-m)")
                .set("line-height", "1.6")
                .set("font-size", "var(--lumo-font-size-m)");

        quotientInfoSpan.addClassNames(LumoUtility.FontSize.XSMALL, LumoUtility.TextColor.SECONDARY);
        languageCorrectnessBadge.getElement().getThemeList().add("badge pill small");

        toggleEditTranscriptionBtn.setIcon(VaadinIcon.EDIT.create());
        toggleEditTranscriptionBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY_INLINE);
        toggleEditTranscriptionBtn.addClickListener(e -> {
            editingTranscription = !editingTranscription;
            applyTranscriptionMode();
        });

        Button expandTranscriptionBtn = createExpandButton(
                recognizedTextArea, getTranslation("exams.review.field.recognized-text"));
        HorizontalLayout quotientBar = new HorizontalLayout(
                quotientInfoSpan, languageCorrectnessBadge, toggleEditTranscriptionBtn, expandTranscriptionBtn);
        quotientBar.setWidthFull();
        quotientBar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        quotientBar.getStyle().set("flex-wrap", "wrap");
        quotientBar.expand(quotientInfoSpan);

        VerticalLayout transcriptionPane = new VerticalLayout(quotientBar, highlightedTextDiv, recognizedTextArea);
        transcriptionPane.setSizeFull();
        transcriptionPane.setPadding(true);
        transcriptionPane.setSpacing(true);
        transcriptionPane.expand(highlightedTextDiv, recognizedTextArea);

        scanPane = createScanViewerPane();
        transcriptionTab = leftTabSheet.add(getTranslation("exams.review.tab.transcription"), transcriptionPane);
        scanTab = leftTabSheet.add(getTranslation("exams.review.tab.scan"), scanPane);
        return leftTabSheet;
    }

    private void refreshTranscriptionHighlightAndQuotient() {
        String text = recognizedTextArea.getValue();
        QuotientSummary summary = LanguageErrorMetrics.compute(text, currentLanguageErrors);
        quotientInfoSpan.setText(getTranslation("exams.review.quotient.summary",
                summary.wordCount(),
                String.format(Locale.GERMANY, "%.1f", summary.weightedErrorSum()),
                summary.markedCount(),
                String.format(Locale.GERMANY, "%.2f", summary.errorQuotient())));
        languageCorrectnessBadge.setText(getTranslation("exams.review.quotient.correctness",
                summary.languageCorrectnessPercent()));
        languageCorrectnessBadge.getElement().getThemeList().removeAll(List.of("success", "contrast", "error"));
        if (summary.errorQuotient() <= 2.0) {
            languageCorrectnessBadge.getElement().getThemeList().add("success");
        } else if (summary.errorQuotient() <= 6.0) {
            languageCorrectnessBadge.getElement().getThemeList().add("contrast");
        } else {
            languageCorrectnessBadge.getElement().getThemeList().add("error");
        }
        String html = LanguageErrorMetrics.renderHighlightedHtml(
                text, currentLanguageErrors, activeAnswerExcerpt);
        highlightedTextDiv.getElement().setProperty("innerHTML",
                html.isEmpty() ? "<span style=\"color:var(--lumo-secondary-text-color)\">-</span>" : html);
        applyTranscriptionMode();
    }

    private void applyTranscriptionMode() {
        boolean canEdit = !recognizedTextArea.isReadOnly();
        toggleEditTranscriptionBtn.setVisible(canEdit);
        if (!canEdit) {
            editingTranscription = false;
        }
        highlightedTextDiv.setVisible(!editingTranscription);
        recognizedTextArea.setVisible(editingTranscription);
        toggleEditTranscriptionBtn.setText(getTranslation(editingTranscription
                ? "exams.review.button.show-highlights"
                : "exams.review.button.edit-text"));
        if (!editingTranscription) {
            String html = LanguageErrorMetrics.renderHighlightedHtml(
                    recognizedTextArea.getValue(), currentLanguageErrors, activeAnswerExcerpt);
            highlightedTextDiv.getElement().setProperty("innerHTML",
                    html.isEmpty() ? "<span style=\"color:var(--lumo-secondary-text-color)\">-</span>" : html);
        }
    }

    private void toggleHighlightAnswer(TaskEditorRow row) {
        String excerpt = row.recognizedAnswer;
        if (excerpt == null || excerpt.isBlank()) {
            return;
        }
        if (excerpt.equals(activeAnswerExcerpt)) {
            activeAnswerExcerpt = null;
        } else {
            activeAnswerExcerpt = excerpt;
            editingTranscription = false;
            leftTabSheet.setSelectedTab(transcriptionTab);
        }
        applyTranscriptionMode();
        for (TaskEditorRow r : taskEditorRows) {
            r.updateHighlightButtonStyle(activeAnswerExcerpt != null && activeAnswerExcerpt.equals(r.recognizedAnswer));
        }
        if (activeAnswerExcerpt != null) {
            highlightedTextDiv.getElement().executeJs(
                    "const el = this.querySelector('#active-answer-highlight');"
                            + "if (el) el.scrollIntoView({behavior:'smooth', block:'center'});");
        }
    }

    private void updateLeftTabs(boolean hasScanPages) {
        recognizedTextArea.setReadOnly(!hasScanPages);
        if (transcriptionTab != null) {
            transcriptionTab.setLabel(getTranslation(hasScanPages
                    ? "exams.review.tab.transcription"
                    : "exams.review.tab.text"));
        }
        applyTranscriptionMode();
        if (hasScanPages) {
            if (scanTab == null) {
                scanTab = leftTabSheet.add(getTranslation("exams.review.tab.scan"), scanPane);
            }
            leftTabSheet.setSelectedTab(scanTab);
        } else {
            if (scanTab != null) {
                leftTabSheet.remove(scanTab);
                scanTab = null;
            }
            leftTabSheet.setSelectedTab(transcriptionTab);
        }
    }

    private VerticalLayout createScanViewerPane() {
        prevPageBtn.addClickListener(e -> showPage(pageIndex - 1));
        nextPageBtn.addClickListener(e -> showPage(pageIndex + 1));

        Button zoomOutBtn = new Button(VaadinIcon.SEARCH_MINUS.create(), e -> adjustZoom(-20));
        Button zoomResetBtn = new Button("100%", e -> setZoom(100));
        Button zoomInBtn = new Button(VaadinIcon.SEARCH_PLUS.create(), e -> adjustZoom(20));

        HorizontalLayout toolbar = new HorizontalLayout(
                prevPageBtn, pageIndicator, nextPageBtn, zoomOutBtn, zoomLabel, zoomResetBtn, zoomInBtn);
        toolbar.setWidthFull();
        toolbar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        toolbar.getStyle().set("flex-wrap", "wrap");

        noScanLabel.setText(getTranslation("exams.scans.empty"));
        noScanLabel.addClassNames(LumoUtility.TextColor.SECONDARY);

        Div imageBox = new Div(noScanLabel, scanImage);
        imageBox.setWidthFull();
        imageBox.getStyle().set("overflow", "auto");
        imageBox.getStyle().set("flex", "1 1 auto");

        VerticalLayout left = new VerticalLayout(toolbar, imageBox);
        left.setSizeFull();
        left.setPadding(false);
        left.setSpacing(true);
        left.expand(imageBox);
        return left;
    }

    private VerticalLayout createEvaluationFormPane() {
        statusBadge.getElement().getThemeList().add("badge pill");
        totalScoreBadge.getElement().getThemeList().add("badge pill success");
        tokenInfo.addClassNames(LumoUtility.TextColor.SECONDARY, LumoUtility.FontSize.SMALL);

        HorizontalLayout metaBar = new HorizontalLayout(statusBadge, totalScoreBadge, tokenInfo);
        metaBar.setWidthFull();
        metaBar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        metaBar.setJustifyContentMode(JustifyContentMode.START);
        metaBar.getStyle().set("flex-wrap", "wrap");

        taskCardsContainer.setWidthFull();
        taskCardsContainer.setPadding(false);
        taskCardsContainer.setSpacing(true);

        rubricContainer.setWidthFull();
        rubricContainer.setPadding(false);
        rubricContainer.setSpacing(true);
        rubricContainer.setVisible(false);

        overallFeedbackArea.setMinHeight("110px");
        Component overallFeedbackBox = wrapExpandableTextArea(
                overallFeedbackArea, getTranslation("exams.review.field.overall-feedback"));

        VerticalLayout scrollable = new VerticalLayout(
                metaBar, taskCardsContainer, rubricContainer, overallFeedbackBox);
        scrollable.setWidthFull();
        scrollable.setPadding(true);
        scrollable.setSpacing(true);
        scrollable.getStyle().set("overflow-y", "auto");
        scrollable.setHeightFull();
        return scrollable;
    }

    private void populateTaskRows(StudentWork work, List<TestTask> definedTasks) {
        taskCardsContainer.removeAll();
        taskEditorRows.clear();

        List<TaskEvaluation> existing = assignmentService.parseTaskEvaluations(work.getGradingJson());
        List<TaskEvaluation> sourceRows = new ArrayList<>();
        if (!existing.isEmpty()) {
            sourceRows.addAll(existing);
        } else {
            for (TestTask task : definedTasks) {
                sourceRows.add(new TaskEvaluation(
                        task.getPosition(),
                        task.getTitle(),
                        "",
                        BigDecimal.ZERO,
                        task.getMaxPoints(),
                        "",
                        ""));
            }
        }

        for (TaskEvaluation eval : sourceRows) {
            TaskEditorRow row = new TaskEditorRow(eval, this::updateTotalScore);
            taskEditorRows.add(row);
            taskCardsContainer.add(row.card);
        }
    }

    private void showPage(int index) {
        boolean hasPages = !pages.isEmpty();
        prevPageBtn.setEnabled(hasPages && index > 0);
        nextPageBtn.setEnabled(hasPages && index < pages.size() - 1);
        scanImage.setVisible(hasPages);
        noScanLabel.setVisible(!hasPages);

        if (!hasPages) {
            pageIndicator.setText("0 / 0");
            return;
        }
        pageIndex = Math.max(0, Math.min(index, pages.size() - 1));
        pageIndicator.setText((pageIndex + 1) + " / " + pages.size());
        setZoom(zoomPercent);

        try {
            byte[] png = scanStorageService.readImageBytes(pages.get(pageIndex).getStoragePath());
            scanImage.setSrc("data:image/png;base64," + Base64.getEncoder().encodeToString(png));
        } catch (IOException ex) {
            scanImage.setSrc("");
        }
    }

    private void adjustZoom(int delta) {
        setZoom(Math.max(40, Math.min(260, zoomPercent + delta)));
    }

    private void setZoom(int percent) {
        this.zoomPercent = percent;
        zoomLabel.setText(percent + "%");
        scanImage.setWidth(percent + "%");
    }

    private void updateTotalScore() {
        BigDecimal achieved = BigDecimal.ZERO;
        BigDecimal max = BigDecimal.ZERO;
        for (TaskEditorRow row : taskEditorRows) {
            TaskEvaluation eval = row.toEvaluation();
            achieved = achieved.add(eval.awardedPoints());
            max = max.add(eval.maxPoints());
        }
        totalScoreBadge.setText(achieved.stripTrailingZeros().toPlainString() + " / "
                + max.stripTrailingZeros().toPlainString() + " Pkt");
    }

    private void save(StudentWorkStatus targetStatus) {
        if (currentWork == null) {
            return;
        }
        List<TaskEvaluation> evaluations = taskEditorRows.stream()
                .map(TaskEditorRow::toEvaluation)
                .toList();
        StudentWorkStatus effectiveStatus = targetStatus != null
                ? targetStatus
                : (currentWork.getStatus() == StudentWorkStatus.NEW
                        || currentWork.getStatus() == StudentWorkStatus.UPLOADED
                        ? StudentWorkStatus.AI_GRADED
                        : currentWork.getStatus());

        List<RubricRating> ratings = currentRubric != null
                ? rubricEditorRows.stream().map(RubricEditorRow::toRating).toList()
                : null;

        assignmentService.updateReview(
                currentWork.getId(),
                recognizedTextArea.getValue(),
                overallFeedbackArea.getValue(),
                evaluations,
                ratings,
                effectiveStatus);
        close();
        if (onSaved != null) {
            onSaved.run();
        }
        Notification.show(getTranslation("admin.notification.saved"), 3000, Notification.Position.MIDDLE);
    }

    private void populateRubricRows(StudentWork work, RubricDefinition rubric) {
        rubricContainer.removeAll();
        rubricEditorRows.clear();
        if (rubric == null || rubric.criteria() == null || rubric.criteria().isEmpty()) {
            rubricContainer.setVisible(false);
            return;
        }
        rubricContainer.setVisible(true);

        H4 heading = new H4(getTranslation("exams.review.rubric.title")
                + (rubric.title() != null && !rubric.title().isBlank() ? ": " + rubric.title() : ""));
        heading.addClassNames(LumoUtility.Margin.NONE, LumoUtility.FontSize.MEDIUM);
        Span scaleHint = new Span("1 = " + rubric.scaleLeftLabel() + "  …  "
                + rubric.effectiveScaleSteps() + " = " + rubric.scaleRightLabel());
        scaleHint.addClassNames(LumoUtility.FontSize.XSMALL, LumoUtility.TextColor.SECONDARY);
        rubricContainer.add(heading, scaleHint);

        Map<String, RubricRating> existingByCode = new LinkedHashMap<>();
        for (RubricRating rating : RubricJsonCodec.parseRatings(work.getRubricRatingsJson())) {
            existingByCode.put(rating.code(), rating);
        }

        int steps = rubric.effectiveScaleSteps();
        List<Integer> stepOptions = new ArrayList<>(steps);
        for (int s = 1; s <= steps; s++) {
            stepOptions.add(s);
        }

        for (RubricCriterion criterion : rubric.criteria()) {
            RubricEditorRow row = new RubricEditorRow(
                    criterion, existingByCode.get(criterion.code()), stepOptions);
            rubricEditorRows.add(row);
            rubricContainer.add(row.card);
        }
    }

    private Component wrapExpandableTextArea(TextArea area, String label) {
        area.setWidthFull();
        area.getStyle().set("resize", "vertical");

        Span title = new Span(label);
        title.addClassNames(LumoUtility.FontSize.XSMALL, LumoUtility.TextColor.SECONDARY, LumoUtility.FontWeight.MEDIUM);
        Button expandBtn = createExpandButton(area, label);

        HorizontalLayout header = new HorizontalLayout(title, expandBtn);
        header.setWidthFull();
        header.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        header.expand(title);

        VerticalLayout wrapper = new VerticalLayout(header, area);
        wrapper.setWidthFull();
        wrapper.setPadding(false);
        wrapper.setSpacing(false);
        return wrapper;
    }

    private Button createExpandButton(TextArea targetArea, String title) {
        Button button = new Button(VaadinIcon.EXPAND_SQUARE.create());
        String tooltip = getTranslation("exams.review.button.expand");
        button.setTooltipText(tooltip);
        button.setAriaLabel(tooltip);
        button.addThemeVariants(ButtonVariant.LUMO_SMALL, ButtonVariant.LUMO_TERTIARY_INLINE);
        button.addClickListener(e -> openMaximizedTextDialog(targetArea, title));
        return button;
    }

    private void openMaximizedTextDialog(TextArea targetArea, String title) {
        boolean readOnly = targetArea.isReadOnly();
        Dialog zoomDialog = new Dialog();
        zoomDialog.setHeaderTitle(title);
        zoomDialog.setWidth("86vw");
        zoomDialog.setHeight("82vh");
        zoomDialog.setCloseOnEsc(true);

        TextArea editor = new TextArea();
        editor.setSizeFull();
        editor.setReadOnly(readOnly);
        editor.setValue(targetArea.getValue() != null ? targetArea.getValue() : "");

        zoomDialog.add(editor);
        if (readOnly) {
            Button closeBtn = new Button(getTranslation("ui.dialog.close"), e -> zoomDialog.close());
            closeBtn.addThemeVariants(ButtonVariant.LUMO_PRIMARY);
            zoomDialog.getFooter().add(closeBtn);
        } else {
            Button cancelBtn = new Button(getTranslation("admin.button.cancel"), e -> zoomDialog.close());
            Button applyBtn = new Button(getTranslation("exams.review.button.apply"), VaadinIcon.CHECK.create(), e -> {
                targetArea.setValue(editor.getValue());
                zoomDialog.close();
            });
            applyBtn.addThemeVariants(ButtonVariant.LUMO_PRIMARY);
            zoomDialog.getFooter().add(cancelBtn, applyBtn);
        }
        zoomDialog.open();
    }

    private class RubricEditorRow {
        private final String code;
        private final String existingComment;
        private final RadioButtonGroup<Integer> scaleGroup = new RadioButtonGroup<>();
        private final VerticalLayout card = new VerticalLayout();

        RubricEditorRow(RubricCriterion criterion, RubricRating existing, List<Integer> stepOptions) {
            this.code = criterion.code();
            this.existingComment = existing != null ? existing.comment() : "";

            card.setWidthFull();
            card.setPadding(true);
            card.setSpacing(false);
            card.addClassNames(
                    LumoUtility.Background.CONTRAST_5,
                    LumoUtility.BorderRadius.SMALL,
                    LumoUtility.Padding.SMALL);

            Span label = new Span(criterion.code() + "  " + criterion.label());
            label.addClassNames(LumoUtility.FontSize.SMALL);

            scaleGroup.setItems(stepOptions);
            if (existing != null && stepOptions.contains(existing.rating())) {
                scaleGroup.setValue(existing.rating());
            }

            card.add(label, scaleGroup);
        }

        RubricRating toRating() {
            int val = scaleGroup.getValue() != null ? scaleGroup.getValue() : 0;
            return new RubricRating(code, val, existingComment);
        }
    }

    private class TaskEditorRow {
        private final int position;
        private final String taskTitle;
        private final BigDecimal maxPoints;
        private final String recognizedAnswer;
        private final Button highlightInTextBtn = new Button();
        private final BigDecimalField pointsField = new BigDecimalField();
        private final TextArea feedbackArea = new TextArea();
        private final TextArea annotationsArea = new TextArea();
        private final VerticalLayout card = new VerticalLayout();

        TaskEditorRow(TaskEvaluation eval, Runnable onScoreChange) {
            this.position = eval.position();
            this.taskTitle = eval.taskTitle();
            this.maxPoints = eval.maxPoints() != null ? eval.maxPoints() : BigDecimal.TEN;
            this.recognizedAnswer = eval.recognizedAnswer() != null ? eval.recognizedAnswer() : "";

            card.setWidthFull();
            card.setPadding(true);
            card.setSpacing(false);
            card.addClassNames(
                    LumoUtility.Background.CONTRAST_5,
                    LumoUtility.BorderRadius.MEDIUM,
                    LumoUtility.Padding.MEDIUM);

            H4 title = new H4(position + ". " + taskTitle);
            title.addClassNames(LumoUtility.Margin.NONE, LumoUtility.FontSize.MEDIUM);

            highlightInTextBtn.setIcon(VaadinIcon.EYE.create());
            highlightInTextBtn.setText(getTranslation("exams.review.button.highlight-answer"));
            highlightInTextBtn.addThemeVariants(ButtonVariant.LUMO_SMALL, ButtonVariant.LUMO_TERTIARY);
            highlightInTextBtn.setEnabled(!recognizedAnswer.isBlank());
            highlightInTextBtn.addClickListener(e -> toggleHighlightAnswer(this));

            pointsField.setLabel(getTranslation("exams.review.field.points"));
            pointsField.setValue(eval.awardedPoints() != null ? eval.awardedPoints() : BigDecimal.ZERO);
            pointsField.setSuffixComponent(new Span("/ " + maxPoints.stripTrailingZeros().toPlainString()));
            pointsField.setWidth("170px");
            pointsField.addValueChangeListener(e -> onScoreChange.run());

            HorizontalLayout top = new HorizontalLayout(title, highlightInTextBtn, pointsField);
            top.setWidthFull();
            top.setDefaultVerticalComponentAlignment(Alignment.CENTER);
            top.expand(title);

            feedbackArea.setValue(eval.feedback() != null ? eval.feedback() : "");
            feedbackArea.setMinHeight("95px");

            annotationsArea.setValue(eval.errorAnnotations() != null ? eval.errorAnnotations() : "");
            annotationsArea.setMinRows(4);
            annotationsArea.setMinHeight("105px");

            card.add(
                    top,
                    wrapExpandableTextArea(feedbackArea, getTranslation("exams.review.field.task-feedback")),
                    wrapExpandableTextArea(annotationsArea, getTranslation("exams.review.field.annotations")));
        }

        void updateHighlightButtonStyle(boolean active) {
            highlightInTextBtn.removeThemeVariants(ButtonVariant.LUMO_PRIMARY, ButtonVariant.LUMO_TERTIARY);
            highlightInTextBtn.addThemeVariants(
                    ButtonVariant.LUMO_SMALL,
                    active ? ButtonVariant.LUMO_PRIMARY : ButtonVariant.LUMO_TERTIARY);
        }

        TaskEvaluation toEvaluation() {
            BigDecimal pts = pointsField.getValue() != null ? pointsField.getValue() : BigDecimal.ZERO;
            if (pts.signum() < 0) {
                pts = BigDecimal.ZERO;
            }
            if (pts.compareTo(maxPoints) > 0) {
                pts = maxPoints;
            }
            return new TaskEvaluation(
                    position,
                    taskTitle,
                    recognizedAnswer,
                    pts,
                    maxPoints,
                    feedbackArea.getValue(),
                    annotationsArea.getValue());
        }
    }
}
