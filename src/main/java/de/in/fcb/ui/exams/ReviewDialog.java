package de.in.fcb.ui.exams;

import java.io.IOException;
import java.math.BigDecimal;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import java.util.function.Consumer;
import java.util.function.Function;

import com.vaadin.flow.component.Component;
import com.vaadin.flow.component.UI;
import com.vaadin.flow.component.button.Button;
import com.vaadin.flow.component.button.ButtonVariant;
import com.vaadin.flow.component.checkbox.Checkbox;
import com.vaadin.flow.component.dialog.Dialog;
import com.vaadin.flow.component.html.Div;
import com.vaadin.flow.component.html.H4;
import com.vaadin.flow.component.html.Image;
import com.vaadin.flow.component.html.Span;
import com.vaadin.flow.component.icon.Icon;
import com.vaadin.flow.component.icon.VaadinIcon;
import com.vaadin.flow.component.notification.Notification;
import com.vaadin.flow.component.orderedlayout.FlexComponent.Alignment;
import com.vaadin.flow.component.orderedlayout.FlexComponent.JustifyContentMode;
import com.vaadin.flow.component.orderedlayout.HorizontalLayout;
import com.vaadin.flow.component.orderedlayout.VerticalLayout;
import com.vaadin.flow.component.radiobutton.RadioButtonGroup;
import com.vaadin.flow.component.select.Select;
import com.vaadin.flow.component.splitlayout.SplitLayout;
import com.vaadin.flow.component.tabs.Tab;
import com.vaadin.flow.component.tabs.TabSheet;
import com.vaadin.flow.component.textfield.BigDecimalField;
import com.vaadin.flow.component.textfield.TextArea;
import com.vaadin.flow.component.textfield.TextField;
import com.vaadin.flow.data.renderer.ComponentRenderer;
import com.vaadin.flow.theme.lumo.LumoUtility;

import de.in.fcb.exams.AiGradingService;
import de.in.fcb.exams.AssignmentService;
import de.in.fcb.exams.LanguageError;
import de.in.fcb.exams.LanguageErrorMetrics;
import de.in.fcb.exams.LanguageErrorMetrics.QuotientSummary;
import de.in.fcb.exams.RubricCriterion;
import de.in.fcb.exams.RubricDefinition;
import de.in.fcb.exams.RubricJsonCodec;
import de.in.fcb.exams.RubricRating;
import de.in.fcb.exams.ScanLineMarker;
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

    public record WorkNavItem(UUID workId, String label, boolean aiGraded, boolean reviewed) {
    }

    private final AssignmentService assignmentService;
    private final ScanStorageService scanStorageService;
    private final AiGradingService aiGradingService;

    private final Button prevWorkBtn = new Button(VaadinIcon.ARROW_LEFT.create());
    private final Select<WorkNavItem> workNavSelect = new Select<>();
    private final Button nextWorkBtn = new Button(VaadinIcon.ARROW_RIGHT.create());
    private List<WorkNavItem> navItems = List.of();
    private int currentNavIndex = -1;
    private Consumer<UUID> navigateWorkHandler;

    private final TabSheet leftTabSheet = new TabSheet();
    private Tab transcriptionTab;
    private Tab scanTab;
    private ScanViewerPanel scanViewerPanel;

    private final Span statusBadge = new Span();
    private final Span totalScoreBadge = new Span();
    private final Span tokenInfo = new Span();
    private final TextArea recognizedTextArea = new TextArea();
    private final Div highlightedTextDiv = new Div();
    private final Span quotientInfoSpan = new Span();
    private final Span languageCorrectnessBadge = new Span();
    private final Button toggleEditTranscriptionBtn = new Button();
    private boolean editingTranscription = false;
    private List<LanguageError> currentLanguageErrors = new ArrayList<>();
    private List<ScanLineMarker> currentLineMarkers = List.of();
    private String currentStudentLabel = "";
    private ScanViewerPanel activeModalScanViewer;
    private String activeAnswerExcerpt = null;
    private final VerticalLayout taskCardsContainer = new VerticalLayout();
    private final VerticalLayout rubricContainer = new VerticalLayout();
    private final TextArea overallFeedbackArea = new TextArea();

    private final Button saveDraftButton = new Button();
    private final Button markReviewedButton = new Button();
    private final Checkbox openNextCheckbox = new Checkbox();

    private final List<TaskEditorRow> taskEditorRows = new ArrayList<>();
    private final List<RubricEditorRow> rubricEditorRows = new ArrayList<>();
    private RubricDefinition currentRubric;
    private StudentWork currentWork;
    private List<StudentWorkPage> pages = List.of();
    private Runnable onSaved;
    private Function<UUID, Boolean> openNextHandler;
    private boolean loadingWork;
    private boolean dirty;

    public ReviewDialog(AssignmentService assignmentService, ScanStorageService scanStorageService) {
        this(assignmentService, scanStorageService, null);
    }

    public ReviewDialog(
            AssignmentService assignmentService,
            ScanStorageService scanStorageService,
            AiGradingService aiGradingService) {
        this.assignmentService = assignmentService;
        this.scanStorageService = scanStorageService;
        this.aiGradingService = aiGradingService;

        setWidth("96vw");
        setHeight("92vh");
        setCloseOnEsc(true);
        setCloseOnOutsideClick(false);

        getHeader().add(createHeaderNavigationBar());

        SplitLayout split = new SplitLayout(createLeftTabbedPane(), createEvaluationFormPane());
        split.setSizeFull();
        split.setSplitterPosition(46);

        openNextCheckbox.setLabel(getTranslation("exams.review.option.open-next"));
        openNextCheckbox.getStyle().set("margin-inline-end", "auto");

        Button cancelButton = new Button(getTranslation("admin.button.cancel"), e -> close());
        saveDraftButton.setText(getTranslation("exams.review.button.save-draft"));
        saveDraftButton.setIcon(VaadinIcon.CHECK.create());
        saveDraftButton.addClickListener(e -> save(null));
        markReviewedButton.setText(getTranslation("exams.review.button.mark-reviewed"));
        markReviewedButton.setIcon(VaadinIcon.CHECK_CIRCLE.create());
        markReviewedButton.addThemeVariants(ButtonVariant.LUMO_PRIMARY, ButtonVariant.LUMO_SUCCESS);
        markReviewedButton.addClickListener(e -> save(StudentWorkStatus.REVIEWED));

        getFooter().add(openNextCheckbox, cancelButton, saveDraftButton, markReviewedButton);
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
        openForReview(work, student, definedTasks, rubric, onSaved, null);
    }

    public void openForReview(
            StudentWork work,
            Student student,
            List<TestTask> definedTasks,
            RubricDefinition rubric,
            Runnable onSaved,
            Function<UUID, Boolean> openNextHandler) {
        openForReview(work, student, definedTasks, rubric, onSaved, openNextHandler, List.of(), null);
    }

    public void openForReview(
            StudentWork work,
            Student student,
            List<TestTask> definedTasks,
            RubricDefinition rubric,
            Runnable onSaved,
            Function<UUID, Boolean> openNextHandler,
            List<WorkNavItem> navItems,
            Consumer<UUID> navigateWorkHandler) {
        this.currentWork = work;
        this.currentRubric = rubric;
        this.onSaved = onSaved;
        this.openNextHandler = openNextHandler;
        this.navigateWorkHandler = navigateWorkHandler;
        this.openNextCheckbox.setVisible(openNextHandler != null);
        this.loadingWork = true;
        this.dirty = false;

        try {
            String fallbackLabel = student != null ? student.formatTeacherLabel() : String.valueOf(work.getStudentId());
            this.currentStudentLabel = fallbackLabel;
            updateHeaderNavigation(work, fallbackLabel, navItems);

            this.currentLanguageErrors = new ArrayList<>(LanguageErrorMetrics.parseErrors(work.getLanguageErrorsJson()));
            this.currentLineMarkers = LanguageErrorMetrics.parseLineMarkers(work.getScanLineMarkersJson());

            pages = assignmentService.findPages(work.getId());
            updateLeftTabs(!pages.isEmpty());
            scanViewerPanel.setData(pages, currentLanguageErrors, currentLineMarkers, 0, 100);

            statusBadge.setText(getTranslation("exams.status." + work.getStatus().name()));
            tokenInfo.setText(work.getModelUsed() != null
                    ? work.getModelUsed() + " · " + (work.getPromptTokens() + work.getCompletionTokens()) + " Tokens"
                    : "");

            this.editingTranscription = false;
            this.activeAnswerExcerpt = null;
            recognizedTextArea.setValue(work.getRecognizedText() != null ? work.getRecognizedText() : "");
            overallFeedbackArea.setValue(work.getOverallFeedback() != null ? work.getOverallFeedback() : "");
            refreshTranscriptionHighlightAndQuotient();

            populateTaskRows(work, definedTasks);
            populateRubricRows(work, rubric);
            updateTotalScore();
            this.dirty = false;
        } finally {
            this.loadingWork = false;
        }
        open();
    }

    private Component createHeaderNavigationBar() {
        Span prefix = new Span(getTranslation("exams.review.dialog.header-prefix"));
        prefix.addClassNames(LumoUtility.FontSize.LARGE, LumoUtility.FontWeight.SEMIBOLD);

        prevWorkBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY, ButtonVariant.LUMO_ICON);
        prevWorkBtn.setTooltipText(getTranslation("exams.review.nav.prev"));
        prevWorkBtn.setAriaLabel(getTranslation("exams.review.nav.prev"));
        prevWorkBtn.addClickListener(e -> navigateRelative(-1));

        workNavSelect.setMinWidth("260px");
        workNavSelect.setMaxWidth("420px");
        workNavSelect.setRenderer(new ComponentRenderer<>(this::renderWorkNavItem));
        workNavSelect.addValueChangeListener(e -> {
            if (e.isFromClient() && e.getValue() != null) {
                switchToWork(e.getValue().workId());
            }
        });

        nextWorkBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY, ButtonVariant.LUMO_ICON);
        nextWorkBtn.setTooltipText(getTranslation("exams.review.nav.next"));
        nextWorkBtn.setAriaLabel(getTranslation("exams.review.nav.next"));
        nextWorkBtn.addClickListener(e -> navigateRelative(1));

        HorizontalLayout navBar = new HorizontalLayout(prefix, prevWorkBtn, workNavSelect, nextWorkBtn);
        navBar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        navBar.setSpacing(false);
        navBar.getStyle().set("gap", "var(--lumo-space-xs)").set("flex-wrap", "wrap");
        return navBar;
    }

    private void updateHeaderNavigation(StudentWork work, String fallbackLabel, List<WorkNavItem> items) {
        if (items == null || items.isEmpty()) {
            boolean aiGraded = work.getStatus() == StudentWorkStatus.AI_GRADED
                    || work.getStatus() == StudentWorkStatus.REVIEWED
                    || (work.getModelUsed() != null && !work.getModelUsed().isBlank());
            boolean reviewed = work.getStatus() == StudentWorkStatus.REVIEWED;
            this.navItems = List.of(new WorkNavItem(work.getId(), fallbackLabel, aiGraded, reviewed));
        } else {
            this.navItems = List.copyOf(items);
        }

        workNavSelect.setItems(this.navItems);
        this.currentNavIndex = -1;
        WorkNavItem selected = null;
        for (int i = 0; i < this.navItems.size(); i++) {
            WorkNavItem candidate = this.navItems.get(i);
            if (candidate.workId().equals(work.getId())) {
                this.currentNavIndex = i;
                selected = candidate;
                break;
            }
        }
        if (selected != null) {
            workNavSelect.setValue(selected);
        }

        boolean canNavigate = navigateWorkHandler != null && this.navItems.size() > 1;
        prevWorkBtn.setEnabled(canNavigate && currentNavIndex > 0);
        nextWorkBtn.setEnabled(canNavigate && currentNavIndex >= 0 && currentNavIndex < this.navItems.size() - 1);
    }

    private void navigateRelative(int delta) {
        if (navigateWorkHandler == null || navItems.isEmpty() || currentNavIndex < 0) {
            return;
        }
        int targetIndex = currentNavIndex + delta;
        if (targetIndex >= 0 && targetIndex < navItems.size()) {
            switchToWork(navItems.get(targetIndex).workId());
        }
    }

    private void switchToWork(UUID targetWorkId) {
        if (navigateWorkHandler == null || targetWorkId == null) {
            return;
        }
        if (currentWork != null && currentWork.getId().equals(targetWorkId)) {
            return;
        }
        saveDraftIfDirty();
        navigateWorkHandler.accept(targetWorkId);
    }

    private void markDirty() {
        if (!loadingWork) {
            dirty = true;
        }
    }

    private Component renderWorkNavItem(WorkNavItem item) {
        Icon aiIcon = VaadinIcon.MAGIC.create();
        aiIcon.setSize("14px");
        if (item.aiGraded()) {
            aiIcon.getStyle().set("color", "var(--lumo-primary-text-color)");
            aiIcon.getElement().setAttribute("title", getTranslation("exams.review.nav.icon.ai-graded"));
        } else {
            aiIcon.getStyle().set("color", "var(--lumo-disabled-text-color)").set("opacity", "0.3");
            aiIcon.getElement().setAttribute("title", getTranslation("exams.review.nav.icon.not-ai-graded"));
        }

        Icon reviewIcon = VaadinIcon.CHECK_CIRCLE.create();
        reviewIcon.setSize("14px");
        if (item.reviewed()) {
            reviewIcon.getStyle().set("color", "var(--lumo-success-text-color)");
            reviewIcon.getElement().setAttribute("title", getTranslation("exams.review.nav.icon.reviewed"));
        } else {
            reviewIcon.getStyle().set("color", "var(--lumo-disabled-text-color)").set("opacity", "0.3");
            reviewIcon.getElement().setAttribute("title", getTranslation("exams.review.nav.icon.not-reviewed"));
        }

        Span nameSpan = new Span(item.label());
        HorizontalLayout row = new HorizontalLayout(aiIcon, reviewIcon, nameSpan);
        row.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        row.setSpacing(false);
        row.getStyle().set("gap", "6px");
        row.setPadding(false);
        return row;
    }

    private Component createLeftTabbedPane() {
        leftTabSheet.setSizeFull();

        quotientInfoSpan.addClassNames(LumoUtility.FontSize.XSMALL, LumoUtility.TextColor.SECONDARY);
        languageCorrectnessBadge.getElement().getThemeList().add("badge pill small");

        HorizontalLayout quotientBar = new HorizontalLayout(quotientInfoSpan, languageCorrectnessBadge);
        quotientBar.setWidthFull();
        quotientBar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        quotientBar.getStyle()
                .set("flex-wrap", "wrap")
                .set("padding", "var(--lumo-space-xs) var(--lumo-space-s) 0 var(--lumo-space-s)");
        quotientBar.expand(quotientInfoSpan);

        recognizedTextArea.setSizeFull();
        recognizedTextArea.getStyle().set("min-height", "0");
        recognizedTextArea.setVisible(false);
        recognizedTextArea.addValueChangeListener(e -> markDirty());

        highlightedTextDiv.setSizeFull();
        highlightedTextDiv.getStyle()
                .set("min-height", "0")
                .set("overflow-y", "auto")
                .set("padding", "var(--lumo-space-s)")
                .set("border", "1px solid var(--lumo-contrast-20pct)")
                .set("border-radius", "var(--lumo-border-radius-m)")
                .set("line-height", "1.6")
                .set("font-size", "var(--lumo-font-size-m)")
                .set("user-select", "text");
        configureTranscriptionContextMenu();

        toggleEditTranscriptionBtn.setIcon(VaadinIcon.EDIT.create());
        toggleEditTranscriptionBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY_INLINE);
        toggleEditTranscriptionBtn.addClickListener(e -> {
            editingTranscription = !editingTranscription;
            applyTranscriptionMode();
        });

        Button expandTranscriptionBtn = createExpandButton(
                recognizedTextArea, getTranslation("exams.review.field.recognized-text"));
        HorizontalLayout transcriptionToolbar = new HorizontalLayout(
                toggleEditTranscriptionBtn, expandTranscriptionBtn);
        transcriptionToolbar.setWidthFull();
        transcriptionToolbar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        transcriptionToolbar.setJustifyContentMode(JustifyContentMode.END);

        VerticalLayout transcriptionPane = new VerticalLayout(
                transcriptionToolbar, highlightedTextDiv, recognizedTextArea);
        transcriptionPane.setSizeFull();
        transcriptionPane.setPadding(true);
        transcriptionPane.setSpacing(true);
        transcriptionPane.expand(highlightedTextDiv, recognizedTextArea);

        scanViewerPanel = new ScanViewerPanel(true, true);
        transcriptionTab = leftTabSheet.add(getTranslation("exams.review.tab.transcription"), transcriptionPane);
        scanTab = leftTabSheet.add(getTranslation("exams.review.tab.scan"), scanViewerPanel);

        VerticalLayout leftContainer = new VerticalLayout(quotientBar, leftTabSheet);
        leftContainer.setSizeFull();
        leftContainer.setPadding(false);
        leftContainer.setSpacing(false);
        leftContainer.expand(leftTabSheet);
        return leftContainer;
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

    private void configureTranscriptionContextMenu() {
        highlightedTextDiv.getElement().addEventListener("text-context-menu", e -> {
            String text = e.getEventData().get("event.detail.text").asString("");
            int clientX = e.getEventData().get("event.detail.clientX").asInt(100);
            int clientY = e.getEventData().get("event.detail.clientY").asInt(100);
            if (!text.isBlank()) {
                showSelectionContextMenu(clientX, clientY, text.trim(), null, null, null, null, null);
            }
        })
                .addEventData("event.detail.text")
                .addEventData("event.detail.clientX")
                .addEventData("event.detail.clientY");

        highlightedTextDiv.getElement().executeJs("""
                const el = this;
                el.addEventListener('contextmenu', (e) => {
                    const sel = window.getSelection();
                    const text = sel ? sel.toString().trim() : '';
                    if (!text) return;
                    e.preventDefault();
                    el.dispatchEvent(new CustomEvent('text-context-menu', {
                        detail: { text, clientX: e.clientX, clientY: e.clientY }
                    }));
                });
                """);
    }

    private void showSelectionContextMenu(
            int clientX,
            int clientY,
            String selectedText,
            Integer scanPage,
            Double yMin,
            Double xMin,
            Double yMax,
            Double xMax) {
        Div menu = new Div();
        menu.getStyle()
                .set("display", "flex")
                .set("flex-direction", "column")
                .set("gap", "4px")
                .set("padding", "4px");

        Dialog menuDialog = new Dialog();
        menuDialog.setCloseOnOutsideClick(true);
        menuDialog.setCloseOnEsc(true);
        menuDialog.setWidth("230px");

        Button classifyBtn = new Button(
                getTranslation("exams.review.ctx.classify"),
                VaadinIcon.EXCLAMATION_CIRCLE_O.create(),
                e -> {
                    menuDialog.close();
                    openClassifyErrorDialog(selectedText, scanPage, yMin, xMin, yMax, xMax);
                });
        classifyBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY, ButtonVariant.LUMO_SMALL);
        classifyBtn.getStyle().set("justify-content", "flex-start").set("width", "100%");

        boolean hasText = selectedText != null && !selectedText.isBlank();
        String googleLabel = hasText
                ? getTranslation("exams.review.ctx.google") + ": \"" + selectedText.trim() + "\""
                : getTranslation("exams.review.ctx.google");
        Button googleBtn = new Button(
                googleLabel,
                VaadinIcon.SEARCH.create(),
                e -> {
                    menuDialog.close();
                    openGoogleSearch(selectedText);
                });
        googleBtn.setEnabled(hasText);
        googleBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY, ButtonVariant.LUMO_SMALL);
        googleBtn.getStyle().set("justify-content", "flex-start").set("width", "100%");

        menu.add(classifyBtn, googleBtn);
        menuDialog.add(menu);
        menuDialog.open();
        menuDialog.getElement().executeJs("""
                requestAnimationFrame(() => {
                    const ovHost = this.shadowRoot && this.shadowRoot.querySelector('vaadin-dialog-overlay');
                    const ov = ovHost && ovHost.shadowRoot && ovHost.shadowRoot.querySelector('[part="overlay"]');
                    if (ov) {
                        const x = Math.min($0, window.innerWidth - 250);
                        const y = Math.min($1, window.innerHeight - 120);
                        ov.style.position = 'fixed';
                        ov.style.left = Math.max(8, x) + 'px';
                        ov.style.top = Math.max(8, y) + 'px';
                        ov.style.margin = '0';
                    }
                });
                """, clientX, clientY);
    }

    private void openClassifyErrorDialog(
            String initialExcerpt,
            Integer scanPage,
            Double yMin,
            Double xMin,
            Double yMax,
            Double xMax) {
        Dialog dlg = new Dialog();
        dlg.setHeaderTitle(getTranslation("exams.review.classify.title"));
        dlg.setWidth("420px");
        dlg.setCloseOnEsc(true);

        TextField excerptField = new TextField(getTranslation("exams.review.classify.excerpt"));
        excerptField.setWidthFull();
        excerptField.setValue(initialExcerpt != null ? initialExcerpt : "");

        List<String> errorTypes = List.of(
                "orthography", "grammar_minor", "grammar_major", "lexis_minor", "lexis_major", "punctuation");
        Select<String> typeSelect = new Select<>();
        typeSelect.setLabel(getTranslation("exams.review.classify.type"));
        typeSelect.setWidthFull();
        typeSelect.setItems(errorTypes);
        typeSelect.setItemLabelGenerator(t -> getTranslation("exams.review.classify.type." + t));
        typeSelect.setValue("orthography");

        TextField correctionField = new TextField(getTranslation("exams.review.classify.correction"));
        correctionField.setWidthFull();

        VerticalLayout form = new VerticalLayout(excerptField, typeSelect, correctionField);
        form.setPadding(false);
        form.setSpacing(true);
        dlg.add(form);

        Button cancelBtn = new Button(getTranslation("admin.button.cancel"), e -> dlg.close());
        Button saveBtn = new Button(getTranslation("exams.review.button.apply"), VaadinIcon.CHECK.create(), e -> {
            String type = typeSelect.getValue() != null ? typeSelect.getValue() : "orthography";
            String excerpt = excerptField.getValue() != null ? excerptField.getValue().trim() : "";
            String correction = correctionField.getValue() != null ? correctionField.getValue().trim() : "";
            if (excerpt.isEmpty()) {
                excerpt = correction.isEmpty() ? "-" : correction;
            }
            LanguageError added = new LanguageError(
                    excerpt,
                    type,
                    correction,
                    LanguageError.defaultWeightForType(type),
                    scanPage,
                    yMin,
                    xMin,
                    yMax,
                    xMax);
            if (!(currentLanguageErrors instanceof ArrayList<LanguageError>)) {
                currentLanguageErrors = new ArrayList<>(currentLanguageErrors);
            }
            currentLanguageErrors.add(added);
            dirty = true;
            refreshTranscriptionHighlightAndQuotient();
            scanViewerPanel.setData(
                    pages,
                    currentLanguageErrors,
                    currentLineMarkers,
                    scanViewerPanel.getPageIndex(),
                    scanViewerPanel.getZoomPercent());
            if (activeModalScanViewer != null) {
                activeModalScanViewer.setData(
                        pages,
                        currentLanguageErrors,
                        currentLineMarkers,
                        activeModalScanViewer.getPageIndex(),
                        activeModalScanViewer.getZoomPercent());
            }
            dlg.close();
        });
        saveBtn.addThemeVariants(ButtonVariant.LUMO_PRIMARY);
        dlg.getFooter().add(cancelBtn, saveBtn);
        dlg.open();
        if (excerptField.getValue().isBlank()) {
            excerptField.focus();
        } else {
            correctionField.focus();
        }
    }

    private void openGoogleSearch(String query) {
        if (query == null || query.isBlank()) {
            return;
        }
        String url = "https://www.google.com/search?q="
                + URLEncoder.encode(query.trim(), StandardCharsets.UTF_8);
        UI.getCurrent().getPage().open(url, "_blank");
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
                scanTab = leftTabSheet.add(getTranslation("exams.review.tab.scan"), scanViewerPanel);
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

    private void openMaximizedScanDialog() {
        Dialog zoomDialog = new Dialog();
        String title = getTranslation("exams.review.tab.scan");
        if (currentStudentLabel != null && !currentStudentLabel.isBlank()) {
            title = title + " — " + currentStudentLabel;
        }
        zoomDialog.setWidth("98vw");
        zoomDialog.setHeight("96vh");
        zoomDialog.setCloseOnEsc(true);

        ScanViewerPanel modalViewer = new ScanViewerPanel(false, false);
        this.activeModalScanViewer = modalViewer;
        modalViewer.setData(
                pages,
                currentLanguageErrors,
                currentLineMarkers,
                scanViewerPanel.getPageIndex(),
                scanViewerPanel.getZoomPercent());

        Span titleSpan = new Span(title);
        titleSpan.addClassNames(LumoUtility.FontSize.MEDIUM, LumoUtility.FontWeight.SEMIBOLD);
        titleSpan.getStyle().set("white-space", "nowrap");

        HorizontalLayout controls = modalViewer.getToolbar();
        controls.setWidth(null);

        Button closeXBtn = new Button(VaadinIcon.CLOSE.create(), e -> zoomDialog.close());
        closeXBtn.addThemeVariants(ButtonVariant.LUMO_TERTIARY, ButtonVariant.LUMO_ICON, ButtonVariant.LUMO_SMALL);
        closeXBtn.setTooltipText(getTranslation("ui.dialog.close"));
        closeXBtn.setAriaLabel(getTranslation("ui.dialog.close"));
        closeXBtn.getStyle().set("margin-inline-start", "auto");

        HorizontalLayout compactHeader = new HorizontalLayout(titleSpan, controls, closeXBtn);
        compactHeader.setWidthFull();
        compactHeader.setDefaultVerticalComponentAlignment(Alignment.CENTER);
        compactHeader.setSpacing(false);
        compactHeader.getStyle()
                .set("gap", "var(--lumo-space-m)")
                .set("flex-wrap", "wrap");
        zoomDialog.getHeader().add(compactHeader);

        zoomDialog.add(modalViewer);
        zoomDialog.addOpenedChangeListener(e -> {
            if (!e.isOpened()) {
                this.activeModalScanViewer = null;
                scanViewerPanel.setData(
                        pages,
                        currentLanguageErrors,
                        currentLineMarkers,
                        modalViewer.getPageIndex(),
                        modalViewer.getZoomPercent());
            }
        });
        zoomDialog.open();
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
        overallFeedbackArea.addValueChangeListener(e -> markDirty());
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

    private final class ScanViewerPanel extends VerticalLayout {

        private final Button prevBtn = new Button(VaadinIcon.ARROW_LEFT.create());
        private final Span pageIndicator = new Span();
        private final Button nextBtn = new Button(VaadinIcon.ARROW_RIGHT.create());
        private final Span zoomLabel = new Span("100%");
        private final HorizontalLayout toolbar;
        private final Span noScanLabel = new Span();
        private final Div pagesContainer = new Div();
        private final Div scrollBox = new Div();
        private final List<Div> pageStages = new ArrayList<>();

        private List<StudentWorkPage> viewerPages = List.of();
        private List<LanguageError> viewerErrors = List.of();
        private List<ScanLineMarker> viewerLineMarkers = List.of();
        private int currentPageIndex;
        private int currentZoomPercent = 100;

        ScanViewerPanel(boolean expandable, boolean embedToolbar) {
            setSizeFull();
            setPadding(false);
            setSpacing(embedToolbar);

            prevBtn.addThemeVariants(ButtonVariant.LUMO_SMALL);
            nextBtn.addThemeVariants(ButtonVariant.LUMO_SMALL);
            prevBtn.addClickListener(e -> scrollToPage(currentPageIndex - 1, true));
            nextBtn.addClickListener(e -> scrollToPage(currentPageIndex + 1, true));

            Button zoomOutBtn = new Button(VaadinIcon.SEARCH_MINUS.create(), e -> adjustZoom(-20));
            zoomOutBtn.addThemeVariants(ButtonVariant.LUMO_SMALL);
            Button zoomResetBtn = new Button("100%", e -> setZoom(100));
            zoomResetBtn.addThemeVariants(ButtonVariant.LUMO_SMALL);
            Button zoomInBtn = new Button(VaadinIcon.SEARCH_PLUS.create(), e -> adjustZoom(20));
            zoomInBtn.addThemeVariants(ButtonVariant.LUMO_SMALL);
            pageIndicator.addClassNames(LumoUtility.FontSize.SMALL);
            zoomLabel.addClassNames(LumoUtility.FontSize.SMALL);

            toolbar = new HorizontalLayout(
                    prevBtn, pageIndicator, nextBtn, zoomOutBtn, zoomLabel, zoomResetBtn, zoomInBtn);
            toolbar.setWidthFull();
            toolbar.setDefaultVerticalComponentAlignment(Alignment.CENTER);
            toolbar.getStyle().set("flex-wrap", "wrap").set("gap", "var(--lumo-space-xs)");
            toolbar.setSpacing(false);

            if (expandable) {
                Button expandBtn = new Button(VaadinIcon.EXPAND_SQUARE.create(), e -> openMaximizedScanDialog());
                String tooltip = getTranslation("exams.review.button.expand");
                expandBtn.setTooltipText(tooltip);
                expandBtn.setAriaLabel(tooltip);
                expandBtn.addThemeVariants(ButtonVariant.LUMO_SMALL, ButtonVariant.LUMO_TERTIARY_INLINE);
                expandBtn.getStyle().set("margin-inline-start", "auto");
                toolbar.add(expandBtn);
            }

            noScanLabel.setText(getTranslation("exams.scans.empty"));
            noScanLabel.addClassNames(LumoUtility.TextColor.SECONDARY);

            pagesContainer.getStyle()
                    .set("display", "flex")
                    .set("flex-direction", "column")
                    .set("gap", "16px")
                    .set("margin", "0 auto");

            scrollBox.add(noScanLabel, pagesContainer);
            scrollBox.setWidthFull();
            scrollBox.getStyle()
                    .set("overflow", "auto")
                    .set("flex", "1 1 auto");

            scrollBox.getElement().addEventListener("visible-page", e -> {
                int idx = e.getEventData().get("event.detail.page").asInt(0);
                updatePageIndicator(idx);
            }).addEventData("event.detail.page");

            scrollBox.getElement().executeJs("""
                    const box = this;
                    let raf = 0;
                    let lastIdx = -1;
                    box.addEventListener('scroll', () => {
                        if (raf) return;
                        raf = requestAnimationFrame(() => {
                            raf = 0;
                            const stages = box.querySelectorAll('.scan-page-stage');
                            if (!stages.length) return;
                            const boxRect = box.getBoundingClientRect();
                            const anchorY = boxRect.top + boxRect.height * 0.35;
                            let bestIdx = 0;
                            let bestDist = Infinity;
                            stages.forEach((st, i) => {
                                const r = st.getBoundingClientRect();
                                const center = (r.top + r.bottom) / 2;
                                const dist = Math.abs(center - anchorY);
                                if (dist < bestDist) {
                                    bestDist = dist;
                                    bestIdx = i;
                                }
                            });
                            if (bestIdx !== lastIdx) {
                                lastIdx = bestIdx;
                                box.dispatchEvent(new CustomEvent('visible-page', { detail: { page: bestIdx } }));
                            }
                        });
                    }, { passive: true });
                    """);

            if (embedToolbar) {
                add(toolbar, scrollBox);
            } else {
                add(scrollBox);
            }
            expand(scrollBox);
        }

        HorizontalLayout getToolbar() {
            return toolbar;
        }

        void setData(
                List<StudentWorkPage> pages,
                List<LanguageError> errors,
                List<ScanLineMarker> lineMarkers,
                int pageIndex,
                int zoomPercent) {
            this.viewerPages = pages != null ? pages : List.of();
            this.viewerErrors = errors != null ? errors : List.of();
            this.viewerLineMarkers = lineMarkers != null ? lineMarkers : List.of();
            this.currentZoomPercent = Math.max(40, Math.min(260, zoomPercent));
            rebuildAllPages(pageIndex);
        }

        int getPageIndex() {
            return currentPageIndex;
        }

        int getZoomPercent() {
            return currentZoomPercent;
        }

        private void rebuildAllPages(int targetPageIndex) {
            pagesContainer.removeAll();
            pageStages.clear();

            boolean hasPages = !viewerPages.isEmpty();
            pagesContainer.setVisible(hasPages);
            noScanLabel.setVisible(!hasPages);

            if (!hasPages) {
                currentPageIndex = 0;
                updatePageIndicator(0);
                return;
            }

            setZoom(currentZoomPercent);
            for (StudentWorkPage page : viewerPages) {
                Div stage = buildPageStage(page);
                pageStages.add(stage);
                pagesContainer.add(stage);
            }

            int clamped = Math.max(0, Math.min(targetPageIndex, viewerPages.size() - 1));
            updatePageIndicator(clamped);
            scrollToPage(clamped, false);
        }

        private Div buildPageStage(StudentWorkPage page) {
            Div leftGutter = new Div();
            leftGutter.getStyle()
                    .set("width", "42px")
                    .set("flex-shrink", "0")
                    .set("position", "relative")
                    .set("user-select", "none");

            Image scanImage = new Image();
            scanImage.getElement().setAttribute("draggable", "false");
            scanImage.getStyle()
                    .set("width", "100%")
                    .set("height", "auto")
                    .set("display", "block")
                    .set("user-select", "none");
            try {
                byte[] png = scanStorageService.readImageBytes(page.getStoragePath());
                scanImage.setSrc("data:image/png;base64," + Base64.getEncoder().encodeToString(png));
            } catch (IOException ex) {
                scanImage.setSrc("");
            }

            Div underlineOverlay = new Div();
            underlineOverlay.getStyle()
                    .set("position", "absolute")
                    .set("inset", "0")
                    .set("pointer-events", "none");

            Div selectionOverlay = new Div();
            selectionOverlay.getStyle()
                    .set("position", "absolute")
                    .set("display", "none")
                    .set("border", "1.5px solid #38bdf8")
                    .set("background", "rgba(56, 189, 248, 0.22)")
                    .set("pointer-events", "none")
                    .set("box-sizing", "border-box");

            Div pageBox = new Div(scanImage, underlineOverlay, selectionOverlay);
            pageBox.getStyle()
                    .set("flex", "1 1 auto")
                    .set("position", "relative")
                    .set("cursor", "crosshair");

            configureScanPageSelection(pageBox, selectionOverlay, page);

            Div rightGutter = new Div();
            rightGutter.getStyle()
                    .set("width", "48px")
                    .set("flex-shrink", "0")
                    .set("position", "relative")
                    .set("border-left", "1px dashed var(--lumo-contrast-15pct)");

            renderPageAnnotations(page.getPageNumber(), leftGutter, underlineOverlay, rightGutter);

            Div stage = new Div(leftGutter, pageBox, rightGutter);
            stage.addClassName("scan-page-stage");
            stage.setWidthFull();
            stage.getStyle()
                    .set("display", "flex")
                    .set("align-items", "stretch")
                    .set("border", "1px solid var(--lumo-contrast-15pct)")
                    .set("border-radius", "var(--lumo-border-radius-s)");
            return stage;
        }

        private void scrollToPage(int index, boolean smooth) {
            if (pageStages.isEmpty()) {
                return;
            }
            int clamped = Math.max(0, Math.min(index, pageStages.size() - 1));
            updatePageIndicator(clamped);
            String behavior = smooth ? "smooth" : "auto";
            pageStages.get(clamped).getElement().executeJs(
                    "this.scrollIntoView({ behavior: $0, block: 'start' });", behavior);
        }

        private void updatePageIndicator(int index) {
            if (viewerPages.isEmpty()) {
                currentPageIndex = 0;
                pageIndicator.setText("0 / 0");
                prevBtn.setEnabled(false);
                nextBtn.setEnabled(false);
                return;
            }
            currentPageIndex = Math.max(0, Math.min(index, viewerPages.size() - 1));
            pageIndicator.setText((currentPageIndex + 1) + " / " + viewerPages.size());
            prevBtn.setEnabled(currentPageIndex > 0);
            nextBtn.setEnabled(currentPageIndex < viewerPages.size() - 1);
        }

        private void renderPageAnnotations(
                int pageNumber,
                Div leftGutter,
                Div underlineOverlay,
                Div rightGutter) {
            for (ScanLineMarker marker : viewerLineMarkers) {
                if (marker.page() != pageNumber) {
                    continue;
                }
                Span numLabel = new Span(marker.line() + "/" + pageNumber);
                numLabel.getStyle()
                        .set("position", "absolute")
                        .set("top", formatPercent(marker.y() / 10.0))
                        .set("right", "6px")
                        .set("transform", "translateY(-50%)")
                        .set("font-size", "var(--lumo-font-size-xs)")
                        .set("color", "var(--lumo-secondary-text-color)")
                        .set("font-variant-numeric", "tabular-nums")
                        .set("line-height", "1");
                leftGutter.add(numLabel);
            }

            List<LanguageError> pageErrors = viewerErrors.stream()
                    .filter(e -> e != null && e.hasScanBox() && e.page() == pageNumber)
                    .sorted(Comparator.comparingDouble(e -> (e.yMin() + e.yMax()) / 2.0))
                    .toList();

            double lastLineY = -100.0;
            int wholeSlot = 0;
            int halfSlot = 0;

            for (LanguageError error : pageErrors) {
                String color = LanguageErrorMetrics.colorFor(error);
                double lineY = Math.max(error.yMin(),
                        error.yMax() - Math.max(0.0, (error.yMax() - error.yMin()) * 0.12));

                Div underline = new Div();
                underline.getStyle()
                        .set("position", "absolute")
                        .set("top", formatPercent(lineY / 10.0))
                        .set("left", formatPercent(error.xMin() / 10.0))
                        .set("width", formatPercent(Math.max(1.5, (error.xMax() - error.xMin()) / 10.0)))
                        .set("height", "0px")
                        .set("border-bottom", "2.5px " + (error.isPunctuation() ? "dotted" : "solid") + " " + color)
                        .set("box-sizing", "border-box")
                        .set("pointer-events", "none");

                String hintText = error.correction() != null && !error.correction().isBlank()
                        ? error.correction().trim()
                        : LanguageErrorMetrics.tooltipFor(error);
                if (!hintText.isEmpty()) {
                    Span hintLabel = new Span(hintText);
                    hintLabel.getStyle()
                            .set("position", "absolute")
                            .set("top", "4px")
                            .set("left", "0")
                            .set("font-size", "11px")
                            .set("line-height", "1.15")
                            .set("font-weight", "600")
                            .set("color", color)
                            .set("background", "rgba(255, 255, 255, 0.86)")
                            .set("padding", "0 3px")
                            .set("border-radius", "2px")
                            .set("white-space", "nowrap")
                            .set("pointer-events", "none");
                    underline.add(hintLabel);
                }
                underlineOverlay.add(underline);

                double weight = error.effectiveWeight();
                if (weight <= 0.0) {
                    continue;
                }

                double yCenter = (error.yMin() + error.yMax()) / 2.0;
                if (Math.abs(yCenter - lastLineY) >= 22.0) {
                    wholeSlot = 0;
                    halfSlot = 0;
                }
                lastLineY = yCenter;

                Div tickHitbox = new Div();
                tickHitbox.getStyle()
                        .set("position", "absolute")
                        .set("top", formatPercent(yCenter / 10.0))
                        .set("display", "flex")
                        .set("align-items", "center")
                        .set("justify-content", "center");

                Div stroke = new Div();
                if (weight >= 1.0) {
                    // Whole error: vertical stroke (|), side-by-side if multiple on same line
                    int leftPx = (halfSlot > 0 ? 24 : 6) + (wholeSlot % 3) * 8;
                    wholeSlot++;
                    tickHitbox.getStyle()
                            .set("left", leftPx + "px")
                            .set("width", "10px")
                            .set("height", "18px")
                            .set("transform", "translateY(-50%)");
                    stroke.getStyle()
                            .set("width", "3px")
                            .set("height", "16px")
                            .set("background-color", color)
                            .set("border-radius", "1px");
                } else {
                    // Half error: horizontal stroke (—), stacked vertically on same line
                    int leftPx = 6 + (wholeSlot > 0 ? Math.min(wholeSlot, 3) * 8 + 2 : 0);
                    int yOffsetPx = halfSlot * 7;
                    halfSlot++;
                    tickHitbox.getStyle()
                            .set("left", leftPx + "px")
                            .set("width", "16px")
                            .set("height", "7px")
                            .set("transform", "translateY(calc(-50% + " + yOffsetPx + "px))");
                    stroke.getStyle()
                            .set("width", "14px")
                            .set("height", "3px")
                            .set("background-color", color)
                            .set("border-radius", "1px");
                }
                tickHitbox.add(stroke);
                rightGutter.add(tickHitbox);
            }
        }

        private void adjustZoom(int delta) {
            setZoom(Math.max(40, Math.min(260, currentZoomPercent + delta)));
        }

        private void setZoom(int percent) {
            this.currentZoomPercent = percent;
            zoomLabel.setText(percent + "%");
            pagesContainer.setWidth(percent + "%");
        }

        private void configureScanPageSelection(Div pageBox, Div selectionOverlay, StudentWorkPage page) {
            int pageNumber = page.getPageNumber();
            pageBox.getElement().addEventListener("scan-context-menu", e -> {
                double yMin = e.getEventData().get("event.detail.yMin").asDouble(0);
                double xMin = e.getEventData().get("event.detail.xMin").asDouble(0);
                double yMax = e.getEventData().get("event.detail.yMax").asDouble(0);
                double xMax = e.getEventData().get("event.detail.xMax").asDouble(0);
                int clientX = e.getEventData().get("event.detail.clientX").asInt(100);
                int clientY = e.getEventData().get("event.detail.clientY").asInt(100);
                String recognized = "";
                if (aiGradingService != null) {
                    try {
                        byte[] png = scanStorageService.readImageBytes(page.getStoragePath());
                        recognized = aiGradingService.readScanSelection(png, yMin, xMin, yMax, xMax);
                    } catch (IOException ignored) {
                        recognized = "";
                    }
                }
                showSelectionContextMenu(clientX, clientY, recognized, pageNumber, yMin, xMin, yMax, xMax);
            })
                    .addEventData("event.detail.yMin")
                    .addEventData("event.detail.xMin")
                    .addEventData("event.detail.yMax")
                    .addEventData("event.detail.xMax")
                    .addEventData("event.detail.clientX")
                    .addEventData("event.detail.clientY");

            pageBox.getElement().executeJs("""
                    const box = this;
                    const selEl = $0;
                    let dragging = false;
                    let startX = 0, startY = 0;
                    let currentNorm = null;

                    function toNorm(clientX, clientY) {
                        const r = box.getBoundingClientRect();
                        const nx = Math.max(0, Math.min(1000, ((clientX - r.left) / Math.max(1, r.width)) * 1000));
                        const ny = Math.max(0, Math.min(1000, ((clientY - r.top) / Math.max(1, r.height)) * 1000));
                        return { x: nx, y: ny };
                    }

                    function applyRect(yMin, xMin, yMax, xMax) {
                        currentNorm = { yMin, xMin, yMax, xMax };
                        selEl.style.display = 'block';
                        selEl.style.top = (yMin / 10).toFixed(2) + '%';
                        selEl.style.left = (xMin / 10).toFixed(2) + '%';
                        selEl.style.height = Math.max(1.2, (yMax - yMin) / 10).toFixed(2) + '%';
                        selEl.style.width = Math.max(1.5, (xMax - xMin) / 10).toFixed(2) + '%';
                    }

                    box.addEventListener('mousedown', (e) => {
                        if (e.button !== 0) return;
                        dragging = true;
                        const p = toNorm(e.clientX, e.clientY);
                        startX = p.x;
                        startY = p.y;
                        applyRect(startY, startX, startY + 12, startX + 15);
                    });

                    box.addEventListener('mousemove', (e) => {
                        if (!dragging) return;
                        const p = toNorm(e.clientX, e.clientY);
                        applyRect(Math.min(startY, p.y), Math.min(startX, p.x),
                                  Math.max(startY, p.y), Math.max(startX, p.x));
                    });

                    window.addEventListener('mouseup', () => {
                        if (!dragging) return;
                        dragging = false;
                        if (currentNorm && (currentNorm.xMax - currentNorm.xMin) < 8 && (currentNorm.yMax - currentNorm.yMin) < 8) {
                            selEl.style.display = 'none';
                            currentNorm = null;
                        }
                    });

                    box.addEventListener('dblclick', (e) => {
                        const p = toNorm(e.clientX, e.clientY);
                        applyRect(Math.max(0, p.y - 14), Math.max(0, p.x - 45),
                                  Math.min(1000, p.y + 14), Math.min(1000, p.x + 45));
                    });

                    box.addEventListener('contextmenu', (e) => {
                        if (!currentNorm) return;
                        e.preventDefault();
                        box.dispatchEvent(new CustomEvent('scan-context-menu', {
                            detail: {
                                yMin: currentNorm.yMin,
                                xMin: currentNorm.xMin,
                                yMax: currentNorm.yMax,
                                xMax: currentNorm.xMax,
                                clientX: e.clientX,
                                clientY: e.clientY
                            }
                        }));
                    });
                    """, selectionOverlay.getElement());
        }

        private String formatPercent(double value) {
            return String.format(Locale.ROOT, "%.2f%%", value);
        }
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

    private void saveDraftIfDirty() {
        if (!dirty || currentWork == null) {
            return;
        }
        persistReview(null);
        Notification.show(getTranslation("exams.review.draft-saved-on-switch"),
                2500, Notification.Position.BOTTOM_END);
    }

    private UUID persistReview(StudentWorkStatus targetStatus) {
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

        UUID savedWorkId = currentWork.getId();
        assignmentService.updateReview(
                savedWorkId,
                recognizedTextArea.getValue(),
                overallFeedbackArea.getValue(),
                evaluations,
                ratings,
                currentLanguageErrors,
                effectiveStatus);
        dirty = false;
        if (onSaved != null) {
            onSaved.run();
        }
        return savedWorkId;
    }

    private void save(StudentWorkStatus targetStatus) {
        if (currentWork == null) {
            return;
        }
        UUID savedWorkId = persistReview(targetStatus);
        if (Boolean.TRUE.equals(openNextCheckbox.getValue()) && openNextHandler != null) {
            if (Boolean.TRUE.equals(openNextHandler.apply(savedWorkId))) {
                Notification.show(getTranslation("exams.review.saved-next"), 2500, Notification.Position.BOTTOM_END);
                return;
            }
            close();
            Notification.show(getTranslation("exams.review.no-more-open"), 3500, Notification.Position.MIDDLE);
            return;
        }
        close();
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
            scaleGroup.addValueChangeListener(e -> markDirty());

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
            pointsField.addValueChangeListener(e -> {
                onScoreChange.run();
                markDirty();
            });

            HorizontalLayout top = new HorizontalLayout(title, highlightInTextBtn, pointsField);
            top.setWidthFull();
            top.setDefaultVerticalComponentAlignment(Alignment.CENTER);
            top.expand(title);

            feedbackArea.setValue(eval.feedback() != null ? eval.feedback() : "");
            feedbackArea.setMinHeight("95px");
            feedbackArea.addValueChangeListener(e -> markDirty());

            annotationsArea.setValue(eval.errorAnnotations() != null ? eval.errorAnnotations() : "");
            annotationsArea.setMinRows(4);
            annotationsArea.setMinHeight("105px");
            annotationsArea.addValueChangeListener(e -> markDirty());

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
